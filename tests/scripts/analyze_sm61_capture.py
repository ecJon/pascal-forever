#!/usr/bin/env python3
"""Analyze a VF_CAPTURE_SM61 capture directory.

Reads (orig/, lifted/, sm61/, events.jsonl) produced by vf-proxy when VF_CAPTURE_SM61=DIR
is set, verifies compiled sm_61 cubin ELF headers, optionally runs nvdisasm to verify real
sm_61 SASS output, reports compile timing and Top-N hotspot kernels, and optionally invokes
a Pascal vf-translate binary to rank vf-sass refusal reasons on the captured original cubins.

Uses Python stdlib only.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EM_CUDA = 190
ELF_MAGIC = b"\x7fELF"
DEFAULT_NVDISASM_REL = Path("toolkits/cuda-12.9.2/bin/nvdisasm")
SASS_MNEMONIC_RE = re.compile(
    r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]+)"
)
PC_OFFSET_RE = re.compile(r"\s+at\s+0x[0-9a-fA-F]+")


def normalize_refusal_reason(reason: str) -> str:
    """Strip per-function PC hex offsets (' at 0x110') so identical refusal classes aggregate."""
    return PC_OFFSET_RE.sub("", reason).strip()


@dataclass(frozen=True)
class ElfHeaderInfo:
    path: Path
    size: int
    valid: bool
    elf_class: int | None
    endian: int | None
    abi_version: int | None
    machine: int | None
    e_flags: int | None
    sm: int | None
    error: str | None = None


def parse_cubin_elf(path: Path) -> ElfHeaderInfo:
    """Inspect a cubin ELF64 header and decode its SM architecture."""
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            hdr = f.read(64)
    except OSError as exc:
        return ElfHeaderInfo(path, 0, False, None, None, None, None, None, None, str(exc))

    if len(hdr) < 0x34 or hdr[:4] != ELF_MAGIC:
        return ElfHeaderInfo(path, size, False, None, None, None, None, None, None, "not an ELF file")

    elf_class = hdr[4]
    endian = hdr[5]
    abi_version = hdr[8]
    if elf_class != 2 or endian != 1:
        return ElfHeaderInfo(
            path,
            size,
            False,
            elf_class,
            endian,
            abi_version,
            None,
            None,
            None,
            f"unexpected class={elf_class} endian={endian}",
        )

    machine = struct.unpack_from("<H", hdr, 0x12)[0]
    e_flags = struct.unpack_from("<I", hdr, 0x30)[0]
    sm = ((e_flags >> 8) & 0xFF) if abi_version >= 8 else (e_flags & 0xFF)
    valid = machine == EM_CUDA and sm > 0
    err = None if valid else f"unexpected machine={machine} sm={sm}"
    return ElfHeaderInfo(path, size, valid, elf_class, endian, abi_version, machine, e_flags, sm, err)


def load_events(capture_dir: Path) -> list[dict[str, Any]]:
    events_path = capture_dir / "events.jsonl"
    if not events_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(
                    f"warning: skipping malformed JSON on {events_path}:{lineno}: {exc}",
                    file=sys.stderr,
                )
    return events


def find_default_nvdisasm() -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / DEFAULT_NVDISASM_REL
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    return None


def verify_disasm_sample(
    cubins: list[Path], nvdisasm: Path, limit: int
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path in cubins[:limit]:
        proc = subprocess.run(
            [str(nvdisasm), str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        mnemonics: collections.Counter[str] = collections.Counter()
        headerflags = None
        for line in proc.stdout.splitlines():
            if ".headerflags" in line and headerflags is None:
                headerflags = line.strip()
            m = SASS_MNEMONIC_RE.search(line)
            if m:
                op = m.group(1).split(".", 1)[0]
                mnemonics[op] += 1
        results.append(
            {
                "path": str(path),
                "ok": proc.returncode == 0 and sum(mnemonics.values()) > 0,
                "returncode": proc.returncode,
                "headerflags": headerflags,
                "insn_count": sum(mnemonics.values()),
                "top_mnemonics": mnemonics.most_common(10),
                "stderr": proc.stderr.strip()[:200] if proc.returncode != 0 else "",
            }
        )
    return results


def collect_original_cubins(
    capture_dir: Path, events: list[dict[str, Any]], vf_translate: Path, tmp_dir: Path
) -> dict[str, list[Path]]:
    """Map orig_key -> list of original sm_75/sm_80 cubin files ready for vf-translate."""
    by_key: dict[str, list[Path]] = {}
    key_meta: dict[str, tuple[str | None, int]] = {}

    for ev in events:
        key = ev.get("orig_key")
        if not key:
            continue
        from_sm = int(ev.get("from_sm") or 75)
        key_meta.setdefault(key, (ev.get("orig_path"), from_sm))
        for rel in ev.get("orig_cubin_paths") or []:
            p = capture_dir / rel
            if p.is_file():
                by_key.setdefault(key, [])
                if p not in by_key[key]:
                    by_key[key].append(p)

    # Also scan orig/ directly in case events.jsonl is partial.
    orig_dir = capture_dir / "orig"
    if orig_dir.is_dir():
        for p in sorted(orig_dir.iterdir()):
            if not p.is_file():
                continue
            name = p.name
            if name.endswith(".cubin") and "." in name:
                key = name.split(".", 1)[0]
                by_key.setdefault(key, [])
                if p not in by_key[key]:
                    by_key[key].append(p)
            elif name.endswith(".bin"):
                key = name[:-4]
                key_meta.setdefault(key, (f"orig/{name}", 75))

    # Extract cubins from fatbins when not already extracted on disk.
    for key, (orig_rel, from_sm) in key_meta.items():
        if by_key.get(key) or not orig_rel:
            continue
        orig_path = capture_dir / orig_rel
        if not orig_path.is_file():
            continue
        with orig_path.open("rb") as f:
            head = f.read(4)
        if head == ELF_MAGIC:
            by_key[key] = [orig_path]
            continue
        out_dir = tmp_dir / f"extract_{key}"
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(vf_translate), "extract", str(orig_path), str(out_dir), str(from_sm)],
            capture_output=True,
            text=True,
            check=False,
        )
        extracted = sorted(p for p in out_dir.iterdir() if p.is_file() and p.suffix == ".cubin")
        if extracted:
            by_key[key] = extracted

    return by_key


def run_vf_sass_refusal_analysis(
    capture_dir: Path,
    events: list[dict[str, Any]],
    vf_translate: Path,
    target_sm: int = 61,
    raw_reasons: bool = False,
) -> dict[str, Any]:
    """Run vf-translate translate (VF_DEVICE_SM=61) over captured original cubins and rank refusals."""
    env = os.environ.copy()
    env["VF_DEVICE_SM"] = str(target_sm)

    captured_kernel_counts: collections.Counter[str] = collections.Counter()
    for ev in events:
        k = ev.get("kernel")
        if k:
            captured_kernel_counts[k] += 1

    all_reasons: collections.Counter[str] = collections.Counter()
    all_reason_examples: dict[str, list[str]] = collections.defaultdict(list)
    hotspot_reasons: collections.Counter[str] = collections.Counter()
    hotspot_reason_examples: dict[str, list[str]] = collections.defaultdict(list)
    func_status: dict[str, str] = {}

    cubins_analyzed = 0
    cubins_failed = 0
    total_funcs = 0
    total_ok = 0
    total_refused = 0
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="vf-capture-analyze-") as tmp:
        tmp_dir = Path(tmp)
        by_key = collect_original_cubins(capture_dir, events, vf_translate, tmp_dir)

        for key, cubins in sorted(by_key.items()):
            for idx, cubin in enumerate(cubins):
                out_cubin = tmp_dir / f"{key}_{idx}.out.cubin"
                out_map = tmp_dir / f"{key}_{idx}.map"
                out_report = tmp_dir / f"{key}_{idx}.report"
                proc = subprocess.run(
                    [
                        str(vf_translate),
                        "translate",
                        str(cubin),
                        str(out_cubin),
                        str(out_map),
                        str(out_report),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0 or not out_report.is_file():
                    cubins_failed += 1
                    msg = (proc.stderr or proc.stdout).strip().splitlines()[:1]
                    errors.append(f"{cubin.name}: rc={proc.returncode} {msg[0] if msg else ''}")
                    continue

                cubins_analyzed += 1
                for line in out_report.read_text(encoding="utf-8", errors="replace").splitlines():
                    if "\t" not in line:
                        continue
                    status, fname = line.split("\t", 1)
                    total_funcs += 1
                    if status == "ok":
                        total_ok += 1
                        func_status.setdefault(fname, "ok")
                    else:
                        total_refused += 1
                        key_reason = status if raw_reasons else normalize_refusal_reason(status)
                        func_status[fname] = key_reason
                        all_reasons[key_reason] += 1
                        if len(all_reason_examples[key_reason]) < 3 and fname not in all_reason_examples[key_reason]:
                            all_reason_examples[key_reason].append(fname)

    hotspot_ok = 0
    hotspot_refused = 0
    hotspot_unmatched = 0
    for kname, weight in captured_kernel_counts.items():
        st = func_status.get(kname)
        if st is None:
            hotspot_unmatched += 1
        elif st == "ok":
            hotspot_ok += 1
        else:
            hotspot_refused += 1
            hotspot_reasons[st] += weight
            if len(hotspot_reason_examples[st]) < 3 and kname not in hotspot_reason_examples[st]:
                hotspot_reason_examples[st].append(kname)

    return {
        "vf_translate": str(vf_translate),
        "target_sm": target_sm,
        "cubins_analyzed": cubins_analyzed,
        "cubins_failed": cubins_failed,
        "total_functions": total_funcs,
        "functions_ok": total_ok,
        "functions_refused": total_refused,
        "all_refusal_leaderboard": [
            {
                "reason": reason,
                "count": count,
                "examples": all_reason_examples[reason],
            }
            for reason, count in all_reasons.most_common()
        ],
        "hotspot_unique_kernels": len(captured_kernel_counts),
        "hotspot_ok": hotspot_ok,
        "hotspot_refused": hotspot_refused,
        "hotspot_unmatched": hotspot_unmatched,
        "hotspot_refusal_leaderboard": [
            {
                "reason": reason,
                "weighted_hits": count,
                "examples": hotspot_reason_examples[reason],
            }
            for reason, count in hotspot_reasons.most_common()
        ],
        "errors": errors,
    }


def analyze_capture(
    capture_dir: Path,
    top_n: int = 20,
    verify_disasm: bool = False,
    nvdisasm_path: Path | None = None,
    disasm_limit: int = 5,
    vf_translate: Path | None = None,
    raw_reasons: bool = False,
) -> dict[str, Any]:
    events = load_events(capture_dir)

    orig_files = sorted((capture_dir / "orig").glob("*")) if (capture_dir / "orig").is_dir() else []
    lifted_files = sorted((capture_dir / "lifted").glob("*.ptx")) if (capture_dir / "lifted").is_dir() else []
    sm61_files = sorted((capture_dir / "sm61").glob("*.sm61.cubin")) if (capture_dir / "sm61").is_dir() else []

    elf_infos = [parse_cubin_elf(p) for p in sm61_files]
    valid_sm61 = [e for e in elf_infos if e.valid and e.sm == 61]
    valid_other_sm = [e for e in elf_infos if e.valid and e.sm != 61]
    invalid_elf = [e for e in elf_infos if not e.valid]

    unique_modules = {ev["orig_key"] for ev in events if ev.get("orig_key")}
    mode_counts: collections.Counter[str] = collections.Counter()
    status_counts: collections.Counter[str] = collections.Counter()
    error_counts: collections.Counter[str] = collections.Counter()
    compile_times_ms: list[float] = []

    kernel_stats: dict[str, dict[str, Any]] = {}
    for ev in events:
        mode = ev.get("mode", "unknown")
        status = ev.get("link_status", "unknown")
        mode_counts[mode] += 1
        status_counts[status] += 1
        if status == "err":
            code = ev.get("link_error_code")
            msg = (ev.get("link_error") or "").splitlines()[0][:120]
            error_counts[f"error {code}: {msg}"] += 1
        if not ev.get("dedup_hit") and status in ("ok", "err"):
            cm = ev.get("compile_ms")
            if isinstance(cm, (int, float)):
                compile_times_ms.append(float(cm))

        k = ev.get("kernel")
        if k:
            st = kernel_stats.setdefault(
                k,
                {
                    "kernel": k,
                    "events": 0,
                    "orig_key": ev.get("orig_key"),
                    "modes": set(),
                    "compile_ms": 0.0,
                    "sm61_size": None,
                    "sm61_path": None,
                },
            )
            st["events"] += 1
            st["modes"].add(mode)
            if not ev.get("dedup_hit") and isinstance(ev.get("compile_ms"), (int, float)):
                st["compile_ms"] += float(ev["compile_ms"])
            if ev.get("sm61_size") is not None:
                st["sm61_size"] = ev["sm61_size"]
            if ev.get("sm61_path") is not None:
                st["sm61_path"] = ev["sm61_path"]

    hotspots = sorted(
        (
            {
                "kernel": st["kernel"],
                "events": st["events"],
                "orig_key": st["orig_key"],
                "modes": sorted(st["modes"]),
                "compile_ms": round(st["compile_ms"], 3),
                "sm61_size": st["sm61_size"],
                "sm61_path": st["sm61_path"],
            }
            for st in kernel_stats.values()
        ),
        key=lambda r: (-r["events"], -r["compile_ms"], r["kernel"]),
    )

    timing_summary: dict[str, Any] = {
        "compile_count": len(compile_times_ms),
        "total_ms": round(sum(compile_times_ms), 3),
        "median_ms": round(statistics.median(compile_times_ms), 3) if compile_times_ms else 0.0,
        "max_ms": round(max(compile_times_ms), 3) if compile_times_ms else 0.0,
    }

    disasm_results: list[dict[str, Any]] | None = None
    if verify_disasm:
        tool = nvdisasm_path or find_default_nvdisasm()
        if tool is None or not tool.is_file():
            raise FileNotFoundError(
                "nvdisasm not found; pass --nvdisasm PATH or ensure toolkits/cuda-12.9.2/bin/nvdisasm exists"
            )
        disasm_results = verify_disasm_sample([e.path for e in valid_sm61], tool, disasm_limit)

    refusal_analysis = (
        run_vf_sass_refusal_analysis(capture_dir, events, vf_translate, raw_reasons=raw_reasons)
        if vf_translate is not None
        else None
    )

    return {
        "capture_dir": str(capture_dir),
        "files": {
            "orig_total": len(orig_files),
            "orig_bin": sum(1 for p in orig_files if p.suffix == ".bin"),
            "orig_cubin": sum(1 for p in orig_files if p.suffix == ".cubin"),
            "lifted_ptx": len(lifted_files),
            "sm61_cubin_total": len(sm61_files),
            "sm61_cubin_valid_sm61": len(valid_sm61),
            "sm61_cubin_valid_other_sm": len(valid_other_sm),
            "sm61_cubin_invalid_elf": len(invalid_elf),
        },
        "events": {
            "total": len(events),
            "unique_modules": len(unique_modules),
            "unique_kernels": len(kernel_stats),
            "by_mode": dict(mode_counts),
            "by_status": dict(status_counts),
            "errors": error_counts.most_common(top_n),
        },
        "compile_timing": timing_summary,
        "hotspots": hotspots[:top_n],
        "disasm": disasm_results,
        "vf_sass_refusals": refusal_analysis,
        "invalid_elf_details": [
            {"path": str(e.path), "error": e.error} for e in invalid_elf[:top_n]
        ],
    }


def print_report(report: dict[str, Any], top_n: int) -> None:
    f = report["files"]
    ev = report["events"]
    tm = report["compile_timing"]

    print(f"=== sm_61 Capture Report: {report['capture_dir']} ===")
    print(
        f"Artifacts: orig={f['orig_bin']} raw ({f['orig_cubin']} extracted cubins), "
        f"lifted_ptx={f['lifted_ptx']}, sm61_cubins={f['sm61_cubin_total']} "
        f"(valid_sm61={f['sm61_cubin_valid_sm61']}, other_sm={f['sm61_cubin_valid_other_sm']}, "
        f"invalid={f['sm61_cubin_invalid_elf']})"
    )
    print(
        f"Events:    total={ev['total']}, unique_modules={ev['unique_modules']}, "
        f"unique_kernels={ev['unique_kernels']}, modes={ev['by_mode']}, status={ev['by_status']}"
    )
    print(
        f"Compile:   count={tm['compile_count']}, total={tm['total_ms']:.2f} ms, "
        f"median={tm['median_ms']:.2f} ms, max={tm['max_ms']:.2f} ms"
    )

    if ev["errors"]:
        print("\nLinker Errors:")
        for reason, count in ev["errors"][:top_n]:
            print(f"  {count:4d}  {reason}")

    if report["invalid_elf_details"]:
        print("\nInvalid ELF Files:")
        for item in report["invalid_elf_details"]:
            print(f"  {item['path']}: {item['error']}")

    if report["hotspots"]:
        print(f"\nTop-{min(top_n, len(report['hotspots']))} Hotspot Kernels:")
        for i, h in enumerate(report["hotspots"][:top_n], 1):
            sz = f"{h['sm61_size']} B" if h["sm61_size"] is not None else "n/a"
            name = h["kernel"]
            if len(name) > 90:
                name = name[:87] + "..."
            print(
                f"  {i:2d}. hits={h['events']:3d}  compile={h['compile_ms']:7.2f} ms  "
                f"sm61={sz:>9s}  {name}"
            )

    if report["disasm"] is not None:
        ok_n = sum(1 for d in report["disasm"] if d["ok"])
        print(f"\nnvdisasm Verification ({ok_n}/{len(report['disasm'])} ok):")
        for d in report["disasm"]:
            ops = ", ".join(f"{op}:{n}" for op, n in d["top_mnemonics"][:6])
            status = "OK" if d["ok"] else f"FAIL(rc={d['returncode']})"
            print(
                f"  [{status}] {Path(d['path']).name}: {d['insn_count']} insns | "
                f"{d['headerflags'] or 'no headerflags'} | {ops}"
            )

    ref = report["vf_sass_refusals"]
    if ref is not None:
        print(
            f"\nvf-sass Refusal Analysis (target=sm_{ref['target_sm']}, "
            f"cubins={ref['cubins_analyzed']}, failed={ref['cubins_failed']}):"
        )
        print(
            f"  All functions in captured cubins: total={ref['total_functions']}, "
            f"ok={ref['functions_ok']}, refused={ref['functions_refused']}"
        )
        if ref["all_refusal_leaderboard"]:
            print(f"  Top-{min(top_n, len(ref['all_refusal_leaderboard']))} vf-sass Refusal Reasons (All Functions):")
            for i, row in enumerate(ref["all_refusal_leaderboard"][:top_n], 1):
                ex = row["examples"][0] if row["examples"] else ""
                if len(ex) > 55:
                    ex = ex[:52] + "..."
                print(f"    {i:2d}. {row['count']:5d}  {row['reason']}  (e.g. {ex})")
        print(
            f"  Captured hotspot kernels: unique={ref['hotspot_unique_kernels']}, "
            f"vf-sass ok={ref['hotspot_ok']}, refused={ref['hotspot_refused']}, "
            f"unmatched={ref['hotspot_unmatched']}"
        )
        if ref["hotspot_refusal_leaderboard"]:
            print(
                f"  Top-{min(top_n, len(ref['hotspot_refusal_leaderboard']))} "
                f"vf-sass Refusal Reasons (Captured Hotspot Kernels):"
            )
            for i, row in enumerate(ref["hotspot_refusal_leaderboard"][:top_n], 1):
                ex = row["examples"][0] if row["examples"] else ""
                if len(ex) > 55:
                    ex = ex[:52] + "..."
                print(f"    {i:2d}. hits={row['weighted_hits']:4d}  {row['reason']}  (e.g. {ex})")


def run_self_test() -> int:
    """Host self-test against a synthetic capture directory."""
    with tempfile.TemporaryDirectory(prefix="vf-analyze-selftest-") as tmp:
        d = Path(tmp)
        (d / "orig").mkdir()
        (d / "lifted").mkdir()
        (d / "sm61").mkdir()

        def fake_elf(sm: int) -> bytes:
            b = bytearray(64)
            b[0:4] = ELF_MAGIC
            b[4] = 2
            b[5] = 1
            b[8] = 8
            struct.pack_into("<H", b, 0x12, EM_CUDA)
            struct.pack_into("<I", b, 0x30, (sm << 8) | 0x5)
            return bytes(b)

        (d / "orig" / "aaaa.bin").write_bytes(fake_elf(75))
        (d / "lifted" / "aaaa__1111.ptx").write_text(".version 6.5\n.target sm_61\n", encoding="utf-8")
        (d / "sm61" / "aaaa__1111.sm61.cubin").write_bytes(fake_elf(61))
        (d / "sm61" / "bad.sm61.cubin").write_bytes(b"corrupt")

        events = [
            {
                "ts_ms": 1,
                "pid": 1,
                "mode": "lazy_kernel",
                "who": "cuLibraryGetKernel",
                "orig_key": "aaaa",
                "orig_kind": "cubin",
                "orig_size": 64,
                "orig_path": "orig/aaaa.bin",
                "orig_cubin_paths": ["orig/aaaa.bin"],
                "from_sm": 75,
                "target_sm": 61,
                "kernel": "k_hot",
                "kernel_hash": "1111",
                "lifted_path": "lifted/aaaa__1111.ptx",
                "lifted_size": 27,
                "sm61_path": "sm61/aaaa__1111.sm61.cubin",
                "sm61_size": 64,
                "sm61_elf_sm": 61,
                "sm61_e_flags": (61 << 8) | 0x5,
                "compile_ms": 12.5,
                "dedup_hit": False,
                "link_status": "ok",
                "link_error_code": None,
                "link_error": None,
            },
            {
                "ts_ms": 2,
                "pid": 1,
                "mode": "lazy_kernel_hit",
                "who": "cuLibraryGetKernel",
                "orig_key": "aaaa",
                "orig_kind": "cubin",
                "orig_size": 64,
                "orig_path": "orig/aaaa.bin",
                "orig_cubin_paths": ["orig/aaaa.bin"],
                "from_sm": 75,
                "target_sm": 61,
                "kernel": "k_hot",
                "kernel_hash": "1111",
                "lifted_path": "lifted/aaaa__1111.ptx",
                "lifted_size": 27,
                "sm61_path": "sm61/aaaa__1111.sm61.cubin",
                "sm61_size": 64,
                "sm61_elf_sm": 61,
                "sm61_e_flags": (61 << 8) | 0x5,
                "compile_ms": 0.0,
                "dedup_hit": True,
                "link_status": "dedup",
                "link_error_code": None,
                "link_error": None,
            },
        ]
        (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

        rep = analyze_capture(d, top_n=5)
        assert rep["files"]["sm61_cubin_valid_sm61"] == 1
        assert rep["files"]["sm61_cubin_invalid_elf"] == 1
        assert rep["events"]["unique_modules"] == 1
        assert rep["events"]["unique_kernels"] == 1
        assert rep["compile_timing"]["compile_count"] == 1
        assert rep["compile_timing"]["median_ms"] == 12.5
        assert rep["hotspots"][0]["kernel"] == "k_hot"
        assert rep["hotspots"][0]["events"] == 2
        assert normalize_refusal_reason("cs2r_ at 0x70 has a value") == "cs2r_ has a value"
        assert normalize_refusal_reason("no translation for shf__RCR_RCR (SHF) at 0x110") == (
            "no translation for shf__RCR_RCR (SHF)"
        )
        print("self-test ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a VF_CAPTURE_SM61 capture directory.")
    parser.add_argument("capture_dir", nargs="?", type=Path, help="Path to VF_CAPTURE_SM61 directory")
    parser.add_argument("--top", type=int, default=20, help="Top-N entries for leaderboards (default: 20)")
    parser.add_argument(
        "--verify-disasm",
        action="store_true",
        help="Disassemble sampled .sm61.cubin files using nvdisasm",
    )
    parser.add_argument(
        "--nvdisasm",
        type=Path,
        default=None,
        help="Path to nvdisasm binary (default: toolkits/cuda-12.9.2/bin/nvdisasm)",
    )
    parser.add_argument(
        "--disasm-limit",
        type=int,
        default=5,
        help="Max number of .sm61.cubin files to disassemble (default: 5)",
    )
    parser.add_argument(
        "--vf-translate",
        type=Path,
        default=None,
        help="Path to a Pascal vf-translate binary to compute vf-sass refusal leaderboards",
    )
    parser.add_argument(
        "--raw-reasons",
        action="store_true",
        help="Do not strip per-function PC offsets ('at 0x...') when grouping vf-sass refusal reasons",
    )
    parser.add_argument("--json", type=Path, default=None, help="Write full JSON report to path")
    parser.add_argument("--self-test", action="store_true", help="Run built-in host self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.capture_dir is None:
        parser.error("capture_dir is required unless --self-test is passed")
    if not args.capture_dir.is_dir():
        print(f"error: not a directory: {args.capture_dir}", file=sys.stderr)
        return 2

    report = analyze_capture(
        args.capture_dir,
        top_n=args.top,
        verify_disasm=args.verify_disasm,
        nvdisasm_path=args.nvdisasm,
        disasm_limit=args.disasm_limit,
        vf_translate=args.vf_translate,
        raw_reasons=args.raw_reasons,
    )
    print_report(report, args.top)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Non-zero exit if invalid ELF files or failed disasm checks were encountered.
    if report["files"]["sm61_cubin_invalid_elf"] > 0:
        return 1
    if report["disasm"] is not None and any(not d["ok"] for d in report["disasm"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

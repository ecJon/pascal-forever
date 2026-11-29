#!/usr/bin/env python3
"""List the GPU code a file carries: one line per embedded image.

The question it answers: when a program is given this library or archive, which machine
code (SASS, for which architecture) and which PTX (for which virtual architecture) does
it hold, how many kernels in each, and are the SASS kernels complete code for their
architecture or only traps (a kernel built for other architectures only is emitted with a
body that traps: `crates/vf-ptx/src/stubs.rs`, `crates/vf-sass/src/effects.rs`). The
layouts read here are those of `crates/vf-fatbin/src/lib.rs` (the fat binary container)
and `reference/elf.py` (the cubin ELF); `vf-translate inspect` says less (no kernel
counts, no traps).

usage: fatinfo.py [--json] [--stubs NVDISASM] [--cross-check CUOBJDUMP] FILE...
       fatinfo.py --self-test [--stubs NVDISASM]

FILE is a shared library or executable (containers are looked for anywhere in it, as
`vf_fatbin::find_containers` does), a raw fat binary, a raw cubin, PTX text, or a
.tar.xz archive of such files (NVIDIA's redistributable component archives).

--stubs NVDISASM     per ELF entry, say how many kernels begin with an unguarded trap
                     (what `vf_sass::effects::entry_stubs` finds on sm_70/sm_75, here by
                     disassembly, which works for the other architectures too). The
                     self-test needs this to check that reading; without it, it says
                     `missing: NVDISASM` and exits 2.
--cross-check CUOBJDUMP
                     compare the architectures and entry counts found with what NVIDIA's
                     cuobjdump lists (--list-elf, --list-ptx) for the same file, and say
                     DISAGREE where they differ. A diagnostic, not needed for the answer.

--self-test          check the reading on the repository's own inputs; exits 2 when an
                     input or tool is missing, 1 when a check fails, 0 when all passed.
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import zlib

FAT_MAGIC = 0xBA55ED50
CONTAINER_HEADER = 16
ENTRY_MIN_HEADER = 0x40

KIND_PTX = 1
KIND_ELF = 2
KIND_LTO_IR = 8
KIND_NAMES = {KIND_PTX: "PTX", KIND_ELF: "ELF", KIND_LTO_IR: "LTO-IR"}

FLAG_DEFLATE = 0x1000
FLAG_LZ4 = 0x2000
FLAG_ZSTD = 0x8000
FLAGS_COMPRESSION = FLAG_DEFLATE | FLAG_LZ4 | FLAG_ZSTD
FLAG_VARIANT_A = 0x10_0000
FLAG_VARIANT_F = 0x20_0000

CUBIN_MAX = 1 << 31

ELF_MACHINE_CUDA = 190
STT_FUNC = 2
STO_ENTRY = 0x10


class Bad(Exception):
    pass


class Container:
    """One fat binary found in a file, its entries as stored."""

    def __init__(self, data, offset):
        if offset + CONTAINER_HEADER > len(data):
            raise Bad("truncated container header")
        magic, version, header_size, total = struct.unpack_from("<IHHQ", data, offset)
        if magic != FAT_MAGIC or version != 1 or header_size != CONTAINER_HEADER:
            raise Bad("not a fat binary")
        self.offset = offset
        end = offset + CONTAINER_HEADER + total
        if end > len(data):
            raise Bad("container says %d bytes, %d are there" % (end - offset, len(data) - offset))
        self.size = CONTAINER_HEADER + total
        self.entries = []
        at = offset + CONTAINER_HEADER
        while at < end:
            if end - at < ENTRY_MIN_HEADER:
                raise Bad("truncated entry header at %d" % at)
            header_size = struct.unpack_from("<I", data, at + 4)[0]
            stored_size = struct.unpack_from("<Q", data, at + 8)[0]
            if header_size < ENTRY_MIN_HEADER or at + header_size + stored_size > end:
                raise Bad("bad entry header at %d" % at)
            self.entries.append(Entry(data, at, header_size, stored_size))
            at += header_size + stored_size


class Entry:
    def __init__(self, data, offset, header_size, stored_size):
        self.header = data[offset:offset + header_size]
        self.stored = data[offset + header_size:offset + header_size + stored_size]
        (self.kind,) = struct.unpack_from("<H", self.header, 0)
        self.minor, self.major = struct.unpack_from("<HH", self.header, 0x18)
        (self.sm,) = struct.unpack_from("<I", self.header, 0x1C)
        (self.flags,) = struct.unpack_from("<Q", self.header, 0x28)
        (self.compressed_size,) = struct.unpack_from("<I", self.header, 0x10)
        (self.uncompressed_size,) = struct.unpack_from("<Q", self.header, 0x38)

    def arch_name(self):
        suffix = {FLAG_VARIANT_A: "a", FLAG_VARIANT_F: "f"}.get(self.flags & (FLAG_VARIANT_A | FLAG_VARIANT_F), "")
        return "sm_%d%s" % (self.sm, suffix)

    def ptx_arch(self):
        return "compute_%d" % self.sm

    def content_version(self):
        return (self.major, self.minor)

    def payload(self):
        """The payload as the compiler produced it: decompressed; PTX without its zero padding."""
        if self.flags & FLAGS_COMPRESSION == 0:
            stored = self.stored
            if self.kind == KIND_PTX:
                cut = stored.find(b"\0")
                return stored[:cut] if cut >= 0 else stored
            return stored
        compressed = self.stored[:self.compressed_size]
        if len(compressed) != self.compressed_size:
            raise Bad("compressed size exceeds the entry")
        size = self.uncompressed_size
        if size == 0 or size > CUBIN_MAX:
            raise Bad("unreasonable announced size %d" % size)
        if self.flags & FLAG_ZSTD:
            data = zstd_decompress(compressed, size)
        elif self.flags & FLAG_LZ4:
            data = lz4_block_decompress(compressed)
        elif self.flags & FLAG_DEFLATE:
            try:
                data = zlib.decompress(compressed, -15)
            except zlib.error as e:
                raise Bad("bad deflate data: %s" % e)
        else:
            raise Bad("compression flags 0x%x are none of deflate, LZ4 or zstd" % self.flags)
        if len(data) != size:
            raise Bad("decompressed to %d bytes, %d announced" % (len(data), size))
        if self.kind == KIND_PTX:
            cut = data.find(b"\0")
            if cut >= 0:
                data = data[:cut]
        return data


def zstd_decompress(compressed, size):
    """`zstd -d` of one frame, read no further than the announced size (a frame can make far
    more than it holds: the same check `vf-fatbin` makes before it allocates)."""
    with tempfile.TemporaryDirectory(prefix="fatinfo-zstd-") as work:
        path = os.path.join(work, "frame.zst")
        with open(path, "wb") as f:
            f.write(compressed)
        try:
            done = subprocess.run(["zstd", "-d", "-q", "-c", path], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=300)
        except FileNotFoundError:
            raise Bad("the zstd program is not in PATH (needed for a zstd entry)")
        except subprocess.SubprocessError as e:
            raise Bad("zstd failed: %s" % e.stderr.decode(errors="replace").strip())
        out = done.stdout[:size]
        if len(done.stdout) > size:
            raise Bad("zstd frame makes more than the %d announced bytes" % size)
        return out


def lz4_block_decompress(src):
    """One LZ4 block (what fatbinary embeds), as `lz4_flex::block::decompress_into` reads it."""
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        token = src[i]
        i += 1
        length = token >> 4
        if length == 15:
            while True:
                if i >= n:
                    raise Bad("LZ4 block ends in a literal length")
                b = src[i]
                i += 1
                length += b
                if b != 255:
                    break
        if length:
            if i + length > n:
                raise Bad("LZ4 block ends inside literals")
            out += src[i:i + length]
            i += length
        if i >= n:
            break
        if i + 2 > n:
            raise Bad("LZ4 block ends in an offset")
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        if offset == 0:
            raise Bad("LZ4 offset of zero")
        match = token & 0xF
        if match == 15:
            while True:
                if i >= n:
                    raise Bad("LZ4 block ends in a match length")
                b = src[i]
                i += 1
                match += b
                if b != 255:
                    break
        match += 4
        start = len(out) - offset
        if start < 0:
            raise Bad("LZ4 match before the start of the output")
        for j in range(match):
            out.append(out[start + j])
    return bytes(out)


def find_containers(data):
    """Offsets of the containers found anywhere in `data` (a library keeps some outside
    .nv_fatbin), as `vf_fatbin::find_containers` looks for them."""
    magic = struct.pack("<I", FAT_MAGIC)
    found = []
    offset = 0
    while True:
        at = data.find(magic, offset)
        if at < 0:
            break
        try:
            container = Container(data, at)
            if container.entries:
                found.append(container)
                offset = at + container.size
                continue
        except Bad:
            pass
        offset = at + 4
    return found


def is_elf(data):
    return data.startswith(b"\x7fELF")


def cubin_sm(data):
    """The SM architecture of a cubin: CUDA 12 cubins (ABI 7) keep it in byte 0 of e_flags,
    CUDA 13 cubins (ABI 8) in byte 1 (`vf_fatbin::cubin_sm`)."""
    if not is_elf(data) or len(data) < 0x34:
        return None
    (e_flags,) = struct.unpack_from("<I", data, 0x30)
    return ((e_flags >> 8) & 0xFF) if data[8] >= 8 else (e_flags & 0xFF)


class Cubin:
    """The sections and symbols of a 64-bit little-endian CUDA ELF (`reference/elf.py`)."""

    def __init__(self, data):
        if not is_elf(data) or len(data) < 0x40 or data[4] != 2 or data[5] != 1:
            raise Bad("not a 64-bit little-endian ELF")
        (self.shoff,) = struct.unpack_from("<Q", data, 0x28)
        _, _, self.shentsize, self.shnum, self.shstrndx = struct.unpack_from("<HHHHH", data, 0x36)
        (self.machine,) = struct.unpack_from("<H", data, 0x12)
        if self.shentsize != 64 or (self.shnum and self.shstrndx >= self.shnum):
            raise Bad("unexpected ELF table shapes")
        if self.shoff + 64 * self.shnum > len(data):
            raise Bad("section table outside the file")
        self.sections = []
        for i in range(self.shnum):
            at = self.shoff + 64 * i
            name_off, stype = struct.unpack_from("<II", data, at)
            off, size = struct.unpack_from("<QQ", data, at + 24)
            link, info = struct.unpack_from("<II", data, at + 40)
            body = b"" if stype in (0, 8) else data[off:off + size]
            if stype not in (0, 8) and len(body) != size:
                raise Bad("section %d outside the file" % i)
            self.sections.append({"name_off": name_off, "type": stype, "data": body, "link": link, "info": info})
        strings = self.sections[self.shstrndx]["data"]
        for section in self.sections:
            end = strings.find(b"\0", section["name_off"])
            section["name"] = strings[section["name_off"]:end].decode(errors="replace")

    def kernels(self):
        """The entry points (a kernel's symbol: STT_FUNC, the entry mark in st_other, a
        section), with their code sections: what `vf_fatbin::cubin_entries` reads."""
        table = next((s for s in self.sections if s["type"] == 2), None)
        if table is None:
            return []
        if len(table["data"]) % 24 != 0:
            raise Bad("symbol table cut short")
        strings = self.sections[table["link"]]["data"] if table["link"] < len(self.sections) else b""
        found = []
        for at in range(0, len(table["data"]), 24):
            name_off, info, other, shndx = struct.unpack_from("<IBBH", table["data"], at)
            if info & 0xF != STT_FUNC or not other & STO_ENTRY or shndx == 0:
                continue
            end = strings.find(b"\0", name_off)
            name = strings[name_off:end].decode(errors="replace")
            code = self.sections[shndx]["data"] if shndx < len(self.sections) else b""
            found.append((name, code))
        return found


PTX_ENTRY = re.compile(rb"(?m)^\s*(?:\.visible\s+)?\.entry\s+([^\s(,]+)")


def ptx_kernels(text):
    """The kernels (.entry, visible or not) of PTX text, by name."""
    return PTX_ENTRY.findall(text)


SECTION_LINE = re.compile(r"\s*\.section\s+(\.text\.\S+?),")
INSTRUCTION = re.compile(r"/\*[0-9a-f]{4}\*/\s+([^;]*);")
# Instructions before the first one that runs: the stack pointer every function sets
# (`vf_sass::effects::SET_STACK`; Volta keeps it at c[0x0][0x28], Pascal at 0x20), anything
# under the `!PT` guard, which never runs (ptxas puts one in each kernel for sm_70), and
# unguarded NOP (Pascal pads before EXIT: the empty kernel there is MOV, NOP, NOP, NOP, EXIT).
SET_STACK = re.compile(r"MOV R1, c\[0x0\]\[0x[0-9a-f]+\]$")
AT_MOST = 16  # instructions kept per section; a stub is decided within a few


def instructions(nvdisasm_text):
    """The instruction texts nvdisasm prints for each .text.<kernel> section, in order, a
    few of them (what scripts/sassdump.py parses of the same lines)."""
    found = {}
    section = None
    for line in nvdisasm_text.splitlines():
        m = SECTION_LINE.match(line)
        if m:
            section = m.group(1)
            continue
        if section is None:
            continue
        m = INSTRUCTION.search(line)
        if m:
            body = m.group(1).strip().strip("{}").strip()
            if body:
                found.setdefault(section, []).append(body)
                if len(found[section]) >= AT_MOST:
                    section = None  # enough: stop collecting for this section
    return found


def stub_of(listing):
    """What a kernel whose instructions open with `listing` is: 'trap' (the first instruction
    that runs is an unguarded BPT.TRAP: a kernel built without code for this architecture),
    'empty' (the first that runs is an unguarded EXIT), or None when it is code. The rule of
    `vf_sass::effects::entry_stubs`: before the first instruction that runs there are only
    the setting of the stack pointer, instructions guarded by `!PT`, which never run, and
    (on Pascal) NOP padding; strict: a trap behind anything else is code."""
    for text in listing:
        parts = text.split()
        if not parts:
            continue
        if parts[0].startswith("@"):
            if parts[0] == "@!PT":
                continue  # never runs
            return None  # guarded: it runs only when the predicate holds
        if text.startswith("BPT.TRAP"):
            return "trap"
        if parts[0].split(".")[0] == "NOP" or SET_STACK.fullmatch(text):
            continue
        if parts[0].split(".")[0] == "EXIT":
            return "empty"
        return None
    return None


def elf_image_report(payload, nvdisasm=None, work=None, only_arch=None):
    """What one ELF entry holds: (n_kernels, names, trap_only, empty, note). Disassembled
    only when `only_arch` is None or names the entry's architecture (sm_61 and the like)."""
    if cubin_sm(payload) is None:
        return None
    arch = "sm_%d" % (cubin_sm(payload) or 0)
    if only_arch is not None and arch != only_arch:
        nvdisasm = None
    try:
        cubin = Cubin(payload)
    except Bad as e:
        return (None, [], [], [], "unreadable: %s" % e)
    if cubin.machine != ELF_MACHINE_CUDA:
        return None
    kernels = cubin.kernels()
    trap_only, empty, notes = [], [], []
    analysed = [False]
    if nvdisasm is not None and kernels:
        path = os.path.join(work, "entry.cubin")
        with open(path, "wb") as f:
            f.write(payload)
        try:
            done = subprocess.run([nvdisasm, "-c", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if done.returncode != 0:
                raise Bad("nvdisasm failed: %s" % done.stderr.decode(errors="replace").strip()[:200])
        except OSError:
            notes.append("the nvdisasm at %s cannot be run" % nvdisasm)
        except Bad as e:
            notes.append(str(e))
        else:
            analysed[0] = True
            listing = instructions(done.stdout.decode(errors="replace"))
            for name, _ in kernels:
                found = stub_of(listing.get(".text." + name, []))
                if found == "trap":
                    trap_only.append(name)
                elif found == "empty":
                    empty.append(name)
            missing = len(kernels) - len(listing)
            if missing > 0:
                notes.append("nvdisasm printed %d of %d kernel sections" % (len(listing), len(kernels)))
    return (len(kernels), [name for name, _ in kernels], trap_only, empty, "; ".join(notes), analysed[0])


def stub_text(n, trap_only, empty, note, analysed):
    if not analysed:
        return ""
    parts = []
    if trap_only:
        parts.append("%d trap-only" % len(trap_only))
    if empty:
        parts.append("%d empty" % len(empty))
    if n and len(trap_only) == n:
        parts.append("all traps: no code for this architecture")
    text = "".join(" [%s]" % p for p in parts)
    if note:
        text += " {%s}" % note
    return text


PTX_VERSION = re.compile(rb"(?m)^\s*\.version\s+(\d+\.\d+)")
PTX_TARGET = re.compile(rb"(?m)^\s*\.target\s+(sm_\d+[^\s]*)")


def summarize_file(data, name, nvdisasm=None, only_arch=None):
    """(lines, images) for one file's bytes: `images` is a list of dicts, one per entry."""
    lines, images = [], []
    if is_elf(data) and len(data) > 0x14:
        (machine,) = struct.unpack_from("<H", data, 0x12)
        sm = cubin_sm(data)
        if machine == ELF_MACHINE_CUDA and sm is not None:
            with tempfile.TemporaryDirectory(prefix="fatinfo-") as work:
                report = elf_image_report(data, nvdisasm, work, only_arch)
            if report is None:
                lines.append("%s: ELF, no CUDA machine code" % name)
                return lines, images
            n, names, trap_only, empty, note, analysed = report
            lines.append("%s: cubin sm_%d: %s kernels%s" % (
                name, sm, n, stub_text(n, trap_only, empty, note, nvdisasm is not None)))
            image = {"file": name, "kind": "ELF", "arch": "sm_%d" % sm, "kernels": n,
                     "trap_only": trap_only, "empty": empty}
            if len(names) <= 8:
                image["names"] = names
            images.append(image)
            return lines, images
    if data.startswith(struct.pack("<I", FAT_MAGIC)):
        try:
            containers = [Container(data, 0)]
        except Bad as e:
            lines.append("%s: a fat binary that cannot be read: %s" % (name, e))
            return lines, images
    else:
        containers = find_containers(data)
        if not containers:
            if PTX_VERSION.search(data):
                header = ""
                version = PTX_VERSION.search(data)
                target = PTX_TARGET.search(data)
                if version:
                    header += ", version %s" % version.group(1).decode()
                if target:
                    header += ", target %s" % target.group(1).decode()
                lines.append("%s: PTX text%s" % (name, header))
            else:
                lines.append("%s: no GPU code found" % name)
            return lines, images
    lines.append("%s: %d fat binaries" % (name, len(containers)))
    with tempfile.TemporaryDirectory(prefix="fatinfo-") as work:
        for container in containers:
            for entry in container.entries:
                kind = KIND_NAMES.get(entry.kind, "kind %d" % entry.kind)
                image = {"file": name, "container": "0x%x" % container.offset, "kind": kind,
                         "arch": entry.arch_name(), "stored_bytes": len(entry.stored),
                         "content_version": "%d.%d" % entry.content_version()}
                if entry.kind in (KIND_ELF, KIND_PTX):
                    try:
                        payload = entry.payload()
                    except Bad as e:
                        lines.append("  %-4s %-11s cannot be read: %s" % (kind, entry.arch_name(), e))
                        image["error"] = str(e)
                        images.append(image)
                        continue
                    if entry.kind == KIND_ELF:
                        report = elf_image_report(payload, nvdisasm, work, only_arch)
                        if report is None:
                            image["error"] = "not a CUDA cubin"
                            lines.append("  ELF  %-11s not a CUDA cubin" % entry.arch_name())
                        else:
                            n, names, trap_only, empty, note, analysed = report
                            image.update(kernels=n, trap_only=trap_only, empty=empty)
                            image["stub_analysed"] = analysed
                            if note:
                                image["note"] = note
                            if len(names) <= 8:
                                image["names"] = names
                            lines.append("  ELF  %-11s %5d kernels%s" % (
                                entry.arch_name(), n,
                                stub_text(n, trap_only, empty, note, nvdisasm is not None)))
                    else:
                        names = ptx_kernels(payload)
                        image["kernels"] = len(names)
                        image["arch"] = entry.ptx_arch()
                        if len(names) <= 8:
                            image["names"] = [n.decode(errors="replace") for n in names]
                        lines.append("  PTX  %-11s %5d kernels" % (entry.ptx_arch(), len(names)))
                else:
                    lines.append("  %-4s %-11s (not read)" % (kind, entry.arch_name()))
                images.append(image)
    return lines, images


def file_bytes(path):
    """The bytes of a file, or of every shared library in a .tar.xz archive."""
    if path.endswith(".tar.xz") and tarfile.is_tarfile(path):
        out = []
        with tarfile.open(path, "r:xz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                base = os.path.basename(member.name)
                if not (base.endswith(".so") or ".so." in base
                        or base.endswith(".cubin") or base.endswith(".fatbin")):
                    continue
                handle = archive.extractfile(member)
                if handle is not None:
                    out.append((member.name, handle.read()))
        if not out:
            raise Bad("the archive holds no shared library")
        return out
    with open(path, "rb") as f:
        return [(path, f.read())]


CROSS_NAME = re.compile(r"(?:arch\s*=\s*)?(sm_\d+[a-z]*|compute_\d+)")


def cross_check(cuobjdump, path, images):
    """What NVIDIA's cuobjdump lists of the same file, against what was found here. Its
    --list-elf and --list-ptx name each entry's architecture (cuobjdump 12.9 puts it in the
    entry's file name, others in `arch = sm_61`); a PTX entry is named for its virtual
    architecture, here reported as compute_<N>."""
    mine = {}
    for image in images:
        if image.get("kernels") is None or "error" in image:
            continue
        if image["kind"] in ("ELF", "PTX"):
            mine[image["arch"]] = mine.get(image["arch"], 0) + 1
    theirs = {}
    for flag in ("--list-elf", "--list-ptx"):
        done = subprocess.run([cuobjdump, flag, path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode != 0:
            return ["  cross-check: cuobjdump %s failed: %s" % (
                flag, done.stderr.decode(errors="replace").strip()[:200])]
        for line in done.stdout.decode(errors="replace").splitlines():
            m = CROSS_NAME.search(line)
            if not m:
                continue
            arch = m.group(1)
            if flag == "--list-ptx":
                arch = "compute_" + arch[3:]
            theirs[arch] = theirs.get(arch, 0) + 1
    out = []
    for arch in sorted(set(mine) | set(theirs)):
        if mine.get(arch, 0) != theirs.get(arch, 0):
            out.append("  DISAGREE %s: %d entries here, %d in cuobjdump (%s)" % (
                arch, mine.get(arch, 0), theirs.get(arch, 0),
                "--list-elf" if arch.startswith("sm_") else "--list-ptx"))
    if not out:
        out.append("  cross-check: entry counts agree with cuobjdump for every architecture")
    return out


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASIC_KERNELS = sorted(["block_sum", "dbl", "half_dot", "histo", "mathk", "saxpy", "warp_sum"])


def self_test(stubs):
    """The repository's own inputs, with what `vf-fatbin`'s tests and the corpora say of
    them. Without NVDISASM the trap-only reading cannot be checked: `missing:`, exit 2."""
    problems, checked, missing = [], 0, []

    def read(relpath):
        path = os.path.join(REPO, relpath)
        if not os.path.exists(path):
            missing.append(relpath)
            return None
        with open(path, "rb") as f:
            return f.read()

    def check(condition, what):
        nonlocal checked
        if condition:
            checked += 1
        else:
            problems.append(what)

    for path, want in [
        ("tests/kernels/k_basic.135.sm75.cubin", (7, "sm_75")),
        ("tests/kernels/k_basic.129.sm75.cubin", (7, "sm_75")),
        ("tests/kernels/k_basic.128.sm70.cubin", (7, "sm_70")),
    ]:
        data = read(path)
        if data is None:
            continue
        _, images = summarize_file(data, os.path.basename(path))
        check(len(images) == 1 and images[0].get("kernels") == want[0] and images[0]["arch"] == want[1]
              and sorted(images[0].get("names", [])) == BASIC_KERNELS,
              "%s: 7 kernels of the corpus for %s expected, got %r" % (path, want[1], images))

    nocode = read("tests/kernels/k_nocode.135.sm75.cubin")
    if nocode is not None:
        _, images = summarize_file(nocode, "k_nocode.135.sm75.cubin", nvdisasm=stubs)
        names = sorted(images[0].get("names", [])) if images else []
        check(bool(images) and len(names) == 5,
              "k_nocode.135.sm75.cubin: 5 kernels expected, got %r" % (names,))
        if stubs is None:
            print("missing: NVDISASM (--stubs): the trap-only reading of k_nocode stays unchecked")
        elif images:
            check(images[0].get("trap_only") == ["no_code"],
                  "k_nocode.135.sm75.cubin: no_code alone is trap-only, got %r" % (images[0].get("trap_only"),))
            check(sorted(images[0].get("empty", [])) == ["empty"],
                  "k_nocode.135.sm75.cubin: only the kernel named empty is empty, got %r" % (images[0].get("empty"),))

    # The fat binaries of vf-fatbin's tests: entries, compression, kernel counts, as its own
    # tests read them.
    lz4 = read("crates/vf-fatbin/tests/data/elf70-elf75-ptx70-lz4.fatbin")
    if lz4 is not None:
        _, images = summarize_file(lz4, "elf70-elf75-ptx70-lz4.fatbin")
        got = [(i["kind"], i["arch"]) for i in images]
        check(got == [("ELF", "sm_70"), ("ELF", "sm_75"), ("PTX", "compute_70")],
              "elf70-elf75-ptx70-lz4.fatbin: ELF sm_70, ELF sm_75, PTX compute_70 expected, got %r" % (got,))
        counts = [i.get("kernels") for i in images]
        check(len(images) == 3 and all(counts) and len(set(counts)) == 1,
              "elf70-elf75-ptx70-lz4.fatbin: the same kernels counted in every entry, got %r" % (counts,))
    zstd_fat = read("crates/vf-fatbin/tests/data/elf75-ptx75-zstd.fatbin")
    if zstd_fat is not None:
        _, images = summarize_file(zstd_fat, "elf75-ptx75-zstd.fatbin")
        got = [(i["kind"], i["arch"]) for i in images]
        check(got == [("ELF", "sm_75"), ("PTX", "compute_75")],
              "elf75-ptx75-zstd.fatbin: ELF sm_75 and PTX compute_75 expected, got %r" % (got,))
        check(len(images) == 2 and images[0].get("kernels") == images[1].get("kernels"),
              "elf75-ptx75-zstd.fatbin: the PTX has the kernels the ELF has (zstd read)")
    allzstd = read("crates/vf-fatbin/tests/data/elf75-ptx75-allzstd.fatbin")
    if allzstd is not None:
        _, images = summarize_file(allzstd, "elf75-ptx75-allzstd.fatbin")
        check(len(images) == 2 and all(i.get("kernels") for i in images),
              "elf75-ptx75-allzstd.fatbin: both zstd entries read with kernels")

    for path in missing:
        print("missing: %s (not in this checkout)" % path)
    for problem in problems:
        print("FAIL %s" % problem)
    if problems:
        print("self-test: %d of %d checks failed" % (len(problems), checked + len(problems)))
        return 1
    if missing or stubs is None:
        print("self-test: %d checks passed; what could not run is said above" % checked)
        return 2
    print("self-test: %d checks passed" % checked)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help=".so, fat binary, cubin, PTX text or .tar.xz")
    parser.add_argument("--json", action="store_true", help="one JSON object per image on stdout")
    parser.add_argument("--stubs", metavar="NVDISASM", help="disassemble with NVDISASM to find trap-only kernels")
    parser.add_argument("--stubs-arch", metavar="ARCH", help="with --stubs, disassemble entries of ARCH alone (sm_61)")
    parser.add_argument("--cross-check", metavar="CUOBJDUMP", help="compare entry counts with NVIDIA's cuobjdump")
    parser.add_argument("--self-test", action="store_true", help="check the reading on the repository's inputs")
    args = parser.parse_args()

    if args.self_test:
        return self_test(args.stubs)
    if not args.files:
        parser.print_usage()
        return 2

    status = 0
    for path in args.files:
        try:
            blobs = file_bytes(path)
        except (OSError, Bad) as e:
            print("%s: %s" % (path, e))
            status = 1
            continue
        all_images = []
        for member, data in blobs:
            lines, images = summarize_file(data, member, nvdisasm=args.stubs, only_arch=args.stubs_arch)
            for line in lines:
                print(line)
            if args.json:
                for image in images:
                    print(json.dumps(image))
            all_images.extend(images)
        if args.cross_check and not path.endswith(".tar.xz") and len(blobs) == 1:
            for line in cross_check(args.cross_check, path, all_images):
                print(line)
    return status


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/python3
"""int8_capture_aggregate.py -- assemble the final tables of the §7 captured-tensor
replay from the harness outputs. AGGREGATION ONLY: the predicate verdict (per-row
pass rates, config classes) comes from tests/gpu/forward/int8_stage0.cu `replay`
mode (the one source of truth, tests/forward/int8_slice.h kernels); this script
only joins the replay JSON with the capture population JSON and scales the
sampled mix to the full per-step call population of the generation.

Usage: int8_capture_aggregate.py REPLAY_JSON POPULATION_JSON [REPLAY2_JSON ...]
"""
import collections
import json
import sys


def main():
    replay = json.load(open(sys.argv[1]))
    pops = [json.load(open(p)) for p in sys.argv[2:]]
    pairs = replay["replay"]
    perf2 = replay.get("perf2", [])

    # --- FLOPs of each captured pair ---
    def gf(p):
        return 2.0 * p["m"] * p["n"] * p["k"] / 1e9

    # --- per (prefix, m, k, n): all sampled pairs, config per pair ---
    per_class = collections.defaultdict(lambda: {"calls": 0, "flop": 0.0})
    for p in pairs:
        c = per_class[p["cls"]]
        c["calls"] += 1
        c["flop"] += gf(p)

    # --- distinct-tensor view (exclude shared-x duplicates) ---
    uniq = collections.defaultdict(lambda: {"calls": 0, "flop": 0.0})
    for p in pairs:
        if p.get("shared"):
            continue
        c = uniq[p["cls"]]
        c["calls"] += 1
        c["flop"] += gf(p)

    # --- population: shape-class FLOPs (the ground truth of call mix) ---
    pop_calls = 0
    pop_flop = 0.0
    shape_flop = collections.Counter()
    shape_calls = collections.Counter()
    for pk in pops:
        for k, v in pk["calls"].items():
            parts = dict(p.split("=") for p in k.replace("w=", "").split() if "=" in p)
            dtype = k.split()[0]
            if dtype not in ("bfloat16", "float16"):
                continue  # population counts all calls; the gate is half-precision only
            m, kdim, n = int(parts["m"]), int(parts["k"]), int(parts["n"])
            f = 2.0 * m * n * kdim * v
            pop_calls += v
            pop_flop += f
            shape_flop[(m, kdim, n)] += f
            shape_calls[(m, kdim, n)] += v

    # --- sampled pairs grouped by shape class -> dominant config per class ---
    def cls_of(p):
        return p["cls"]

    by_shape = collections.defaultdict(lambda: collections.Counter())
    for p in pairs:
        by_shape[(p["m"], p["k"], p["n"])][cls_of(p)] += 1

    print("== sampled-pair config mix ==")
    tot_calls = sum(c["calls"] for c in per_class.values())
    tot_flop = sum(c["flop"] for c in per_class.values())
    for cls in sorted(per_class, key=lambda c: -per_class[c]["flop"]):
        c = per_class[cls]
        u = uniq.get(cls, {"calls": 0, "flop": 0.0})
        print(f"  {cls:9s} calls {c['calls']:5d} ({100*c['calls']/tot_calls:6.2f}%)  "
              f"FLOPs {c["flop"]/1e12:9.3f} TF ({100*c['flop']/tot_flop:6.2f}%)  "
              f"[distinct-tensor: {u['calls']} calls, {u['flop']/1e3:9.2f} GF]")

    print("\n== per shape class: sampled config counts vs population ==")
    for shape in sorted(by_shape, key=lambda s: -shape_flop[s]):
        m, k, n = shape
        mix = " ".join(f"{c}:{cnt}" for c, cnt in sorted(by_shape[shape].items()))
        print(f"  m={m:5d} k={k:5d} n={n:5d}: pop {shape_calls[shape]:5d} calls "
              f"{shape_flop[shape]/1e12:9.3f} TF ({100*shape_flop[shape]/pop_flop:6.2f}%)  "
              f"sampled: {mix}")

    # --- scaled verdict: assume each shape class takes its dominant sampled config ---
    print("\n== population-scaled verdict (dominant sampled config per shape class) ==")
    scaled = collections.Counter()
    scaled_flop = collections.Counter()
    for shape, mix in by_shape.items():
        dom = mix.most_common(1)[0][0]
        scaled[dom] += shape_calls[shape]
        scaled_flop[dom] += shape_flop[shape]
    tops = {"1x1": 12.63, "1x2": 9.41, "2x1": 9.41, "2x2": 4.5, "fallback": 4.5}
    agg_tops = 0.0
    for cls in sorted(scaled, key=lambda c: -scaled_flop[c]):
        est = tops.get(cls, 4.5)
        agg_tops += est * scaled_flop[cls]
        print(f"  {cls:9s} {scaled[cls]:5d} calls ({100*scaled[cls]/pop_calls:6.2f}%)  "
              f"{scaled_flop[cls]/1e12:9.3f} TF ({100*scaled_flop[cls]/pop_flop:6.2f}% of "
              f"{pop_flop/1e12:.1f} TF)  est {est} TOPS {'[>=10T]' if est >= 10 else '[<10T]'}")
    if pop_flop:
        print(f"  FLOP-weighted implied throughput: {agg_tops/pop_flop:.2f} TOPS")
    print(f"  >=10T call share: {scaled['1x1']}/{pop_calls} = "
          f"{100*scaled['1x1']/max(pop_calls,1):.2f}%")

    # --- per-step variation across sampled forwards (activation drift) ---
    fwd_by_prefix = collections.defaultdict(dict)
    for p in pairs:
        key = (p["prefix"], p["m"], p["k"], p["n"])
        fwd_by_prefix[key].setdefault(p["fwd"], set()).add(p["cls"])
    drift = {k: v for k, v in fwd_by_prefix.items()
             if len({frozenset(s) for s in v.values()}) > 1}
    print("\n== config drift across sampled forwards ==")
    if not drift:
        print("  none: every (prefix, shape) sampled at 2-3 forwards has one config")
    for k, v in sorted(drift.items()):
        print(f"  {k}: fwd->config { {f: sorted(s) for f, s in sorted(v.items())} }")

    # --- perf2 measured e2e for context ---
    print("\n== perf2 measured opt-e2e TOPS (this session) ==")
    for r in perf2:
        print(f"  {r['cfg']:9s} @ {r['shape']}: {r['opt_e2e_tops']:.2f} TOPS e2e "
              f"({r['opt_e2e_ms']:.2f} ms), IGEMM-only {r['igemm_tops']:.2f}")


if __name__ == "__main__":
    main()

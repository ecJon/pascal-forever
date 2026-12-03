"""sitecustomize: passive capture hooks for the int8-slice GEMM capture run
(docs/pascal-int8-gemm-design.md §7 captured-tensor replay; driver
tests/gpu/forward/int8_capture.py).

This file is imported automatically by `site` in EVERY interpreter whose
PYTHONPATH contains this directory -- including the multiprocessing "spawn"
scheduler children that sglang launches (runtime/launch_server.py:143 uses
mp.get_context("spawn")), which is exactly why the hook lives here and not in
the driver: a patch made in the driver would not be inherited by spawned
children, but the PYTHONPATH environment variable is.

Strictly passive: nothing here changes any value, dtype, device, shape or
call order. It wraps three functions and only reads tensors out of them:

  * torch.nn.functional.linear        -- records the per-call population
     (dtype/shape counts, one JSON) and, when an apply-level context is
     active, dumps the (x, weight) pair bit-exactly to INT8_CAPTURE_OUT;
  * GGUFLinearMethod.apply            -- sets that context around the original
     call (it knows the layer prefix, e.g. transformer_blocks.7.img_mlp.out);
  * UnquantizedLinearMethod.apply     -- same, for unquantized sglang linears.

Plain torch.nn.Linear layers (the DiT outer linears img_in, txt_in,
time_text_embed.*, modulation.1, norm_out.linear, proj_out -- GGUF-quantized
checkpoint entries dequantized ONCE at load into resident bf16 params,
gguf_dequantize_prefixes in qwen_image21.py) have no sglang method to wrap;
their calls are recorded with prefix "plain" and identified by shape. The
unique (64, 4096) weight is proj_out, the transformer's last linear, so one
such call marks one transformer forward pass (the capture's step counter).

Dump format ("raw .bin with a small header"): one text line terminated by \\n,
`V1 <dtype> <rows> <cols> <name>`, then rows*cols raw little-endian bits
(u16 for bf16/fp16 -- read with .view(torch.uint16); u32 for fp32). The
manifest.jsonl `pair` lines associate the activation (a) of a call with the
weight (b) it was multiplied by; b files are deduplicated per (prefix, shape,
dtype) so a weight is written once. plain pairs are deduplicated per shape by
INSTANCE COUNT (first N per shape) because distinct layers share shapes.

Env (set by int8_capture.sh): INT8_CAPTURE_OUT (empty: do nothing),
INT8_CAPTURE_TAG, INT8_CAPTURE_PLAN (JSON; see int8_capture.py defaults).
Capture must never alter the run: every hook body is guarded, and the only
behavior change is the hook's own synchronous host copies.
"""
import atexit
import json
import os
import sys
import threading
import time

_OUT = os.environ.get("INT8_CAPTURE_OUT", "").strip()

if _OUT:
    _TAG = os.environ.get("INT8_CAPTURE_TAG", "run").strip()
    _DEFAULT_PLAN = {
        # weight dumps: prefix regex -> dump while count under this limit
        "weight_rules": [
            ["^transformer_blocks\\.(0|31)\\.", 99],
            ["^transformer_blocks\\.15\\.(attn\\.to_q|attn\\.to_out\\.0)$", 99],
            ["^plain$", 5],  # per shape (distinct layers share shapes)
        ],
        # activation dumps: prefix regex -> transformer-forward indices. The
        # counter increments at each forward's END (at its proj_out call), so
        # during forward k (1-based) the counter reads k-1: [0, 19, 39] samples
        # the 1st, 20th and 40th transformer forwards.
        "act_rules": {
            "^transformer_blocks\\.(0|15|31)\\.(attn\\.to_q|attn\\.to_out\\.0|img_mlp\\.gate_layer|img_mlp\\.proj)$": [0, 19, 39],
            "^transformer_blocks\\.(0|31)\\.(attn\\.to_k|attn\\.to_v|img_mlp\\.out)$": [0, 39],
        },
        # fp32 pairs (the FULLOPT population): cap count and per-weight size
        "fp32_max_pairs": 10,
        "fp32_max_weight_numel": 16777216,
        # weights re-dumped at fwd >= 39 to prove dequant determinism by hash
        "verify_weight_prefixes": ["^transformer_blocks\\.0\\.attn\\.to_q$"],
    }
    try:
        _PLAN = json.loads(os.environ.get("INT8_CAPTURE_PLAN", "") or json.dumps(_DEFAULT_PLAN))
    except ValueError:
        _PLAN = _DEFAULT_PLAN

    _lock = threading.Lock()
    _population = {}
    _weights_seen = {}      # (prefix, shape, dtype) -> filename (or None)
    _plain_counts = {}      # content key -> instances dumped so far (plain role)
    _acts_pending = set()   # (prefix, fwd) already approved this forward
    _pairs = 0
    _fp32_pairs = 0
    _call_index = 0
    _fwd_index = 0
    _recent_shared = []     # (data_ptr, shape, fname): qkv/gate-up shared-x LRU
    _verify_done = set()
    _ctx = {"prefix": None, "role": None}

    def _safe_name(prefix):
        return "".join(c if (c.isalnum() or c in "._-") else "_" for c in prefix)[:60]

    def _match_limit(rules, name):
        import re
        for pat, lim in rules:
            if re.search(pat, name):
                return lim
        return 0

    def _write_bits(path, header, buf):
        with open(path, "wb") as f:
            f.write(header.encode() + b"\n")
            f.write(buf)

    def _bits(tensor, dtype):
        import torch
        t = tensor.detach()
        if dtype in ("bfloat16", "float16"):
            return t.contiguous().view(torch.uint16).cpu().numpy().tobytes()
        return t.contiguous().cpu().numpy().tobytes()

    def _flush_population():
        if not _population:
            return
        path = os.path.join(_OUT, "population-%s.json" % _TAG)
        tmp = path + ".%d.tmp" % os.getpid()
        try:
            with open(tmp, "w") as f:
                json.dump({"tag": _TAG, "pid": os.getpid(), "fwd_index": _fwd_index,
                           "calls": _population}, f)
            os.replace(tmp, path)
        except OSError:
            pass

    def _record_population(x, w):
        key = "%s m=%d k=%d n=%d w=(%d,%d) dev=%s" % (
            str(x.dtype).replace("torch.", ""),
            int(x.numel() // x.shape[-1]) if x.dim() and x.shape[-1] else 0,
            int(x.shape[-1]) if x.dim() else 0, int(w.shape[0]),
            int(w.shape[0]), int(w.shape[1]),
            "cuda" if x.is_cuda else "cpu")
        with _lock:
            _population[key] = _population.get(key, 0) + 1
            total = sum(_population.values())
        if total % 4096 == 0:
            _flush_population()

    def _plain_key(w, dtype):
        """Content-ish identity for plain linears that share shapes: shape +
        head/tail bit hash. Distinct layers (txt_in vs time vs norm_out) get
        distinct keys; the same layer across steps gets the same key."""
        import hashlib
        import torch
        flat = w.reshape(-1)
        head = flat[: min(2048, flat.numel())].view(torch.uint16).cpu().numpy().tobytes()
        tail = flat[-min(2048, flat.numel()):].view(torch.uint16).cpu().numpy().tobytes()
        h = hashlib.sha256(head + tail).hexdigest()[:16]
        return "plain|%s|%d,%d|%s" % (dtype, int(w.shape[0]), int(w.shape[1]), h)

    def _dump_pair(x, w):
        global _pairs, _fp32_pairs
        prefix = _ctx["prefix"] or "plain"
        dtype = str(x.dtype).replace("torch.", "")
        is_fp32 = dtype == "float32"
        with _lock:
            _pairs += 1
            if is_fp32:
                _fp32_pairs += 1
        import hashlib
        import re
        pkey = _plain_key(w, dtype) if prefix == "plain" else None
        shape_key = pkey or (prefix, tuple(int(v) for v in w.shape), dtype)
        wfile = None
        wdigest = None
        dump_w = True
        if is_fp32 and (_fp32_pairs > _PLAN["fp32_max_pairs"]
                        or w.numel() > _PLAN["fp32_max_weight_numel"]):
            dump_w = False
        if not is_fp32 and prefix != "plain":
            if _match_limit(_PLAN["weight_rules"], prefix) <= 0:
                dump_w = False
        with _lock:
            if shape_key in _weights_seen:
                wfile, wdigest = _weights_seen[shape_key]
                dump_w = False
        if dump_w:
            rows, cols = int(w.shape[0]), int(w.shape[1])
            name = "%s_w_%s_%s" % (_TAG, _safe_name(prefix), dtype)
            if prefix == "plain":
                # the name must be unique PER DUMPED INSTANCE (distinct plain
                # layers share shapes and would otherwise overwrite each other)
                with _lock:
                    idx = sum(_plain_counts.values())
                    _plain_counts[shape_key] = _plain_counts.get(shape_key, 0) + 1
                name += "_%dx%d_i%d" % (rows, cols, idx)
            wb = _bits(w, dtype)
            path = os.path.join(_OUT, name + ".bin")
            _write_bits(path, "V1 %s %d %d %s" % (dtype, rows, cols, prefix), wb)
            wfile = os.path.basename(path)
            wdigest = hashlib.sha256(wb).hexdigest()
            with _lock:
                _weights_seen[shape_key] = (wfile, wdigest)
            # dequant determinism: re-dump a chosen weight at a later forward
            if not is_fp32 and prefix != "plain" \
                    and _fwd_index >= 39 and (prefix,) not in _verify_done:
                for pat in _PLAN["verify_weight_prefixes"]:
                    if re.search(pat, prefix):
                        with _lock:
                            _verify_done.add((prefix,))
                        _write_bits(os.path.join(_OUT, name + "_verify.bin"),
                                    "V1 %s %d %d %s" % (dtype, rows, cols, prefix), wb)
                        break
        m = int(x.numel() // x.shape[-1])
        k = int(x.shape[-1])
        akey = (x.data_ptr(), (m, k))
        afile = None
        shared = False
        with _lock:
            for ptr, shape, fn in reversed(_recent_shared[-8:]):
                if ptr == akey[0] and shape == akey[1]:
                    afile = fn
                    shared = True
                    break
        if afile is None:
            name = "%s_a_%06d_%s" % (_TAG, _call_index, _safe_name(prefix))
            ab = _bits(x.reshape(m, k), dtype)
            path = os.path.join(_OUT, name + ".bin")
            _write_bits(path, "V1 %s %d %d %s" % (dtype, m, k, prefix), ab)
            afile = os.path.basename(path)
            with _lock:
                _recent_shared.append((akey[0], akey[1], afile))
                if len(_recent_shared) > 64:
                    del _recent_shared[:32]
        if wfile is None:
            return  # capped fp32 sample: the population file already counts it
        entry = {"t": "pair", "tag": _TAG, "pid": os.getpid(), "role": _ctx["role"] or "dit",
                 "prefix": prefix, "fwd": _fwd_index, "call": _call_index,
                 "dtype": dtype, "m": m, "k": k, "n": int(w.shape[0]),
                 "a": afile, "a_shared": shared, "b": wfile, "wdigest": wdigest}
        try:
            with open(os.path.join(_OUT, "manifest.jsonl"), "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def _should_dump(x, w):
        prefix = _ctx["prefix"]
        dtype = str(x.dtype).replace("torch.", "")
        m = int(x.numel() // x.shape[-1])
        k = int(x.shape[-1])
        if not prefix:
            # plain torch.nn.Linear: first N instances per content identity
            limit = _match_limit(_PLAN["weight_rules"], "plain")
            with _lock:
                seen = _plain_counts.get(_plain_key(w, dtype), 0)
            return seen < limit
        if dtype == "float32":
            return True  # capped in _dump_pair
        if (prefix, _fwd_index) in _acts_pending:
            return True
        import re
        for pat, fwds in _PLAN["act_rules"].items():
            if re.search(pat, prefix):
                if _fwd_index in fwds:
                    with _lock:
                        _acts_pending.add((prefix, _fwd_index))
                    return True
                return False
        return False

    def _wrap_linear(orig):
        def linear(*args, **kwargs):
            global _call_index, _fwd_index
            try:
                x = args[0] if len(args) > 0 else kwargs.get("input")
                w = args[1] if len(args) > 1 else kwargs.get("weight")
                if x is not None and w is not None and x.is_cuda \
                        and x.dim() >= 2 and w.dim() == 2 and w.shape[1] == x.shape[-1]:
                    with _lock:
                        _call_index += 1
                    # transformer-forward boundary: proj_out is the DiT's last
                    # linear and the only (64, 4096) weight in the program
                    if int(w.shape[0]) == 64 and int(w.shape[1]) == 4096:
                        with _lock:
                            _fwd_index += 1
                            _acts_pending.clear()  # per-forward approval window
                    _record_population(x, w)
                    if _should_dump(x, w):
                        _dump_pair(x, w)
            except Exception:
                pass  # capture must never alter the run
            return orig(*args, **kwargs)
        return linear

    def _wrap_apply(role):
        def deco(orig):
            def apply(self, layer, x, bias=None):
                prev = (_ctx["prefix"], _ctx["role"])
                _ctx["prefix"] = getattr(layer, "prefix", None) or prev[0]
                _ctx["role"] = role
                try:
                    return orig(self, layer, x, bias)
                finally:
                    _ctx["prefix"], _ctx["role"] = prev
            return apply
        return deco

    def _patch_when(name, fn):
        def poll():
            # sys.modules holds a module object from the moment its execution
            # starts, so a hit can precede the attributes fn needs: retry until
            # fn reports success (or the ~5 min window closes).
            for _ in range(6000):
                mod = sys.modules.get(name)
                if mod is not None:
                    try:
                        if fn(mod):
                            return
                    except Exception:
                        pass
                time.sleep(0.05)
        threading.Thread(target=poll, daemon=True).start()

    def _patch_torch(mod):
        linear = getattr(mod, "linear", None)
        if linear is None or getattr(linear, "__capture_wrapped__", False):
            return False
        wrapped = _wrap_linear(linear)
        wrapped.__capture_wrapped__ = True
        mod.linear = wrapped
        return True

    def _patch_gguf(mod):
        cls = getattr(mod, "GGUFLinearMethod", None)
        if cls is None or getattr(cls.apply, "__capture_wrapped__", False):
            return False
        cls.apply = _wrap_apply("dit")(cls.apply)
        cls.apply.__capture_wrapped__ = True
        return True

    def _patch_linear_mod(mod):
        cls = getattr(mod, "UnquantizedLinearMethod", None)
        if cls is None or getattr(cls.apply, "__capture_wrapped__", False):
            return False
        cls.apply = _wrap_apply("other")(cls.apply)
        cls.apply.__capture_wrapped__ = True
        return True

    _patch_when("torch.nn.functional", _patch_torch)
    _patch_when("sglang.multimodal_gen.runtime.layers.quantization.gguf", _patch_gguf)
    _patch_when("sglang.multimodal_gen.runtime.layers.linear", _patch_linear_mod)
    atexit.register(_flush_population)

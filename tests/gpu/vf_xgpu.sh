#!/bin/bash
# The layer's cross-GPU copy pipeline (P1b: vf-xgpu's dma-buf windows behind the proxy's memcpy
# hooks) on the machine's two cards, where the mechanism is hardware-proven
# (docs/pascal-peer-dma-probe.md, a GTX 1070 and an RTX 3060). The checks, all of one CUDA
# program (tests/gpu/xgpu_memcpy.c, host code only):
#   check   under the layer: every cross-device copy form, both directions, byte-exact, and the
#           layer says the pipeline is engaged and names the copies it carried;
#   check-safe  with VF_SAFE=1 (exactly 1): byte-exact the same, the pipeline said not engaged;
#   check-disable  with VF_XGPU_DISABLE=1: byte-exact the same (the fallback path, which is what
#           a machine without the pipeline's prerequisites gets);
#   check-ctx   copies whose pointers live in non-primary contexts (the layer's pipeline runs in
#           its own primary contexts): byte-exact, whatever the driver decides about the foreign
#           pointers, which the program reports;
#   trace-fallback  one of each copy form with the pipeline disabled, under VF_TRACE_MEMCPY: the
#           entries each form reaches, and the whole thing arrives (the suite's record of the
#           entry facts, and the hook-forward path exercised);
#   bench   the same-device hot path, 2x10^6 4 KiB cudaMemcpyAsync, under the layer and without
#           it: the per-call cost of the hook's attribution, said, not asserted.
#   tests/gpu/vf_xgpu.sh
# Exit status: 0 PASS, 1 FAIL, 2 missing prerequisite or wrong GPUs.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
out=${VF_OUT:-$VF_TEST_ROOT}
work=$out/xgpu
logs=$out/logs/xgpu
missing() { echo "missing: $*"; exit 2; }

command -v nvidia-smi >/dev/null 2>&1 || missing "nvidia-smi"
# The machine the mechanism is proven on: two GPUs visible, and the patched nvidia_drm's
# parameter file there (existence only; docs/pascal-peer-dma-probe.md step 3.8). Fewer or more
# GPUs, or the stock module: not this suite's machine (exit 2, as the probe suite does).
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null) || missing "GPU list"
[ "$(echo "$gpus" | wc -l)" -ge 2 ] || missing "two GPUs (found: $(echo $gpus | tr '\n' ' '))"
[ -f /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf ] \
    || missing "the patched nvidia_drm (peer_vidmem_dmabuf parameter file; the suite would only test the driver's staging)"
ls /dev/dri/renderD* >/dev/null 2>&1 || missing "DRM render nodes"
echo "GPUs: $(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | tr '\n' ' ')"

[ -x "$W/dist/lib/libcuda.so.1" ] || missing "dist/ build (scripts/build.sh)"
T=$W/toolkits/cuda-12.9.2
[ -d "$T/lib" ] || missing "the CUDA 12.9.2 toolkit (scripts/fetch-all.sh)"
command -v gcc >/dev/null || missing gcc

mkdir -p "$work" "$logs"
bin=$work/xgpu_memcpy
# Host code only: gcc with the toolkit's runtime library; the driver library is taken at run
# time from the library path (the layer's where it is first there).
[ -x "$bin" ] && [ "$bin" -nt "$W/tests/gpu/xgpu_memcpy.c" ] \
    || gcc -std=c11 -O2 -Wall -Wextra -Werror -I"$T/include" -o "$bin" \
        "$W/tests/gpu/xgpu_memcpy.c" -L"$T/lib" -lcudart -L"$W/dist/lib" -l:libcuda.so.1 || exit 2

# The two cards, PCI order: device 0 is the GPU the layer targets on this machine (the 1070),
# device 1 the later one. Every case runs with exactly these two visible.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1

case_run() {  # case_run NAME EXPECT-ENGAGED: the check mode under the layer, its output in $log
    local name=$1 want_engaged=$2 ok=1
    log=$logs/$name.log
    if ! "$W/scripts/vf" "$bin" check >"$log" 2>&1; then
        echo "FAIL $name: xgpu_memcpy check did not pass (see $log)"
        grep -E "MISMATCH|WRONG|error|ERROR" "$log" | head -8 || true
        return 1
    fi
    if ! grep -q "xgpu-memcpy check: all 8 forms byte-exact" "$log"; then
        echo "FAIL $name: the program's verdict line is not the all-exact one"
        ok=0
    fi
    local engaged=$(grep -c "cross-GPU copy pipeline engaged" "$log")
    local not_engaged=$(grep -c "cross-GPU copy pipeline not engaged" "$log")
    if [ "$want_engaged" = yes ]; then
        [ "$engaged" -ge 1 ] || { echo "FAIL $name: the layer does not say the pipeline is engaged"; ok=0; }
        [ "$not_engaged" = 0 ] || { echo "FAIL $name: the layer says the pipeline is not engaged"; ok=0; }
        # The per-copy proof: the trace names the copies the pipeline carried (PeerAsync both
        # ways, the sync forms, the async form: the cross-device ones of the eight).
        local carried=$(grep -c "cross-GPU pipeline carried" "$log")
        [ "$carried" -ge 8 ] || { echo "FAIL $name: the trace says $carried copies were carried, 8 or more expected"; ok=0; }
    else
        [ "$engaged" = 0 ] || { echo "FAIL $name: the layer says the pipeline is engaged"; ok=0; }
        [ "$not_engaged" -ge 1 ] || { echo "FAIL $name: the layer does not say why the pipeline is not engaged"; ok=0; }
    fi
    if [ "$ok" = 1 ]; then echo "PASS  $name"; else return 1; fi
}

fail=0
# The pipeline engaged, byte-exact, and the trace of the carried copies in the log.
export VF_LOG_LEVEL=2 VF_TRACE_MEMCPY=1
case_run check-vf yes || fail=1
# Safe mode: the layer forwards every copy, and says so once.
export VF_SAFE=1
case_run check-safe no || fail=1
unset VF_SAFE VF_TRACE_MEMCPY
# The opt-out, and with it the fallback path a machine without the prerequisites takes: the
# driver's own copies (its host-staging detour), byte-exact.
export VF_XGPU_DISABLE=1
case_run check-disable no || fail=1
unset VF_XGPU_DISABLE

# Pointers of non-primary contexts: the pipeline's legs run in the layer's own primary contexts,
# so the driver's answer about foreign pointers decides whether the pipeline can carry such a
# copy; the program reports the answer and demands byte-exact results either way.
log=$logs/check-ctx.log
if env VF_LOG_LEVEL=2 VF_TRACE_MEMCPY=1 "$W/scripts/vf" "$bin" ctx >"$log" 2>&1 \
    && grep -q "CTX cuMemcpyPeerAsync non-primary source" "$log" \
    && ! grep -q "MISMATCH" "$log" \
    && ! grep -q "check(s) came back wrong" "$log"; then
    refused=$(grep -c "the driver refused it" "$log")
    if [ "$refused" -gt 0 ]; then
        echo "PASS  check-ctx (byte-exact; note: the driver refused $refused of the foreign-pointer carries, and the layer forwarded them, as designed: the finding is on the record in $log)"
    else
        echo "PASS  check-ctx (byte-exact; the driver took the foreign pointers, the pipeline carried them)"
    fi
else
    echo "FAIL check-ctx: a non-primary-context copy came back wrong (see $log)"
    grep -E "MISMATCH|refused|wrong" "$log" | head -8 || true
    fail=1
fi

# A copy of a capturing stream (P1c): the layer composes it into the program's graph as its own
# two carries (both capture modes, GLOBAL and THREAD_LOCAL), the graph replays byte-exact, and
# the trace names the composed copies.
log=$logs/check-capture.log
if env VF_LOG_LEVEL=2 VF_TRACE_MEMCPY=1 "$W/scripts/vf" "$bin" capture >"$log" 2>&1 \
    && grep -q "CAPTURE ok" "$log" \
    && [ "$(grep -c "CAPTURE mode=.* replay=[01] ok" "$log")" -eq 4 ] \
    && [ "$(grep -c "cross-GPU pipeline composed into the program's capture" "$log")" -ge 4 ]; then
    composed=$(grep -c "cross-GPU copies under capture are composed" "$log")
    echo "PASS  check-capture (the captured cross-device copy is composed into the graph in both capture modes, byte-exact on every replay${composed:+, engagement said once})"
else
    echo "FAIL check-capture: a captured cross-device copy did not compose into the graph or did not land byte-exact (see $log)"
    grep -E "MISMATCH|WRONG|CAPTURE|composed|forwarded" "$log" | head -8 || true
    fail=1
fi

# An explicit driver-API graph whose memcpy nodes are cross-device (P1c): the one-window node is
# rewritten to the window pipeline and lands byte-exact on both replays (with the source
# rewritten between them), the over-one-window nodes are left to the driver (the boundary
# once-line) and still byte-exact, and the mixed graph's upstream edge is carried onto the
# rewrite's crossing (its launch is not exercised: the driver's own execution of dependent-pair
# graphs after prior cross-device exec cycles proved unreliable -- see the program's note).
log=$logs/check-graph.log
if env VF_LOG_LEVEL=2 VF_TRACE_MEMCPY=1 "$W/scripts/vf" "$bin" graph >"$log" 2>&1 \
    && grep -q "GRAPH ok" "$log" \
    && [ "$(grep -c "GRAPH case=.* ok" "$log")" -eq 4 ] \
    && grep -q "are rewritten to the" "$log" \
    && grep -q "larger than one window" "$log"; then
    echo "PASS  check-graph (the one-window node is rewritten to the pipeline and byte-exact on both replays, the over-one-window nodes are left to the driver and still byte-exact, the mixed graph's edge is carried onto the crossing)"
else
    echo "FAIL check-graph: an explicit cross-device graph did not rewrite or did not land byte-exact (see $log)"
    grep -E "MISMATCH|WRONG|GRAPH|rewritten|larger" "$log" | head -8 || true
    fail=1
fi

# The entries, as the fallback path sees them (the record of what each copy form reaches when
# every call forwards; the study's facts, kept in the suite's logs): every form whole, and the
# trace in the log naming the entries.
log=$logs/trace-fallback.log
if env VF_XGPU_DISABLE=1 VF_LOG_LEVEL=2 VF_TRACE_MEMCPY=1 "$W/scripts/vf" "$bin" trace >"$log" 2>&1 \
    && grep -q "TRACE done: every form arrived whole" "$log" \
    && [ "$(grep -c '] trace cu' "$log")" -ge 10 ]; then
    echo "PASS  trace-fallback (10 or more copies traced to their entries; the log is the record: $log)"
else
    echo "FAIL trace-fallback: a copy form did not arrive or was not traced (see $log)"
    grep -E "MISMATCH|TRACE" "$log" | head -8 || true
    fail=1
fi

# The same-device hot path, measured: 2x10^6 4 KiB same-device cudaMemcpyAsync under the layer
# and without it (the same library path, the layer's directory first or absent: the comparison
# is the layer's presence alone), three alternating rounds because the machine's desktop keeps
# the variance honest. The difference is the hook's (two cuPointerGetAttribute reads and the
# entry's jump); it is said, not asserted -- a timing assert is flakier than the thing it guards.
for round in 1 2 3; do
    boff=$(LD_LIBRARY_PATH="$T/lib" "$bin" bench 2>"$logs/bench-off.err" | grep "^bench" || true)
    bon=$(LD_LIBRARY_PATH="$W/dist/lib:$T/lib" VF_LOG_LEVEL=0 "$bin" bench 2>"$logs/bench-on.err" | grep "^bench" || true)
    if [ -z "$boff" ] || [ -z "$bon" ]; then
        echo "FAIL bench: a bench run did not report (round $round)"
        head -3 "$logs/bench-off.err" "$logs/bench-on.err" 2>/dev/null || true
        fail=1
        continue
    fi
    moff=$(echo "$boff" | sed -n 's/.*median=\([0-9]*\).*/\1/p')
    mon=$(echo "$bon" | sed -n 's/.*median=\([0-9]*\).*/\1/p')
    echo "bench round $round, same-device hook overhead: $((mon - moff)) ns/call (median $moff without the layer, $mon with it)"
done

if [ "$fail" = 0 ]; then
    echo "PASS vf_xgpu: under the layer every cross-device copy form is byte-exact with the pipeline engaged (the trace names the copies it carried), VF_SAFE=1 and VF_XGPU_DISABLE=1 hand every copy to the driver byte-exact and say so once, the copies whose pointers live in non-primary contexts come back right (the driver's answer about the foreign pointers on the record), the captured copies are composed into the program's graphs and replay byte-exact in both capture modes, the explicit cross-device graphs are rewritten within one window and left to the driver past it (all byte-exact), the trace of the fallback names the entry each form reaches, and the same-device bench says what the hook's attribution costs"
else
    echo "FAIL vf_xgpu: one or more checks failed (logs in $logs)"
fi
exit $fail

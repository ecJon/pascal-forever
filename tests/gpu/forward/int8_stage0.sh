#!/bin/bash
# Stage-0 harness for the adaptive int8-slice GEMM design (docs/pascal-int8-gemm-design.md §7/§8):
# builds tests/gpu/forward/int8_stage0.cu with the CUDA 12.9.2 nvcc of toolkits/ (the toolkit whose
# cuBLASLt the layer forwards to on Pascal) and runs it on the GPU WITHOUT the vf layer — raw
# hardware plus the CUDA 12.9 cuBLASLt, which is exactly the IGEMM the shim would reach. The build
# is sm_61 machine code PLUS retained compute_61 PTX (the stage-0 decision; verified with
# cuobjdump — the machine-code-only rule of scripts/build-bf16-kernels.sh is for the checked-in
# runtime fatbin, not for test binaries). The harness prints the §3 claim table, the
# per-distribution window pass rates, per-config TOPS against the FP32 SGEMM baseline, and the
# cuBLASLt refusal surface. Exit status 1 on any failed claim, 2 on build errors, 3 when
# NEGATIVE=1 was set and the harness failed to detect its own injected corruption.
#   tests/gpu/forward/int8_stage0.sh [GPU] [mode...] [--json PATH]
# GPU is the PCI-order index (default 0); the rest of the arguments pass through to the harness
# (modes: all | claims | perf | perf2 | probe | selftest | replay DIR — replay runs the §3.2
# predicate over a capture from tests/gpu/forward/int8_capture.sh, §7 protocol).
# Toolkit override: INT8_STAGE0_TOOLKIT.
# OPT=1 (stage 1) makes the claims check the optimized kernels; perf2 times naive vs optimized.
# NEGATIVE=1 runs the harness's negative control: it corrupts the 1x2 cross term and must detect
# the corruption itself (the proof that its checks can fail).
set -uo pipefail
W=$(cd "$(dirname "$0")"/../../.. && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
T=${INT8_STAGE0_TOOLKIT:-$W/toolkits/cuda-12.9.2}
NVCC=$T/bin/nvcc
[ -x "$NVCC" ] || { echo "int8_stage0: no CUDA 12.9.2 nvcc at $NVCC (set INT8_STAGE0_TOOLKIT)" >&2; exit 2; }
out=${VF_OUT:-$VF_TEST_ROOT}
mkdir -p "$out/bin" "$out/logs"
bin=$out/bin/int8_stage0
src=$W/tests/gpu/forward/int8_stage0.cu

if [ ! -x "$bin" ] || [ "$src" -nt "$bin" ]; then
    "$NVCC" -O2 -std=c++17 -fmad=false -Wno-deprecated-gpu-targets \
        -gencode arch=compute_61,code=[sm_61,compute_61] \
        -Xcompiler "-ffp-contract=off -Wall -Werror" \
        -Xlinker -rpath -Xlinker "$T/lib" \
        -I"$T/include" -L"$T/lib" \
        -o "$bin" "$src" -lcudart -lcublasLt -lcublas || { echo "FAIL  build of int8_stage0"; exit 2; }
fi
# sm_61 machine code present, and the compute_61 PTX kept (this is deliberate for stage 0: the
# same source builds and runs on any later driver; the no-PTX rule governs the runtime fatbin).
# cuobjdump names the retained PTX section after its target (sm_61.ptx), not "compute_61".
elfs=$("$T/bin/cuobjdump" -lelf "$bin")
ptxs=$("$T/bin/cuobjdump" -lptx "$bin")
echo "$elfs" | grep -q 'sm_61' || { echo "FAIL  no sm_61 machine code in $bin:"; echo "$elfs"; exit 2; }
echo "$ptxs" | grep -q '.ptx' || { echo "FAIL  compute_61 PTX not retained in $bin:"; echo "$ptxs"; exit 2; }
echo "built $bin (sm_61 SASS, compute_61 PTX retained)"

GPU=0
case "${1:-}" in
    ''|*[!0-9]*) : ;;  # not an index: leave the arguments to the harness
    *) GPU=$1; shift ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU

log=$out/logs/int8-stage0.log
LD_LIBRARY_PATH="$T/lib" "$bin" --json "$out/logs/int8-stage0.json" "$@" >"$log" 2>&1
status=$?
cat "$log"
if [ "$status" = 0 ] && grep -q '^ok int8-stage0' "$log"; then
    echo "PASS  int8-stage0 (log: $log; JSON: $out/logs/int8-stage0.json)"
    exit 0
fi
if [ "$status" = 3 ]; then
    echo "FAIL  int8-stage0 negative control not detected (log: $log)"
else
    echo "FAIL  int8-stage0 (exit status $status; log: $log)"
fi
exit "$status"

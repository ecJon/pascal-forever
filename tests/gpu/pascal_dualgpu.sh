#!/bin/bash
# Kernel lookups of one process on two GPUs, where the machine has the GPU the layer targets (a
# GTX 1070, VF_DEVICE_SM=61) and a later card (an RTX 3060, sm_86) beside it. The image is
# tests/kernels/k_dualgpu.cu: one fat binary with machine code for sm_75 and sm_86 and the PTX for
# compute_75, a CUDA 13 wheel's library, whose `later_only` and `later_trap` are the diagnostic
# stub and the trap in the sm_75 code and compute on the sm_86 one. One cuLibraryLoadData (a
# library is loaded once for the whole process), then the same-name lookup in each context: on the
# 3060 every kernel is given, launches it, and writes the host's exact values, refused by nothing;
# on the 1070 the stubs are given at the lookup, their launches are refused with 218 (the line of
# each, once), the context goes on, and scale_all runs and is right. Enumerations say three
# kernels on both GPUs. The module path (each context loads the image) is answered the same way.
# Cold cache and warm. The library of tests/kernels/k_tc_dualgpu.cu, whose entries nvcc
# -compress-mode=size compressed, is loaded as a wheel's library is: on the 3060 both its kernels
# run its own sm_86 code; on the 1070 the tensor-core kernel is refused at the lookup and
# scale_all runs (without the refusal the compiler refuses the whole module there).
#
#   tests/gpu/pascal_dualgpu.sh
# Exit status: 0 PASS, 1 FAIL, 2 missing prerequisite or wrong GPUs.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
. "$W/tests/gpu/kernel-log.sh"
. "$W/tests/gpu/cache.sh"
vf_clear_settings
out=${VF_OUT:-$VF_TEST_ROOT}
work=$out/pascal-dualgpu
logs=$out/logs/pascal-dualgpu
missing() { echo "missing: $*"; exit 2; }

command -v nvidia-smi >/dev/null 2>&1 || missing "nvidia-smi"
# The GPUs the suite is of: one of compute capability 6.1 (the layer's target here) and one of
# another; both visible to the process, which picks them by what the driver answers.
caps=$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader 2>/dev/null) || missing "GPU list"
target=$(echo "$caps" | awk -F', ' '$2 + 0 == 6.1 {print $1; exit}')
others=$(echo "$caps" | awk -F', ' '$2 + 0 != 6.1 {print $1}' | tr '\n' ' ')
[ -n "$target" ] || missing "a GPU of compute capability 6.1"
[ -n "$others" ] || missing "a GPU of another compute capability beside it"
echo "GPUs: $target of 6.1, $others of another architecture"
gputarget=$target gpuothers=$others
unset caps target others

[ -x "$W/dist/lib/libcuda.so.1" ] || missing "dist/ build (scripts/build.sh)"
[ -f "$W/tests/kernels/k_dualgpu.135.sm75-sm86.fatbin" ] || missing "$W/tests/kernels/k_dualgpu.135.sm75-sm86.fatbin"
[ -f "$W/tests/kernels/k_tc_dualgpu.135.sm75-sm86.compressed.fatbin" ] || missing "$W/tests/kernels/k_tc_dualgpu.135.sm75-sm86.compressed.fatbin"
command -v gcc >/dev/null || missing gcc

mkdir -p "$work" "$logs"
bin=$work/test_dualgpu
[ -x "$bin" ] && [ "$bin" -nt "$W/tests/kernels/test_dualgpu.c" ] || gcc -O2 -Wall -o "$bin" "$W/tests/kernels/test_dualgpu.c" -ldl || exit 2
tcbin=$work/test_dualgpu_tc
[ -x "$tcbin" ] && [ "$tcbin" -nt "$W/tests/kernels/test_dualgpu_tc.c" ] || gcc -O2 -Wall -o "$tcbin" "$W/tests/kernels/test_dualgpu_tc.c" -ldl || exit 2

export VF_DEVICE_SM=61
export VF_LOG_LEVEL=1

xids() { kernel_log | grep -c Xid; }

run() {  # run NAME INTERFACE: the case, its output in $log
    local name=$1 interface=$2 before
    log=$logs/$name.log
    before=$(xids)
    DRVRUN_LIBCUDA=$W/dist/lib/libcuda.so.1 "$bin" "$W/tests/kernels/k_dualgpu.135.sm75-sm86.fatbin" "$interface" >"$log" 2>&1
    local status=$?
    if [ -n "$kernel_log_source" ]; then
        echo "lines with Xid in the kernel's log ($kernel_log_source): $before before, $(xids) after" >>"$log"
    else
        echo "no Xid line more (the kernel's log cannot be read here)" >>"$log"
    fi
    return $status
}

fail=0
case_run() {  # case_run NAME INTERFACE: ALL CHECKS PASSED, one line of each stub, nothing refused
    local name=$1 interface=$2
    if ! run "$name" "$interface"; then
        echo "FAIL $name: test_dualgpu did not pass all its checks"
        grep -E "WRONG|missing" "$log" | head -8 || true
        fail=1
        return
    fi
    # The stubs of the sm_75 code are refused from the 1070's context only: one line of each, and
    # no refusal a second time ("another kernel of this name") nor of the other kind.
    if [ "$(grep -c "its body prints a diagnostic and then traps" "$log")" != 1 ] \
        || [ "$(grep -c "its body is a trap and nothing else" "$log")" != 1 ] \
        || grep -q "another kernel of this name" "$log" \
        || grep -q "cannot run on this GPU and is not given to the program" "$log"; then
        echo "FAIL $name: the lines of the stubs are not one of each, refused from the 1070 alone"
        grep -E "its body|cannot run|another kernel" "$log" | head -6 || true
        fail=1
        return
    fi
    local xids_line
    xids_line=$(grep "lines with Xid in the kernel's log" "$log" | tail -1)
    if [ -n "$xids_line" ]; then
        local before after
        before=$(echo "$xids_line" | sed -E 's/.*: ([0-9]+) before, .*/\1/')
        after=$(echo "$xids_line" | sed -E 's/.*before, ([0-9]+) after/\1/')
        if [ "$before" != "$after" ]; then
            echo "FAIL $name: an Xid line was added to the kernel's log ($xids_line)"
            fail=1
            return
        fi
        echo "      $xids_line"
    fi
    echo "PASS  $name"
}

case_run library library
VF_LAZY=0 case_run library-lazy-off library
case_run module module

# A warm cache serves the same: the two library runs again in one cache directory.
export VF_PROXY_CACHE="$work/cache"
case_run library-warm-cache library
case_run library-warm-cache-again library
unset VF_PROXY_CACHE

# The library of tests/kernels/k_tc_dualgpu.cu, compressed as `nvcc -compress-mode=size` compresses
# the entries of a CUDA 13 wheel's library: the entries of the other card survive the adaptation, and
# on the Pascal GPU the kernel with the tensor-core product is refused at the lookup (the layer's own
# refusal: such a GPU cannot compile the instruction), so the module the driver compiles there is
# usable whole -- `scale_all` runs after the refusal, where without the layer's refusal the compiler
# refuses the whole module (every kernel answers 218, "a PTX JIT compilation failed"). On the 3060
# both kernels run its own sm_86 code and write the host's values exactly.
run_tc() {  # run_tc NAME: the tc case, its output in $log
    local name=$1 before
    log=$logs/$name.log
    before=$(xids)
    DRVRUN_LIBCUDA=$W/dist/lib/libcuda.so.1 "$tcbin" "$W/tests/kernels/k_tc_dualgpu.135.sm75-sm86.compressed.fatbin" >"$log" 2>&1
    local status=$?
    if [ -n "$kernel_log_source" ]; then
        echo "lines with Xid in the kernel's log ($kernel_log_source): $before before, $(xids) after" >>"$log"
    else
        echo "no Xid line more (the kernel's log cannot be read here)" >>"$log"
    fi
    return $status
}
if ! run_tc tc-compressed-library; then
    echo "FAIL tc-compressed-library: test_dualgpu_tc did not pass all its checks"
    grep -E "WRONG|missing" "$log" | head -8 || true
    fail=1
elif [ "$(grep -c "cannot run on this GPU and is not given to the program" "$log")" != 1 ] \
    || ! grep -q "no sequence for a GPU without tensor cores" "$log"; then
    echo "FAIL tc-compressed-library: the refusal of the tensor-core kernel is not the layer's own, said once"
    grep -E "cannot run|no sequence" "$log" | head -6 || true
    fail=1
else
    xids_line=$(grep "lines with Xid in the kernel's log" "$log" | tail -1)
    if [ -n "$xids_line" ]; then
        before=$(echo "$xids_line" | sed -E 's/.*: ([0-9]+) before, .*/\1/')
        after=$(echo "$xids_line" | sed -E 's/.*before, ([0-9]+) after/\1/')
        if [ "$before" != "$after" ]; then
            echo "FAIL tc-compressed-library: an Xid line was added to the kernel's log ($xids_line)"
            fail=1
        fi
    fi
    [ "$fail" != 0 ] || echo "PASS  tc-compressed-library"
fi

# The library of tests/kernels/k_memmodel.cu, compressed as a wheel's is: its kernels hold the
# instructions that came with the memory-consistency model of sm_70 (`st.relaxed.gpu`,
# `ld.relaxed.gpu`, `atom.add.release.gpu`, `ld.acquire.gpu`, `nanosleep`). On the 3060 both run
# its own sm_86 code; on the 1070 the layer lowers them (`docs/emulations.md`, "The
# memory-consistency model on a GPU below Volta") and both kernels run the lowered PTX, refused
# by nothing, and write the host's exact values -- where without the lowering the compiler
# refuses the whole module there (every kernel answers 218, "a PTX JIT compilation failed"; the
# host check of the same lowering is tests/ptxas-sm61.sh).
mmbin=$work/test_memmodel
[ -x "$mmbin" ] && [ "$mmbin" -nt "$W/tests/kernels/test_memmodel.c" ] || gcc -O2 -Wall -o "$mmbin" "$W/tests/kernels/test_memmodel.c" -ldl || exit 2
[ -f "$W/tests/kernels/k_memmodel.135.sm75-sm86.compressed.fatbin" ] || missing "$W/tests/kernels/k_memmodel.135.sm75-sm86.compressed.fatbin"
run_mm() {  # run_mm NAME: the memory-model case, its output in $log
    local name=$1 before
    log=$logs/$name.log
    before=$(xids)
    DRVRUN_LIBCUDA=$W/dist/lib/libcuda.so.1 "$mmbin" "$W/tests/kernels/k_memmodel.135.sm75-sm86.compressed.fatbin" >"$log" 2>&1
    local status=$?
    if [ -n "$kernel_log_source" ]; then
        echo "lines with Xid in the kernel's log ($kernel_log_source): $before before, $(xids) after" >>"$log"
    else
        echo "no Xid line more (the kernel's log cannot be read here)" >>"$log"
    fi
    return $status
}
if ! run_mm memory-model-library; then
    echo "FAIL memory-model-library: test_memmodel did not pass all its checks"
    grep -E "WRONG|missing" "$log" | head -8 || true
    fail=1
elif grep -q "a PTX JIT compilation failed" "$log"; then
    echo "FAIL memory-model-library: the module of the memory-model kernels did not compile on the Pascal GPU"
    fail=1
else
    xids_line=$(grep "lines with Xid in the kernel's log" "$log" | tail -1)
    if [ -n "$xids_line" ]; then
        before=$(echo "$xids_line" | sed -E 's/.*: ([0-9]+) before, .*/\1/')
        after=$(echo "$xids_line" | sed -E 's/.*before, ([0-9]+) after/\1/')
        if [ "$before" != "$after" ]; then
            echo "FAIL memory-model-library: an Xid line was added to the kernel's log ($xids_line)"
            fail=1
        fi
    fi
    [ "$fail" != 0 ] || echo "PASS  memory-model-library"
fi

# A library whose image is machine code alone (a bare sm_80 cubin, what CUDA 12.9's cuBLAS loads
# for a bf16 kernel family): tests/kernels/k_tc80.135.sm80.cubin, k_tc_dualgpu.cu compiled for
# sm_80. The adaptation for the 1070 lifts `scale_all` and refuses `tc_product` there (218, the
# layer's own line, said once); the machine code must stay beside what replaces it, so that the
# 3060 is given both kernels and runs its own code -- where the machine code is dropped, the
# lookup of `tc_product` fails on the 3060 (500), and a caller (the cuBLAS heuristic) answers an
# internal error to the program.
[ -f "$W/tests/kernels/k_tc80.135.sm80.cubin" ] || missing "$W/tests/kernels/k_tc80.135.sm80.cubin"
c80bin=$work/test_cubin80
[ -x "$c80bin" ] && [ "$c80bin" -nt "$W/tests/kernels/test_cubin80.c" ] || gcc -O2 -Wall -o "$c80bin" "$W/tests/kernels/test_cubin80.c" -ldl || exit 2
log=$logs/cubin80-library.log
if DRVRUN_LIBCUDA=$W/dist/lib/libcuda.so.1 "$c80bin" "$W/tests/kernels/k_tc80.135.sm80.cubin" >"$log" 2>&1; then
    if [ "$(grep -c "its machine code cannot be lifted to PTX" "$log")" -lt 1 ] \
        || grep -q "a PTX JIT compilation failed" "$log"; then
        echo "FAIL cubin80-library: the refusal of the tensor-core kernel is not the layer's own, said once"
        grep -E "cannot be lifted|JIT compilation" "$log" | head -6 || true
        fail=1
    else
        echo "PASS  cubin80-library"
    fi
else
    echo "FAIL cubin80-library: test_cubin80 did not pass all its checks"
    grep -E "WRONG|missing" "$log" | head -8 || true
    fail=1
fi

# cuBLAS bf16 GEMMs of one process on both cards (tests/gpu/forward/bf16-dual.c, through the
# bf16tc forwarding libraries: CUDA 13 callers are served by them, and what they do not serve is
# forwarded to CUDA 12.9's cuBLAS). On the 1070 the fp32 SGEMM path serves the in-bounds shapes
# and the forwarded ones come back from 12.9; on the 3060 every call is forwarded and must come
# back from its own kernels -- the shapes below the fp32 path's rule (the token dimension of a
# server's first request) are what picked the kernels whose image is a bare sm_80 cubin, where
# the dropped machine code ended the call with an internal error. Both results are compared with
# an fp64 reference on the host, and both orders of the two cards run.
T12=$W/toolkits/cuda-12.9.2
bf16bin=$work/bf16-dual
[ -x "$bf16bin" ] && [ "$bf16bin" -nt "$W/tests/gpu/forward/bf16-dual.c" ] || gcc -O2 -Wall -I"$T12/include" \
    -o "$bf16bin" "$W/tests/gpu/forward/bf16-dual.c" -L"$T12/lib" -L"$W/dist/forward/bf16tc" \
    -Wl,--no-as-needed -l:libcublas.so.13 -l:libcublasLt.so.13 -lcudart -lm || exit 2
for order in target-first other-first; do
    log=$logs/cublas-bf16-$order.log
    if env -u VF_SAFE -u VF_BF16_FP32_GEMM CUDA_DEVICE_ORDER=PCI_BUS_ID \
        CUDA_VISIBLE_DEVICES="$gputarget,$gpuothers" VF_DEVICE_SM=61 VF_LOG_LEVEL=1 \
        "$W/scripts/vf" "$bf16bin" "$order" >"$log" 2>&1 && grep -q "^ok bf16-dual" "$log"; then
        echo "PASS  cublas-bf16-$order"
    else
        echo "FAIL cublas-bf16-$order: a bf16 GEMM failed or came back wrong (see $log)"
        grep -E "FAIL|status|WRONG" "$log" | head -8 || true
        fail=1
    fi
done

if [ "$fail" = 0 ]; then
    echo "PASS pascal_dualgpu: on the 3060 the library's own sm_86 kernels are given and run (values of the host), refused by nothing; on the 1070 the stubs of the sm_75 code are given at the lookup and refused (218) at the launch, one line of each; module and library, cold and warm; the compressed library of k_tc_dualgpu.cu keeps the other card's entries and its tensor-core kernel is refused on the 1070 with the rest of it running; the compressed library of k_memmodel.cu runs on both GPUs, its memory-model instructions lowered for the 1070, its values the host's; the machine code of a library whose image is one sm_80 cubin is kept beside the lifted PTX (the 3060 runs its own tc_product, the 1070 gets the lift and the refusal), and cuBLAS bf16 GEMMs of one process return from both cards (fp32-widened on the 1070, the 3060's own kernels), their values the fp64 reference's"
else
    echo "FAIL pascal_dualgpu: one or more checks failed (logs in $logs)"
fi
exit $fail

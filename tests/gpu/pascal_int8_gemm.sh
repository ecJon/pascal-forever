#!/bin/bash
# GPU correctness and negative-control test for the Pascal (sm_61) adaptive int8-slice path
# (VF_INT8_GEMM, off by default; docs/pascal-int8-gemm-design.md), built against the test runtime
# (-DVF_BF16_TEST) so the runtime's counters are verified on the real GPU, plus end-to-end plain
# `vf` launcher checks. Every served call is compared bit for bit against the host replica of the
# path's arithmetic (the file's header says what that covers); runs on the GTX 1070.
set -euo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
T12=$W/toolkits/cuda-12.9.2
fwd=$W/dist/forward
rt=$W/crates/vf-fwdgen/bf16tc
out=${VF_OUT:-/tmp/vf-pascal-int8-test}
mkdir -p "$out/bin" "$out/bf16-test"

cp "$fwd/bf16tc/libcublas.so.13" "$fwd/bf16tc/libcublasLt.so.13" "$out/bf16-test/"
gcc -shared -fPIC -O2 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Werror -fvisibility=hidden -DVF_BF16_TEST \
    -Wa,-I"$rt" -o "$out/bf16-test/libvf_cublas_bf16.so" "$rt/runtime.c" "$rt/kernels.S" \
    -Wl,-soname,libvf_cublas_bf16.so -Wl,-z,defs -ldl -lpthread

# -ffp-contract=off: the test's host replica of the pinned fp64 epilogue must round where the
# kernels round (the kernels are built -fmad=false).
gcc -O2 -ffp-contract=off -Wall -Wno-deprecated-declarations -I"$T12/include" -o "$out/bin/bf16-int8" \
    "$W/tests/gpu/forward/bf16-int8.c" \
    -L"$out/bf16-test" -L"$T12/lib" -Wl,--no-as-needed -l:libcublas.so.13 -l:libcublasLt.so.13 \
    -lcudart -ldl -lm -lpthread

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${1:-0}
run_case() {
    local label=$1; shift
    echo "=== $label ==="
    env -u VF_INT8_GEMM -u VF_INT8_ERR_BUDGET -u VF_SAFE -u EXPECT_SERVED EXPECT_COUNTERS=1 \
        LD_LIBRARY_PATH="$W/dist/lib:$out/bf16-test:$fwd:$T12/lib" "$@" "$out/bin/bf16-int8"
}

# 1. Adaptive at the default budget 2^-14: every served call bit-exact against the replica, every
#    random-data call served as 2x2, every bound honored.
run_case "adaptive, default budget (served)" VF_INT8_GEMM=adaptive VF_LOG_LEVEL=2

# 2. The aggressive budget 2^-7: the replica's decision whatever it is (rows over the one-segment
#    budget keep their side at two segments).
run_case "adaptive, budget 2^-7" VF_INT8_GEMM=adaptive VF_INT8_ERR_BUDGET=2^-7 VF_LOG_LEVEL=2

# 3. Budget 0, the exact policy: exact data serves bit for bit, random data is declined to the fp32 path.
run_case "budget 0 (the exact policy)" VF_INT8_GEMM=adaptive VF_INT8_ERR_BUDGET=0 VF_LOG_LEVEL=2

# 3b. The static grade 1x1 (2^-6 admits the unconditional one-segment bound 1/127): every random
#     case serves 1x1 with no per-call readback, bit-exact against the replica.
echo "=== static grade 1x1 (budget 2^-6) ==="
run_case "static grade 1x1 (budget 2^-6, served)" VF_INT8_GEMM=adaptive VF_INT8_ERR_BUDGET=2^-6 VF_LOG_LEVEL=2

# 4. VF_SAFE=1: the path serves nothing, said once, counted.
echo "=== VF_SAFE=1 (disabled) ==="
env -u VF_INT8_ERR_BUDGET -u EXPECT_SERVED EXPECT_COUNTERS=1 \
    LD_LIBRARY_PATH="$W/dist/lib:$out/bf16-test:$fwd:$T12/lib" \
    VF_INT8_GEMM=adaptive VF_SAFE=1 EXPECT_SERVED=0 VF_LOG_LEVEL=2 "$out/bin/bf16-int8" >"$out/safe.log" 2>&1
cat "$out/safe.log"
grep -q "VF_SAFE=1: the int8-slice path serves nothing" "$out/safe.log" || {
    echo "FAIL  VF_SAFE=1 did not report the int8-slice path disabled"; exit 1;
}

# 5. Negative control: served-case checks MUST FAIL when the path is off (VF_INT8_GEMM unset).
echo "=== Negative control: VF_INT8_GEMM unset with served-case checks (must fail) ==="
if env -u VF_INT8_ERR_BUDGET -u VF_SAFE -u EXPECT_SERVED \
    LD_LIBRARY_PATH="$W/dist/lib:$out/bf16-test:$fwd:$T12/lib" \
    VF_DEVICE_SM=61 "$out/bin/bf16-int8" >"$out/neg.log" 2>&1; then
    echo "FAIL  negative control passed unexpectedly (the path is off: nothing serves)"; cat "$out/neg.log"; exit 1
else
    echo "PASS  negative control failed as expected when VF_INT8_GEMM is unset"
fi

# 6. A bad budget value refuses the path (not guessed at).
echo "=== VF_INT8_ERR_BUDGET=0.5 (invalid) ==="
env -u EXPECT_SERVED -u VF_SAFE \
    LD_LIBRARY_PATH="$W/dist/lib:$out/bf16-test:$fwd:$T12/lib" \
    VF_INT8_GEMM=adaptive VF_INT8_ERR_BUDGET=0.5 EXPECT_SERVED=0 VF_LOG_LEVEL=2 "$out/bin/bf16-int8" >"$out/badbud.log" 2>&1
grep -q "VF_INT8_ERR_BUDGET=0.5 is not 0 or 2" "$out/badbud.log" || {
    echo "FAIL  the invalid budget was not refused"; cat "$out/badbud.log"; exit 1;
}

# 7. End-to-end plain `vf` launcher checks (the release runtime of dist/forward/bf16tc).
echo "=== End-to-end plain vf, VF_INT8_GEMM=adaptive ==="
env -u VF_INT8_GEMM -u VF_INT8_ERR_BUDGET -u VF_SAFE -u EXPECT_SERVED -u VF_DEVICE_SM \
    VF_INT8_GEMM=adaptive VF_LOG_LEVEL=2 "$W/scripts/vf" "$out/bin/bf16-int8" >"$out/vf.log" 2>&1
grep -q "the int8-slice path serves its first call" "$out/vf.log" || {
    echo "FAIL  plain vf did not serve int8-slice calls"; cat "$out/vf.log"; exit 1;
}
grep -q "^ok bf16-int8" "$out/vf.log" || {
    echo "FAIL  the int8 test did not pass under plain vf"; cat "$out/vf.log"; exit 1;
}
echo "PASS  plain vf served int8-slice calls"

echo "=== End-to-end vf with VF_INT8_GEMM=bogus (the launcher refuses) ==="
if env -u VF_INT8_ERR_BUDGET -u VF_SAFE -u EXPECT_SERVED -u VF_DEVICE_SM \
    VF_INT8_GEMM=bogus "$W/scripts/vf" true >"$out/vf-bogus.log" 2>&1; then
    echo "FAIL  the launcher accepted VF_INT8_GEMM=bogus"; cat "$out/vf-bogus.log"; exit 1
else
    echo "PASS  the launcher refused VF_INT8_GEMM=bogus"
fi

echo "PASS  pascal_int8_gemm"

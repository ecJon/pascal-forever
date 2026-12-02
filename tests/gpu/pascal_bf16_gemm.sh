#!/bin/bash
# GPU correctness and negative-control test for the Pascal (sm_61) bf16 -> fp32 SGEMM fast path
# (VF_BF16_FP32_GEMM, default 1 on sm_61), built against the test runtime (-DVF_BF16_TEST) so runtime
# counters are verified on the real GPU, plus end-to-end plain `vf` launcher checks.
set -euo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
T12=$W/toolkits/cuda-12.9.2
fwd=$W/dist/forward
rt=$W/crates/vf-fwdgen/bf16tc
out=${VF_OUT:-/tmp/vf-pascal-bf16-fp32-test}
mkdir -p "$out/bin" "$out/bf16-test"

cp "$fwd/bf16tc/libcublas.so.13" "$fwd/bf16tc/libcublasLt.so.13" "$out/bf16-test/"
gcc -shared -fPIC -O2 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Werror -fvisibility=hidden -DVF_BF16_TEST \
    -Wa,-I"$rt" -o "$out/bf16-test/libvf_cublas_bf16.so" "$rt/runtime.c" "$rt/kernels.S" \
    -Wl,-soname,libvf_cublas_bf16.so -Wl,-z,defs -ldl -lpthread

# Build test binary linking against the CUDA 13 forwarder SONAMEs (libcublas.so.13 / libcublasLt.so.13)
# and CUDA 12.9 runtime/headers (same cuBLAS ABI).
gcc -O2 -Wall -Wno-deprecated-declarations -I"$T12/include" -o "$out/bin/bf16-fp32" \
    "$W/tests/gpu/forward/bf16-fp32.c" \
    -L"$out/bf16-test" -L"$T12/lib" -Wl,--no-as-needed -l:libcublas.so.13 -l:libcublasLt.so.13 \
    -lcudart -ldl -lm -lpthread

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${1:-0}
run_case() {
    local label=$1; shift
    echo "=== $label ==="
    env -u VF_BF16_FP32_GEMM -u VF_SAFE -u VF_DEVICE_SM \
        LD_LIBRARY_PATH="$W/dist/lib:$out/bf16-test:$fwd:$T12/lib" "$@" "$out/bin/bf16-fp32"
}

# 1. Default on sm_61 (VF_BF16_FP32_GEMM unset, VF_DEVICE_SM=61): serves all gated calls accurately.
run_case "default unset on sm_61 (served)" VF_DEVICE_SM=61 EXPECT_SERVED=1 VF_LOG_LEVEL=2

# 2. Explicit VF_BF16_FP32_GEMM=1: serves all gated calls accurately.
run_case "VF_BF16_FP32_GEMM=1 (served)" VF_BF16_FP32_GEMM=1 EXPECT_SERVED=1 VF_LOG_LEVEL=2

# 3. Safe mode with VF_BF16_FP32_GEMM unset on sm_61: disables the fp32 path and reports it.
echo "=== VF_SAFE=1 + default unset on sm_61 (disabled) ==="
env -u VF_BF16_FP32_GEMM -u VF_SAFE -u VF_DEVICE_SM \
    LD_LIBRARY_PATH="$W/dist/lib:$out/bf16-test:$fwd:$T12/lib" \
    VF_DEVICE_SM=61 VF_SAFE=1 EXPECT_SERVED=0 VF_LOG_LEVEL=2 "$out/bin/bf16-fp32" >"$out/safe-default.log" 2>&1
cat "$out/safe-default.log"
grep -q "VF_SAFE=1: the fp32 path serves nothing" "$out/safe-default.log" || {
    echo "FAIL  VF_SAFE=1 with default unset did not report fp32 path disabled"; exit 1;
}

# 4. Safe mode: VF_SAFE=1 disables the fp32 path even when VF_BF16_FP32_GEMM=1.
run_case "VF_SAFE=1 + VF_BF16_FP32_GEMM=1 (disabled)" VF_SAFE=1 VF_BF16_FP32_GEMM=1 EXPECT_SERVED=0 VF_LOG_LEVEL=2

# 5. Negative control: EXPECT_SERVED=1 MUST FAIL when VF_BF16_FP32_GEMM=0.
echo "=== Negative control: VF_BF16_FP32_GEMM=0 with EXPECT_SERVED=1 (must fail) ==="
if env -u VF_SAFE LD_LIBRARY_PATH="$W/dist/lib:$out/bf16-test:$fwd:$T12/lib" \
    VF_DEVICE_SM=61 VF_BF16_FP32_GEMM=0 EXPECT_SERVED=1 "$out/bin/bf16-fp32" >"$out/neg.log" 2>&1; then
    echo "FAIL  negative control passed unexpectedly (expected failure when VF_BF16_FP32_GEMM=0)"
    exit 1
else
    echo "PASS  negative control failed as expected when VF_BF16_FP32_GEMM=0"
fi

# 6. End-to-end plain `vf` launcher checks against dist/forward/bf16tc (release runtime).
echo "=== End-to-end plain vf (VF_BF16_FP32_GEMM unset, VF_DEVICE_SM unset) ==="
env -u VF_BF16_FP32_GEMM -u VF_SAFE -u VF_DEVICE_SM \
    VF_LOG_LEVEL=2 EXPECT_SERVED=0 "$W/scripts/vf" "$out/bin/bf16-fp32" >"$out/vf-default.log" 2>&1
grep -q "fp32 path [1-9]" "$out/vf-default.log" || {
    echo "FAIL  plain vf did not serve GEMMs on the fp32 path"; cat "$out/vf-default.log"; exit 1;
}
echo "PASS  plain vf served GEMMs on the fp32 path by default"

echo "=== End-to-end vf with VF_BF16_FP32_GEMM=0 ==="
env -u VF_SAFE -u VF_DEVICE_SM \
    VF_BF16_FP32_GEMM=0 VF_LOG_LEVEL=2 EXPECT_SERVED=0 "$W/scripts/vf" "$out/bin/bf16-fp32" >"$out/vf-off.log" 2>&1
if grep -q "libvf_cublas_bf16.so" "$out/vf-off.log"; then
    echo "FAIL  vf with VF_BF16_FP32_GEMM=0 unexpectedly loaded libvf_cublas_bf16.so"; cat "$out/vf-off.log"; exit 1
fi
echo "PASS  vf with VF_BF16_FP32_GEMM=0 did not load libvf_cublas_bf16.so"

echo "=== End-to-end vf with VF_SAFE=1 (VF_BF16_FP32_GEMM unset) ==="
env -u VF_BF16_FP32_GEMM -u VF_DEVICE_SM \
    VF_SAFE=1 VF_LOG_LEVEL=2 EXPECT_SERVED=0 "$W/scripts/vf" "$out/bin/bf16-fp32" >"$out/vf-safe.log" 2>&1
grep -q "VF_SAFE=1: the fp32 path serves nothing" "$out/vf-safe.log" || {
    echo "FAIL  vf with VF_SAFE=1 did not report fp32 path disabled"; cat "$out/vf-safe.log"; exit 1;
}
if grep -q "fp32 path [1-9]" "$out/vf-safe.log"; then
    echo "FAIL  vf with VF_SAFE=1 unexpectedly served GEMMs on the fp32 path"; cat "$out/vf-safe.log"; exit 1
fi
echo "PASS  vf with VF_SAFE=1 disabled fp32 path and reported it"

echo "PASS  pascal_bf16_gemm"

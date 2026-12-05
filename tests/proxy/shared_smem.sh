#!/bin/bash
# The dynamic shared-memory opt-in past what the device gives a block, without a GPU:
#   tests/proxy/shared_smem.sh [PROXY_DIR]
# PROXY_DIR is the directory of the libcuda.so.1 to test (default: dist/lib of this tree). The
# stand-in for the driver (fit_mock_driver.c) plays a device whose opt-in limit for a block is
# 49152 bytes (fit_mock_optin_limit), and refuses a setting of
# CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES past it with CUDA_ERROR_INVALID_VALUE, as the
# driver refuses one on a Pascal GPU. shared_smem.c says what each case checks. The log (VF_LOG)
# must have one line of the layer per refused setting — the kernel, the bytes it asked, the
# limit, the error the driver answered and what a launch that asks more gets — and none for a
# setting within the limit; with VF_FIT_SHARED=1 also the line that says the shrinking of a
# refused setting is not made for this GPU (the driver's refusals stand). Needs gcc and
# tests/kernels/k_fit_test.135.sm75.cubin.
# Prints one line a case, then PASS or FAIL; exit status 1 on FAIL.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
proxy=${1:-$W/dist/lib}
G=$W/tests/proxy
out=$(mktemp -d "${TMPDIR:-/tmp}/vf-shared-smem-test.XXXXXX") || exit 2
trap 'rm -rf "$out"' EXIT

gcc -shared -fPIC -O0 -Wl,-Bsymbolic -o "$out/mock.so" "$G/fit_mock_driver.c" || exit 2
gcc -O2 -Wall -o "$out/shared_smem" "$G/shared_smem.c" -ldl || exit 2

cubin=$W/tests/kernels/k_fit_test.135.sm75.cubin
[ -f "$cubin" ] || { echo "missing: $cubin"; exit 2; }

# The layer's lines go to this file; the default log level carries them.
export VF_REAL_LIBCUDA="$out/mock.so"
export VF_PROXY_CACHE=0
export VF_LOG="$out/layer.log"

status=0

"$out/shared_smem" "$proxy/libcuda.so.1" "$out/mock.so" "$cubin" || status=1

warned=$(grep -c 'the dynamic shared memory of k_fit_regs is set to 65536 bytes a block' "$out/layer.log")
if [ "$warned" -eq 2 ] \
    && [ "$(grep -c 'more than this GPU can give a block with opt-in (49152 bytes)' "$out/layer.log")" -eq 2 ] \
    && [ "$(grep -c 'the driver refuses the setting (error 1)' "$out/layer.log")" -eq 2 ] \
    && grep -q 'the driver refuses a launch that asks more than the device gives as well' "$out/layer.log" \
    && [ "$(grep -c 'is set to 49152 bytes a block' "$out/layer.log")" -eq 0 ] \
    && [ "$(grep -c 'is set to 32768 bytes a block' "$out/layer.log")" -eq 0 ]; then
    echo "ok    two lines of the refused settings, none of the taken ones"
else
    echo "WRONG the layer's lines of the refused settings ($out/layer.log)"
    grep 'dynamic shared memory' "$out/layer.log" || true
    status=1
fi

# With the shrinking refit asked for on a device that is no V100: said once, at the start.
# (The log file is appended to: run 2's lines follow run 1's. VF_DEVICE_SM=61 is what the
# launcher says on a machine whose GPU is the Pascal card the stand-in plays.)
VF_DEVICE_SM=61 VF_FIT_SHARED=1 "$out/shared_smem" "$proxy/libcuda.so.1" "$out/mock.so" "$cubin" \
    > "$out/run2.txt" 2>&1 || status=1
vf_shared_line='VF_FIT_SHARED=1: the smaller setting the driver is given in place of one it refuses is not implemented for this GPU'
if grep -q "$vf_shared_line" "$out/layer.log"; then
    echo "ok    VF_FIT_SHARED said not to be made for this GPU"
else
    echo "WRONG VF_FIT_SHARED not said ($out/layer.log)"
    grep 'VF_FIT_SHARED' "$out/layer.log" || true
    status=1
fi

if [ $status -eq 0 ]; then echo "PASS  shared_smem"; else echo "FAIL  shared_smem"; fi
exit $status

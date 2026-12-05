#!/bin/bash
# The stub that prints and traps, on the GPU (a GTX 1070): the body that nvcc emits for a kernel
# whose instructions no GPU of the image's code serves (the arguments of a call to the driver's
# vprintf, the call, then __trap()) is given at the lookup and answered about, but a launch of it
# returns 218 and the context survives: the kernel that traps behind its test runs after the
# refusal and its result is read back, the one that prints and comes back runs, an empty one runs,
# and no Xid line is added to the kernel's log. The same of the machine-code route (the cubin
# translated) and of the PTX route (retargeted), through cuModuleLoadData and cuLibraryLoadData
# (deferred unless VF_LAZY=0), cold cache and warm. The kernel whose body is a trap and nothing
# else (beside them in the same image) is refused with its own line.
#
#   tests/gpu/pascal_printtrap.sh [UUID-OR-PCI-INDEX]
# Exit status: 0 PASS, 1 FAIL, 2 missing prerequisite or wrong GPU.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
. "$W/tests/gpu/kernel-log.sh"
vf_clear_settings
out=${VF_OUT:-$VF_TEST_ROOT}
work=$out/pascal-printtrap
logs=$out/logs/pascal-printtrap
missing() { echo "missing: $*"; exit 2; }

command -v nvidia-smi >/dev/null 2>&1 || missing "nvidia-smi"
gpu=${1:-}
if [ -z "$gpu" ]; then
    line=$(nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader 2>/dev/null | grep -i "GTX 1070" | head -1)
    gpu=${line##*, }
fi
[ -n "$gpu" ] || missing "a GTX 1070"
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader 2>/dev/null)
case $name in
    *"GTX 1070"*) ;;
    *) echo "REFUSING: GPU '$gpu' is '$(echo "$name" | tr -d '\r')', not a GTX 1070"; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu

[ -x "$W/dist/lib/libcuda.so.1" ] || missing "dist/ build (scripts/build.sh)"
[ -f "$W/tests/kernels/k_printtrap.135.sm75.cubin" ] || missing "$W/tests/kernels/k_printtrap.135.sm75.cubin"
[ -f "$W/tests/kernels/k_printtrap.135.sm75.ptx" ] || missing "$W/tests/kernels/k_printtrap.135.sm75.ptx"
command -v gcc || missing gcc

mkdir -p "$work" "$logs"
bin=$work/test_printtrap
[ -x "$bin" ] && [ "$bin" -nt "$W/tests/kernels/test_printtrap.c" ] || gcc -O2 -Wall -o "$bin" "$W/tests/kernels/test_printtrap.c" -ldl || exit 2

export VF_DEVICE_SM=61
export VF_LOG_LEVEL=1

xids() { kernel_log | grep -c Xid; }

run() {  # run NAME IMAGE INTERFACE MODE: the case, its output in $log
    local name=$1 image=$2 interface=$3 mode=$4 before
    log=$logs/$name.log
    before=$(xids)
    DRVRUN_LIBCUDA=$W/dist/lib/libcuda.so.1 "$bin" "$image" "$interface" "$mode" >"$log" 2>&1
    local status=$?
    if [ -n "$kernel_log_source" ]; then
        echo "lines with Xid in the kernel's log ($kernel_log_source): $before before, $(xids) after" >>"$log"
    else
        echo "no Xid line more (the kernel's log cannot be read here)" >>"$log"
    fi
    return $status
}

fail=0
case_run() {  # case_run NAME IMAGE INTERFACE MODE: ALL CHECKS PASSED, the lines of the refusal, the context's Xids
    local name=$1 image=$2 interface=$3 mode=$4
    if ! run "$name" "$image" "$interface" "$mode"; then
        echo "FAIL $name: test_printtrap did not pass all its checks"
        grep -E "WRONG" "$log" | head -5 || true
        fail=1
        return
    fi
    if [ "$mode" = given ]; then
        if ! grep -Eq "kernel print_trap has no code in its image \([0-9]+ bytes, XXH64 [0-9a-f]{16}\): its body prints a diagnostic and then traps \(the toolchain emitted it for the GPUs its image has no code for\); cuLaunchKernel with it is refused \(error 218\)" "$log" \
            || ! grep -Eq "kernel trap_only has no code in its image \([0-9]+ bytes, XXH64 [0-9a-f]{16}\): its body is a trap and nothing else; cuLaunchKernel with it is refused \(error 218\)" "$log"; then
            echo "FAIL $name: the lines of the refused stubs are missing"
            grep "has no code in its image" "$log" || true
            fail=1
            return
        fi
        if [ "$(grep -c "its body prints a diagnostic and then traps" "$log")" != 1 ]; then
            echo "FAIL $name: the line of the printing stub is not said once"
            fail=1
            return
        fi
    else
        # The machine code that the device cannot translate: the four kernels with the stub's local
        # store and the traps refused at the lookup, named with the reason, and nothing of the
        # launch kind said.
        if [ "$(grep -c "cannot run on this GPU and is not given to the program" "$log")" -lt 4 ] \
            || grep -q "has no code in its image" "$log"; then
            echo "FAIL $name: the lookups are not refused with their reasons"
            grep -E "cannot run|has no code" "$log" | head -6 || true
            fail=1
            return
        fi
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

# The machine code for sm_75 cannot be translated for the GPU (the sm_61 word translator and the
# lift have no forms for the local store of the diagnostic and for its trap): the kernels are
# refused at the lookup there, named with the reason, and the empty kernel is given and runs. The
# PTX that the layer retargets is the route that gives the stubs, and refuses their launch.
case_run module-cubin "$W/tests/kernels/k_printtrap.135.sm75.cubin" module lookup-refused
case_run library-cubin "$W/tests/kernels/k_printtrap.135.sm75.cubin" library lookup-refused
VF_LAZY=0 case_run library-cubin-lazy-off "$W/tests/kernels/k_printtrap.135.sm75.cubin" library lookup-refused
case_run module-ptx "$W/tests/kernels/k_printtrap.135.sm75.ptx" module given
case_run library-ptx "$W/tests/kernels/k_printtrap.135.sm75.ptx" library given

# A warm cache serves the same: run the module-cubin case again in the same cache directory.
export VF_PROXY_CACHE="$work/cache"
case_run module-ptx-warm-cache "$W/tests/kernels/k_printtrap.135.sm75.ptx" module given
case_run module-ptx-warm-cache-again "$W/tests/kernels/k_printtrap.135.sm75.ptx" module given
unset VF_PROXY_CACHE

if [ "$fail" = 0 ]; then
    echo "PASS pascal_printtrap: the stub that prints and traps is refused (218) and the context survives through the retargeted PTX, through the module and the library, cold and warm; the machine code that no sm_61 route translates is refused at the lookup"
else
    echo "FAIL pascal_printtrap: one or more checks failed (logs in $logs)"
fi
exit $fail

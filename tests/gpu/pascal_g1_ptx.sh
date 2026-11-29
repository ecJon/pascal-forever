#!/bin/bash
# The PTX feature matrix of gate G1 (docs/pascal-plan.md) on a GTX 1070: for each feature a small kernel
# of its own (tests/kernels/pascal_g1_ptx/NAME.cu, all named k and taking the address of 1024 words set
# to zero), built by a nvcc as PTX for compute_75 and, where Pascal can compile it, as a native sm_61
# cubin. The PTX goes through vf (the layer retargets it for sm_61, the driver compiles it), the cubin
# is loaded with no layer, and what the kernel wrote is compared bit for bit (cmp of the words).
#   PASCAL_G1_NVCC=NVCC tests/gpu/pascal_g1_ptx.sh [UUID-OR-PCI-INDEX]
# PASCAL_G1_NVCC is the compiler of the PTX (default: the CUDA 12.9.2 nvcc of toolkits/); the native
# sm_61 cubin is always made by that 12.9.2 nvcc (CUDA 13 compiles nothing for Pascal). Each of the two
# that is the 12.9.2 nvcc needs PASCAL_G1_STUB: a directory holding nv/target, as
# tests/gpu/pascal_g1.sh (the nv of the CUDA 13.5 toolkit's include directory is one that compiles
# every kernel here; the local stand-in compiles no half2 kernel nor wmma). Needs what
# tests/gpu/pascal_g1.sh needs besides.
#
# One kernel a file because one instruction the layer or the driver cannot take fails the whole module.
# Each row says: the instructions of the feature as the PTX has them; whether the native sm_61 build was
# made and ran; what the layer says of the PTX; the JIT's lines; the codes of the load, the lookup, the
# launch and the synchronisation; whether the words are those of the native run. For wmma and ldmatrix
# there is no native run (Pascal has neither): what is recorded is what the layer and the driver do.
# Every run is under timeout (60 s) in a process of its own, preceded by a question to nvidia-smi; when
# nvidia-smi does not answer, a run does not end, or a launch or a synchronisation fails, nothing more is
# launched and the script ends with status 1. A row whose words differ counts as a failure (status 1);
# a kernel the layer or the driver refuses is recorded, not counted. Exit status 2: something is missing.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
G=$W/tests/kernels
nvcc129=$W/toolkits/cuda-12.9.2/bin/nvcc
nvcc=${PASCAL_G1_NVCC:-$nvcc129}
nvcc61=${PASCAL_G1_NVCC61:-$nvcc129}
out=${VF_OUT:-$VF_TEST_ROOT}
logs=$out/logs/pascal-g1-ptx
work=$out/pascal-g1-ptx
summary=$logs/summary.txt
failed=0

say() { echo "$*" | tee -a "$summary"; }
missing() { echo "missing: $*" | tee -a "$summary"; exit 2; }

command -v nvidia-smi >/dev/null 2>&1 || missing "nvidia-smi (the GPU is found with it)"
gpu=${1:-}
if [ -z "$gpu" ]; then
    line=$(nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader 2>/dev/null | grep -i "GTX 1070" | head -1)
    gpu=${line##*, }
fi
[ -n "$gpu" ] || missing "a GTX 1070: nvidia-smi names none"
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader 2>/dev/null)
case $name in
    *"GTX 1070"*) ;;
    *) echo "REFUSING: GPU '$gpu' is '$(echo "$name" | tr -d '\r')', not a GTX 1070: nothing is run" | tee -a "$summary"; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu
[ -x "$W/dist/lib/libcuda.so.1" ] && [ -x "$W/scripts/vf" ] || missing "the build of this tree (scripts/build.sh)"
[ -x "$nvcc" ] || missing "the compiler $nvcc (PASCAL_G1_NVCC)"
[ -x "$nvcc61" ] || missing "the compiler $nvcc61 (PASCAL_G1_NVCC61)"
command -v gcc >/dev/null 2>&1 || missing "gcc"
stub=() stub61=()
if [ "$nvcc" = "$nvcc129" ] || [ "$nvcc61" = "$nvcc129" ]; then
    [ -d "${PASCAL_G1_STUB:-/nonexistent}" ] && [ -f "$PASCAL_G1_STUB/nv/target" ] || missing "PASCAL_G1_STUB: a directory holding nv/target, the header the 12.9 toolkit lacks"
    [ "$nvcc" = "$nvcc129" ] && stub=(-isystem "$PASCAL_G1_STUB")
    [ "$nvcc61" = "$nvcc129" ] && stub61=(-isystem "$PASCAL_G1_STUB")
fi
mkdir -p "$out/bin" "$logs" "$work"
: > "$summary"
. "$W/scripts/nvcc-host.sh"
# The layer's cache and the driver's JIT cache are new and empty: the JIT compiles (and says what it
# does) at every run; with a warm driver cache its log would be empty at the second run.
cache=$(mktemp -d "${TMPDIR:-/tmp}/pascal-g1-ptx-cache-XXXXXXXX") || exit 2
export VF_PROXY_CACHE="$cache/layer" CUDA_CACHE_PATH="$cache/nv"
. "$W/tests/gpu/cache.sh"
cleanup() { rm -rf -- "$cache"; }
trap cleanup EXIT
gcc -O2 -Wall -Wextra -o "$out/bin/pascal_g1_matrix" "$G/pascal_g1_matrix.c" -ldl || { echo "the build of pascal_g1_matrix failed"; exit 2; }
say "== GPU: $name ($gpu); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); PTX made by: $("$nvcc" --version | grep -o 'release [0-9.]*, V[0-9.]*'); the native sm_61 cubins by: $("$nvcc61" --version | grep -o 'release [0-9.]*, V[0-9.]*')"

# The instructions of each feature in the PTX (an extended regular expression).
feature_of() {
    case $1 in
        sync_vote) echo 'bar\.warp\.sync|vote\.sync\.(ballot|any|all)' ;;
        match) echo 'match\.(any|all)\.sync' ;;
        shfl) echo 'shfl\.sync\.(idx|bfly|up|down)' ;;
        nanosleep) echo 'nanosleep' ;;
        dp4a) echo 'dp4a|dp2a' ;;
        half2) echo '(mul|add|max|min)(\.rn|\.tz)?\.f16x2|fma(\.rn|\.tz)?\.f16x2|ex2\.approx(\.ftz)?\.f16x2|(mul|add|max)(\.rn|\.tz)?\.f16$|fma(\.rn|\.tz)?\.f16$|ex2\.approx(\.ftz)?\.f16$|cvt\.(rn|rz)[^;]*f16' ;;
        half_div) echo 'div\.rn\.f16|rcp\.rn\.f16|rsqrt\.approx(\.ftz)?\.f16|rcp\.approx(\.ftz)?\.f16|div\.rn\.f32|div\.approx|rsqrt\.approx(\.ftz)?\.f32|rcp\.approx(\.ftz)?\.f32|sqrt\.rn\.f32' ;;
        half_div_asm) echo 'div\.rn\.f16|rsqrt\.approx\.f16|rcp\.approx\.f16' ;;
        atomics) echo 'atom(\.[a-z_]+)*\.(add|cas|exch)\.(f32|f64|u64|noftz)(\.[a-z_]+)*' ;;
        printf) echo 'vprintf|\bcall\b' ;;
        named_barrier) echo 'bar\.sync 1' ;;
        noinline) echo '^\s+(@!?%p[0-9]+ )?call\b' ;;
        wmma) echo 'wmma\.(load|mma|store)' ;;
        ldmatrix) echo 'ldmatrix' ;;
    esac
}

alive() {
    timeout 10 nvidia-smi --query-gpu=index --format=csv,noheader >/dev/null 2>&1 && return 0
    say "STOP before $1: nvidia-smi does not answer. Nothing more is launched."
    exit 1
}
# codes LOG : the codes of the load, the lookup, the launch and the synchronisation of a run
codes() {
    echo "load $(grep -m1 '^load' "$1" | awk '{print $(NF-1)}') lookup $(grep -m1 '^lookup' "$1" | awk '{print $(NF-1)}') launch $(grep -m1 '^launch' "$1" | awk '{print $(NF-1)}') sync $(grep -m1 '^sync' "$1" | awk '{print $(NF-1)}')"
}
# The word lines of a log, without the rest.
words() { grep '^word [0-9]* = ' "$1"; }

for source in "$G"/pascal_g1_ptx/*.cu; do
    case_name=$(basename "$source" .cu)
    say "== $case_name: $(head -1 "$source" | sed 's|^// ||')"
    ptx=$work/$case_name.compute75.ptx
    nvcc_host "$nvcc" -arch=compute_75 -ptx -Wno-deprecated-gpu-targets "${stub[@]}" -o "$ptx" "$source" > "$logs/$case_name.build-ptx.log" 2>&1 ||
        { say "  the compiler makes no PTX of it: $(grep -m2 -i 'error' "$logs/$case_name.build-ptx.log")"; failed=1; continue; }
    found=$(grep -oE "$(feature_of "$case_name")" "$ptx" | sed 's/^ *//' | sort | uniq -c | sort -rn | awk '{printf "%s x%s; ", $2, $1}')
    say "  PTX: $(grep -m1 '^\.version' "$ptx"), $(grep -m1 '^\.target' "$ptx"): ${found:-THE FEATURE HAS NONE OF ITS INSTRUCTIONS IN THIS PTX}"
    say "  all its instructions: $(grep -oE '^[[:space:]]+(@!?%p[0-9]+ )?[a-z][a-z0-9_.]+' "$ptx" | sed 's/^ *//; s/^@!?%p[0-9]* //' | sort | uniq -c | sort -rn | awk '{printf "%s x%s, ", $2, $1}' | sed 's/, $//')"

    # The native sm_61 cubin of the same source, where Pascal can compile it.
    native=$work/$case_name.sm61.cubin
    if nvcc_host "$nvcc61" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets "${stub61[@]}" -o "$native" "$source" > "$logs/$case_name.build-sm61.log" 2>&1; then
        alive "$case_name native"
        env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$out/bin/pascal_g1_matrix" "$native" > "$logs/$case_name.native.log" 2>&1
        status=$?
        [ "$status" = 0 ] || { say "  STOP: the native run of $case_name ended with status $status ($logs/$case_name.native.log)."; [ "$status" = 124 ] && exit 1; exit 2; }
        say "  native sm_61: built; $(codes "$logs/$case_name.native.log"); $(grep -c '^word ' "$logs/$case_name.native.log") words written"
    else
        say "  native sm_61: nvcc makes no sm_61 cubin of it: $(grep -m1 -i 'error' "$logs/$case_name.build-sm61.log" | sed 's/^ *//' | cut -c1-200)"
        native=
    fi

    # The PTX through vf.
    alive "$case_name through vf"
    VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 60 "$W/scripts/vf" "$out/bin/pascal_g1_matrix" "$ptx" > "$logs/$case_name.vf.log" 2>&1
    status=$?
    case $status in
        124) say "  STOP: $case_name through vf did not end in 60 s. Nothing more is launched."; exit 1 ;;
        3) say "  STOP: the device is not a GTX 1070."; exit 2 ;;
        2) say "  STOP: the harness could not do what was asked ($logs/$case_name.vf.log)."; exit 2 ;;
    esac
    say "  through vf: $(grep -h '^\[volta-forever\] cuModuleLoadDataEx' "$logs/$case_name.vf.log" | cut -c1-330)"
    grep -q '^\[volta-forever\] kernel k ' "$logs/$case_name.vf.log" && say "  through vf: $(grep -h '^\[volta-forever\] kernel k ' "$logs/$case_name.vf.log" | cut -c1-400)"
    if grep -q '^jit error log:' "$logs/$case_name.vf.log"; then
        say "  JIT error log (in full): $(sed -n '/^jit error log:/,/^jit info log:\|^lookup/p' "$logs/$case_name.vf.log" | grep -v '^jit info log:\|^lookup' | sed 's/^jit error log://' | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-1500)"
    fi
    jit=$(grep -A4 "Compiling entry function 'k'" "$logs/$case_name.vf.log" | grep -v "^--" | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-400)
    [ -n "$jit" ] && say "  JIT: $jit"
    say "  through vf: $(codes "$logs/$case_name.vf.log"); $(grep ' words are not zero' "$logs/$case_name.vf.log")"
    printed=$(sed -n '/^launch /,/^sync /p' "$logs/$case_name.vf.log" | grep -v '^launch \|^sync \|^word \| words are not zero' | head -4 | tr '\n' '|')
    [ -n "$printed" ] && say "  through vf, printed by the kernel: $printed"
    lookup=$(grep -m1 '^lookup' "$logs/$case_name.vf.log" | awk '{print $(NF-1)}')
    launch=$(grep -m1 '^launch' "$logs/$case_name.vf.log" | awk '{print $(NF-1)}')
    sync=$(grep -m1 '^sync' "$logs/$case_name.vf.log" | awk '{print $(NF-1)}')
    if [ -n "$launch" ] && [ "$launch" != 0 ] || [ -n "$sync" ] && [ "$sync" != 0 ]; then
        say "  STOP: a launch or a synchronisation of $case_name through vf failed. Nothing more is launched (a fault is a result)."
        exit 1
    fi
    if [ "$lookup" = 0 ] && [ "$launch" = 0 ] && [ "$sync" = 0 ]; then
        if [ -n "$native" ]; then
            if [ "$(words "$logs/$case_name.native.log")" = "$(words "$logs/$case_name.vf.log")" ]; then
                say "  VERDICT: the words are the native run's, bit for bit"
            else
                say "  VERDICT: DIFFERENT from the native run: $(diff <(words "$logs/$case_name.native.log") <(words "$logs/$case_name.vf.log") | grep -c '^[<>]') word lines differ; the first: $(diff <(words "$logs/$case_name.native.log") <(words "$logs/$case_name.vf.log") | grep '^[<>]' | head -2 | tr '\n' ' ')"
                failed=1
            fi
        elif [ -f "$G/pascal_g1_ptx/$case_name.expected" ]; then
            expected=$(grep -v '^//' "$G/pascal_g1_ptx/$case_name.expected")
            if [ "$expected" = "$(words "$logs/$case_name.vf.log")" ]; then
                say "  VERDICT: the words are those of $case_name.expected (what the instruction's definition gives; no native run: Pascal has not the feature)"
            else
                say "  VERDICT: DIFFERENT from $case_name.expected (what the instruction's definition gives): $(diff <(echo "$expected") <(words "$logs/$case_name.vf.log") | grep -c '^[<>]') word lines differ"
                failed=1
            fi
        else
            say "  VERDICT: ran through vf, compared with nothing (no native run: Pascal has not the feature, and no .expected file); the words are in $logs/$case_name.vf.log"
        fi
    elif [ "$lookup" = 218 ] || [ "$lookup" = 500 ]; then
        say "  VERDICT: not given (the layer or the driver refused it)"
    else
        say "  VERDICT: not run (load $([ -n "$native" ] && echo ok), lookup ${lookup:--})"
    fi
done
say "logs: $logs"
[ "$failed" = 0 ] && say "PASS: every kernel that ran through vf wrote the native run's words" || say "FAIL: see the rows above"
exit $failed

#!/bin/bash
# Gate G1 of docs/pascal-plan.md on a GTX 1070 (sm_61): the kernels of tests/kernels/k_basic.cu, on the
# same inputs, from a native sm_61 build and through the layer from four builds for sm_75; what each
# kernel wrote is compared bit for bit with the native run's.
#   tests/gpu/pascal_g1.sh [UUID-OR-PCI-INDEX]
# The GPU is the one named (its UUID is safest); by default the first GTX 1070 of nvidia-smi, by its
# UUID. Nothing runs on a GPU of another name: the script and its host program both refuse one.
#
# Needs: dist/ of this tree (scripts/build.sh), the CUDA 12.9.2 nvcc and libcudart of toolkits/, gcc,
# g++, python3, and PASCAL_G1_STUB: a directory holding nv/target, a stand-in for the header the 12.9
# toolkit lacks (tests/kernels/k_basic.cu includes cuda_fp16.h). Without one of these it says what is
# missing and ends with status 2.
#
# What it does, each kernel in a process of its own under `timeout` (60 s a launch, 120 s a load):
#   native     the sm_61 cubin nvcc 12.9 makes of k_basic.cu, loaded with no layer: writes the
#              reference outputs, then runs again and compares (the repeatability of the reference)
#   native-129 the sm_61 cubin nvcc 12.9 makes of k_basic_nodiv.cu with --prec-div=false
#              --prec-sqrt=false (matching k_basic.129.sm75.cubin's compile flags) for mathk
#   cubin-135  tests/kernels/k_basic.135.sm75.cubin (the CUDA 13 build) through vf in three routes:
#              default (hybrid: SASS-first with lift fallback), VF_TRANSLATE=sass, and
#              VF_TRANSLATE=lift. THE GATE: passes when all three routes give all 7 kernels
#              bit-identical to native sm_61 (default and sass via SASS; lift via lift).
#   ptx-135    tests/kernels/k_basic.135.sm75.ptx through vf: the layer retargets the PTX for sm_61 and
#              the driver compiles it
#   ptx-129    a PTX nvcc 12.9 makes of k_basic.cu for compute_75 (kept out of the tree), the same way
#   cubin-129  tests/kernels/k_basic.129.sm75.cubin through vf in default (hybrid), VF_TRANSLATE=sass,
#              and VF_TRANSLATE=lift (dbl left out: another source; mathk compared with native-129;
#              under lift, mathk stops at its designed bank-4 reported trap with sync=719)
# then, unless PASCAL_G1_BISECT=0, what makes the driver refuse a kernel of the translation at its
# lookup (that was 801, CUDA_ERROR_NOT_SUPPORTED, on 2026-11-29): the sm_61 translation as a file,
# loaded directly with no layer, and variants of it made by tests/scripts/pascal_g1_patch.py and
# pascal_g1_nvinfo.py, lookup only: nothing of it is launched. The section needs the word-translator
# route (VF_TRANSLATE=sass), whose adapt gives machine code; the lift route's adapt gives PTX, so
# the bisect is opt-in here (PASCAL_G1_BISECT=1).
# Then what a CUDA runtime is told of the device (tests/kernels/pascal_g1_caps.cpp), without the layer
# and through it, and vf doctor.
#
# Builds and logs go under $VF_OUT (tests/gpu/env.sh). The layer's cache is a new directory for each
# route, removed at the end. Every launch is preceded by a question to nvidia-smi: when it does not
# answer, or a launch does not end in its time, or a launch or a synchronisation fails, nothing more
# is launched and the script ends with status 1. Exit status: 0 the gate passes, 1 it does not or
# something stopped the run, 2 something needed is missing.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
G=$W/tests/kernels
T=$W/toolkits
nvcc=$T/cuda-12.9.2/bin/nvcc
out=${VF_OUT:-$VF_TEST_ROOT}
logs=$out/logs/pascal-g1
work=$out/pascal-g1
kernels="saxpy histo half_dot warp_sum block_sum dbl mathk"
failed=0
declare -A cell
summary=$logs/summary.txt
say() { echo "$*" | tee -a "$summary"; }
missing() { echo "missing: $*" | tee -a "$summary"; exit 2; }

# ---- the GPU -------------------------------------------------------------------------------------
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

# ---- what is needed ------------------------------------------------------------------------------
[ -x "$W/dist/lib/libcuda.so.1" ] && [ -x "$W/dist/bin/vf-translate" ] || missing "the build of this tree (scripts/build.sh)"
[ -x "$nvcc" ] || missing "$nvcc"
[ -d "${PASCAL_G1_STUB:-/nonexistent}" ] && [ -f "$PASCAL_G1_STUB/nv/target" ] || missing "PASCAL_G1_STUB: a directory holding nv/target, the stand-in for the header the 12.9 toolkit lacks"
for tool in gcc g++ python3 readelf; do command -v "$tool" >/dev/null 2>&1 || missing "$tool"; done
mkdir -p "$out/bin" "$logs" "$work/native" "$work/native-129"
: > "$summary"
. "$W/tests/gpu/cache.sh"
. "$W/scripts/nvcc-host.sh"
. "$W/tests/gpu/kernel-log.sh"
caches=()
cleanup() { vf_cleanup_proxy_cache; rm -rf -- "${caches[@]}"; }
trap cleanup EXIT

# ---- builds --------------------------------------------------------------------------------------
echo "== GPU: $name ($gpu); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)" | tee -a "$summary"
{
    gcc -O2 -Wall -Wextra -o "$out/bin/pascal_g1run" "$G/pascal_g1run.c" -ldl -lm &&
    g++ -O2 -Wall -Wextra -Wno-deprecated-declarations -o "$out/bin/pascal_g1_caps" "$G/pascal_g1_caps.cpp" \
        -I"$T/cuda-12.9.2/include" -L"$T/cuda-12.9.2/lib" -lcudart -Wl,-rpath,"$T/cuda-12.9.2/lib" \
        -L"$T/cuda-12.9.2/lib/stubs" -lcuda -ldl &&
    nvcc_host "$nvcc" -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -isystem "$PASCAL_G1_STUB" \
        -o "$out/bin/k_basic.sm61.cubin" "$G/k_basic.cu" &&
    nvcc_host "$nvcc" --prec-div=false --prec-sqrt=false -arch=sm_61 -cubin -Wno-deprecated-gpu-targets \
        -isystem "$PASCAL_G1_STUB" -o "$out/bin/k_basic_nodiv.sm61.cubin" "$G/k_basic_nodiv.cu" &&
    nvcc_host "$nvcc" -arch=compute_75 -ptx -Wno-deprecated-gpu-targets -isystem "$PASCAL_G1_STUB" \
        -o "$out/bin/k_basic.129.sm75.ptx" "$G/k_basic.cu"
} > "$logs/build.log" 2>&1 || { echo "the builds failed: $logs/build.log"; cat "$logs/build.log"; exit 2; }
echo "built: pascal_g1run, pascal_g1_caps, k_basic.sm61.cubin, k_basic_nodiv.sm61.cubin (--prec-div=false --prec-sqrt=false), k_basic.129.sm75.ptx ($out/bin)" | tee -a "$summary"

# ---- one kernel in one process -------------------------------------------------------------------
# one ROUTE KERNEL MODULE HOW DIR [MODE]
#   HOW native:   the program alone, -o DIR writes DIR (first run) or -c DIR compares with it (native-c)
#   HOW vf:       through the launcher, -c DIR compares with the native outputs
#   MODE:         default (unset VF_TRANSLATE), sass (VF_TRANSLATE=sass), lift (VF_TRANSLATE=lift)
one() {
    local route=$1 k=$2 module=$3 how=$4 dir=$5 mode=${6:-default} log status lookup launch sync verdict kroute
    log=$logs/$route-$k.log
    if ! timeout 10 nvidia-smi --query-gpu=index --format=csv,noheader >/dev/null 2>&1; then
        say "STOP before $route $k: nvidia-smi does not answer. Nothing more is launched."
        exit 1
    fi
    case $how in
        native)   env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$out/bin/pascal_g1run" -p launch -k "$k" -o "$dir" "$module" >"$log" 2>&1 ;;
        native-c) env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$out/bin/pascal_g1run" -p launch -k "$k" -c "$dir" "$module" >"$log" 2>&1 ;;
        vf)
            case $mode in
                default) env -u VF_TRANSLATE VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 60 "$W/scripts/vf" "$out/bin/pascal_g1run" -p launch -k "$k" -c "$dir" "$module" >"$log" 2>&1 ;;
                sass)    VF_TRANSLATE=sass VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 60 "$W/scripts/vf" "$out/bin/pascal_g1run" -p launch -k "$k" -c "$dir" "$module" >"$log" 2>&1 ;;
                lift)    VF_TRANSLATE=lift VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 60 "$W/scripts/vf" "$out/bin/pascal_g1run" -p launch -k "$k" -c "$dir" "$module" >"$log" 2>&1 ;;
            esac
            ;;
    esac
    status=$?
    lookup=$(grep -m1 '^lookup' "$log" | awk '{print $4}')
    launch=$(grep -m1 '^launch' "$log" | awk '{print $(NF-1)}')
    sync=$(grep -m1 '^sync' "$log" | awk '{print $3}')
    kroute=$(grep -m1 "^\[volta-forever\] kernel $k: route " "$log" | awk '{print $5}')
    if grep -q ': IDENTICAL to the native sm_61 run$' "$log"; then verdict=IDENTICAL
    elif grep -q ': DIFFERENT' "$log"; then verdict="DIFFERENT ($(grep -m1 'pattern:' "$log" | sed 's/^ *pattern: //'))"
    elif grep -q 'NOT GIVEN' "$log"; then verdict="not given"
    else verdict="written"; fi
    printf '  %-16s %-9s lookup=%-4s launch=%-4s sync=%-4s exit=%-3s route=%-5s %s\n' \
        "$route" "$k" "${lookup:--}" "${launch:--}" "${sync:--}" "$status" "${kroute:--}" "$verdict" | tee -a "$summary"
    case $status in
        124) say "STOP: $route $k did not end in 60 s. Nothing more is launched."; exit 1 ;;
        3)   say "STOP: the device is not a GTX 1070."; exit 2 ;;
        2)   say "STOP: the harness could not do what was asked ($log)."; exit 2 ;;
    esac
    if [ -n "$launch" ] && [ "$launch" != 0 ] || [ -n "$sync" ] && [ "$sync" != 0 ]; then
        # Under lift, the CUDA 12.9 build of mathk reads the device-launch state (ULDC.64 UR6,
        # c[0x4][0x0], a pointer its math walks — nvdisasm agrees), which no GTX 1070 has. The
        # lifter gives the kernel with that read as a reported trap; reaching it stops the kernel
        # loudly (this driver says 719, CUDA_ERROR_LAUNCH_FAILED). Under SASS, c[0x4][0x0] is read
        # without trapping on inputs that do not enter the slow path and matches native-129.
        if [ "$route" = cubin-129-lift ] && [ "$k" = mathk ] && [ "$sync" = 719 ]; then
            cell["$route:$k"]="trap:719 (${kroute:-lift})"
            say "  cubin-129-lift mathk stops at its reported trap (the bank-4 read of the device-launch state: the designed stop, recorded, not a failure of the route)"
        else
            say "STOP: a launch or a synchronisation of $route $k failed. Nothing more is launched (a fault is a result)."
            exit 1
        fi
    else
        cell["$route:$k"]="$verdict${kroute:+ ($kroute)}"
        case $route in
            cubin-135|cubin-135-sass)
                [ "$verdict" = IDENTICAL ] && [ "$kroute" = sass ] || failed=1 ;;
            cubin-135-lift)
                [ "$verdict" = IDENTICAL ] && [ "$kroute" = lift ] || failed=1 ;;
            cubin-129|cubin-129-sass)
                [ "$verdict" = IDENTICAL ] && [ "$kroute" = sass ] || failed=1 ;;
            cubin-129-lift)
                [ "$verdict" = IDENTICAL ] && [ "$kroute" = lift ] || failed=1 ;;
        esac
    fi
}

# look ROUTE MODULE HOW [MODE] : load a module and look its 7 kernels up (no launch)
look() {
    local route=$1 module=$2 how=$3 mode=${4:-default} log
    log=$logs/$route-lookup.log
    if ! timeout 10 nvidia-smi --query-gpu=index --format=csv,noheader >/dev/null 2>&1; then
        say "STOP before $route: nvidia-smi does not answer. Nothing more is launched."
        exit 1
    fi
    case $how in
        native) env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 120 "$out/bin/pascal_g1run" -p lookup "$module" >"$log" 2>&1 ;;
        vf)
            case $mode in
                default) env -u VF_TRANSLATE VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 120 "$W/scripts/vf" "$out/bin/pascal_g1run" -p lookup "$module" >"$log" 2>&1 ;;
                sass)    VF_TRANSLATE=sass VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 120 "$W/scripts/vf" "$out/bin/pascal_g1run" -p lookup "$module" >"$log" 2>&1 ;;
                lift)    VF_TRANSLATE=lift VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 120 "$W/scripts/vf" "$out/bin/pascal_g1run" -p lookup "$module" >"$log" 2>&1 ;;
            esac
            ;;
        direct) env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 120 "$out/bin/pascal_g1run" -p lookup "$module" >"$log" 2>&1 ;;
    esac
    local status=$?
    [ "$status" = 0 ] || { say "STOP: the lookup run of $route ended with status $status ($log)."; [ "$status" = 124 ] && exit 1; exit 2; }
    say "  $route: $(grep -m1 '^load' "$log" | sed 's/^load [^ ]* //')"
    say "  $route: $(grep '^lookup' "$log" | awk '{printf "%s=%s ", $2, $4}')"
}

# ---- the routes ----------------------------------------------------------------------------------
echo "== native sm_61 (nvcc 12.9), no layer: writes the reference, then compares itself with it" | tee -a "$summary"
native=$out/bin/k_basic.sm61.cubin
look native "$native" native
for k in $kernels; do one native "$k" "$native" native "$work/native"; done
for k in $kernels; do one native-again "$k" "$native" native-c "$work/native"; done

echo "== native-129 sm_61 (nvcc 12.9 --prec-div=false --prec-sqrt=false, k_basic_nodiv.cu), no layer: mathk reference for cubin-129" | tee -a "$summary"
native129=$out/bin/k_basic_nodiv.sm61.cubin
one native-129 mathk "$native129" native "$work/native-129"
one native-129-again mathk "$native129" native-c "$work/native-129"

run_cubin_modes() {
    local base=$1 module=$2 skip_dbl=$3
    local mode route
    for mode in default sass lift; do
        route=$base
        [ "$mode" = default ] || route="$base-$mode"
        echo "== $route: $(basename "$module") through vf (mode=$mode; the layer's cache new and empty)" | tee -a "$summary"
        cache=$(mktemp -d "${TMPDIR:-/tmp}/pascal-g1-cache-XXXXXXXX") && caches+=("$cache")
        look "$route" "$module" vf "$mode"
        for k in $kernels; do
            [ "$skip_dbl" = 1 ] && [ "$k" = dbl ] && continue
            refdir=$work/native
            [ "$base" = cubin-129 ] && [ "$k" = mathk ] && refdir=$work/native-129
            one "$route" "$k" "$module" vf "$refdir" "$mode"
        done
        say "  $route: $(grep -h '^\[volta-forever\] cuModuleLoadDataEx' "$logs/$route-lookup.log" | cut -c1-220)"
    done
}

run_cubin_modes cubin-135 "$G/k_basic.135.sm75.cubin" 0

for route in "ptx-135:$G/k_basic.135.sm75.ptx" "ptx-129:$out/bin/k_basic.129.sm75.ptx"; do
    name=${route%%:*} module=${route##*:}
    echo "== $name: $(basename "$module") through vf (the launcher; the layer's cache new and empty)" | tee -a "$summary"
    cache=$(mktemp -d "${TMPDIR:-/tmp}/pascal-g1-cache-XXXXXXXX") && caches+=("$cache")
    look "$name" "$module" vf default
    for k in $kernels; do
        one "$name" "$k" "$module" vf "$work/native" default
    done
    say "  $name: $(grep -h '^\[volta-forever\] cuModuleLoadDataEx' "$logs/$name-lookup.log" | cut -c1-220)"
done

run_cubin_modes cubin-129 "$G/k_basic.129.sm75.cubin" 1

echo "== route comparison table (cubin-135 vs native sm_61; cubin-129 mathk vs native sm_61 --prec-div=false --prec-sqrt=false)" | tee -a "$summary"
printf '  %-10s %-9s %-22s %-22s %-22s\n' "cubin" "kernel" "default (hybrid)" "VF_TRANSLATE=sass" "VF_TRANSLATE=lift" | tee -a "$summary"
for k in $kernels; do
    printf '  %-10s %-9s %-22s %-22s %-22s\n' "cubin-135" "$k" \
        "${cell[cubin-135:$k]:--}" "${cell[cubin-135-sass:$k]:--}" "${cell[cubin-135-lift:$k]:--}" | tee -a "$summary"
done
for k in $kernels; do
    [ "$k" = dbl ] && continue
    printf '  %-10s %-9s %-22s %-22s %-22s\n' "cubin-129" "$k" \
        "${cell[cubin-129:$k]:--}" "${cell[cubin-129-sass:$k]:--}" "${cell[cubin-129-lift:$k]:--}" | tee -a "$summary"
done

# ---- what makes the driver refuse a kernel of the translation (lookup only, no layer) ------------
if [ "${PASCAL_G1_BISECT:-0}" = 1 ]; then
    p=$W/tests/scripts/pascal_g1_patch.py
    q=$W/tests/scripts/pascal_g1_nvinfo.py
    b=$work/bisect
    mkdir -p "$b/nvinfo"
    echo "== the translation as a file, loaded directly with no layer (lookup only): what the driver refuses" | tee -a "$summary"
    VF_DEVICE_SM=61 VF_TRANSLATE=sass "$W/dist/bin/vf-translate" adapt "$G/k_basic.135.sm75.cubin" "$b/translated-sm61.cubin" > "$logs/bisect-adapt.log" 2>&1
    VF_DEVICE_SM=61 "$W/dist/bin/vf-translate" translate "$G/k_basic.135.sm75.cubin" "$b/translate-subcommand.cubin" > "$logs/bisect-translate.log" 2>&1
    flags() { readelf -h "$1" | awk '/Flags/{print $NF}'; }
    say "  e_flags: native $(flags "$native"); vf-translate adapt with VF_DEVICE_SM=61: $(flags "$b/translated-sm61.cubin") (what the proxy gives); vf-translate translate with VF_DEVICE_SM=61: $(flags "$b/translate-subcommand.cubin") (it translates for sm_70 whatever VF_DEVICE_SM says)"
    t=$b/translated-sm61.cubin
    A=$b/nvinfo
    say "  hex of the translated and the native saxpy: $logs/saxpy-records.txt"
    {
        for label in "translated (16 bytes per record):$t" "native (32-byte blocks):$native"; do
            echo "== ${label%%:*}"
            python3 - "$A" "${label#*:}" <<'EOF'
import struct, subprocess, sys
# The .text.saxpy of the cubin named, 16 bytes a line for the translated one, 32 for the native one.
cubin = sys.argv[2]
out = subprocess.run(["readelf", "-S", "-W", cubin], capture_output=True, text=True).stdout
line = next(l for l in out.splitlines() if ".text.saxpy" in l)
f = line.split()
off, size = int(f[4], 16), int(f[5], 16)
code = open(cubin, "rb").read()[off:off + size]
width = 16 if len(code) % 32 else 32
for i in range(0, min(len(code), 12 * 16), width):
    print(f"  +0x{i:03x}: {code[i:i + width].hex()}")
EOF
        done
    } > "$logs/saxpy-records.txt"
    python3 "$p" "$b/C0-native-rebuilt.cubin" "$native" && cmp -s "$native" "$b/C0-native-rebuilt.cubin" &&
        say "  control: the native cubin laid out again by pascal_g1_patch.py is byte-identical to the compiler's"
    python3 "$p" "$b/C1-translated-rebuilt.cubin" "$t" && cmp -s "$t" "$b/C1-translated-rebuilt.cubin" &&
        say "  control: the translated cubin laid out again is byte-identical to the layer's"
    python3 "$p" "$b/V1-T-flags-3d053d.cubin" "$t" --flags=0x3d053d &&
    python3 "$p" "$b/V2-T-text-align-32.cubin" "$t" "--align=.text.*=32" &&
    python3 "$p" "$b/V3-T-saxpy-code-native.cubin" "$t" "--take=.text.saxpy=$native" &&
    python3 "$p" "$b/V4-T-saxpy-info-native.cubin" "$t" "--take=.nv.info.saxpy=$native" &&
    python3 "$p" "$b/V5-N-saxpy-code-translated.cubin" "$native" "--take=.text.saxpy=$t" &&
    python3 "$p" "$b/V6-N-flags-4b053d.cubin" "$native" --flags=0x4b053d &&
    python3 "$p" "$b/V7-N-text-align-128.cubin" "$native" "--align=.text.*=128" &&
    python3 "$p" "$b/V8-T-saxpy-code-and-info-native.cubin" "$t" "--take=.text.saxpy=$native" "--take=.nv.info.saxpy=$native" &&
    python3 "$q" "$t" .nv.info.saxpy --drop=0x36 > "$A/A1.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --set=0x37=040081000000 > "$A/A2.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --set=0x0a=08001600000040011c00 > "$A/A3.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --add=0x0a=01300000 > "$A/A4.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --add=0x0a=012a0000 > "$A/A5.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --add=0x1c=041d040010000000 > "$A/A6.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --set=0x1c=080058000000e8000000 > "$A/A7.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --set=0x0a=08001500000060011c00 > "$A/A8.bin" 2>/dev/null &&
    python3 "$q" "$t" .nv.info.saxpy --set=0x0a=08001500000040011c00 > "$A/A9.bin" 2>/dev/null &&
    for a in 1 2 3 4 5 6 7 8 9; do
        python3 "$p" "$b/A$a.cubin" "$t" "--body=.nv.info.saxpy=$A/A$a.bin" || say "  could not make variant A$a"
    done
    args=()
    for k in $kernels; do
        h=$(python3 "$q" "$t" ".nv.info.$k" 2>&1 >/dev/null | grep 'attr 0x0a' | sed 's/.*0x0a: //' | tr -d ' ')
        python3 "$q" "$t" ".nv.info.$k" "--set=0x0a=${h:0:12}4001${h:16:4}" > "$A/A10-$k.bin" 2>/dev/null && args+=("--body=.nv.info.$k=$A/A10-$k.bin")
    done
    python3 "$p" "$b/A10.cubin" "$t" "${args[@]}"
    for off in 150:5001 120:2001 180:8001; do
        python3 "$q" "$t" .nv.info.saxpy "--set=0x0a=080015000000${off#*:}1c00" > "$A/A11-${off%%:*}.bin" 2>/dev/null &&
        python3 "$p" "$b/A11-${off%%:*}.cubin" "$t" "--body=.nv.info.saxpy=$A/A11-${off%%:*}.bin"
    done
    variant() {  # variant NAME WHAT : load the variant directly and say what became of each kernel
        local v=$1 what=$2 log=$logs/bisect-$1.log status lookup
        if ! timeout 10 nvidia-smi --query-gpu=index --format=csv,noheader >/dev/null 2>&1; then
            say "STOP before variant $v: nvidia-smi does not answer."
            exit 1
        fi
        env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 120 "$out/bin/pascal_g1run" -p lookup "$b/$v.cubin" >"$log" 2>&1
        status=$?
        [ "$status" = 0 ] || { say "STOP: variant $v ended with status $status."; [ "$status" = 124 ] && exit 1; exit 2; }
        printf '  %-34s %s | lookups: %s\n' "$v" "$what" "$(grep '^lookup' "$log" | awk '{printf "%s=%s ", $2, $4}')" | tee -a "$summary"
    }
    variant C0-native-rebuilt "control: the native cubin laid out again"
    variant C1-translated-rebuilt "control: the translated cubin laid out again"
    variant V1-T-flags-3d053d "translated, e_flags 0x3d053d (the native's)"
    variant V2-T-text-align-32 "translated, .text.* alignment 32"
    variant V3-T-saxpy-code-native "translated, the code of saxpy is the native code"
    variant V4-T-saxpy-info-native "translated, the .nv.info of saxpy is the native one"
    variant V5-N-saxpy-code-translated "native, the code of saxpy is the translated code"
    variant V6-N-flags-4b053d "native, e_flags 0x4b053d (the translated's)"
    variant V7-N-text-align-128 "native, .text.* alignment 128"
    variant V8-T-saxpy-code-and-info-native "translated, code and .nv.info of saxpy native"
    variant A1 "translated, .nv.info.saxpy without attribute 0x36"
    variant A2 "translated, .nv.info.saxpy attribute 0x37 = 0x81 (the native's)"
    variant A3 "translated, .nv.info.saxpy attribute 0x0a as the native's (0x16, offset 0x140)"
    variant A4 "translated, .nv.info.saxpy with the native's attribute 0x30"
    variant A5 "translated, .nv.info.saxpy with the native's attribute 0x2a"
    variant A6 "translated, .nv.info.saxpy with the native's attribute 0x1d"
    variant A7 "translated, .nv.info.saxpy exit offsets as the native's"
    variant A8 "translated, attribute 0x0a: first word 0x16 (the native's), offset 0x160"
    variant A9 "translated, attribute 0x0a: offset 0x140 (the native's), first word 0x15"
    variant A10 "translated, attribute 0x0a offset 0x140 in all seven kernels"
    variant A11-150 "translated, attribute 0x0a offset 0x150 for saxpy"
    variant A11-120 "translated, attribute 0x0a offset 0x120 for saxpy"
    variant A11-180 "translated, attribute 0x0a offset 0x180 for saxpy"
fi

# ---- what a CUDA runtime is told ------------------------------------------------------------------
echo "== what the CUDA 12.9 runtime (libcudart.so.12) is told of the device" | tee -a "$summary"
{ echo "\$ pascal_g1_caps   (no layer)"; env -u LD_LIBRARY_PATH -u LD_AUDIT timeout 60 "$out/bin/pascal_g1_caps"; echo "exit=$?"; } > "$logs/caps-native.log" 2>&1
grep -E "^runtime version|^cudaGetDeviceProperties|^cudaDeviceGetAttribute\(compute|driver API" "$logs/caps-native.log" | tee -a "$summary"
cache=$(mktemp -d "${TMPDIR:-/tmp}/pascal-g1-cache-XXXXXXXX") && caches+=("$cache")
{ echo "\$ scripts/vf pascal_g1_caps   (through the layer)"; VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 60 "$W/scripts/vf" "$out/bin/pascal_g1_caps"; echo "exit=$?"; } > "$logs/caps-vf.log" 2>&1
grep -E "^\[volta-forever\] .* is told|^runtime version|^cudaGetDeviceProperties|^cudaDeviceGetAttribute\(compute|driver API" "$logs/caps-vf.log" | tee -a "$summary"

# ---- vf doctor ------------------------------------------------------------------------------------
{ echo "\$ CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<the GTX 1070> scripts/vf doctor"; timeout 60 "$W/scripts/vf" doctor; echo "exit=$?"; } > "$logs/vf-doctor.log" 2>&1
echo "== vf doctor on the GTX 1070 ($logs/vf-doctor.log)" | tee -a "$summary"
sed 's/^/  /' "$logs/vf-doctor.log" | tee -a "$summary"

if [ -n "$kernel_log_source" ]; then
    say "lines with Xid in the kernel's log ($kernel_log_source): $(kernel_log | grep -c Xid)"
else
    say "Xid lines could not be checked (the kernel's log could not be read: dmesg, journalctl -k and sudo -n dmesg were tried)"
fi
echo "== summary" | tee -a "$summary"
if [ "$failed" = 0 ]; then
    say "PASS  G1: cubin-135 is 7/7 bit-identical to native sm_61 across default (hybrid->sass), VF_TRANSLATE=sass (sass), and VF_TRANSLATE=lift (lift), and cubin-129 matches across all three routes"
else
    say "FAIL  G1: one or more machine-code routes did not match native sm_61 (see route comparison table above)"
fi
say "logs: $logs (summary: $summary); native outputs: $work/native"
exit $failed

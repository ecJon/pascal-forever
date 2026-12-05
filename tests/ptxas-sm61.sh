#!/bin/bash
# The whole-module check of the retarget route: what the layer adapts for the Pascal GPU
# (VF_DEVICE_SM=61) must compile as one module with the ptxas of the toolkits, as the driver's
# own compiler of such a GPU compiles it after the load. A function the layer cannot lower is
# made to trap, and a trap compiles; a form that is lowered must lower to what this compiler
# takes. One statement it refuses (`Feature '.relaxed' requires .target sm_70 or higher`, and
# its kind) makes the whole module fail wherever the driver compiles it after the load -- the
# failure of one kernel's launch that every kernel of the image answers, which the GPU suites
# cannot show without the GPU of the class. This is the host-side of
# tests/gpu/pascal_dualgpu.sh's memory-model case.
#
#   tests/ptxas-sm61.sh [FILE]...
#
# Without arguments: every PTX text and fat binary of tests/kernels (the retarget route takes
# the PTX for the architectures the device is not of). The PTX the CUDA 13.5 compiler writes is
# of ISA 9.0, which the ptxas 12.9 of the toolkits does not read (it tops at 8.8); its `.version`
# line is moved to what this ptxas takes -- the driver of the Pascal GPU reads both, and the
# instructions are what either of them checks.
#   VF_TOOL   the vf tool (like tests/sass/compare.sh)
#   VF_PTAS   the ptxas (default toolkits/cuda-12.9.2/bin/ptxas of this tree)
# Exit status: 0 PASS, 1 FAIL, 2 missing prerequisite.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$root/tests/site.env" ] && . "$root/tests/site.env"
: "${VF_TEST_ROOT:=${XDG_CACHE_HOME:-$HOME/.cache}/volta-forever/tests}"
if [ -z "${VF_TOOL:-}" ]; then
    if [ -n "${CARGO_TARGET_DIR:-}" ]; then VF_TOOL=$CARGO_TARGET_DIR/release/vf-translate
    elif [ -x "$root/target/release/vf-translate" ]; then VF_TOOL=$root/target/release/vf-translate
    else VF_TOOL=$(. "$root/scripts/target-dir.sh" && vf_target_dir "$root")/release/vf-translate
    fi
fi
VF_PTAS=${VF_PTAS:-$root/toolkits/cuda-12.9.2/bin/ptxas}
[ -x "$VF_TOOL" ] || { echo "missing: the vf tool at $VF_TOOL (cargo build --release -p vf-cli, or scripts/build.sh)"; exit 2; }
[ -x "$VF_PTAS" ] || { echo "missing: ptxas at $VF_PTAS (scripts/fetch-all.sh redist, or name it with VF_PTAS=)"; exit 2; }

work=$(mktemp -d "${TMPDIR:-/tmp}/vf-ptxas-sm61.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT
export VF_DEVICE_SM=61

fail=0
cases=0
check() {  # check NAME FILE KIND: the retargeted module of FILE compiles whole for sm_61
    local name=$1 file=$2 kind=$3 dir=$work/$1 entry status
    mkdir -p "$dir"
    if ! "$VF_TOOL" adapt "$file" "$dir/adapted" >"$dir/adapt.log" 2>&1; then
        echo "FAIL $name: the tool would not adapt it: $(head -2 "$dir/adapt.log" | tr '\n' ' ')"
        fail=1
        return
    fi
    # PTX text adapts to PTX text; a fat binary adapts to a fat binary whose entries `extract`
    # writes apart.
    if [ "$kind" = fatbin ]; then
        "$VF_TOOL" extract "$dir/adapted" "$dir" >"$dir/extract.log" 2>&1
        if [ "$(ls "$dir"/*.sm_61.ptx 2>/dev/null | wc -l)" = 0 ]; then
            echo "SKIP $name: no retargeted PTX in it"
            return
        fi
        for entry in "$dir"/*.sm_61.ptx; do
            compile_one "$name" "$entry"
        done
    else
        compile_one "$name" "$dir/adapted"
    fi
}

compile_one() {  # compile_one NAME PTX
    local name=$1 entry=$2 status
    # The ISA of the CUDA 13 compiler is past what ptxas 12.9 reads; the driver of the Pascal
    # GPU takes both. What is checked is the instructions.
    sed 's/^\.version .*/.version 8.8/' "$entry" > "$entry.v88"
    if "$VF_PTAS" -arch=sm_61 -o "$entry.cubin" "$entry.v88" 2>"$entry.err"; then
        cases=$((cases + 1))
    else
        status=$(grep -m 2 "error" "$entry.err" | tr '\n' ' ' | cut -c1-200)
        echo "FAIL $name ($(basename "$entry")): ptxas sm_61 refuses the adapted module: $status"
        fail=1
    fi
}

if [ $# -gt 0 ]; then
    for file in "$@"; do
        case "$file" in
            *.fatbin) check "$(basename "$file")" "$file" fatbin ;;
            *) check "$(basename "$file")" "$file" ptx ;;
        esac
    done
else
    for file in "$root"/tests/kernels/*.ptx; do
        [ -e "$file" ] || continue
        check "$(basename "$file")" "$file" ptx
    done
    for file in "$root"/tests/kernels/*.fatbin; do
        [ -e "$file" ] || continue
        check "$(basename "$file")" "$file" fatbin
    done
fi

if [ "$fail" = 0 ]; then
    echo "PASS ptxas-sm61: the retargeted modules of $cases entries compile whole for sm_61"
    exit 0
fi
echo "FAIL ptxas-sm61: a module the layer adapts does not compile for sm_61 (the driver's compiler refuses it, and every kernel of the image answers for it)"
exit 1

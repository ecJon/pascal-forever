#!/bin/bash
# Host tests of the int8-slice stage-1 core (stage 1 of docs/pascal-int8-gemm-design.md §8):
# the window predicate, the convention-B digit split, the 1-seg boundary, bf16 subnormal
# handling, the scale edges, and the integer RNE packers — the exact functions the stage-1
# device kernels call (tests/forward/int8_slice.h, included by both sides). No GPU, no
# NVIDIA files: plain gcc builds of tests/forward/int8_stage1/host_test.c, one mode per
# process. Fail-first convention: six compile-time controls (INT8_CTRL_* in int8_slice.h,
# each corrupting exactly one function) are built beside the clean binary, and each must
# make its mode fail at the check it breaks — the proof that the tests can fail.
#   tests/forward/int8_stage1.sh [OUT_DIR]
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-${TMPDIR:-/tmp}/vf-int8-stage1}
src=$root/tests/forward/int8_stage1
rm -rf "$out"
mkdir -p "$out/bin"

cc=(gcc -O2 -std=gnu11 -Wall -Wextra -Werror -I"$root/tests/forward")
for name in "" L_LOW W_OFF SPLIT_Q0 BF16_SUBEXP ZERO_L RNE_TIE; do
    dir=$out/bin/clean
    def=()
    [ -n "$name" ] && { dir=$out/bin/$name; def=(-D"INT8_CTRL_$name"); }
    mkdir -p "$dir"
    "${cc[@]}" "${def[@]+"${def[@]}"}" -o "$dir/host_test" "$src/host_test.c" -lm || exit 1
done

failed=0
run() {  # run NAME DIR MODE : one mode per process
    log=$out/$1.log
    "$2/host_test" "$3" >"$log" 2>&1
    status=$?
}
pass() {  # pass NAME WHAT : PASS when the program printed "ok" and exited 0
    if [ "$status" = 0 ] && grep -q '^ok ' "$log"; then echo "PASS  $2"
    else echo "FAIL  $2 (status $status, $log)"; failed=1; fi
}
fails() {  # fails NAME WHAT CHECK : PASS when the program failed at the check the control breaks
    if [ "$status" = 0 ]; then
        echo "FAIL  $2: the test passed with the control (${log})"; failed=1
    elif grep '^FAIL ' "$log" | grep -qF -- "$3"; then
        echo "PASS  $2 (failed at: $3)"
    else
        echo "FAIL  $2: the test failed (status $status), but not at the check the control "
        echo "breaks: $3 (${log})"; failed=1
    fi
}

echo "the clean binary, one mode per process:"
for mode in window split oneseg bf16sub scales rne all; do
    run clean-$mode "$out/bin/clean" $mode
    pass clean-$mode "$mode (window predicate vs brute force, convention-B split, 1-seg boundary, bf16 subnormals, scale edges, integer RNE vs fp64)"
done

echo "controls (each must make its mode fail, at the check it breaks):"
run ctl-L_LOW "$out/bin/L_LOW" window
fails ctl-L_LOW "control L_LOW (the one-pass statistic one octave low)" "window: stat vs brute"
run ctl-W_OFF "$out/bin/W_OFF" window
fails ctl-W_OFF "control W_OFF (the window predicate one wider)" "window: window decision"
run ctl-SPLIT_Q0 "$out/bin/SPLIT_Q0" split
fails ctl-SPLIT_Q0 "control SPLIT_Q0 (the low digit one off)" "split: round-trip"
run ctl-BF16_SUBEXP "$out/bin/BF16_SUBEXP" bf16sub
fails ctl-BF16_SUBEXP "control BF16_SUBEXP (subnormals on the normal exponent grid)" "bf16 subnormal"
run ctl-ZERO_L "$out/bin/ZERO_L" scales
fails ctl-ZERO_L "control ZERO_L (all-zero rows leave L wrong)" "scales: all-zero row"
run ctl-RNE_TIE "$out/bin/RNE_TIE" rne
fails ctl-RNE_TIE "control RNE_TIE (the packers break ties upward)" "rne: int vs fp64"
# a control in a mode it does not feed must leave that mode passing (the corruption is scoped)
run ctl-L_LOW-split "$out/bin/L_LOW" split
pass ctl-L_LOW-split "control L_LOW leaves the split mode passing (nu2 is not on the split path)"

exit $failed

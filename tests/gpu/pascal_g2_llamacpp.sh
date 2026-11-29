#!/bin/bash
# Gate G2 (docs/pascal-plan.md section 1) on the GTX 1070: greedy completions of llama.cpp
# v1.1.0 — the CPU backend, the CUDA 13.5 compute_75 PTX build through vf, and the native
# sm_61 build — compared token for token. The builds are not made here (their exact commands
# are in BUILD-NOTES.md); the binaries are looked for where those commands put them.
#   tests/gpu/pascal_g2_llamacpp.sh [UUID]
# Everything is under timeout, in a process of its own; the GPU is chosen by UUID and
# CUDA_DEVICE_ORDER=PCI_BUS_ID, and its name must contain "GTX 1070" or nothing is run.
# Exit status: 0 when the table was produced, 1 when a run failed, 2 when something is missing.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
gpu=${1:-}
if [ -z "$gpu" ]; then
    line=$(nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader 2>/dev/null | grep -i "GTX 1070" | head -1)
    gpu=${line##*, }
fi
[ -n "$gpu" ] || { echo "missing: a GTX 1070 (nvidia-smi names none)" >&2; exit 2; }
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader 2>/dev/null | tr -d '\r')
case $name in *"GTX 1070"*) ;; *) echo "REFUSING: GPU '$gpu' is '$name', not a GTX 1070" >&2; exit 2 ;; esac
command -v nvidia-smi >/dev/null 2>&1 || { echo "missing: nvidia-smi" >&2; exit 2; }

BIN_GPU=${BIN_GPU:-/tmp/g2/build-cuda/bin/llama-completion}
BIN_CPU=${BIN_CPU:-/tmp/g2/build-cpu/bin/llama-completion}
BIN_61=${BIN_61:-/tmp/g2/build-sm61/bin/llama-completion}
MODELS=${MODELS:-/home/ecjon/code/pascal-forever-anchors/g2/models}
OUT=${OUT:-/home/ecjon/code/pascal-forever-anchors/g2/run}
PROMPT=${PROMPT:-$OUT/prompt2.txt}
NPRED=${NPRED:-128}
VF=${VF:-$W/scripts/vf}
for f in "$BIN_GPU" "$BIN_CPU" "$MODELS/qwen2.5-0.5b-instruct-q8_0.gguf" "$PROMPT" "$VF"; do
    [ -e "$f" ] || { echo "missing: $f (BUILD-NOTES.md has the commands that make it)" >&2; exit 2; }
done

run_one() { # out model bin [vf]
    local out=$1 model=$2 bin=$3 vf=${4:-} secs=900
    [ -e "$out" ] && return 0
    echo "== $out"
    if [ -n "$vf" ]; then
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu \
            timeout "$secs" "$VF" "$bin" -m "$model" -no-cnv -fa off -c 1024 \
            -p "$(cat "$PROMPT")" -n "$NPRED" --temp 0 --seed 0 > "$out" 2> "$out.err"
    else
        if [ "$bin" = "$BIN_GPU" ]; then
            CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu \
                timeout "$secs" "$bin" -m "$model" -no-cnv -fa off -c 1024 \
                -p "$(cat "$PROMPT")" -n "$NPRED" --temp 0 --seed 0 > "$out" 2> "$out.err"
        else
            timeout "$secs" "$bin" -m "$model" -no-cnv -fa off -c 1024 \
                -p "$(cat "$PROMPT")" -n "$NPRED" --temp 0 --seed 0 > "$out" 2> "$out.err"
        fi
    fi
    [ $? -eq 0 ] || { echo "FAILED: $out (see $out.err)" >&2; return 1; }
}

python3="$(command -v python3 || true)"
[ -n "$python3" ] || { echo "missing: python3" >&2; exit 2; }
compare() { "$python3" -I "$W/tests/scripts/pascal_g2_compare.py" "$1" "$2" "$PROMPT"; }
[ -e "$W/tests/scripts/pascal_g2_compare.py" ] || { echo "missing: tests/scripts/pascal_g2_compare.py" >&2; exit 2; }

status=0
M8=$MODELS/qwen2.5-0.5b-instruct-q8_0.gguf
run_one "$OUT/g2-cpu.out" "$M8" "$BIN_CPU" || status=1
run_one "$OUT/g2-vf.out" "$M8" "$BIN_GPU" vf || status=1
run_one "$OUT/g2-61.out" "$M8" "$BIN_61" || status=1
echo "== greedy comparisons ($PROMPT, $NPRED tokens), CPU is the reference"
for r in g2-vf g2-61; do
    [ -e "$OUT/$r.out" ] || continue
    echo "-- $r:"
    compare "$OUT/$r.out" "$OUT/g2-cpu.out" || status=1
done
[ -e "$MODELS/qwen2.5-0.5b-instruct-q4_k_m.gguf" ] && {
    M4=$MODELS/qwen2.5-0.5b-instruct-q4_k_m.gguf
    run_one "$OUT/g2-vf-q4.out" "$M4" "$BIN_GPU" vf || status=1
    run_one "$OUT/g2-cpu-q4.out" "$M4" "$BIN_CPU" || status=1
    echo "-- g2-vf on q4_k_m:"
    compare "$OUT/g2-vf-q4.out" "$OUT/g2-cpu-q4.out" || status=1
}
echo "speeds (eval tokens/s):"
grep -h "eval time =" "$OUT"/g2-*.err "$OUT"/g2-*.perf 2>/dev/null | sed 's/^.*eval time =/  eval time =/' || true
exit $status

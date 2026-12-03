#!/bin/sh
# int8_capture.sh -- captured-tensor capture run for docs/pascal-int8-gemm-design.md §7
# (replay protocol), on the GTX 1070 through the volta-forever layer.
#
# The child environment, GPU discipline and CLI shape mirror the verified runner
# /home/ecjon/code/sgsite/runs/qwen-image-40step.sh line for line -- this script does
# NOT edit that runner, it replicates the parts of its contract the capture needs:
#   * flock /tmp/gpu1070.lock around the run (or /tmp/gpu1070.sh when present),
#     PCI GPU 0 checked to be the 1070 (the child selects it by index 0);
#   * the same -u unset list (LD_LIBRARY_PATH, VF_CAPTURE_SM61, VF_SAFE,
#     VF_BF16_FP32_GEMM, VF_VERIFY_SASS, VF_SASS_LIMIT, VF_LOG_LEVEL);
#   * CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0, CUDA_HOME/PATH from
#     $LAYER/toolkits/cuda-13.5.0, fresh VF_PROXY_CACHE per run;
#   * the same `vf <python script> generate --model-path ... --seed 42 ...` command
#     shape, with this repo's tests/gpu/forward/int8_capture.py in bin/sglang's place
#     (bin/sglang IS that same three-line python entry point).
# The capture itself is injected by putting tests/gpu/forward/int8_capture_site on
# PYTHONPATH (its sitecustomize.py hooks the spawn scheduler children; see its header).
#
# Usage: tests/gpu/forward/int8_capture.sh [TAG] [FULLOPT] [STEPS]
#   TAG      run tag, default bf16plain (FULLOPT=0) -- the bf16-GEMM config whose
#            linear GEMMs the VF_INT8_GEMM gate would see
#   FULLOPT  0 (default): no SGLANG_* flags: GGUF dequantizes to bf16, F.linear runs
#            in bf16 (the shim-facing population).
#            1: SGLANG_GGUF_FP32_GEMM=1 + FAST_GGUF_DEQUANT + PASCAL_FAST_SDPA (the
#            verified FULLOPT baseline): the DiT linears run in FP32 (out of gate);
#            its pairs are sampled into the same manifest and reported separately.
#   STEPS    denoise steps, default 40 (the verified reference run length)
# Env: LAYER (default /home/ecjon/code/pascal-forever), CAP_OUT (default
# /tmp/int8-capture/$TAG), INT8_CAPTURE_PLAN (JSON, see sitecustomize.py).
# Sanity: the run's PNG must equal the documented reference for its config
# (FULLOPT=1 hybrid: SHA-256 30f72458... 431279 B; plain FULLOPT=0: prefix
# 301ab7cf..., 431095 B -- /home/ecjon/code/sgsite/runs/RESULTS.md); the script
# prints the SHA it got and states the comparison.
set -eu

TAG=${1:-bf16plain}
FULLOPT=${2:-0}
STEPS=${3:-40}

REPO=$(cd "$(dirname "$0")"/../../.. && pwd)
SITE=/home/ecjon/code/sgsite/site
MODELS=/home/ecjon/models/Qwen-Image-2.1-Uncensored
GPU1070_UUID=GPU-3572ae98-8405-97a3-8f42-df9b9dcd44e3
LAYER=${LAYER:-/home/ecjon/code/pascal-forever}
CAP_OUT=${CAP_OUT:-/tmp/int8-capture/$TAG}
DRIVER=$REPO/tests/gpu/forward/int8_capture.py
CAPSITE=$REPO/tests/gpu/forward/int8_capture_site

case "$FULLOPT" in
    0|1) ;;
    *) echo "ERROR: FULLOPT must be 0 or 1 (got '$FULLOPT')" >&2; exit 1 ;;
esac

if [ -f /tmp/gpu1070.env ]; then
    . /tmp/gpu1070.env
else
    CUDA_DEVICE_ORDER=PCI_BUS_ID
    CUDA_VISIBLE_DEVICES=$GPU1070_UUID
    export CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES
fi

GPU0=$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi -i 0 --query-gpu=name,uuid --format=csv,noheader)
case "$GPU0" in
    *"GTX 1070"*$GPU1070_UUID*) ;;
    *) echo "ERROR: PCI GPU 0 is not the GTX 1070 (got: $GPU0)" >&2; exit 1 ;;
esac

mkdir -p "$CAP_OUT"
chmod 700 "$CAP_OUT"

EXTRA_ENV=""
if [ "$FULLOPT" = "1" ]; then
    EXTRA_ENV="SGLANG_GGUF_FP32_GEMM=1 SGLANG_FAST_GGUF_DEQUANT=1 SGLANG_PASCAL_FAST_SDPA=1"
fi

echo "== int8 capture: TAG=$TAG FULLOPT=$FULLOPT STEPS=$STEPS =="
echo "   dumps -> $CAP_OUT"

# shellcheck disable=SC2086
flock -w 2400 /tmp/gpu1070.lock env \
    -u LD_LIBRARY_PATH \
    -u VF_CAPTURE_SM61 \
    -u VF_SAFE \
    -u VF_BF16_FP32_GEMM \
    -u VF_VERIFY_SASS \
    -u VF_SASS_LIMIT \
    -u VF_LOG_LEVEL \
    $EXTRA_ENV \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_HOME="$LAYER/toolkits/cuda-13.5.0" \
    PATH="$LAYER/toolkits/cuda-13.5.0/bin:$PATH" \
    VF_PROXY_CACHE="$CAP_OUT/vfcache" \
    INT8_CAPTURE_OUT="$CAP_OUT" \
    INT8_CAPTURE_TAG="$TAG" \
    PYTHONPATH="$CAPSITE:$SITE" \
    "$LAYER/scripts/vf" \
    "$DRIVER" \
    generate \
    --model-path "$MODELS" \
    --transformer-weights-path "$MODELS/qwen-image-2.1-step90000-Q4_K_M.gguf" \
    --text-encoder-weights-path "$MODELS/text_encoders/qwen3vl_8b_int8_convrot.safetensors" \
    --prompt "a red apple on a wooden table" \
    --width 512 \
    --height 512 \
    --num-inference-steps "$STEPS" \
    --seed 42 \
    --output-path "$CAP_OUT"

echo "== capture done: $CAP_OUT =="
for png in "$CAP_OUT"/*.png; do
    [ -f "$png" ] || continue
    sha=$(sha256sum "$png" | cut -d' ' -f1)
    size=$(stat -c%s "$png")
    echo "   PNG $(basename "$png") sha256=$sha bytes=$size"
done
du -sh "$CAP_OUT" || true

#!/bin/bash
# Gate G3 of docs/pascal-plan.md, the operations half, on a GTX 1070 (sm_61): the cases of
# tests/gpu/pascal_g3_ops.py from a CUDA 13 PyTorch wheel, each case in a process of its own,
# every result compared with the same wheel's CPU computation. (The engine half of G3 keeps the
# pattern of tests/gpu/pascal_g2_llamacpp.sh; this script is the op set.)
#   tests/gpu/pascal_g3_torch.sh [UUID-OR-PCI-INDEX]
# The GPU is the one named (its UUID is safest); by default the first GTX 1070 of nvidia-smi, by
# its UUID. Nothing runs on a GPU of another name: the script refuses one.
#
# Status 2026-11-30: skeleton, written before a CUDA 13 wheel was on the machine. What works
# today is the dummy path: `--self-check` computes every case twice on the CPU (no GPU, no
# layer), which shows the case set and the comparison work. What the GPU route needs is the
# wheel site: a directory that holds torch (cu130), made outside this tree, with
#   python3 -m pip install --target DIR --index-url https://download.pytorch.org/whl/cu130 \
#       --extra-index-url https://pypi.org/simple torch==2.14.1
# and named by VF_TORCH (default $VF_TEST_ROOT/torch-cu130/site, the same site tests/gpu/torch.sh
# takes). Without it the script says so, runs nothing on the GPU, and ends 0 with the summary
# saying that nothing was verified. docs/pascal-g3-wheel-notes.md is the inventory of what the
# wheel carries (its fatbins decide the route: PTX retargeted, or machine code translated).
#
# Needs: dist/ of this tree (scripts/build.sh), the torch site, python3, nvidia-smi. The CUDA
# 12.9.2 libraries that the forwarding libraries serve to are found as scripts/vf finds them
# (VF_CUDA12 names a directory directly); on a tree without toolkits/cuda-12.9.2 (it is not
# tracked), such as this worktree, VF_CUDA12 has to be set, and vf doctor says MISSING CUDA
# 12.9.2 libraries without it. Without one of the needs it says what is missing and ends with
# status 2 (the wheel site is the exception: it skips, as the head of this file says).
#
# The layer is put in front as tests/gpu/torch.sh puts it: the forwarding libraries named in the
# map that the audit library reads (PyTorch finds NVIDIA's libraries by a path recorded in its
# own, not by the library path), or, with VF_LAUNCHER=1, the launcher of this tree (`vf env`).
#
# Per group (the names of pascal_g3_ops.py --groups): a question to nvidia-smi first (when it
# does not answer, nothing more is launched), then one supervisor process of its own under
# `timeout`, whose workers are one process per case; a case that does not end in VF_CASE_WAIT
# seconds (default 300) is stopped and counted as a CRASH. Then `vf doctor`, captured for the G3
# criterion that every line of it is true on this GPU.
# Exit status: 0 the groups that ran are all ok (or everything skipped, nothing verified), 1 a
# case is DIFFERENT or CRASH or a run stopped, 2 something needed is missing.
set -uo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings
site=${VF_TORCH:-$VF_TEST_ROOT/torch-cu130/site}
gpu=${1:-}
if [ -z "$gpu" ]; then
    line=$(nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader 2>/dev/null | grep -i "GTX 1070" | head -1)
    gpu=${line##*, }
fi
if [ -z "$gpu" ]; then
    echo "missing: a GTX 1070 (nvidia-smi names none)" >&2
    exit 2
fi
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader 2>/dev/null | tr -d '\r')
case $name in
    *"GTX 1070"*) ;;
    *) echo "REFUSING: GPU '$gpu' is '$name', not a GTX 1070: nothing is run" >&2; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu

out=${VF_OUT:-$VF_TEST_ROOT}
logs=$out/logs/pascal-g3
work=$out/pascal-g3
failed=0
skipped=0
selfcheck=
summary=$logs/summary.txt
say() { echo "$*" | tee -a "$summary"; }
missing() { echo "missing: $*" | tee -a "$summary"; exit 2; }

command -v nvidia-smi >/dev/null 2>&1 || missing "nvidia-smi (the GPU is found with it)"
[ -x "$W/dist/lib/libcuda.so.1" ] || missing "the build of this tree (scripts/build.sh)"
command -v python3 >/dev/null 2>&1 || missing "python3"
mkdir -p "$logs" "$work"
: > "$summary"
. "$W/tests/gpu/cache.sh"
caches=()
cleanup() { vf_cleanup_proxy_cache; rm -rf -- "${caches[@]}"; }
trap cleanup EXIT

echo "== GPU: $name ($gpu); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)" | tee -a "$summary"

# ---- the dummy path: the case set on the CPU alone --------------------------------------------------
if [ ! -d "$site/torch" ]; then
    say "SKIP  the wheel site is not there ($site): not even the self-check can run (the head of $0 says how to make it). Nothing was verified."
    skipped=1
else
    if PYTHONPATH=$site timeout 600 python3 "$W/tests/gpu/pascal_g3_ops.py" --self-check > "$logs/self-check.log" 2>&1; then
        say "ok    self-check: every case computed twice on the CPU and agreed ($logs/self-check.log)"
        selfcheck=ok
    else
        status=$?
        if [ "$status" = 3 ]; then
            say "SKIP  self-check: torch is not importable from $site ($logs/self-check.log). Nothing was verified."
            skipped=1
        else
            say "FAIL  self-check: the case set or the comparison is wrong before any GPU ($logs/self-check.log)"
            failed=1
        fi
    fi
fi

# ---- the groups through the layer, one supervisor to a process ---------------------------------------
if [ "$skipped" = 0 ] && [ "$failed" = 0 ]; then
    proxy=${VF_PROXY:-$W/dist/lib}
    map=$(vf_torch_map "$VF_OUT")
    vf_layer "$proxy" "$map"
    if [ "${VF_LAUNCHER:-0}" = 1 ]; then
        prefix=("$W/scripts/vf")
        what="the launcher of this tree"
    else
        prefix=()
        what="the layer by hand (VF_LAUNCHER=1 takes the launcher instead)"
    fi
    groups=$(PYTHONPATH=$site timeout 120 python3 "$W/tests/gpu/pascal_g3_ops.py" --groups) ||
        { say "FAIL  the case set does not build ($site)"; failed=1; }
    export PYTHONPATH=$site
    for group in $groups; do
        if ! timeout 10 nvidia-smi --query-gpu=index --format=csv,noheader >/dev/null 2>&1; then
            say "STOP before $group: nvidia-smi does not answer. Nothing more is launched."
            exit 1
        fi
        log=$logs/$group.log
        cache=$(mktemp -d "${TMPDIR:-/tmp}/pascal-g3-cache-XXXXXXXX") && caches+=("$cache")
        echo "== $group: one process per case, through $what (the layer's cache new)" | tee -a "$summary"
        VF_LOG_LEVEL=2 VF_PROXY_CACHE="$cache" timeout 1800 \
            "${prefix[@]}" python3 "$W/tests/gpu/pascal_g3_ops.py" "$group" > "$log" 2>&1
        status=$?
        case $status in
            0) ;;
            3) say "  $group: SKIP, nothing run on the GPU ($(tail -1 "$log" | head -c 150))"; skipped=1; break ;;
            124) say "STOP: $group did not end in 1800 s. Nothing more is launched."; exit 1 ;;
            *) say "  $group: the supervisor ended with status $status ($log)"; failed=1 ;;
        esac
        for v in ok DIFFERENT refused error CRASH skipped; do
            n=$(grep -c "^$v" "$log" 2>/dev/null || true)
            [ "${n:-0}" -gt 0 ] && say "  $group: $n $v"
        done
        grep -q '^DIFFERENT\|^CRASH' "$log" 2>/dev/null && failed=1
    done
    say "  the layer's refusals of the whole run, by reason (what tells the executor of G3 which cases to widen from):"
    grep -h 'is not given to the program:' "$logs"/*.log 2>/dev/null |
        sed 's/^.*is not given to the program: //' | sort | uniq -c | sort -rn | sed 's/^/    /' | tee -a "$summary"
fi

# ---- vf doctor (the G3 criterion says every line of it is true on this GPU) --------------------------
{ echo "\$ CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu scripts/vf doctor"; \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu timeout 60 "$W/scripts/vf" doctor; echo "exit=$?"; } \
  > "$logs/vf-doctor.log" 2>&1
echo "== vf doctor on the GTX 1070 ($logs/vf-doctor.log)" | tee -a "$summary"
sed 's/^/  /' "$logs/vf-doctor.log" | tee -a "$summary"

echo "== summary" | tee -a "$summary"
if [ "$skipped" = 1 ] && [ "$selfcheck" != ok ]; then
    say "SKIP  G3: nothing was verified (no wheel; the head of $0 says how to make the site)"
elif [ "$skipped" = 1 ]; then
    say "SKIP  G3, the GPU path: the case set passed its CPU self-check, but nothing ran on the GPU (the site has no CUDA torch, or the GPU is not visible; the head of $0 says how to make the site)"
elif [ "$failed" = 0 ]; then
    say "PASS  G3 (operations half so far): the groups that ran agreed with the CPU; what G3 also takes — more cases from the measured refusals, and the engine half — is not done by this skeleton"
else
    say "FAIL  G3: a case differs, or a run stopped (see the groups above)"
fi
say "logs: $logs (summary: $summary)"
exit "$failed"

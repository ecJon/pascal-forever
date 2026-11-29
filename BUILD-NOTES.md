# BUILD-NOTES.md — G2 (llama.cpp CUDA 13 on the GTX 1070), worktree pascal-wt/g2

The gate's wording (docs/pascal-plan.md section 1): a llama.cpp CUDA 13 build, or an equal fp16
GEMM load, producing tokens on the 1070, the greedy sequence matching a CPU reference. What
follows is every command that worked, every number, and every divergence, as measured on this
machine (GTX 1070, GPU-3572ae98-8405-97a3-8f42-df9b9dcd44e3, driver 580.196.11; the RTX 3060 at
index 1 was never used: every run pins CUDA_DEVICE_ORDER=PCI_BUS_ID and the GPU's UUID).

## Result in one paragraph

An unmodified llama.cpp v1.1.0, built by the CUDA 13.5 nvcc for compute_75 PTX only (150 PTX
entries, 0 SASS), runs on the 1070 through `vf`: the layer retargets every module (`.version`/
`.target` for sm_61), the driver JIT-compiles each kernel lazily on first use, cuBLAS/cuBLASLt
are routed to the CUDA 12.9 builds that carry sm_61 code, and llama.cpp's int8 tensor-core MMQ
kernels are given with the tensor-core products emulated (288 int8 mma, 24 ldmatrix, 11 tanh in
4 kernels for the Q8_0 run) instead of refused. Generation works, at native-Pascal speed (189-210
tokens/s decode, vs 195 for a native sm_61 build). Greedy sequences match the CPU reference on a
127-token generation exactly; on two shorter prompts they fork at one token (details below), and
a native sm_61 build of the same commit matches the CPU on the same prompts — the fork comes from
the kernels being compiled for compute_75 (CUDA 13.5 cannot emit Pascal bodies; compute_75 is its
oldest target), not from the layer: with `VF_CAPABILITY=6.1 VF_CAPABILITY_ALL=1` the layer tells
the program 6.1, llama.cpp dispatches its dp4a paths (no emulated kernels at all), and the text is
the same as at 7.5, while perplexity (NLL) agrees with the CPU to ~0.001 nats/token in all three
views. The one place the CUDA 13 route does not match a native build bit-for-bit is the compiled
body of each kernel; nothing measured shows it as more than last-bit arithmetic.

## Stage 1 — the build (CUDA 13.5, compute_75 PTX)

llama.cpp v1.1.0, tag `v1.1.0`, commit `1715275` (shallow clone of
https://github.com/ggml-org/llama.cpp into /tmp/g2/llama.cpp; submodule ggml at "sync : ggml").

    cmake -G Ninja -B /tmp/g2/build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DCMAKE_CUDA_COMPILER=/home/ecjon/code/cuda-local/13.5.0/root/usr/local/cuda-13.5/bin/nvcc \
        -DCMAKE_CUDA_ARCHITECTURES=75-virtual \
        -DCUDAToolkit_ROOT=/home/ecjon/code/cuda-local/13.5.0/root/usr/local/cuda-13.5 \
        -DCMAKE_BUILD_RPATH=/home/ecjon/code/cuda-local/13.5.0/root/usr/local/cuda-13.5/lib64 \
        -DCMAKE_CUDA_FLAGS=-isystem/tmp/g2/include \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF
    ninja -C /tmp/g2/build-cuda -j 24

CMake's spelling of PTX-only is `75-virtual` (`-ptx` is rejected by cmake's validator); it
becomes `--generate-code=arch=compute_75,code=[compute_75]`. cuobjdump of
`bin/libggml-cuda.so.1.1.1`: **150 PTX entries (`sm_75.ptx`, PTX ISA 9.5), 0 ELF entries**.
The PTX contains the Turing tensor-core code llama.cpp compiled for 750: 290760
`mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`, 57088 + 48192 fp16 `mma.sync.m16n8k8`,
69052 `ldmatrix` — these are what the layer emulates per kernel at load.

Build notes (each was a real failure first):
- cmake is not installed on this machine; a portable cmake 3.31.6 tarball was unpacked to
  /tmp/g2/tools (local only).
- `nvml.h` is unconditional in ggml-cuda.cu and this machine has none (driver installed by the
  .run file without dev headers); fetched from NVIDIA's go-nvml repo to /tmp/g2/include (local
  build only, nothing of NVIDIA's is committed to this repository).
- The 13.5 toolkit's lib64 must be given to the linker twice: `-L` alone does not resolve
  transitive deps (`libcudart.so.13, needed by libggml-cuda.so, not found`) — `CMAKE_BUILD_RPATH`
  does it for both link and run.
- Files outside the repository used by these builds: /tmp/g2/include (nvml.h,
  fatbinary_section.h), /tmp/g2/nvonly/nv/target (the real CCCL header, copied from the 13.5
  tree), /tmp/g2/tools (cmake). The 12.9 sm_61 build used
  /home/ecjon/code/pascal-forever-anchors/g2/tools/nvcc129-wrapper (checked into nothing; its
  text is in the run script) and toolkits/cuda-12.9.2/lib64 -> lib (a symlink added in the
  git-ignored toolkits dir of this worktree).

## Stage 2 — the run on the 1070 through vf

    cd /home/ecjon/code/pascal-forever-wt/g2
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=GPU-3572ae98-8405-97a3-8f42-df9b9dcd44e3 \
    ./scripts/vf /tmp/g2/build-cuda/bin/llama-completion \
        -m MODEL -ngl 99 -no-cnv -fa off -c 1024 -p "$(cat PROMPT)" \
        -n 96 --temp 0 --seed 0

(`llama-cli` of v1.1.0 rejects `-no-cnv`; the raw-completion tool `llama-completion` takes it.
`-fa off` keeps flash-attention out; both backends then run the plain attention path.)

Models: Qwen/Qwen2.5-0.5B-Instruct-GGUF q8_0 (675710816 bytes, sha256 ca59ca7f...76844e) and
q4_k_m (491400032 bytes, sha256 74a4da8c...d7a9db), both verified against the HuggingFace LFS
oids after download (ModelScope was used for the bytes after HuggingFace stalled; hashes match
the official uploads). Files at /home/ecjon/code/pascal-forever-anchors/g2/models.

What the layer said (VF_LOG_LEVEL=2), quoted:
- `forwarding to /usr/lib/x86_64-linux-gnu/libcuda.so.580.196.11 (0 of 682 functions absent), adapt on, lazy on, capability by caller`
- `<...>/libcudart.so.13 is told compute capability 7.5: its code starts there` — the CUDA 13
  runtime caller is told 7.5 because its fatbin starts there; this is what drives llama.cpp's
  dispatch (it chose the int8 tensor-core MMQ path).
- Per module: `cuLibraryLoadData of N bytes, XXH64 ...: fat binary without sm_61 code: PTX for
  sm_75 retargeted (1 module ...)` and `lazy: module with N entries: N independent, 0 dependent`,
  `lazy: compiling sub-module for kernel NAME (N bytes)` — kernels JIT one at a time, on demand.
- `emulated in _Z9mul_mat_q...: 192 integer tensor-core products, 16 ldmatrix` (etc.) and the
  closing `4 kernels with emulated instructions were given to the program: 288 integer
  tensor-core products, 24 ldmatrix, 11 tanh` — the mma/ldmatrix kernels ran, emulated, not
  refused; no kernel was refused in any run (no error 218 anywhere).
- `toolkits/cuda-12.9.2/lib/libcublas.so.12 is told the real compute capability: it has code for
  this GPU` (same for cublasLt) — the .so.13 forwarders route to the 12.9 cuBLAS with native
  sm_61 SASS.
- With `VF_CAPABILITY=6.1 VF_CAPABILITY_ALL=1`: `capability 6.1` and `libcudart.so.13 is told
  compute capability 6.1, as VF_CAPABILITY asks`; the tensor-core kernels are then never
  launched (no `emulated` lines) and llama.cpp uses its dp4a paths.

First run: the whole Qwen2.5-0.5B Q8_0 generation finished in ~4.1 s of program time (24 JIT
compilations along the way); 96 requested tokens ended at the model's EOS after 18.

Speed (Q8_0, 0.5B): decode 210.5 tokens/s (prompt2, 127 tokens), 189.8 (cap61 run), 114.9 (the
first, JIT-loaded run); native sm_61 build of the same commit: 195.5 tokens/s decode, 691
tokens/s prefill. CPU (32-thread): 1.8-1.9 tokens/s decode. The route is as fast as native.

## Greedy comparison (temperature 0, seed 0, greedy sampler confirmed in the log)

| run | prompt 1 (short answer) | prompt 2 (127 tokens) | Q4_K_M, prompt 1 |
|---|---|---|---|
| CPU (GGML_CUDA=OFF build) | "Paris is the capital of France, and the Seine River runs through it." | 127 tokens | 95 tokens |
| native sm_61 (12.9 nvcc, no layer) | **identical to CPU** | **identical to CPU** | not run |
| vf, CUDA 13 PTX, told 7.5 | "The capital of France is Paris. The river that runs through Paris is the Seine." | **identical to CPU** (127 tokens) | forks from CPU at token ~26 |
| vf, told 6.1 (VF_CAPABILITY) | same text as told 7.5 | not run | not run |

Prompt texts: /home/ecjon/code/pascal-forever-anchors/g2/run/prompt{,2}.txt. Per-run outputs and
logs: /home/ecjon/code/pascal-forever-anchors/g2/run/ (cpu-first.log, gpu-first.{out,err.log},
gpu-cap61.*, native61-p{1,2}.*, cpu-p2.out, gpu-p2.*, cpu-q4.out, gpu-q4.*, nll-*.txt).

Perplexity (NLL per token, nll-text-big.txt, 3 chunks of 512): CPU [1.0240, 1.0218, 1.0212];
vf told 7.5 [1.0239, 1.0219, 1.0214]; vf told 6.1 [1.0225, 1.0210, 1.0204]. Agreement to
~0.0001-0.0015 nats/token — last-bit arithmetic.

On prompt 1 the fork is at the answer's first token (CPU/native61 prefer " Paris"; the CUDA 13
route prefers "The"); both continuations are plausible and a CPU perplexity run of the two
continuations gives 1.0820 vs 1.1139 per token over the padded text — a near-tie, not a wrong
answer. On prompt 2 all 127 tokens match; on Q4_K_M the first 26 tokens match and then fork.
The native sm_61 build matching the CPU on both prompts shows the CPU reference is reachable on
the GPU; the CUDA 13 route differs because its kernels are compiled for compute_75 — CUDA 13.5
cannot compile Pascal bodies (`--list-gpu-arch` starts at compute_75) — and the different
instruction selection rounds differently at near-ties. Within the CUDA 13 route, dp4a dispatch
(told 6.1) and emulated-tensor-core dispatch (told 7.5) produce byte-identical greedy text,
which is the layer's emulation agreeing with the plain path.

## The native sm_61 reference build (12.9 nvcc)

    cmake -G Ninja -B /tmp/g2/build-sm61 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DCMAKE_CUDA_COMPILER=/home/ecjon/code/pascal-forever-anchors/g2/tools/nvcc129-wrapper \
        -DCUDAToolkit_ROOT=/home/ecjon/code/pascal-forever-wt/g2/toolkits/cuda-12.9.2 \
        -DCMAKE_CUDA_ARCHITECTURES=61-real \
        -DCMAKE_BUILD_RPATH=/home/ecjon/code/pascal-forever-wt/g2/toolkits/cuda-12.9.2/lib \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF

The wrapper (outside the repository) adds what this machine's 12.9 toolkit lacks:
`-isystem scripts/nvcc-host` (the glibc bits/mathcalls.h shadow for the rsqrt/sinpi/cospi
noexcept conflict), `-isystem /tmp/g2/nvonly` (the real CCCL nv/target: the toolkit lacks the
header, and the anchors stub's always-device `NV_IF_ELSE_TARGET` breaks host-side half/bf16 in
llama.cpp's sources — 45 errors in mmvq.cu), `-isystem /tmp/g2/include` (fatbinary_section.h
from the 13.5 tree — the 12.9 pipeline includes it and the local unpack lacks it; plus nvml.h).
Blanket `-isystem` of the 13.5 targets include was tried first and is wrong: its 13.5-only
internal headers leak into the 12.9 device compile (`__nv_idp4a_s_s_impl` unresolved in ptxas).
Also needed: `toolkits/cuda-12.9.2/lib64` as a symlink to `lib` (nvcc and FindCUDAToolkit look
in lib64). cuobjdump: 150 sm_61 cubins, 0 PTX — native SASS.

A first native run aborted at the first SOFT_MAX launch with CUDA error `invalid argument`;
diagnosis (printf of the launch and of ggml's smpbo) showed the launch config legal
(grid (2,14,1), 256 threads, 1152 B shared, sharedMemPerBlockOptin 49152) and a later run of the
same binary succeeded with 72 clean softmax launches and a full generation. The one intervening
difference was a rebuild of libggml-cuda.so; the failing observation (smpbo read as 2^32 inside
soft_max_f32_cuda) could not be reproduced and is recorded here as an unresolved one-off of the
diagnostic builds — the committed notes make no claim beyond that. The /tmp clone of llama.cpp
carries printf-only diagnostics in softmax.cu (cudaPeekAtLastError, non-clearing) and one in
ggml-cuda.cu's init; both are behaviour-neutral and live only in /tmp/g2/llama.cpp.

## What was not verified

- The RTX 3060 was never touched (nothing was run on it).
- Flash attention (`-fa auto`/`on`) was never exercised; the fattn kernels are in the fatbin
  (with mma bodies) but no run launched them.
- The bf16 and fp8 attention variants, the wave-tile MMQ variants, and cuBLAS's own GEMMs: not
  launched by these runs (cuBLAS is loaded and told 6.1; llama.cpp used its own kernels for the
  measured shapes).
- Server/multi-stream workloads, CUDA graphs beyond the default path (graphs were on: `graphs
  reused = 17`), and speculative decoding.
- The one-off native-build failure described above.

## The closing experiment: compute_61 PTX through vf (fork attribution)

The 12.9 nvcc can emit compute_61 PTX — Pascal-true code from a compiler that knows Pascal.
The same source, built PTX-only for compute_61 (`-DCMAKE_CUDA_ARCHITECTURES=61-virtual`, same
wrapper nvcc, /tmp/g2/build-61ptx; diagnostic printfs reverted first, source pristine): 150 PTX
entries, `.target sm_61`, PTX ISA 8.8, 0 SASS, **zero mma/ldmatrix instructions** in the whole
fatbin. Through the same vf harness on the 1070, the layer serves these images without an
adaptation line (no "retargeted": they already carry sm_61 code) and the cudart caller is told
"the real compute capability" (6.1 — its code starts there); the driver JIT compiles them.
Zero refusals, zero emulation.

Greedy results, byte for byte:

| case | CPU | native sm_61 (SASS) | compute_61 PTX via vf | CUDA 13 (compute_75 PTX) via vf |
|---|---|---|---|---|
| Q8_0 prompt 1 | Paris is the capital of France, and the Seine River runs through it. | = CPU | **= CPU = native** | forks at the answer's first token |
| Q8_0 prompt 2 (127 tokens) | — | = CPU | **= CPU = native** | = CPU |
| Q4_K_M prompt 1 | — | forks from CPU at character 120 | = native (forks at 120) | = native = 61ptx (forks at 120) |

This settles the attribution of every fork:
- The compute_61-PTX route matches the native sm_61 build **in every case measured** — the
  layer's PTX route (pass-through + driver JIT) reproduces exactly what the Pascal compiler
  produces, bit for bit at the greedy-sequence level.
- The CUDA 13.5 prompt-1 fork is purely the CUDA 13.5 compiler floor: same layer, same driver,
  same harness — compute_61 PTX matches the CPU where compute_75 PTX forks.
- The Q4_K_M fork is not a compiler or layer effect at all: **the native sm_61 build forks from
  the CPU identically** (all three GPU routes produce the same text, fork at character 120).
  It is llama.cpp's own CUDA-backend-vs-CPU-backend arithmetic at a near-tie (its Q4_K GPU
  kernels vs the CPU's Q4_K kernels), present without any layer.
- G2's strict criterion (greedy == CPU) is met by the compute_61-PTX route on the Q8_0 model on
  both prompts; on Q4_K_M no GPU path — the native build included — matches the CPU, which is a
  llama.cpp property, outside the layer's scope.

Speed (decode tokens/s): compute_61 PTX via vf 196.1 (prompt 1), 216.4 (prompt 2), 240.4
(Q4_K_M, first run includes the JIT); native sm_61 195.5, 204.0, 239.8 — parity with native
throughout. Layer lines of the 61ptx run, quoted: `toolkits/cuda-12.9.2/lib/libcudart.so.12 is
told the real compute capability`; no refusal, no emulation line.

Outputs: /home/ecjon/code/pascal-forever-anchors/g2/run/gpu61ptx-{p1,p2,q4}.{out,perf} and
native61-q4.{out,perf}.

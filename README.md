# pascal-forever

<p align="center">
  <b>Pascal is not dead.</b><br>
  CUDA 13 dropped Pascal. pascal-forever brings it back —<br>
  and now lets a Pascal card share memory with a modern NVIDIA card beside it.
</p>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#running-a-program">Quick start</a> ·
  <a href="#cross-gpu-two-gpus-one-copy">Cross-GPU</a> ·
  <a href="#what-is-verified">Verified</a> ·
  <a href="#documents">Docs</a> ·
  <a href="#licence">License</a>
</p>

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/platform-Linux_x86--64-blue">
  <img alt="cuda" src="https://img.shields.io/badge/CUDA_13-%E2%86%92_Pascal_sm__61-76b900">
  <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-informational">
  <img alt="status" src="https://img.shields.io/badge/status-experimental-orange">
</p>

> English | [简体中文](README.zh-CN.md)

Run CUDA 13 programs on a GTX 1070 (Pascal, sm_61) with a two-letter command
prefix: `vf` — and since 2026-12-06, move data between that Pascal card and a
modern NVIDIA card beside it (tested: RTX 3060) at **10 GB/s** through the
same prefix, with **microsecond-class signaling** down to **0.85 µs** one-way.

Torch 2.14.1+cu130 imports, sees the GPU, and runs real workloads through it —
including **Qwen-Image-2.1** end-to-end via `sglang-diffusion` (512×512, 40
steps: **2.97 s/step** with the full optimized stack, verified against a native
RTX 3060 reference at **37.97 dB PSNR**).

> **A young project, on a young route.** Every number quoted here is from this
> tree's own runs (GTX 1070 + RTX 3060, driver 580.196.11, dated). General op
> coverage is still partial — [the known limits](#status-what-holds-the-rest)
> name what still refuses or hangs. Nothing of NVIDIA's is in the repository.

## News

- **2026-12-06 — cross-GPU copies land.** A CUDA 13 program can move data
  between the Pascal target and a later NVIDIA card beside it through the
  layer: stream, capture and graph forms all take a BAR1-window pipeline —
  100 MiB `cudaMemcpyPeerAsync` through `vf` at **10.0 GB/s** (**1.68×** the
  runtime's own host staging on the same machine), byte-exact everywhere.
  Plus a **dual-mode mailbox** for microsecond-class signaling (one-way
  **0.845 µs** with a resident poller; **3.74 µs** RTT in the SM-free
  wait-value mode), a **persistent-load unit** that puts the kernel side in
  place before the desktop, and a one-process-two-GPU kernel-lookup fix. See
  [Cross-GPU](#cross-gpu-two-gpus-one-copy).
- **2026-12-05 — the mechanism proven end to end.** The dma-buf window route
  (probe, evidence matrix, the sync matrix that fixed the crossing order) and
  the machine runbook — [docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md).
- Earlier: BF16→FP32 GEMM forwarding (**1.77×** on `torch.mm`), Qwen-Image-2.1
  end-to-end (**1.73×** with the optimized stack), the per-kernel SASS-first
  hybrid route.

## Which Pascal cards

**Designed for: every sm_61 Pascal card.** The layer keys on the compute
capability (6.1), never on the chip: by default it translates supported `sm_75`
machine code directly to `sm_61` SASS (`vf-sass`) and falls back per kernel to
lifting to PTX (`vf-lift`) for the driver's own compiler to build `sm_61` code
(with `sm_80` cubins routed directly to `vf-lift`); the forwarding libraries
serve CUDA 12.9.2 builds whose sm_61 machine code runs on every 6.1 card as it
is. In that scope: GTX 1050 through 1080 Ti, TITAN X and Xp, the Quadro P
series, Tesla P40. Everything needs the R580 driver branch (the last with
Pascal support) and Linux x86-64.

**Tested: this project's GTX 1070** (GP104, 8 GB, driver 580.196.11) — every
number quoted here is that board's run, with an RTX 3060 beside it for the
cross-GPU work. No other card has run the gates yet, and until one does this
project claims nothing for it: the cards share the sm_61 architecture, so the
results should carry, but "should" is not this project's word for a result
([AGENTS.md](AGENTS.md): refuse rather than guess). Bringing a card up is one
command:

```sh
tests/gpu/pascal_g1.sh          # the gate: native vs hybrid / sass / lift, bit for bit
```

**Not covered: Tesla P100 (sm_60).** The one Pascal card at compute capability
6.0: the launcher refuses it today, and both translation and lift target
sm_61, which a 6.0 device's JIT does not compile. Supporting it is future
work — likely small, untested, and not claimed until it runs. Smaller cards
(1050 Ti, 1060 3 GB) run out of VRAM sooner; that is capacity, not the route.

## The route: per-kernel SASS-first hybrid (`vf-sass` + `vf-lift` fallback)

A CUDA 13 program carries machine code for sm_75 and later, and CUDA 13's
compilers refuse Pascal as a target. On `sm_61`, pascal-forever runs a
**per-kernel SASS-first hybrid route** by default: it tries word-level machine
code translation (`sm_75 -> sm_61` via `vf-sass`) first, and for any kernel
`vf-sass` refuses, falls back per kernel to **instruction-by-instruction PTX
lifting** (`vf-lift`) compiled by the driver's JIT (`sm_80` cubins route
directly to `vf-lift`):

```
 program (CUDA 13)
   |  libcuda.so.1 (the proxy) intercepts every module the program loads
   |     sm_75 cubin -> per-kernel hybrid route:
   |       - vf-sass (sm_75 -> sm_61 machine code) first
   |       - per-kernel fallback -> vf-lift -> PTX (.target sm_61) -> driver JIT
   |     sm_80 cubin -> vf-lift -> PTX (.target sm_61) -> driver JIT
   |     refused by both -> error 218 naming both reasons
   |  libraries of CUDA 13 names (cuBLAS 13, cuDNN 9.24, ...) are served by
   |     forwarding libraries to their CUDA 12.9.2 builds, which carry sm_61
   |     machine code natively
   v
 a Pascal GPU (sm_61 — the tested board is a GTX 1070)
```

Why this shape: word-level translation (`vf-sass`) avoids driver PTX JIT on
anchored `sm_75` kernels once their `sm_61` encodings, control words, and
scoreboard rules are verified on hardware, while per-kernel `vf-lift` fallback
keeps real CUDA 13 workloads running end-to-end as `vf-sass` coverage grows.
Both paths anchor every semantic to native `sm_61` builds or measured GPU
behavior; any class, field, or semantic neither route knows makes that function
refused at lookup (error 218 naming both reasons) — never silently wrong.

`VF_TRANSLATE=lift` (also selected automatically by `VF_SAFE=1` on `sm_61`)
forces pure PTX lifting for reference comparison; `VF_TRANSLATE=sass` forces
pure word-level translation with no lift fallback.

## Cross-GPU: two GPUs, one copy

**2026-12-06.** A later NVIDIA card beside the Pascal target stops being a
reference device and becomes a participant: the layer wires cross-GPU copies
(stream, capture and graph forms) through **BAR1 dma-buf windows** — the
source writes into a window that lives in the destination's VRAM, over PCIe,
never through system memory.

| Form | Measured (100 MiB, dated 2026-12-06) |
|---|---|
| `cudaMemcpyPeerAsync` / cross-device copies through `vf` | **10.00–10.08 GB/s** (byte-exact; the runtime's own host staging: 5.95–5.98 GB/s → **1.68×**) |
| raw crossing (16 MiB, probe) | 10.27–10.41 GB/s both directions (recorded: docs §9, post-swap 2026-12-06) |
| read-through (BAR1 read path) | ~2.6 GB/s (documented; reads are the slow BAR1 direction) |
| window envelope | 128 MiB (BAR1 is 256 MiB on both cards) |
| same-device copies | untouched — the hook adds ~0.1–0.3 µs/call (measured) |

**Microsecond signaling** — a dual-mode mailbox over the same windows:

| Mode | One-way | Cost |
|---|---|---|
| `ResidentPoll` | **0.845 µs** [0.834–0.860] | holds 1 SM on the receiver while armed |
| `StreamWaitValue` | RTT 3.74 µs [3.02–3.76] | no SM held |

Payloads ≤ 1 KiB; larger messages ride the copy pipeline. The write-combining
drain discipline is built into the API (a naive fire-and-forget store delivers
nothing — measured 0/1000).

**Requirements and honest limits:**

- The kernel side is a **VRAMShare-patched `nvidia_drm` module**
  (`peer_vidmem_dmabuf=1`, insmod-only, reboot returns to stock) — the full
  runbook with every pitfall recorded is
  [docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md); a systemd
  unit shape is documented there too.
- A later NVIDIA card beside the Pascal one (tested: RTX 3060, both links
  Gen3 x16). `cudaDeviceCanAccessPeer` stays 0 — this is not CUDA P2P; the
  layer intercepts the copies, the program just works.
- Fallbacks: missing prerequisites or `VF_SAFE=1` forward every cross copy to
  the driver's own host staging (correct, ~6 GB/s post-swap); `VF_XGPU_DISABLE=1`
  opts out entirely.
- Boundaries (documented in the runbook): captured/graph copies larger than
  one 64 MiB window are left to the driver; the mailbox is host-writer →
  GPU-receiver; the capture windows pin to the first direction pair.

## What is verified

On one GTX 1070 (GP104, sm_61) + RTX 3060, driver 580.196.11, CUDA 12.9.2 and
13.0/13.5 toolchains for the builds:

| Gate | Result |
|---|---|
| The kernels of the G1 corpus (tests/kernels/k_basic.cu), from a CUDA 13 sm_75 cubin through the layer, lifted, driver-compiled | **7/7 bit-identical** to the native sm_61 builds (`cmp` of every output word) |
| A 17-kernel source-twin ladder (wide multiply-adds, division and remainder magics, double-precision reciprocal and sqrt Newton chains, funnel shifts, conversions) | **17/17 bit-identical** |
| Lifted saxpy's own SASS | word-identical to the native sm_61 build |
| torch 2.14.1+cu130 (the real wheel) through the layer | imports; its CUDA 13 kernels lifted and computed; the G3 op set gives **11 of 43 cases ok** — matmul 10/11 (mm f32/f64/f16, tb/bt/tt, bmm, addmm, mv, einsum) plus one layout cast — each case compared against the same wheel's CPU computation |
| The wheel's own kernels (libtorch_cuda.so) | **18,610 of 21,818 lift (85.3%)**; the rest refuse by function with the reason |
| The jump-table twin (a BRX switch) and the module-constant twin (a bank-3 compare), from a cubin ptxas 13.5 builds of [k_switch.ptx](tests/kernels/k_switch.ptx), through the layer | **bit-identical** to the same PTX's native sm_61 build (256 words, each kernel) |
| Pascal BF16→FP32 SGEMM forwarding (`VF_BF16_FP32_GEMM`, default on `sm_61`, disabled by `=0` or `VF_SAFE=1`; `tests/gpu/pascal_bf16_gemm.sh`) | Plain `vf` `torch.mm(4096, 4096)` BF16: **5.23 TFLOPS** vs 2.95 TFLOPS baseline (**1.77×**), 4.72–5.38 TFLOPS across shapes; `max_diff_vs_fp32=0`; all host, launcher, and GPU checks pass |
| **Qwen-Image-2.1** end-to-end via `sglang-diffusion` (GGUF Q4_K_M DiT + ConvRot INT8 Qwen3-VL-8B text encoder + VAE, 512×512, 40 steps, seed 42) | **verified vs native RTX 3060**: plain `vf` **3.38 s/step** steady / **3.46 s/step** avg (PSNR 36.41 dB, 6556 MB); full optimized stack **2.97 s/step** avg / **2.98 s/step** steady (PSNR **37.97 dB**, RGB corr **0.9986**, 147.0 s E2E, 6664 MB); all 5 fused fast paths pass bit-exact self-checks |
| Default per-kernel hybrid route (`pascal` @ `fef566f`: `vf-sass` first + `vf-lift` fallback) | `pascal_g1.sh` passes all 3 columns (hybrid / `sass` / `lift`), `pascal_hybrid.sh` 26/26, `pascal_verify_sass.sh` 8/8; PyTorch 2.14.1+cu130 16 ops **16/16 bit-identical** to `VF_TRANSLATE=lift` (pure `sass`: 9 PASS / 7 REFUSED / 0 wrong); Qwen-Image-2.1 4-step (512×512, seed 42): 47 SASS kernels (5,272 launches, 55.8%) + 59 lifted kernels (4,174 launches), warm 98.83 s vs lift 98.53 s, **byte-identical PNG** (`0bf83b54...`) |
| **Cross-GPU copies** (`tests/gpu/vf_xgpu.sh`, 2026-12-06): 8 copy forms byte-exact both directions; stream, captured (GLOBAL + THREAD_LOCAL) and graph-encoded forms through the BAR1 window pipeline; fallback and `VF_SAFE` paths byte-exact | **PASS**, 100 MiB `cudaMemcpyPeerAsync` **10.00/10.08 GB/s** through the layer; gated crate tests 5/5 (mailbox both modes 200 strict handshakes each, byte-exact) |
| **Mailbox signaling** (X15/X16, 2026-12-06): persistent-poll mode vs wait-value mode, host writer → GPU receiver, payloads ≤ 1 KiB, 200 strict handshakes per mode | one-way **0.845 µs** [0.834–0.860] (resident); RTT 3.739 µs [3.02–3.76] (wait-value, no SM held — occupancy proven by a 2.00× busy-kernel experiment) |

The GPU regression (the corpus, the ladder) is re-run after every change and
has never regressed: bit-identical means bit-identical, every time.

General performance is not systematically benchmarked yet: the Qwen-Image-2.1
and BF16 GEMM timings below are measured on one GTX 1070 for those workloads,
not a general speed claim.

## End-to-end result: Qwen-Image-2.1 on GTX 1070

Generated on a **GTX 1070 (8 GB, sm_61)** running CUDA 13.5 + PyTorch
2.14.1+cu130 through `vf` (`sglang-diffusion`, prompt `"a red apple on a wooden
table"`, 512×512, 40 steps, seed 42, full optimized stack at 2.97 s/step):

![Qwen-Image-2.1 generated on GTX 1070 via pascal-forever](docs/qwen_image_2.1_1070_output.png)

### GTX 1070 progression & comparison (512×512, 40 steps, seed 42)

| Configuration | Steady-state | 40-step avg | Speedup vs baseline | 40-step denoise | E2E total | Peak VRAM | PSNR vs RTX 3060 | RGB corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Verified baseline (BF16 cuBLAS 12.9, unoptimized) | 5.13 s/step | 5.13 s/step | 1.00× | 210.3 s | 238.3 s | 6556 MB | 36.72 dB | 0.9988 |
| **Plain `vf` (pure `pascal-forever`)** — default-on `VF_BF16_FP32_GEMM` + `.maxnreg` spill fix + `LEA scale=0`, zero sglang flags | **3.38 s/step** | **3.46 s/step** | **1.52×** | **141.0 s** | **174.5 s** | **6556 MB** | **36.41 dB** | **0.9977** |
| **Full optimized stack** (`vf` + `SGLANG_GGUF_FP32_GEMM=1` + `SGLANG_FAST_GGUF_DEQUANT=1` + `SGLANG_PASCAL_FAST_SDPA=1`) | **2.98 s/step** | **2.97 s/step** | **1.73×** | **121.7 s** | **147.0 s** | 6664 MB | **37.97 dB** | **0.9986** |
| GP104 theoretical FP32 cuBLAS roofline (14.90 TFLOP / 5.46 TFLOPS) | 2.73 s/step | — | — | — | — | — | — | — |

| Verification check | Measured on GTX 1070 (`vf`) | Reference (native RTX 3060) |
|---|---|---|
| Image quality (full optimized stack, 512×512, 40 steps, seed 42) | PSNR **37.97 dB**, RGB corr **0.99858**, MAE 1.92 / 255 | Native CUDA (same seed, prompt, checkpoint) |
| Text encoder (`"The capital of France is"`) | Top-1 `" Paris"` (logit 23.125), logits cosine **0.9977**, prompt hidden states cosine **0.9939** | Top-1 `" Paris"` (logit 23.5) |
| Fused fast paths (LayerNorm modulation, complex RoPE, Q/K RMSNorm+RoPE+KV packing, SiLU-mul) | **5/5 pass** sglang's bit-exactness self-checks | 5/5 pass |
| Pascal BF16 GEMM forwarding (`VF_BF16_FP32_GEMM`, default on `sm_61`) | **4.72–5.38 TFLOPS** across Qwen-Image & square shapes (`8192³`: 5.24 TFLOPS vs 3.53 baseline) | — |

Notes on this run:
- **What `pascal-forever` does automatically on Pascal (`sm_61`)**:
  - `VF_BF16_FP32_GEMM` is **enabled by default on `sm_61`** (disable with `VF_BF16_FP32_GEMM=0` or `VF_SAFE=1`): widens BF16 inputs to FP32, dispatches native `cublasSgemm_v2` (avoiding cuBLAS 12.9's ~3.2 TFLOPS BF16 path and `cublasLt` `EPILOGUE_BIAS` sm_61 slow tile heuristic), and fuses `alpha`/`beta*C`/`bias`/RNE BF16 rounding in a single epilogue kernel.
  - `vf-lift` preserves `.reqntid`/`.maxntid` and caps `.maxnreg` at `max(regcount, 64)` (same 1024-thread launch envelope on `sm_61`, cutting GDDR5 local-memory spills 2.7–2.9× in hot lifted kernels).
- **Components & sglang adaptations**: GGUF Q4_K_M DiT (sm_80 dequant cubins lifted to sm_61, or optional bitwise-identical sm_61 PTX dequant at 187 GB/s via `SGLANG_FAST_GGUF_DEQUANT=1`), ConvRot INT8 Qwen3-VL-8B text encoder (with native `comfy_kitchen.dequantize_int8_embedding` support in `sglang`), official Qwen-Image VAE, matmul-form RMSNorm variance in `layernorm.py`, and optional FP32 GGUF SGEMM (`SGLANG_GGUF_FP32_GEMM=1`) + unmasked FP32 math SDPA (`SGLANG_PASCAL_FAST_SDPA=1`).
- Known limitation carried by the lift: `cos`/`sin` slow path for `|x| >= 105615` stops at the bank-4 reported trap.

## Status: what holds the rest

The remaining refusals concentrate on:

1. **cudnn 9.24's graph API hangs under the layer** (conv via cudnn): the
   torch conv2d path through cudnn's heuristics does not return. cudnn's own
   kernels load through the layer; the hang is in the API above them. Needs a
   debugger session; recorded with its evidence in
   [docs/pascal-plan.md](docs/pascal-plan.md).
2. **Kernels that read the device-launch state** (constant bank 4: a
   device-side launch's grid and function pointers) are given with that path
   as a **reported trap**: the kernel runs right on every path that does not
   reach one, and stops loudly on a path that does (this driver says 719,
   CUDA_ERROR_LAUNCH_FAILED; a Volta names the same event 710).
3. A long tail of ~3,208 refused kernels remains, each with its reason in the
   layer's log (`VF_LOG_LEVEL=2` names every image and every refused
   function); the biggest share is the TMA-shaped cutlass/flash templates of
   the wheel.

## Running a program

Build (see [Building](#building)), then:

```sh
vf PROGRAM ARGS...
```

The launcher detects the Pascal GPU, sets the target to sm_61, and puts the
layer in front. For a CUDA 13 PyTorch wheel:

```sh
python3 -m pip install --target SITE_DIR torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/cu130
VF_TORCH=SITE_DIR vf PYTHON_SCRIPT ...
```

Torch finds NVIDIA's libraries by paths recorded in its own package; the
audit library substitutes them by name (cuBLAS 13 → the CUDA 12.9.2 build the
forwarding libraries serve, which runs on Pascal natively).

With a later NVIDIA card beside the Pascal one and the cross-GPU kernel side
in place ([docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md)),
cross-GPU copies in that program take the BAR1 window pipeline automatically —
no flags, no API changes. `VF_SAFE=1` turns the pipeline off for reference;
`VF_LOG_LEVEL=1` says once whether it engaged.

## What the tree is

The base project is [volta-forever](https://github.com/nbald/volta-forever):
a compatibility layer that runs CUDA 13 software on Tesla V100 (sm_70), the
last driver branch that supports them. That project's route is word-level
machine-code translation (sm_75 → sm_70), which is what its
[architecture](docs/architecture.md), [translator](docs/translator.md) and
[installation](INSTALL.md) documents describe.

This tree adds the Pascal (`sm_61`) target, the per-kernel hybrid route, the
PTX lift, and the cross-GPU capability:

| Piece | What it does |
|---|---|
| `crates/vf-sass` (`sm_61` path) | Word-level translator (`sm_75 -> sm_61` SASS, control words, scoreboards), tried first on `sm_61` |
| `crates/vf-lift` | The lift: an `sm_75`/`sm_80` cubin's machine code to PTX, function by function, serving per-kernel fallbacks and `VF_TRANSLATE=lift` |
| `crates/vf-adapt` | Decides per image: `sm_75` machine code without PTX on `sm_61` uses `Outcome::Hybrid` by default (`Outcome::Lifted` for `sm_80` or `VF_TRANSLATE=lift`) |
| `crates/vf-proxy` | The `libcuda.so.1` that intercepts module loads, launches, and cross-GPU copies (stream/capture/graph → `src/xgpu.rs`), including per-kernel dual-module routing (`hybrid.rs`) and `VF_VERIFY_SASS` (`verify.rs`) |
| `crates/vf-audit` | The `LD_AUDIT` library that substitutes libraries by name (shared) |
| `crates/vf-fwdgen` | The forwarding libraries: CUDA 13 names served by CUDA 12.9.2 builds (shared) |
| `crates/vf-xgpu` | The cross-GPU mechanism library: BAR1 dma-buf windows, the chunked copy pipelines, the dual-mode mailbox, the exporter attribute rule |
| `docs/pascal-plan.md` | The Pascal plan: the route's record, every gate result, every known problem with its coordinates |
| `docs/pascal-peer-dma-probe.md` | The cross-GPU runbook: the patched `nvidia_drm` setup, every pitfall recorded, the evidence record |

`VF_TRANSLATE=lift` (also selected automatically by `VF_SAFE=1` on `sm_61`)
bypasses `vf-sass` and runs pure PTX lifting for reference comparison;
`VF_TRANSLATE=sass` runs pure word-level `vf-sass` translation with no lift
fallback (refused kernels return error 218).

## Building

```sh
scripts/build.sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Rust 1.88+, gcc, python3. The build installs `dist/lib/libcuda.so.1`,
`dist/lib/libnvJitLink.so.13`, `dist/lib/libvf_audit.so`, the forwarding
libraries, and `dist/bin/vf-lift` — the offline lift:

```sh
vf-lift IN.cubin -o OUT.ptx --report
```

The GPU suites refuse any GPU that is not the named target, so nothing runs
on a card by mistake. The cross-GPU suite wants exactly the Pascal target
plus one later card: `tests/gpu/vf_xgpu.sh` (exits 2 on a wrong pair).

## Documents

| Document | What it covers |
|---|---|
| [AGENTS.md](AGENTS.md) | The agent guide for both routes: refuse rather than guess; every fix with a test that can fail; nothing of NVIDIA's in the repository |
| [INSTALL.md](INSTALL.md) / [LIMITS.md](LIMITS.md) | The base project's install and limits (V100 sm_70 route) |
| [docs/architecture.md](docs/architecture.md) / [docs/translator.md](docs/translator.md) | The base route's architecture and translator |
| [docs/pascal-plan.md](docs/pascal-plan.md) | The Pascal route's plan, record and known problems |
| [docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md) | The cross-GPU runbook: patched `nvidia_drm` setup, every pitfall recorded, the evidence record (E-matrix, X-series experiments) |
| [tests/README.md](tests/README.md) | Every test suite and its variables |

## Joining

**Testers wanted.** The gate above runs on any Pascal card, and a run on a
1060, a 1080 Ti, a Quadro P2000 or a P40 is the difference between
"designed for Pascal" and "verified on Pascal": the [table of
results](#what-is-verified) then says so, and anything that does not carry
becomes a bug with a second GPU to name it. One command, one issue with the
summary — that is the whole job, and it is the most useful help there is
right now. Cross-GPU testers with a Pascal card + one later card (Ampere or
newer) are equally wanted for `tests/gpu/vf_xgpu.sh`.

**Sponsors welcome.** The work so far runs on one card and one person's
time. Cards this project has not seen (a P40, a P100 for the sm_60 question),
driver-accessible machines to test on, and support for the time the long
tail (cuDNN's hang, the TMA-shaped remainder) takes — all of it goes further
with help. Open an issue to reach the project.

## Licence

Apache License 2.0, except `crates/vf-tables` (LGPL-2.1, generated from the
denvdis descriptions of NVIDIA's disassembler) — as the base project.
NVIDIA and CUDA are trademarks of NVIDIA Corporation; this project is
independent of NVIDIA. [License](LICENSE) ·
[Instruction table licence](crates/vf-tables/LICENSE) · [Notices](NOTICE)

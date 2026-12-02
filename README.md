# pascal-forever

**Pascal is not dead.**\
CUDA 13 dropped Pascal.\
pascal-forever brings it back — the goal is all of Pascal, and the runs so
far are on a GTX 1070.

Run CUDA 13 programs on a GTX 1070 (Pascal, sm_61) with a two-letter command
prefix: `vf`. Torch 2.14.1+cu130 imports, sees the GPU, and runs real workloads
through it today — including **Qwen-Image-2.1** end-to-end via
`sglang-diffusion` (512×512, 40 steps, verified against a native RTX 3060
reference at 36.72 dB PSNR).

> **A young project, on a young route.** The route below is new: the results
> quoted here are from this tree's own runs on one GTX 1070 (driver
> 580.196.11). While Qwen-Image-2.1 now runs end-to-end with verified output,
> general op coverage is still partial —
> [the known limits](#status-what-holds-the-rest) name what still refuses or
> hangs. Nothing of NVIDIA's is in the repository; the route works by giving the
> driver what it compiles itself.

## Which Pascal cards

**Designed for: every sm_61 Pascal card.** The layer keys on the compute
capability (6.1), never on the chip: it lifts the program's sm_75 machine
code to PTX, and the driver's own compiler builds each card's machine code
from it; the forwarding libraries serve CUDA 12.9.2 builds whose sm_61
machine code runs on every 6.1 card as it is. In that scope: GTX 1050 through
1080 Ti, TITAN X and Xp, the Quadro P series, Tesla P40. Everything needs the
R580 driver branch (the last with Pascal support) and Linux x86-64.

**Tested: this project's GTX 1070** (GP104, 8 GB, driver 580.196.11) — every
number quoted here is that board's run. No other card has run the gates yet,
and until one does this project claims nothing for it: the cards share the
sm_61 architecture, so the results should carry, but "should" is not this
project's word for a result ([AGENTS.md](AGENTS.md): refuse rather than
guess). Bringing a card up is one command:

```sh
tests/gpu/pascal_g1.sh          # the gate: native vs lifted, bit for bit
```

Post the summary it prints — with the card's name and driver, and the
`[volta-forever]` lines of any failure — as an issue.

**Not covered: Tesla P100 (sm_60).** The one Pascal card at compute
capability 6.0: the launcher refuses it today, and the lift targets sm_61,
which a 6.0 device's JIT does not compile. Supporting it is future work —
likely small, untested, and not claimed until it runs. Smaller cards (1050
Ti, 1060 3 GB) run out of VRAM sooner; that is capacity, not the route.

## The route: sm_75 SASS lifted to PTX

A CUDA 13 program carries machine code for sm_75 and later, and CUDA 13's
compilers refuse Pascal as a target. Pascal-forever takes the sm_75 machine
code **instruction by instruction, and lifts it to PTX** — raising each SASS
instruction to the PTX that computes the same thing — and hands the PTX to
the driver, whose own compiler builds sm_61 code from it:

```
 program (CUDA 13)
   |  libcuda.so.1 (the proxy) intercepts every module the program loads
   |     sm_75 cubin -> vf-lift -> PTX (.target sm_61) -> the driver's JIT
   |  libraries of CUDA 13 names (cuBLAS 13, cuDNN 9.24, ...) are served by
   |     forwarding libraries to their CUDA 12.9.2 builds, which carry sm_61
   |     machine code natively
   v
 a Pascal GPU (sm_61 — the tested board is a GTX 1070)
```

Why this shape: the word-level machine-code translator (the route the base
project, [volta-forever](https://github.com/nbald/volta-forever), built for
Volta) would need Pascal's encodings, control words and scheduling re-derived
— knowledge that only exists in the GPU. The lift needs none of it: the
driver's compiler owns encoding, control words, scheduling and register
allocation. Each SASS instruction is raised to PTX from its recorded
semantics, and every semantic is anchored — either to what a native sm_61
build of the same source computes, or to a measured property of the GPU (for
example, IMAD.HI is the upper half of a product-sum whose addend is the
64-bit register pair at Rc: proven on all 256 inputs of a source twin). A
class, a field or a meaning the lift does not know makes its function
refused, and the program is told at the lookup (error 218) — never silently
wrong.

## What is verified

On one GTX 1070 (GP104, sm_61), driver 580.196.11, CUDA 12.9.2 and 13.0/13.5
toolchains for the builds:

| Gate | Result |
|---|---|
| The kernels of the G1 corpus (tests/kernels/k_basic.cu), from a CUDA 13 sm_75 cubin through the layer, lifted, driver-compiled | **7/7 bit-identical** to the native sm_61 builds (`cmp` of every output word) |
| A 17-kernel source-twin ladder (wide multiply-adds, division and remainder magics, double-precision reciprocal and sqrt Newton chains, funnel shifts, conversions) | **17/17 bit-identical** |
| Lifted saxpy's own SASS | word-identical to the native sm_61 build |
| torch 2.14.1+cu130 (the real wheel) through the layer | imports; its CUDA 13 kernels lifted and computed; the G3 op set gives **11 of 43 cases ok** — matmul 10/11 (mm f32/f64/f16, tb/bt/tt, bmm, addmm, mv, einsum) plus one layout cast — each case compared against the same wheel's CPU computation |
| The wheel's own kernels (libtorch_cuda.so) | **18,610 of 21,818 lift (85.3%)**; the rest refuse by function with the reason |
| The jump-table twin (a BRX switch) and the module-constant twin (a bank-3 compare), from a cubin ptxas 13.5 builds of [k_switch.ptx](tests/kernels/k_switch.ptx), through the layer | **bit-identical** to the same PTX's native sm_61 build (256 words, each kernel) |
| **Qwen-Image-2.1** end-to-end via `sglang-diffusion` (GGUF Q4_K_M DiT + ConvRot INT8 Qwen3-VL-8B text encoder + VAE, 512×512, 40 steps, seed 42) | **verified vs native RTX 3060**: PSNR **36.72 dB**, RGB correlation **0.99884**, MAE 2.04/255; **5.13 s/step** (210.3 s denoise, 25.1 s VAE decode, 6556 MB peak VRAM); all 5 fused fast paths pass bit-exact self-checks |

The GPU regression (the corpus, the ladder) is re-run after every change and
has never regressed: bit-identical means bit-identical, every time.

General performance is not systematically benchmarked yet: the Qwen-Image-2.1
timing below is measured on one GTX 1070 for that workload, not a general speed
claim.

## End-to-end result: Qwen-Image-2.1 on GTX 1070

Generated on a **GTX 1070 (8 GB, sm_61)** running CUDA 13.5 + PyTorch
2.14.1+cu130 through `vf` (`sglang-diffusion`, prompt `"a red apple on a wooden
table"`, 512×512, 40 steps, seed 42):

![Qwen-Image-2.1 generated on GTX 1070 via pascal-forever](docs/qwen_image_2.1_1070_output.png)

| Check | Measured on GTX 1070 (`vf`) | Reference (native RTX 3060) |
|---|---|---|
| Image quality (512×512, 40 steps, seed 42) | PSNR **36.72 dB**, RGB corr **0.99884**, MAE 2.04 / 255 | Native CUDA (same seed, prompt, checkpoint) |
| Text encoder (`"The capital of France is"`) | Top-1 `" Paris"` (logit 23.125), logits cosine **0.9977**, prompt hidden states cosine **0.9939** | Top-1 `" Paris"` (logit 23.5) |
| Fused fast paths (LayerNorm modulation, complex RoPE, Q/K RMSNorm+RoPE+KV packing, SiLU-mul) | **5/5 pass** sglang's bit-exactness self-checks | 5/5 pass |
| Throughput & VRAM | **5.13 s/step** (210.3 s denoising, 25.1 s VAE decode, 238.3 s total pixel pipeline), peak **6556 MB** | — |

Notes on this run:
- Components: GGUF Q4_K_M DiT (sm_80 dequant cubins lifted to sm_61), ConvRot INT8 Qwen3-VL-8B text encoder (with native `comfy_kitchen.dequantize_int8_embedding` support in `sglang`), and official Qwen-Image VAE.
- Also uses a matmul-form RMSNorm variance adaptation in `sglang`'s `layernorm.py` (verified against original `mean` on RTX 3060 at PSNR 43.65 dB, MAE 0.85/255).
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

## What the tree is

The base project is [volta-forever](https://github.com/nbald/volta-forever):
a compatibility layer that runs CUDA 13 software on Tesla V100 (sm_70), the
last driver branch that supports them. That project's route is word-level
machine-code translation (sm_75 → sm_70), which is what its
[architecture](docs/architecture.md), [translator](docs/translator.md) and
[installation](INSTALL.md) documents describe.

This tree adds the Pascal target and the lift route:

| Piece | What it does |
|---|---|
| `crates/vf-lift` | The lift: an sm_75 cubin's machine code to PTX, function by function, refusing by function what it does not know |
| `crates/vf-adapt` (the lift path) | Decides per image: sm_75 machine code without PTX on a Pascal target is lifted (`Outcome::Lifted`) |
| `crates/vf-proxy` | The `libcuda.so.1` that intercepts module loads and launches (shared with the base) |
| `crates/vf-audit` | The `LD_AUDIT` library that substitutes libraries by name (shared) |
| `crates/vf-fwdgen` | The forwarding libraries: CUDA 13 names served by CUDA 12.9.2 builds (shared) |
| `docs/pascal-plan.md` | The Pascal plan: the route's record, every gate result, every known problem with its coordinates |

`VF_TRANSLATE=sass` asks for the word-level route instead of the lift (the
base project's own mechanism, retargeted to sm_61 by this branch's earlier
work) — kept for its own validation.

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
on a card by mistake.

## Documents

The base project's documents ([INSTALL.md](INSTALL.md),
[LIMITS.md](LIMITS.md), [docs/architecture.md](docs/architecture.md),
[docs/translator.md](docs/translator.md)) describe the V100 (sm_70) route and
are accurate for it. The Pascal route's plan, record and known problems are
in [docs/pascal-plan.md](docs/pascal-plan.md).
[AGENTS.md](AGENTS.md) is the agent guide for both routes: refuse rather than
guess; every fix with a test that can fail; nothing of NVIDIA's in the
repository.

## Joining

**Testers wanted.** The gate above runs on any Pascal card, and a run on a
1060, a 1080 Ti, a Quadro P2000 or a P40 is the difference between
"designed for Pascal" and "verified on Pascal": the [table of
results](#what-is-verified) then says so, and anything that does not carry
becomes a bug with a second GPU to name it. One command, one issue with the
summary — that is the whole job, and it is the most useful help there is
right now.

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

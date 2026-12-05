# llama.cpp on Ubuntu with a Tesla V100

## 1. CUDA

On Ubuntu 24.04 x86-64, check for the NVIDIA R580 driver. Reboot if you install it.

```bash
if ! nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | grep -E 'V100.*, 580[.]'; then
  sudo apt update && sudo apt install -y nvidia-driver-580
fi
```

The official CUDA 13 server ships with a separate CUDA runtime archive. Only the native comparison build needs the CUDA 12.9 toolkit. Install it if the compiler is missing. [NVIDIA CUDA packages for Ubuntu 24.04](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/)

```bash
if ! /usr/local/cuda-12.9/bin/nvcc --version 2>/dev/null | grep -q 'release 12.9'; then
  sudo apt update && sudo apt install -y ca-certificates curl
  repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
  curl -fsSL "$repo/cuda-archive-keyring.gpg" | sudo tee /usr/share/keyrings/cuda-archive-keyring.gpg >/dev/null
  echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] $repo/ /" | sudo tee /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list
  sudo apt update && sudo apt install -y cuda-toolkit-12-9
fi
```

## 2. VF

```bash
sudo apt update && sudo apt install -y curl python3 xz-utils
curl -fsSL https://raw.githubusercontent.com/nbald/volta-forever/main/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
vf fetch --all
```

## 3. Engine

Download the CUDA 13.5 server and runtime for the release selected by upstream. Build the native V100 server from that same tag. [Official releases](https://github.com/ggml-org/llama.cpp/releases) · [CUDA build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda)

```bash
(
set -euo pipefail
sudo apt install -y git build-essential cmake ninja-build libssl-dev
mkdir -p ~/llama-v100/cuda13 && cd ~/llama-v100
releases=https://github.com/ggml-org/llama.cpp/releases
tag=$(curl -fsSL "$releases/latest/download/nightly-tag.txt")
for name in llama cudart-llama; do
  curl -fL --retry 3 "$releases/download/$tag/$name-$tag-bin-ubuntu-cuda-13.5-x64.tar.gz" |
    tar -xz --strip-components=1 -C cuda13
done
git clone --depth 1 --branch "$tag" https://github.com/ggml-org/llama.cpp.git src
cmake -S src -B native -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.9 -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build native --target llama-server --parallel 2
)
```

## 4. Test

Download the GGUF once. Both servers use this exact file. [Unsloth Qwen3.5-35B-A3B UD-Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-MTP-GGUF/blob/63af8373893a7a73c6dfcb84cb63d815981da5e0/Qwen3.5-35B-A3B-UD-Q4_K_M.gguf)

```bash
cd ~/llama-v100
model=Qwen3.5-35B-A3B-UD-Q4_K_M.gguf
curl -fL --retry 3 -C - -o "$model" "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-MTP-GGUF/resolve/63af8373893a7a73c6dfcb84cb63d815981da5e0/$model" &&
echo "a20c5a9f0cee94d24af3553e7828df1337c7d24213789911c74e1f4936894936  $model" | sha256sum -c - &&
args=(-m "$model" --alias qwen --host 127.0.0.1 --port 8080 -ngl 999 -np 1 -c 512 -fa on --cache-ram 0 --spec-type none --jinja) &&
LD_LIBRARY_PATH="$PWD/cuda13${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" vf ./cuda13/llama-server "${args[@]}"
```

Wait for the server to listen, then send a request from a second terminal. The expected visible reply is **Paris**.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"What is the capital of France? Answer with just the city name."}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}' |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
```

For the native comparison, stop the CUDA 13 server with Ctrl-C and run this in its terminal. Repeat the same request.

```bash
LD_LIBRARY_PATH="$PWD/native/bin:/usr/local/cuda-12.9/lib64" ./native/bin/llama-server "${args[@]}"
```

## 5. Benchmarks

Run the client once per server, with one GPU and one server running. Its four requests use an independent warm-up, then Kyoto, Lyon and Lima with up to 64 output tokens. It disables prompt reuse and reads the prefill and decode timers returned by llama.cpp. [Common prompts](./benchmarks/prompts.json)

```bash
cd ~/llama-v100
base=https://raw.githubusercontent.com/nbald/volta-forever/main/docs/guides/benchmarks
curl -fsSLO "$base/freetoken.py" && curl -fsSLO "$base/prompts.json"
python3 freetoken.py --url http://127.0.0.1:8080 --disable-prompt-cache
```

Both b12418 servers answered **Paris**. After warm-up, each processed three 227-token prompts with zero cached tokens and generated 64 tokens per prompt. Each server ran in a fresh Ubuntu 24.04.5 environment. The table uses the server’s own prefill and decode timers. [Per-request timings and replies](./benchmarks/common-gguf-q4-k-m.json)

| Build on the same V100 | Median prefill (tokens/s) | Median decode (tokens/s) |
| --- | ---: | ---: |
| Native sm_70, CUDA 12.9.2 | 494.57 | 101.27 |
| Official CUDA 13.5 archive with VF 0.1.1 | 1089.57 | 101.11 |

## 6. Additional notes

Both commands offload all model layers to the V100, enable flash attention and run one sequence at a time. MTP and speculative decoding are disabled. The CUDA 12.9 build runs directly on sm_70. The CUDA 13 build uses VF.

## On a Pascal GPU (GTX 10xx), alone or beside a newer card

The sections above are the V100 guide, measured there. This section is for the Pascal target of
this branch: a GPU of compute capability 6.1, a GTX 10xx card such as the GTX 1070, alone on the
machine or beside a newer card. The layer's Pascal tables cover 6.1; a P100 of 6.0 is not a
target (`docs/pascal-plan.md`, section 3.1). Everything measured below comes from one GTX 1070
(GP104, 8 GB) on driver 580.196.11, with llama.cpp v1.1.0: the commands and the figures are in
[BUILD-NOTES.md](../../BUILD-NOTES.md), and
[tests/gpu/pascal_g2_llamacpp.sh](../../tests/gpu/pascal_g2_llamacpp.sh) is the gate that checks
them. Where a recommendation comes from elsewhere, the text says which; configurations that were
never run end to end in this repository are named as such.

Sections 1 and 2 above apply here as they are — the driver check of section 1 looks for a V100,
and finding none, installs the same R580 driver a Pascal card needs — with two differences: the
CUDA 12.9 toolkit is needed only for the native comparison build (and for the compute_61-PTX
build of the closing experiment in BUILD-NOTES.md), not for the build the Pascal GPU runs; and
`vf doctor` on a machine whose cards are not all of one compute capability refuses to pick a
target and names the variables that pin one. Run it and read every line.

### Why the official CUDA 13.5 binary misdispatches

The official llama.cpp CUDA 13.5 archive does not run right through the layer on Pascal. llama.cpp
chooses its flash-attention kernels while the program runs, and the choice is gated on the highest
architecture compiled into its fatbin that does not exceed the capability the caller is told
(`ggml_cuda_highest_compiled_arch`, in llama.cpp's `ggml/src/ggml-cuda/common.cuh`): it never asks
the device what it is. The layer tells the CUDA 13 runtime of a Pascal target 7.5, the capability
its code starts at; the official fatbin carries code for 7.5 and later, so the gate passes and the
dispatcher names flash-attention kernels that its sm_75 code does not really have: the
tensor-core products of its bf16 MMA kernels need Ampere, and for them the image's sm_75 code
holds only the trap stub that NVIDIA's compilers emit for a kernel built for other GPUs. Launched,
a trap stub ends the context; the layer now refuses one at its call instead (error 218, and a line
naming the kernel — the line style of "has no code in its image" in `AGENTS.md`, section 1). A
second flash-attention kernel that the same dispatch selects asks for 64 KiB of shared memory per
block, where a Pascal GPU takes 48 KiB: the driver refused the launch and the program aborted.
The layer now refuses such a kernel at its lookup, error 218, with a line naming the reason — for
this class, the kernel's request and the device's limit. Either way the program stops: the
refusals are right, and the fix is not a switch of the layer but the build of the next subsection.

### The build that works

Build llama.cpp from the tag of the release, as section 3 above does, with this architecture list.
The CUDA 13.5 toolkit cannot emit Pascal machine code (`nvcc --list-gpu-arch` starts at
compute_75), so nothing of this build contains sm_61 code: what runs on the GPU is the image's
sm_75 machine code, given by the layer (translated, or lifted to PTX that the driver compiles), or
its compute_75 PTX, retargeted for sm_61 and JIT-compiled. The architecture list decides which of
the two each kernel is reached by:

```bash
cmake -S src -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75-real;75-virtual;86-real" \
  -DCMAKE_CUDA_COMPILER=/path/to/cuda-13.5/bin/nvcc \
  -DCUDAToolkit_ROOT=/path/to/cuda-13.5 \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build build-cuda --target llama-server --parallel 2
```

- `75-real` puts real machine code for sm_75 in the image: the code this layer translates, per
  kernel, with a lift-to-PTX fallback for the kernels it refuses (`INSTALL.md`, `VF_TRANSLATE`).
- `75-virtual` keeps the compute_75 PTX beside it: the layer retargets it for sm_61 and the driver
  JIT-compiles it. (CMake's spelling for PTX is `-virtual`; `-ptx` is not accepted by its
  validator, BUILD-NOTES.md.)
- `86-real` keeps real machine code at the highest architecture of the set. The shape is llama.cpp's
  own default for CUDA 13 — its CMake builds virtual architectures to cover the features and real
  ones for the most common GPUs — with 75 made real, because the sm_75 code is what this layer
  translates, and 86 kept real, because it is the code a newer card beside the Pascal runs. With
  this set, llama.cpp's dispatch tables, which it derives from the list of compiled architectures,
  agree with the code the image carries. This is the set that was settled in the troubleshooting
  behind this section; the minimum that would do is not known.

The build the gate measured is a different one: `-DCMAKE_CUDA_ARCHITECTURES=75-virtual`, PTX-only
(BUILD-NOTES.md). It runs the 0.5B completion test of this section's verification through the
layer, and the figures below are its. cuBLAS needs no build: the layer forwards `libcublas.so.13`
to the CUDA 12.9 builds, which carry sm_61 code (BUILD-NOTES.md quotes the line that says so). One
tool-of-v1.1.0 note: `llama-cli` rejects `-no-cnv`; the raw completion tool `llama-completion`
takes it.

### Which GPU, which target, which caches

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=<the GTX 1070: its bus index, or its UUID>
export VF_DEVICE_SM=61
export CUDA_MODULE_LOADING=LAZY
export CUDA_CACHE_MAXSIZE=4294967296
vf ./build-cuda/bin/llama-server "${args[@]}"
```

- `CUDA_DEVICE_ORDER=PCI_BUS_ID`: CUDA orders the devices fastest first by default, so
  `CUDA_VISIBLE_DEVICES=0` does not mean the first card on the bus, and on a mixed machine the
  wrong card is picked. With the order set, the indices are the bus order. Every measured run of
  this section pinned the 1070 this way, by UUID (BUILD-NOTES.md).
- `VF_DEVICE_SM=61`: the target the layer translates for. The launcher needs it where cards of
  more than one compute capability are present, and says so when it is missing.
- `CUDA_MODULE_LOADING=LAZY`: the driver compiles the retargeted PTX kernel by kernel, on first
  use (`lazy: compiling sub-module for kernel NAME` at `VF_LOG_LEVEL=2`). Keep the runtime's
  module loading lazy so it does not adapt and compile every image at the start; eager loading is
  what made a PyTorch start run past ten minutes on a V100 (`LIMITS.md`, "The limits of 0.1.6").
- `CUDA_CACHE_PATH` and `CUDA_CACHE_MAXSIZE`: the driver keeps the compiled code in one cache,
  shared by everything it compiles, oldest used first out. Point `CUDA_CACHE_PATH` at a directory
  that lasts and raise `CUDA_CACHE_MAXSIZE` (the repository's GPU tests set 4294967296;
  `LIMITS.md`, "Several GPUs and NCCL", measured how little the default limit holds when other
  code is compiled too).

### Start a server on one Pascal GPU

```bash
cd ~/llama-pascal
model=MODEL.gguf    # a MoE GGUF, e.g. a Qwen3.5-35B-A3B (UD-)Q4_K_M with its MTP head
args=(-m "$model" --alias qwen --host 127.0.0.1 --port 8080 \
      -ngl 999 -ncmoe 999 --moe-cache-mib 4096 \
      -ot per_layer_token_embd=CPU --no-mmproj-offload \
      -fa off -c 8192 --jinja)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<the GTX 1070> VF_DEVICE_SM=61 \
CUDA_MODULE_LOADING=LAZY CUDA_CACHE_MAXSIZE=4294967296 \
vf ./build-cuda/bin/llama-server "${args[@]}"
```

Each option, and where it comes from:

- `-ngl 999 -ncmoe 999`: every layer on the GPU, and the expert weights of every MoE layer in RAM
  (`-ncmoe` is llama.cpp's `--n-cpu-moe`). Part of the session's configuration.
- `--moe-cache-mib N`: a GPU cache, N MiB, for the experts kept in RAM, so the hot experts stay on
  the card; llama.cpp's help says it is split across GPUs like the layers of `--tensor-split`.
  Choose N from the VRAM left after the dense weights and the context (the 4096 above is
  illustrative; the session's sizes are not recorded here).
- `-ot per_layer_token_embd=CPU`: an MTP checkpoint carries per-layer n-gram embedding tables;
  this override keeps them in RAM. Part of the session's configuration.
- `--no-mmproj-offload`: keeps a multimodal projector off the GPU. Part of the session's
  configuration.
- `-fa off`: no flash attention. Measured on this path
  (`tests/gpu/pascal_g2_llamacpp.sh`, BUILD-NOTES.md): flash attention was never exercised on
  Pascal — the fattn kernels carry tensor-core bodies, and one of them asks for more shared
  memory than a Pascal block may have.
- `-c`: what the VRAM left allows (the gate ran `-c 1024`).

This is the configuration of the session behind this section, on this machine; this repository
holds no benchmark of it.

### Two GPUs: the Pascal beside a newer card

A newer card beside the Pascal (the machine of the measurements has an RTX 3060 at the next bus
slot) can take part with `--tensor-split`: llama.cpp splits the layers, and the MoE cache, in the
ratio given. `-ts 8,12` with a GTX 1070 (8 GB) and an RTX 3060 (12 GB) is the ratio of the two
memories. Show both cards to CUDA in bus order and keep the layer's target on the Pascal:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=<the GTX 1070>,<the RTX 3060>
export VF_DEVICE_SM=61
# ... the rest as above ...
vf ./build-cuda/bin/llama-server "${args[@]}" -ts 8,12
```

The Pascal's contexts are served by the layer as everywhere in this section; the newer card's own
contexts take the image's sm_86 code, which is what `86-real` is in the build: where the process
has a card the layer does not adapt code for, a library is loaded whole and every lookup is
answered in the context it is made in, so the driver gives each card its own code — a kernel that
is a diagnostic stub in the sm_75 code launches and computes on the newer card, and is refused
(218) on the Pascal. The entries of a library compressed with `nvcc -compress-mode=size` (what
llama.cpp's default build uses) survive the adaptation, so the newer card runs its own code of
those too; and a kernel whose code holds an fp16 tensor-core product (the `mma` kernels of the
lightning indexer) is refused on the Pascal with a line that says so, so that the module the
driver compiles there is usable whole — without the refusal the compiler refuses every kernel of
such a library there, and llama.cpp stops at its first graph compute with `a PTX JIT compilation
failed`. A library whose image is machine code alone (the bf16 kernel modules of CUDA 12.9's
cuBLAS, one sm_80 cubin per family) keeps that machine code beside the lifted PTX, so the newer
card's bf16 products run its own kernels and the Pascal's keep the layer's widening and
refusals — where the machine code was dropped, cuBLAS's kernel of a small product failed on the
newer card with an internal error and ended the server at its first request.
`tests/gpu/pascal_dualgpu.sh` verifies this mechanism end to end on this
machine's two cards; the single-GPU route is the one measured (BUILD-NOTES.md), and this two-card
configuration is written as the session settled it, and has not been run end to end in this
repository.

### Reading what the layer says

`AGENTS.md`, section 1, is the authority on every line that starts with `[volta-forever]`. On this
path, the lines seen were (BUILD-NOTES.md, `VF_LOG_LEVEL=2`):

- `libcudart.so.13 is told compute capability 7.5: its code starts there` — this is what drives
  llama.cpp's dispatch. A build of compute_61 PTX only is told the real 6.1 instead (BUILD-NOTES.md).
- `fat binary without sm_61 code: PTX for sm_75 retargeted (1 module ...)`, then, per kernel on
  first use, `lazy: compiling sub-module for kernel NAME (N bytes)`.
- `emulated in NAME: 192 integer tensor-core products, 16 ldmatrix` and the closing
  `4 kernels with emulated instructions were given to the program: 288 integer tensor-core
  products, 24 ldmatrix, 11 tanh` — llama.cpp's int8 tensor-core MMQ kernels, given with the
  products emulated instead of refused. Launch and check the output, and measure before drawing
  conclusions about speed.
- `toolkits/cuda-12.9.2/lib/libcublas.so.12 is told the real compute capability: it has code for
  this GPU` (the same for cublasLt) — the `.so.13` forwarders route to cuBLAS 12.9.

The refusals of the misdispatch above read as the lookup and call refusals of `AGENTS.md`,
section 1: a kernel that asks for more shared memory per block than the device takes is refused at
its lookup (error 218, a line naming the reason), and a body that is a trap stub is given at the
lookup, as NVIDIA's driver gives it, and refused at its call (error 218). Neither is to be weakened
away: the remedy is `-fa off`, or the build of this section.

### MTP

llama.cpp spells multi-token prediction `--spec-type draft-mtp --spec-draft-model FILE`. On this
fork it has not been verified: no run of this section measured MTP, and BUILD-NOTES.md lists
speculative decoding among what was not verified. What is known is the memory shape of an MTP
checkpoint: its per-layer n-gram embedding tables are what `-ot per_layer_token_embd=CPU` keeps in
RAM (the session behind this section). If you try it, compare greedy tokens against the same
server with `--spec-type none`, as the verification below does, and say what you compared.

### Verify before you believe it

The gate is `tests/gpu/pascal_g2_llamacpp.sh [UUID]`: it runs the CPU backend, the CUDA 13.5
build through vf, and a native sm_61 build (the CUDA 12.9 toolkit) on Qwen2.5-0.5B at temperature
zero, seed zero, and compares the greedy sequences token for token, the CPU as the reference. The
binaries are looked for where the commands of BUILD-NOTES.md put them. What it measured:

- Greedy: the CUDA 13.5 route through the layer matches the CPU on the 127-token prompt exactly.
  On the short-answer prompt it forks at the answer's first token, and the same layer running a
  compute_61-PTX build matches the CPU byte for byte — the fork is the CUDA 13.5 compiler floor
  (compute_75 is its oldest target), not the layer. On Q4_K_M every GPU route forks from the CPU
  identically, the native sm_61 build included: llama.cpp's own backend arithmetic at a near tie,
  present without the layer. Perplexity agrees with the CPU to 0.0001–0.0015 nats per token in
  all views (CPU, told 7.5, told 6.1). (BUILD-NOTES.md.)
- Speed, Q8_0 0.5B: decode at 210.5 tokens/s against 195.5 for the native sm_61 build; the
  compute_61-PTX route at 196.1, 216.4 and 240.4 against the native build's 195.5, 204.0 and 239.8
  over the same prompts — parity with native. The first run paid 24 JIT compilations (114.9
  tokens/s); the driver's cache removes that afterwards. A native sm_61 build prefills at 691
  tokens/s; quantized prefill through the emulated MMQ kernels is the slow path, and a known open
  item of the plan tracks Q4_K_M prefill at 6.3 tokens/s (`docs/pascal-plan.md`, section 1).
  Measure before deciding. (BUILD-NOTES.md.)
- Not measured by the gate: flash attention (never launched on Pascal), the bf16 and fp8 attention
  variants, the wave-tile MMQ variants, cuBLAS's own GEMMs, server and multi-stream workloads,
  speculative decoding (BUILD-NOTES.md, "What was not verified").

For your own run, the reference is the CPU backend of the same build, or a native sm_61 build
(`-DCMAKE_CUDA_ARCHITECTURES=61-real` with the CUDA 12.9 toolkit), greedy at temperature zero. To
tell whether a difference comes from an opt-in of the layer, run again with `VF_SAFE=1` (exactly
`1`): on a Pascal target it switches the translation to pure lift and turns off the default-on
BF16→FP32 GEMM path, and says what it turned off; the capability told does not change
(`INSTALL.md`, "Environment variables"). If you want a different dispatch instead of a different
translation, `VF_CAPABILITY=6.1 VF_CAPABILITY_ALL=1` tells the program the card's real 6.1:
llama.cpp then dispatches its dp4a paths, with no emulated kernels at all, and the greedy text
measured was the same as at 7.5 while perplexity agreed with the CPU to the same margin
(BUILD-NOTES.md). Record which API reported the value, as `AGENTS.md` asks.

### Benchmarks

Follow the protocol of [docs/guides/benchmarks/README.md](./benchmarks/README.md): one model
loaded and the server idle, speculative decoding off, the server's own prefill and decode timers,
three measured prompts of 64 output tokens after an independent warm-up, medians reported
separately. The tables there hold no Pascal figures yet; say which build and which architecture
list produced yours.

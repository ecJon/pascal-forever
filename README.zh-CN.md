# pascal-forever

<p align="center">
  <b>Pascal 没有死。</b><br>
  CUDA 13 抛弃了 Pascal，pascal-forever 把它带回来——<br>
  并且让 Pascal 显卡与旁边的现代 NVIDIA 显卡共享内存、协同工作。
</p>

<p align="center">
  <a href="#最新动态">最新动态</a> ·
  <a href="#运行程序">快速开始</a> ·
  <a href="#跨卡拷贝两块显卡一条通路">跨卡拷贝</a> ·
  <a href="#已验证内容">已验证</a> ·
  <a href="#文档">文档</a> ·
  <a href="#许可证">许可证</a>
</p>

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/platform-Linux_x86--64-blue">
  <img alt="cuda" src="https://img.shields.io/badge/CUDA_13-%E2%86%92_Pascal_sm__61-76b900">
  <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-informational">
  <img alt="status" src="https://img.shields.io/badge/status-experimental-orange">
</p>

[English](README.md) | 简体中文

用两字母前缀 `vf` 在 GTX 1070（Pascal，sm_61）上运行 CUDA 13 程序——自 2026-12-06 起，还能以 **10 GB/s** 的速率在同前缀下向旁边的现代 NVIDIA 显卡（实测：RTX 3060）搬运数据，微秒级信令低至**单向 0.85 µs**。

Torch 2.14.1+cu130 可正常导入、识别 GPU 并跑真实负载——包括通过 `sglang-diffusion` 端到端运行的 **Qwen-Image-2.1**（512×512、40 步：完整优化栈 **2.97 秒/步**，与原生 RTX 3060 参照对比 **37.97 dB PSNR**）。

> **年轻的项目，年轻的路。** 本文引用的每个数字都来自本仓库在自己的设备上的实测（GTX 1070 + RTX 3060，驱动 580.196.11，均注日期）。通用算子覆盖仍不完整——[已知边界](#状态其余部分)列出了仍然拒绝或挂起的部分。仓库中不含任何 NVIDIA 的物件。

## 最新动态

- **2026-12-06 —— 跨卡拷贝落地。** CUDA 13 程序现在可以经由本层在 Pascal 目标卡与旁边的现代 NVIDIA 卡之间搬运数据：流、捕获、图三种形态全部走 BAR1 窗口管线——100 MiB `cudaMemcpyPeerAsync` 经 `vf` 达 **10.0 GB/s**（是同一机器上 runtime 自带 host staging 的 **1.68×**），全程逐字节精确。另有**双模式邮箱**提供微秒级信令（常驻轮询单向 **0.845 µs**；不占 SM 的 wait-value 模式 RTT **3.74 µs**）、在桌面前就位的**内核模块持久加载 unit**，以及一进程双 GPU 的内核查找修复。见[跨卡拷贝](#跨卡拷贝两块显卡一条通路)。
- **2026-12-05 —— 机制端到端验证完成。** dma-buf 窗口路线（探针、证据矩阵、钉死跨越时序的同步矩阵）与机器操作单——[docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md)。
- 更早：BF16→FP32 GEMM 转发（`torch.mm` 上 **1.77×**）、Qwen-Image-2.1 端到端（优化栈 **1.73×**）、逐内核 SASS 优先混合路线。

## 哪些 Pascal 卡

**设计目标：所有 sm_61 Pascal 卡。** 本层只认计算能力（6.1），不认芯片型号：默认把支持的 `sm_75` 机器码直接翻译为 `sm_61` SASS（`vf-sass`），`vf-sass` 拒绝的内核逐个回退到**逐指令 PTX 提升**（`vf-lift`）交驱动 JIT 编译 `sm_61` 代码（`sm_80` cubin 直接走 `vf-lift`）；转发库以 CUDA 13 的名字服务 CUDA 12.9.2 构建，后者自带的 sm_61 机器码在任何 6.1 卡上都按原样直接运行。此范围内包括：GTX 1050 至 1080 Ti、TITAN X 与 Xp、Quadro P 系列、Tesla P40。全部需要 R580 驱动分支（最后支持 Pascal 的分支）与 Linux x86-64。

**实测：本项目的 GTX 1070**（GP104，8 GB，驱动 580.196.11）——本文每个数字都是这块板的实测，另有一块 RTX 3060 用于跨卡工作。尚无其他卡跑过门禁，在跑过之前本项目对它们不作任何声明：这些卡共享 sm_61 架构，结果理应可迁移，但"理应"不是本项目对结果的用词（[AGENTS.md](AGENTS.md)：宁可拒绝，不可猜）。把一块卡带起来只需一条命令：

```sh
tests/gpu/pascal_g1.sh          # 门禁：原生 vs hybrid / sass / lift，逐位一致
```

**未覆盖：Tesla P100（sm_60）。** 唯一计算能力 6.0 的 Pascal 卡：launcher 目前拒绝它，翻译与提升都以 sm_61 为目标，6.0 设备的 JIT 编译不了。支持它是未来的工作——工作量可能不大，但在跑通之前不作声明。更小的卡（1050 Ti、1060 3 GB）会更早耗尽显存；那是容量问题，不是路线问题。

## 路线：逐内核 SASS 优先混合（`vf-sass` + `vf-lift` 回退）

CUDA 13 程序携带 sm_75 及之后的机器码，而 CUDA 13 的编译器拒绝 Pascal 作为目标。在 `sm_61` 上，pascal-forever 默认运行**逐内核 SASS 优先混合路线**：先尝试字级机器码翻译（`sm_75 -> sm_61`，经 `vf-sass`），`vf-sass` 拒绝的内核逐个回退到**逐指令 PTX 提升**（`vf-lift`）由驱动 JIT 编译 `sm_61` 代码（`sm_80` cubin 直接走 `vf-lift`）：

```
 程序（CUDA 13）
   |  libcuda.so.1（代理）拦截程序加载的每个模块
   |     sm_75 cubin -> 逐内核混合路线：
   |       - 先 vf-sass（sm_75 -> sm_61 机器码）
   |       - 逐内核回退 -> vf-lift -> PTX（.target sm_61）-> 驱动 JIT
   |     sm_80 cubin -> vf-lift -> PTX（.target sm_61）-> 驱动 JIT
   |     双双拒绝 -> 返回 218 错误并写明两个原因
   |  CUDA 13 名字的库（cuBLAS 13、cuDNN 9.24……）由转发库以名字服务到
   |     其 CUDA 12.9.2 构建——后者原生携带 sm_61 机器码
   v
 一块 Pascal GPU（sm_61——实测的板卡是 GTX 1070）
```

为什么是这个形状：字级翻译（`vf-sass`）在其 `sm_61` 编码、控制字与记分板规则经硬件验证后，让锚定的 `sm_75` 内核避开驱动端的 PTX JIT；而逐内核的 `vf-lift` 回退让真实 CUDA 13 负载在 `vf-sass` 覆盖扩大期间仍能端到端运行。两条路线都把每条语义锚定到原生 `sm_61` 构建或实测的 GPU 行为；任何一条路线都不认识的类、字段或语义，都会让该函数在查找时被拒绝（错误 218，写明两个原因）——绝不默默出错。

`VF_TRANSLATE=lift`（`sm_61` 上 `VF_SAFE=1` 也会自动选择）强制纯 PTX 提升用于参照对比；`VF_TRANSLATE=sass` 强制纯字级翻译、无提升回退。

## 跨卡拷贝：两块显卡，一条通路

**2026-12-06。** Pascal 目标卡旁边的现代 NVIDIA 卡不再只是参照设备，而是参与者：本层把跨 GPU 拷贝（流、捕获、图三种形态）接到 **BAR1 dma-buf 窗口**上——源侧写进一个驻留在目的端显存里的窗口，走 PCIe，**不经过系统内存**。

| 形态 | 实测（100 MiB，2026-12-06） |
|---|---|
| 经 `vf` 的 `cudaMemcpyPeerAsync` / 跨设备拷贝 | **10.00–10.08 GB/s**（逐字节精确；runtime 自带 host staging：5.95–5.98 GB/s → **1.68×**） |
| 原始跨越（16 MiB，探针） | 双向均 10.27–10.41 GB/s（记录：docs §9，2026-12-06 换位后复测） |
| 读越（BAR1 读路径） | ~2.6 GB/s（已文档化；读是 BAR1 的慢方向） |
| 窗口包络 | 128 MiB（两卡 BAR1 均为 256 MiB） |
| 同设备拷贝 | 不受影响——钩子每次调用仅增加 ~0.1–0.3 µs（实测） |

**微秒级信令**——同一窗口上的双模式邮箱：

| 模式 | 单向 | 代价 |
|---|---|---|
| `ResidentPoll` | **0.845 µs** [0.834–0.860] | 武装期间占接收端 1 个 SM |
| `StreamWaitValue` | RTT 3.74 µs [3.02–3.76] | 不占 SM |

载荷 ≤ 1 KiB；更大的消息走拷贝管线。写合并（WC）的排空纪律内建于 API（天真的即发即忘 store 什么都送不到——实测 0/1000）。

**要求与诚实的边界：**

- 内核侧是一个 **VRAMShare 补丁版 `nvidia_drm` 模块**（`peer_vidmem_dmabuf=1`，仅 insmod 进内存，重启即回 stock）——记录了全部坑位的完整操作单在 [docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md)，其中也给出了 systemd unit 的形态。
- Pascal 卡旁需有一块更新的 NVIDIA 卡（实测：RTX 3060，两侧链路均 Gen3 x16）。`cudaDeviceCanAccessPeer` 保持为 0——这不是 CUDA P2P；本层拦截拷贝，程序无需感知。
- 回退：前置缺失或 `VF_SAFE=1` 时，每笔跨卡拷贝转发给驱动自带的 host staging（结果正确，换槽后 ~6 GB/s）；`VF_XGPU_DISABLE=1` 彻底退出。
- 边界（操作单已记录）：超过单个 64 MiB 窗口的捕获/图拷贝交由驱动处理；邮箱为宿主写 → GPU 收方向；捕获窗口钉住首个方向对。

## 已验证内容

在一块 GTX 1070（GP104，sm_61）+ RTX 3060 上，驱动 580.196.11，构建用 CUDA 12.9.2 与 13.0/13.5 工具链：

| 门禁 | 结果 |
|---|---|
| G1 语料（tests/kernels/k_basic.cu）的内核，从 CUDA 13 sm_75 cubin 经本层提升、驱动编译 | 与原生 sm_61 构建**逐位一致**（7/7，每个输出字 `cmp`） |
| 17 内核源孪生梯子（宽乘加、除法/取余魔数、双精度倒数与 sqrt 牛顿链、漏斗移位、转换） | **17/17 逐位一致** |
| 提升 saxpy 自身的 SASS | 与原生 sm_61 构建逐字一致 |
| 真实 torch 2.14.1+cu130 轮子经本层 | 导入；其 CUDA 13 内核提升并正确计算；G3 算子集 **43 例中 11 例 ok**——matmul 10/11（mm f32/f64/f16、tb/bt/tt、bmm、addmm、mv、einsum）加一个布局 cast——每例与同轮子的 CPU 计算对比 |
| 轮子自带的内核（libtorch_cuda.so） | **21,818 个中提升 18,610（85.3%）**；其余按函数拒绝并给出原因 |
| 跳转表孪生（BRX switch）与模块常量孪生（bank-3 比较），来自 ptxas 13.5 对 [k_switch.ptx](tests/kernels/k_switch.ptx) 构建的 cubin，经本层 | 与同一 PTX 的原生 sm_61 构建**逐位一致**（每内核 256 字） |
| Pascal BF16→FP32 SGEMM 转发（`VF_BF16_FP32_GEMM`，`sm_61` 上默认开，`=0` 或 `VF_SAFE=1` 关；`tests/gpu/pascal_bf16_gemm.sh`） | 纯 `vf` `torch.mm(4096, 4096)` BF16：**5.23 TFLOPS** vs 基线 2.95 TFLOPS（**1.77×**），跨形状 4.72–5.38 TFLOPS；`max_diff_vs_fp32=0`；宿主、launcher、GPU 检查全过 |
| **Qwen-Image-2.1** 端到端（`sglang-diffusion`，GGUF Q4_K_M DiT + ConvRot INT8 Qwen3-VL-8B 文本编码器 + VAE，512×512、40 步、seed 42） | **与原生 RTX 3060 对比验证**：纯 `vf` 稳态 **3.38 秒/步** / 平均 **3.46 秒/步**（PSNR 36.41 dB，6556 MB）；完整优化栈平均 **2.97 秒/步** / 稳态 **2.98 秒/步**（PSNR **37.97 dB**，RGB 相关 **0.9986**，端到端 147.0 s，6664 MB）；5 条融合快路径全部通过位精确自检 |
| 默认逐内核混合路线（`pascal` @ `fef566f`：`vf-sass` 优先 + `vf-lift` 回退） | `pascal_g1.sh` 三列全过（hybrid / `sass` / `lift`）、`pascal_hybrid.sh` 26/26、`pascal_verify_sass.sh` 8/8；PyTorch 2.14.1+cu130 16 算子与 `VF_TRANSLATE=lift` **16/16 逐位一致**（纯 `sass`：9 PASS / 7 REFUSED / 0 wrong）；Qwen-Image-2.1 4 步（512×512，seed 42）：47 个 SASS 内核（5,272 次发射，55.8%）+ 59 个提升内核（4,174 次发射），热身 98.83 s vs 提升 98.53 s，**PNG 逐字节一致**（`0bf83b54...`） |
| **跨卡拷贝**（`tests/gpu/vf_xgpu.sh`，2026-12-06）：8 种拷贝形态双向逐字节精确；流、捕获（GLOBAL + THREAD_LOCAL）与图编码形态全部经 BAR1 窗口管线；回退与 `VF_SAFE` 路径逐字节精确 | **PASS**，100 MiB `cudaMemcpyPeerAsync` 经本层 **10.00/10.08 GB/s**；crate 门控测试 5/5（邮箱双模式各 200 轮严格握手，逐字节） |
| **邮箱信令**（X15/X16，2026-12-06）：常驻轮询模式 vs wait-value 模式，宿主写 → GPU 收，载荷 ≤ 1 KiB，每模式 200 轮严格握手 | 单向 **0.845 µs** [0.834–0.860]（常驻）；RTT 3.739 µs [3.02–3.76]（wait-value，不占 SM——以 2.00× 忙内核实验证明） |

GPU 回归（语料、梯子）在每次改动后重跑，从未回退：逐位一致就是逐位一致，每一次。

通用性能尚未系统基准化：下文的 Qwen-Image-2.1 与 BF16 GEMM 计时是一块 GTX 1070 上针对这些负载的实测，不是通用速度声明。

## 端到端结果：GTX 1070 上的 Qwen-Image-2.1

在 **GTX 1070（8 GB，sm_61）** 上经 `vf` 运行 CUDA 13.5 + PyTorch 2.14.1+cu130 生成（`sglang-diffusion`，提示词 `"a red apple on a wooden table"`，512×512、40 步、seed 42，完整优化栈 2.97 秒/步）：

![pascal-forever 在 GTX 1070 上生成的 Qwen-Image-2.1](docs/qwen_image_2.1_1070_output.png)

### GTX 1070 进阶与对比（512×512、40 步、seed 42）

| 配置 | 稳态 | 40 步平均 | 相对基线加速 | 40 步去噪 | 端到端总计 | 峰值显存 | 对比 RTX 3060 PSNR | RGB 相关 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 验证基线（BF16 cuBLAS 12.9，未优化） | 5.13 秒/步 | 5.13 秒/步 | 1.00× | 210.3 s | 238.3 s | 6556 MB | 36.72 dB | 0.9988 |
| **纯 `vf`（纯 `pascal-forever`）**——默认开 `VF_BF16_FP32_GEMM` + `.maxnreg` 溢出修复 + `LEA scale=0`，零 sglang 标志 | **3.38 秒/步** | **3.46 秒/步** | **1.52×** | **141.0 s** | **174.5 s** | **6556 MB** | **36.41 dB** | **0.9977** |
| **完整优化栈**（`vf` + `SGLANG_GGUF_FP32_GEMM=1` + `SGLANG_FAST_GGUF_DEQUANT=1` + `SGLANG_PASCAL_FAST_SDPA=1`） | **2.98 秒/步** | **2.97 秒/步** | **1.73×** | **121.7 s** | **147.0 s** | 6664 MB | **37.97 dB** | **0.9986** |
| GP104 理论 FP32 cuBLAS 屋顶线（14.90 TFLOP / 5.46 TFLOPS） | 2.73 秒/步 | — | — | — | — | — | — | — |

| 验证检查 | GTX 1070（`vf`）实测 | 参照（原生 RTX 3060） |
|---|---|---|
| 图像质量（完整优化栈，512×512、40 步、seed 42） | PSNR **37.97 dB**、RGB 相关 **0.99858**、MAE 1.92 / 255 | 原生 CUDA（同 seed、提示词、checkpoint） |
| 文本编码器（`"The capital of France is"`） | Top-1 `" Paris"`（logit 23.125），logits 余弦 **0.9977**，prompt 隐状态余弦 **0.9939** | Top-1 `" Paris"`（logit 23.5） |
| 融合快路径（LayerNorm 调制、复数 RoPE、Q/K RMSNorm+RoPE+KV 打包、SiLU-mul） | **5/5 通过** sglang 位精确自检 | 5/5 通过 |
| Pascal BF16 GEMM 转发（`VF_BF16_FP32_GEMM`，`sm_61` 默认开） | Qwen-Image 与方形形状 **4.72–5.38 TFLOPS**（`8192³`：5.24 TFLOPS vs 基线 3.53） | — |

本次运行的说明：
- **`pascal-forever` 在 Pascal（`sm_61`）上自动做的事**：
  - `VF_BF16_FP32_GEMM` **在 `sm_61` 上默认开启**（`VF_BF16_FP32_GEMM=0` 或 `VF_SAFE=1` 关闭）：BF16 输入加宽到 FP32，派发原生 `cublasSgemm_v2`（绕开 cuBLAS 12.9 的 ~3.2 TFLOPS BF16 路径与 `cublasLt` 的 `EPILOGUE_BIAS` sm_61 慢 tile 启发式），并在单个收尾内核里融合 `alpha`/`beta*C`/`bias`/RNE BF16 舍入。
  - `vf-lift` 保留 `.reqntid`/`.maxntid`，并把 `.maxnreg` 上限设为 `max(regcount, 64)`（`sm_61` 上同样的 1024 线程发射包络，把热门提升内核的 GDDR5 本地内存溢出减少 2.7–2.9×）。
- **组件与 sglang 适配**：GGUF Q4_K_M DiT（sm_80 反量化 cubin 提升到 sm_61，或经 `SGLANG_FAST_GGUF_DEQUANT=1` 使用可选的位精确 sm_61 PTX 反量化，187 GB/s）、ConvRot INT8 Qwen3-VL-8B 文本编码器（`sglang` 内原生支持 `comfy_kitchen.dequantize_int8_embedding`）、官方 Qwen-Image VAE、`layernorm.py` 的 matmul 形式 RMSNorm 方差，以及可选的 FP32 GGUF SGEMM（`SGLANG_GGUF_FP32_GEMM=1`）+ 非掩码 FP32 数学 SDPA（`SGLANG_PASCAL_FAST_SDPA=1`）。
- 提升路线携带的已知限制：`|x| >= 105615` 的 `cos`/`sin` 慢路径止于 bank-4 上报陷阱。

## 状态：其余部分

剩余拒绝集中在：

1. **cudnn 9.24 的图 API 在本层下挂起**（cudnn 走 conv）：torch conv2d 经 cudnn 启发式的路径不返回。cudnn 自己的内核经本层加载；挂起在其上的 API 里。需要一次调试器会话；证据已记录在 [docs/pascal-plan.md](docs/pascal-plan.md)。
2. **读取设备侧发射状态的内核**（常量 bank 4：设备侧发射的 grid 与函数指针）以**上报陷阱**的方式给出：内核在不触及该路径时运行正确，触及则大声停止（本驱动报 719、CUDA_ERROR_LAUNCH_FAILED；Volta 上同一事件为 710）。
3. 约 3,208 个被拒内核的长尾仍在，每个都有原因记录在本层日志里（`VF_LOG_LEVEL=2` 会点名每个镜像与每个被拒函数）；大头是轮子的 TMA 形状 cutlass/flash 模板。

## 运行程序

构建（见[构建](#构建)），然后：

```sh
vf PROGRAM ARGS...
```

launcher 检测 Pascal GPU，把目标设为 sm_61，并把本层放到前面。对 CUDA 13 PyTorch 轮子：

```sh
python3 -m pip install --target SITE_DIR torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/cu130
VF_TORCH=SITE_DIR vf PYTHON_SCRIPT ...
```

Torch 按自己包里记录的路径找 NVIDIA 的库；audit 库按名字替换它们（cuBLAS 13 → 转发库服务的 CUDA 12.9.2 构建，后者原生运行于 Pascal）。

若 Pascal 卡旁有一块更新的 NVIDIA 卡、且跨卡内核侧已就位（[docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md)），程序内的跨 GPU 拷贝会自动走 BAR1 窗口管线——无需标志、无需改 API。`VF_SAFE=1` 关闭管线作参照；`VF_LOG_LEVEL=1` 一次性说明是否启用。

## 仓库里有什么

基础项目是 [volta-forever](https://github.com/nbald/volta-forever)：一个在 Tesla V100（sm_70）上运行 CUDA 13 软件的兼容层——最后支持它们的驱动分支。该项目的路线是字级机器码翻译（sm_75 → sm_70），其[架构](docs/architecture.md)、[翻译器](docs/translator.md)与[安装](INSTALL.md)文档描述的正是那条路线。

本树新增 Pascal（`sm_61`）目标、逐内核混合路线、PTX 提升，以及跨卡能力：

| 部件 | 作用 |
|---|---|
| `crates/vf-sass`（`sm_61` 路径） | 字级翻译器（`sm_75 -> sm_61` SASS、控制字、记分板），`sm_61` 上先行尝试 |
| `crates/vf-lift` | 提升：`sm_75`/`sm_80` cubin 的机器码逐函数转 PTX，服务逐内核回退与 `VF_TRANSLATE=lift` |
| `crates/vf-adapt` | 逐镜像决策：`sm_61` 上无 PTX 的 `sm_75` 机器码默认 `Outcome::Hybrid`（`sm_80` 或 `VF_TRANSLATE=lift` 时 `Outcome::Lifted`） |
| `crates/vf-proxy` | 拦截模块加载、发射与跨 GPU 拷贝（流/捕获/图 → `src/xgpu.rs`）的 `libcuda.so.1`，含逐内核双模块路由（`hybrid.rs`）与 `VF_VERIFY_SASS`（`verify.rs`） |
| `crates/vf-audit` | 按名字替换库的 `LD_AUDIT` 库（共享） |
| `crates/vf-fwdgen` | 转发库：CUDA 13 名字由 CUDA 12.9.2 构建服务（共享） |
| `crates/vf-xgpu` | 跨卡机制库：BAR1 dma-buf 窗口、分块拷贝管线、双模式邮箱、导出方属性规则 |
| `docs/pascal-plan.md` | Pascal 计划：路线记录、每个门禁结果、每个已知问题及其坐标 |
| `docs/pascal-peer-dma-probe.md` | 跨卡操作单：补丁版 `nvidia_drm` 的安装、全部踩坑记录、证据记录 |

`VF_TRANSLATE=lift`（`sm_61` 上 `VF_SAFE=1` 也会自动选择）绕过 `vf-sass`，以纯 PTX 提升作参照对比；`VF_TRANSLATE=sass` 强制纯字级 `vf-sass` 翻译、无提升回退（被拒内核返回错误 218）。

## 构建

```sh
scripts/build.sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Rust 1.88+、gcc、python3。构建产出 `dist/lib/libcuda.so.1`、`dist/lib/libnvJitLink.so.13`、`dist/lib/libvf_audit.so`、转发库与 `dist/bin/vf-lift`——离线提升：

```sh
vf-lift IN.cubin -o OUT.ptx --report
```

GPU 套件拒绝任何不是指定目标的 GPU，所以不会有东西误跑到别的卡上。跨卡套件要求恰好是 Pascal 目标加一块更新的卡：`tests/gpu/vf_xgpu.sh`（错误的卡对以退出码 2 拒绝）。

## 文档

| 文档 | 覆盖内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | 两条路线的 agent 指南：宁可拒绝，不可猜；每个修复带一个能失败的测试；仓库中不含任何 NVIDIA 的物件 |
| [INSTALL.md](INSTALL.md) / [LIMITS.md](LIMITS.md) | 基础项目的安装与限制（V100 sm_70 路线） |
| [docs/architecture.md](docs/architecture.md) / [docs/translator.md](docs/translator.md) | 基础路线的架构与翻译器 |
| [docs/pascal-plan.md](docs/pascal-plan.md) | Pascal 路线的计划、记录与已知问题 |
| [docs/pascal-peer-dma-probe.md](docs/pascal-peer-dma-probe.md) | 跨卡操作单：补丁版 `nvidia_drm` 安装、全部踩坑记录、证据记录（E 矩阵、X 系列实验） |
| [tests/README.md](tests/README.md) | 每个测试套件及其变量 |

## 参与

**招募测试者。** 上述门禁可在任何 Pascal 卡上运行，在 1060、1080 Ti、Quadro P2000 或 P40 上的一次运行，就是"设计支持 Pascal"与"实测验证 Pascal"之间的差别：届时[结果表](#已验证内容)会如实记录，任何不能迁移的都成为带第二块卡坐标的 bug。一条命令、一份带摘要的 issue——这就是全部工作，也是当下最有价值的帮助。拥有 Pascal 卡 + 一块更新卡（Ampere 或更新）的跨卡测试者，同样欢迎跑 `tests/gpu/vf_xgpu.sh`。

**欢迎赞助。** 目前的全部工作依靠一块卡和一个人的时间。本项目没见过的卡（一块 P40、回答 sm_60 问题的 P100）、可供测试的驱动环境，以及长尾问题（cuDNN 的挂起、TMA 形状的剩余部分）所需的时间支持——这一切都因帮助而走得更远。开一个 issue 即可联系到项目。

## 许可证

Apache License 2.0，`crates/vf-tables` 除外（LGPL-2.1，生成自 NVIDIA 反汇编器的 denvdis 描述）——与基础项目一致。NVIDIA 与 CUDA 是 NVIDIA Corporation 的商标；本项目独立于 NVIDIA。[许可证](LICENSE) ·
[指令表许可](crates/vf-tables/LICENSE) · [NOTICE](NOTICE)

# G3 准备:PyTorch CUDA 13 轮子盘点、harness 骨架、vf doctor 的 Pascal 审计

侦察笔记(wt/g3prep,2026-11-30)。G1 收尾后 G3(docs/pascal-plan.md 第 1 节)立刻能开工,
这轮把三件准备工作做完:轮子的获取与内容盘点(裁决性问题:**轮子里有没有 PTX(compute_75),
还是只有 sm_75 SASS——这决定 G3 走 PTX 路由还是 SASS 路由**)、G3 harness 骨架
(`tests/gpu/pascal_g3_torch.sh` + `tests/gpu/pascal_g3_ops.py`)、vf doctor 在 Pascal 上的
逐行审计(只列清单,不修)。轮子文件不入库(AGENTS.md 红线);下载在 `/tmp/g3prep-wheels`。

## 1. 轮子的可用性(已核实,2026-11-30)

`https://download.pytorch.org/whl/` 的 CUDA 13 系列索引:`cu130`、`cu132`、`cu134`。
Python 3.13(cp313)manylinux x86_64 的 torch:

| 索引 | 版本线 |
|---|---|
| cu130 | 2.9.0, 2.9.1, 2.10.0, 2.11.0, 2.12.0, 2.12.1, 2.13.0, 2.14.0, 2.14.1 |
| cu132 | 2.12.0 … 2.15.0 |
| cu134 | 2.15.0 |

- 本机 Python 3.13.5,G3 的自然目标是 **torch 2.14.1+cu130 cp313**(554,620,639 B,已
  完整下载并盘点);首个 cu130 稳定版 **2.9.0+cu130 cp313**(612,631,045 B)作对照——
  下载中断在 72 MB(分块留在 `/tmp/g3prep-wheels`,可续,见 2.5)。下载走并行分段
  (本机带宽 ~25-40 KB/s 每连接;下载脚本不入库,只下载在 /tmp)。
- PyPI 的 `torch` 2.14.1 与 +cu130 尺寸相同(554.6 MB;PyPI JSON 的 size 字段与
  download.pytorch.org 的 content-length 一致到 0.1 MB——字节级同一未验证,布局判断按
  +cu130 实测)。轮子
  中央目录(13043 项)解析:**torch 包内没有任何 NVIDIA 组件库**——大于 1 MB 的只有
  torch 自己的代码:`torch/lib/libtorch_cuda.so`(502,842,281 B 解压后)、
  `libtorch_cpu.so`(446 MB)、`libtorch_cuda_linalg.so`(44 MB)、`libtorch_python.so`
  (34.5 MB)、`libtorch_nvshmem.so`(4 MB)。CUDA 组件全部来自依赖轮子:
  `cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,
  nvrtc,nvtx]==13.0.3`(13.0.3 元包展开:cuBLAS **13.1.1.3**、cudart 13.0.96、cuFFT
  12.0.0.61、cuSOLVER 12.0.4.66、cuSPARSE 12.6.3.3、cuRAND 10.4.0.35、NVRTC 13.0.88、
  nvJitLink ≥13.0.88 等;SONAME 均为 *.so.13,与转发器表对得上)+ 直依的
  `nvidia-cudnn-cu13==9.24.0.43`、`nvidia-cusparselt-cu13==0.8.1`、
  `nvidia-nccl-cu13==2.30.7`、`nvidia-nvshmem-cu13==3.4.5` + `triton~=3.8.0` +
  `cuda-bindings>=13.0.3,<14`。**注意 torch 自己的 kernel 在 libtorch_cuda.so 的 fatbin
  里;裁定 PTX 有无就看它**(第 2 节)。
- **cuDNN 是独立轮子**(nvidia-cudnn-cu13 9.24.0.43,~553 MB,conv 组走它),而**转发器表
  没有 cuDNN**(crates/vf-fwdgen/src/libs.rs:只有 cublas/cublasLt/cufft/cufftw/curand/
  cusolver/cusparse/nvjpeg/nvrtc;NVRTC 的转发器按 DECISIONS-413 记为 unserved)——cuDNN
  的 kernel 只能靠层翻译(sm_75→sm_61)或被拒;执行 G3 前须对 `libcudnn*.so` 跑
  `scripts/fatinfo.py`。
- 网络情况:本机到 download.pytorch.org 与 files.pythonhosted.org 都是 ~25-40 KB/s 每连接;
  并行 24 流 ~350-600 KB/s。此节为侦察时事实,G3 执行时以实际为准。

## 2. 轮子内容盘点(裁决性事实,已实测)

盘点方法:`unzip -l`(中央目录解析,13043 项)→ 解出 `torch/lib` 的 .so →
`scripts/fatinfo.py` 逐库读 fatbin(fatinfo 自检 9 项过);`libtorch_cuda.so` 另以
NVIDIA 的 cuobjdump 13.5(`--cross-check`)独立对照。

### 2.1 torch 2.14.1+cu130(554,620,639 B,EOCD 与字节级核验一致)

| 库(torch/lib) | GPU 代码 |
|---|---|
| `libtorch_cuda.so`(502.8 MB) | **475 个 fatbin,每个都带 sm_75/sm_80/sm_86/sm_90/sm_100/sm_120 六份 SASS**(每架构 475 个 image;kernels:sm_75 共 23,693,sm_80/86/90/100/120 各 23,708;另有家族变体 image:sm_89×1、sm_90a×4、sm_100a×59、sm_103f×59、sm_120a×1、sm_121a×1)。**PTX:0 条;LTO-IR:0 条** |
| `libtorch_cuda_linalg.so`(44 MB) | 65 个 fatbin,**只有 sm_80/86/90/100/120(每架构 1,387 kernels)——没有 sm_75**;PTX 0 条 |
| `libtorch_cpu.so` / `libtorch_python.so` / `libc10.so` | 无 GPU 代码 |
| `libtorch_nvshmem.so`(4 MB) | 未盘出:fatinfo.py 在此文件上崩(ValueError,见 2.3);分布式路径,不在 G3 的 op 集上 |

**裁决性答案:轮子里没有 PTX(compute_75 或任何 compute_XX)。torch 自己的 kernel 全部
只有 SASS,下限 sm_75。** fatbin 层的"sm_75 全拒但有完整 PTX → 恢复 PTX 路径"回退对
这个轮子永不触发;torch 的每个 kernel 都走 SASS 翻译路线(sm_75 机器码 → sm_61),层
翻不动的按函数诚实拒绝(查找 218)。这正是 DECISIONS-413 "G3(没有可用 PTX 的 kernel)
仍需要 SASS 路线"的实锤。

**对照检查**:`libtorch_cuda.so` 的 fatinfo 读数与 cuobjdump 13.5 的 `--list-elf`/
`--list-ptx` 全一致,唯一分歧是 59 个条目的命名:这里读 `sm_103f`,cuobjdump 写
`sm_103`(同 59 个、同计数——家族变体后缀的命名差,不是内容差);`--list-ptx` 两侧都是
零。**linalg 库无 sm_75** 是 G3 的一个计划事实:`torch.linalg.*` 走该库的 kernel 在
被告知 7.5 的调用方身上没有 image;G3 的 op 集若要覆盖 linalg,先量它(骨架未含 linalg
case,是有意的)。

### 2.2 组件轮子(cuda-toolkit 13.0.3 元包 + 四个直依)

pip 装 torch 2.14.1 会拉:cuBLAS 13.1.1.3(含 cuBLASLt,SONAME .so.13)、cudart 13.0.96、
cuFFT 12.0.0.61、cuSOLVER 12.0.4.66、cuSPARSE 12.6.3.3、cuRAND 10.4.0.35、NVRTC 13.0.88、
nvJitLink ≥13.0.88、cuPTI/cufile/nvtx/nvjpeg/npp 13.0.x,外加 nvidia-cudnn-cu13 9.24.0.43、
cusparselt 0.8.1、nccl 2.30.7、nvshmem 3.4.5、triton ~3.8.0、cuda-bindings 13.x。
对层:cuBLAS/cuBLASLt/cuFFT/cuSOLVER/cuSPARSE/cuRAND/nvJPEG 有转发器(→ 12.9,带 sm_61
原生代码);**NVRTC 转发器 unserved**(DECISIONS-413);**cuDNN 无转发器**——它的 kernel
只能靠层翻译或被拒;其 fatbin 内容待本笔记第 2.4 节(下载中)或 G3 执行时实测。

### 2.3 盘点中发现的一个工具 bug(只报不修)

`scripts/fatinfo.py` 对 `libtorch_nvshmem.so` 崩:

    ValueError: not enough values to unpack (expected 6, got 5)  (scripts/fatinfo.py:500)

即 `elf_image_report` 的某个返回路径给了 5 元组而调用点按 6 元组解包
(`n, names, trap_only, empty, note, analysed = report`;None 的"不是 cubin"路径有处理,
这不是那条)。复现:`python3 -I scripts/fatinfo.py <libtorch_nvshmem.so>`。修它属另一轮。

### 2.4 nvidia-cudnn-cu13 9.24.0.43(553,099,438 B,已实测)

十个 .so(`nvidia/cudnn/lib/`);`libcudnn.so.9`(129 KB)无 GPU 代码(分发器)。逐库
fatinfo 的合计(SASS 每 image 一份/kernel 数):

| 架构 | images | kernels | 备注 |
|---|---|---|---|
| **sm_75** | 139 | 11,751 | conv 的 kernel 在(sm_75 SASS → 层翻译或按函数拒绝) |
| sm_80 | 144 | 11,702 | |
| sm_86 | 77 | 4,649 | 一批 engine 已不载 sm_86 |
| sm_90a / sm_100f / sm_120f | 各 143 | 各 11,701 | |
| sm_121 | 141 | 11,659 | |

PTX:**compute_121 共 118 个 image / 8,345 kernels**(对 sm_61 无用,驱动不可能 JIT 到
Pascal);**compute_75 恰好 1 个 image / 1 个 kernel,在
`libcudnn_engines_tensor_ir.so.9`**——该 fatbin 的 SASS 只有 sm_80+sm_90(无 sm_75),
PTX 是 compute_75。这是整个 G3 轮子集里唯一一处 compute_75 PTX:若被告知 7.5 的调用方
走到这个 kernel,层的 fatbin 路径存在唯一的"PTX 恢复"候选(compute_75 → 重定 sm_61 →
驱动 JIT);它是否被运行时派发,是 G3 执行时的测量项。其余全部 kernel 都是 sm_75+
SASS 独热。

主要大件:`libcudnn_engines_precompiled.so.9`(260 MB)、`libcudnn_engines_tensor_ir.so.9`
(201 MB)、`libcudnn_graph.so.9`(128 MB)、`libcudnn_ext.so.9`(128 MB)、
`libcudnn_adv.so.9`(109 MB)、`libcudnn_heuristic.so.9`(61 MB)、
`libcudnn_engines_runtime_compiled.so.9`(34 MB)、`libcudnn_ops.so.9`(40 MB)、
`libcudnn_cnn.so.9`(4 MB;含 0-kernel 的占位 fatbin)。盘点细节:
`/tmp/g3prep-wheels/cudnn-fatinfo-all.log`(不入库)。

### 2.5 torch 2.9.0+cu130(未盘点)

首个 cu130 稳定版的对照轮子:下载中断(其 72 MB 的分块留在 /tmp/g3prep-wheels,
pdl.sh 可续)。2.14.1 的裁决性事实已立;2.9.0 的布局(是否捆绑组件库)未验证,不写入
任何结论。

## 3. G3 harness 骨架(已写,能跑的部分已验证)

- `tests/gpu/pascal_g3_ops.py`:G3 的 case 集——matmul(mm/tb/bt/tt/bmm/addmm/mv/
  linear/einsum,f32/f64/f16)、conv(conv2d/stride/bias、conv1d、conv3d、convT2d、pool、
  unfold)、layout(t/permute/cat/stack/strided/flip/roll/split/narrow/repeat/cast)、
  softmax(含 long 行、masked、layernorm、batchnorm、cross_entropy)、model(CNN forward、
  带 SDPA 的 attention 块、整数的 classify 索引路径)。判定沿用 tests/gpu/torch-ops.py 的
  规则与词表(ok/DIFFERENT/refused/error/CRASH/skipped;整数与索引逐位相等,f32
  rtol 2e-4/atol 2e-5,f16 2e-2/2e-2,f64 1e-9/1e-11);`--comparison` 是比较器自检,
  `--self-check` 是 **dummy 路径**:每个 case 在 CPU 上算两遍比对(无 GPU、无层、任何
  torch 都行,CPU-only 轮子也行)。GPU 路径每 case 一个 worker 进程(故障不能传染下一个
  case),shell 侧每 group 一个 supervisor 进程。
- `tests/gpu/pascal_g3_torch.sh`:风格随 pascal_g1.sh/pascal_g2_llamacpp.sh——GPU 按 UUID
  选(默认第一块 GTX 1070),名字不含 "GTX 1070" 的拒绝;`vf_clear_settings`;层按
  tests/gpu/torch.sh 的两式(默认经审计映射表 `vf_torch_map` + `vf_layer`,
  `VF_LAUNCHER=1` 走 `vf env`);每 group 前先问 nvidia-smi(10 s 不答即停),group 进程
  在 `timeout 1800` 下,case 在 `VF_CASE_WAIT`(默认 300 s)下;最后跑一遍
  `vf doctor` 存进日志(G3 判据的"doctor 每行真实"在这份日志上核对)。
- **已验证**(2026-11-30,1070 实机):
  - 无轮子的跳过路径:GPU 卫兵、refuse 非 1070、"SKIP … nothing was verified"、doctor
    捕获、退出 0。
  - **dummy 路径在真 torch 上**:torch 2.14.1+cpu(CPU-only 轮子,解包在
    /tmp/g3prep-cputorch/site)跑 `--comparison`(PASS)与 `--self-check`(**43/43 个
    case 双遍 CPU 一致**)。self-check 当场抓出两个 case 自己的错(batch_norm 的统计
    形状、Tensor 无 max_pool2d 方法)并已修——这正是 dummy 路径的用途。
  - CPU site 的整跑(脚本级):self-check ok → group 循环在第一个 group 上得到
    "Torch not compiled with CUDA enabled" → SKIP + break → doctor → summary 如实说
    "the case set passed its CPU self-check, but nothing ran on the GPU",退出 0。
  - GPU 路径的 case 一个都没跑过——骨架不构成任何 G3 证据(见第 5 节)。
- 轮子 site 在仓库外(`VF_TORCH`,默认 `$VF_TEST_ROOT/torch-cu130/site`),harness 只引用
  不下载;站点的做法写在脚本头。本 worktree 没有 `toolkits/`(不入库的站点件),
  跑层时要给 `VF_CUDA12`(脚本头已写明;否则 doctor 的 CUDA 12.9.2 行如实报 MISSING)。

## 4. vf doctor 的 Pascal 审计(逐行;只列清单,不修)

实跑(2026-11-30,worktree 的 dist,1070 钉住:`CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=<1070-UUID>`,`VF_CUDA12` 指向本机 CUDA 12.9.2 解包树)。
裁决依据:DECISIONS-413 的 capability 裁决——**调用方被告知 7.5(驱动 API),cudart
属性透传真实 6.1(同进程两视图);协调者裁决保持 7.5**。

### 4.1 每行判定(现状输出)

| doctor 行 | Pascal(1070)上的判定 |
|---|---|
| `ok libcuda.so.1 / libnvJitLink.so.13 / libvf_audit.so` | 真 |
| `MISSING forwarding libraries (dist/forward)`(worktree 未建转发器)/ `ok N forwarding libraries` | 真 |
| `ok GPU: <名>`(逐卡) | 真 |
| `NOTICE no Volta GPU found; a Pascal GPU is there, which this branch targets` | 真(分支已修过的行;旧的误导句 "no Volta GPU found" 单独出现时才算问题,现状不再出现) |
| `ok compute capability: 1 6.1` / `1 8.6`(nvidia-smi 原值) | 真 |
| 裸跑(混合 GPU)`MISSING a translation target: … more than one compute capability …` | 真,且指路正确(PCI_BUS_ID + CUDA_VISIBLE_DEVICES 或 VF_DEVICE_SM) |
| 钉住 1070 后 `ok target: sm_61 (Pascal), of the GPU(s) the launcher measured` | 真 |
| `NOTICE driver 580.196.11 (tested: 580.178.04)` | **半真**:"tested" 常数是 V100 线的;本分支 G1/G2/G3 的实测全在 580.196.11 上。行不算假(它说的是哪个被测过),但 Pascal 分支的"tested"应注明 580.196.11(或两者) |
| `ok glibc …` | 真 |
| `MISSING CUDA 12.9.2 libraries (run vf fetch)`(find_cuda12 落空时) | 真;但 "run vf fetch" 的建议在离线站点上不可行(本地 .deb,vf fetch 不吃;VF_CUDA12 才是路)——建议句可补 VF_CUDA12 |
| `ok CUDA 12.9.2 libraries in … (given by VF_CUDA12)` | 真 |
| `ok nvJitLink adapter from …` | 真 |
| `ok CUDA 12 NCCL from …`(有 NCCL 时) | 真(带真 6.1 的库代码) |
| `NOTICE no bf16 cuBLAS variants in …`(缺席时) | 真 |
| `ok bf16 cuBLAS variants in … (built for Volta: the kernels of the variants are sm_70 only)`(在场时) | **"ok" 前缀误导**:sm_70-only 的 kernel 在 6.1 上永远不能跑;`VF_CUBLAS_BF16_TC=1/SKINNY=1` 在 Pascal 上应被 doctor 明说"不可用",而不是 ok(DECISIONS-413 库路由代理已点名此行) |
| `ok proxy cache …` / `ok LD_LIBRARY_PATH would be …` / `ok LD_AUDIT would be …` | 真 |
| `ok VF_TRITON_TC=1: a Python started through the launcher has Triton compile its products of these types for sm_80 (…; on a machine whose GPUs are not all Volta it declines and says so)` | **Pascal 上误导**:承诺的是 sm_80 机器码,本分支只翻译 sm_75→sm_61,Pascal 也没有 tensor core;括号里说非全 Volta 机器会拒绝,实跑中 sitecustomize 确实拒绝(volta_forever_triton.py: "the machine has a GPU that is not a Volta")——但 doctor 行仍以 "ok" 承诺。目标为 sm_61 时该行应拒绝或改写(DECISIONS-413 点名的 "Triton 承诺") |
| `NOTICE VF_CAPABILITY is 8.0: … builds machine code for that capability, of which the layer can translate little` + 第二行 `VF_JIT_LINEINFO=1 makes those compilers keep the PTX …, which the layer compiles for the GPU it targets` | **第二行在 Pascal 上假**:本分支只重定 sm_75 的 PTX(.target sm_75→sm_61);被告知 8.0 的 JIT 编译器产 compute_80 PTX,层不编译它。第一行真 |
| 用法文本 `run CUDA 13 programs on a Tesla V100 (this branch: also on a Pascal GPU)` | 真 |

### 4.2 需要修的行(G3 判据"每行真实"的清单;修是另一代理的范围)

1. **bf16 cuBLAS 变体行**(在场时):目标 sm_61 时 "ok" → NOTICE/拒绝,明说 sm_70-only
   在 Pascal 上不可用、两个开关不可设(scripts/vf,cmd_doctor 的 bf16 段)。
2. **VF_TRITON_TC 行**:目标 sm_61 时,`_py_how` 的 "ok" 承诺不可兑现——要么 doctor 对
   sm_61 目标直接拒绝 VF_TRITON_TC=1(层侧也该拒绝,现状 sitecustomize 靠"非全 Volta"
   间接拒绝,理由文本还说是 Volta 的事),要么行文改写。同一处:volta_forever_triton.py
   的拒绝理由在 Pascal 机器上文本错向("not a Volta")。
3. **VF_CAPABILITY=8.x 的 JIT notice 第二行**:目标 sm_61 时 VF_JIT_LINEINFO 的承诺
   (PTX 会被层编译)不成立——加 Pascal 分支限定,或目标 sm_61 时改说"层只重定 sm_75
   的 PTX"。
4. **driver "tested" 行**:Pascal 分支的实测驱动是 580.196.11(G1/G2 的 1070 实机)。
   行为不变也行,但 "tested" 应同时注明两个分支各自测过的值(本清单按协调者口径只记)。
5. **capability 裁决没有行**:doctor 现状对"调用方被告知什么"一句不说。G3 判据"每行
   真实"之外,DECISIONS-413 的裁决(被告知 7.5;cudart 真 6.1;同进程两视图)应在
   doctor 的 Pascal 目标下有一行如实陈述(现缺,属"应增的真行",不是假行)。
   `VF_CAPABILITY=6.1` 本身分支已接受(crates/vf-adapt/src/lib.rs:223 "and not the 6.1 of
   a Pascal device"——DECISIONS-413 库路由代理报的缺口①已修,现状核实)。
6. (次要)`MISSING CUDA 12.9.2 libraries (run vf fetch)` 的建议句:本地仓库包场景
   (vf fetch 不能吃 .deb)下补一句 VF_CUDA12;现有行不假。

## 5. 没验证到的(如实)

- **已验证**:torch 2.14.1+cu130 的 fatbin 盘点(第 2.1 节,含 cuobjdump 独立对照)——
  "轮子里有无 PTX"这一裁决性事实已实测回答:**无 PTX,只有 sm_75+ SASS**。网络全程
  可达(PyPI/PyTorch 索引与两个 CDN 都通,慢:每连接 ~25-40 KB/s,并行分段解决)。
- cuDNN 轮子(nvidia-cudnn-cu13 9.24.0.43):**已下载完整并逐库盘点**(第 2.4 节)——
  conv 组的 kernel 是 sm_75 SASS 独热(层翻译或拒绝),唯一例外是 tensor_ir 里一个
  带 compute_75 PTX 的 fatbin(其 SASS 只有 sm_80/sm_90),已在 2.4 节单列。
- torch 2.9.0+cu130 未盘点(下载中断,分块保留可续;2.14.1 的事实已立,不阻塞 G3)。
- **GPU 路径的 case 一个都没跑过**(CPU-only torch 无法点亮 CUDA):harness 的层路由、
  case 的 GPU 判定、层拒绝的归因——全部未验证,是 G3 执行者的第一件事。骨架与其
  self-check 不构成任何 G3 证据。
- 组件轮子(cuda-toolkit 13.0.3 的 cuBLAS/cuSOLVER 等)未下载未盘点:它们被转发到
  12.9(sm_61 原生),内容对 G3 不敏感,DECISIONS-413 的库路由审计已覆盖 12.9 侧。
- 网上资料(PyTorch 论坛/发布说明)说 cu130 轮子带 sm_75 SASS、CUDA 13 的下限是 sm_75;
  PTX 有无各说不一——本笔记以 fatinfo 实测为准,网上说法只作先验。

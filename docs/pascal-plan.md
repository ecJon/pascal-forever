# Pascal 开发计划:让 GTX 1070 用上 CUDA 13

状态:活跃开发计划(分支 `pascal`,初始基线 commit `6bd4038`,当前已推进至 `fef566f`——已合并 `lift` 并将 `sm_61` 默认路线切换为逐 kernel SASS 优先 + PTX 回落)。
方法与拒绝原则同 [AGENTS.md](../AGENTS.md):**宁可拒绝,不可猜**;每个修复带一个能失败的测试;
不在真卡上比对过参照的,不说"能用"。

## 1. 目标与验收标准

让一个未修改的 CUDA 13 程序经 `vf` 前缀在 GTX 1070(sm_61,GP104)上运行,**结果与参照一致**。

分层验收(gate,逐级收窄):

| Gate | 内容 | 判定 | 当前状态(`fef566f`) |
|---|---|---|---|
| G0 | 构建与测试绿 | `scripts/build.sh` + `cargo test --workspace` 全绿(无 GPU 也可) | **通过**(`scripts/build.sh` + `scripts/build-bf16-kernels.sh --check` + 22 个 forwarder + `libvf_cublas_bf16.so`;`cargo test --workspace` **858 通过 / 0 失败 / 1 忽略**;fmt/clippy `-D warnings` 清零;`compare.sh` 20/20;`difftab61 --selftest` PASS;`tests/launcher/launcher.sh` 129/129;`analyze_sm61_capture.py --self-test`、`tests/forward/bf16.sh` PASS;前基线 `861a628` 为 746 通过) |
| G1 | 端到端最小路径 | 一条含基本算术/内存/共享内存的 CUDA 13 kernel 经 vf 翻译,在 1070 上给出与原生 CUDA 12 build 逐位一致的结果 | **通过(PASS G1,三列全绿)**:`tests/gpu/pascal_g1.sh` 在 GTX 1070(驱动 `580.196.11`)上默认混合 / `VF_TRANSLATE=sass` / `VF_TRANSLATE=lift` 三列全部通过(`cubin-135` 7/7、`ptx-135` 7/7、`ptx-129` 7/7,`cubin-129` `mathk` 对齐 `--prec-div=false --prec-sqrt=false`);同轮通过 `pascal_sass_hygiene.sh`(Items 2–5)、`pascal_hybrid.sh`(26/26)、`pascal_verify_sass.sh`(8/8)与 `pascal_bf16_gemm.sh`(默认开启与 `VF_SAFE=1` 关闭) |
| G2 | 推理负载 | llama.cpp CUDA 13 build(或同等的 fp16 GEMM 负载)在 1070 上出 token,greedy 序列与 CPU 参照一致 | **PTX 路线已达成(严格口径 + 意图口径,早于本轮,见 [DECISIONS-413](../reference/DECISIONS-413.md) "G2 判定")**:严格口径(`compute_61`-PTX 经 vf 与 CPU 参照逐字节一致,Q8_0 双 prompt)与意图口径(CUDA 13.5 `compute_75` PTX 构建在 1070 出 token,210 t/s)均已定案;SASS 路线尚未跑过 G2 负载;追踪项(Q4_K_M prefill 6.3 t/s)仍开放 |
| G3 | 完整验收 | CUDA 13 PyTorch 轮子的常用 op 集合 + 一个推理引擎,与参照逐项比对一致;`vf doctor` 在 1070 上每行真实 | **未闭环(open — 混合路线端到端成立,全纯 SASS 无回落尚未关闭)**:默认混合路线在 GTX 1070 上实测 PyTorch 2.14.1+cu130 16 op **16/16 PASS 且与 `VF_TRANSLATE=lift` 16/16 逐比特一致(`DIFF_N=0, ULP=0`)**;Qwen-Image-2.1 4 步(seed 42,512×512)端到端由 47 个 SASS kernel(5,272 次启动,55.8%)+ 59 个 `vf-lift` 回落 kernel(4,174 次启动)完成,热态 `98.83 s`(去噪均 `3.71 s/step`),输出 PNG 与 `lift` 及基线**逐字节一致**(`433,113 B`,SHA-256 `0bf83b54...`);纯 `VF_TRANSLATE=sass` 为 **9 PASS / 7 REFUSED / 0 错值 / 0 故障**(`cast_f32_f16` 已转 SASS);`vf doctor` 报告 `sm_61` 混合路线与 `VF_SAFE=1` 行为并 exit 0;全纯 SASS 仍有 7 个 PyTorch op 与 59 个 Qwen 热点暂由 `vf-lift` 承接 |

最终判定以 G2/G3 的实测为准。**"翻译器内部完整"不构成任何 gate 的证据。**

## 2. 机器与基线(已核实)

- 本机即目标机:**GTX 1070 Mobile(GP104M,sm_61,8GB)+ RTX 3060(sm_86,作第二参照)**
- 驱动 580.196.11(CUDA 13.0 用户态;R580 是支持 Pascal 的最后分支,与 V100 同前提)
- 原生参照编译器:仓库 `toolkits/cuda-12.9.2/bin/nvcc`(V12.9.86),`--list-gpu-arch` 含 `compute_61`
  ——原生 Pascal 参照 build 在本地即可产出(与 vf 路由的 CUDA 12.9 库同版本)

基线 commit `6bd4038` 时现状:
- vf-proxy 目前全部按 V100/sm_70 硬编码(`profile.rs:74`、`callers.rs:919`);
  `target_sm` 只存在于 vf-sass 内部(`translate/mod.rs:308`,默认 70),**整个代码库没有调用方设置它**
- 数据侧四表 + 翻译器 Pascal 分支已落地(151 commits,见 [DECISIONS-413](../reference/DECISIONS-413.md));
  尚无任何翻译输出在真卡上执行过

截至 `861a628`(2026-12-03):
- 前端接线(`VF_DEVICE_SM=61`、`policy.device_sm`、`target_sm` 贯通、双视图 capability、`vf doctor` sm_61 行)与 `vf-sass` 的 `sm_61` 翻译/控制字/记分板发射器已落地至 `861a628`
- 真卡实测状态(GTX 1070):G1 经 `tests/gpu/pascal_g1.sh` 达到 `cubin-135` **7/7 IDENTICAL(PASS G1)**;G2 已于此前经 PTX 路线达成严格口径与意图口径(见 [DECISIONS-413](../reference/DECISIONS-413.md) "G2 判定",SASS 路线尚未跑过 G2 负载,Q4_K_M prefill 6.3 t/s 追踪项仍开放);PyTorch 2.14.1+cu130 16 op 纯 `vf-sass` 为 8 PASS / 8 REFUSED / 0 错值 / 0 故障,G3 仍未闭环(详见第 6 节与 [DECISIONS-413](../reference/DECISIONS-413.md))

截至 `fef566f`(2026-12-03,合并 `lift` 并合流默认混合路线):
- `lift`(`0dbd4c3`)已并入 `pascal`(`533b6f8` + `50623aa`),统一保留默认开启的 Pascal BF16→FP32 SGEMM(`f0eace6`/`0395b1c`)、`VF_CAPTURE_SM61`(`11adec0`)与 `vf-lift` 惰性逐 kernel 提升路径
- 在切换默认前落地两批 `vf-sass` 加固与全表机械审计(`0c821cc`+`017c655`、`e26d0c4`),随后以 Shape B(按 kernel 双模块路由)将 `sm_61` 默认路线切换为**逐 kernel `vf-sass` 优先 + `vf-lift` PTX 回落**,并补齐缓存 v10(`FORMAT_VERSION 10`)、`VF_TRANSLATE=lift`/`sass`、`VF_SAFE=1`、开发期二分 `VF_SASS_LIMIT=N` 与逐 kernel 比特对照器 `VF_VERIFY_SASS=1|fail`
- 真卡合流门禁(GTX 1070,驱动 `580.196.11`,`GPU-3572ae98-8405-97a3-8f42-df9b9dcd44e3`):主机 8/8、GPU 5/5 全通过;PyTorch 16 op 默认混合 **16/16 PASS 且与 `lift` 16/16 逐比特一致**(纯 `sass` 9 PASS / 7 REFUSED / 0 错值 / 0 故障);Qwen-Image-2.1 4 步默认混合 47 SASS(55.8% 启动)+ 59 lift,输出 PNG 与 `lift` 及基线逐字节一致(SHA-256 `0bf83b54...`),热态 `98.83 s` 对 `lift` `98.53 s`;全纯 SASS 无回落(G3)仍未闭环(详见第 6 节与 [DECISIONS-413](../reference/DECISIONS-413.md))

## 3. 分层剩余工作

### 3.1 前端接线(关键路径,当前为零)

1. **GPU 检测与 target_sm 贯通**:proxy 侧识别物理 GPU 的 compute capability(经 NVML/驱动),
   6.x → `target_sm=61`(60/61/62 的差异按 DECISIONS-413 语料覆盖定性:仅 61 有表),
   经 `TranslateOptions` 传入 vf-sass;无表的目标(60/62)显式拒绝并说明
2. **capability 决策**:1070 上程序被告知什么。默认报 **6.1**(真实硬件特性;程序拿自己的
   sm_61 PTX 或接受翻译后的 sm_61 kernel)。镜像 V100 的 `VF_CAPABILITY` 覆盖机制;
   CUDA 13 应用若因 6.1 拒绝启动,按 engine-guide 的方式逐个定性覆盖选项,不默认撒谎
3. **profile.rs 的 Pascal 限制**:sm_61 的 multiprocessor 事实(shared mem/SM 96KB、
   寄存器分配粒度 4/线程、smem 粒度 32B、每 SM 2048 线程、63 寄存器/线程上限等,
   以 `cuDeviceGetAttribute` 实测值与编程指南交叉核对),占用计算(`fit.rs`)按此
4. **vf-ptx**:retarget 已参数化;Pascal 需要的指令级 lowering(mma 系 → 拒绝或 HFMA2 序列、
   CUDA 13 PTX 新指令在 sm_61 的对应物)逐个落地;BF16/FP8 仿真链对 Pascal 的适用性定性
5. **库路由**(`scripts/vf` + forwarding 库):验证 CUDA 12.9 的 cuBLAS/cuDNN 等确实带 sm_61
   kernel(cuBLAS 12.9 用 `cuobjdump` 直接验证;若某库已裁掉 Pascal,路由目标改为仍带 sm_61
   的最近版本,如实记录)

### 3.2 规则表收尾(DECISIONS-413 余量)

- **Pp 18 对(分支谓词)**:move 而非 drop(Turing Pp → Maxwell BRA 的 Pg 位;
  [stage-two-design](stage-two-design.md) 定为机械项)
- 调试组:`width of ofmt` 7(hadd2/hfma2 宽目标枚举分支移位)、`type of rnd` 15(f2f
  Const/Imm 别名时序)、`width of hsel` 8(字段级调试)、`Sa_offset SCALE 4` 2(宽度检查外的独立分支)
- 人工确认:f2f hsel Const 4 对;fadd/dadd Rc 3 对(borrow 接入)
- 小尾组(~44 对,每组 ≤3)按已定性类别处理;**refused 组(~240 对)保持拒绝,不放松**

### 3.3 阶段二运行时

- **fadd 三元拆解接入主流程**:`translate/pascal.rs` 的 `lower_fadd3` 是原型,borrow 池、
  谓词传播、`distances-sm61.tsv` 停顿、两次舍入的精度边界(文档明示)都未接
- **mufu 逐助记符**:rcp/sqrt/lg2/ex2 的提示操作数 drop;真双源拒绝(现为整体拒绝)
- **hset2**:三元比较 → 二元 + 谓词合成辅助
- **Pu wrap 调用方全覆盖**:wrap 帧已在(bra 包裹 + 重定位),st/stg/ldc 等 uniform 族接线
- 完整 CFG/支配树组件(谓词合成的通用形态)**推迟**:wrap 的直线流形态先验证够用

### 3.4 HMMA→FFMA 收尾

`matrix.rs:450` 已是集成形态(4 SHFL BFLY 交换 + 4 MOV 前导 + 256-FFMA 链,pool 累加器)。
剩余:

1. **SHFL 交换序列的语义精化**:当前前导是结构镜像,寄存器源已对 Ra/Rb;交换的 lane 分组
   与 half 布局要按 stock 的运行时形式逐条核对(hmma_lower.py 的公式已按 PTX ISA 9.5 定型)
2. **累加器搬回 Rd**:链落在 pool 借的 64 个临时寄存器上,搬回 HMMA 真目标 Rd 的拷出未写
3. **停顿与调度**:FFMA 链的 stall 取 distances-sm61.tsv
4. **实机验证**:与原生 CUDA 12 的 fp16 GEMM 逐位比对(fp16 累积 f32 路径);
   注意 [docs/validation.md](validation.md) 第 8 节的教训——其它检查全过也可能在真卡上错

### 3.5 验证体系(sm_61 对应物,与开发并行)

- `reference/validate.py` 的 sm_61 规则 + `controls.py` 负对照(每个 sm_61 重写)
- Python/Rust 一致性:语料审计脚本已就位(`tests/scripts/validate_pascal_corpus.py`),
  补 `tests/sass/compare.sh` 的 sm_61 对等物
- GPU 用例:`tests/gpu/run.sh` 加 Pascal 目标组(在 1070 上跑)
- **正确性参照**:每个 gate 用 `toolkits/cuda-12.9.2/bin/nvcc -arch=sm_61` 的原生 build
  逐位比对;推理用 CPU greedy tokens
- `distances-sm61.tsv` 大语料校准:PyTorch cu126 轮子的原生 Pascal cubin
  ([distances-sm61-design.md](distances-sm61-design.md) 步骤 2)

### 3.6 单进程多卡(混合架构)的按设备语义

目标语义(用户定义):**同进程内,翻译目标卡走层,其余卡走 CUDA 原版**;层对非目标卡的行为与层不存在时逐位一致。

已落地(2026-12-05,均带 tests/gpu/pascal_dualgpu.sh 修前失败证据):

- kernel 代码层:lookup/枚举按当前 context 的设备分叉,非目标设备直通驱动(多条目 fatbin 的原生条目交给驱动挑);混合机器上 library 不走 lazy stand-in
- 指令层:翻译目标无 tensor core(sm<70)时,fp16 张量积/FP8/block-scaled/bf16 单原子在适配期干净拒绝;sm_70+ 内存一致性模型与 bmsk 按语义降级(host 通用门 `tests/ptxas-sm61.sh`:适配产物必须 ptxas sm_61 整模块编译)
- 能力告知:默认即按设备正确(目标被告知 7.5,其余卡物理值原样)

进行中:库层(cuBLAS 路由与 BF16→FP32 加宽)目前是进程级,双卡下 cuBLAS 的 bf16 kernel 撞拒绝——按设备分叉修复中。

后续增强(用户提出):**按卡显式配置**(如按 PCI ID 指定哪些卡进层/排除)——价值在确定性、多翻译目标(如 V100+1070 同机)与让层对某卡完全隐形;不阻塞当前单目标场景。

## 4. 顺序与依赖

```
G0 基线(构建绿 + doctor 现状)
 → 3.1.1 target_sm 贯通 + 3.1.3 profile   ← 端到端的前提,先做
 → G1 最小 kernel 实测(暴露第一波真实问题)
 → 3.2 Pp + 调试组(与 G1 后的修复并行)
 → 3.1.4 vf-ptx lowering + 3.1.5 库路由验证
 → 3.3 阶段二运行时(按 G1/G2 暴露的拒绝优先级排序)
 → 3.4 HMMA(fp16 GEMM 到达时)
 → G2 → G3
验证体系(3.5)与每一步并行:改动即规则 + 负对照 + GPU 用例
```

HMMA 与谓词合成虽大,但端到端最小路径不依赖它们(拒绝即可):先让普通 kernel 在真 1070 上
跑通比对,再按实测暴露的拒绝顺序攻坚。

## 5. 已知风险

- **BRA/控制流**:Maxwell 的分支目标编码与 Turing 的差异已部分处理(wrap 重定位),
  翻译任意控制流的真实覆盖未经实测——G1 的 kernel 要刻意含分支/循环
- **寄存器压力**:FFMA 链借 64 个 pool 寄存器,1070 每 SM 的寄存器文件与 V100 不同,
  occupancy 计算与 pool 上限按实测 profile 定
- **双发射调度**:Maxwell 2-issue 与 Volta 1-issue 的距离语义
  ([distances-sm61-design.md](distances-sm61-design.md) 的不确定点),影响性能不影响正确性,
  正确性 gate 先行
- CUDA 13 用户态库(不走路由的)引用 sm_70+ 符号时,拒绝路径要在 1070 上同样清晰

## 6. 进度记录

### 2026-11-28:G1 第一轮实测(1070 实机)

**已通**:计划文档;构建修复(vf-adapt 编译断裂——pascal 分支的 Options 调用方未更新);
target_sm 从设备贯通(启动器 nvidia-smi 检测 → VF_DEVICE_SM → policy.device_sm → 翻译/
重标/hooks/profile);proxy 的物理 (7,0) 硬编码改为 policy 驱动;**端到端装载路径实测通**
(sm_75 cubin → 翻译 → ELF 重标 sm_61 → 1070 驱动 CUDA_SUCCESS;原生 sm_61 对照全绿);
生成器字段表排序 bug 修复(此前任何规则应用都越界);S2R/CS2R 别名(+2 规则);
vf-sass 的 SM61 规则路径(apply_61/find_rule_61,与 stock 字段空间隔离);
workspace 581 测试全绿。

**G1 当前阻塞**(精确,见 [DECISIONS-413](../reference/DECISIONS-413.md) G1 节):
`k_basic` 全部 kernel 的地址算术都经过 Turing 的 const-bank IMAD/MOV
(imad__RCR_RCR/RRC_RRC、mov__RC),其 Maxwell 对应是 XMAD 分解(nvcc 自己的
惯用法,语料全套在)+ fmt→IsSigned 的目标侧 function 步对应(规则表能力之外的
翻译器工程)。IMAD32I 重编码路线已试并回退(语料 0 条 IMAD,硬件执行无证据)。
次要:bmov 族(Turing barrier-move,Maxwell 无助记符)。

**下一步**(按序):const-IMAD 的 XMAD 分解降低(const32.sm61.cubin 可校准)→
G1 复测 → capability 决策验证(1070 上 cudaDeviceGetAttribute 实测)→ bmov 族 →
规则表调试组 → 阶段二运行时 → HMMA。

### 2026-11-28(续):const 族降低落地,IMAD 硬件定性

**已通**:const-bank MOV/literal MOV32I/32 位 const-IMAD 的 XMAD 链三类降低
(逐词锚点验证,nvcc 自己的 sm_61 惯用法);ldg/ld/stg/st 普通寻址形 12 对规则;
exit_/no_atexit、imad/fmt 的 AUTO_DROP;pool 槽接线(needs_pool 置位 + ctx.pool)。
**IMAD 硬件定性**:GP104 不执行文档形态的 IMAD(补丁 cubin 实测错积)——XMAD 链
是唯一被硬件证明的路径。基础算术/装载/参数读取的翻译已通,G1 拒绝收窄到四波:
立即数 IMAD 链、FFMA const(PSignFFMA function 步)、Pu 包裹族(iadd3-imm/ushf)、bmov。

**下一步**:立即数 XMAD 链(校准立即数形 XMAD 词)→ WIDE 链(PSL 语义
hi=merge+Rc>>16,5 指令,IADD.X bank 锚 0x4c10080005370303 已采)→ 规则机制的
function 步容忍(PSignFFMA)+ ConstBankAddress2 内名配对 → Pu wrap 门扩展到
u 前缀/RsI 类 → bmov 族 → G1 复测(1070 实机对照)。

### 2026-11-28(续二):立即数链落地,dbl 全函数通过

**已通**:`BSource::Immediate` 两指令形(0x3600 系,锚 0x3600030000570406 /
0x3620031000570400)与宽立即数 MOV32I+链;imad__RRsI_RRI / imad__RsIR_RIR 统一降低
(乘法交换律:立即数进 B 位)。**dbl 全函数翻译通过**——首个完整通过的 kernel。

**剩余拒绝波**(每波已知路):lop3(缺行,目标应为 LOP3_LUT_BImm,pop/Pu 待逐词)、
iadd3(三输入拆解 IADD+IADD)、ushf(u 前缀类)、LDG 修饰值超 allowed(逐词)、
bmov、ffma(PSignFFMA)。WIDE 链的校准数据齐(PSL 语义 + IADD.X bank 锚)。

**下一步**:lop3 行 + pop/Pu 定性 → iadd3 拆解 → WIDE 链 → LDG 修饰值逐词 →
ushf → bmov → ffma(function 步容忍)→ G1 复测。

### 2026-11-29:LOP32I 值映射与 iadd3-imm 落地

**已通**:LOP32I 值映射(位序经验校准 `(b<<2)|(a<<1)|c`,偶位掩码映射 AND/OR/XOR/
PASS_B);IADD32I(存在!nvcc 原生发射)+ 寄存器 IADD3(负源位 51 nvdisasm 验证);
Pv-PT 约束;iadd3_noimm 两行;cw→CWMode 别名。**histo 全函数通过**(第二个)。

**剩余**(每块已知路):ushf 漏斗移位语义(SHF_R/L_reg 操作数角色待校准)、
half_dot 的 hmul2(半算术两步)、bmov、ffma/PSignFFMA、LDG 修饰值 → G1 复测。

### 2026-11-29(续):常量移位族 + BAR 落地

**已通**:`lower_shift_imm` 统一 shf/ushf 常量移位(编译器配对法立语义,三锚验证:
`SHR.U32 R4, R4, 0x1`、`SHL R4, R0, 0x2`、带符号位的 `SHR R6, R0, 0x1f`);bar__SYNC→
BAR_Sync(Sb/Sc 钉 0,非 0 apply 时拒绝);iadd3_noimm bank 形。**Maxwell SHF_R_imm
校准数据已采**(dbl 的 S64 漏斗移位的原生配对词 0x38f805e000770606)。

**剩余**(2 kernel 全函数通过:dbl、histo):dbl 的 S64 漏斗(Turing Rc=0xfd 描述符
待解)、warp_sum/mathk 的 bmov、block_sum 的 S64 漏斗、half_dot 的 hmul2、saxpy 的
ffma(PSignFFMA function 步)、dbl 的 LDG 修饰值。

**下一步**:S64 漏斗(Turing Rc 描述符 + Maxwell maxshift)→ bmov 族 → ffma function
步容忍 → LDG 修饰值 → hmul2 → G1 复测(1070 实机对照)。

### 2026-11-29(续二):block_sum 全函数通过(第三个)

**已通**:LEA_LO_REG 目标修正(4 行预计算);LDS/STS 四行(stride 钉 1);常量移位
重构(漏斗对任一半 RZ 即普通移位)。**dbl、histo、block_sum 三个 kernel 全函数通过。**

**剩余**:warp_sum/mathk 的 bmov(Turing barrier-move → Maxwell 序列待设计)、
half_dot 的 hmul2(半算术两步)、saxpy 的 ffma(PSignFFMA)、dbl 的 LDG 修饰值
→ G1 复测。

### 2026-11-29(续三):warp_sum 的屏障落地,重定位贯通

**已通**:bmov→NOP(原生配对证明无需簿记)、bssy→SSY/bsync→SYNC(目标走 SM61
重定位)、**fadd 修正**(二元加误读纠正,fadd3 原型移除,Rc→Rb 别名直降)——
**SM61_OP_TYPES 发射 + find_relative_61/put_operand_by_class_61 + finish 按
dec70.sm() 分路:Pascal 分支重定位机制完整**。

**剩余**(3 kernel 全函数通过:dbl、histo、block_sum):warp_sum 的 uldc(stock
路径装配 Volta 类,待原生配对)、mathk 的 fsetp-imm、saxpy 的 ffma(PSignFFMA)、
half_dot 的 hmul2、dbl 的 LDG 修饰值。

**下一步**:uldc 的 Maxwell 替代(原生配对)→ fsetp → ffma → LDG → hmul2 →
G1 复测(1070 实机对照)。

### 2026-11-29(续四):ULDC/RED/重定位机制

**已通**:ULDC 32/64 位 Pascal 路径(bank MOV);step 6 门控(stock 让路给 SM61 规则);
apply_61 调度位修正;red_uniform 规则(Ra_offset 钉 0);**SM61_OP_TYPES + find_relative_61/
put_operand_by_class_61 + finish 按 dec70.sm() 分路:Pascal 分支重定位机制完整**;
stock u128 截断回归已修。

**新定位的 bug**:I_RED 类的 SM61_DOMAIN_CHECKS 切片错位(生成器 dc 偏移与发射
顺序不一致——analyze_class_decode 输出正确、生成的表错位),RED 词因此在 Rust 解码
器失败。warp_sum 停在此(钉住)。4 kernel 中 dbl/histo/block_sum 全通过。

**下一步**:修 I_RED 域表错位 → RED 通过 → fsetp → ffma(PSignFFMA)→ LDG 修饰值
→ hmul2 → G1 复测(1070 实机对照)。

### 2026-11-29(续五):RED 规则回退(拒绝优于错译)

red_uniform→I_RED 规则实测**地址/值槽互换**(nvdisasm 判读确立 Maxwell RED 槽位:
值 [0-7]、地址 [16-23],与 Turing 相反)——静默错译风险,规则回退为拒绝。同轮定位
解码歧义(RED/I_RED 两个类都接受同一词,RedOp 表查找失败被静默跳过丢失区分约束)。
两者一并修复为下一轮。ULDC/移位/BAR/重定位贯通等本轮其余产出保留。

### 2026-11-29(续六):RED 家族修通,三处静默错译清除

**已通**:①目标类纠正——`red__RaNonRZ` 的目标是普通 **RED**(寄存器地址形;锚
`RED.E.ADD [R2], R4` = 0xebf9000000000204:值 [0-7]、地址 [8-15]),机械映射因解码
歧义并列 + 字母序选了绝对形 I_RED,map_sm61.py 已加地址风味判别;②ups 收窄——入口
drop 原来把 uniform **寄存器**类型一并丢,red_uniform 的"通过"规则地址根本不在 move
里(在 R0 上归约的静默错译);收窄后 31 条静默错规则翻成诚实拒绝(red_uniform 无
对应、red__RaRZ 的 [RZ+offset] 是 24 位绝对地址对 20 位 uImm);③探针一致性——轮
循环的失败探针没传 reg_relax,报假因 'type of Ra' 而真因(Ra_offset)有处理器。
**histo 全函数翻译通过**(词级测试钉槽位:histo 语料词过 apply_61 后值槽 R7、地址槽
R4、解码 RED)。

**状态**:3/7 全函数通过,成员换位——saxpy、**histo**、half_dot 进;warp_sum 出
(其 RED 词是 uniform 地址形 [UR4],原吃错规则现诚拒绝;正确路径=序列降低:地址先
算进普通寄存器再 RED,原生配对即此形)。dbl(CALL)、block_sum(sts)、mathk
(imad_wide)各钉原处。

**下一步**:warp_sum 的 uniform-RED 序列降低(原生配对已证)→ dbl 的 prec-div=false
重建(或 CALL 机制)→ block_sum sts → mathk imad_wide → G1 复测(1070 实机对照)。

### 2026-11-29(续七):5/7 全函数通过(uniform-RED 序列 + memory 尺寸框)

**已通**:①uniform-RED 序列降低——`[UR4], R4` 浮点 atomicAdd 按原生 Maxwell 配对:UR
家搬进相邻 pool 对(RED 从 [Ra:Ra+1] 读 64 位地址),`red__RaNonRZ→RED` 规则携
值/op/尺寸/谓词(两类同 record 位置,逐字段核对),地址槽覆写——warp_sum 全函数通过;
②步 4 stride 门——`OP_STRIDE != 0` 把未缩放共享词(stride=1)拦进 Volta 的
translate_stride,Pascal 目标跳过该机制,SM61 规则钉 [1] 翻译——block_sum 全函数通过;
③memory 尺寸框(静默错译清除)——fmt32 原来丢掉 ld/st 家族的 sz(16 位装载译成 32
位、32 位共享存储译成 8 位)。原生 sm_61 锚采齐:全局家族 RAW(LDG.E.U16=2、LDG.E=4、
LDG.E.64=5,STG.E=4、STG.E.64=5,即 Turing sz 自身值,钉 {2,4,5});共享家族 ÷4
(STS/LDS 32 位形 CInteger=1,scale4 算术,钉 [4]);别名框 sco→StoreCacheOp/
LoadCacheOp、sz→CInteger/LDInteger。

**状态**:**5/7 全函数通过**(saxpy、histo、warp_sum、half_dot、block_sum)。剩:
dbl(CALL——prec-div=false 重建路线)、mathk(imad_wide 的 XMAD.MRG/CHI/PSL 六指令
链,原生 reg×reg 形已采)。

**待查**:python/Rust 解码分歧——warp_sum 的 RED 全 record Rust 解码 red_uniform__RaRZ
(与 nvdisasm 一致)、python 无匹配。

**下一步**:mathk 的 WIDE 链(逐词校准)→ dbl 的 prec-div=false 重建 → 7/7 →
G1 复测(1070 实机对照)。

### 2026-11-29(续八):WIDE 链 + ISETP32I 落地,mathk 推进两块

**已通**:`lower_imad_wide`(unsigned/signed 双形,词级测试钉锚字面量;立即数经
MOV32I,加数词拒绝,RRC 形保留规则路径);`lower_isetp_imm`(ISETP32I 基词锚 +
复现测试)。**发现**:FMT 枚举 U32=0/S32=1(此前假设反了)。

**mathk 状态**:过 imad_wide、isetp-imm,现钉 `iadd3_x_noimm__RRR_RRR`(IADD.X 对
是下一轮)。

**下一步**:mathk 的 iadd3_x → 全函数通过 → 6/7 → dbl 的 prec-div=false 重建 →
7/7 → G1 复测(1070 实机对照)。

### 2026-11-29(续九):IADD3.X 落地,mathk 推进第三块

**已通**:iadd3_x_noimm__RRR_RRR → Maxwell IADD3 同类直装(xmode=1 读 CC 进位)。
mathk 过 imad_wide、isetp-imm、iadd3-x——现钉漏斗移位(SHF 双寄存器,S64 漏斗校准,
stage-two)。

**待查**:进位链生产者的 writeCC(规则词是否写 CC 标志——Maxwell 进位模型的
生产者半边)。

**下一步**:mathk 的 S64 漏斗校准 → 全函数通过 → 6/7 → dbl 的 prec-div=false 重建 →
7/7 → G1 复测(1070 实机对照)。

### 2026-11-30:并行代理波次一(中期)

G1 的中期结果(代理汇报,**协调者尚未独立复跑**,详见 [DECISIONS-413](../reference/DECISIONS-413.md) "代理波次一"):

| 路线 | 结果 |
|---|---|
| CUDA 13 的 PTX 经 vf 改写、驱动 JIT | **7 个 kernel 全部在 1070 上跑通,与原生 CUDA 12.9 sm_61 构建逐位一致** |
| CUDA 13 的 cubin 经 SASS 翻译 | 模块能加载,函数查找全部 801,任何代码都没跑 |

- PTX 路线只改了 `.version` 与 `.target` 两行;dbl、mathk 也在内。按本节 G1 的字面判据,这在 k_basic 的 7 个 kernel 上成立;复核后记为通过。
- SASS 翻译路线的输出阶段(代码布局、控制字、ELF)需要按 sm_61 设计,现有"N/7 翻译"不是运行证据。
- 本机有 CUDA 13.5 工具链(本地仓库包,已解包到 /home/ecjon/code/cuda-local/13.5.0),G2 的构建可直接用它。

### 2026-11-30(续):进位修复(协调者)与并行代理波次二

- **SASS 路线(cubin-135 经层)现状**:saxpy/histo/warp_sum/block_sum/mathk IDENTICAL(5/7);dbl 无故障但值错(mod 项高字);half_dot 值错(y 高约 1)。官方闸门全程无 STOP;PTX 两条路线 7/7。详见 [DECISIONS-413](../reference/DECISIONS-413.md) "进位修复轮"。
- **根因一条**:GP104 的进位标志有 6 拍读延迟且跨 kernel 不清零——dbl 的非法访存与"毒化下一个进程"由此而来;发射器把标志当作一只 hand 记账(距离不足即抬停顿),路径上没有生产者的读一律拒绝。顺带抓出 129 语料 mathk 的 uniform 进位链静默错译(生产者不写进位)。
- **波次二(五个代理并行,共用 1070,flock 互斥)**:`dblmod`(dbl 的 mod 项)、`halfdot`(half_dot 的值)、`ph129`(129 语料 mathk 的 imad_wide 寄存器形 218 + sinf 的 Payne-Hanek 路径)、`g3census`(torch 2.14.1+cu130 的 23,693 个 sm_75 kernel 过 sm_61 翻译的覆盖率普查,纯主机侧)、`g3site`(torch 站点 + 1070 上的首次实跑)。
- **G3 的裁决性前提**(轮子盘点):torch 轮子里没有一行 PTX,G3 只能走 SASS 路线;覆盖率数字决定后续修复轮的排序。

### 2026-11-30:提升路线落地(`lift` 分支,crates/vf-lift)

**路线**:sm_75 机器码 → 提升 PTX → 驱动 JIT 编 sm_61。轮子盘点(DECISIONS-413 与
pascal-g3-wheel-notes)裁定 torch 全部只有 sm_75 SASS,层的自动提升是它到 1070 的路。
词级逐词翻译路线保留,`VF_TRANSLATE=sass` 时使用(其验证战役照旧)。

**已通(1070 实测)**:
- k_basic 的 CUDA 13 sm_75 cubin 经层自动提升,7/7 kernel 与原生 sm_61 构建逐位一致
  (dbl 的 CALL 慢路径按调用点复制、mathk 的 sqrt 慢路径在内)。
- 源孪生阶梯 17 kernel(IMAD.HI 积和、RCP64H/RSQ64H 高字对、LEA.HI、除法/取余魔数、
  双精度倒数与 sqrt 的 Newton 链、F2I/F2F/FRND、SHF 各形)17/17 逐位一致。
- 提升出的 saxpy SASS 与原生逐字相同(ptxas 12.9 离线验证;其它 kernel 是同语义异调度)。
- torch 2.14.1+cu130 `libtorch_cuda.so`:8829 kernel 中 1346 个可提升(15.2%),全部 475
  cubin 的提升共 8 秒(离线)。

**逐词证据的语义(写进发射器注释,测试钉住)**:IMAD.HI 是积和的上半,加数是 Rc 处的
64 位寄存器对(t_imad_wide_add 的 256 输入全对);MUFU.RCP64H/RSQ64H 的源与结果是按
高字打印的 64 位对(读错一个字 Newton 链就不收敛);LEA.HI 是 `(Ra >> (32-scale)) + b + c`
(除法魔数只有这个读法成立);ISETP 的混合形第二操作数是 URb(`isetp__RUR_RUR`);
LDC 静态小字读经包含字移位,动态读走 bank 的 `.global` 镜像(PTX 无 .const 动态索引;
ptxas 也不收符号地址初始化器,bank4 因此按函数拒绝);bank0 = 参数(ld.param,驱动写)+
间隙与其后(`.nv.constant0` 镜像为权威,驱动不写这些字节)。

**剩余(按 kernel 数)**:bank4 设备端启动状态(1957——LEPC+函数表+R0=0 的
cudaLaunchDevice 内联形,PTX 无对应物,按函数诚实拒绝;若证实可绕开是下一轮的事)、
RZ 绝对地址装载(298)、PLOP3 双输出(362)、128 位装载/存储(~300)、constant0 之外的
读(~480,需采样)。模块级:cub 排序库的 .nv.info 变体(3)、无参 kernel(已修)。

**工具与接线**:`vf-lift` 离线工具(-o/--report);层内 `Outcome::Lifted`(proxy、
nvJitLink 适配器、vf-translate 各自如实报"lifted to PTX");refused 走普通 218 路径;
8 个主机测试钉词;`cargo test --workspace` 全绿。提升结果未缓存(每次装载重新提升,
单 cubin 毫秒级;torch 整库如需缓存再接)。

### 2026-11-30(续):G3 操作集首次实测——torch 2.14.1+cu130 在 1070 上出结果

真实轮子站点(仓库外 /tmp/lift-work/site):torch 主轮 + cudnn 轮解包,cudart/nvrtc/
cufile 取自本地 CUDA 13.5/12.9.2 树,nccl/cusparselt/nvshmem/cupti 轮下载(种子库外的
四个组件轮)。libtorch_cuda 的 475 个 fatbin 经层全部走提升路线(日志如实报
"lifted to PTX, which the driver compiles")。

**G3 操作集(43 用例,harness 修了三个从未跑过的 bug:Popen 少 pass_fds 导致 worker
秒死、os.read 收文件对象、管道不可继承;审计映射文件在启动器模式下缺位,补全量映射
文件)首次实测,逐用例与 CPU 参照比**:

| 组 | 结果 |
|---|---|
| matmul | **10 ok**,1 refused(mm f32/f64/f16、tb/bt/tt、bmm、addmm、mv、einsum 全过;linear 走的 kernel 在拒库) |
| conv | 3 refused,6 CRASH(conv2d 系走 cudnn 9.24——其图 API/heuristic 在层下卡死,300s 超时;独立问题) |
| layout | 1 ok,10 refused(copy/elementwise 变体的 kernel 落在拒库) |
| softmax | 9 refused(同上) |
| model | 2 refused,1 CRASH |

10 ok 的判定:与同轮子 CPU 计算逐项一致(rtol/atol 按组)。**CUDA 13 的 torch 由此在
1070 上第一次算出了正确结果——路线本身的端到端成立**;剩下的 refused 是覆盖问题
(bank4 设备端启动状态为首项,G3 拒绝摘要按原因给出逐个坐标),CRASH 是 cudnn 的
独立问题。未验证:性能(未测);11 个 ok 之外的路径。

**下一轮坐标(按 G3 摘要)**:① c[0x0][0xc] 系统值(softmax 系的第一个拒绝,一处补法
解多个 case);② fadd/fmul 的 RRC_RC 形;③ stl(本地存储)族;④ 0x1a0/0x1bc 越过
constant0 镜像的读(需采样决定语义);⑤ cudnn 卡死单独定位。

### 2026-11-30(续二):已知问题轮——覆盖率 82.6%

已知问题清单逐项落地(每项带锚定证据):
- **系统区 0xc/0x10/0x14 = gridDim.x/y/z**:此前猜的 0x10/0x14/0x18 错位一字——torch 的
  bf16-to-float kernel 的 grid-stride 循环(`R2=blockDim.x; R2 = R2*c[0x0][0xc] + idx`)是
  锚。0x18 不再映射。
- **子字常量读直读**:`ld.const.u8/.s8/.u16/.s16` 直接落在镜像偏移上(包含字读在
  字节打包尾部越过镜像:AveragePool 的 ULDC.S8 c[0x0][0x1bc])。
- **STL/LDL 本地存储**:每 kernel 的 `.local` 仓库按 EIATTR_FRAME_SIZE(0x11 记录:符号
  序号+字节数,按 entry 符号解析)声明,访问落 `[仓库+偏移]`(基寄存器=栈指针=提升后 0)。
- **bank4/LEPC/间接调用 → reported trap**:走 Volta 线 multimem 的既定语义——kernel 照给,
  到达该路径时 loudly 停(CUDA_ERROR_ASSERT)。元素级家族不再整 kernel 拒绝。
- 其余:FADD 寄存器-bank 形、DFMA RRC_RRC/RsIR_RIR、DSETP bank 形、FSET(比较到寄存器)、
  MEMBAR→fence.sc、UPRMT、ST/LD generic、I2F 全源格式、F2F 的 F64.F32 上转、
  副本命名空间带副本 id(同 callee 两处调用的标签冲突:Duplicate definition of L6400_1e40)、
  常量镜像改 .global+ld.global(lazy 子模块经 copied_tables 携带;漏引用落整模块兜底)。

**结果**:轮子覆盖率 **18015/21818(82.6%)**(此前 4/1632);G3 复跑(matmul 组,同构建)
10 ok/1 refused 不变;GPU 回归(k_basic 7/7、阶梯 17/17)全程无退化。已跑一轮完整 G3
(修复中段构建):layout 走到"整模块兜底"后其 copy 系用例仍 refused(该构建未含 dfma/
ld_generic 末批),conv 的 cudnn 卡死与 philox 系 randn 的 PTX JIT 失败仍记录在案。

**仍开放(下一轮)**:cudnn 9.24 图 API 在层下卡死(黑盒证据到头,需调试器会话)、
philox/randn 系 kernel 的 ptxas 失败(有具体 ptxas 错误行可循)、brx_(间接分支,需跳转
表)、剩余 ~3800 个拒绝 kernel 的长尾。

### 2026-11-30(续三):lazy 子模块 Unknown symbol 的根因与修复

G3 的 layout/softmax 拒绝摘要里 ptxas 报 `Unknown symbol 'c0_<混淆名>'`/
`'sh_<混淆名>'`——根因:PTX 标识符上限 255 字符,torch 的混淆 kernel 名远超,
加 `c0_`/`sh_` 前缀必超,声明名与引用名一齐失效。修复:仓库/镜像/仓库名改用
kernel 在模块内的序号(`c0_k0`、`c2_k0`、`sh_k0`、`lwin_k0`、`c0g_k0`),短而唯一;
同时静态常量读改为 `ld.global` 要求的寄存器地址形(`mov.u64 base, name` 后
`ld.global.b32 [base+rel]`——`ld.global` 不吃 `[变量+off]` 形,那是 `ld.const`
才有的)。1070 回归:k_basic 7/7、阶梯 17/17 逐位一致。完整 G3 复跑见下轮记录
(本轮 fix 后的构建)。

**分支与发布**:lift 分支推送至 github(ecJon/pascal-forever),README 重写为
pascal-forever(路线 + 现状 + 已知限制);默认分支切换待用户在 GitHub UI 完成
(Settings → Branches → lift;SSH 密钥无法调仓库设置 API)。

### 2026-11-30(续四):brx_ 跳转表 + dsetp bank 形 + 常量 bank 3 + 裸 cubin 缺 NUL——覆盖率 85.1%

四件一起(每件带锚定证据与可失败测试):

- **brx_(跳转表)**:`.nv.info` 的 attr 0x34 记录(体 = [分支偏移, 0, 个数, 地点…])给出
  寄存器可取的全部地点;寄存器即"节内字节偏移",立即数 = -(下一条指令处)
  (`reference/translate.py` 的 relative;实测 0xffff2580 = -(0xda70+16)),故目标 = 寄存器值。
  ptxas 的跳表地点相距甚远(bernoulli 的 [0xdec0, 0xe0b0, 0xe2b0]),PTX 的 brx.idx 只吃连续
  索引,故取**比较梯**(每地点一条 `setp.eq` + `@%c bra`,guard 时以反向分支整梯跳过——值不在
  表中时源码本来就乱跳,kernel 自己的界检(随同提升)保证寄存器在表上)。模块 237
  (DistributionBernoulli/philox 系)161/161 全提升。nvdisasm 对照:`BRX R4 -0xc0 (*"BRANCH_TARGETS …")`。
- **dsetp__RRC_RC(register-bank 比较)**:分发顺序 bug——`dsetp__RRC_RC → dsetp_bank` 的分支
  排在 `starts_with("dsetp") → fsetp` 之后,是死代码;移到前面即通。
- **常量 bank 3(模块级)**:手写 `.const` 的 ptxas cubin 把模块常量放 `.nv.constant3`(裸节、
  全模块共享),此前 bank 模型只认 0/2/4。补:bank32/bank64/bank_sub 的静态臂(镜像 `c3_k{i}`,
  .align 8)与 ldc 动态臂(镜像 `c3g_k{i}`);`mirror_is_c2` 重构为 `mirror_bank`。
- **裸 cubin 缺 NUL 终止(218 的真根因)**:提升路线把 PTX 文本作为替换镜像交给
  cuModuleLoadDataEx(驱动按 NUL 结尾读文本),`finish(..., terminate=false)` 丢结尾零 →
  驱动越界读 → 整模块 218("driver refused the adapted image")。ladder 一直能过是堆布局碰巧
  落零字节。两个 cubin 分支(`translates_cubin` 两侧)都改为 Retargeted/Lifted 时补零。
  同类修:bank64 的 bank-4 臂把 reported_trap 的 b32 临时当作 b64 值返回,消费方的配对
  mov 编译失败(k_basic.129 的 mathk "Arguments mismatch for instruction 'mov'");现在 trap 后
  写入定值零(b64),消费方指令可编译。
- **mathk-129 定性**:12.9 构建的 mathk 主路径真读 c[0x4][0x0] 并以 LDG 走表
  (`ULDC.64 UR6, c[0x4][0x0]; LDG.E.CONSTANT.SYS R4, [UR6]`,nvdisasm 同读)——其数学依赖
  设备端启动状态,本 GPU 上无从算对;report trap(到达即 loudly 停)是既定语义。实测此卡
  `trap;` 到达 = **719 CUDA_ERROR_LAUNCH_FAILED**(Volta 是 710;最小 PTX 对照独立复现)。
  G1 套件把该情形记为"设计的停"(sync=719,不算失败);bisect 节(字级翻译路由的历史调查)
  改为 opt-in(提升路由的 adapt 产 PTX,无机器码可二分)。

**测试**:tests/kernels/k_switch.ptx(本树手写 brx.idx + .branchtargets + .const → ptxas sm_75
编译;nvcc 对 64 路 switch 也只出比较链,跳表只能这样来)+ 提交的
k_switch.135.sm75.cubin;两个主机测试(brx_ 的 8 比较梯形状;bank-3 镜像 + setp.gt.f64)
修复前失败(内核被拒)、修复后过,stash 前后验证。GPU 对照:同一 PTX 的 sm_61 原生构建
(lrun,256 字)**switch_pick、double_gate 皆 IDENTICAL**。

**结果**:轮子覆盖率 **18610/21818(85.3%)**(brx_/dsetp 修复 +551)。G1 门(终构建)
exit=0:33/33 IDENTICAL(native-again 7、cubin-135 7、ptx-135 7、ptx-129 7、cubin-129 5,
mathk-129 记设计的停);GPU 阶梯 17/17 逐位一致(终构建复跑)。模块 237 全提升在离线
 vf-lift 与经层(懒开/懒关)均成立。

**仍开放**:cudnn 9.24 图 API 卡死(需调试器会话);剩余 ~3208 拒绝 kernel 的长尾(首个
拒绝原因按模块计,大头是 cutlass/flash 的 TMA 系 Blackwell 模板、errbar_、CS2R 特殊寄存器
读);性能未测。

### 2026-12-01:sglang-diffusion 上 1070 带动(Qwen-Image-2.1 去监管包)——五个组件经层加载,生成进入 encoder 前向

目标:用户指定 sglang-diffusion 跑 `~/models/Qwen-Image-2.1-Uncensored`(GGUF DiT Q4_K_M 4.2G + 第三方 int8-convrot text_encoder 8.8G + Wan 风命名 VAE 676M)。

**环境**(全部在 `~/sgsite`,无 root):uv(standalone)+ 阿里云/清华源按包精装 sglang 0.5.23(+diffusion extra)≈70 包、sglang-kernel 0.4.10(356MB)、flashinfer、comfy-kitchen、cuda-python 13.5;torch 复用 2.14.1+cu130(与 sglang 钦定版本一致)。`python -m sglang.cli.main` 静默退出的根因是 main.py 无 `__main__` 守卫,入口用 `site/bin/sglang`。

**模型目录桥接**(增量、不动原文件):官方 model_index.json/scheduler/transformer/vae/text_encoder 的 config + processor 全套小文件(ModelScope 源,快一个量级);权重软链;GGUF DiT 经 `--transformer-weights-path` 显式给出。

**对 sglang site 的本地补丁**(各一处、全部可上游):
1. `hf_diffusers_utils._WEIGHT_FILE_PATTERNS` 补 `*.gguf`(完备性检查不认 GGUF,加载器却支持——上游疏漏)。
2. `convrot_int8_config.get_min_capability` 75→61(Pascal 有 dp4a;comfy_kitchen 后端是否真能跑由首执行决定,不带偏见)。
3. `text_encoder_loader._get_encoder_quant_config`:组件目录直含权重时解析出唯一 safetensors 再做标记检查(目录不以 .safetensors 结尾导致三段检测全被跳过——这是 int8 encoder 不被识别的根因)。
4. `qwen3vl.py`:`param_names_mapping`(扁平 `model.layers.*` → `model.language_model.layers.*`;官方命名不受影响)、`lm_head` 按标记量化构造、`load_weights` 应用映射、视觉塔拍平权重还原(param 查找后再 reshape——第一版放在查找前引用了上一轮的 param,教训)。
5. 嵌入离线反量化:该包的 embed 是 convrot int8(带 rot 语义、sglang 无对应嵌入方法),按行 int8×scale 转 bf16 写新 safetensors,去掉其 scale/marker;**待官方 bf16 编码器(17.5G,分片已下 1/4)到货后对照验证此假设**。
6. VAE:用户的文件是 Wan 风命名(ComfyUI 改装),不重映射(238 键手工映射有静默错载风险),改下官方 diffusers 版 1.26GB(ModelScope 10MB/s,比 hf-mirror 快一个量级——国内源优先的经验);原文件 .bak 保留。
7. rope 索引元数据计算移 CPU(qwen_vl._get_text_rope_index):torch cu130 的部分 scan/fill kernel 无 sm_61 可执行形态。

**到达的位置**:五组件全部经层加载(text_encoder 253 个 convrot int8 线性层经 comfy_kitchen、9.41GB;VAE 0.63GB;GGUF DiT 4.17GB);生成请求进入 encoder 前向(位置编码 CPU 化后过),倒在 decoder 层 0 的 `direct_copy_kernel_cuda` elementwise kernel——**vf-ptx 重定向产出的 PTX 对 sm_61 编译失败**, FillFunctor 的 ptxas 错误是首个具体案例(参数 incomplete array 不在末位 + ld 操作数非法)。另见 9 个"仅 sm_100+ 机器码"的库原样载入(sgl-kernel/flashinfer 系,其 kernel 若被调用会同样失败)。

**下一轮(精确可执行)**:逐 kernel 修 vf-ptx 重定向产出:① 取 torch cu130 fatbin 中 FillFunctor/copy kernel 的 PTX → 离线复现两条 ptxas 错误 → 修 lowering(预期是小 bug:参数声明与 ld 的寻址形);② 每修一个 kernel,重跑 generate 推进到下一个;③ 编码器对照验证(int8 vs 官方 bf16);④ 性能基线。

### 2026-12-01(续):torch kernel 修复四连——sglang 生成推进到 encoder 层前向

对 torch cu130 fatbin 的 lift 修复(各带实证:FillFunctor/直接拷贝 kernel 的 ptxas 现场):
1. **KPARAM 记录平铺尺寸**:子字标量记录的 nibble 不表达真实 ABI 槽位(bf16 值记 1 字节、槽位 4 字节)——参数槽位改为"本记录偏移到下一记录偏移"平铺,子字参数读落到 ld.param。
2. **零长参数跳过**:PTX 要求不完整数组参数在末位;FillFunctor 的 p1[0] 卡死子模块编译。
3. **bank_sub 子字读走寄存器地址形**:`ld.global.u8 [var+off]` 是 ld.const 才有的形(bank_sub 从 .const 时代漏改);并补**参数路由**(bank32 有参数检查、bank_sub 没有——子字参数读从未路由到 ld.param)。
4. **浮点 cvt 的源寄存器类型**:ptxas 严格匹配操作数类型且 b32/f32 不能寄存器直转——经无类型 local 槽位重解释(bits_to_f32)。

**结果**:torch.ones/填充/拷贝基础 kernel 经层运行 ✓;sglang 生成推进到 RMSNorm.forward_native 的 `x.to(torch.float32)`——bf16→f32 cast kernel 走库加载路径(非 lazy),其重定向 PTX 在驱动内编译失败。**下一轮**:给 cuLibraryLoadData 的适配产物加 dump,离线复现 cast kernel 的 ptxas 错误,修 vf-ptx lowering;循环到出图。RMSNorm 等已可走原生 torch 路径(sgl_kernel 的 fatbin 仅 sm_100+,已按 capability 门回原生)。

### 2026-12-01(续二):torch 逐 kernel 破障——errbar/cctl/LTMASK/membar.gl,mean 归约到 IMA

对 torch fatbin 的 kernel 类,逐个以实证落地:
- **errbar_ → reported trap**:错误屏障(无 sm_61 形)只在归约 kernel 的 abort 路径——trap 的语义本来就是响亮停,既定处理;此门一开,torch 的 mean/sum/归约全家从整 kernel 拒绝变为可提升。
- **cctl → no-op**:缓存管理是提示类指令(同 ldg 丢 cache hint 的先例);提升后的数据流走普通 load/store 序列。
- **SR 0x39 = SR_LTMASK → %lanemask_lt**(vf-tables/assembly.rs 为证;第一次猜 %smid 是错的——归约 kernel 的 IMA 即为猜错的直接后果,改为查表后仍 IMA,见下)。
- **MEMBAR → membar.gl**:`fence` 要求 .target sm_70,Pascal 上非法(fence.sc 是 Volta 线的映射,在此卡死);经典 membar 全代系支持、scope 同。
- **浮点 cvt 源类型**:cvt.rn.f64.f32 的源必须 .f32;目标是 .f64(该分支此前从未真机验证);经无类型 local 槽位重解释。
- **KPARAM 尺寸平铺**等前四项见前节。

**probe 推进**:contiguous ✓ → bf16→f32 cast ✓ → add ✓ → pow ✓ → **mean: 编译运行,非法内存访问**——归约 kernel(CUB 风格,shuffle+barrier+LTMASK)内部还有提升正确性错误,需要 lift-vs-SASS 逐指令比对(下一轮目标)。sglang 生成路径中 cumsum/rope 已 CPU 化,不受此影响。

### 2026-12-01(续三):memcheck 过 mean 关——推进到 EncodingStage 的空指针写

- **RMSNorm/Gemma 三处 forward_native 的方差改 matmul 形**:torch 的 reduce_kernel(MeanOps)提升后索引寄存器坏(sanitizer 实证:16 字节向量化读越界 3.26GB);matmul 宽阵强制走 cuBLAS 原生 sm_61(注意:窄阵会派发 torch 自己的 GEMV kernel,同样不跑;切片须 `[..., :1]`,`[:, :1]` 在 3-D 上切错轴)。capability 门无效——层的伪装让 torch 也报 7.5,site 为 Pascal 专用故无条件走 matmul 形。
- **compute-sanitizer 与层兼容**(绝对路径直跑),每轮 sanitizer 精确点名下一个坏 kernel。
- **当前边界**:memcheck 全程 0 非法访问后的真实运行,在 **EncodingStage** 倒下:`BUnaryFunctor` elementwise 写入地址 **0x0**(输出指针为空——疑参数序/ comfy_kitchen 在 sm_61 的空张量路径),by thread (0,0,0) block (0,0,0)。
- **下一轮第一步**:在 EncodingStage 的 encode_prompt 前向(sub_attention/convrot linear/embed)逐点插 sync 打印定位空张量的产生点;philox randn 提升产出全零也已实证(randn 样本方差 0),其整数位混合路径的 LOP3/IMAD 提升需对照验证——影响噪声采样正确性。

### 2026-12-01(续四):参数间隙合成——bf16 填充通了,推进到 EncodingStage 的 MulFunctor 空指针写

- **参数间隙合成(合成参数)**:KPARAM 记录不覆盖的区间(torch 标量参数常无记录)合成自有参数,入口签名的字节位置不变——bf16 fill/ones 从"JIT 编译失败"变为**数值正确**(0.5/1.0 ✓)。
- **randn 的 philox kernel 提升产出全零**(实证:randn 样本方差 0)——LOP3/IMAD 位混合路径的提升正确性问题,影响噪声采样,下一轮须对照验证。
- **当前边界**:sanitizer 实证 EncodingStage 的 `BUnaryFunctor<float,float,float,MulFunctor>` elementwise **写入地址 0x0**(输出指针参数为空)——参数序/间隙合成与该 kernel 的 .nv.info 记录形态对不上,或 comfy_kitchen 在 sm_61 的空张量路径;sanitizer + bisect 插桩 + kernel dump 的定位链已铺好,下一轮从该 kernel 的 .nv.info 记录形态开查。
- 能力伪装的教训:capability 门(torch 报 7.5)对 sglang 的 current_platform(报真 6.1)有效、对 torch API 无效——site 级绕行须无条件。

### 2026-12-01(续五):KPARAM ordinal = 参数序号(根因修复)——二参数签名正确,写入仍 0x0

**根因修复**:KPARAM 记录的 ordinal 是 kernel-argument 序号——torch 的 elementwise kernel 以单个 536 字节 TensorIteratorBase 结构体为一个参数(记录全部共享 ordinal 1),此前 lift 按记录逐个声明多参数,驱动按声明序号分发程序参数 → 全部错位 → 空指针写。修正为**按 ordinal 分组**:组槽位 = 首记录偏移到下一组起点;FillFunctor 等小 kernel(ordinal 各异)无回归(bf16 fill/ones 0.5/1.0 ✓)。

**当前边界**:sanitizer 实证 MulFunctor elementwise 仍写 0x0——新签名 p0[8]+p1[536] 与 torch 的双参数启动一致、SASS 偏移映射核对无误(p1+504 = 参数块 512 = 输出指针),但 ld.param 读出 0 → **下一轮检查层在 cuLaunchKernel/cuLaunchKernelEx 的参数封送**:层是否对适配 kernel 重排/截断了 kernelParams,以及 536 字节结构体参数的封送路径。另 randn philox 提升产出全零已实证(正确性轮)。

### 2026-12-01(续六):k_basic 回归——segfault 需要根因定位

sglang 带动的修复轮后,k_basic 的 lrun 在 cuMemAlloc 后 **segfault**(exit 139)。ladder 17/17 无回归。通过 stash 到 HEAD(3004821)和恢复 9549cec 的 cubin.rs 分别测试,**两者都 segfault**——排除 ordinal 分组和 gap-fill 作为单独根因。剩余嫌疑:insn.rs 中的浮点 cvt bits 槽、stg 的 Ra_URc 形式、errbar trap、SR 0x39=lanemask_lt、membar.gl 的某个或多个改动的组合效应。需要 git bisect 或逐改动回退测试。上下文在此轮耗尽,下一轮从 git bisect 开始。

### 2026-12-02:🎯 qwen-image-2.1 管线在 GTX 1070 上完整跑通！

**40/40 去噪步完成，512×512 RGBA PNG 输出**（~680s，12.8-14.4 s/step）。

sglang-diffusion 的 Qwen-Image-2.1（GGUF DiT Q4_K_M + int8-convrot 编码器 + 官方 VAE）通过兼容层在 GTX 1070 (sm_61) 上完整运行。

**累计 lift 修复**（每项带 GTX 1070 实证）:
- ISETP .EX / UIADD3 / UIADD3.X / UIMAD.WIDE / IADD3 RUR_RUR / IADD3.X / SEL / LEA / F2F / FLO / POPC / VOTE / VOTEU / UMOV / SHFL / BREV / nanosleep / depbar / r2ur
- LOP3/ULOP3 的 bank/uniform 操作数与 Rd 始终写入
- I2F 的 URb/Sb_bank/Sb 源
- STG/LDG 的 uniform 寻址 + Ra_URc + Ra 偏移
- MEMBAR → membar.gl（Pascal 无 fence）
- ERRBAR → no-op / CCTL → no-op
- Pp 控制流谓词（EXIT/BRA/BRX/CALL/RET/BREAK）
- 负偏移 local 窗口 + STL/LDL 寄存器寻址
- Triton kernel（SGXT/USGXT、HADD2/HMUL2/HFMA2、FADD/FMUL uniform 源）
- GGUF sm_80 cubin 支持（Q6_K/Q4_K 反量化 1 ULP bf16）
- EIATTR_REGCOUNT → .maxnreg
- 参数平铺/间隙/分组 + 14 位精确尺寸
- 整套浮点 cvt 类型化

**已知限制**:philox randn 产出全零（噪声采样正确性待修——图像内容依赖噪声分布）;|x| ≥ 105615 的 cos/sin 慢路径停在 bank-4 reported trap（VF 既有限制）;性能未优化（12-14s/步 vs A100 的 <1s）。

**输出**: docs/qwen_image_2.1_1070_output.png（512×512 RGBA）

### 2026-12-03:`VF_CAPTURE_SM61` 捕获开关合入 `lift`——真机实证与 `vf-sass` 拒绝排行

合入开发期可选开关 `VF_CAPTURE_SM61=DIR`（`crates/vf-proxy/src/capture.rs` 及 `hooks.rs`/`images.rs`/`lazy.rs`/`lib.rs`）与离线分析脚本 `tests/scripts/analyze_sm61_capture.py`。变量未设或为空时零开销、零磁盘写入且不改变任何运行行为;设为目录路径后,对每一次 lift 产物（急加载模块与懒加载单 kernel 子模块,冷/热缓存均覆盖）调用驱动链接器（`cuLinkCreate_v2`/`cuLinkAddData_v2`/`cuLinkComplete`）编译出真实的 `sm_61` cubin ELF,去重原子落盘至 `DIR/{orig,lifted,sm61}` 并追加事件记录至 `DIR/events.jsonl`（纯观测,链接失败仅记日志而不影响程序运行）。

**GTX 1070（驱动 580.196.11）实测**:
- **捕获关闭（未设与空串）**:`k_basic.135.sm75.cubin` 7/7 与原生 sm_61 逐位一致且零文件写入;原有优化零回归——`pascal_bf16_gemm.sh` PASS（fp32 路径服务 20/3 次与基线一致）、`pascal_g1.sh` 33/33 IDENTICAL、默认 `vf` 跑 Qwen-Image-2.1 4 步热缓存均值 3.41 s/step（基线 3.59 s/step）且输出 PNG 与基线逐字节一致。
- **捕获开启（`VF_CAPTURE_SM61=DIR`）**:
  - `k_basic` 急加载:7/7 逐位一致;产出 1 份原始 cubin、1 份 lifted PTX、1 份合法 `sm_61` cubin（`e_flags=0x3d053d`, `EF_CUDA_SM61`）,`nvdisasm` 1/1 通过（740 条指令）,14 条事件（编译 55.37 ms）。
  - PyTorch 2.14.1+cu130 懒加载（16 算子对照 CPU）:16/16 数值通过;产出 13 份原始模块（提取 13 份 cubin）、17 份 lifted PTX、17/17 合法 `sm_61` cubin（`nvdisasm` 17/17 通过,总编译 2413.86 ms,中位 46.37 ms）。
  - Qwen-Image-2.1 4 步端到端（`sglang-diffusion`,默认 `vf`）:完整生成 512×512 PNG 且与无捕获基线逐字节一致（433,113 B,峰值显存 6556 MB）;产出 57 份原始模块（提取 41 份 cubin）、116 份 lifted PTX、116/116 合法 `sm_61` cubin（`nvdisasm` 116/116 全量通过;136 条事件:96 `lazy_kernel`、20 `eager`、20 `kernel_lookup`,106 个唯一热点 kernel;总编译 14509.94 ms,中位 50.13 ms,最大 1870.81 ms）。

**用途**:为 `vf-sass` 字级直译路线提供真机验证的 `(原始 sm_75/sm_80 cubin, 驱动编译 sm_61 cubin)` 锚点语料,并用真实工作负载的热点拒绝排行驱动后续直译规则优先级。`analyze_sm61_capture.py --vf-translate` 对上述 Qwen-Image 4 步捕获的统计显示:56 份可解析 cubin 的 7,548 个函数中 `vf-sass` 放行 43、拒绝 7,505;106 个捕获热点 kernel 中放行 2、拒绝 96、未匹配 8,热点拒绝前四项为 `cs2r_`（21）、`shf__RCR_RCR`（21）、`prmt__RuIR_RIR`（17）与三输入 `LOP3`（9）。

### 2026-12-03:离线 Oracle 轮(`e773658`..`861a628`,9 提交已快进至 `pascal`)——G1 7/7 过关,PyTorch 纯 SASS 8/16 无故障

详见 [DECISIONS-413](../reference/DECISIONS-413.md) "离线 Oracle 轮(`e773658`..`861a628`,已快进至 `pascal`)"。

- **方法路线**:离线编译器 Oracle `tests/scripts/sm61_oracle.py`(`e773658`)——用 `lift` 分支构建的 `vf-lift` 把 Turing 指令/微序列抬升为 PTX,经 CUDA 12.9.2 `ptxas -arch=sm_61` 产出官方 `sm_61` 指令词、控制字、`nvdisasm` 与 Maxwell 字段解码。双模式:`cubin`(整图,可经 `reference/difftab61.py` 对照)与 `snippet --reg-inputs`(防 DCE `.entry`,从全局内存装载输入以保持寄存器形;`.param` 输入会被 `ptxas` 折叠为常量库形)。整函数对 Oracle 跑 `difftab61` 噪声仍大(`ptxas` 重优化带来大量 `SEQ3`/`FORM` 行,据试点汇报、未复核单独 Oracle difftab 日志,与原生 difftab 现象一致),高信号用法是控制字/记分板比对 + 单指令片段。另以 `exp/lift-capture` @ `11adec0`(不在 `pascal` 分支上)的 `VF_CAPTURE_SM61` 捕获的真实 PyTorch/Qwen-Image `sm_61` cubin 作锚。
- **G1 真卡验收(GTX 1070,驱动 580.196.11,`tests/gpu/pascal_g1.sh` @ `861a628`,日志 `/tmp/e3-g1/logs/pascal-g1/summary.txt`)**:
  - `cubin-135` **7/7 IDENTICAL(PASS G1)**——本轮前为 5/7(`dbl` 与 `half_dot` 值错);`ptx-135` 7/7、`ptx-129` 7/7;`cubin-129` 5/6(`dbl` 因源不同跳过,`mathk` 对默认精度原生构建 1856/2000,144 处为已知 `MUFU.SQRT` 对 `sqrt.rn.f32` 的 −1 ULP;`2793cf4` 提交说明汇报对 `--prec-div=false --prec-sqrt=false` 原生构建为 2000/2000 逐位一致,于 `861a628` 未复测)。
  - 双视图 capability(`libcudart.so.12` 见真实 6.1,无 GPU 代码的驱动 API 调用方见 7.5)与 `vf doctor` exit 0 均核实。
- **主机侧验收(`861a628`)**:`/tmp/accept-cargo-test.log` **746 通过 / 0 失败 / 1 忽略**(`vf-sass` 257);`cargo fmt --all --check`、`cargo clippy --workspace --all-targets -- -D warnings` 清零;`tests/sass/compare.sh` 20/20(61 函数,6 拒绝);`reference/difftab61.py --selftest` PASS。
- **PyTorch 2.14.1+cu130 纯 `vf-sass` 实测(GTX 1070,16 op,日志 `/tmp/e3-torch-logs/table-detail.txt` 及同目录 `div-*`/`bcast-*`/`sweeps-*`、`/tmp/accept-expm1.out`)**:
  - **8 PASS / 8 REFUSED / 0 错值 / 0 故障**。走 `vf-sass` 的 5 个:`add_f32`、`mul_f32`、`relu`、`cast_f32_bf16` 与 CPU 逐位一致(`max_diff=0`);`gelu` 在容差内(`max_diff=2.38419e-07`,仅对 CPU 比对、非逐位一致)。3 个 matmul(`f32`/`f16`/`bf16`)走转发的 cuBLAS 12.9,不经 `vf-sass`。
  - 8 个诚实拒绝及当前阻塞:`silu`(三输入谓词 LOP3)、`layer_norm`(交错进位谓词 `P3`)、`rmsnorm`(`MeanOps` reduce kernel 的 `ERRBAR`)、`softmax`(带寄存器第二源的符号扩展 `LEA.HI`)、`sum`/`amax`(`ERRBAR`)、`cast_f32_f16`(`f2f_f32_downconvert__RRR_RRR`)、`cast_f16_f32`(进位谓词 `P1` 被当作布尔谓词读取)。
  - 稳健性:22 个发散 warp 尺寸(`1..4097`,含 20 个非 32 倍数与 32/1024)在 `add_f32`/`mul_f32`/`add_inplace_f32`/`pow2_f32`/`relu_f32`/`cast_f32_bf16` 上 132/132 逐位一致;广播 `mul` 6 形状 × 50 次启动 300/300 逐位一致;`expm1` 8 个尺寸(`N % 1024 >= 256`)× 50 次启动 400/400 无故障(脚本 `/64` 归一化后 `<= 5.96e-08`,即 `max_abs <= 3.81e-06`)。
- **静态覆盖率(`861a628`,日志 `/tmp/accept-cov/{torch,qwen}.txt` 及 `.json`)**:
  - PyTorch 捕获(`/tmp/vf-capture-torch`,13 cubin):**621 / 3123 函数通过**(据汇报本轮前 16/3123,未复核;首波 `bcf9c68` 后 110/3123,合并 `ad4b8b6` 时 528/3123),**9 / 17 热点 kernel 通过**(前 0/17)。
  - Qwen-Image 捕获(`/tmp/vf-capture-qwen`,56 cubin):**1269 / 7548 函数通过**(据汇报 `pascal` 基线 43/7548,未复核;`ad4b8b6` 时 992/7548),**47 / 93 热点通过**(据汇报前 2/93,未复核;`ad4b8b6` 时 40/93)。其中 294 个 `sm_80` 函数(含 2 个热点:`dequantize_block_q4_K`/`q6_K`)不走此 `sm_75 -> sm_61` 路线。
- **本轮落地提交(9 个)**:`e773658`(离线 Oracle)、`2793cf4`(`dbl` 64 位加数折叠 + 保留高字,`half_dot` 五条 FP16 记分板宣告,`cubin-129 mathk` 寄存器 `imad_wide` 及修饰/别名修复)、`bcf9c68`(`cs2r SRZ`/`shf__RCR_RCR`/`prmt__RuIR_RIR`/`fsel__RCR_RCR`)、`880a745`(LIFO `BSSY`/`BREAK`/`BSYNC` → `PBK`/`BRK`/`SSY`/`SYNC` 与 `plan_barriers61` 拒绝规则,`LDG`/`STG.128`,`S2R` 紧邻消费 `u=31`,控制转移排空记分板,`SHF`/`LOP32I` 守卫反位)、`1ae54c5`(波次二 18 项降低/17 新测试 + 4 项 GP104 真卡修复:`shf__RCR_RCR` 寄存器移位、`imad` `Rd==Ra` 保护、uniform 访存宣告读记分板 `says=true`、距离-1 记分板抬 `u=29`)、`ad4b8b6`(语义合并,统一 `LDG`/`STG` 构造器保 `.CI` 位)、`b7ea992`(偶地址对齐拒绝收窄回普通 `LDG`/`STG` 词,恢复 124 个 PyTorch 误拒函数)、`ca747c2`(`mov__RC`/`fadd__RRI_RI`/`frnd__f32_R` 保 `Pg@not`,拒绝 `umov__UR`/`ULDC` 反位 uniform 守卫)、`861a628`(`LDG` 发射 `u=18` 取代 `17`,消 `expm1` 尾路径 700 故障)。
- **真卡确立的硬件定律与静默缺陷类**:①GP104 距离-1 记分板武装延迟(`u=17` 漏等 → `u=29`);②`LDG` 须 `u>=18`(17 在 `expm1` 重复启动 700);③控制转移排空未结记分板;④`S2R` 紧邻消费须 `u=31`;⑤**丢失守卫反位(`Pg@not`,位 19)是完全静默的缺陷类**,已两次仅靠真卡检出(先 `SHF`/`LOP32I`,后 `MOV`/`FADD`/`FRND`),主机检查从未抓到;⑥PyTorch `vectorized_elementwise_kernel` 嵌套 `BSSY`/`BREAK`/`BSYNC` 惯用法与 `plan_barriers61` LIFO 不变式。
- **未验证项与既有潜伏缺陷**:8 个被拒 PyTorch op 从未执行;Qwen-Image-2.1 未经纯 `vf-sass` 端到端运行;`gelu`/`expm1` 仅与 CPU 比对;matmul 走 cuBLAS;`cubin-129 mathk` 对默认精度原生为 1856/2000。核实 `crates/vf-sass/src/translate/pascal.rs:347-363` 的 `lower_wide_shift`/`lower_wide_shift_into` 在 `861a628` **仍先发 `SHL lo_dest, ra, k` 再发 `SHR hi_dest, ra, 32-k`**(`dest==ra` 时 `i>=2^29` 高字错,现有单测含 `block_sum` 0x70 断言该顺序),本轮未动、留待后续修复。
- **下一轮坐标(按拒绝数与风险排序)**:①全量 `sm_61` 降低路径的**守卫反位机械审计** + 性质测试;②高计数局部项:`iadd3_noimm__RRR_RRR`(591/1135)、`isetp__RCR_RCR`(193/644)、`hadd2__RR`(186/297)、三输入谓词 `LOP3`(`silu` + Qwen 6 热点)、`f2f_f32_downconvert__RRR_RRR`(`cast_f32_f16`)及 Qwen 热点单指令(`fmnmx__RIR_RIR` 8、`iabs__RCR_C` 3);③结构项:进位谓词对 Maxwell 单 CC 标志(Top-10 合计 724/1291,全桶合计 **764 PyTorch / 1468 Qwen-Image**,另加 `lea_hi_noimm_sx32_x__RCR_RCR` 74/130)、uniform 寄存器家(`umov__UI` 772、`uprmt` 84/139、`s2ur_` 61)、带寄存器符号源的 `LEA.HI`(161/162,`softmax`)、`ERRBAR` 在 `sm_61` 的语义(`rmsnorm`/`sum`/`amax`),以及修复 `lower_wide_shift` 潜伏顺序缺陷。

### 2026-12-03:`lift -> pascal` 合流与默认 SASS 优先 + 逐 kernel PTX 回落里程碑(`533b6f8`..`fef566f`)

详见 [DECISIONS-413](../reference/DECISIONS-413.md) "合并 `lift` 与 `sm_61` 默认混合路由轮(`533b6f8`..`fef566f`,已合入 `pascal`)"。

- **分支合并与基线统一(`533b6f8` + `50623aa`)**:将 `lift`(`0dbd4c3`)并入 `pascal`,保留 `lift` 侧全部成果(包括 `f0eace6`/`0395b1c` 默认开启的 Pascal BF16→FP32 SGEMM 路径、`11adec0` 的 `VF_CAPTURE_SM61` 开发期采集开关与分析脚本、`vf-lift` 惰性逐 kernel 提升路径);`50623aa` 修复 `sm_61` 下 `VF_TRANSLATE=sass` 路由并在 `difftab61`/`sm61_oracle.py` 中显式透传 `VF_TRANSLATE=sass`。
- **前置 `vf-sass` 两批加固与机械审计(在成为默认前落地 `pascal`)**:
  - **第一批(`0c821cc` 合并 `sass/hygiene` + `017c655`)**:`378284b` 在 `sm_61` 整图与逐函数入口显式拒绝 `sm_80` 机器码;`332587e` 让 `lower_wide_shift_into` 默认先发 `SHR` 再发 `SHL`,修复 `lo_dest == ra` 别名覆写源寄存器;`21c3a3c` 对全部 208 条 `SM61_RULES` 与手写降级做机械谓词取反(`Pg@not`)审计并修复 7 处(常驻单测 `guard_inversion_audit_every_sm61_rule` 等);`3eb5ebc` 将拒绝函数桩改为 Maxwell `BPT.TRAP 0x1` + 自跳 `BRA`(响停而非静默 `EXIT`);`16cba9f` + `017c655` 新增真机套件 `tests/gpu/pascal_sass_hygiene.sh`,并让 `pascal_g1.sh` 保留 `VF_TRANSLATE`。
  - **第二批(`e26d0c4`,由 Qwen-Image-2.1 门禁发现并触发全表审计)**:
    - 修复 `LDC` 丢位宽(支持 `U8`/`S8`/`U16`/`S16`/`32`/`64`、`LDC.64` 偶寄存器对齐、拒绝 `.IS`/`.IL`)与 bank-0 参数区 `-0x20` 重定位(`conv 10`,未锚定/动态索引 `< 0x160` 明确拒绝),修复 `CatArrayBatchedCopy_vectorized`(`torch.cat` 报 `700`)与 `FillFunctor<bool>`(静默返回 `0` 而非 `64`);
    - 真机 `compute-sanitizer --tool memcheck` 抓出 GP104 冷常量缓存下 `LDC` 后的 WAR 竞态,在 `prepare61` 中加入通用读计分板(`read_board`)与 WAW 跟踪(同时覆盖 `STG` 循环回跳);
    - 修复 `I2F`/`F2I`/`F2F`/`I2I`/`FRND` 符号位、位宽与舍入(`conv 11`/`12`,64 位偶寄存器检查,拒绝 BF16/`F16.F64` 等未编码形式),使 `cast_f32_f16` 在纯 `vf-sass` 下逐比特通过;
    - 全量机械审计 `SM61_RULES`(收紧 `reference/generate_pascal.py`、`AUTO_DROP` 与 `pair_alias`)及手写降级,提前修掉 Qwen `BitwiseAndFunctor<bool>` 的 `ISETP` 丢 `Pp@not` 等多处静默丢位问题,新增常驻机械审计单测 `bank0_constant_rebase_audit_every_sm61_rule` 与 `dropped_qualifier_audit_every_sm61_rule`(全部 fail-first 验证);
    - 同步扩展 `tests/gpu/pascal_sass_hygiene.sh` Item 5;Qwen 全部捕获 cubin 的 `vf-sass` 可译函数数由 `1269` 增至 `1391`(`+122`,共 `7254` 函数)。
- **逐 kernel SASS 优先 + PTX 回落混合路由与开发验证工具(`adf10a9`..`fef566f`,Shape B)**:
  - `adf10a9`(Stage A):修复 `lazy.rs` 硬编码 `.target sm_70`、`hooks.rs` 链接器 PTX 类型、`fit.rs` `sm_61` 重试路由;`vf-lift` 拒绝含 `.text.*` 重定位的 kernel(普查 10,779 个真实 kernel 为 0 重定位,零覆盖代价)。
  - `10a0530`(Stage B1):引入 `vf_lift::lift_selected`、`Translate::Lift`(`VF_TRANSLATE=lift`)、`FallbackUnit`、`Outcome::Hybrid`、`Policy::single_image`;`VF_SAFE=1` 在 `sm_61` 自动切纯 `lift` 并关闭默认开启的 `VF_BF16_FP32_GEMM`。
  - `a2bd3a9`(Stage B2):新增 `crates/vf-proxy/src/hybrid.rs` 并接入全部模块/库/加载/枚举/启动/卸载钩子;SASS 翻译 cubin 为主句柄,SASS 拒绝但 `vf-lift` 可提升的 kernel 在查找时路由至惰性编译 PTX,两侧均拒返回 `218` 并同时列出两侧拒绝原因;处理设备全局变量(`uses_device_global`)与 `const3` 互斥,绝不静默产生双份全局状态。
  - `e2077a6`(Stage B3):磁盘缓存升级 `FORMAT_VERSION` `9 -> 10`(`.h`/`.l` 条目),更新 `scripts/vf`(`vf doctor` 报告 `sm_61` 混合路线与 `VF_SAFE=1` 行为)、`INSTALL.md` 与 `tests/launcher/launcher.sh`。
  - `e11bd02`(Stage D):修复 `cuKernelGetFunction` 路由计数别名;优化 `vf-lift/src/emit.rs` 全局符号扫描由 `O(|vars| * |body|)` 至单趟 `O(|body|)`(Qwen 冷态 `QwenImage21EncodingStage` 由 `528.4 s` 降至 `35.8 s`,提速 `14.8x`);新增 `tests/gpu/pascal_hybrid.sh` 并扩展 `tests/gpu/pascal_g1.sh` 三列对照(默认混合 / `sass` / `lift`,`cubin-129` `mathk` 对齐 `--prec-div=false --prec-sqrt=false`)。
  - `642f5f2`(Stage C.1):开发期二分开关 `VF_SASS_LIMIT=N`(按确定性 1-based 序号放行前 `N` 个 SASS 可译 kernel、其余回落 `lift`,自动绕过磁盘缓存防污染,代码内不含任何 kernel 名)。
  - `35a01ab` + `fef566f`(Stage C.2):开发期代理内逐 kernel 比特对照器 `VF_VERIFY_SASS=1|fail`(显存快照重放 SASS 与 lifted PTX 双份并逐比特比对、恢复现场不干扰主程序、对图捕获/不可 lift 指令如实 skip),附永久真机套件 `tests/gpu/pascal_verify_sass.sh`(8 项,含确定性负对照与 `fail` 模式返回 `218`)。在修前树上已实测自动抓出 `FillFunctor<bool>` 静默错算,在修后树上复验 `FillFunctor<bool>` + `BitwiseAndFunctor<bool>`(9 次)与 `torch.cat`(1 次)全部 `10/10 verified (0 mismatches)`。
- **最终合流门禁实测(`pascal` @ `fef566f`,GTX 1070 / 驱动 `580.196.11`,设备 `GPU-3572ae98-8405-97a3-8f42-df9b9dcd44e3`)**:
  - **主机套件(8/8 PASS)**:`scripts/build.sh` + `scripts/build-bf16-kernels.sh --check` + 22 个 forwarder + `libvf_cublas_bf16.so`、`cargo fmt`、`cargo clippy`、`cargo test --workspace`(**858 passed, 0 failed, 1 ignored**)、`tests/sass/compare.sh`(20/20)、`difftab61 --selftest`、`tests/launcher/launcher.sh`(129/129)、`analyze_sm61_capture.py --self-test`、`tests/forward/bf16.sh`。
  - **GPU 回归套件(5/5 PASS)**:`pascal_g1.sh`(默认混合 / `sass` / `lift` 全部通过)、`pascal_sass_hygiene.sh`(Items 2–5)、`pascal_hybrid.sh`(26/26)、`pascal_verify_sass.sh`(8/8)、`pascal_bf16_gemm.sh`(默认开启与 `VF_SAFE=1` 关闭均通过)。
  - **PyTorch 2.14.1+cu130 16 op 双进程逐比特对照**:
    - 默认混合:**16/16 PASS**,与 `VF_TRANSLATE=lift` **16/16 逐比特完全一致(`DIFF_N=0, ULP=0`)**(`add_f32`/`mul_f32`/`gelu`/`relu`/`cast_f32_f16`/`cast_f32_bf16` 走 SASS,`rmsnorm` 混合 4 SASS + 1 lift,其余 6 算子回落 lift,3 个 matmul 走 cuBLAS/fp32);
    - 纯 `VF_TRANSLATE=sass`:**9 PASS / 7 REFUSED / 0 错值 / 0 故障**(较前一轮 8/16 提升 1 项:`cast_f32_f16` 已走 SASS 逐比特通过)。
  - **Qwen-Image-2.1(4 步,seed 42,512×512)**:
    - 默认混合(冷):总计 `165.61 s`(Encoding `40.54 s`、Denoising `29.45 s` / 均 `6.75 s/step`、Decoding `38.08 s`);
    - 默认混合(热):总计 `98.83 s`(Encoding `2.44 s`、Denoising `17.24 s` / 均 `3.71 s/step`,第 2–4 步 `3.58/3.53/3.50 s/step`、Decoding `24.80 s`);
    - 同构建 `VF_TRANSLATE=lift`(热):总计 `98.53 s`(Encoding `1.68 s`、Denoising `17.03 s` / 均 `3.64 s/step`,第 2–4 步 `3.47/3.48/3.47 s/step`、Decoding `24.68 s`);
    - 路由实测:**47 个 kernel 走 `vf-sass` 直译(5,272 次启动,占全部 9,446 次启动的 55.8%)+ 59 个 kernel 回落 `vf-lift`(4,174 次启动)+ 198 拒绝**;
    - 图像一致率:混合冷/热、`lift` 冷/热、既有基线 PNG **全部逐字节一致**(`433,113 B`,SHA-256 `0bf83b54b84854aba2588d45fbc2c4c9e5fdadc541bed741296b05a58610f28d`)。
  - **混合路由下 `VF_CAPTURE_SM61` 冒烟验证**:在 `rmsnorm`(4 SASS + 1 lift)上仅采集回落的 1 个 `reduce_kernel`(`lifted_ptx=1, sm61_cubins=1, valid_sm61=1, nvdisasm 1/1 OK`),与 `VF_VERIFY_SASS`/`VF_SASS_LIMIT` 组成持续反哺 `vf-sass` 的闭环。
- **已知边界(如实记录)**:
  - `G3`(全纯 SASS 无回落)尚未关闭:Qwen 仍有 59 个热点 kernel 与 PyTorch 16 op 中的 7 个算子暂由 `vf-lift` 承接(主要缺口仍为三输入谓词 `lop3_lut`、进位谓词对 Maxwell 单 CC、`ERRBAR`、带寄存器符号扩展源的 `LEA` 等);
  - `uiadd3`/`uiadd3_x`/`umov` 在 `@[!]UPn` 下的修复当前仅覆盖单测(因 `vf-sass` 尚未降级 uniform 谓词产生指令);
  - 本机非特权环境无法读 `dmesg`/`journalctl -k` 检查 Xid。

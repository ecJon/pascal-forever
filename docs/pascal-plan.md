# Pascal 开发计划:让 GTX 1070 用上 CUDA 13

状态:活跃开发计划(分支 `pascal`,初始基线 commit 6bd4038,当前已推进至 `861a628`)。
方法与拒绝原则同 [AGENTS.md](../AGENTS.md):**宁可拒绝,不可猜**;每个修复带一个能失败的测试;
不在真卡上比对过参照的,不说"能用"。

## 1. 目标与验收标准

让一个未修改的 CUDA 13 程序经 `vf` 前缀在 GTX 1070(sm_61,GP104)上运行,**结果与参照一致**。

分层验收(gate,逐级收窄):

| Gate | 内容 | 判定 | 当前状态(`861a628`) |
|---|---|---|---|
| G0 | 构建与测试绿 | `scripts/build.sh` + `cargo test --workspace` 全绿(无 GPU 也可) | **通过**(`cargo test --workspace` 746 通过 / 0 失败 / 1 忽略,`vf-sass` 257;fmt/clippy `-D warnings` 清零;`compare.sh` 20/20;`difftab61 --selftest` PASS) |
| G1 | 端到端最小路径 | 一条含基本算术/内存/共享内存的 CUDA 13 kernel 经 vf 翻译,在 1070 上给出与原生 CUDA 12 build 逐位一致的结果 | **通过(PASS G1)**:`tests/gpu/pascal_g1.sh` 在 GTX 1070(驱动 580.196.11)上 `cubin-135` **7/7 IDENTICAL**、`ptx-135` 7/7、`ptx-129` 7/7;`cubin-129` 5/6(`mathk` 对默认精度原生构建 1856/2000,144 处为已知 `MUFU.SQRT` −1 ULP) |
| G2 | 推理负载 | llama.cpp CUDA 13 build(或同等的 fp16 GEMM 负载)在 1070 上出 token,greedy 序列与 CPU 参照一致 | **PTX 路线已达成(严格口径 + 意图口径,早于本轮,见 [DECISIONS-413](../reference/DECISIONS-413.md) "G2 判定")**:严格口径(`compute_61`-PTX 经 vf 与 CPU 参照逐字节一致,Q8_0 双 prompt)与意图口径(CUDA 13.5 `compute_75` PTX 构建在 1070 出 token,210 t/s)均已定案;SASS 路线尚未跑过 G2 负载;追踪项(Q4_K_M prefill 6.3 t/s)仍开放 |
| G3 | 完整验收 | CUDA 13 PyTorch 轮子的常用 op 集合 + 一个推理引擎,与参照逐项比对一致;`vf doctor` 在 1070 上每行真实 | **未闭环(open)**:PyTorch 2.14.1+cu130 纯 `vf-sass` 16 op 为 8 PASS(5 个走 `vf-sass`,4 个与 CPU 逐位一致、`gelu` 在容差内;3 个 matmul 走转发 cuBLAS 12.9)/ 8 REFUSED / 0 错值 / 0 故障;Qwen-Image-2.1 仅静态覆盖率(1269/7548 函数,47/93 热点),未端到端跑纯 `vf-sass`;`vf doctor` 在 1070 上 exit 0 |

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


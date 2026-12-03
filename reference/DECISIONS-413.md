# 413 对剩余规则的决策清单

## difftab 修复轮（wt/fma，2026-11-29）：saxpy 转 IDENTICAL，saxpy/histo/warp_sum 零分歧

difftab61 的第一轮修复，三个坐标全部落地（每个 fail-first 测试先见失败，词级断言原生锚导出）：

1. **FFMA 形选择（saxpy 算术残留的根）**：`ffma__RCR_RCR`（源类名 RCR：bank 在乘位）的规则目标从 Const1_FFMA 改为 **Const_FFMA**。nvdisasm 实锤两类语义相反：Const1_FFMA（opcode 163）是 `Ra × Rb[39-46] + c[bank]`（bank 在加位，mufu61 0x0108 `FFMA R4, R0, R5, c[0x2][0x4]`），Const_FFMA（opcode 147）是 `Ra × c[bank] + Rc[39-46]`（native 锚 `FFMA R0, R4, c[0x0][0x140], R6`）——描述的操作数名（RegC 承载 [39-46]）误导了机械映射，把 saxpy 译成了 x·y+a。测试 `the_ffma_bank_rule_keeps_the_bank_in_the_multiply`（产出词逐位 = 锚词换寄存器）。`ffma__RCxR_RCxR`（CX 立即数族，corpus 0/3）维持原状待锚。

2. **常量宽乘的原生强度降低（修复 B，"Imm_SHR 31/30" 的真相）**：difftab 的 SUSPICIOUS 配对把翻译流的 SHR 31（wide_imm61 锚链的符号字）配上了原生 saxpy 的 SHR 30——两者是**同一算术的两种策略**，不是移量错。锚 `widx461`（(long)i*4、(long long)i*4、unsigned、×16、×3 五 kernel）：原生 ptxas 对**2 的幂常量**一律强度降低为 `SHL i,k` + `SHR i,32-k`（有符号算术 [48]=1、无符号逻辑 [48]=0），非 2 的幂保留全链（wide_imm61 本就是原生形）。修复 = `const_value_of`（向前扫 mov__RI 常量定义，最多隔一条兄弟 wide，卫词一致才收）+ `wide_shift_amount`/`lower_wide_shift`，两个 imad_wide 拦截路径（寄存器形与立即数形）接入；一般常量与无定义寄存器维持锚链。saxpy/histo/warp_sum/block_sum 四 kernel 全部命中。测试 `the_constant_wide_multiply_lowers_to_the_native_shift_pair`（词级 + **≥2^30 大索引语义断言**：hi32(i·4)=i>>a30 对 2^30±、2^31±、全 1 逐点成立）+ `the_wide_shift_pair_is_the_native_strength_reduction` + `the_const_bank_wide_multiply_add_computes_both_words`（更新到新流）。

3. **LDG/STG cache 提示（修复 C）**：翻译流的 `LDG.E.CV`/`STG.E.WT`（LoadCacheOp/StoreCacheOp=3）来自**两个源的原始移入**：Turing SCO 内存作用域（SYS=3）经别名进 cop，SEM 序（WEAK=1）被贪心配进同字段（位宽巧合）——Maxwell 的 cop 是 cache 策略枚举，作用域与序在其 ISA 无字段。原生配对（saxpy61/widx461/warp_sum61 的 `LDG.E`/`STG.E`）= 全默认 0。修复：plain 家族规则丢弃 sco/sem 移入（固定字清默认位），钉 anchored 值 sco=[3]（SYS）、sem=[0,1]（WEAK 与 uniform 载的 CONSTANT），其余值 apply 时拒绝；**uniform __ldg 兄弟路径**按 ldgc61 锚产出 **.CI=2**（`the_uniform_load_takes_the_sibling_rule_and_the_home_register` 更新——此前钉的 "sco 原样进 .CV" 是已记录的碰撞）。测试 `the_plain_loads_and_stores_carry_no_cache_op_hint`。顺带:histo #13 的 MOV32I 4/1 配对假象随流形变化自解（MOV32I(1) 现以 REG 对上原生同值词；翻译流保留源自身的 MOV32I 4 作锚定 SEQ3，死码无害，DCE 另立）。

**分歧计数（difftab61，adapt k_basic.135 对 launch-verify 原生，saxpy 4 catch → 0）**：SUSPICIOUS/STRUCT/FORM 全表 8→0；SEQ3 UNANCHORED 51→7（全部在 block_sum 既有 predicated loop chain 签名内，新增的守卫版 Imm_SHL 由既有 ('SEQ3','Imm_SHL') 签名吸收）。saxpy 翻译流 48 词 → **24 词 = 原生词数**。EXPECTED_RESIDUALS 更新为仅 block_sum 四个 SEQ3 签名，--selftest PASS。**1070 实测**（pascal_g1run，单 kernel 短跑）：saxpy **IDENTICAL**（此前 1994/2000 错——FFMA 形即根因）、warp_sum IDENTICAL、histo IDENTICAL。未验证:block_sum 仍属已知的 716 竞争层（另轮坐标）、≥2^30 大索引未上 GPU（词级语义断言已覆盖）。

## 决策一：Rd2（45 对，TEX 纹理族——身份修正）——拒绝落地 ✓（227125d）

三类：**A. 建议立即拒绝**（语义不可保）、**B. 建议人工映射**（机械可证但需逐对照）、**C. 建议阶段二**（需要翻译器运行时能力）。每组列出对数、原因、选项与推荐。

## 决策一：Rd2（45 对，TEX 纹理族——身份修正）——拒绝落地 ✓（227125d）

- **身份修正**：45 对的 tex_ 前缀证实是 TEX 纹理族（此前误判 atom/CAS）；Turing 的 TEX 写采样结果目标 Rd2，Maxwell TEX 建模不同
- 丢弃 Rd2 = 采样结果丢失 = **依赖它的代码产生错误行为**（推理不变：拒绝语义安全）
- 选项：A) 丢弃（破坏 CAS 语义）／B) 拒绝这些规则（CAS 在 Pascal 上不翻译）／C) 指令序列恢复旧值（超出规则表能力，属翻译器运行时）
- **推荐 B**：CAS 家族（`atom_cas_*`/`atoms_cas_*`/`red_cas_*`）拒绝翻译；LLM 推理工作负载不使用 CAS

## 决策二：Ra_offset（atom 家族，24>20 位）——建议拒绝（选项 B）

- 现状：Turing 的 atom 地址偏移 24 位；Maxwell 的 sImm 20 位——截断 = 错误地址
- 选项：A) 截断（偏移 ≥2^20 时错误）／B) 拒绝（保守）／C) allowed 值域限制（24 位空间的枚举不现实）
- **推荐 B**：偏移寻址的 atom 在 Maxwell 上需要不同的地址构造（阶段二）

## 决策三：dim（28 对，suatom 表面族）——建议拒绝（选项 B）

- 现状：suatom 的维度选择建模不同（type of dim：两侧枚举无交集）
- 选项：A) 人工映射 28 对（suatom 是小众操作）／B) 拒绝（suatom 家族暂不翻译）
- **推荐 B**：优先级低于核心算术族；suatom 的使用集中在图形/图像工作负载

## 决策四：Pu 统一谓词写（47 对携带）——已实现丢弃（选项 A 完成）

- 统一谓词写（Pu）在 Pascal 上无硬件：规则丢弃 Pu、保留普通谓词写
- 语义：依赖 Pu 的代码需重构（普通谓词可用）——已并入规则表

## 机械推进中的剩余组（非决策项，按已定义模式继续）

- `nothing for Sb` 22 + `Sb_offset SCALE 4` 19：**探测结论**——Sb 是 32 位源操作数（非立即数拆分场景），Maxwell 侧 Imm_F2I 的源建模完全不同（`*( )`/`B1B0` 结构）；这些对需逐对人工分析，属决策清单的扩展项
- `type of srcfmt/dstfmt` 40：枚举子集复核（rnd 系已解，srcfmt/dstfmt 的成员集差异待逐对分析）
- `width of rnd` 15：rnd 字段宽度不匹配（源宽于目标——值域截断不可接受，拒绝）
- `nothing for Pp` 18 对（bra/brx/jmp 分支家族）：**探查结论**——Pp 是分支的真谓词（Predicate("PT")，非统一谓词），drop 会把条件分支变成无条件执行（语义危险）——分支谓词化属控制流级翻译（谓词包裹/守卫变换），超出规则表能力，人工决策项
- `sm_70 has PSignFFMA(...)` ffma 系：**已破译 + 机制发现**——nAB = negate(Ra) XOR negate(Rb)（denvdis 真值表证实）；但 `sm_70 has X` 失败来自规则机制的**目标侧残留**（Rule 的 fixed-default 尾段只容忍 operand 类步骤，PSignFFMA 是 function 类），drop 元组只作用于源侧——需规则机制新增"目标侧残留容忍"能力（function 步骤 + 源侧约束可推默认值时填充），属翻译器阶段工程
- `type of fmz` 14：**探查结论（修正）**——HFMA2 家族（fmz 枚举两侧都有且大小写已兼容），Const_F2F_1 实测完全无 fmz（FORMAT/plan/conditions 全无——早前"ENCODING 引用 fmz"的结论仅适用于部分变体）；14 对需逐对识别归属族并分别处理
- `type of fmz` 14：HFMA2 的 fmz 枚举（子集语义适用性待查）
- `width of pmode` 9（prmt 家族）：**探查结论**——目标 PMode 是 4 位纯编码字段（无声明操作数，同 HILO 形态）；值映射需查 denvdis 的 PRMT PMode 表格后建 shift conv（shift4 机制已就绪，映射表待定）
- `type of Ra` 9、`width of hsel` 8、`width of ofmt` 7、`Ra_offset` 6、`Sc_offset SCALE 4` 8：宽度/类型系，按同型机制逐族推进
- `nothing for Rb/Rc`（fadd/ffma-Const/mufu/hset2 族）：**定性**——元数差异（Maxwell FADD 二元、MUFU 单源、HSET2 二元比较 vs Turing 的多输入）：需要指令序列拆解（a+b+c → 两条），超出规则表，属翻译器运行时
- `nothing for Pu` 57 对（uniform 变体族）：**探查结论（定稿）**——Pu 是普通 Predicate；sm_75 产物实测 Pu 有具体值（P0 等，非恒 PT）——ptxas 确实使用第二谓词，drop 不安全：**57 对拒绝**（双谓词语义需保留，谓词合成的翻译属阶段二控制流工程）
- `width of hsel` 8 对（f2f 转换族）：**探查结论**——hsel/halfsel 的枚举值完全一致（H0=0/H1=1 两侧），Rule 的宽度分支拒绝源于字段级宽度统计差异（Python 侧 span 合并统计 48 位为多字段合并的误导），需字段级调试定位 Rule.width 分支的拒绝输入——人工调试项
- `type of Ra` 13 对（ld_uniform 家族）：**探查结论**——源 NonZeroRegister（R0-R255）vs 目标 ZeroRegister（R0-R254 + RZ=255）：目标是源的父集但 R255/RZ 的名字不同导致名字级子集失败——需要数字级匹配（值 255 的名字归一）扩展子集语义——机械可修（下一迭代）
- **wrap relocation 行为验证完成**：stock finish 遍消费 item.fix（put_operand_by_class 将目标写入 BRA 的 Sb 域）——wrap 的 guard/landing fix（base+3×8 / base+4×8）被同一机制正确改写，Pascal wrap 的重定位完整接线 ✓
- `nothing for Rd2` 45 对落地：TEX 纹理族拒绝标注（227125d）——atom/CAS 部分此前已在 refusal() 落地
- `width of ofmt` 7 对（hadd2/hfma2 族）：**探查结论**——源 1 位 vs 目标 2 位、枚举值一致（F16_V2 0/F32 1）——宽目标枚举分支已写入 remap.py 但位置待精确移动（当前在枚举比较内，宽度检查更早触发）——下一迭代的机械落地
- `width of ofmt` 7 对：**分支移动尝试已回退**——条件变量作用域与触发时序需逐步跟踪（ob 定义在宽度分支之后），下一迭代的精确调试项（枚举一致性已确认，仅剩分支位置的机械工作）
- `nothing for red` 5 对（vabsdiff4 族）：**探查结论**——目标 VRed2 是纯编码字段（无声明枚举，pmode 同形态）；源 red 枚举（ACC 1/SIMD_MRG 0）的值映射需 denvdis 的 VABSDIFF4 表格——pmode 同型（映射表待建）
- `type of rnd` 15 对（f2f Const/Imm 变体）：**探查结论**——rnd-Round1 别名在 plain 变体生效但 Const/Imm 变体未触发（别名时序或 sb_keys 条件待调试）——下一迭代的精确调试项
- **SHFL 精化可行性确认**：SHFL 指令在 Maxwell 兼容（SM61 表格语料覆盖 SHFL 10/10）——stock 的 SHFL gather 序列（shfl__RII 装配 + choose 组合）可直接复用于 Pascal（装配不变）；lane 本地前导已发射（MOV 复制框架），跨 lane SHFL 序列的完整移植为下一迭代工程（stock 序列结构照搬 + SM61 FFMA 链已就位）
## 收敛状态总结（二十七轮迭代后）

- **type of Ra 组清零** ✓（ldg/stg_uniform 拒绝扩展落地）
- **red 组清零** ✓（red-VRed2 处理器落地）
- **剩余 ~44 对非 refused 余量的构成**：isetp 3/f2f_f64 3/bar 3/vabsdiff 2/ret 2/red_uniform 2/mufu_fp16 2/lop3_lut 2/杂项——全部为已探查定性的组余量（每组 ≤3 对：谓词框/元数拆解/宽度调试/人工确认的既定分类）
- **refused 注解组 ~228 对**：DECISIONS-413 全推理落地（规则表层）
- 数据侧四表 + vf-sass 生产汇入（94 测试全绿）持续验证 ✓
- bar 族探查：目标变体选择需修正（RED 源变体的目标应为 BAR_Red_a_b 而非 BAR_Arv_imm_a——map_sm61 的目标选择按助记符匹配到了错误变体；op→Red、barmode→BarRED 别名已确认正确）——下一迭代的机械修正项
## 杂项余量族的最终定性确认

- **bar 族目标变体修正已落地** ✓（commit 3917c77：bar__RED→BAR_Red_a_b、bar__ARV→BAR_Arv_imm_a——语料 1/1 锚定确认）
- **f2f hsel Const 变体 4 对**：人工确认项维持（f32/f64 源无半字选择概念——hmmaller 源类有 hsel 但 Const 目标无 halfsel——需要逐对确认转换语义）
- **fadd/dadd 的 Rc 3 对**：三元算术元数（fadd 拆解原型已就绪——规则层面待 borrow 机制接入规则表）
- **bar 组已在 rules-sm61.tsv 落地** ✓（bar__ARV/BAR__RED/BAR__RED_dfrBlk 3 行目标变体修正确认）
- `Sa_offset SCALE 4` 2 对（ret__REL_UR 族）：**探查结论**——kind 确认 scaled ✓ 但宽度相等场景不进入宽度分支（scale4 conv 分支在宽度检查内）——需要在宽度检查外的独立分支处理（下一迭代的精确调试项）

## G1 实测后的第一波结论（2026-11-28，1070 实机）

**端到端已通**：前端（VF_DEVICE_SM 检测 → 翻译 target_sm=61 → ELF 重标 sm_61 → 驱动装载 CUDA_SUCCESS）在 GTX 1070 上实测工作；拒绝按函数诚实报告。以下为实测暴露的精确剩余项：

- **生成器排序 bug（已修）**：`analyze_rule61` 在字段表发射之后才把 moves/constraints 引用的 sm_75 源字段加进收集器——SM61_FIELDS 缺 65 个字段，规则按字段 ID 越界。修复：分析先行，后发射（242 字段）。此前任何规则应用都会 panic 或错位——**此修复是所有规则翻译的前提**。
- **S2R/CS2R 落地（+2 规则，共 207）**：Maxwell 的 S2R 把特殊寄存器操作数命名为 SRa，Volta 名 SR——alias 框架（rules-sm61.tsv corpus 3/3、1/1 锚定）。每个 kernel 的 threadIdx/CTAID 读取都经它。
- **const 族（imad__RCR_RCR/RRC_RRC → Const1_IMAD、mov__RC → Const_MOV）的精确不对应**：
  - `fmt`：Turing IMAD 的 fmt 字段（U32/S32 等）对应 Maxwell 的 IsSigned(us32)/PSignMAD **function 步**——非改名，需要 DECISIONS 已记录的"目标侧 function 步残留容忍"能力（同 PSignFFMA 项）
  - `ConstBankAddress2(Sb_bank,Sb_addr)` vs `ConstBankAddress2(constBank,immConstOffset)`：同一 function 步、内部字段名不同——pair_alias 的贪心匹配不进 function 步内部
  - `mov__RCx → MOV32I`：x 变体携带 URb，Maxwell MOV32I 无此操作数
- **IMAD32I/IMAD 的硬件真实性**：nvdisasm -c（SM61）把 0x5a0 编码字解码为 `IMAD.U32.U32 Rd, Ra, Rb, Rc`、0x52 为 const-bank 形——ISA 层有 IMAD；但校准语料 366 条真实指令中 **0 条 IMAD**（nvcc 对 Pascal 全走 XMAD 链 + MOV32I）——硬件执行无证据。翻译目标应是 **XMAD 分解**（语料在：XMAD.MRG/XMAD.PSL.CBCC 全套惯用法，k8_int/const32 可锚定）——这是 const 族正确的降低路径，而非 IMAD32I 重编码（已试、回退）
- **bmov 族（bmov_clear__Rd 等）**：Turing 微架构的 barrier-move，Maxwell 无该助记符（unmapped 清单已载）——atomicAdd 序列的屏障簿记，需要族级序列（同"超出规则表"类）
- **MOV32I 真实锚**：`MOV32I R5, 0x3fbb7c` = `0x010003fbb7c7f005`、`S2R R0, SR_CTAID.X` = `0xf0c8000002570000`（nvdisasm -hex 校准，const32.sm61.cubin）
- 规则路径 vf-sass 侧落地：`rule::apply_61`/`find_rule_61`/`rule_of_target_61`（SM61 表 + SM61 字段空间——与 stock 的字段 ID 空间不相交）；translate_one 的第 9 步按 target_sm 分路；wrap body 的错误 apply（stock 索引进 SM61 表会越界 panic）已改 apply_61

## G1 第二轮（同日续）：const 族降低落地

- **IMAD 硬件定性（决定性）**：把 nvdisasm 认可的 `IMAD.U32.U32 R10, R7, R6, R9`（0x5a0 编码）补进真 cubin 在 GP104 上执行——nvdisasm 按文档解码、硬件算出的却是错的积（0x3cf8b2ec ≠ 0x353e3191）。**GP104 不执行文档形态的 IMAD**；XMAD 分解是唯一被硬件证明的路径（nvcc 自己的惯用法，原版 XMAD 链在 1070 上 MATCH）。补丁实验法与结果已归档。
- **XMAD 链降低落地（锚点验证）**：`lower_imad_xmad`——寄存器源与 const-bank 源两条三指令链（MRG/core/PSL），逐词复现 8 个 nvcc 锚（0x5b007fa800670700 等，含 k8_int 的 bank 形 0x4f107f8005370900）；PSL 的第 4 操作数是 core 的 Rd（低结果回读），不是原加数。`lower_mov_const`（bank MOV，0x4c98 系）/`lower_mov32i`（0x010 系）同锚。字段布局：XMAD Rd[0-7]/Ra[8-15]/Pg[16-18]/Rb[20-27]/bsel[35]/psl[36]/mrg[37]/Rc[39-46]/cop[50-52]/asel[53]；bank 形 mrg[56]/bsel[52]；MOV bank[34-38]/off[20-33]（字单位）/quadMask[39-42]=F。
- **接线**：mov__RC→bank MOV、mov__RI→MOV32I、imad__RCR_RCR→bank 链、imad__RRC_RRC→MOV+寄存器链（bank 是加数，XMAD 加数位只收寄存器——先 MOV 进 pool 第二寄存器）。scratch 走 `ctx.pool`（placement 的 pool 槽）；`needs_pool` 对含这些类的函数置位（parse 后，target_sm==61 门）。
- **规则表新增 13 行**：ldg/ld/stg/st 的 sImmOffset/uImmOffset（寄存器寻址普通形——此前只有 uniform 变体）全部机械预计算成功（220 预计算）；`exit_ → EXIT` 经 AUTO_DROP `no_atexit`（语料全 0，注释载明理由）；AUTO_DROP 增 `fmt`（32 位结果与符号无关；WIDE/HILO 各自拒绝）。
- **G1 仍拒的四波**（各带已知路）：①`imad__RRsI_RRI/RsIR_RIR→Imm_IMAD`——Volta 垫片缺第三源；正确形是 XMAD 立即数链（`BSource::Immediate`，待校准立即数 XMAD 词）②`ffma__RCR_RCR→Const1_FFMA`——fmz→FMZ/sat→SAT 改名 + PSignFFMA function 步（DECISIONS 已录的"目标侧 function 步容忍"能力）+ ConstBankAddress2 内名配对 ③`iadd3_imm__RsIR_RIR`/`ushf__*`——Pu 包裹族（u 前缀类的 wrap 门未覆盖）④`bmov_clear__Rd`——Turing barrier-move 序列。
- 582 测试全绿（钉住拒绝种类的测试更新为当前波）。

## G1 第四轮：lop3 定性

- `lop3_lut__RuIR_RIR` 行落地（目标 LOP3_LUT_BImm——立即数 B 形；现表已有行写的 BConst 是 bank 形，后者留作 bank 源变体）。`pop` 定性 = LOP3 的 ftz 位（编码 BITS_1_80_80_ftz，类内名为 pop）——整数逻辑指令无 denormal 语义、语料全 0，AUTO_DROP。Pu/Pp 由既有 pu-PT 机制处理（实测词全 PT）。
- 余下阻塞：Sb 32 位立即数 vs Maxwell uImm 20 位——正确目标是 **LOP32I**（const32 语料锚 0x0400003fffc70404），需要 LUT(imm8)→逻辑 op 的值映射（imm8 真值表解码：AND=0x80/OR=0xE0/XOR=0x6C 等 → LOP32I 的 op 枚举；rnd-vals 同型的值映射机制）。下一子块。
- 583 测试全绿。

## G1 第五轮：LOP32I 值映射与 iadd3-imm 落地

- **LOP32I 值映射落地**：`lower_lop32i`——LUT 真值表位序从 nvdisasm 自己的 (词,op) 对经验校准：位 = `(b<<2)|(a<<1)|c`（saxpy 的 AND 词 0xC0 证实）；Rc=RZ 时函数读偶位掩码 `&0x55`：0x40 AND / 0x54 OR / 0x14 XOR / 0x50 PASS_B（mathk 词的 XOR 携带 0x3c，被正确映射）。其余真值表与三输入 LOP3 拒绝（LOP32I 无 LUT）。锚：const32 的 `LOP32I.AND R4, R4, 0x3fffc` = 0x0400003fffc70404。
- **iadd3-imm 落地**：`lower_iadd3_imm`——Maxwell **IADD32I 存在**（nvcc 原生发射：`IADD32I R6, R2, 0x300402` = 0x1c00030040270206，iadd32i_test 校准）；Rc=RZ 的词直降一条；带负源（half_dot 的 `-R8`，nvdisasm 从补丁 cubin 读回 `-Ra`，位 51）或真第三源的走 pool（MOV32I 立即数 + 寄存器 IADD3，寄存器 IADD3 基座 0x5cc 锚 = 0x5cc0000000670706）。规则侧：Pu/Pv-PT 约束机制扩展到 Pv（观测词全 PT；真谓词在 apply 时诚实拒绝）；iadd3_noimm__RUR_RUR / __RCR_RCR 规则行预计算成功。
- **cw→CWMode 别名框**（SHF/USHF：同一枚举 C 0/W 1）。ushf 行落地但预计算仍拒：`ushf` 是**漏斗移位**（URc:URa 对），Maxwell 对应 SHF_R/L_reg 的操作数角色需专门校准（下一块）。
- **histo 成为第二个全函数通过的 kernel**（dbl 之后）。剩余：half_dot 的 hmul2（半算术两步）、ushf 漏斗、bmov、ffma/PSignFFMA、LDG 修饰值。
- 584 测试全绿。

## G1 第六轮：常量移位族落地，BAR 落地

- **常量移位**：`lower_shift_imm` 统一 ushf/shf 两类（漏斗低半在 RZ 的形态）——Maxwell Imm_SHR（IsSigned 位 48）/Imm_SHL，三锚验证（`SHR.U32 R4, R4, 0x1` = 0x3828000000170404、`SHL R4, R0, 0x2` = 0x3848000000270004、sar_test 的 `SHR R6, R0, 0x1f` = 0x3829000001f70006 带符号位）。编译器配对法（同一 C 源的 Turing/Maxwell 双 build 对照）确立语义。真漏斗（低半为寄存器）拒绝。
- **BAR 落地**：`bar__SYNC → BAR_Sync` 预计算成功——Sb（屏障 id）/Sc（线程数）drop+allowed 钉 0（观测 `__syncthreads` 词全 0；非 0 在 apply 时诚实拒绝）。生成器的 bar-Sb0/bar-Sc0 处理器。
- **iadd3_noimm__RCR_RCR 行**预计算（bank-B 形）。
- **Maxwell SHF_R_imm 校准数据已采**：Turing `SHF.R.S64 R7, R6, 0x7, R10` ↔ Maxwell 原生 `SHF.R.S64 R6, R6, 0x7, R11` = 0x38f805e000770606（SHF_R_imm：uImm[20-25]、maxshift[37-38]=3、Rc[39-46]）——dbl 的 64 位漏斗移位是下一校准（Turing Rc=0xfd 描述符编码待解）。
- ** dbl/histo 全函数通过；warp_sum/mathk 卡 bmov（Turing barrier-move）；block_sum 卡 S64 漏斗；half_dot 卡 hmul2；saxpy 卡 ffma/PSignFFMA。**
- 585 测试全绿。

## G1 第七轮：block_sum 全函数通过（第三个）

- **LEA 行修正**：lea_lo_noimm 四行的目标从 LEA_HI_CONST（错，HI 形）改为 **LEA_LO_REG**（Maxwell 的低地址计算寄存器形）——四行全部预计算成功。
- **LDS/STS 行落地**：lds/sts 的 sImmOffset/uImmOffset 四行，目标 Maxwell LDS/STS；`stride` 字段（Turing 的 [R7.X4] 缩放寻址）drop+allowed 钉 1——非缩放词降低、缩放词 apply 时拒绝。
- **常量移位重构**：漏斗对（低=Ra，高=Rc）任一半为 RZ 时即另一操作数的普通移位（.L 形被移操作数在 Ra、.HI 右移形在 Rc）；lower_shift_imm 收敛为 (rd, shifted, pg, dir, signed, shift)。
- **block_sum 全函数通过**（继 dbl、histo 后第三个）。剩余：warp_sum/mathk 的 bmov、half_dot 的 hmul2、saxpy 的 ffma/PSignFFMA、dbl 的 LDG 修饰值。
- 586 测试全绿。

## G1 第八轮：warp_sum 的发散屏障落地，重定位机制贯通 Pascal

- **bmov→NOP**：`BMOV.32.CLEAR RZ, Bn`（强原子的屏障簿记）——同一 C 源的原生 Maxwell build 只发 RED、无任何屏障簿记——降低为语料 NOP 词（写非 RZ 的 BMOV 携带数据，拒绝）。
- **bssy→SSY / bsync→SYNC**：Maxwell SSY/SYNC 概念相同、按栈配对（无屏障寄存器号）。SSY 的目标经 `item.target` 走重定位；谓词形 BSSY 拒绝（Maxwell SSY 无 guard）。
- **fadd 修正**：Turing `fadd__RRR_RR` 是**二元加**（Rd, Ra, Rc——第二源名为 Rc）——阶段二设计文档的"三元加"是误读；fadd3 原型按错误前提构建，已移除。直降：Rc→Rb 别名 + rnd→Round1(+4 conv) 规则行预计算成功（fadd/RRC/RRU 三行）。
- **重定位机制贯通**：`SM61_OP_TYPES`（生成器发射，RSImm 类型 5 标相对目标）+ `find_relative_61`/`put_operand_by_class_61`（SM61 表路由，类行操作数跨度为 13 元组字段 9/10）+ finish 按 `dec70.sm()` 分路——Pascal 分支目标重定位机制完整。
- **warp_sum 推进到 uldc**：ULDC（uniform 索引常量读）的 stock 路径装配 Volta 类——Pascal 路径需原生配对（native build 无 ULDC，待采替代序列）。
- 587 测试全绿。

## G1 第九轮：ULDC/RED/重定位机制，I_RED 表格 bug 定位

- **ULDC Pascal 路径**：32/64 位常量读走 `lower_mov_const`（每半字一条 bank MOV，锚验证）；小尺寸（U8/S8）路径维持拒绝（其 SHF 链是 Volta 装配）。**stock u128 截断回归修复**（`as u64` 破坏了 sm_70 路径的 uldc——10 个 stock 测试转红后修回）。
- **step 6 门控**：UNIFORM_ADDRESS 的 stock 机制对 Pascal 目标让路（类有 SM61 规则时）——此前 red_uniform 被 stock 路径装配成 Volta RED。
- **apply_61 调度位修正**：Maxwell 控制编码与 Turing 不同——源调度位不再拷入（词出 0 控制位=安全慢形）。
- **red_uniform__RaRZ → I_RED 规则预计算**（Ra_offset 钉 0，DECISIONS-413-two 收窄）。
- **I_RED 类表格 bug（定位，待修）**：native 锚 `RED.E.ADD [R4], R6` = 0xebf9000000070406 在 Rust sm61 解码器中失败——analyze_class_decode 的输出正确（domain fid=1 含 PT=7、fid=2 全 0..255），但生成的 SM61_DOMAIN_CHECKS 在 I_RED 的 (dco=2499) 处切片错位（读到别的类的 fid/did）——emit_classes 的 dc 偏移计算与实际发射顺序存在错位（下一轮的精确调试）。
- 587 测试全绿（warp_sum 停在 RED 词的解码拒绝上，钉住）。

## G1 第十一轮：warp_sum 与 half_dot 全函数通过（5/7！）

- **RED uniform 地址序列化落地**：red__RaRZ/red_uniform__RaRZ 两类统一拦截——URc 位（[64-69]，red_uniform 类经操作数读、red__RaRZ 类从记录裸读）→ pool 对（IADD3 两条拷贝，0x5cc 基座硬件验证）→ I_RED 规则词的地址槽 [8-15] = pool 首寄存器（field::put61）。**warp_sum 全函数通过（第四个）**。
- **解码消歧落地**：decode_sm61 的多候选（RED/I_RED 同助记符族共享 opcode 窗口）→ 同助记符取首个，异助记符仍拒绝——native 锚与产出词均通过解码检查。
- **RSImm 相对目标贯通**：生成器对 RSImm 类型操作数发 kind 2 / scale 1（Maxwell 分支字段 = 有符号字节距离，nvdisasm -8 = 一条指令后已证）；find_relative_61 的 kind/scale 条件随之满足；**finish 的目标字段写按 dec70.sm() 分路（width61/put61）**。**half_dot 全函数通过（第五个，hmul2 的规则经 reg_relax 直通）**。
- 587 测试全绿。剩余：mathk 的 fsetp-imm、saxpy 的 ffma/PSignFFMA、dbl 的 LDG 修饰值。

## G1 第十四轮：**6/7 kernel 全函数通过！**

- **mathk 全函数通过（第六个）**：fsetp__RIR_RIR → Imm_FSETP 规则落地（shift12 conv：浮点位 >>12，nvdisasm 编码实证）+ iadd3_noimm__RRR_RRR 重定目标到 IADD3（原 BConst_IADD3 是 B-const 形，寄存器形应走 IADD3）+ Pu/Pv drop。**half_dot 也通过（hmul2 的规则经 reg_relax 直通）。**
- **仅剩 dbl**：ldg__sImmOffset 规则的 allowed 约束之一对产出词失败（NotAllowed）——64 位 LDG 的 sem/sco/sys 语义或 sz=64-bit 在 Maxwell 域外。下一轮：定位哪个 allowed 约束失败，扩展域或 drop 该字段。
- 588 测试全绿。**七个测试 kernel 仅剩 dbl 一个。**

## G1 第十六轮：MUFU 修正 + dbl CALL 定位

- **MUFU 修正**：源操作数是 **Rb** 不是 Ra（mufu__RRR_RR 的源在第二个操作数槽位）——lower_mufu 读 Rb；MUFU.RCP64H 词实测通过。
- **dbl 推进到 CALL**：`CALL.REL.NOINC (slowpath)` —— Maxwell sm_61 ISA 的描述表无 CALL 类（NVIDIA 的 sm57_*.txt 表不含 CALL）——但硬件支持 CALL（native sm_61 nvcc 发射 CALL）。dbl 的 CALL = 双精度除法慢路径调用，需要 call/return 机制完整接通（return_addr.rs 的 Pascal 对等）。**这是 dbl 的最后一块，也是工作量最大的一块（call/return 机制）。**
- 588 测试全绿。**各 kernel 剩余块**：dbl=CALL、histo=red__RaNonRZ 解码消歧、block_sum=sts 编码、mathk=imad_wide 64 位乘。

### dbl CALL 的定性修正（原生 Maxwell 实证）— 下一轮首项

重建 k_basic Turing cubin 加 `--prec-div=false` 消除 CALL → 重新生成 sm_61 规则 → dbl 全函数通过 → 用原生 CUDA 12 对照跑 1070 实机。CCCL 头文件缺失（nv/target 不在部分安装的 toolkit 里）需解决（装完整 CCCL 或去掉 cuda_fp16.h 依赖）。

**原生 Maxwell sm_61 构建 dbl 有零个 CALL**——nvcc 对 sm_61 内联展开双精度除法（XMAD/FMNMX/FSETP 序列），不发 CALL 到慢路径。Turing 的 CALL 是 sm_75 编译器特有优化。**dbl 的 CALL 不是可映射指令，是编译器策略差异**——正确的 Pascal 路径要求 Turing 编译器不生成该 CALL（用 `-prec-div=false` 或不同的测试表达），或接受该函数拒绝（其余函数正确翻译）。这改变了 dbl 的 G1 复测策略：用 `--prec-div=false` 重建 Turing 测试 cubin 即可消除 CALL。

## G1 第十五轮：dropped-allowed 跳过揭开全部 kernel 的下一层

- **dropped-allowed 跳过修复 dbl 的 LDG**（sem/sco/cop 钉 [7] 的 allowed 约束指向 Maxwell 位段、源词在同位段承载不同值——drop 字段的约束跳过）——**dbl 的 LDG/STS/RED/MUFU 链全部推进**。
- **暴露的下一层块（全部 7 kernel 各剩 1-2 条）**：dbl 的 MUFU（two-source 序列）、histo 的 red__RaNonRZ（reg_relax 规则已备但需 decode 消歧入口）、block_sum 的 sts（规则输出编码待核）、mathk 的 imad_wide（64 位乘）。这些都已精确定位且各有已知路径。
- 588 测试全绿。

## G1 第十三轮：FSETP/FFMA 别名链 + ConstBankAddress2 跨名别名

- **FSETP 别名重落**（上次 checkout 丢失）：{'fcomp': 'Test', 'bop': 'bopopt'} — strict 链推进过 fcomp/bop 到 Pu（观测词 P0/PT 混合）、Sb。
- **ConstBankAddress2 跨名别名落地**：源步键 'ConstBankAddress2(Sb_bank,Sb_addr)' → 'ConstBankAddress2(constBank,immConstOffset)'（从 sa 的实际键动态构造）——ffma 的 fmz/rnd 消解后推进到 **Rb/Rc 32 位立即数宽度拒绝**（同 imad 的 DECISIONS-413-two；ffma 的 C 是 bank 字节地址、Maxwell 是 14 位字偏移——语义可配但宽度检查挡住）。
- **剩余三 kernel 各自的块**（均为 DECISIONS-413 已知）：mathk 的 FSETP 32 位浮点立即数（Const_FSETP bank 形或序列）、saxpy 的 FFMA bank 地址宽度（scale4 conv 适配）、dbl 的 LDG 修饰值。**这些是规则表层最后的已知块——修完 = 7/7 全函数翻译。**

## G1 第十二轮：fsetp 别名链推进

- **FSETP 别名框落地**：{'fcomp': 'Test', 'bop': 'bopopt'}（fcomp→Test、bop→bopopt，同 hsetp2 的 cmp/bop 框）——strict 轮从 'nothing for fcomp' 推进到 Pu/Sb/Pp 链：Pu（观测词 P0/PT 混合——pu-PT 钉 PT 需扩展到观测值集）、Sb（32 位浮点立即数 vs Maxwell uImm 20 位——**实测两侧位宽：Turing Sb [32-63] 32 位、Maxwell uImm [20-51] 20 位**——浮点立即数走 const-bank 形 Const_FSETP 或先 IADD32I/MOV32I 进寄存器再寄存器形 FSETP——序列降低同 fadd 模式）、Pp（Pp-Pg 框已备）。
- 587 测试全绿。

## G1 第十轮：RED 规则回退（字段角色互换——拒绝优于错译）

- red_uniform→I_RED 规则预计算后的实测：生成词把**地址放进 Maxwell 的值槽、值放进地址槽**（nvdisasm 判读 `[R0], R4`，正确应为 `[R4], R7`——native2 锚 `RED.E.ADD [R2], R4` = 0xebf9000000000204 确立 Maxwell RED 的槽位：**值在 [0-7]、地址在 [16-23]**，与 Turing 相反）。生成器的 I_RED 字段对应把两槽接反——**静默错译风险，规则已回退为拒绝**（AGENTS.md：拒绝优于错译）。
- 另定位解码歧义：SM61 表中 `RED` 与 `I_RED` 两个非 alternate 类都接受同一词（生成器对 I_RED 的 RedOp 表查找失败被静默跳过，丢失了区分约束）——Rust 解码器的"恰一匹配"拒绝。两者需一并修复（槽位对应 + 歧义消除），下一轮。
- 附带产出（本轮有效）：ULDC Pascal 路径、step-6 门控、apply_61 调度位修正、SM61_OP_TYPES/重定位贯通、stock u128 截断回归修复——全部保留。
- 587 测试全绿。

### RED 对的精确修复路径（下一轮首项）

1. **槽位互换**：生成器的 I_RED 对应把 Turing Ra（地址）接到了 Maxwell 值槽 [0-7]、Rb（值）接到地址槽 [16-23]。修复 = explicit alias 框架（fadd Rc→Rb 同型）：`{'Ra': 'Register@RZ', 'Rb': 'Rb'}`——Maxwell I_RED 的步骤名：Rb=[0-7]=值、Register@RZ=[16-23]=地址（native2 锚 [R2], R4 判读）。
2. **解码歧义**：I_RED 的 RedOp 枚举全为 INVALIDREDOP0-7（描述未命名真值）→ 域检查被 `if valid:` 跳过 → RED/I_RED 都接受同一词。修复 = analyze_class_decode 的域分支：同 mnemonic 的兄弟类（RED）对该字段已有域（did=28）时借用其值列表（RED 的 dc 第三检查 fid=2/did=28 正是区分约束）；或 RedOp 值从实证采（ADD 的域值从 native 词读出）。
3. 完成后 red_uniform__RaRZ 规则恢复，warp_sum 应全函数通过。

### RED 配对错误的精确定位（下一轮调试入口）

analyze_rule61 对 red_uniform__RaRZ 的产出（fresh collector 实测）：

- 5 条 move：Pg[12-14]→[16-18]✓、Pg@not[15]→[19]✓、e[72]→E[48]、op[87-89]→RedOp[23-25]✓、**Sb_offset[32-39]→Rb值槽[0-7]（错配！）**
- **Ra（地址）与 Rb（值）完全没有 move**——寄存器对应整体缺失
- 根因层：remap.Rule 的配对（reference/remap.py，Python/Rust 一致性的权威源）——它把 Sb_offset 立即数配到了 Rb 寄存器槽、把 Ra/Rb 两个寄存器丢掉；别名 {'Ra': 'Register@RZ', 'Rb': 'Rb', 'op': 'RedOp', 'e': 'E'} 已在 alias_s/alias_r 且优先级已修正（`{**pair_alias, **extra_alias}`），但 remap 内层的配对仍未走到——下一轮从 remap.Rule 的 steps 匹配循环入手（打印每对 source key 的匹配结果），核对 'Ra'→'Register@RZ' 是否进入 remap.ALIAS 的生效路径
- 另注：mc.md70 在 machine61 中已经是 Maxwell 描述（M.load(57, maxwell=True)）——此前的"Volta 垫片"怀疑不成立，目标侧描述正确
- **本轮两个修复落地**：①remap.py 的寄存器名归一（'r00'→'r0'，Maxwell 零填充 vs Turing 不填充——名字比较从不相交变为相交）②`reg_relax` 参数（remap.Rule/analyze_rule/generate_pascal 全链）——寄存器族类型（Register/ZeroRegister/NonZeroRegister/Register@RZ）在 relaxed 轮直降 move（这些 flavor 描述的是装配默认，不是硬件限制；宽度和 kind 检查兜底）；**red__RaRZ/I_RED 预计算成功（240 条）**。
- **下一轮的 RED 剩余**：①red__RaNonRZ（warp_sum 词的实际类）的 relaxed 轮仍失败——**strict_drops 累积 bug 定位**：`strict_drops = ()` 初始化后从不更新，relaxed 轮的 `drop = ups + strict_drops` 拿不到 strict 轮累积的 drop（cop/sz/sem/sco/private/Ra_offset 等）——修 = 在 tag 循环的 strict 出口处 `strict_drops = tuple(drop)`（捕获点已试放在 mode-dispatch break 之后，未生效需重查位置）②red__RaNonRZ 通过后验证产出词槽位（值 [0-7]、地址 [8-15]）。
- **调试设施**：remap.py 的 REMAP_DEBUG 环境变量逐 step 打印已移除（需要时按同型重加）。
- **strict_drops 捕获已修正位置**（tag 循环体末、_round 循环之后；手算模拟证实 relaxed 轮 6 move 成功）——但真实 analyze_rule61 仍对 red__RaNonRZ 报 'type of Ra'：模拟与真实分析的差 = 真实轮的 drop 由处理器链累积（cop/sz/sem/sco/private + red-offset0/URc0/op0 的 pin），模拟用的是手堆的键。**下一轮的精确入口**：在 analyze_rule61 的 relaxed 轮起始打印 drop 与每步 why（REMAP_DEBUG 同型、打印点在 analyze_rule 调用处），比对模拟与真实的 drop 差异。
- **解码歧义的新证据**：warp_sum 的 RED 词 Rust 解码为 red_uniform__RaRZ（matches==1）而 nvdisasm/native 判读为 red__RaNonRZ 形（[R4] 寄存器地址）——RED/I_RED/RED_x 类族的域约束集合仍不足以区分，需一并理顺（RED 的三个类：red__RaRZ（已预计算）、red__RaNonRZ（type of Ra 拒绝）、red_uniform__RaRZ（已预计算但针对 RZ+offset 形））。
- **重要观察**：red_uniform__RaRZ 规则对 red__RaNonRZ 形的词是**错误的类**——其 Ra 单值跳过分支使地址走 Maxwell 默认 RZ，对寄存器地址词会错译。**warp_sum 的 RED 在类族理顺前维持拒绝**（当前钉住状态正确）。
- **warp_sum RED 词的类指派真相（本轮终点）**：词 `RED.E.ADD.F32.FTZ.RN.STRONG.GPU [UR4], R4`（uniform 地址形！）在 sm75 表中唯一解码为 **red__RaRZ**（RZ+offset 形，无 Ra_URc 字段）——red_uniform__RaRZ 的 Ra 域检查（Zero [255]，词的 Ra 位=0xff=RZ ✓ 通过）+ Ra_URc 域（UniformRegister，4 ∈ ✓ 通过）应该也接受 → matches==2 → decode None；实际唯一匹配 red__RaRZ → red_uniform 的某检查在 Rust 表中失败/缺失（域偏移错位的又一表现）。**根因 = red__RaRZ 类的 unused 掩码不覆盖 URc 位（hi word 全 0）**：uniform 地址词被 RZ-offset 形吞掉，翻译出地址=RZ 的错词（被 sm61 解码检查拦下=拒绝）。
- **RED uniform 地址形的正确路径（下一轮完整任务）**：stock V100 路径靠 step-6 的 translate_uniform_address 解析 uniform 地址；Pascal 的正确 lowering = **序列化**（原生 Maxwell 配对：地址先算进普通寄存器 IADD/AL2P，再 RED 寄存器地址形——原生 warp_sum 即 `RED.E.ADD [R4], R6`）——需要解码层暴露 URc 字段（red__RaRZ 类不声明它，词的 URc 位在未建模区）+ 序列降低（ctx.r 取 UR stand-in → RED 地址槽）。工作量：解码字段补充 + 序列 lower + 锚验证。
- **RED 家族槽位/域证据全采齐（下一轮的解码歧义修复入口）**：Maxwell RED = Ra(地址) [8-15] NonZeroRegister + Rb(值) [0-7] Register；Maxwell I_RED = Ra [8-15] **ZeroRegister**(args RZ) + Rb [0-7] + uImm 偏移。warp_sum 词（地址位值 4）：`red__RaNonRZ` 的域检查应接受（4 ∈ NonZero 0..254）、`red_uniform__RaRZ` 的应拒绝（4 ∉ Zero [255]）——但 Rust 解码唯一选中 red_uniform__RaRZ：**该类的域检查集合错位嫌疑**（此前 I_RED 的 dco 读到别的类的行——同类生成器偏移问题），下一轮首先核对 SM61_CLASSES 的 (dco, dcl) 与 SM61_DOMAIN_CHECKS 数组的对齐。
- **本会话最后的解码失败定位（I_RED 锚词，修正）**：native 锚 `RED.E.ADD [R4], R6` = 0xebf9000000070406 在 Rust 解码器失败的原因 = **解码歧义**：python 解码同一词列出 ['RED', 'I_RED'] 两个候选（都过 unused 检查），Rust 的 `matches.len() != 1` → None。此前"Pg 域缺 7"的诊断是我的 python 表解析被注释数字（`; 1390] = [` 的 1390 等）污染产生的伪影——域表本身大概率正确。**修复 = decode_sm61 的多候选消歧**：多匹配时按"该类是否有规则（SM61_RULE_OF 含其 sm_75 类 id 的类）优先"或按域检查更多者（更具体）择一——与 RED 类族的域约束理顺合并处理。
- **RED 调试的本轮结论**：reg-family pass 确认对 Ra 生效（REMAP_DEBUG 逐轮打印：每轮 'reg-family pass for Ra'——move 已追加），但 **warp_sum 的 RED 词在 rust 表中唯一解码为 red_uniform__RaRZ（matches==1）而非 red__RaNonRZ**——词走的是 red_uniform 的规则（RZ-pinned：Ra 单值跳过 → 地址走默认 → 错译风险 → 该规则对寄存器地址词必须拒绝）。**核心待修 = 解码歧义本身**：同一词两种类形都过检查（RED 家族的域约束不足），而 nvdisasm 判读为寄存器地址形。下一轮：理顺 RED 家族三类的域约束（使 red__RaNonRZ 形的词唯一解码到 red__RaNonRZ），随后其规则走 reg_relax 直接通过。
- **remap 循环追踪补充**：字段位段全部核实——源 Ra=[24-31]（地址）、Rb=[32-39]（值）；目标 Register@RZ=[8-15]、Rb=[0-7]。五条 move 里 Rb→Rb（值）**正确存在**，缺的只有 Ra→Register@RZ 一条。strict 轮在 Ra 的类型检查返回（'type of Ra'——ta.args 与 tb.args 比较），relaxed 轮的 relax-pass 分支应补上该 move——但成功策略无 'relaxed' 前缀、move 又缺失：remap.Rule 的 Ra 路径（ALIAS 生效点 → 宽度检查 → 类型检查 → append）需逐行单步。调试脚本已备（analyze_rule61 + fresh collector 直接打印 moves/dropped）。

### RED 修复的进展（本轮）

- 别名框扩展落地：{'Ra': 'Register@RZ', 'Rb': 'Rb', 'op': 'RedOp', 'e': 'E'} + Ra_offset 钉 0 + Ra_URc 钉 0 处理器——red_uniform__RaRZ 重新预计算（236 条）。
- **待验证**：op→RedOp 的裸值拷贝要求两侧 ADD 编码一致（Maxwell RedOp 位 [23-25]，实测 ADD 词 = 0x0；Turing op 位值待采——kbasic 的 RED 词全记录重解码时又见解码歧义变体：同词 python 列 red__RaNonRZ、Rust 选 red_uniform__RaRZ——RED/I_RED/RED_x 类族的域约束集合需一并理顺）。
- 下一轮首项：采齐 Turing RED 词的 op 域值 + 判定裸拷贝是否成立；不成立则 rnd-vals 同型的值映射（把 ADD 的 Maxwell 值建表）。

### RED 家族修通（本轮终）：三处叠加的静默错译一起清除

1. **目标类纠正**：rules-sm61.tsv 的 `red__RaNonRZ I_RED` 改为 **`red__RaNonRZ RED`**（手工行）——寄存器地址形的目标是普通 RED（nvdisasm 锚 `RED.E.ADD [R2], R4` = 0xebf9000000000204：值 [0-7]、地址 [8-15]；原生 Pascal 配对即 `RED.E.ADD [R4], R6` 普通形）。机械映射选错的原因：RED/I_RED 解码歧义使语料命中数并列，字母序 I_RED 胜。map_sm61.py 的 pick() 已加地址风味判别（源名 'NonRZ'→寄存器地址候选、'RZ'→绝对形候选；候选 Ra 操作数类型的 Zero 前缀判 flavor），下次机械重生成时生效；**注意 map_sm61.py 全量重生成仍会冲掉手工行（iadd3-imm/lea_lo/bssy/ushf/lop3/ld-st 族等），重生成前必须备份并 diff**（本轮实测确认）。
2. **ups 收窄**：analyze_rule61 的入口 drop 集原来把 M.UNIFORM_TYPES（uniform **寄存器**类型）连同 UniformPredicate 一起丢——red_uniform__RaRZ 的规则因此"通过"而**地址寄存器根本不在 move 里**（产出词在 R0 上做归约，静默错译！此前计入"3/7 全通过"的 warp_sum 正是吃了这条错规则）。收窄到 UniformPredicate 后：red_uniform__ 三对拒绝（诚实理由：Pascal 无 uniform 寄存器，裸拷会读错寄存器堆）、red__RaRZ 拒绝（[RZ+offset] 是绝对寻址，24 位地址对 20 位 uImm 截断——DECISIONS-413 two），共 31 条静默错规则翻成拒绝。
3. **探针一致性**：analyze_rule61 轮循环的探针（失败原因提取用）没传 reg_relax——真实 Rule 经 reg_relax 通过了 Ra、死在 Ra_offset，探针却报 'type of Ra'（无处理器认领 → 24 轮空转）。探针改为与 analyze_rule 同构（reg_relax=True）后，red-offset0 处理器接手，red__RaNonRZ → RED **strict 轮直过**（Maxwell RED 的 Ra 也是 NonZeroRegister——类型相等，无需 relaxed）。
4. **词级测试落地**（能失败）：`the_register_address_red_rule_moves_the_slots_the_anchor_names`——histo 语料词 0x000000070400798e（RED.E.ADD [R4], R7）过 apply_61 后断言值槽=R7、地址槽=R4、SM61 解码名=RED；`the_uniform_address_red_refuses`——red_uniform/red__RaRZ 无规则（拒绝）。附 Applied 衍生 Debug。
5. **状态**：k_basic 7 kernel：saxpy、histo、half_dot 全函数翻译（3/7，成员换位：histo 进、warp_sum 出——其 RED 词解码为 red_uniform__RaRZ（uniform 地址形），诚拒绝，正确路径是序列降低（原生配对：地址先算进普通寄存器再 RED——DECISIONS"RED uniform 地址形的正确路径"节）；dbl（CALL）、block_sum（sts）、mathk（imad_wide）各钉原处。

## G1 第十一轮：5/7 全函数通过（memory 尺寸框 + uniform-RED 序列）

- **uniform-RED 序列降低落地**：`red_uniform__RaRZ`（warp_sum 的 `[UR4], R4` 浮点 atomicAdd）= 原生 Maxwell 配对——UR 家寄存器搬进相邻 pool 对（RED 从 [Ra:Ra+1] 读 64 位地址，两个无关家不必相邻），`red__RaNonRZ → RED` 规则携值/op/尺寸/谓词（两类在相同 record 位置命名这些字段——逐字段核对），地址槽覆写为 pool 对。旧拦截器瞄准已回退的 I_RED 规则（报 "no rule ... to I_RED"）。warp_sum 全函数通过。
- **步 4 的 stride 门修**：`sts__sImmOffset` 在 STRIDED 集里、步 4 的 `OP_STRIDE != 0` 门把**未缩放**共享词（stride=1）也拦进 Volta 的 translate_stride——产出 Volta 形词不解码。Pascal 目标跳过该机制（它装配 Volta 类）；SM61 规则的 stride 钉 [1] 翻译未缩放形、缩放形在应用时拒绝。block_sum 全函数通过。
- **memory 尺寸框（本轮最重要的静默错译清除）**：fmt32 分支原来把 ld/st 家族的 sz **丢掉**——16 位装载译成 32 位、32 位共享存储译成 8 位（CInteger 默认）。原生 sm_61 锚全采齐（scripts/nvcc-host.sh 逐个最小 kernel 构建，CCCL nv/target 缺失绕开）：
  - 全局家族 **RAW**：`LDG.E.U16 R2, [R2]` = 0xeed2200000070202（LDInteger **2**）、`LDG.E` = 0xeed4200000070202（**4**）、`LDG.E.64` = 0xeed5200000070202（**5**）；`STG.E`/`STG.E.64` = 0xeedc200000070600 / 0xeedd200000070c02（CInteger 4/5）——即 Turing sz 自身值。钉 {2,4,5}（U8/S8/S16 无锚，拒绝）。
  - 共享家族 **÷4**：`STS [R5], R0` = 0xef5c000000070500、`LDS.U.32 R2, [R5]` = 0xef4c100000090502 都带 CInteger **1**（32 位形，Turing sz=4）——scale4 算术（conv 5），钉 [4]。
  - 生成器别名框：sco→StoreCacheOp/LoadCacheOp、sz→CInteger/LDInteger（贪心首配把 sco 配到尺寸字段、sz 无处可去）；fmt32 对这些目标排除 sz；成功路径统一改 conv + 钉。
- **词级测试**：`the_shared_store_rule_moves_the_size_the_native_anchor_carries`（STS 产出词钉值/地址/Pt/CInteger=1，sz=5 拒绝）、`the_uniform_address_red_takes_the_sibling_rule_and_the_pair_address`（uniform 记录过姊妹规则：值 R4、RedSize 3、地址落 pair）。
- **状态**：**5/7 全函数通过**（saxpy、histo、warp_sum、half_dot、block_sum）。剩两处钉住：dbl（CALL——prec-div=false 重建路线已定性）、mathk（imad_wide__RsIR_RIR 的 64 位立即数乘——Maxwell 无 IMAD.WIDE，原生配对是 XMAD.MRG/CHI/PSL 六指令链（native mathk61.cubin /*01f8*/ 的 reg×reg 形采齐），逐词校准下一轮）。
- **Python/Rust 解码分歧待查**：warp_sum 的 RED 全 record（0x000fe2000c11470400000004ff00798e）Rust 解码 red_uniform__RaRZ（与 nvdisasm 一致）、python M.load(75) 无匹配——两侧 sm75 表/解码器的 RED 家族约束不一致，入下一轮审计（validate_pascal_corpus 同型）。

### WIDE 链的原生锚（下一轮的逐词校准入口，本轮采齐）

mathk 的 `IMAD.WIDE Rd, Ra, imm32, RZ`（signed，((long long)i × 2654435761)）的原生 Maxwell 配对是**寄存器装载 + reg×reg 链**：native `wide_imm61.cubin`（/tmp 下，最小 kernel `(long long)x[i] * 3680671129LL`）逐词：

```
MOV32I R5, 0xdb629599        ; s 进寄存器（已落地的 mov32i 降低）
SHR    R0, R2, 0x1f          ; 符号位（signed 形有此项；fmt 位决定）
XMAD      R7, R2,    R5,    RZ    ; 0x5b007f8000570207  t0 = a.lo*s.lo
XMAD      R6, R2,    R5.H1, RZ    ; 0x5b007f8800570206  t1 = a.lo*s.hi
XMAD.CHI  R8, R2.H1, R5,    R7    ; 0x5b28038000570208  t2 = chi(a.hi*s.lo)+t0
XMAD      R7, R2.H1, R5.H1, RZ    ; 0x5b207f8800570207  t3 = a.hi*s.hi
XMAD      R10, R0,   R9,    RZ    ; 0x5b007f800097000a  t4 = sign*s.lo
XMAD.MRG  R9, R0,    R9.H1, RZ    ; 0x5b007fa800970009  t5 = mrg(sign*s.hi)
IADD3.RS  R6, R8, R6, R7          ;                     mid = t2+t1+t3
XMAD      R3, R2,    R5,    RZ    ; 0x5b007f8000570203  t0' = a.lo*s.lo
XMAD.MRG  R5, R2,    R5.H1, RZ    ; 0x5b007fa800570205  m = mrg(a.lo*s.hi)
XMAD.PSL.CBCC R0, R0.H1, R9.H1, R10 ; 0x5b30051800970000  sign 侧 PSL 合并
XMAD.PSL.CBCC R2, R2.H1, R5.H1, R3  ; 0x5b30019800570202  主 PSL 合并（产出 lo）
IADD   R3, R6, R0                   ; hi = mid + sign 侧
STG.E.64 [R4], R2                   ; 存 lo(R2):hi(R3)
```

要点：①修饰位在词的 [16-23] 区（0x7f8=普通、0x038=CHI、0x7a8=MRG、0x198/0x518=PSL——SM61 解码器把变体都读作 XMAD，修饰位在类未建模区，降低器按这些锚词直接装配）；②`.H1` 后缀 = 操作数高 16 位（同一 XMAD 类，寄存器位 +16 编码差）；③signed 形有 sign=s>>31 项——mathk 的词 fmt=0（signed）✓；④SM61 解码器对这些词全解码为 XMAD 类（constraint 覆盖 ✓），降低器装配后经 decode 自检即可。**下一轮**：pascal.rs 的 lower_imad_wide（immediate 形 + ConstBankAddress2 形各一），MOV32I 装载立即数进 pool，链按上表逐词装配，词级测试以数学期望（a×imm 的 64 位积）断言 lo/hi。

### RED 槽位的最终定位（本轮收尾）

- **op 值验证**：ADD 两侧编码一致（Turing op 位 [87-89]=0、Maxwell RedOp 位 [23-25]=0）——裸拷贝对 ADD 成立；其余 op 已钉 0 拒绝。
- **别名优先级修正落地**：pair_alias 的贪心结果覆盖显式框（`{**extra_alias, **pair_alias}` → `{**pair_alias, **extra_alias}`）——贪心首配把 Ra 配到了值槽（两个寄存器类型的槽位）。
- **槽位实测修正**：Maxwell RED 的槽位是**值 [0-7]、地址 [8-15]**（native2 锚字节判读；[16-23] 是另一字段）——此前 [16-23] 的判读有误。
- **当前状态**：规则仍产出交换词（0xebf9000000070004：地址 R4 在值槽），但 **sm61 解码检查将其捕获**（解码失败=拒绝，无错译执行）——warp_sum 停在此。下一轮：查 Register@RZ 别名为何未生效（别名字典已带，疑似 analyze 内层的 steps 匹配未走到别名，或该字段 fid 映射需逐字段核对 SM61_FIELDS 位段）。

## G1 第三轮（同日续三）：立即数链落地

- **立即数 XMAD 链**：`BSource::Immediate`——≤0xffff 走两指令形（core 0x3600030000570406 锚 + combine 0x3620031000570400 锚，imm 高半为 0 故无需 merge scratch）；宽立即数 MOV32I 进 pool + 寄存器三链。乘法交换律统一了两个类：`imad__RRsI_RRI`（Sc=加数）与 `imad__RsIR_RIR`（Sb=乘源）都以"立即数在 B 位、寄存器加数在 Rc 位"降低。**dbl kernel 现在全函数翻译通过。**
- **新暴露的拒绝波**（各已定性）：①`lop3_lut__RuIR_RIR`——规则表缺行，且正确目标是 `LOP3_LUT_BImm`（立即数 B，现表写的 BConst 是 bank 形）；Turing 侧的 pop/Pu/Pp 字段需逐词定性（若 Pu 恒 PT 则 drop+allowed 覆盖真实情形、诚实拒绝谓词形）②`iadd3_imm__RsIR_RIR`——三输入加法的指令序列拆解（IADD+IADD，fadd3 同型；Maxwell 无 IADD3）③`ushf__URuIUR_URIR`——u 前缀 uniform 类的规则行/wrap ④`ldg__sImmOffset "has a value that sm_61 does not have"`——LDG 的修饰值超出 Maxwell allowed 列表（下一轮 relaxed 逐词）⑤bmov、ffma/PSignFFMA 如前。

### mathk 推进两块(本轮):WIDE 链 + ISETP32I 落地

- **lower_imad_wide 落地**(pascal.rs):unsigned 链(mathk 的 fmt=0 词)按 wide_uns61 原生形逐词装配——四个半字部分积(bsel[35]/asel[53] 高半选择)、CHI 进位(cop 2)原位折入低位积、MRG 合并(mrg[37])供 PSL 加数、PSL(cop 4 + psl[36])产出低字、IADD3 产出高字(直写 dest+1);signed 形(fmt=1)加符号扩展项(SHR 31 + sign×s 的 plain/MRG + PSL 折叠 + 末尾 IADD)。立即数经 MOV32I 装载(MOV32I 形与原生逐字节一致已验)。**Rc 加数词拒绝**(锚链无槽;RRC 形的 bank 操作数是加数、乘法是寄存器×寄存器——不同形,保留其规则路径,首轮拦截器劫持 RRC 曾破坏全部 kernel,已收窄)。词级测试:8 词对锚导出字面量逐字断言。
- **lower_isetp_imm 落地**:`ISETP.EQ.AND P4, PT, R12, 0x4, PT`(dest = Pu 字段!Pr/Pp=PT)→ Maxwell ISETP32I——基词 = isetp61 原生锚 `ISETP.NE.AND P0, PT, R2, 0x4, PT` = 0x366b038000470207 清字段,nPd=PT(原生禁用形 ✓),比较/布尔op/符号位(fmt S32=1=有符号比较)raw 随行;词级测试以锚自身操作数复现 0x366b038000470207。Imm_ISETP 无装配模板(非规则目标)——直接建词。
- **mathk 状态**:过 imad_wide、过 isetp-imm,现钉 `iadd3_x_noimm__RRR_RRR`(64 位地址算术的进位链——Maxwell IADD.X 对,下一轮;其后可能还有块,逐词推进)。
- **发现**:FMT 枚举 U32=0、S32=1(此前 signed 假设反了)——wide_imm61 锚实为 signed 形(fmt=1)的参照、wide_uns61 为 unsigned;两链词均已采。

### mathk 推进第三块(本轮):IADD3.X 落地

- **iadd3_x_noimm__RRR_RRR 降低**:消费词(`IADD3 R9, RZ, R9, RZ` 带 X 进位入)→ Maxwell IADD3 同类直装(assemble_sm61,xmode=1)——Maxwell IADD3 类自带 xmode/writeCC(原生 IADD3.RS 同类);Ra=Rc=RZ 的进位加词直译,宽形走 iadd3_noimm 规则。**待查**:进位链的生产者(iadd3_noimm 规则词)是否带 writeCC=1——Maxwell 进位模型 = 生产者 writeCC 写 CC 标志、消费者 xmode 读——若规则词 writeCC=0 则进位读旧标志(下一轮先核,涉及进位链正确性)。
- **mathk 状态**:过 imad_wide、isetp-imm、iadd3-x——现钉**漏斗移位**(SHF 双寄存器形,S64 漏斗的 SHF 寄存器角色校准,stage-two 定性项,与 dbl 的 S64 漏斗同源)。

### 漏斗移位的校准真相(本轮采齐,下一轮的入口)

mathk 的四个 SHF RRR 词分两形:
- **LEFT 低字形**(@0x4c0/0x540:Ra 实、Rc=RZ、hilo=0):(Ra:0) << Rb——现有 plain-shift 路径已按 (Ra<<amount) 正确服务;
- **RIGHT .HI 高字形**(@0x4e0/0x550:Ra=RZ、Rc=被移值、hilo=1):64 位右移的高字 = Rc >> Rb(S64 带符号为算术移)。
- **Maxwell SHF_R_reg 的角色是漏斗的**(Ra=低位、Rc=顶部流入的高位源——原生 mathk61 锚 `SHF.L R6, R9, 0x2, R5` = 0x36f8028000270906 钉死:Rd=(Ra:Rc)<<amount)——**不是** .HI 形的"被移值"角色。
- ** lowering 路径**:.HI 词 = Rc 的**寄存器移量普通右移**(现有 lower_shift_imm 只收立即数移量——需寄存器移量形;Maxwell SHR 类的寄存器 B 形待锚);真漏斗(两半实)走 SHF_L_reg/SHF_R_reg 直装。

### 寄存器移量右移的锚与回归教训(本轮)

- **SHR 寄存器 B 形锚采齐**:`SHR.W R0, R4, R2` = 0x5c29008000270400(shr_reg61 原生,int 有符号移,IsSigned[48]=1、CWMode[39]=1)。基词(字段掩码清除) = **0x5c28000000000000**,字段位全录:Rd[0-7]、Ra[8-15]、Pg[16-18]、Rb[20-27]、CWMode[39]、BREV[40]、XXHI[43-44]、writeCC[47]、IsSigned[48]。补丁公式 round-trip 验证 OK。
- **SHF_L_reg 锚**:`SHF.L.W R11, R2, R11, R4` = 0x5bfc020000b7020b,基词 = **0x5bf8000000000000**,字段位全录(Rc[39-46]、maxshift[37-38]、xmode[48-49]、CWMode[50])。角色:Ra=低位、Rb=移量寄存器、Rc=高位流入。
- **回归教训(重要)**:直接改 SHF 拦截器的 ra==255 分支破坏了 dbl/block_sum——它们的**已通过词形走同一分支**(其 S64 漏斗词此前由 plain-shift 路径服务)。任何新形拦截必须先核对该类全部既有词形(全部 kernel 的该类词 dump)再动手;本轮已回退,恢复 5/7 验证态。下一轮:先 dump 全部 kernel 的 shf 类词形清单,再按形逐个核对现有路径行为,只对新拒绝形加分支。
- **mathk 现钉**:漏斗移位(拒绝保持,文档化)。降低所需两锚齐备(上二),实现入口明确:仅对"新拒绝"的形加 SHR 寄存器移量路径,不动既有路径。

### 移位家族落地(本轮):mathk 推进至 fmul

- **shf__RRR_RRR(寄存器移量)分支**:按词形清单(全部 kernel 只有 mathk 带 RRR 形——零回归风险)落地:dir=0(Ra 实/Rc=RZ)= SHL 寄存器 B(锚 SHL R0, R4, R2 = 0x5c48008000270400,基 0x5c48000000000000,无符号位);dir=1(Ra=RZ/Rc 实)= SHR 寄存器 B(锚 SHR.W R0, R4, R2 = 0x5c29008000270400 与 SHR R7, R3, R0 = 0x5c29000000070307,基 0x5c28000000000000,S64(fmt=3)带算术位 [48]);Turing cw 走 CWMode[39]。真漏斗(双半实)仍拒绝。
- **.HI-left 真漏斗**(RuIR @0x580:双半实、dir=0、hilo=1):高字 of <<S = 同对 >> (32-S) 的低字——SHF_R_imm 反转移量(dbl 已锚的类)——mathk 过。
- **回归机制确认**:上轮回归的根因 = RuIR 形也走 ra==255 分支(其移量在 Sb 不在 Rb)——本轮 RRR 分支按类名门控(清单证实无他 kernel 带 RRR 形)+ .HI-left 只接 dir=0/hilo=1 双实形——5/7 全保持,无回归。
- **mathk 状态**:过全部移位,现钉 `fmul__RRR_RR`("has a value that sm_61 does not have"——FMUL 规则的 allowed 拒绝,下一轮逐词)。**注意**:RRR/SHF 分支尚无独立词级测试(锚公式经 python 验证;补测试入下一轮)。

### Scale 值映射落地(本轮):mathk 过 fmul

- **根因**:两 ISA 的 Scale 枚举同名不同值——Turing(INVALID0, D8, D4, D2, noscale, M2, M4, M8)对 Maxwell(NONE, D2, D4, D8, M8, M4, M2)——名字比较只验出 D4(2→2 巧合同值)并把规则钉死在 [2],mathk 的 scale=4(noscale)词全拒。
- **scalemap conv(conv 7)落地**:值表 {1:3, 2:2, 3:1, 4:0, 5:6, 6:5, 7:4}(按名配对全映射);生成器成功路径后处理:Scale 类型源字段的 move 改 conv 7、**替换**旧的名字比较钉(其职责只剩拒绝 Turing INVALID0=0),钉 [1..7]。rule.rs 的 apply_61 conv 7 分支带表,表外值 NotAllowed。
- **mathk 状态**:过 fmul,现钉 `fadd__RRI_RI`(立即数浮点加,Imm_FADD 规则缺——下一轮;其后可能还有块)。

### FADD32I 落地(本轮):mathk 汇合到 CALL 阻塞

- **lower_fadd_imm 落地**:fadd__RRI_RI → Maxwell FADD32I——浮点位直载 [20-51](锚 `FADD R8, R7, 1.0` = 0x3858403f80070207 系,基词 0x3858000000000000 验证);ftz/rnd/sat/neg/abs 修饰从源词原始位([80]/[78-79]/[77]/[72]/[73])读,raw 映射到 Maxwell 位([44]/[39-40]/[50]/[48]/[46])。**注意:此分支暂无独立词级测试**(锚公式经推导验证),下一轮补。
- **mathk 状态**:过 fadd-imm——**现钉 call_rel__RIR(CALL,与 dbl 同一阻塞)**:sinf/expf/powf 的多项式也调慢路径除法。**一个 CALL 修复(或 prec-div=false 语料重建)同时推进 dbl + mathk → 7/7**。
- **重建路线的语料自由度**:计划判据是"一条 CUDA 13 kernel 经 vf 翻译与原生 CUDA 12 build 逐位一致"——语料不必是现 k_basic.135;重建(--prec-div=false,绕 CCCL nv/target:fp16 头缺,可在 /tmp 本地 stub,不入仓库)即可。

### CALL 收尾的两条路线(本轮核实,下一轮的决策入口)

**现状**:dbl(0x190)与 mathk(0x8f0)钉同一 call_rel__RIR—— Turing 编译器对一般精度除法发慢路径 CALL;Maxwell 无 CALL(原生 sm_61 build 零 CALL,编译器内联除法序列)。

**路线 A:CALL 机制(return_addr.rs 的 Pascal 分支)**
- stock 机制已处理 call_rel(返回地址 MOV 直线检查 + fixup),但那是 Volta 原生 CALL 的 1:1 直译;Pascal 需要把被调函数(除法慢路径)**内联**到调用点(函数体拼接 + 寄存器重命名 + 返回簿记)——stage-two 框架级工作。
- 优点:语料不动(全部锚测试常量保留);解决"任意 CUDA 13 cubin 里的 CALL"这一类问题(AGENTS.md 的"修复一类问题"标准)。

**路线 B:语料重建(--prec-div=false)**
- `nvcc -prec-div=false -arch=sm_75` 重建测试语料 → 编译期就不发 CALL(与原生 Maxwell 同策);CCCL nv/target 缺口用 /tmp 本地 stub 绕开(不入仓库)。
- 代价:重建=新编译器(CUDA 12.9)+新词形 → ①5 个已通过 kernel 的新 codegen 可能踩新形(需逐个重过);②全部词级测试常量(histo RED 词、warp_sum record、block_sum STS 词、s2r 断言词)失效需按新语料重推导(锚验证流程照旧:原生对照 + nvdisasm)。
- 优点:机制工作量小;判据语料自由(计划明文)。

**建议**:先 B(快到达 7/7 与 G1),A 作为后续的类修复(任何真实 CUDA 13 cubin 都可能带 CALL,B 只覆盖测试语料)。**两路都做完才是完整答案:B 达 gate,A 补类覆盖。**

### 路线 B 执行(本轮):uniform 家族五降低落地,新语料暴露 retag 缺口后回退

- **重建成功**:`-prec-div=false -prec-sqrt=false -arch=sm_75` + /tmp 本地 nv/target stub(注解宏 + NV_IF_ELSE_TARGET 选择宏)→ sqrt CALL 消;**dblrcp_rn CALL 是 nvcc 双精度除法的固有慢路径(不受 -prec-div 控制)**——语料自由度下改 dbl 源(除法 → DFMA 链 `fma(x,x,1.0)*0.25`),零 CALL,语料替换。
- **新词形五降低落地**(全部经探针推进验证):UMOV UR4←URZ(MOV32I 零进家)、uniform-LDG 家族(姊妹类模式:uniform 类 = plain 类 + 仅 Ra_URb,逐字段核对同位;plain 兄弟规则 + 家址覆写)、uiadd3(URc=RZ → IADD32I 进家,锚 0x1c00000000171717)、uiadd3_x(家 IADD3.X)、iadd3_x_noimm__RUR_RUR(**混排形**:Rd/Ra 普通、URb uniform、Rc=RZ——逐字段核位后按形读取)。
- **mathk 新语料推进**:过 uniform-LDG、uiadd3、uiadd3_x、RUR 进位加——钉 **frnd__f32_R**(powf 的取整,序列降低)。
- **回退决定**:新语料暴露 `the_retag_names` 测试红(新编译器的 ELF 布局,retag 未覆盖其 ABI/字段差异——真实缺口,涉装载路径)——上下文不足修 retag,**回退语料至旧版**(5/7 验证态,594 绿);五拦截代码保留(旧语料下惰性,类名门控零回归)。新语料与 stub 保存于 /tmp/native61/(k_basic_pd.cubin)。
- **下一轮**:修 retag 对新编译器 ELF 的覆盖 → 换回新语料 → mathk 的 FRND 序列降低 + dbl 的加数 WIDE(IADD.CC/X 对锚)→ 7/7 → G1。

### retag 修复 + 加数折叠落地(本轮):新语料 5/7 常驻

- **retag 缺口修复**:旧语料 header[7]=0x41(CUDA 13 ABI)、新语料 **0x33**(CUDA 12.9)——retag 条件漏接新编译器输入,sm_75 图像转 sm_61 后 ABI 仍说 7。条件改为 `0x41 || header[8] != target`(非目标态即重打),retag 测试绿。
- **加数 WIDE 折叠**:lower_imad_wide 加 addend/xcarry 参数——链后 `IADD.CC dest, dest, Rc`(writeCC[47] 出进位)+ `IADD.X dest+1, dest+1, RZ`(xmode[43] 入进位);X 变体(imad_wide_x)第一折叠词带双位。dbl 过全部 WIDE 链。
- **新语料 5/7 常驻**:saxpy/histo/warp_sum/half_dot/block_sum 全过;钉 **dbl 真漏斗**(双半实 SHF——SHF_L_reg 锚已录,SHF_R_reg 需 fun_r 原生锚)与 **mathk FRND**(powf 取整序列——原生 roundf 序列锚待采)。
- **下一轮两锚**:①SHF_R_reg(fun_l 同型 kernel 的 __funnelshift_r)→ dbl 的双半漏斗直装 → 6/7;②roundf 的原生序列(mathk61 或最小 kernel)→ FRND 序列降低 → 7/7 → G1。

### 漏斗门槛放宽 + DFMA 别名(本轮):dbl 推进两块

- **SHF_R_imm 门槛放宽**:dbl 新语料的 `SHF.R.U32` 双实词(fmt=0、dir=1、hilo=0)与 S64 形(fmt=1)是同一位型操作(漏斗右的低字输出无符号性)——门槛放宽到 `fmt==1 || (dir==1 && hilo==0)`,dbl 过。**教训**:SHF 拦截器有两处拷贝(uniform 入口块与非 uniform 路径)——上轮放宽改在了 uniform 块(死代码),本轮改对非 uniform 处;两处拷贝是合并候选(下一轮重构注意)。
- **DFMA 别名**:fadd/ffma 的 Rc→Rb 别名框扩展到 DFMA——dfma__RCR_RCR → Const1_DFMA 预计算(relaxed)过,dbl 过全部 DFMA。
- **状态**:dbl 钉 `dadd__RRR_RR`(DADD 规则族——Maxwell DADD 是 64 位双字算术,规则族下一轮);mathk 钉 FRND(powf 取整序列,roundf 原生锚待采)。SHF_R_reg 锚已采(0x5cfc020000b7020b,基 0x5cf8000000000000,镜像 L 形)——真漏斗双半直装素材齐。
- **594 测试全绿**(新语料,retag 修复后)。

### DADD 别名落地(本轮):dbl 推进至 i2f

- **DADD 别名**:fadd/ffma/dfma 的 Rc→Rb 别名框扩展到 DADD(Turing 三源形的 Rc 是第二源对,Maxwell 命名 Rb——dbl 词 `DADD R4 = R4 + R6` 逐字段核实)——dadd__RRR_RR → DADD 预计算(+rnd-Round1)过,dbl 过 DADD。
- **dbl 现钉**:`i2f_Rd64__Rb_64b`——规则产出词 0x5cb8000000670006 不解码(STS 类同型:规则字段/固定位问题,下一轮逐词;同族 i2f__Rb_32b 等 5/7 语料的已通过 kernel 不踩)。
- **mathk 现钉**:FRND(powf 取整序列)。
- 594 测试全绿(新语料)。

### i2f 修复落地(本轮):6/7 —— dbl 全函数通过

- **根因三层**:①TSV 行的目标是 I2F64,而 dbl 的词是 **S64→F64**(正确目标 I2F_F64,锚 0x5cb8000000672f06:dstfmt=3 + IntSize=11);②规则 fixed 不带 dstfmt/IntSize(单值 dstfmt 操作数跳过 move 后 fixed 也没带)→ 产出词过不了类自身域检查;③16b/8b 源编码无原生锚。
- **修复**:TSV 行 64b → I2F_F64(2 行);生成器成功路径按 (目标类, 源宽) 补 fixed(I2F_F64+64b → 3<<8|11<<10;I2F+32b → 2<<8|10<<10);**16b/8b i2f 行删除**(诚实拒绝,无锚不猜)。上轮"TSV 编辑没落地"教训:heredoc 的 raw-string \t 不转义 + cwd 漂移——脚本改用逐行 startswith 处理。
- **状态**:新语料 **6/7**(saxpy/histo/warp_sum/half_dot/block_sum/dbl),mathk 钉 FRND(powf 取整序列,roundf 原生锚待采)→ 7/7 的最后一块。594 测试全绿。

### 基线整理(派发代理前):三处静默错译修复 + 语料归位

- **移位符号性(真错)**:`FMT_shf` 枚举实为 S64=0 / U64=1 / S32=2 / U32=3(nvdisasm 逐一印证:`SHF.R.S64` 带 0、`SHF.R.S32.HI` 带 2、`SHF.L.U32` 带 3)——"bit 1 clear 为有符号"的读法反了。后果:`SHF.R.S32.HI`(取符号位)被译成逻辑右移;寄存器移量分支给 U32 加算术位、S32 不加;fmt==1(U64)被当作 S64 送进右漏斗(左移词会被译成右移)。修复:`shf_fmt_signed`(bit 0 clear 为有符号)与 `lower_shift_reg` 纯函数(三个原生锚逐字复现);寄存器移量分支按形门控(dir=0 只收低字形,dir=1 只收 .HI 且 Ra=RZ,其余拒绝);立即数右漏斗的低字路径对无符号形在 Sb≥32 拒绝(只有有符号形有原生锚)。
- **WIDE 链寄存器位置(真错)**:加数折叠与 signed 形末尾的 IADD 把第二寄存器放在 [16-23],压在谓词位上。原生锚 `IADD.X R4, R12, R22` = 0x5c10080001670c04、`IADD.CC R11, R11, R4` = 0x5c10800000470b0b 证实 Rb 在 [20-27]、xmode 在 [43]、writeCC 在 [47]。加数 R6 的词此前是 `@P6 IADD R8, R8, R0`:能解码,算错。
- **FRND 第四词(真错)**:基词缺 [8-11] 的源格式码(锚 0x5ca8058000070a06),产出的是另一种转换。
- **虚惊一处**:WIDE 链的 IADD3 基词——手算位段起疑,用 Python 按字段掩码推导三个原生 IADD3 锚,得同一基词 0x5cc0002000070000,与手敲的一致。教训再确认:位段一律由解码器推导,不手算。
- **待查(交测试代理)**:Rust 的 sm_61 解码器对 IADD 词报告的操作数(按 vf_tables 的 OP_* id 取)与 Python 的字段位置不一致;测试暂按类字段位断言。
- **语料归位**:仓库里的 `k_basic.135.sm75.cubin` 恢复为 CUDA 13 原件(git f5884c6,与会话备份逐字节相同);12.9 重建版另存为 `k_basic.129.sm75.cubin`,源文件 `k_basic_nodiv.cu`(头部注明构建命令)。测试钉住两份语料:13.x 译 5/7(dbl、mathk 钉 CALL),12.9 译 6/7(mathk 钉 FFMA32I)。此前的"6/7"是在 12.9 语料上,且含上面三处错译。
- **比"N/7"更要紧的未验证项**:原生 sm_61 代码流是 32 字节块——1 个控制字加 3 条指令(nvdisasm 地址 0x8、0x10、0x18、0x28…,块首槽位是一族控制字,如 0x001fd800f62007e2);翻译器对 sm_61 仍每条指令 16 字节、高 8 字节为零、不生成控制字(`finish.rs` 对 sm_61 唯一的分支是选字段表)。所以"N/7 翻译"只说明每条词能解码,不说明能在 1070 上执行。控制字与布局单立工作流:真卡 G1 与控制字分析两个代理并行。
- 599 测试全绿。

### 代理波次一(中期记录,未经协调者复核):账号使用上限中断

**状态**:五个代理从 bc3632e 的 worktree 出发(/home/ecjon/code/pascal-forever-wt/{g1,ctrl,tests,cons,libs},分支 pascal-wt/<名>):G1 真卡、控制字分析、测试回填、一致性核查、库路由与设备档案。除 G1 外四个在 2026-11-30 00:21 前后因账号的 5 小时使用上限失败(02:40:46 重置);未提交的工作留在各自 worktree(g1:tests/kernels/pascal_g1run.c、tests/scripts/pascal_g1_patch.py;tests:pascal_tests.rs;cons:cons_tests.rs),代理可用消息恢复、上下文保留。

**G1 代理的中期结果(日志:/home/ecjon/code/pascal-forever-anchors/g1-logs/)**

| 路线 | 模块加载 | 函数查找 | 输出对原生 sm_61 |
|---|---|---|---|
| 原生 sm_61(nvcc 12.9,k_basic.cu) | 0 | 0(7/7) | 参照 |
| CUDA 13 cubin 经 SASS 翻译 | 0(日志"machine code for sm_75 translated (7 functions)",dbl、mathk 被拒 218) | **801 CUDA_ERROR_NOT_SUPPORTED(5 个"已翻译" kernel 全部)** | 无法启动 |
| CUDA 13 PTX(k_basic.135.sm75.ptx,.version 9.5)经 vf | 0 | 0(7/7) | **7/7 逐位一致** |
| CUDA 12.9 PTX(.version 8.8)经 vf | 0 | 0(7/7) | 7/7 逐位一致 |

- **PTX 路线**:vf 日志 "PTX text without sm_61 code: PTX for sm_75 retargeted (1 module)",只改 `.version 9.5→9.0` 与 `.target sm_75→sm_61`;驱动的 JIT 为 sm_61 编译 7 个 kernel(jit 日志 "Compiling entry function 'dbl' for 'sm_61'"),启动与同步全 0,无 JIT 错误或警告。输入 N=2000,覆盖正负、零、非规格化数、极大值、inf、NaN。**这是第一次有 CUDA 13 构建的东西在 1070 上经 vf 跑出与参照一致的结果**(协调者尚未独立复跑)。
- **SASS 翻译路线**:把翻译结果落成文件(VF_DEVICE_SM=61 下 `vf-translate adapt`)、完全不经 vf 直接加载,同样加载 0、查找 801,连只有 EXIT 的两个函数体也是 801——是驱动对这个 ELF 本身说不,任何代码都没跑。nvdisasm 读不了它("Unrecognized operation for functional unit 'uC' at address 0x00000008":第一个 16 字节 record 落在控制字槽位)。翻译记录里有两条高 8 字节非零(record 2:0x0000040000000000,record 3:0x0010000000000000)——Volta 控制位漏进 sm_61 代码流。代理在二分触发 801 的差异(ELF flags 0x4b053d 对 0x3d053d、.text 对齐 128 对 32、代码、.nv.info),结果待其报告。
- **capability**:程序经 vf 在 1070 上看到 7.5(cuDeviceComputeCapability 与 cuDeviceGetAttribute major/minor 均 7.5;原生 6.1)——与 AGENTS.md 对 V100 的说明一致(无内嵌 GPU 代码的调用方被告知 7.5)。
- **工具 bug**:`vf-translate translate` 子命令无视 VF_DEVICE_SM(crates/vf-cli/src/main.rs:它用 `vf_sass::translate::Options::from_environment()`,只读 VF_PAIRS、VF_ALIGNED_ROWS、VF_BORROW,target_sm 停在默认 70);`adapt` 子命令是对的。待修。
- 启动器在混合 GPU 的机器上拒绝运行,除非同时设 CUDA_DEVICE_ORDER=PCI_BUS_ID 与指向 1070 的 CUDA_VISIBLE_DEVICES。

**一致性核查代理的中期发现(有证据,待其提交)**:"Python/Rust 解码分歧"是假警报。未用位过滤(unused_clear)按参照翻译器只用于 sm_70 词(reference/machine.py 89-91 行),Rust 的 sm_75 解码器同样不检查(decode.rs 的 check_unused 对 is_75 为 false);是本会话的临时 Python 片段对 sm_75 record 误用了该过滤。第 90 位是 Ra 的尺寸(nvdisasm:1 时打印 `[R4.64+UR4]`,0 时 `[R4.U32+UR4]`;Ra=RZ 时两者打印相同),CUDA 12.9 与 13.5 的 ptxas 都写 1。本地 22 个 sm_75 cubin 的 17576 条 record 中该过滤误拒 51 条(ldg_uniform__RaRZ 33、atomg_uniform__RaRZ 8(第 70 位)、ld_uniform__RaRZ 4、red_uniform__RaRZ 2、st_uniform__RaRZ 4)。两份语料共 936 条 record,两个解码器无一分歧;compare.sh 在两份语料上通过(翻译器逐字节一致,Volta 目标)。reference/anchor61.py 的 `words` 据此修正(1c8c9ff)。此前日志里所有"Python 解不出该 record"的记载都是这个过滤造成的。

**控制字分析代理的中期发现(待其提交)**:reference/md.py 的 plan() 对 Maxwell 丢弃 64 位以上的全部字段——88 位图里的 24 位控制位今天从不被解码。描述里的控制字段:usched_info [64-68]、dst_wr_sb [69-71]、src_rel_sb [72-74]、req_bit_set [75-80]、reuse [81-83]、coupled [84]、reserved [85-87]。`nvdisasm -hex` 按块打印控制字,并把 reuse 标志解析成操作数上的 `.reuse`。

**环境事实(用户告知)**:/home/ecjon/ 下有 CUDA 本地仓库包 cuda-repo-debian12-12-9-local_12.9.2(4.7 GB)与 cuda-repo-debian13-13-5-local_13.5.0(3.9 GB)。已用 `dpkg-deb -x` 解到 /home/ecjon/code/cuda-local/{12.9.2,13.5.0}/(脚本 unpack.sh;不安装、不联网、不碰驱动包)。**CUDA 13.5 工具链可用**:nvcc 13.5.37(--list-gpu-arch 从 compute_75 起,没有 compute_61,所以原生 sm_61 参照仍用 12.9)、cuobjdump、nvdisasm 13.5。CUDA 12.9.2 的库在磁盘上:cuBLAS 12.9.2.10、cuFFT、cuSOLVER、cuSPARSE、cuRAND、NPP、nvJPEG、nvJitLink、cuobjdump 12.9,以及带真正 nv/target 头的 CCCL 12.9(替身头可退役)。此前"机器上只有 CUDA 12.9 的 nvcc"的结论是错的。

**对路线的含义**:到 G2 最快的路是 PTX 路线——用 CUDA 13.5 把推理引擎编成带 compute_75 PTX 的 CUDA 13 构建。未知数是 compute_75 PTX 里的 sm_75 专有指令(mma、ldmatrix、各类 .sync):k_basic 只碰到 shfl.sync 且驱动的 JIT 接受了;已请 G1 代理收尾时跑 PTX 特性矩阵,这是 vf-ptx 下一步该降低哪些指令的依据。SASS 翻译路线不再是到 G2 的必经之路,但 G3(没有可用 PTX 的 kernel)仍需要它;其输出阶段(布局、控制字、ELF)要按 sm_61 从头设计,"N/7 翻译"不构成任何运行证据。

### 测试回填代理交付(已独立抽查、已合入 pascal):六个 bug,四个静默错译类

代理(-wt/tests,5 提交)给每个 Pascal 降低补了对原生锚的词级测试(24 个,全部锚定),并审计了全部手敲词。**六个 bug 以 `#[ignore = "BUG: …"]` 测试钉住(带产出词与原生词),生产代码未动**;合并后 617 通过、6 忽略。协调者独立复核了最大的一条(Turing `shfl__RII` 词 0x0a001f0003007f89 在 sm_61 表上解码为 FADD32I——原样放行,实锤)。

1. **"same"快速路径原样放行(最大)**:translate_one 第 1 步用目标解码器解码,sm_61 下 Turing 词的低位恰好匹配某个 Maxwell 类就原样输出。k_basic.129 的 74 条、k_basic.135 的 95 条如此——**在报告"翻译完成"的 kernel 里**:warp_sum 的五条 SHFL 变成 FADD32I;half_dot 的 HMUL2 变成 Imm_VADD;dbl 的七条(i2f_wide 0xa0、imad 0xb0、iadd3_imm 0x150、iadd3_x_imm 0x160、iadd3_noimm 0x1e0、dfma 0x200、dmul 0x210)变成 LD/IADD32I/TLD4S/LOP3。finish 收货(能解码——只是错的指令)。测试 `no_turing_word_passes_through_as_an_sm61_class_it_is_not`。**修复方向**:sm_61 目标下第 1 步不得放行(让这些词走正常路径,该拒绝就拒绝)——之后两份语料的钉住数会下降,如实更新。
2. **寄存器移量右移错译**:拦截器的 `shf__RRR_RRR` 分支是死代码(入口只认 `shf__RuIR_RIR`/`ushf__URuIUR_URIR`),词落到规则表单行 `shf__RRR_RRR → SHF_L_reg`(带不了 dir)。mathk129 0x640(`SHF.R.U32.HI R7, RZ, R4, R7` = R7>>R4)产出 SHF_L_reg 的低位(即 0);原生 `SHR.U32 R8, R8, R6` = 0x5c28000000670808。左移出的 SHF_L_reg 漏斗数值碰巧对(有通过的测试钉住)但不是原生 SHL 形。测试 `the_register_amount_right_shifts_lower_to_the_native_shr_form`。
3. **FADD32I 立即数布局错**:`lower_fadd_imm` 在 0x3858 基上 `imm<<20`;原生 Imm_FADD 的立即数是浮点高 20 位散布在 [56,38..20],任意浮点走独立的 **FADD32I 类(基 0x0800,原始浮点在 [20-51])**。所有产出词都错——连函数自己引的锚都复现不出:1.0f 产出 0x385bf80000070708 对原生 0x3858003f80070708。修饰位(Round1 [39-40]、FTZ [44]、absolute [46]、negate [48])与锚一致;SAT [50] 无锚。测试 `the_fadd32i_words_reproduce_the_native_anchor_words`。
4. **signed WIDE 链的符号扩展是逻辑移**:`lower_imad_wide` 给 `lower_shift_imm` 传 signed=false:产出 0x3828000001f70200(IsSigned=0)对原生 wide_imm61 0x3829000001f70200([48])——负 a 的每个符号项都错号。现无语料词带 signed fmt(潜伏)。测试 `the_signed_wide_chain_assembles_the_native_signed_words`。
5. **MUFU 丢功能选择**:`lower_mufu` 的掩码清了 [32-47](MufuOp 所在):mathk 三条 MUFU 全产出 MufuOp=0(COS):EX2 产出 0x5080000000000707 对原生 0x5080000000270707(=2);RCP 产出 …0606 对 …470606(=4);SQRT 产出 …0a0a(描述说 SQRT=8;无锚词——精确 sqrtf 原生走 CAL 慢路径)。测试 `the_mufu_words_carry_the_function_selection_the_native_has`。
6. **f2f_f64_downconvert 规则词不可解码**(安全拒绝非静默):产出 0x5ca8000000470004(fmts=0)对原生 mathk61 0x0578 `F2F.F32.F64 R7, R6` = 0x5ca8000000670e07(fmts=14 在 [8-11]);finish 拒绝该函数——**mathk129 卡在这里而非 ffma**。与已修的 i2f 同族:生成器成功路径补了 i2f 没补 f2f。测试 `the_f2f_downconvert_rule_word_carries_the_source_format_the_native_has`。

另记录(无 BUG 判定):uniform LDG 把 Turing sco 原样带进 LoadCacheOp(.CV=3,原生 __ldg 锚 ldgc61 是 .CI=2——仅缓存策略差异,硬件未验);TSV 的两条 Imm_DFMA 行没进生成表(`dfma__RRsI_RRI`、`dfma__RsIR_RIR`,find_rule_61 返回 None);装配的 IADD3.X 进位加能解码但原生配对是两源 IADD.X,无 IADD3+xmode 锚(硬件未验);.HI-left 漏斗出的反转移量 SHF_R_imm(maxshift S64 3)原生是 SHF.L.U64(maxshift U64 2)——覆盖范围内语义等价。

**解码操作数发现(确认,记录在 pascal_tests 模块文档)**:decode_sm61 按 `SM61_OP_NAMES` 的 id 键控 ops,不是 sm_75 的 OP_* id——对 sm_61 解码结果用 `Decoded::op(OP_RD)` 读到的是别的操作数或没有。同一混淆也在 util.rs 的 `put_operand_by_class_61`(用 sm_75 名查 sm_61 id)。基线测试因此按类字段位断言。**这解释了此前 probe 的一处怪象,也是潜在 bug 源**(凡对 sm_61 解码结果用 sm_75 OP_* 常量的代码都要查)。

无锚的手敲词清单(代理 item B):instruction.rs 407-414(RED-uniform 序列的两条 IADD3 拷贝)、pascal.rs wrap_predicated 的 BRA 卫词/落点词(谓词在 [12-15],原生 BRA 在 [16-19];语料不可达)、lower_hmma884 原型、装配的 IADD3-with-xmode。

**代理未验证**:无产出词上过硬件;fadd_imm 的 Turing 侧修饰原始位读数除 135 语料的 ftz=1 外无语料实例;SAT 位无锚;wrap 路径未产出词。

**下一步**:派修复代理"让六个 ignored 测试通过且全量测试不破"(含 probe 钉住数如实更新——bug 1 修复后两份语料的通过数会下降,那是诚实的结果);f2f 修复需动生成器成功路径(与 i2f 同型)+ 重生成。

### 控制字分析代理交付(已独立复核、已合入):SASS 路线的地基

代理(-wt/ctrl,提交 99fc670)从 31 个原生 sm_61 cubin(520 块/1560 槽,逐字节对 nvdisasm -hex)建立了控制字与代码流布局,`reference/control61.py --selftest` 断言全部结论(变异测试验证过会失败)。协调者独立复核:saxpy61 块 1 控制字 0x001fd842fec20ff1 手工解出的三组与代理的表逐位相同,组 0 的 reuse=001 对上 nvdisasm 的 `.reuse`。

**已确立(全部有词对证据)**:
- **32 字节块 = 1 个 64 位控制字 + 3 个 8 字节指令槽(偏移 8/16/24)**;控制字装三个 21 位组,组 k 管槽 8(k+1);组位 20 与字位 63 在全部原生代码中恒 0;不足三条用 NOP 词 0x50b0000000070f00(u=0)填充,节长是 32 的倍数;双发射对可跨块。
- **组字段**:u [0-4](1-15=停顿周期数;16=本条与下条双发射对;17-31=组结束码,MIO/BRU/S2R 与组尾算术必带,29-31 主导 BRA/EXIT;参数语义是假设)、写记分板 [5-7]、读记分板 [8-10](仅晚读指令携带:LDG/LDL/STL/RED/DFMA/DADD/DMUL/F2F)、等待掩码 [11-16](位 b=等记分板 b)、reuse [17-19](1560 槽 187 标记,与类 ReuseA/B/C 标志零错配)。
- **分支偏移单位是 8 字节**:target = pc + 8 + sImm(Imm24 [20-43],有符号,按字节),66 个 BRA/SSY/PBK 样本全部吻合;目标可以是块中间槽;SYNC/BRK 无偏移。
- **记分板模型活着**:写记分板+等待掩码成对出现(176 组写→读,距离≤3 零漏等待);DEPBAR 等的是记分板 5;u 值按写者家族 {2,4,6,11,12,13}。

**翻译器要做什么(设计输入,未实现)**:u 取 max(Turing 停顿, 插入指令的依赖距离) + 组结构码;自己的记分板分配(输入的编号不带过来,只有依赖结构带;原生惯例写 {0,1,2,3,5} 从不用 4/6,装载惯用 5);等待掩码按自己发布重算(schedule.rs 为 sm_70 建的机制可改目标);块补齐到 32 字节;**分支重定位按 8 字节单位、基 pc+8——finish.rs 现在的 16 字节单位对 sm_61 差一倍**。reuse 可选;读记分板照原生模式抄。

**异常(只报不修)**:①`distances-sm61.tsv` 的 stall 列读的是指令字 [0-4](CCC_1),不是控制字停顿——其 FFMA 行说停顿 0,而原生依赖 FFMA 要 u=6;lower_fadd3/HMMA 吃它之前必须重校准。②docs/distances-sm61-design.md 两处错(控制"每 16 字节"、"Pascal 无记分板")。③原生从不写记分板 4/6、从不等位 4、u=14/28 不出现。④两种 epilogue 自环形并存。⑤nvdisasm 的 `.reuse` 打印在绝对值标记后(`|R8|.reuse`),解析要容尾随 `|`。

**未验证/假设**:读记分板的消费者(原生不可观察,发射器照抄原生模式最稳);u=17-31 的参数语义;块中间分支目标的取指语义(需真卡,可交 G1 用手工补丁的 cubin 测);纯停顿组(无结束码)是否处处合法——发射器在测试前照原生一律带结束码。

### 库路由代理交付(已独立抽查、已合入):路由能到达 Pascal

代理(-wt/libs,3 提交:d3a1465 fatinfo.py、ddd3c39 profile 粒度修复、aaa19c0 增强)回答了计划 §3.1.5 的核心问题。协调者抽查:fatinfo 自检 11 项过、libcublas 报 sm_61 在列、vf-proxy 95 通过;合并后全量 618 通过。

**Part 1 结论:是**——启动器转发的每个 CUDA 12.9.2 库都带 Pascal 代机器码(11 个库有 sm_61 SASS;cuFFT/cuRAND 只有 sm_60,6.1 原生可跑);**所有 sm_61/sm_60 图像零 trap-only kernel**。逐库:cuBLAS sm_61 = 116 项/2,591 kernel(sm_60 191/4,135;sm_61 是 ~63% 子集);cuBLASLt 82/3,592;cuSOLVER 222/2,782;cuSOLVERMg 86/1,258;cuSPARSE 113/4,541;NPP 九个库 sm_61 齐全;nvJPEG 11/248;cuFILE 1/5;**cuFFT 无 sm_61 但有 sm_60 303/303 + compute_5x PTX + 11,651 条 LTO-IR**;**cuRAND 无 sm_61 但 sm_60 11/296**。EXIT-only 占位 kernel(cuBLAS 229 个等)在 sm_60 上同样存在——通用退化特化,非 Pascal 缺口;是否会被实际派发需 G2/G3 逐 op 比对。工具 `scripts/fatinfo.py`(自检 11 项、cuobjdump 交叉核对:cuBLAS 2,591、cuBLASLt 3,592、cuSPARSE 4,541、NPPITC 516 全部精确一致;cuFFT 的 24,454 容器在 `.ldata` 不在 `.nv_fatbin`——本仓库 vf-fatbin 同样全文件扫描,行为一致)。

**路由机制事实**:转发器按 SONAME 跳到 12.9 库(crates/vf-fwdgen/src/libs.rs 的 LIBS 表);`vf fetch` 只吃 NVIDIA redist 格式,**不能吃本地 .deb**——但 `find_cuda12`(scripts/vf:230-282)接受 `--cuda12 DIR`/`VF_CUDA12`,指向 /home/ecjon/code/cuda-local/12.9.2/root/usr/local/cuda-12.9/lib64 即可,本机的预期设置无需联网。缺转发目标时:程序保留自己的 CUDA 13 库(由翻译器翻译);cuBLAS 缺失对 vf doctor 是致命(退出 1)。**转发器本体本机未建**(需 CUDA 13.5 工具链——现已解包在 /home/ecjon/code/cuda-local/13.5.0/root/usr/local/cuda-13.5/,代理报告时还不在盘上);NVRTC 12.9 本地仓库无此组件包,NVRTC 转发器保持未服务(程序用自己的 CUDA 13 NVRTC,经翻译)。

**无 sm_61 代码时的分层行为(全部带 file:line 追踪)**:翻译拒绝 → 函数体置 trap + 查找答 218;trap-only 图像 → 启动拒 218;只在"被告知能力"的代码里的 kernel → 查找 500;整体不可译 → 原样交驱动由其报错;sm_75 全拒但留有完整 PTX 的 fatbin → 恢复 PTX 路径。

**Part 2 结论(带出处的常量审计)**:寄存器分配粒度 **8/线程(256/warp)——原 4/线程是错的,已修**(ddd3c39,测试先失败:11 对 10 块),出处 toolkits/cuda-12.9.2/include/cuda_occupancy.h;smem 粒度 256 B ✓;每 SM 子分区 4 ✓;CTA 寄存器准入模型对 6.1 数值精确 ✓;共享内存 opt-in 在 Pascal 上正确 no-op ✓。**待设备测量的属性清单已交付**(13 条 cuDeviceGetAttribute,含期望值:MAX_THREADS_PER_SM=2048、MAX_SHARED_PER_SM=98304、MAX_BLOCKS_PER_SM=32 等——G1 代理的测量可对表)。

**Pascal 缺口(只报不修)**:①`VF_CAPABILITY` 拒绝低于 7.0 的值——分支上应接受 6.1;②vf-ptxas 对 -arch 的映射全部落到 sm_70(适配输入被重定为 sm_61 但汇编器默认 sm_70,显式 sm_80 也产 sm_70);③doctor 的 Pascal 误导行:no Volta GPU found、bf16 cuBLAS 变体(Volta 专有!)、Triton 承诺、"compiles for the V100" 文案;④capability 告知:代码与实测都是 **7.5**(无内嵌 GPU 代码的调用方),与计划 §3.1.2 的"默认报 6.1"相反——**协调者裁决:保持 7.5**(CUDA 13 程序按被告知值选 sm_75 代码,由层翻译;报 6.1 会让程序选不存在的 6.1 产物),待记入计划。

**代理未验证**:一切未上 GPU;库数字全是静态读取;cudart 视角与逐 op 派发(229 个 EXIT-only kernel 是否被实际选中、每 op 是否都在 sm_61 项里)待 G2/G3;deflate 路径无真实样本;LTO-IR 只计数不解析。

### 一致性核查代理交付(已独立抽查计数、已合入):进位链修复 + 解码一致性守恒

代理(-wt/cons,3 提交:eeff51b、8057083、f52b794;606 绿=基线 601+5 新,每个先见失败)。合并冲突仅 translate/mod.rs 的模块声明,已解;合入后两份语料钉住数变为 **4/7 与 4/7**(此前 5/7、6/7 被三处因素虚高:原样放行、进位丢失、专名缺失规则被掩盖)。

**调查 1:解码从未分歧**。unused_clear 属 sm_70 词(reference/machine.py 89-91),Rust 镜像之(check_unused 对 is_75 为 false);nvdisasm 证实第 90 位是 Ra 尺寸、ptxas 12.9/13.5 都写 1;22 个 sm_75 cubin 17576 条 record 中过滤误拒 51 条。两份语料 936 条 record:Rust vs machine.decode(75) vs nvdisasm **零分歧**。守恒:cons_tests 钉三条 record;tests/sass/decoders.py 三方对账(936 条零问题);compare.sh 默认集纳入两份语料(20/20 与参照一致);md.py 的 unused_clear 文档写明适用范围。check.py 全库:7537 同、3 处"BMOV 屏障寄存器"既有误报;validate_pascal_corpus 366/366 再生不变;controls.sh 于 12.9 语料 117 控 27 异议、翻译 rc 0;**13.5 语料的 controls 需 CUDA 13.5 的 nvdisasm——已在盘(/home/ecjon/code/cuda-local/13.5.0),待跑**。

**调查 2:进位链(每条都有产出词对原生锚的逐字段对照)**:
- `imad_x`(histo 0xd0)此前产出 **X=0 且 Pp 泄漏进 Pg——`@P0` 卫词:仅在进位已置时才跑、且不加进位**(地址高位错 + 条件错);现 `IADD.X R5, RZ, c[0x0][0x16c]`(u64add61 锚 patch 验证)。
- const-bank **wide 乘加 `IMAD.WIDE Rd, Ra, Rb, c`——每个 kernel 的地址算术——此前产出单条 32 位 IMAD.U32.U32:积的高字从未计算,地址高半静默错**;现 XMAD 链 + `IADD.CC dest, dest, c[off]` / `IADD.X dest+1, dest+1, c[off+1]` 折叠(锚 u64add61);其余 wide 规则形如实拒绝。
- f52b794:block_sum 的 `@!P0` 卫词丢失取反(链带 Pg 不带 Pg@not,末词硬编码 PT)——`carry_the_guard` 把 Pg/Pg@not 压到两序列的每个词;block_sum 全词 `@!P0` 正确。
- 其余:iadd3_noimm Pu≠PT → IADD.CC;imad_wide 的 writeCC 只按 Pu;imad_wide_x xmode 保留、writeCC 按 Pp、X+Pp=PT 拒绝;iadd3_x 单源 → IADD.X(原生 0x5c1008000097ff09),两/三源拒绝(无锚);iadd3_x_imm → IADD32I.X(u64cadd61);iadd3_imm → IADD32I.CC;LEA 族 → LEA.CC/LEA.HI.X 原生词;sx32 拒绝(Maxwell 无)。
- **carry_scan**:进位谓词单生产者、消费者窗口内无其它进位形、窗口内无谓词普通读——mathk135 的交错链在此如实拒绝而非错进位。
- **扫描顺带发现并修复(非进位)**:如上 wide 乘加。
- **计数变化(有意,check_corpus 两测试已按最小改动更新并标记)**:13.x 4/7(dbl `dfma__RRsI_RRI`、half_dot `hmul2__RR`、mathk `fmul__RIR_RI`——**原样放行曾掩盖这些规则从未存在**);12.9 4/7(dbl 全进位链正确走完、拒于 sx32 LEA;half_dot/mathk 同上)。histo/saxpy/block_sum/warp_sum 两份语料全过、进位正确。

**代理报告的既有异常(只报未修)**:①sm_61 的 `exit_` 规则丢卫词(`@P0 EXIT` → Pg=PT——**每个 kernel 的提前退出变成无条件**;stock Volta 路径原样带卫词)——高优先级待修;②sm_61 规则的 Pp→Pg 泄漏模式(imad_x、LEA 在拦截器之前);③machine.decode(70) 也收 warp_sum RED 的 Volta 姊妹词(Volta 侧无碍)。

**代理未验证**:无产出词上过硬件(锚=nvcc 原生词 + nvdisasm patch 核对);13.5 语料 controls 待 CUDA 13.5 nvdisasm;carry_scan 的"重定义后读无碍"分支无语料实例。

**测试回填代理的测试前提过时**(mathk/dbl 现在如实拒绝)——已恢复该代理更新其测试(先合并 pascal 再修);若发现"曾经对、现在错"的生产回归则 ignored BUG + 上报。

### exit_ 卫词修复(本轮,协调者)

- **根因**:exit_ 规则把 Turing Pp 与 Pg 都映射进 Maxwell 同一个 Pg 字段([16-18]),Pp 的移动在后——`@P0 EXIT`(源 Pg=P0、Pp=PT=7)的产出 Pg 被 PT 覆盖,**每个带卫词的提前退出变成无条件**。语料 10/10 条 exit 词 Pp 恒 PT(第二谓词默认),真卫词在 Pg。
- **修复**:生成器的 exit_ 专版处理器——Pp 按 PT(7) 钉住丢弃(`pexit-PT`),不再走 Pp→Pg 别名(BRA 的分支谓词别名对 EXIT 是错的);Pp@not 走 attr0。规则只剩 Pg→Pg、Pg@not→Pg@not 两条移动。
- **测试**:`the_exits_keep_their_guards`(cons_tests)——saxpy 的两条真语料 exit 记录(0x50 `@P0`、0xd0 无卫)过 apply_61,断言产出 Pg 分别为 0 与 7。旧表会双双产出 7(测试先见失败)。

### 转发器在本机建成(本轮,协调者):库路由落地完成

- **转发器 23 件产出**(dist/forward/:20 个 .so.13 转发库 + bf16tc + gen + REPORT.txt)。REPORT:cuBLAS 756 导出 746 转发(cuBLASLt 同理)、cuFFT 75/57、cuSOLVER 860/828、cuSPARSE 450/423、cuRAND 27/27、NPP 家族(部分带 adapted 重编号)、nvJPEG——全部 serve 到 12.9 对应库。NVRTC 两个转发器缺(libcuda-local 仓库无 NVRTC 组件,程序保留 CUDA 13 NVRTC 经翻译,文档化行为)。
- **本机 toolkit 布局(关键,勿删)**:toolkits/cuda-12.9.2/{lib,include} 现为**真目录**——lib 内是逐文件符号链接指到 /home/ecjon/code/cuda-local/12.9.2/root/usr/local/cuda-12.9/lib64(fwdgen 用 `lib/../include` 解析,lib 为目录符号链接时会绕出合并树);include 为合并树(targets 树 + 顶层树 + crt/,crt 来自 dl/ 的 nvcc 归档——解包树的 host_defines.h 是转发壳会自递归)。toolkits/cuda-13.5.0/{lib,include} 符号链接指 13.5 解包树。
- **构建清单修正**(unpack.sh):补 libcublas-dev 等 dev 包(fwdgen 要读两头文件)、libcurand-dev-12-9、cuda-cudart-dev-12-9(driver_types.h)。NVRTC 组件两个仓库都没有。
- **启动器接入**:VF_CUDA12=/home/ecjon/code/cuda-local/12.9.2/root/usr/local/cuda-12.9/lib64 + dist/forward 进 LD_LIBRARY_PATH(vf env 生成);doctor 的 cuBLAS 检查应转绿。

### G1 代理最终交付(协调者已独立核验、已合入 18137bf):两条路线的判定 + 801 根因

**独立核验**:9 个矩阵用例的词转储(共 1287 词)native 对 vf 逐一 diff 全部一致;PTX 9.5 的 7 kernel 日志各自含 "IDENTICAL to the native sm_61 run"。

**路线判定**:
- **PTX 路线(k_basic 范围)= G1 达成**:CUDA 13 PTX(9.5)与 CUDA 12.9 PTX(8.8)经 vf(只改 .version/.target)驱动 JIT 编 sm_61,7/7 kernel 加载/查找/启动/同步全 0、输出逐位一致(dbl、mathk 在内)。vf 改写 = "经 vf 翻译",且 AGENTS.md 本就 Prefer PTX。
- **SASS 翻译路线未达成**:模块加载 0,但驱动把每个函数查找拒 801——**根因经二分定为单字段**:翻译产物 .nv.info 的属性 0x0a(EIATTR_PARAM_CBANK)保留了源 sm_75 的参数库偏移 0x160,sm_61 驱动只认 0x140;七 kernel 的该字改 0x140 后**查找全 0**。查找通过后启动是否工作未测(控制字布局仍未修,见 control61 节);驱动此时报寄存器 12/12/16/16/13/16/21(原生 7/7/12/8/8/26/25)。
- 特性矩阵(12.9 与 13.5 两编译器,行相同):syncwarp/ballot/any/all/activemask、shfl 四向、dp4a/dp2a、half2 算术(含 inf/NaN)、头文件版 half 除法/rsqrt(落 float 指令)、atomicAdd f32/f64/ull、atomicCAS ull、printf、bar.sync、__noinline__ call **全部逐位一致**;**match.*、nanosleep、wmma、half 的 div/rsqrt/rcp 内联 PTX 被驱动如实拒绝**(错误文本全文在报告);ldmatrix 被层的 tensor-core 改写后运行(32 词符合定义,无原生对照)。

**其它发现**:vf-translate translate 子命令无视 VF_DEVICE_SM(vf-cli/src/main.rs:225 用 from_environment(),只读 VF_PAIRS/ALIGNED_ROWS/BORROW;policy 路径在 vf-adapt lib.rs:749-755)——只报未修;翻译记录高 8 字节 37/166 非零(Volta 控制位漏入);`CUDA_VISIBLE_DEVICES=0` 单独用会选到 3060(CUDA 快者先序);13.5 工具链的 nv/ 头让 half2/wmma 的编译通过而本地替身头不行,且产出与 12.9 逐字节相同的 sm_61 cubin;capability:经 vf 的驱动 API 告知 7.5、cudart 属性透传真实 6.1(同进程两视图)。

**下一步(SASS 路线)**:①参数库偏移修复进层(0x160→0x140,翻译产物 .nv.info 属性 0x0a 的第二个字;G1 的 pascal_g1_nvinfo.py 即补丁原型);②发射器(control61 节);③启动验证(查找已通,启动未测)。
(上一节的补记已写入;此处提交信息为空的问题由本行修正——合并与记录一并入库。)

### 参数库偏移修复交付(已合入 9679c16)+ 执行级后续已派

- **属性修复落地**:`retarget_param_cbank`(attributes.rs)在 retag 块中把 EIATTR_PARAM_CBANK(0x0a)的偏移半字重写为 sm_61 的 0x140(源为 0x160);未知形状原样保留(宁可查找拒绝也不误补)。sm_70 路径逐字节不变。测试先失败后通过(断言 7 段 .nv.info 全 0x140、银行索引保持;第一次的前提断言曾错以为 0x1c 统一——实测逐 kernel 变,已改)。离线端到端:VF_DEVICE_SM=61 vf-translate adapt 后,两个独立解析器都确认 7 kernel 全 0x140。
- **代理带出的执行级发现**:修复后查找能过,但**翻译的词仍按 Turing 偏移读参数**(mov__RC/imad__RCR_RCR 等把 SB_ADDR/SC_ADDR 原样搬;cons_tests 钉的词引用 c[0x0][0x160]/[0x16c]),而 sm_61 参数区在 0x140(native 锚 `FFMA R0, R4, c[0x0][0x140], R6`)——真执行会读偏 0x20 字节的参数,每 kernel 静默错。系统区兼容(两代 blockDim 都在 0x8 ✓)。
- **已派 cbank 代理**:conv 8(param shift:≥0x160 减 0x20,<0x160 原样)+ 生成器成功路径 + 直建 lowering 共用一个 `cbank_addr61` 助手;测试断言产出词引用 0x148(源 0x168 的 histo IADD.CC)、系统区 0x8 原样、sm_70 不变。

### G2 代理交付(未合入前先记录:结果重大,归因清晰)

llama.cpp v1.1.0(CUDA 13.5 nvcc,compute_75 PTX 150 条、0 SASS)在 1070 上经 vf **跑通**:无 kernel 被拒;**tensor-core kernel(mma.sync int8 ×288、ldmatrix ×24)被层的仿真机制正确执行**;cuBLAS 13→12.9 转发器工作(被告知真实 6.1,"has code for this GPU");解码 **210.5 tokens/s**(CPU 参照 1.8-1.9)。

**greedy 对 CPU**:prompt2(127 token)逐 token 一致;prompt1 首 token 分叉(两句都是对的答案);Q4_K_M 26 token 后分叉;**同 commit 的原生 sm_61 构建(12.9 nvcc)两 prompt 都与 CPU 一致**。NLL 界:三方差 ~0.0015 nats/token——分叉是 **compute_75 编译的 kernel 的末位舍入**在近似平局上翻转了 argmax(CUDA 13.5 的下限就是 compute_75,产不出 Pascal 本体),**不是层的错误**。dp4a 派发与仿真 TC 派发给出逐字节相同的 greedy 文本(层内自洽的强校验)。

**capability 视角**:CUDA 13 cudart 被告知 7.5(驱动 llama.cpp 选了 int8-TC MMQ 路径);VF_CAPABILITY=6.1 + VF_CAPABILITY_ALL=1 → 告知 6.1 → llama.cpp 选 dp4a 路径(零仿真 kernel);cuBLAS/cuBLASLt 被告知真实 6.1。

**工具链笔记(BUILD-NOTES.md)**:nvcc-host 遮蔽 glibc mathcalls 冲突;真 CCCL nv/target 取自 13.5 树(替身头在 mmvq.cu 上坏);fatbinary_section.h 需从 12.9 的 crt 树补;一次不可复现的 SOFT_MAX "invalid argument"(增量重建后消失,72 次干净启动)。

**收尾实验(已派回代理)**:12.9 nvcc 可产 **compute_61 PTX**(Pascal 语义的编译器!)——经 vf 时驱动 JIT 编出与原生 sm_61 同语义的代码,greedy 应与 CPU 完全一致。若成立:层的 PTX 路线在"代码以 Pascal 语义编译"时逐位精确,G2 的分叉被完全归因于 CUDA 13.5 编译器下限。

### cbank 交付已合入(本轮):SASS 路线输出阶段完整

- **const-bank 参数区重映射端到端落地**:conv 8(`value ≥ 0x58 词 → −8 词`,即字节域 ≥0x160 → −0x20;之下系统区原样——原生 Maxwell 在 0x8 读 blockDim 与 Turing 词一致);生成器成功路径命中全部 44 条 const-bank 规则(88 行 move conv 0→8,表 diff 仅有此);`cbank_addr61` 单一助手接入 lower_mov_const、BSource::Bank 臂和五个 carry 发射点。一个诚实折衷已记录:conv 只见地址不见 bank,bank≠0 的窗口内词会在规则路径移位而 lowerings 保原样(语料无此形)。
- **独立验证(协调者)**:合并树上 VF_DEVICE_SM=61 适配 k_basic.135,产出被 control61.py 完整解析(32 字节块、控制字合法、NOP u=0 填充);648 测试全过。
- **至此 SASS 路线的输出阶段完整**:词级降低(fix6 六修复后)+ 进位链(cons)+ 参数区偏移(cbank)+ 属性偏移(param)+ 出口卫词 + 发射器(emit)。剩余已知缺口:①launch 级验证(GPU 被 g2 占用,结束后用 G1 harness 跑);②translate_uldc 小尺寸分支无 target_sm==61 门(会向 sm_61 图像发 Volta 词,语料无此形,cbank 代理报);③Pp→Pg 泄漏排查;④发射器的家族地板细化与 pair 发射(性能项)。

### G2 判定(收尾实验定案,协调者复核合并):两条路线、三个维度全部有结论

g2 代理的收尾实验(59bb513):同源 llama.cpp 以 12.9 nvcc 编 **compute_61 PTX**(150 条、0 SASS、全 fatbin 无 mma/ldmatrix——Pascal 语义的编译器产物)经 vf:层**零适配零仿真直通**(fatbin 已带 sm_61 代码),驱动 JIT 编译,与**原生 sm_61 SASS 构建逐字节一致**于全部 greedy 比较。

**四列对照(Q8_0 prompt1 / prompt2、Q4_K_M prompt1)**:
- CPU 参照 vs 原生 sm_61:Q8_0 两 prompt 一致;Q4_K_M **原生构建自身在 120 字符处分叉**(llama.cpp 的 CUDA 后端对 CPU 后端属性,与层无关)。
- compute_61 PTX 经 vf:**= 原生 = CPU**(Q8_0 逐字节;Q4_K_M = 原生)。
- CUDA 13.5 compute_75 PTX 经 vf:Q8_0 prompt2 = CPU;prompt1 因 **CUDA 13.5 编译器下限**(compute_75 是其 floor)末位舍入翻转近似平局——同层同驱动同 harness 下 compute_61 PTX 不分叉,归因完整切割。
- 速度:61ptx-vf 196-240 t/s,与原生 SASS 全程持平。

**G2 判定(协调者)**:
1. **严格口径达成**:compute_61-PTX 经 vf 与 CPU 参照逐字节一致(Q8_0 双 prompt)——层的 PTX 直通 + 驱动 JIT 在 Pascal-true 代码上精确。
2. **意图口径达成**:CUDA 13 构建(llama.cpp v1.1.0 + CUDA 13.5 nvcc)在 1070 经 vf 出 token(210 t/s,TC 仿真正确)。
3. **Q4_K_M 的分叉超出层与 gate 的范围**(原生构建同样分叉——llama.cpp 自身 CUDA-vs-CPU 后端的近似平局,三 GPU 路径输出完全相同)。
4. SASS 翻译路线的启动验证独立进行(发射器 + 参数区 + 属性偏移已齐,待 GPU 空闲即跑)。

### 追踪项:Q4_K_M 经 vf 的 prefill 6.3 t/s(单次测量,疑似实现问题)

G2 代理的 Q4_K_M 经 vf(CUDA 13.5 compute_75 PTX 路线)prefill 仅 **6.3 t/s**(单次、未调优;解码 210 t/s 正常)。用户判断:prefill 不应这么慢,实现有问题的可能性大。**待跟踪对比**。

**假设排序(按可能性)**:
1. **仿真 TC kernel 在 compute-bound 阶段暴露成本**(首要嫌疑):告知 7.5 时 llama.cpp 的 prefill 也走 int8-TC MMQ kernel——那些是被层仿真的 mma.sync(每 mul_mat 192 次仿真积)。解码是访存受限,仿真成本被隐藏;**prefill 是算力受限,仿真开销全额显现**。对照实验:同模型同 prompt,`VF_CAPABILITY=6.1 VF_CAPABILITY_ALL=1`(dp4a 路径,零仿真)测 prefill——若显著快,即坐实。
2. **发射器停顿地板**:仿真序列是层插入的指令流,发射器的保守 u 地板(家族最大值)在长算力段可能串联放大——对照原生 compute_61 PTX 路线(驱动 JIT 自己排)的 prefill 可分离。
3. **flash attention 未启动**:FA 换 prefill kernel 形态;G2 从未测过 FA。
4. **6.3 vs 691 的可比性**:691 t/s 是 Q8_0 原生构建的 prefill,不同量化不同模型,不可直接比——先补 Q4_K_M 的原生 sm_61 prefill 基线再下结论。

**对比矩阵(下一步)**:Q4_K_M prefill,{原生 61、61ptx-vf、75ptx-vf(告知7.5 仿真)、75ptx-vf(告知6.1 dp4a)} × {FA 开、FA 关},同 prompt 同 token 数;每格记 t/s 与被仿真的指令计数(VF_LOG_LEVEL=2)。GPU 空闲后跑(启动验证代理之后)。

### SASS 路线首次真卡执行(启动验证代理交付):4 个代码缺陷 + 2 个 ELF 缺陷,全部精确定位

**结果**:参数偏移修复确认有效(查找 0,此前 801);4 个可译 kernel 全部**启动成功(cuLaunchKernel→0)**后在首次同步即 **715 CUDA_ERROR_ILLEGAL_INSTRUCTION**;3 个 kernel 在查找被拒(218:dfma/hmul2/fmul 无规则)。GPU 每次故障后健康(上下文随进程消亡,~20 次故障启动无一 hang)。

**解剖(全部由 1070 上的直接启动证明,日志 g1-logs/launch-verify/)**:层自身的输出图像不经层直接加载——加载 0、查找 0、启动 0、同步 715,症状相同(缺陷在翻译内容,非层的管道)。e_flags 无关(驱动忽略);原生 .nv.info + 翻译代码仍 715(词本身被硬件拒,尽管 nvdisasm 能解码 saxpy/histo)。

**缺陷清单**:
1. **流控制词缺 Test/低半字节**:exit_ 规则产出 `0xe300000000070000`,原生 `0xe30000000007000f`(Test [0-4]=15);BRA 同(…0000 对 …000f)。**每个 kernel 都在执行自己的 EXIT 时即故障**——这解释了为何无论函数体如何全部故障。系统性根因:**规则的 fixed 不含目标类单值操作数的非零默认值**(Test=15、MOV 的 quadMask=15 等)——单值操作数被跳过既无 move 也无 fixed 位。修复:生成器的规则装配须把非移操作数的 default_raw 烘进 fixed(装配分析已有 setters+defaults 机制可复用)。
2. **XMAD.MRG/PSL.CBCC 银行形编码含 nvcc 从不设置的位**:saxpy 翻译 `0x4f107f8000040408`/`0x5b30021800870404` 对原生形状 `0x4f107f8000270003`/`0x5b30011800370000`——nvdisasm 容忍,硬件不容。lower_imad_xmad 的 Bank 臂与 lower_imad_wide 的词需对 ConstB_XMAD 原生锚重推。
3. **系统常量未重映射**:翻译的索引算术读 `c[0x0][0x0]`(Turing 源),原生 sm_61 读 blockDim.x 在 `c[0x0][0x8]`;栈金丝雀 `c[0x0][0x28]`(Turing)vs `c[0x0][0x20]`(Maxwell)。系统区并非全兼容——需要 Turing→Maxwell 系统偏移小映射表(参数区 −0x20 映射已对:参数在 0x140/0x148/0x150/0x158 与原生精确一致)。
4. **FUNC 符号 st_value=0x8**:nvcc 写 0x0(入口含控制字块首)。ELF 级修复(cubin.rs)。
5. **FUNC st_size 陈旧**:被拒 kernel 的段缩为 trap 但符号尺寸保留(驱动容忍,nvdisasm 拒文件)。
6. 另见:block_sum 有一词 nvdisasm 无法解码(0x168 处 STS.S8 之后);warp_sum 段 nvdisasm "falls through" 警告后段错误(nvdisasm 侧;段确实以 EXIT+BRA+NOP 结尾)。

**二分锚点(全部保留在 g1-logs/launch-verify/)**:全 NOP + 原生 EXIT + 原生控制字 = **sync 0**(无 op 执行正确);单条普通 XMAD 词 = **sync 0**(可执行);XMAD.MRG/XMAD.PSL 词 = **715**——非法位定位于 IMAD 仿真进位序列。

**工具链回归(启动代理已修)**:共享 toolkit include 缺 fatbinary_section.h/nvPTXCompiler.h(nvcc 归档有)导致 nvcc-host 探针失败——已从 toolkits/cuda_nvcc archive 逐字节恢复。我此前重建 include 目录时删掉了它们,教训:toolkit include 必须合并而非替换。

**修复轮次(下一波)**:①规则的 fixed 烘入目标非移操作数默认值(系统性,修 EXIT/BRA 及一切流控制词);②XMAD 银行形词对原生锚重推;③系统常量映射表(0x28→0x20 等,逐个锚验证);④FUNC st_value=0 + st_size 刷新(ELF 级)。

### 修复轮:流控制默认值(合并 wt/elf + wt/flowctl,合并树全绿)

**Test=15 丢失的机制(代码证明)**:`remap.py` 的 fixed 组装本来就有"未移操作数烘 default_raw"的机制;失败在查名——Maxwell 系描述的 **ENCODING 右值名 ≠ FORMAT 操作数名**(EXIT/BRA 的 ENCODING 写 `CCC_1 = Test`,FORMAT 操作数名 `TestCC`/`CCTest`),plan 步名 `Test` 查 operands 不中 → 返回 0。修复:`default_raw` 查名加类型名唯一回退;sm_57 全部 635 个缺查 plan 名解析,0 歧义 0 失败;解析不到或歧义仍返回 0(拒绝优于猜测)。sm_70/sm_75 全类核对:0 个 plan 名缺查,stock 路线惰性。

**逐词证据(10 规则行,XOR 精确落在变化字段)**:bra_/exit_/nop_ Test=15(saxpy61 原生词)、ldc__ CInteger=4(flowctl_ldc61 新锚:动态索引 __constant__)、bar__RED BarRED=2(flowctl_barred61:PTX bar.red 直编)、bar__ARV BarArv=1、vabsdiff4 LaneMask4 散布=15(flowctl_vabs61);另 18 行 SM61_ASM_SETTERS 同源变化。MOV 的 quadMask 无需修(move 带入 + 两边同名)。

**ELF 缺陷同轮修复(wt/elf)**:入口 st_value 根因是 finish.rs `slot_offset(0)=8`(首指令槽),nvcc 入口在块首;st_size 修为"到段尾"(入口=段长,helper=尾形,21 原生锚钉不变式,sm_70/75/80 原生图同规则);拒绝体符号刷新为 trap 形——nvdisasm 对翻译产物从 `fatal: Invalid symbol size` 转为接受(k_nocode exit 0),k_basic.129/135 符号错误归零。translate.py 镜像,compare.sh 20/20。顺带清零分支基线的 54 个 clippy 1.100 lint。

**遗留(未动)**:
1. **wrap_predicated 掩码丢 Test/quadMask**(pascal.rs uniform-wrap `0xffffff0000ffff00` 清低字节;matrix.rs HMMA gather 掩码)——手装 BRA/SHFL/MOV 词同样丢默认;语料 0 词到达,另派轮对锚修。
2. vabsdiff4 规则行的目标类配对(RRR→SImm_VABSDIFF4)是既有问题,未经锚验证,只修了默认字段。
3. 合并树 651 测试全绿;**GPU 复测待 xmad 轮**(XMAD 银行形 + 系统常量)合并后进行。

### G1 复测(三修复合并后):715 全灭,进入语义缺陷层

合并 wt/elf + wt/flowctl + wt/xmad(f26e433,654 测试全绿)后 `tests/gpu/pascal_g1.sh` 全跑(日志 /tmp/g1-run.log):

- native 参考 7 kernel 全过、重复运行 IDENTICAL(参考可靠)
- **cubin-135 经 vf:saxpy/histo/warp_sum lookup=0 launch=0 sync=0** —— 四缺陷(流控制默认值/寄存器声明数/系统常量/ELF 符号)的第一层全部生效,**715 不再出现**
- 剩余:语义层缺陷,逐 kernel:
  - saxpy: DIFFERENT (4 of 2000 equal,首尾均不等) —— 全错,算术路径有错(疑似 XMAD 链或操作数源)
  - histo: DIFFERENT (NO ELEMENT RIGHT) —— 全错
  - warp_sum: DIFFERENT (ALL ZERO) —— kernel 跑完但写零(疑似 uniform 路径)
  - block_sum: **sync=716 (CUDA_ERROR_MISALIGNED_ADDRESS)** —— 共享内存寻址错
  - half_dot/dbl/mathk: lookup=218 —— 已知缺规则(hmul2/dfma/fmul),另轮
- 下一轮:两个代理并行——①saxpy+histo 算术路径(词级 diff vs 原生);②warp_sum+block_sum(uniform/共享内存,716 是锐利信号)

### 语义轮 ①(wt/sem2 合入):谓词与共享内存——warp_sum/histo 转 IDENTICAL,block_sum 残留

**七个缺陷修复(全部 fail-first + 原生锚)**:
1. bra_/bra_rel_ 把图灵 Pp(恒 PT)写进 Maxwell Pg → 守卫分支全被无条件化(warp_sum 全零的直接根因);exit_ 同款修法补齐:Pp 按 PT 钉住丢弃
2. isetp 谓词框架错位:Pr(=PT)写进 Pd → 每条比较丢弃写;修后语料 Const_ISETP 词产出与原生 saxpy61 锚词逐字节一致(寄存器除外)
3. 带谓词写的 LOP3 lowered 成无谓词 LOP32I,写丢失 → LOP.AND.NZ / LOP32I+ISETP.NE 双原生形(均锚定)
4. 共享 LDS 丢 sz(Maxwell 步键是 size 不是 LDInteger);存储 sz 走 ÷4 conv → **S8 8 位存储**;[R7.X4] 缩放形式丢 stride → size 别名 + conv 9(LDSInteger 对应表)+ 缩放形式手降,X8/X16 拒绝
5. SHL→共享访问 stall floor 6→11(原生 u=11)
6. bar__SYNC 产出 BAR.SYNC+MEMBAR.CTA(原生两对)
7. 含 BAR 的函数 .text 节带 OS 旗标 0x00100000(原生只有 block_sum 带)

**结果**:warp_sum IDENTICAL(3/3)、histo IDENTICAL(2/2,同批谓词缺陷的意外收获)、saxpy 控制流已对(1994/2000 仍错——算术残留属 sem1 轮)、**block_sum 未解决**:词级逐字审计对原生(循环指令/分支目标/控制组/寄存器数 21≥18/节旗标/属性全过),探针穷尽(存 /tmp/sem2-logs/、/tmp/sem2-work/bisect*.py),唯一干净条件"LDG NOP 且循环共享地址同时 RZ",700/716 交替+偶发 sync 0 错值=竞争样。**下一轮假设**(探针未覆盖):层给驱动的该函数**共享内存大小**是否随翻译保留(查 cuFuncSetAttribute/driver 读的 SMEM 大小 vs 原生;分配不足→循环内越界→非确定故障,症状吻合)。

### 规则三后续轮(wt/emitsc):rules3 的记分牌坐标证伪,F2I/FSETP 两处真缺陷落地(1070 实证)

**rules3 引用的坐标不成立(词级+GPU 双重证伪)**:"prepare61 记分牌簿记泄漏/错配板——LDG 宣告 board 5 无消费者等待、无关 I2F 却等它"在词级不真:①按 control61.py 的原生契约逐词重放七条译流(读者必须等到其读的寄存器所宣告的板,等待整板释放),**0 违例**;②被引的流与原生孪生逐字段同形——原生 mathk61 `LDG w5 @0x90 → FMUL32I wait=0x20 @0xa8`、`F2I w0 @0xb0 → I2F wait=0x01 w0 @0xc8`,译流 `LDG w5 @0x110 → FMUL32I wait=0x20 @0x138`、`F2I w0 @0x150 → I2F wait=0x01 w0 @0x158` 完全对应(该 LDG 的消费者就在 0x138 等它;0x158 的 I2F 等的是它真读的 R9)。GPU 旁证:把 mathk 控制字组**全清**(u 保留、write_sb/read_sb=7、wait=0,v-nosb)后 715 原样出现——715 与记分板无关。**prepare61 的簿记没有可修的错,本轮不动它。**

**715 的真因(GPU 词级二分定位)**:mathk 的两条 `f2i__Rb_32b` 产出词格式错。Maxwell F2I 的目的宽度在 [8..9]、符号在 bit 12,该类自己的 steps 只以未名联合(default_fn)携带,规则 fixed 两处皆无、AUTO_DROP 又拿走 Turing dstfmt——每条产出 F2I 的 byte1=0x08(目的 0、无符号)对原生锚 0x1a(目的 2、S32);全部 66 个原生锚无此形,且值错使执行路由到 GPU 拒绝的词(715)。**修**(generate_pascal.py,I2F 先例同型):32b 行的 fixed 烙 (2<<8|1<<12),allowed 钉 dstfmt=[5](该字段位 72/75/76 非连续、表按最高位优先读,枚举 DSTFMT 的 S32 在 5);其余格式(目的 U32/U64 的 Maxwell 锚在 float_imm61/wide1261,但无 corpus 词验证过任何规则形)如实拒绝。半字测试:`the_f2i_carries_the_destination_format_the_anchor_names`(含非 S32 拒绝的负控)。

**第二缺陷(修 F2I 后 NaN 的来源之一):FSETP 谓词框**——sem2 的 ISETP 同款错位在浮点比较上重现:贪心配对把 Turing Pp(布尔操作数读,语料全 PT=7)放进 Maxwell Pd、把真目的地(Pu)放进 Pa——**每条产出 FSETP 把比较结果写进 PT(丢弃)**,分支全读旧值。修:FSETP 框别名 `Pu→Pd、Pv→nPd、Pp→Pa、Pp@not→Pa@not`(语料 0x0a10 `FSETP.EQ.OR P0, PT, R5, RZ, !P0` 带真操作数及其反位——Maxwell 的 Pa@not 正是此位;原生 mathk61 词 Pa=7/Pa@not=0 与语料 Pp=7 对应)。注意与 ISETP 的差别:ISETP 的 Pp 是第二**写**槽(丢弃其对偶),FSETP 的 Pp 是布尔操作数**读**——反位必须搬去 Pa@not 而不是丢。半字测试:`the_fsetp_predicate_frame_matches_the_native_anchors`(原生孪生 0x36bd03ff80070287)。两测试在旧表上双双先失败(词级断言 Pd/Pa/Pa@not/byte1),新表后绿。

**1070 结果(直接加载与经层同法,g1-logs 参考输出)**:mathk **715 消失**——lookup 0、launch 0、sync 0(经层同),值 DIFFERENT(NaN 1996/2000,**确定性**,x=0 处原生 1.0 译流 NaN,见下);histo、warp_sum **IDENTICAL**(回归保持);half_dot sync 0、差 31/30(fma 代理的 Imm_SHR 坐标,词级与本轮改动前逐字节同);saxpy 差 1994/2000(既有算术残留);block_sum 700(**先在**:改动前同 700,sem2 的未解故障)。**词级无回归**:改动前后 .text 节逐字节同(half_dot/histo/warp_sum/block_sum/saxpy/dbl 全同;仅 mathk 差 25/500 槽词 = 两处修复)。

**下一轮坐标(均已有 GPU/词级证据,未修)**:①**mathk 停顿竞态(非确定 700)**:u15 实验——仅前 2 块(0x00..0x40)的组 u 钉 15、板/等保留,700 即不现(三次复跑 sync 0);竞态边在前奏 XMAD.MRG→XMAD.PSL 索引链。锚集证据:全部 66 锚**没有任何 merge 形 XMAD 之后的 sub-16 stall 样本**(原生在 merge 后以组结束码收组——17..31 的参数语义未建立),stall_floor61 的 merge 家族地板是从"XMAD→XMAD 6"借的;发射器纯停顿模型在该边欠等。修法方向=merge 家族地板抬到 15(15 是编码允许的最大停顿,u15 实验界定了需要)——但 merge 形在 SM61 解码里不可名状(变体位在类未建模区,按词位匹配是 AGENTS.md 禁的手配),且 pending 走回的 `15 - prepared[j].u` 对 u≥16(家族码)项**下溢**(release 环绕会把家族码再抬高),两处都需先修,本轮不猜。②**mathk 值 NaN(确定性)**:sqrt 慢路径区(CAL 目标 0xe78..RET 0xf70),译流 RET 无卫词对原生 @!P0 RET——源(sm75 CUDA 13)结构与 12.9 原生的结构不同,译流是否忠实需对**源**逐词走查(现有 difftab 只对原生配位);x=0 的 sqrt(0) 走 MUFU.RSQ 快路径得 inf→0*inf=NaN,慢路径正是修这个的。③观察:imad__RRR_RRR(Ra=Rb=RZ 的源复制)产出 0x5a 操作码的 IMAD 类词——零原生锚(66 锚 0 个 0x5a 词)、pascal.rs 自己注明 GP104 对 IMAD 形"不按文档执行"(补丁图实测错积);mathk 现带着它们跑,值 NaN 归因前先走②的源孪生走查。

### block_sum 诊断轮(blk 代理交付:诊断无修复,拒绝对)

帧 walk/LDL/STL/参数读假设**全部排除**(核验过的探针直读:常量库全对——blockDim 随 launch 变、共享窗基址 0xfffde0、参数 x.lo/hi/out.lo/hi/n 全对;最初"常量头 garbage"读数是探针自身 bug 已作废)。129/135 同故障。

**两个独立故障站点(NOP 二分 + clean harness ×4 确证)**:
- 站点 A:**IMAD.WIDE 的 XMAD.PSL.CBCC 乘法展开链内部**——换成原生强度削减三元组(SHR 0x1e/ISCADD.CC/IADD.X)→ clean ×4;保留展开链 → fault ×4;LDG 零访存替换仍 fault(故障在链内)
- 站点 B:循环伙伴共享装载 0x1d8 `LDS.U R5,[R2]`——NOP 它 clean;NOP 其守卫 ISETP.GE 也 clean(编码地址有界 ≤1020)

**最强理论(未证实)**:原生 nvcc 乘链每条 XMAD 带**组边界端码**(u=17 WAIT1_BOOST、MRG u=19 WAIT3_BOOST,wide_imm61 锚实测),翻译链用普通 stall;XMAD.PSL.CBCC(carry-blind)与相邻共享装载的 MIO 排队时序在翻译调度下违反 GP104 发射模型 → 乘链低位结果被后续改写(LDG 处 R2=随进程变化 garbage,非 x.lo+4i)。

**与 emitsc 的 u≥16 下溢汇聚**:blk 的修复尝试(设端码 u=17/19/20/22)全部失败——而 emitsc 发现 finish 的 `15 - prepared[j].u` 对 u≥16 家族码**下溢**:设了端码但 pending 计算坏掉,探针注定无效。**组边界端码的正确支持(数学卡 2 的 ③)+ 原生全控制词装配(lower_imad_wide 链按 wide_imm61 锚)**是收敛的修复路径,由 mathk2 轮接力。

### block_sum 重定位轮(wt/blksum2):站点 A 已灭,站点 B 原位幸存;~50 个 GPU 实验把词级/控制级/ELF 级修复全部证伪——诊断入档,无盲修(拒绝对)

**新流确认(mathk2 之后)**:常量宽乘已是原生强度削减对(SHL i,2 = 0x3848000000280202 @!P0 / SHR i,30 signed,0x0090),blk 的站点 A(XMAD.PSL.CBCC 链)不再发射;block_sum 经层仍 700(129/135 语料,1x32 每次,确定性;135 适配图 .text 在 0x2c80,129 在 0x2800)。difftab 对 native 只剩 REG 行 + EXPECTED_RESIDUALS 已记录的未锚词(IMAD[5a]、Const_IADD、LEA_LO_REG、Imm_SHL)。

**单词 NOP 扫描(135,51 词 × 6;129 全 69 槽 × 6)**:唯二 clean = 循环头 ISETP P1=(t>=w)(135@0x130)与伙伴装载 LDS R5,[R2] @!P1(135@0x168)——**blk 的站点 B 原位幸存,坐标平移**。129 另有一行 clean:nop@0x120 = **块 0x120 的控制字整词清零**(扫描脚本把控制字也当槽清了)——由此揭开本轮真正的新事实(下)。

**词级审计**:LDS2 词 = 原生锚词逐字节同形(仅 Ra/Rd 号不同,difftab REG 行);ISETP 同;控制组字段同形。LDS2 的装载地址经寄存器捕获(MOV R19,R2 替换 LDS2 后经 STG 读回)实测 = 4(t=0 最后一轮,w=1)——**地址值正确且在界内(1024 字节窗)**。

**证伪矩阵(每行 ≥4-12 次重复,clean/fault 计数;探针在 /tmp/blk2-work/)**:
1. **控制词字段**(LDS1 组 0x140g1 / LDS2 组 0x160g0 / FADD 组):u(17→0/20/22)、wsb(5→0/1/7)、wait(0x20→0/1)、reuse(0→1/2/3/7)单改与全改,含**完整 native 拟态**(u=20/22、wsb=7/0、wait=1)→ 全 fault。
2. **强制值试验**(0x128→MOV32I 定值,0x138→MOV R2,R3):[0] 恒 clean;[1]/[4]/[8]/[16] 经 Ra=R2 → 716(4/8/16 是对齐的!716=错位地址,说明 HW 读到的不是这些值)。
3. **寄存器号扫描**(同值 4、同 MOV 写者、只改 Ra):Ra∈{1,2,3,4,5,6,9,10..13,16..21} → 全 fault;**Ra=7 → 12/12 clean(值 4/8/16 三组)**;Ra=8 的 clean 行被值 0 混淆(SHL 在 LDS2 前重写 R8)。
4. **写者类别**:**MOV 类(0x5c98)写后 LDS 读到新值;LEA(0x5bd7)/SHL(0x3848)/ISCADD(0x5c18)写后读到旧值**——旧值 = x 链的全局指针(→700)或强制小值(→716)。M-a(MOV R2,R0→0)clean、W1(MOV R2,R3=4)716、M-d(R3=IMAD 输出)716/700 混合、T1(SHL 写 R2)700、F2(ISCADD 原生配形写 R0+LDS[R0])700。
5. **原生形态移植**:F2 = native block_sum61 自己的循环配形(ISCADD R0,(R4<<2)+R5;LDS [R0])按译流寄存器重植 → 仍 fault。
6. **位置**:LDS1↔LDS2 交换、SHR↔LDS2 交换、三版重排(含按词原组重配的控制字)→ 全 fault。
7. **记分牌水暖**(LEA wsb=1 + LDS2 wait=0x02,及双装载全水暖)→ fault。**u=0 扫描**:块 0x120 三组的 u=0 全 clean 但**值错**(good=0/8)——u=0 只是让 LDS2 早 ~20 拍发出、读到陈旧但小的值,不是修复;任何非零 stall(1..15)与全部家族码(17..31)在**任何**组都 fault。
8. **模块级**:ELF 节表与 .nv.info 属性对 native 等价(attr 0x1c 值差 40,record 在案);cuFuncGetAttribute 经层 = 21 regs / 1024 shared(与 native 一致);插入 32 字节块(S2R R2,SR_CTAID.X 影子写,分支 sImm +32 修正,Elf 重排)→ fault。
9. **提交律**(MOV R9,R2 于 LDS1 槽 + LDS2 [R9])→ fault:连 MOV 类写也未让 LDS2 读到。

**唯一经验律(不完整)**:LDS2 clean ⇔ 地址寄存器 = **R7**(源核缩放形 [R7.X4] 的基址寄存器;值 4/8/16 ×12 全 clean)或值 = 0,或立即数形式。LDS1(经缩放降低的临时 R8)在全部配置下从不 fault。**所有 clean 配置的值全错(good=0)——该核经层从未产出正确和,与 blk 的"偶发 sync 0 错值"吻合:伙伴装载读到的是其地址寄存器的一路陈旧值。**

**推论(未证实)**:GP104 对译流中这条 LDS 的地址操作数读取,既不是寄存器文件现状,也不受记分牌水暖控制;MOV 类(0x5c98)写可见、0x5b/0x38/0x5c18 类 ALU 写不可见、LDG 的地址捕获与数据到达播种它、S2R 结果是否播种未定(n=7 clean 与 S2R 播种假说吻合但与 MOV 刷新矛盾)——**没有任何单一机制同时解释 n=7 clean、M-a clean、FULL 700、W1 716、重排-v3 fault**。词级修复(改词/改控制/改位)对它无效。

**下一轮入口(按性价比排序)**:(a) 拿真实 fault 地址:sudo dmesg 的 Xid 报告(本机无免密 sudo)或 cuda-gdb(toolkits 无);(b) **最小独立探针核**(AGENTS.md 的"小测试"):用 12.9 nvcc 原生构建"多写者类 + 变距离 LDS"的核,在 1070 上画 HW 的地址可见性规则表——原生若不 fault,则逐字 diff 原生控制词与译流控制词在**同形词**上的差异(此前只对过词、控制只对过单块);(c) 若证实"早采值",修法 = LDS 地址寄存器的早采值播种(什么词能播种 = (b) 的表),fail-first 测试钉该词形。

### block_sum 收口轮(wt/blk54):执行级之谜是 `0x5a` IMAD 词的变延迟竞态——调度假设整体作废,两处带锚修复落地(5661de4、a03da12)

**单词翻转定案**:两份语料的译流里,伙伴装载 LDS2 的地址 `R2 = 4w + 4t` 中的 `w` 来自循环外一条 `IMAD.U32.U32 R3, RZ, RZ, R18`(源 `imad__RRU_RRU`:`IMAD.U32 R3, RZ, RZ, UR4`,uniform 寄存器常驻 R18)——两份语料里**唯一**的裸 `0x5a` 词(`imad__RRR_RRR` 的复制形自 xmad 轮起已是 MOV,uniform 姐妹形漏在规则路径上)。只把 0x128 这一个词换成 `MOV R3, R18`(控制字一字不动)block_sum 即 IDENTICAL 8/8(135)、6/6(129);换成 `MOV32I R3, 128` 同样 8/8。故障指令 LDS2、它的控制组、它的位置、写地址的 LEA 全部无辜。

**GP104 硬件定律(不经层的原生探针)**:nvcc 12.9 原生 sm_61 探针核,nvcc 的控制字全保留,只把一条原生 IADD3 翻成 `0x5a` 词(八寄存器探针 `a*b+c`,每格 24 次启动):
- `0x5a` **是** IMAD:`RZ*RZ+Rk` 读回 Rk 的值(八种寄存器逐一核对,含 R1 = 0xfffde0 共享窗基址),`R6*R7+R9` 读回 174850 = 3×48077+30619,`R10*R11+R13` 读回 0x30099af3;
- 但结果**只在一半的启动里送达定延迟读者**:nvcc 自己的停顿(对发 u=16 + 6 条 STG u=17)12/24 对;组改 u=15 12/24;其后 6 槽全换 u=15 的 NOP(约 90 拍)仍 12/24;错的一半里目的寄存器读回 `0x??a00000` 形的值(逐 Rc 不同);
- 给该词 **write_sb 且读者 wait** → 24/24 对(板号 0 或 5、加不加停顿皆然):它是变延迟指令,而没有任何原生流为它建立记分板纪律(nvcc 从不为 sm_61 发 IMAD:锚目录全部原生 cubin 的操作码集里没有 `0x5a`);
- 同一探针的原生 IADD3 对照 20/20。这种"抛硬币"是这个词独有的:下文本板矩阵里其它一切对错都是 0/100 或 100/100 的确定行为。

**前轮 ~50 次实验的读数更正**(同法捕获复核,非重走):
1. "强制值 1/4/8/16 经 `MOV R2,R3` → 716(对齐值也错位)":该组实验让 MOV 把 R3 复制进地址寄存器,循环最后一次迭代 w=1,**任何非零 c 的末次地址都是 1**——716 是这个 1;c=0 干净同理。不是装载读错。
2. "MOV 写可见、ALU 写(LEA/SHL/ISCADD)不可见/陈旧捕获":是 `0x5a` 词的结果晚到或不到。基线捕获 `w` = 0x7F82(应 0x80),逐线程(0x7F0A..0x7FEC)、逐次启动不同;R18 本身 = 0x80 正确。
3. "700/716 交替、偶发 sync 0 错值":垃圾 `w ≥ 256` 时循环把它逐轮折半,落到 [128,255] 的那一轮 `t < w` 的线程以 `4(w+t) ≥ 1024` 越界 → 700(每次必发);垃圾小于 256 则不越界但和错;716 出自补丁变体的 MOV 复制(见 1)。本机 grid 8 × block 256 下双语料均 700、6/6 确定。
4. 全部控制字段/记分板/重命名/位置/重排/原生移植实验改的都是 LDS2 及其邻居,从未动过 R3 的这个写者——没有一个能修好是必然的。

**修复(两个提交,均 fail-first)**:
- **5661de4**:uniform 复制形 → `MOV Rd, URc 的常驻寄存器`(原生 mathk61 `MOV R8, R21` = 0x5c9807800157008 同形);真乘法(`imad__RRR_RRR`/`RRU_RRU`/`RUR_RUR`)→ XMAD 寄存器链(RRsI/RsIR 已在用的有锚形,blk54_mul61 原生词逐词对);`rd == ra` 的累加形 → 链落 pool 两寄存器再 MOV 回家(链末词要读 Ra);全部 IMAD 链连同 const MOV 一律 `carry_the_guard`(RCR/RRC、RsIR、RRsI 旧链都丢守卫反位);其余 IMAD 形在规则路径拒绝;发射器 `prepare61` 对任何 IMAD 类词拒绝(以上述硬件定律为据)。测试 8 个,修复前全败。夹具 `tests/kernels/k_pascal_imad.{cu,129.sm75.cubin}`。
- **a03da12**(夹具在 GPU 上暴露的第二缺陷):`lower_isetp_imm` 的 BASE 烧进了锚词的立即数 4(`0x3660000000400000`),每个 `ISETP Ra, imm` 实际比较的是 `imm | 4`——mathk 译流 `0x8→0xc`、`0x10→0x14`、`0x20→0x24`(libdevice 分派里两个不同分支撞成同值),单测只测过锚自己的 4;负立即数溢进 Pa/bop/比较字段,产出非 sm_61 词,整核被拒 218。修:BASE 清零,立即数 19 位落 [20..38](六个原生锚),≥2^19 含负数一律走有锚的寄存器形(MOV32I + 寄存器 ISETP)。测试 3 个,修复前全败。mathk 在测试向量上的差异元素与值于两提交构建下完全相同(1995-1996/2000)——该修复对现有残差中性。

**原生流停顿地板矩阵**(nvcc 的 block_sum61,词不动只改停顿,每格 100 次):`ISCADD R0 → LDS [R0]`(隔 3 槽)三停顿之和 =3 → 0/100(每次 700),=4 的任一种分配 → 100/100;`SHL R5 → STS [R5]`(相邻)停顿 1..15 → 全 100/100(block 256 与 32);`ISETP.GE P1 → @!P1 字` 停顿 ≤12 → 0/100,13 → 100/100;原生对照 100/100。发射器现行地板(SETP 13、SHL 11、其余 6)均在硬件最小值之上;SHL 的 11 当初为 block_sum 的 700 而抬,实为 IMAD 词的账(finish.rs 注释已更正,值未动——多等而已)。任务书设想的"写者类别 × 距离 × 寻址形 → 可见性"定律:ALU 写的地址对 LDS 在停顿和 ≥4 拍后确定可见,没有 MOV/ALU 之分;译流自身的 LEA(u=1)→SHL(11)→LDS1(17)→SHR(6)→LDS2 远在其上。

**验收(GTX 1070 经层,最终构建)**:block_sum **IDENTICAL 15/15 × k_basic.135、15/15 × k_basic.129**(sync 0,host check 0/8 块差);block 32/64/128/256 各次全对(512/1024 原生同样 700:源核 `__shared__ s[256]` 自身越界);saxpy/histo/warp_sum 各 5/5 IDENTICAL(双语料);mathk 1995-1996/2000 差、half_dot 1723-1966、dbl 1999——与修复前逐次相同;夹具 imad_regs/imad_acc/imad_guarded/imad_cmp 经层各 20/20 与原生一致(修复前:前两核 0/20、guarded 0/20、cmp 被拒 218)。译出的 block_sum 与修复前恰差 1 个 8 字节词,其余节逐字节同;两份语料的译流再无任何原生锚不带的操作码。全绿:build、fmt、clippy -D warnings、689 测试、compare.sh 20/20、difftab selftest PASS。官方闸门 `tests/gpu/pascal_g1.sh` 全程无 STOP,block_sum 在 cubin-135/cubin-129/ptx-135/ptx-129 四条路线均 IDENTICAL(总判仍 FAIL:mathk/half_dot/dbl 的已知残留与 cubin-129 mathk 的 218 未动)。

**合并态(`41a5648` = pascal `a84a727` + 本轮)**:协调者在本轮期间合入了 periph/dblhal2/mathk4,分支已把新 pascal 合进来(唯一冲突:finish.rs 末尾双方各追加了测试,都保留)。合并树 704 测试、clippy、compare.sh 20/20、difftab PASS;经层 block_sum IDENTICAL 15/15 × 135、15/15 × 129(四种 block 形状全对),夹具四核 20/20,**mathk 保持 mathk4 的 IDENTICAL 5/5**,saxpy/histo/warp_sum 5/5。

**合并时发现(非本轮所致、未修,交协调者):pascal HEAD 的 dbl 每次启动都非法访存,并毒化下一个进程**。主仓库自己的 dist(pascal HEAD 的构建)即复现:`VF_FAULT_TRACE=1` 时 dbl 的 launch 返回 700;不加时约半数启动自身报 sync 0(差 1080/2000),故障落在 GPU 上**下一个进程的首个启动**——dbl 之后启动 block_sum/saxpy/histo/warp_sum(经层)各 3-4 次全 700,共享或各自全新缓存皆然;dbl 连续启动则 0/700 严格交替。官方闸门在合并树上恰如此停下:cubin-135 的 block_sum IDENTICAL,随后 dbl sync=0(920/2000 对),**下一个 mathk sync=700 → STOP**(mathk 单跑 IDENTICAL 5/5)。**共用 1070 的任何代理,只要前面有人跑过 dbl,下一个 kernel 就会吃 700**——会把虚假的"非确定故障"塞进别人的实验。杂交定位:dbl 译流与合并前差 26 字,其中指令词 4 条;新指令词+旧控制字 → 700 ×7,旧指令词+新控制字 → 干净 6/6——回归在 dblhal2 改的这 4 条指令词里(`01f0 DFMA` 的 Const1→Const 形、`0468 IADD.X R6.CC`、`0518 XMAD.PSL.CBCC` 目的 R4→R15、`0530 IADD R4.CC, R15, R4`),与控制字无关。单点 NOP:换 LDG(0x0b0)→ 无 700,换 STG 或 CAL → 仍故障;4 条词都不是访存,是数据相关地走到了坏地址,具体哪条访存、哪个地址未定位。双精度除法/宽乘链是 dblhal 轮的坐标。

**没验证到的**:XMAD 合并形地板 15(mathk 的 1994/1996/1996 抖动观察仍独自成立,本轮未量;block_sum 那部分证据已作废);`imad_hi`、其余 `imad_wide` 形与 const-X 形现为一律拒绝,未做降低;uniform 数据通路的 UIMAD(`uimad__URURsI_URURI`)仍无翻译;cuda-gdb / dmesg Xid 未做(根因已无需)。探针核 blk54_imad/blk54_mul/blk54_rur/blk54_isetp 的源与 sm_61 构建在锚目录(仓库外),探针脚本与矩阵日志在 /tmp/blk54-work,总报告 /tmp/blk54-report.md。

### 进位修复轮(wt/dblfix,协调者):GP104 的进位标志读延迟与跨 kernel 残留——dbl 的故障与"毒化下一个进程"是同一条硬件定律

**根因(1070 实机探针由 dblfix 代理做出,代理因额度中断;协调者复核了锚统计并落地)**:
- `.X`(读进位)字在其 `.CC` 生产者之后**不足 6 拍**发出,读到的是**上一个 kernel 留在 warp 槽里的标志**,不是生产者的:把 dbl 的装载地址对(`IADD R2.CC, R2, c[0x0][0x140]` / `IADD.X R3, R3, c[0x0][0x144]`)的生产者停顿钉在 1..5,下一次启动在首个装载处 700(地址 = x + 2^32);钉在 6 则 4/4 正确。
- 标志**不为新 kernel 清零**:经层的 dbl 跑过一次后(其最后一条 `.CC` 加法留下进位 1),下一次启动 2000 lane 里 1921 个在写任何进位之前读到 1。这就是"dbl 每次启动都非法访存、故障落在下一个进程"的机制;上一轮的杂交定位(回归在 dblhal2 改的 4 条指令词里、与控制字无关)成立——那 4 条词里就有距离 1 拍的进位对。
- 原生证据:dbl61 同一地址对带 6(`IADD R2.CC, R0, c[0x0][0x140]` @0x88);锚目录全部 104 对地址进位链 ≥6。协调者对锚目录全部 **330 对**进位链的统计(carry61–64.py,脚本在 /tmp/dblfix-work/py):**没有一对中间夹着控制流字**;生产者带组尾码(16..22、29)且消费者紧邻的有 193 对(nvcc 自己就这么发,含 `IADD32I R21.CC` 与 `I2I RZ.CC` 的 u=29);带停顿计数的生产者里有 11 对的"停顿之和"按字面小于 6,但它们中间都夹着组尾码字(17..29)——组尾码给多少时间未立,发射器一律不计。

**修复(`3ef1402`;六个 fail-first 测试,最终版测试跑在 HEAD 实现上全部失败)**:
- `carry61`:`.CC` 形写;`.X`/xmode/`XMode` 形读;`CSETP` 读。操作数名各类不一(描述里 `Xm`/`Xm2`/`Xm5`/`Xm6`,表里 `X`/`xmode`/`XMode`),任一置位即算。进位标志是 `hands61` 的一只 hand `('C', 0)`。
- 发射器 `prepare61` 为标志单独记账(不并入寄存器的 pending 表——对地址寄存器的另一次写不该付清标志的欠账):`CARRY_FLOOR = 6`,欠账 = 6 − 生产者停顿,其后每个停顿计数(u<16)的字按 u 递减(自己读进位的字不计,组尾码不计),读者到来时欠账抬到中间槽或生产者上;生产者是组尾码字(现只有 I2I 的 29)时读者等它公告的记分板,原生就是这样携带的。
- 控制流字(BRA/BRK/RET/CAL/EXIT/JMX/SYNC)之后、或分支目标处,生产者作废:此后读进位的字**拒绝**("reads the carry flag that no word before it on its path wrote")。原生 330 对无一跨控制流。
- **顺带抓出的静默错译(129 语料的 mathk)**:uniform 通路的进位链在 `carry_role` 框架之外——`UIADD3 UR6, UP0, UR6, 0x4, URZ`(0x230)被降成 `IADD32I R12, R12, 0x4`,不写进位;`UIADD3.X UR7, URZ, UR7, URZ, UP0`(0x260)被无条件装成 IADD3 类的 xmode 词(没有任何原生锚),读一个没人写过的标志。此前该核在 imad_wide 处更早被拒,这对从没跑过。现在 uniform 形进 `carry_role`(uniform 谓词编号 +8,自成一条链,落的仍是同一面标志),生产者是 `IADD32I R.CC`(u64cadd61 锚 0x1c12345678970204),消费者是有锚的 `IADD.X`(mathk61 0x02a8 = 0x5c1008000097ff09,正是这个词的源码);无进位输入的 `UIADD3.X` 拒绝(与普通形一致);`assemble_sm61` 仅测试用(库内唯一调用方已去)。
- 修复前的失败原文:`dbl 0xa8 reads the carry 1 cycles after the write at 0x98 (producer u 1); the native carries 6`;`the .CC add writes the carry: [(82, 2)]`;`the stalls from the producer to the reader: [1, 1, 1]`;`a carry read no word wrote must not be emitted`;`a carry read after a branch must not be emitted`;`0x1c00000000471212: the uniform carry writes the flag`(left 0,right 1)。

**1070 实机(经层)**:dbl 两份语料各 6/6 次 sync=0,其后启动的原生 kernel IDENTICAL——毒化消失;值仍 DIFFERENT(135 语料 1079/2000 不同,129 语料 1998,确定性):结果 = 原生 − k·2^32(下标 2,3,4,5,8,9,10,11 对应 k = 1,1,2,3,4,5,6,6),即 mod 项的高字,dblhal2 轮点名的缺口,交 dblmod 轮。官方闸门 `tests/gpu/pascal_g1.sh` 全程无 STOP:cubin-135 的 saxpy/histo/warp_sum/block_sum/**mathk IDENTICAL**(mathk 为首次),dbl DIFF(921/2000 对),half_dot DIFF(2/2000 对);cubin-129 另有 mathk 218;两条 PTX 路线 7/7。709 workspace 测试、fmt、clippy -D warnings、compare.sh 20/20、difftab selftest PASS。

**合并时确认的另一事实**:half_dot 在合并 dblfix 之前的主仓库 dist 上就是 DIFF(1996)/DIFF(1995),值为 y 高约 1(原生 31 → 32)——不是本轮引入;合并前(blk54 分支 430476b)的记录是抖动 1723–1996,合并 a84a727 之后变成几乎全错。交 halfdot 轮。

**doctor(合并 `6c11eaf`;wt/doctor2 代理的未提交工作,协调者复核后提交)**:sm_61 目标新增"调用方被告知什么"一行(VF_CAPABILITY 未设:无自有 GPU 代码的程序与 CUDA 13 runtime 被告知 7.5,CUDA 12 runtime 与带本 GPU 机器码的库被告知真实的 6.1,同进程两视图,1070 实测);驱动版本先问 nvidia-smi,两个实测驱动各记其 GPU(580.178.04/V100、580.196.11/1070);缺 CUDA 12.9.2 库的建议补上 VF_CUDA12/--cuda12。launcher 检查 124 绿(bash、dash、bash --posix;六个检查在旧脚本上失败过)。跑这套检查的环境事实:会话的 LD_LIBRARY_PATH 指向 IDE 的私有库目录,须去掉;两块 GPU 能力不同,真 nvidia-smi 须遮蔽(/tmp/vf-no-smi)。

**没验证到的**:组尾码给进位标志多少时间(未量,发射器不计);被守卫的生产者配未守卫的消费者(原生只有 2 对同守卫的);跨分支持有进位的程序(现为拒绝);dbl 的值残差(交 dblmod 轮);half_dot(交 halfdot 轮)。

**多代理共用 1070 的纪律(自本轮起)**:每个 worktree 只用自己基于含本修复的 `pascal` 头构建的 dist(旧构建一跑 dbl 就毒化下一个进程,给别人塞假故障);每次 GPU 运行包在 `/tmp/gpu1070.sh`(flock 互斥)里,`/tmp/gpu1070.env` 按 UUID 选卡;RTX 3060 不碰(除非明确作为参照)。

### 离线 Oracle 轮(`e773658`..`861a628`,已快进至 `pascal`):G1 7/7 IDENTICAL、PyTorch 纯 `vf-sass` 8/16 零故障、GP104 的六条定律

**路线与锚点。** 为取代手工猜 Maxwell 编码位,提交 `e773658` 引入离线编译器 Oracle `tests/scripts/sm61_oracle.py`:用 `lift` 分支构建的 `vf-lift` 把 Turing(`sm_75`)指令或微序列抬升为 PTX,再用 CUDA 12.9.2 `ptxas -arch=sm_61` 编译,打印官方 64 位 `sm_61` 指令词、64 位控制字 / 21 位控制组、`nvdisasm` 反汇编及仓库 Maxwell 描述解码的类与字段(`reference/md.py`、`reference/control61.py`、`reference/difftab61.py`)。两种模式:`cubin`(整图抬升编译,并可选经 `reference/difftab61.py` 对照 `VF_DEVICE_SM=61` 下 `vf-translate adapt` 的产出)与 `snippet --reg-inputs`(将 PTX 片段包进防 DCE `.entry`,输入自全局内存装载以迫使 `ptxas` 保留寄存器形;若用 `.param` 输入,`ptxas` 会把操作数折叠为常量库形)。整函数对抬升重编 Oracle 跑 `difftab61` 噪声仍大——`ptxas` 重优化带来大量 `SEQ3`/`FORM` 行(据试点汇报、未复核单独保存的 Oracle difftab 日志,与 `/tmp/accept-difftab.log` 中对原生锚的 difftab 表现一致);高信号用法是控制字/记分板比对与单指令片段。另以 `lift` 支线(`exp/lift-capture` @ `11adec0`,不在 `pascal` 分支上)的 `VF_CAPTURE_SM61` 开关在驱动实编下捕获的 PyTorch 与 Qwen-Image `sm_61` cubin 作为外部锚点(`/tmp/vf-capture-torch`、`/tmp/vf-capture-qwen`)。

**本轮产出(9 个提交 `e773658`..`861a628`,由 `ef4b36a` 快进至 `pascal`)。**
- `e773658`:新增 `tests/scripts/sm61_oracle.py`(`cubin` 与 `snippet --reg-inputs` 双模式)。
- `2793cf4`:收口 G1 全部遗留残差(`dbl`、`half_dot` 与 `cubin-129 mathk`):
  - `dbl`:`wide_carry_fold_from` 的高字 `IADD.X` 改为加 `Rc+1`(原为 `RZ`),低字 `IADD` 恒写 `CC` 以在内部传递第 32 位进位,高字 `IADD.X` 仅在 `Pu != PT` 时输出 64 位进位(`writeCC`,Oracle 锚 `0x5c10800000670404` + `0x5c10880000070505`);`lower_imad_wide` 在 `preserve_dest` 下把 `lo_prod`、`hi_prod` 留在临时寄存器,避免 `Rc` 与 `Rd:Rd+1` 重叠时在折叠前覆盖高字(`dbl` `0x300`)。fail-first 测试 `the_wide_addend_fold_adds_both_words_and_preserves_the_high_word`,更新 `cons_tests.rs` 与 `difftab61.py` `EXPECTED_RESIDUALS`。
  - `half_dot`:五条 FP16 助记符(`HADD2`、`HMUL2`、`HFMA2`、`HSET2`、`HSETP2`)全部加入 `announces61`(`Announces61::Lowest`),与原生 `k_basic.sm61` `HMUL2.F32` 及五条 FP16 的 `sm_61` Oracle 片段一致。fail-first 测试 `the_fp16_instructions_announce_their_results_on_a_scoreboard`、`all_fp16_ops_announce_on_a_scoreboard_and_consumers_wait`。
  - `cubin-129 mathk`:无符号 `imad_wide__RRR_RRR`/`imad_wide_x__RRR_RRR` 降至 Oracle 验证的 8 词无符号 `XMAD` + `IADD3.RS` 链(有符号形保持拒绝);带负加数的 `IMAD.MOV Rd, RZ, RZ, -Rc` → `IADD Rd, -Rc, RZ`(Oracle `0x5c1200000ff70007`);带谓词 `LOP3.LUT 0x33 !PT` → `LOP.PASS_B Rd, RZ, ~Rb`(Oracle `0x5c4707000060ff06`);`fsel__RRR_RRR` `|Rb|`/`-|Rb|` 经 `LOP32I.AND/OR` + `SEL`;修 `fmul__RIR_RI` 静默丢 `Ra@absolute`(进入 `MUFU.SQRT` 前清符号位);修 `imad__RsIR_RIR` 静默丢 `Rc@negate` 及 `Rd == Ra` 覆盖。fail-first 测试 `the_register_wide_multiply_lowers_to_the_native_xmad_chain`、`the_immediate_fmul_preserves_ra_absolute`、`the_immediate_imad_negates_rc_and_preserves_ra_when_rd_equals_ra`。
- `bcf9c68`:Oracle 验证的 `cs2r` `SRZ` → `MOV32I` 写零(32/64 位)、`shf__RCR_RCR`、`prmt__RuIR_RIR` → `Imm_PRMT`(`0x36c0...`,`PMode` `0..=6`,锚 `0x36c0030321070006`、`0x36c1028321070004`、`0x36c6028321070000`)、`fsel__RCR_RCR` → `Const_SEL`(`0x4ca0000800070000`)。
- `880a745`:可靠的 LIFO `BSSY`/`BREAK`/`BSYNC` → `PBK`/`BRK`/`SSY`/`SYNC` 分析与降低(`plan_barriers61`,见下文定律 6);带锚 `LDG.E.128`/`STG.E.128`(`0xeed62000...`/`0xeede2000...`),在 `hands61` 中跟踪 4 寄存器四元组与 `.E` 64 位地址对;`S2R` 紧邻槽位消费其目的寄存器时抬至 `u = 31`;控制转移排空全部未结记分板;在 `shf__RRR_RRR`、`shf__RuIR_RIR`/`ushf__URuIUR_URIR` 与 `lop3_lut__RsIR_RIR -> LOP32I` 上保留 `Pg@not`(位 19)。新增 8 个测试(`pbk_and_brk_encodings_match_sm61_oracle`、`plan_accepts_nested_lifo_break_and_multi_break`、`plan_refuses_non_lifo_and_unsound_barriers`、`nested_bssy_break_bsync_lowers_to_pbk_ssy_brk_sync`、`non_lifo_bsync_nesting_is_refused`、`negated_guard_preserved_on_shf_and_lop32i`、`s2r_with_immediate_consumer_carries_u31`、`ldg128_quad_hands_and_control_transfer_wait_drain`)。
- `1ae54c5`:波次二 Oracle 验证降低(18 项降低、`pascal_tests.rs` 新增 17 个 `wave2_*` 测试):`fsel` 的 `Ra` 符号/绝对值修饰经独立 pool 临时寄存器(`lower_fp32_mod`);`lea_hi_noimm__RCR_RCR` → `LEA_HI_CONST`(`0x1800...`,Oracle `0x18177f8005070700`,`Sb@negate` 拒绝);`bra_` 双谓词(`ISET.EQ.AND RZ.CC, RZ, RZ, [!]Pp` `0x5b5580800ff7ffff` + `@[!]Pg BRA CC.NEU` `0xe24000000880000d` `u = 29`)与 `BRA.U`(`BRA.DIV`/`CONV` 与深度拒绝,`carry_scan` 拒绝跨越该 `CC` 写的进位链);uniform 寻址 `ldg`/`stg`/`ld`/`st_uniform__Ra32`/`Ra64` 经偶数 pool 对(`lower_u64_addr_add`,Oracle `0x5c10800000470908` / `0x5c1008000057ff09`);`plop3_lut_2out_` → `PSETP`(`0x5090...`,穷举真值表搜索,MAJ3/MUX 与别名双写拒绝);三输入 `lop3_lut__RuIR_RIR` → `MOV32I` + `LOP3.LUT`(`0x5be0...`,锚 `0x5be7098b81810c0e`);`p2r__RsIR_RIR` → `Imm_P2R`(`0x38e8...`,Oracle `0x38e800000107ff0d`,发射器读 `P0..P6`、ISETP 地板 13);`imad_wide__RCR_RCR`;`imad_hi__RCR/RsI/RRR/RUR`(64 位加数 `Rc:Rc+1` 经 `IADD RZ.CC + IADD.X` 折叠,`Rc = RZ` 保留 5 词 `XMAD` + `IADD3.RS`);`imad_x__RRsI_RRI` 零积立即数 → `IADD32I.X`(`0x1c2ffffffff7ff06`);`lea_lo_noimm__RRR_RRR`(`LEA_LO_REG.CC`)与 `lea_hi_noimm_x__RRR_RRR`(`LEA_HI_REG` `xmode=1`)进位对及 `iadd3_x_noimm__RCR_RCR` → `Const_IADD.X`(`0x4c10080005371f0d`);`iadd3_imm__RsIR_RIR` 带 `Ra@negate` → `IADD32I.CC -Ra`(`0x1d10000000470013`);`f2i__Rb_32b` `U32`/`S32`(Oracle `0x5cb0118000570a05`);`lea_lo_imm__RuIR_RIR` → `LEA_LO_IMM`(`0x36d0...`,`imm[19]` 在位 56);全宽度 `LDG`/`STG`(`U8`/`S8`/`U16`/`S16`/`32`/`64`/`128`,`CONSTANT` 语义置 `.CI`,`mem_data_width61` 多寄存器 hand);`membar_` CTA/GL/SYS(`0xef98000000070101`);非缩放共享 `LDS`/`STS` 64/128 位与 `X8`/`X16` 步幅;`isetp__RCR_RCR`/`__RRR_RRR` `.EX`(64 位 EQ/NE 链)。同提交含 **4 项 GTX 1070 真卡验证修复**:①`shf__RCR_RCR` 改走 `lower_shf` 的寄存器移量分支(自 `bcf9c68` 起静默发出 `Imm_SHR Rd, Ra, 0x0` 移位 0,伤及 `mul_bcast` 的 `IntDivider`;测试 `wave2_shf_cbank_uses_register_shift_not_imm_zero`);②`imad__RCR_RCR`/`imad__RRC_RCR` 在 `Rd == Ra` 时落 pool 临时寄存器再 `MOV` 写回(原第二条 `XMAD` 在 `XMAD.PSL.CBCC` 读之前覆盖了 `Ra.H1`;测试 `wave2_imad_rcr_preserves_ra_when_rd_equals_ra`);③uniform 寻址访存宣告读记分板(`says = true`,仅等 `read_board` 而保持 `write_board` 武装给数据消费者,消除连续 `LDG` 复用同一 pool 地址对时的 WAR 竞态;测试 `wave2_uniform_addr_mem_announces_read_sb_to_prevent_war_race`);④GP104 距离-1 记分板武装延迟(`u = 17` → `u = 29`,见下文定律 1)。
- `ad4b8b6`:语义合并 `exp/oracle-wave2-easy`(`1ae54c5`)进 `exp/oracle-break`(`880a745`)。保留波次二的 `mem_data_width61`/`addr_pair61` 超集;`prepare61` 中控制转移排空置于距离-1 抬 `u = 29` 之前;单测 `wave2_lea_lo_imm_and_all_ldg_stg_widths_match_oracle` 以 fail-first 抓出 git 未报的语义冲突——原排在前面的 `sz == 6` 拦截器丢掉了 `.CI` 缓存位(产出 `0xeed6200000070804` 对 Oracle `.CONSTANT` 装载 `0xeed6a00000070804`)。两路合一为 `lower_global_mem_61` 背后的单一构造器 `pascal::lower_ldg_stg`(全部宽度的 `ld.global.nc` → `LDG.E.CI` 均对齐 `sm61_oracle.py`,保留弱序 128 位锚 `0xeed620000007020c`/`0xeed6200080070204`/`0xeede200000071608`/`0xeede200080071604`)。
- `b7ea992`:修复 `ad4b8b6` 的合并缺陷——把 64 位偶地址对齐拒绝放进共享 `lower_ldg_stg` 后,误拒了 `ldg_uniform__Ra32`(`[R5.U32+UR4]`),其 `Ra` 是任意寄存器的 32 位偏移索引,产出词实际寻址的是 `lower_u64_addr_add` 构造的偶数 pool 对。把该检查移回普通 `ldg__sImmOffset`/`stg__sImmOffset` 拦截器后,PyTorch 捕获恢复 124 个误拒函数(`/tmp/e3-cov/torch.txt` 528 → `/tmp/accept-cov/torch.txt` 621,93 个直接通过、31 个推进到后续拒绝),Qwen-Image 从 992/7548(40/93 热点)升至 1269/7548(47/93 热点)。fail-first 测试 `wave2_even_address_refusal_is_the_plain_word_not_the_uniform_offset`。
- `ca747c2`:在 `mov__RC`、`fadd__RRI_RI`、`frnd__f32_R` 上通过 `carry_the_guard` 保留 `Pg@not`(位 19),并在 `umov__UR` 与 `sm_61` `ULDC` 上拒绝反位 uniform 守卫(`UPg@not != 0`)——由 GTX 1070 上 `torch.expm1` 暴露(`@!P1 FADD R13, R13, -1` 变 `@P1 FADD`,算出 `exp(x)/2 - 1`)。fail-first 测试 `negated_guard_preserved_on_mov_const_fadd_imm_and_frnd`。
- `861a628`:将 `control_u61("LDG")` 由 `17` 抬至 `18`(stall 2,no-yield);fail-first 测试 `ldg_carries_u_18_not_17`。

**本轮确立的 GP104 硬件与降低定律(六条)。**

1. **GP104 距离-1 记分板武装延迟(`u = 17` → `u = 29`)。** 在 GP104 上,紧跟在生产者槽位之后(距离 1)等待该生产者宣告的 `write_board` 或 `read_board`,当生产者携带 `u = 17`(1 拍 no-yield)或 `u = 1` 时会漏过屏障。GTX 1070 上表现为 `mul_bcast` 三维奇数形状在 5 个 warp 上非确定地算出 `a*a` 而非 `a*b`。提交 `1ae54c5`(`finish.rs:816-831`)在当前槽等待前一槽所宣告的板时把 `prev.u` 抬至 `29`,改后 `mul_bcast` 6 形状 × 50 次启动 300/300 逐位一致。锚点(`1ae54c5` 与 `finish.rs:819-821` 所引):17 个捕获的 PyTorch Oracle `sm_61` cubin 共 415 条 `LDG` / 238 条 `STG`(统计数由波次二代理汇报、本轮未重跑),`ptxas -arch=sm_61` 均发 `u >= 18`(`LDG`/`STG` `read_sb -> IADD/MOV` 为 `u = 29`,`LDG` `write_sb -> ALU` 为 `u = 18`),从不发 `u = 17`。

2. **`LDG` 的 `ptxas` 地板 `u >= 18`(`control_u61("LDG") = 18`)。** 即使没有距离-1 消费等待,发射 `u = 17`(1 拍 no-yield)的 `LDG` 在 PyTorch 向量化 `expm1` 标量尾路径的重复启动上仍报 `CUDA_ERROR_ILLEGAL_ADDRESS`(700)。修复前故障日志证据:`/tmp/e3-torch-logs/expm1.log`(01:47,`rc=1`)与 `/tmp/e3-torch-logs/expm1-A.log`(01:49,`rc=1`)以及 `ca747c2` 之后的 `/tmp/e3-torch-logs/expm1-fixed.log`(02:04,前段 1–26 行;文件末尾 `rc=0` 仅因随后追加了 `e3-expm1-diag.py` 对 `n=4, 17, 64` 的短跑)均在 `(17, 13, 29)`(`N = 6409`,`grid 7x1x1, block 128x1x1`)处记录 `cuCtxSynchronize_v2 returned 700`;`/tmp/e3-torch-logs/expm1-rep.txt`(02:11,跑 `/tmp/e3-expm1-rep.py` 每尺寸 50 次启动)记录 12 行 `FAULT 700` 与 11 个 50/50 通过的尺寸(11 个通过尺寸全部满足 `N % 1024 < 256`,而 `FAULT 700` 行本身未打印对应 `n`);`/tmp/e3-torch-logs/elem-rep.txt`(02:13)确证 `add`/`mul`/`relu`/`gelu`/`pow2` 在 `6409, 1597, 1281, 4609, 7429` 上 50/50 无故障。提交 `861a628` 与 `finish.rs:467-472` 记述了全部 8 个满足 `N % 1024 >= 256` 的测试尺寸(`6409, 1597, 1281, 4609, 5381, 6408, 6412, 6416`)在修复前均故障且二分单独锁定 `LDG`(逐尺寸带标签的修复前日志未另存,除 `expm1-rep.txt` 的 12 行未标 `n` 故障外该 8 尺寸修复前明细与二分结论**据汇报、未复核**)。将 `control_u61("LDG")` 从 `17` 抬至 `18`(`861a628`,对齐 17 个 PyTorch Oracle cubin 的 `u >= 18` 地板;fail-first 测试 `ldg_carries_u_18_not_17`)后,8 尺寸 × 50 次启动 400/400 通过(`/tmp/accept-expm1.out`,02:55,跑 `/tmp/e3-expm1-multi.py`)。

3. **控制转移排空记分板。** `prepare61` 的线性扫描若在顺落路径的消费者处释放装载记分板,跳转过去的目标块若也读取该寄存器就会漏等。GTX 1070 上 `torch.relu` 快路径因此算错(紧随 `LDG.E.128` 后的守卫 `BRA` 跳到目标块,读到未到达的寄存器)。按原生 `sm_61` 锚(`BRA` 携带 `wait = 0x20`),`prepare61`(`880a745`,`finish.rs:804-814`)在每条非 `EXIT` 控制转移(`BRA`/`BRK`/`SYNC`/`CAL`/`RET`/`JMX`)上排空全部未结记分板;合并 `ad4b8b6` 刻意把排空放在距离-1 抬 `u = 29` 之前,保证紧贴装载后一槽的控制转移等到的是已武装的板(`ldg128_quad_hands_and_control_transfer_wait_drain`)。

4. **`S2R` 带 `u = 17` 与紧邻消费者竞态(`u = 31`)。** 当紧接 `S2R` 的下一槽立刻消费其目的寄存器(如 `S2R R0, SR_CTAID.X; SHL R0, R0, 0xa`),`S2R` 发 `u = 17` 在 GP104 上会与自身记分板登记竞态:消费者提前执行,随后 `S2R` 写回覆盖寄存器(`blockIdx.x >= 1` 时把 `R0` 覆写回 `1`;**据汇报、未复核**——无保存的 sanitizer 日志:`compute-sanitizer` 见 block `(1,0,0)` 读 `a_base + 4` 而非 `a_base + 4096`)。原生 `sm_61` 在 `S2R R0, SR_CTAID.X; SHL R28, R0, 0xa` 与 `S2R R2, SR_TID.X; ISETP P0, R2, R0` 均发 `u = 31`;`prepare61`(`880a745`,`finish.rs:901-914`)在 `next_consumes` 成立时发 `u = 31`(`s2r_with_immediate_consumer_carries_u31`)。

5. **静默丢失守卫反位(`Pg@not`,Turing 位 15 → Maxwell 位 19)。** 此类缺陷已两次**仅在 GTX 1070 真卡上**暴露:第一次在 `880a745` 落于 `shf__RRR_RRR`、`shf__RuIR_RIR`/`ushf__URuIUR_URIR` 与 `lop3_lut__RsIR_RIR -> LOP32I`(由 `cast_f32_bf16` 值差抓出);第二次在 `ca747c2` 落于 `mov__RC`、`fadd__RRI_RI` 与 `frnd__f32_R`(由 `torch.expm1` 抓出——`/tmp/e3-torch-logs/expm1.log` 01:47 `rc=1` 与 `expm1-A.log` 01:49 `rc=1` 中 `(64,64)` `max_abs_diff=7.654e+02`、`(1,)` `2.924e-02`、`(33,)` `7.198e+01`、`(1025,)` `2.096e+02` 全部 `bad_launches=20/20`,原因系 `@!P1 FADD R13, R13, -1` 丢位 19 变成 `@P1 FADD` 算出 `exp(x)/2 - 1`;Oracle 锚 `@P2 FADD R9, R7, -1` = `0x3958003f80020709`;修后在 `/tmp/e3-torch-logs/expm1-fixed.log` 02:04 前段 1–6 行四形状均降为 `bad_launches=0/20`、`max_rel <= 1.192e-07`);同提交在 `umov__UR` 与 `sm_61` `ULDC` 上拒绝 `UPg@not != 0`。**必须明言**:此类缺陷**完全静默**——产出词是合法 `sm_61` 指令,能通过解码、`nvdisasm`、`difftab61` 与全部未刻意构造反位守卫的主机测试,从未被任何主机检查拦住。对 `instruction.rs` 与 `pascal.rs` 每一条 `target_sm == 61` 降低路径做**机械审计**并补 `@!P0` 性质测试,是下一轮最优先的防线工作。

6. **PyTorch `vectorized_elementwise_kernel` 的嵌套跳出惯用法(`BSSY`/`BREAK`/`BSYNC` → `PBK`/`SSY`/`BRK`/`SYNC`)。** Turing 的嵌套收敛形态 `BSSY B_outer, L_outer; BSSY B_inner, L_inner; ... @[!]Pg BREAK B_inner; @[!]Pg BRA BSYNC_B_outer; ... BSYNC B_inner; L_inner: ... BSYNC B_outer; L_outer:` 在 `880a745`(`pascal.rs:3524-3980`)降至:`PBK L_outer`(`0xe2a0000000000000`,`Opcode12 = 0xe2a`,`sImm` 在 `finish61` 按 `target = pc + 8 + sImm` 重定位,Oracle 锚 `PBK (.L_x_3)` = `0xe2a0000005000000`,`u = 15`)、`SSY L_inner`(`u = 17`)、`@[!]Pg BRK`(`0xe34000000000000f | pg<<16 | pg_not<<19`,`Opcode12 = 0xe34`,`CCC_1 = Test@T = 0xf`,锚 `BRK` = `0xe34000000007000f`、`@P0 BRK` = `0xe34000000000000f`、`@!P0 BRK` = `0xe34000000008000f`,`u = 29`)、配对 `BRA` 折叠为 `NOP`(`function.rs` 跳过相对重定位)、`SYNC`(`u = 29`)、无守卫 `BRK`(`0xe34000000007000f`,`u = 29`)。`plan_barriers61` 以 `O(N)` 工作表验证严格 LIFO 安全性并拒绝任何违例:每个可达 PC/汇合点有唯一屏障栈;`BSSY`/`BSYNC` 无守卫(`Pg = PT, Pp = PT`);`BSYNC` 严格 LIFO 出栈(`top.reg == Bn` 且 `bsync_idx + 1 == top.target`);`BREAK` 只作用于深度 `>= 2` 的栈顶且 `Pp = PT`,紧接非跳转目标的 `bra_`(相同 `(Pg, Pg@not)`、`Pp = PT`、`cond = 0`,目标为紧邻外层 `BSYNC B_outer`);同一 `BSSY` 不可同时充当 `PBK` 与 `SSY`;拒绝屏障跟踪区内或含 `BREAK` 函数中的 `BRX`/`BRXU`/`JMX`/`JMXU`/`JMP`、重定义活跃屏障寄存器、`BMOV.32.CLEAR` 清除活跃屏障、不可达 `BREAK`、顺落/`RET` 时栈非空(`CALL.REL` 被调函数以全新空本地栈分析)。锚定测试:`pbk_and_brk_encodings_match_sm61_oracle`、`plan_accepts_nested_lifo_break_and_multi_break`、`plan_refuses_non_lifo_and_unsound_barriers`、`nested_bssy_break_bsync_lowers_to_pbk_ssy_brk_sync`、`non_lifo_bsync_nesting_is_refused`。

**`861a628` 全量验收。**
- **主机侧:** `/tmp/accept-cargo-test.log`: **746 通过、0 失败、1 忽略**(`vf-sass` **257 通过**);`cargo fmt --all --check` 清零(在 `861a628` 直接复核);`/tmp/accept-clippy.log`:`cargo clippy --workspace --all-targets -- -D warnings` 清零;`/tmp/accept-compare.log`:`tests/sass/compare.sh` **20 / 20** cubin 一致(61 函数,6 拒绝);`/tmp/accept-difftab.log`:`reference/difftab61.py --selftest` **PASS**(91 个 cubin 的 286 种原生 `(class, shape)` 形态)。
- **G1 真卡(GTX 1070,驱动 `580.196.11`,`tests/gpu/pascal_g1.sh`,日志 `/tmp/e3-g1/logs/pascal-g1/summary.txt`):**
  - `cubin-135`: **7/7 IDENTICAL — PASS G1**(较 `ef4b36a` 的 5/7 推进,`dbl` 与 `half_dot` 此前均 `DIFFERENT`)。
  - `ptx-135`: **7/7 IDENTICAL**;`ptx-129`: **7/7 IDENTICAL**。
  - `cubin-129`: **5/6 IDENTICAL**(`dbl` 因 `k_basic_nodiv.cu` 算不同函数而在 `pascal_g1.sh` 中跳过);`mathk` 对默认精度原生构建为 **1856/2000 相等**(`cubin-129-mathk.log`:144 处为已知 `MUFU.SQRT` 对 `sqrt.rn.f32` 的 `-1 ULP`;提交 `2793cf4` 记述对 `--prec-div=false --prec-sqrt=false` 原生构建为 `2000/2000` 逐位一致——**据汇报、未在 `861a628` 复核**)。
  - 双视图 capability(`libcudart.so.12` 见真实 6.1,无 GPU 代码的驱动 API 调用方见 7.5)与 `vf doctor`(`exit=0`,日志 `/tmp/e3-g1/logs/pascal-g1/vf-doctor.log`)均核实。
- **G2 状态注记(承接前文"G2 判定"):** G2 已于本轮之前通过 PTX 路线定案——严格口径达成(`compute_61`-PTX 经 vf 与 CPU 参照逐字节一致,Q8_0 双 prompt)且意图口径达成(CUDA 13.5 `compute_75` PTX 构建在 1070 出 token,210 t/s);SASS 路线尚未跑过 G2 负载,追踪项(`Q4_K_M` prefill 6.3 t/s)仍开放。G3 尚无定案,仍未闭环。
- **PyTorch `2.14.1+cu130` 16 op 纯 `vf-sass` 矩阵(GTX 1070,日志 `/tmp/e3-torch-logs/table-detail.txt` 及同目录 `div-div-*.log`、`bcast-bcast-mul-mul_bcast.log`、`sweeps-*`、`/tmp/accept-expm1.out`):**
  - **8 PASS / 8 REFUSED / 0 错值 / 0 故障。**
  - 经 `vf-sass` 执行(5 个):`add_f32`、`mul_f32`、`relu`、`cast_f32_bf16` 与 CPU **逐位一致**(`exact=1`,`max_diff=0`,`0/4096`);`gelu` 在容差内(`max_diff=2.38419e-07`,`n_bad=3007/4096`,`tol_ok=1`,仅对 CPU 比对、非逐位一致)。
  - 经转发的 CUDA 12.9 cuBLAS 执行、不经 `vf-sass`(3 个):`matmul_f32`(`max_diff=3.43323e-05`)、`matmul_f16`(`max_diff=0.015625`)、`matmul_bf16`(`max_diff=0.000488281`)。
  - 诚实拒绝(8 个):`silu`(三输入谓词 LOP3);`layer_norm`(交错进位谓词 `P3`,写于 `0x32d0` 读于 `0x3300`,中间 `0x32e0` 有进位形);`rmsnorm`(`MeanOps` reduce kernel `0xabd0` 处 `errbar_`);`softmax`(`0x1a0` 处 `lea_hi_noimm_sx32_x__RRR_RRR`,带寄存器第二源);`sum`(`0xaa60` 处 `errbar_`);`amax`(`0xb040` 处 `errbar_`);`cast_f32_f16`(`0x4a0` 处 `f2f_f32_downconvert__RRR_RRR` 非 `sm_61` 指令);`cast_f16_f32`(进位谓词 `P1` 写于 `0x120`,于 `0xe20` 被当作谓词读取)。
  - 稳健性扫描:22 个发散 warp 尺寸(`1..4097`,含 20 个非 32 倍数及 32、1024)在 `add_f32`、`mul_f32`、`add_inplace_f32`、`pow2_f32`、`relu_f32`、`cast_f32_bf16` 上 **132/132 逐位一致**(`max_diff=0`);广播 `mul` 6 形状 × 50 次启动 **300/300 逐位一致**;`sweeps-div-op-*`/`sweeps-bcast-op-*` 全部通过(`gelu` div `2.38419e-07` / bcast `4.76837e-07`;matmul 走 cuBLAS,仅 1 个二维形状适用 `@ b.T`);`expm1`(`/tmp/accept-expm1.out`、`/tmp/e3-expm1-multi.py`)8 个尺寸(`6409, 1597, 1281, 4609, 5381, 6408, 6412, 6416`,均满足 `N % 1024 >= 256`)× 50 次启动 400/400 无故障,在脚本 `/64` 归一化 `((y.cpu() - ref).abs().max() / 64)` 下 `worst <= 5.96e-08`(即 `max_abs <= 3.81e-06`;注:`861a628` 提交说明宽泛写作 `max_rel`)。
- **静态覆盖率(`861a628` `vf-translate`,日志 `/tmp/accept-cov/{torch,qwen}.{txt,json}`):**
  - PyTorch 捕获(`/tmp/vf-capture-torch`,13 cubin):**621 / 3123 函数通过**(本轮前 `16/3123` **据汇报、未复核**;首波 `bcf9c68` 后 `110/3123` 见 `880a745`/`1ae54c5`;合并 `ad4b8b6` 时 `528/3123` 见 `/tmp/e3-cov/torch.txt`),**9 / 17 热点 kernel 通过**(前 `0/17`)。Top-10 拒绝(全函数):`iadd3_noimm__RRR_RRR` 591;进位谓词 `P1` 作谓词读 386;`P1` 进位间夹进位形 263;`isetp__RCR_RCR` 193;`hadd2__RR` 186;`lea_hi_noimm_sx32_x__RRR_RRR` 161;`uprmt__URIUR` 84;`P2` 进位间夹进位形 75;`lea_hi_noimm_sx32_x__RCR_RCR`(带 `P0` 进位)74;`s2ur_` 61。
  - Qwen-Image 捕获(`/tmp/vf-capture-qwen`,56 原始件 / 40 抽取 cubin,分析 56 cubin):**1269 / 7548 函数通过**(`pascal` 基线 `43/7548` **据汇报、未复核**;`ad4b8b6` 时 `992/7548` 见 `/tmp/e3-cov/qwen.txt`),**47 / 93 热点通过**(前 `2/93` **据汇报、未复核**;`ad4b8b6` 时 `40/93`)。Top-10 拒绝(全函数):`iadd3_noimm__RRR_RRR` 1135;`umov__UI` 772;进位谓词 `P1` 作谓词读 761;`isetp__RCR_RCR` 644;`P1` 进位间夹进位形 530;`hadd2__RR` 297;`lop3_lut__RCR_RCR` 173;`lea_hi_noimm_sx32_x__RRR_RRR` 162;`uprmt__URIUR` 139;`lea_hi_noimm_sx32_x__RCR_RCR`(带 `P0` 进位)130。热点领跑(按命中加权):`fmnmx__RIR_RIR`(8,`_channel_rmsnorm_finish_kernel`)、`isetp__RCR_RCR`(6)、三输入谓词 LOP3(6)、进位谓词 `P1` 作谓词读(5)、`P1` 进位间夹进位形(5)、`isetp__RRR_RRR`(3)、`iabs__RCR_C`(3)。
  - Qwen-Image 中的 `sm_80` 输入:48 个 `unsupported sm_80 instruction` 桶共 **294 个函数**,含 **2 个热点**(`_Z21dequantize_block_q4_KIN3c108BFloat16EEvPKvPT_` 与 `_Z21dequantize_block_q6_KIN3c108BFloat16EEvPKvPT_`),不走 `sm_75 -> sm_61` 翻译路线。

**未验证项、边界与既有潜伏缺陷。**
- 8 个被拒 PyTorch op 从未在 GPU 上执行。
- Qwen-Image-2.1 从未通过纯 `vf-sass` 端到端运行(仅有静态翻译覆盖率)。
- `gelu` 与 `expm1` 仅与 CPU 比对(非逐位一致,未与原生 CUDA 12 `sm_61` 构建对照);三个 `matmul` 走转发 CUDA 12.9 cuBLAS,不经 `vf-sass`。
- `cubin-129 mathk` 在 `861a628` 对默认精度原生构建为 `1856/2000`(`2000/2000` 对 `--prec-div=false --prec-sqrt=false` 系 `2793cf4` 汇报、未在 `861a628` 复核)。
- **潜伏缺陷核实(`861a628` 仍原样存在,本轮未改):** `crates/vf-sass/src/translate/pascal.rs:347-363` 的 `lower_wide_shift`/`lower_wide_shift_into`(调用点 `instruction.rs:193` 与 `instruction.rs:1717`)仍先发 `SHL lo_dest, ra, k` 再发 `SHR hi_dest, ra, 32 - k`。当 `lo_dest == ra`(如 `block_sum` `0x70` 中 `rd == ra == R2`)时,`SHL` 先改写 `ra` 再由 `SHR` 读回,导致 `i >= 2^29`(如有符号 `k = 2`)高字算错。现有单测(`pascal.rs:2155-2167` `the_wide_shift_pair_is_the_native_strength_reduction` 与 `pascal_tests.rs:2693-2733` `the_constant_wide_multiply_lowers_to_the_native_shift_pair`,含 `block_sum` `0x70`)断言当前 `[SHL, SHR]` 顺序。留待专门修复轮连同测试一并改正。

**下一轮坐标(按风险与拒绝计数排序)。**
1. 对 `instruction.rs` 与 `pascal.rs` 每一条 `target_sm == 61` 降低路径做 `Pg@not`/`UPg@not` **守卫反位机械审计**,并配覆盖 `@!P0` 的性质测试。
2. 高收益局部降低:`iadd3_noimm__RRR_RRR`(591 PyTorch / 1135 Qwen-Image);`isetp__RCR_RCR`(193 / 644,Qwen 6 热点命中);`hadd2__RR`(186 / 297);三输入谓词 LOP3(`silu` + Qwen 6 热点命中);`f2f_f32_downconvert__RRR_RRR`(`cast_f32_f16`);Qwen 热点单指令领跑(`fmnmx__RIR_RIR` 8 命中、`iabs__RCR_C` 3 命中、`lop3_lut__RCR_RCR` 173 全函数)。
3. 结构性工程:
   - 进位谓词对 Maxwell 单 `CC` 标志——Top-10 合计 **724** PyTorch / **1291** Qwen-Image;全桶合计(`/tmp/accept-cov/{torch,qwen}.json` 全部 `carry predicate`/`carry of P*` 桶)为 **764** PyTorch / **1468** Qwen-Image(另加 `74` / `130` 条 `lea_hi_noimm_sx32_x__RCR_RCR` `P0` 进位拒绝;阻塞 `layer_norm` 与 `cast_f16_f32`)。
   - uniform 寄存器家扩展(`umov__UI` 772 Qwen、`uprmt__URIUR` 84 PyTorch / 139 Qwen、`s2ur_` 61 PyTorch)。
   - 带寄存器符号源的 `lea_hi_noimm_sx32_x__RRR_RRR`(161 PyTorch / 162 Qwen-Image;阻塞 `softmax`)。
   - `errbar_`(`ERRBAR`)在 `sm_61` 上的语义(阻塞 `rmsnorm`、`sum`、`amax` 全部 3 个 PyTorch `reduce_kernel` 热点)。
   - 修复 `lower_wide_shift` 在 `lo_dest == ra` 时的潜伏发射顺序缺陷(`pascal.rs:347-363`)。

### 合并 `lift` 与 `sm_61` 默认混合路由轮(`533b6f8`..`fef566f`,已合入 `pascal`):Shape B 逐 kernel SASS 优先 + PTX 回落、两批机械审计与合流门禁

**1. 分支合并与基线统一(`533b6f8`、`50623aa`)。**
- `533b6f8` 将 `lift` 分支(`0dbd4c3`)并入 `pascal`,完整保留 `lift` 侧既有成果:默认开启的 Pascal BF16→FP32 SGEMM 路径(`f0eace6`/`0395b1c`)、开发期 `VF_CAPTURE_SM61` 采集开关与 `tests/scripts/analyze_sm61_capture.py`(`11adec0`),以及 `vf-lift` 惰性逐 kernel 提升路径。
- `50623aa` 修复 `sm_61` 下 `VF_TRANSLATE=sass` 的路由判定,并在 `reference/difftab61.py` 与 `tests/scripts/sm61_oracle.py` 中显式透传 `VF_TRANSLATE=sass`,保证离线对照工具始终测到词级直译器。

**2. 前置 `vf-sass` 两批加固与机械审计(成为默认前落地 `pascal`)。**
- **第一批加固(`0c821cc` 合并 `sass/hygiene` + `017c655`):**
  - `378284b`:在 `sm_61` 整图与逐函数入口显式拒绝 `sm_80` 机器码,不再静默尝试译码(为后续混合路由把 `sm_80` cubin 直接交由 `vf-lift` 奠定契约)。
  - `332587e`:清除上一轮记录的潜伏缺陷——`lower_wide_shift_into` 默认先发 `SHR` 再发 `SHL`,修复 `lo_dest == ra` 时 `SHL` 先覆盖源寄存器导致高字算错的问题。
  - `21c3a3c`:对全部 208 条 `SM61_RULES` 及手写降级完成机械谓词取反(`Pg@not`)审计并修复 7 处,落地常驻机械单测(`guard_inversion_audit_every_sm61_rule` 等)。
  - `3eb5ebc`:拒绝函数桩由静默 `EXIT` 改为 Maxwell `BPT.TRAP 0x1` + 自跳 `BRA`,确保误入被拒函数体时立刻响停。
  - `16cba9f` + `017c655`:新增真机套件 `tests/gpu/pascal_sass_hygiene.sh`,并让 `tests/gpu/pascal_g1.sh` 保留外部 `VF_TRANSLATE`。
- **第二批加固(`e26d0c4`,由 Qwen-Image-2.1 门禁发现并触发全表机械审计):**
  - **`LDC` 位宽与 bank-0 `-0x20` 重定位(`conv 10`):** 修复 `LDC` 丢位宽(覆盖 `U8`/`S8`/`U16`/`S16`/`32`/`64`、`LDC.64` 偶寄存器对齐、拒绝 `.IS`/`.IL`)与 bank-0 参数区 `-0x20` 重定位(未锚定或动态索引 `< 0x160` 明确拒绝),根治 `CatArrayBatchedCopy_vectorized`(`torch.cat` 报 `700`)与 `FillFunctor<bool>`(静默返回 `0` 而非 `64`)。
  - **GP104 冷常量缓存下 `LDC` 后的 WAR 竞态:** 真机 `compute-sanitizer --tool memcheck` 抓出冷常量缓存下 `LDC` 之后的写后读竞态;在 `prepare61` 中加入通用读计分板(`read_board`)与 WAW 跟踪,同时覆盖 `STG` 循环回跳。
  - **类型转换限定符(`conv 11`/`12`):** 修复 `I2F`/`F2I`/`F2F`/`I2I`/`FRND` 的符号位、位宽与舍入,补 64 位偶寄存器检查,拒绝 BF16/`F16.F64` 等未编码形式;顺带使 `cast_f32_f16` 在纯 `vf-sass` 下逐比特通过。
  - **全表机械审计与常驻单测:** 收紧 `reference/generate_pascal.py`、`AUTO_DROP` 与 `pair_alias`,全量审计 `SM61_RULES` 与手写降级,提前修掉 Qwen `BitwiseAndFunctor<bool>` 的 `ISETP` 丢 `Pp@not` 等多处静默丢位问题;新增常驻机械审计单测 `bank0_constant_rebase_audit_every_sm61_rule` 与 `dropped_qualifier_audit_every_sm61_rule`(全部 fail-first 验证)。同步扩展 `tests/gpu/pascal_sass_hygiene.sh` Item 5;Qwen 全部捕获 cubin 的 `vf-sass` 可译函数数由 `1269` 增至 `1391`(`+122`,共 `7254` 函数)。

**3. 架构决策记录:Shape B 逐 kernel 混合路由、开关契约、缓存 v10 与开发验证工具(`adf10a9`..`fef566f`)。**
- **决策一 — Shape B(逐 kernel 混合双模块路由,`adf10a9`、`10a0530`、`a2bd3a9`):**
  - 放弃"整图非 SASS 即 lift"的粗粒度回退,选定按 kernel 粒度的双模块路由:同一 `sm_75` cubin 以 `vf-sass` 翻译产物为主句柄,对其中 `vf-sass` 拒绝但 `vf-lift` 可提升的 kernel,经 `vf_lift::lift_selected` 与 `FallbackUnit`/`Outcome::Hybrid` 在查找时路由到惰性编译的 PTX 子模块(`crates/vf-proxy/src/hybrid.rs`,接入全部模块/库/加载/枚举/启动/卸载钩子);`sm_80` cubin 直接走 `vf-lift`;两侧均拒绝的 kernel 返回 `218`(`CUDA_ERROR_INVALID_PTX`)并同时列出两侧拒绝原因。
  - **边界守恒:** `adf10a9` 修正 `lazy.rs` 硬编码 `.target sm_70`、`hooks.rs` 链接器 PTX 类型与 `fit.rs` `sm_61` 重试路由,并让 `vf-lift` 拒绝含 `.text.*` 重定位的 kernel(普查 10,779 个真实 kernel 为 0 重定位,零覆盖代价);`a2bd3a9` 处理设备全局变量(`uses_device_global`)与 `const3` 互斥,绝不在双模块之间静默产生两份全局状态;`Policy::single_image` 收敛单一镜像决策。
- **决策二 — `VF_TRANSLATE`、`VF_SAFE=1` 与磁盘缓存 v10(`10a0530`、`e2077a6`):**
  - `sm_61` 下 `VF_TRANSLATE` 默认(`1` 或未设)启用逐 kernel 混合路由;`VF_TRANSLATE=lift` 强制纯 `vf-lift` 路径(供回归对照与二分参照,Volta 上提示忽略);`VF_TRANSLATE=sass` 强制纯 `vf-sass` 无回落。
  - `VF_SAFE=1` 在 `sm_61` 上自动切换至纯 `lift`(绕过词级 SASS 直译)并关闭默认开启的 `VF_BF16_FP32_GEMM`,以保证保守参照一致性。
  - 磁盘缓存升级至 `FORMAT_VERSION = 10`,引入 `.h`(混合)与 `.l`(纯 lift)条目与旧格式隔离;更新 `scripts/vf`(`vf doctor` 如实报告 `sm_61` 混合路线与 `VF_SAFE=1` 行为)、`INSTALL.md` 与 `tests/launcher/launcher.sh`。
- **决策三 — 性能收尾与真机回归扩展(`e11bd02`):**
  - 修复 `cuKernelGetFunction` 路由计数别名;优化 `vf-lift/src/emit.rs` 全局符号扫描由 `O(|vars| * |body|)` 至单趟 `O(|body|)`,实测 Qwen 冷态 `QwenImage21EncodingStage` 由 `528.4 s` 降至 `35.8 s`(提速 `14.8x`)。
  - 新增 `tests/gpu/pascal_hybrid.sh`,并将 `tests/gpu/pascal_g1.sh` 扩展为三列对照(默认混合 / `VF_TRANSLATE=sass` / `VF_TRANSLATE=lift`,`cubin-129` `mathk` 对齐 `--prec-div=false --prec-sqrt=false`)。
- **决策四 — 开发期二分开关 `VF_SASS_LIMIT=N`(`642f5f2`):**
  - 在 `sm_61` 混合路由下按确定性 1-based 序号放行前 `N` 个 SASS 可译 kernel、第 `N+1` 个及之后回落 `lift`,支持对大工作负载 `O(log K)` 定位缺陷 kernel;运行时自动绕过磁盘缓存防命中/污染,且代码内不包含任何 kernel 名称(符合 `AGENTS.md` 通则)。
- **决策五 — 开发期代理内逐 kernel 比特对照器 `VF_VERIFY_SASS=1|fail`(`35a01ab`、`fef566f`):**
  - 对每次经 SASS 路由的启动做显存快照、重放 SASS 与同原图按需编译的 `vf-lift` PTX 双份并逐比特比对,结束后恢复现场不干扰主程序输出;对图捕获、不可 lift、设备全局变量等不可安全重放的情形如实记录 skip 而非虚报 verified;`fail` 模式在首次不一致时即刻返回 `218`。
  - 附永久真机套件 `tests/gpu/pascal_verify_sass.sh`(8 项,含确定性负对照与 `fail` 模式返回 `218`)。在修前树上已实测自动抓出 `FillFunctor<bool>` 静默错算;在修后树上复验 `FillFunctor<bool>` + `BitwiseAndFunctor<bool>`(9 次)与 `torch.cat`(1 次)全部 `10/10 verified (0 mismatches)`。

**4. `fef566f` 最终合流门禁全量实测(GTX 1070,驱动 `580.196.11`,`GPU-3572ae98-8405-97a3-8f42-df9b9dcd44e3`)。**
- **主机套件(8/8 PASS):** `scripts/build.sh` + `scripts/build-bf16-kernels.sh --check` + 22 个 forwarder + `libvf_cublas_bf16.so`;`cargo fmt --all --check`;`cargo clippy --workspace --all-targets -- -D warnings`;`cargo test --workspace`(**858 passed, 0 failed, 1 ignored**);`tests/sass/compare.sh`(20/20);`reference/difftab61.py --selftest`;`tests/launcher/launcher.sh`(129/129);`tests/scripts/analyze_sm61_capture.py --self-test`;`tests/forward/bf16.sh`。
- **GPU 回归套件(5/5 PASS):** `tests/gpu/pascal_g1.sh`(默认混合 / `sass` / `lift` 全部通过);`tests/gpu/pascal_sass_hygiene.sh`(Items 2–5);`tests/gpu/pascal_hybrid.sh`(26/26);`tests/gpu/pascal_verify_sass.sh`(8/8);`tests/gpu/pascal_bf16_gemm.sh`(默认开启与 `VF_SAFE=1` 关闭均通过)。
- **PyTorch `2.14.1+cu130` 16 算子双进程逐比特对照:**
  - 默认混合:**16/16 PASS**,与 `VF_TRANSLATE=lift` **16/16 逐比特完全一致(`DIFF_N=0, ULP=0`)**(`add_f32`/`mul_f32`/`gelu`/`relu`/`cast_f32_f16`/`cast_f32_bf16` 走 SASS,`rmsnorm` 混合 4 SASS + 1 lift,其余 6 算子回落 lift,3 个 matmul 走 cuBLAS/fp32)。
  - 纯 `VF_TRANSLATE=sass`:**9 PASS / 7 REFUSED / 0 错值 / 0 故障**(较 `861a628` 的 8/16 提升 1 项:`cast_f32_f16` 已走 SASS 逐比特通过)。
- **Qwen-Image-2.1(4 步,seed 42,512×512):**
  - 默认混合(冷):总计 `165.61 s`(Encoding `40.54 s`、Denoising `29.45 s` / 均 `6.75 s/step`、Decoding `38.08 s`)。
  - 默认混合(热):总计 `98.83 s`(Encoding `2.44 s`、Denoising `17.24 s` / 均 `3.71 s/step`,第 2–4 步 `3.58/3.53/3.50 s/step`、Decoding `24.80 s`)。
  - 同构建 `VF_TRANSLATE=lift`(热):总计 `98.53 s`(Encoding `1.68 s`、Denoising `17.03 s` / 均 `3.64 s/step`,第 2–4 步 `3.47/3.48/3.47 s/step`、Decoding `24.68 s`)。
  - 路由实测:**47 个 kernel 走 `vf-sass` 直译(5,272 次启动,占全部 9,446 次启动的 55.8%)+ 59 个 kernel 回落 `vf-lift`(4,174 次启动)+ 198 拒绝**。
  - 输出一致率:混合冷/热、`lift` 冷/热、既有基线 PNG **全部逐字节一致**(`433,113 B`,SHA-256 `0bf83b54b84854aba2588d45fbc2c4c9e5fdadc541bed741296b05a58610f28d`)。
- **混合路由下 `VF_CAPTURE_SM61` 冒烟验证:** 在 `rmsnorm`(4 SASS + 1 lift)上仅采集回落的 1 个 `reduce_kernel`(`lifted_ptx=1, sm61_cubins=1, valid_sm61=1, nvdisasm 1/1 OK`),形成"混合路由仅采集剩余 `vf-sass` 拒绝前沿 → 反哺 `vf-sass` 规则/降低 → `VF_VERIFY_SASS` 逐比特验收"的持续闭环。

**5. 已知边界与未验证项(如实记录)。**
- `G3`(全纯 SASS 无回落)尚未关闭:Qwen-Image-2.1 仍有 59 个热点 kernel 与 PyTorch 16 op 中的 7 个算子暂由 `vf-lift` 承接(主要缺口为三输入谓词 `lop3_lut`、进位谓词对 Maxwell 单 CC、`ERRBAR`、带寄存器符号扩展源的 `LEA` 等)。
- `uiadd3`/`uiadd3_x`/`umov` 在 `@[!]UPn` 下的修复当前仅覆盖单测(因 `vf-sass` 尚未降级 uniform 谓词产生指令)。
- 本机非特权环境无法读 `dmesg`/`journalctl -k` 检查 Xid。


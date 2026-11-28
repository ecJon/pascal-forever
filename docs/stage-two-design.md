# 阶段二工程设计：元数拆解、谓词合成、HMMA→FFMA 降级

翻译器运行时的三项指令选择器工程。数据地基（解码表/规则表/距离表/装配模板）已全部就位。

## 1. 元数差异族的指令序列拆解

### fadd 三元（`fadd__RRR_RR` 缺 Rc → Maxwell FADD 二元）

Turing `FADD Rd, Ra, Rb, Rc`（三元加）→ Maxwell 两条：

```
FADD Rtmp, Ra, Rb    // SM61_ASM_TEMPLATES['FADD']（已有装配模板）
FADD Rd, Rtmp, Rc
```

- **临时寄存器**：翻译器持有虚拟寄存器池（普通 R 域的空闲槽——从函数的寄存器足迹分配，
  写前读后释放；与 stock VF 的 `docs/translator.md` "borrow" 机制同构）
- **谓词传播**：源 Pg 复制到两条（Maxwell FADD 有 Pg 位——装配模板 setter 直接填）
- **调度**：第一条与第二条之间的停顿取 `distances-sm61.tsv` 的 FADD 行（stall=4）
- **舍入**：两次舍入 vs Turing 一次舍入——**精度边界**：CUDA 语义中 fadd 三元按无限精度
  加再舍入一次；两条 FADD 是两次舍入。对图形/推理负载可接受（文档明示），严格场景拒绝

### mufu 双源（`mufu__RRR_RR` 缺 Rb → Maxwell MUFU 单源）

Turing MUFU 的第二源是**比例因子/特殊输入**（rcp 的分母修正等）：逐助记符映射——

- `mufu.rcp`/`mufu.sqrt`：单源形式成立，Rb 是舍入/修正提示 → drop+allowed（nomod 同型）
- `mufu.lg2/ex2`：同上
- 双源真参与的特殊形式：拒绝（语料无覆盖，无已知语义）

### hset2 二元比较（`hset2__RR` 缺 Rc → Maxwell HSET2 二元）

Turing hsetp2 三元比较（c 参与）→ Maxwell HSET2 二元 + 一条辅助：c≠0 场景拆 `ISETP`
+ `SEL` 两谓词合成——归入谓词合成框架（§2），单独列模板。

## 2. 谓词合成（Pu 57 + Pp 18）

### Pu（统一变体的第二谓词）

实测（DECISIONS-413 定稿）：Pu 携带真实值（P0 等）。合成方案：

```
Turing: ATOM Rd, Ra, Rb @!Pu   （双谓词）
Maxwell: ATOM Pg', ...          （单谓词）
  Pg' = Pg AND Pu  →  谓词寄存器分配：若空闲谓词槽（P5/P6 常空闲）：
  ◎ PSEL 不存在（Maxwell 无谓词运算指令）→ 用 BRA 包裹或
  ◎ 复合条件：MAXWELL 无 AND 谓词 → 前导分支：
      @!Pskip  BRA end   （Pu 假则跳过）
      ATOM ...      （Pg 原）
      end:
  ——控制流级展开（基本块拆分），翻译器的 CFG 阶段
```

**前提**：翻译器要有 CFG（基本块/支配树）——stock VF 的翻译器按函数直线流工作，
CFG 是新增组件（stock `docs/translator.md` 未含）。工作量：数周级。

### Pp（分支谓词）

条件分支 → Maxwell 谓词分支已有 `@P0 BRA`（BRA 的 Pg 位，装配模板已含 setter）——
**Pp 实际上只需谓词寄存器号搬运**（Turing Pp → Maxwell Pg 位），此前判定"语义危险"的
是 drop（丢失条件）；正确映射是 move（Pp → Pg 位）。**修正 DECISIONS-413**：Pp 18 对
可机械处理（move 而非 drop）——本会话时间外，下一会话首项。

## 3. HMMA→FFMA 降级

Turing HMMA.1688.F32（8x8x4 张量积）→ Maxwell FFMA 序列：

- 每个张量积 = 8 个 FFMA（k 维展开），加 lane 间数据重排（SHFL 前导）
- 装配模板：FFMA 已有；SHFL 已有；序内停顿取 distances 表 FFMA 行（stall 4）
- 产约 1 指令/2 FLOP → 1070 的 FP32 吞吐 ~5 TFLOPs 下 HMMA 替代效率约 1/8 张量峰值——
  可接受（对照 volta-forever 在 V100 的实测先例）
- **设计细节**：A/B fragment 的 lane 布局转换表（Turing HMMA 的寄存器布局 → Maxwell
  FFMA 的操作数序）——`docs/pairs.md` 的 Q 排列分析可复用（Volta 语义近 Turing）

## 优先级与依赖

1. **Pp 修正落地**（move 非 drop，纯规则表改动，下一会话首项）
2. HMMA→FFMA（数据/模板全备，lane 布局表是唯一新设计）
3. fadd 拆解 + mufu 定性（borrow 机制 + 精度边界决策）
4. Pu 谓词合成（依赖 CFG 组件——最大工程）

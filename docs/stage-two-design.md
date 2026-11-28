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

## 3. HMMA→FFMA 降级（定性修正：从零工程）

**移植源修正**（最终定性）：vf-ptx 的 f16 mma 降级终点**也是 HMMA.884 对**（scaled.rs：
"8 个 mma.m8n8k4 = 32 Volta HMMA steps"——Volta 有 HMMA 硬件，vf-ptx 不产 FFMA 序列）。
**HMMA→FFMA 的 SASS 级拆解没有移植源，是从零工程**：

- 数学核心（hmma_lower.py + pairs_model.py 已校准）：lane 表（1024/0 验证器数组）+ FFMA
  序列（8 输出 f32/lane × 4 k = 32 FFMA）
- **半字公式定型阻塞于外部文档**：内部权威源已穷尽——pairs_model.py 给了行归属数组
  （1024/0），stock matrix.rs 的实现是运行时 SHFL 动态形式（无静态公式可提取）；
  ROWS_OF_A/B 的 lane→行对/半字完整语义需要 NVIDIA 的 fragment 布局规范定型
  （verify harness 已就绪，外部文档到位后可直接闭环）；
  跨 lane 的 A/B gather 复用 stock 的 SHFL 机制（borrowed.rs 池 + ctx.lane）
- 当前状态：target_sm==61 的 HMMA 显式拒绝（正确行为——拒绝优于错误翻译）
- 工作量估计：数周（lane 公式定型 + SHFL gather 移植 + FFMA 链装配 + 验证）

## 优先级与依赖

1. **Pp 修正落地**（move 非 drop，纯规则表改动，下一会话首项）
2. HMMA→FFMA（数据/模板全备，lane 布局表是唯一新设计）
3. fadd 拆解 + mufu 定性（borrow 机制 + 精度边界决策）
4. Pu 谓词合成（依赖 CFG 组件——最大工程）

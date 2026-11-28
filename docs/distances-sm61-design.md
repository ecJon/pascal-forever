# distances-sm61 的初步测量设计

翻译器的停顿距离表（`distances.tsv`：写者类型 × 助记符 → 建议停顿），阶段二的第一项工程。

## 方法论（照搬 stock 的 distances.py 管线）

1. **语料**：`tests/kernels/calib/*.cubin`（8 内核，366 条真实 sm_61 指令——已有）+ PyTorch cu126
   轮子的原生 Pascal cubin（大规模真实代码，待下载）
2. **测量**：对每个 cubin 的每对（写者指令，读者指令）按 `latency.py` 的方式抽取：写者种类
   （`operation_sets(57)` 的 pipe 集——sm57_2.txt 已确认存在）、写者助记符、写与读之间的距离。
   Maxwell 的调度信息在**控制字**（88 位记录的高 24 位）——从 cubin 的 `.text` 段按 16 字节
   记录（64 位指令 + 64 位控制）读取，或用 denvdis 的 `nvd -S` 输出交叉验证
3. **产表**：`merge.py`/`distances.py` 聚合成 `distances-sm61.tsv`（同 stock 形状），行 =
   `(writer_kind, writer_mnemonic|'=NAME', reader_kind, distance)`，由 `generate.py` 的
   `emit_distances` 消费（`Machine(distances=...)` 参数已就绪）
4. **验证**：native Pascal 代码（nvcc 产物）的停顿分布与表的一致性（stock 的
   `compare.py` 同款）

## 关键的不确定点（开工前须知）

- Maxwell 的控制字布局（stall count / barrier / wait 位的准确位置）——denvdis 的
  `nvd -S`（scheduling tables）与博客文档可校准；`doc/pairs.md` 的解码器不含控制字
- 2-issue（sm57 `ISSUE_SLOTS 2`）与 Volta 1-issue 的距离语义差异——表行的语义要按
  Maxwell 的双发射重定义
- Pascal 无 scoreboards（Volta 引入）——`scoreboards.py`/`pending.py` 的观察不适用

## 与 HMMA→FFMA 降级的关系

HMMA→FFMA 的降级序列（`docs/translator.md` 的机器码翻译）产出的 FFMA 链的停顿建议直接
取自本表（FFMA 行）——本表是降级设计的性能地基。

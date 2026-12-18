---
name: ascendc-operator-precision-debug
description: 定位 AscendC 算子数值偏差、全零、NaN、Inf 和不稳定输出，设计最小复现并核对修复。
---

# 先找第一个出现偏差的位置

沿用失败样本、相同权重与目标 dtype。先比形状、非有限值位置、首错坐标和误差分布。对有写回的算子保留原输入，独立计算参考值。输出为空时可验证结构，数值覆盖单独说明。

有已解码的浮点 .npy 时，可在技能目录直接运行 `python -X utf8 scripts/compare_arrays.py actual.npy ref.npy --atol 0.001 --rtol 0 --axis 0`。按实际容差调整，axis 逐切片输出。相对 L2 只在双方有限的位置计算，参考范数为零时留空。非有限值在预期有限的任务中计错。脚本和诊断模板退出 0 为通过、1 为出现不匹配、2 为空或未完成，异常时看实际错误。

量化、非零 offset、校准与整模结果不一致，读[分层对照](references/quantized-comparison.md)。

## 按误差特征选实验

下表用于选择调查方向，不给出根因。候选必须结合实际 API、输入与最小判别实验核实，不能仅凭一次通过或失败排除整个问题类别。

| 现象 | 候选解释 | 判别方向 |
|------|-----------|--------|
| FP16 失败，FP32 通过 | 中间范围、舍入/下溢、累积精度或不同计算路径 | 固定输入，检查首次异常中间值、dtype 与实际分支；不直接要求所有计算升精度 |
| 输出全零 | 输出未写、偏移错误、数值下溢或合法零值 | 对照非零输入、CopyOut 覆盖与中间结果 |
| 输出含 NaN/Inf | 输入非有限、定义域、溢出或无效数据读取 | 先确认输入，逐步定位首个非有限值 |
| 全部偏差，CosineSim≈1 | 缩放、公式或系统性舍入差异 | 对照绝对误差、参考值与比例，cosine 本身不证明精度合格 |
| 周期性/条纹状错误 | tile、stride、搬运或分核布局相关 | 将首错与实际索引、tile/核边界对齐 |
| 仅尾部元素错 | 尾块长度、mask 或对齐 | 对照边界前后输入与真实分配范围 |
| 多次运行结果不同 | 输入/状态变化、并发更新或执行同步等 | 先固定并核对输入、shape、状态与分支，再选择同步隔离 |

已有证据能解释差异时直接验证改动。需要新证据时选一个能区分候选的实验。例如错误每隔 128 个元素出现，保持数据分布，改变合法行宽或 tile 大小，观察错误跟着逻辑坐标还是物理边界走。

- [数值稳定性](references/numerical-stability.md)与[最小复现](references/failure-reduction.md)分别处理公式与样本缩减。
- [代码检查与插桩](references/debug.md)包含同步、搬运、分核和诊断方法。插桩选首错 tile，隔离用的全局同步在验证修复时去掉。
- [精度模板](scripts/debug_precision_template.py)面向预期有限的实数浮点输出。先换占位符、设备、独立参考、算子允许的形状及真实容差。若定义允许非有限值，按契约另核对位置与符号。

## 修复后

1. **移除所有调试插桩**（printf/DumpTensor），或用 `#ifdef DEBUG_PRECISION` 包裹
2. 若变更涉及编译产物，确认复验加载了新版本
3. 运行原失败用例及受影响的已有精度测试，按本次变化覆盖边界、dtype、尾块；未变且仍适用的结果可以复用，注明绑定的源码与输入。
4. 仍失败时更新假设和最小反例；重复尝试没有区分新假设的价值时停止重跑，说明已排除项、剩余缺口及下一项有价值的验证。遵守用户约定的实验范围与预算。

区分数值误差、明确承诺的 batch/chunk 不变性与端到端生成质量。容差或 bitwise 比较由契约决定，数学等价不自动要求逐位相同；单算子通过也不证明整模型质量或性能通过。确认根因后按需检查共享 helper、配对操作和相邻 dtype 的同类实例，不扩成默认全库审计。

### 交付

调试完成后说明具体触发条件、根因证据或当前候选、修复与实际验证范围；仍有缺口时写清其对结论的影响。经验只保留可复用的内容，不凑条数，不只回复「已修复」。

---

## 典型案例（按需加载）

检查数值公式、舍入与中间范围时读 [数值稳定性](references/numerical-stability.md)；将大现场缩成可复现用例时读 [保留原故障的最小复现](references/failure-reduction.md)。不要因新增参考而重采已具备的材料。

定位到疑似根因后，加载对应案例了解完整排查过程：

| 误差现象 | 案例文件 | 何时加载 |
|----------|---------|---------|
| FP16 挂 FP32 过，全部偏差 | [`examples/fp16-no-upcast.md`](examples/fp16-no-upcast.md) | 怀疑升精度缺失 |
| 首错在 tile 边界，周期 = tileLength | [`examples/gm-offset-error.md`](examples/gm-offset-error.md) | 怀疑 GM 偏移错误 |
| 仅尾部少量元素错 | [`examples/tail-tile-misalign.md`](examples/tail-tile-misalign.md) | 怀疑尾 tile 处理 |
| block_dim=1 过，多核挂 | [`examples/multicore-tiling-overlap.md`](examples/multicore-tiling-overlap.md) | 怀疑核间 tiling |
| 多次运行结果不同 | [`examples/async-sync-missing.md`](examples/async-sync-missing.md) | 怀疑同步缺失 |

---

---
name: ascendc-operator-precision-debug
description: 定位 AscendC 自定义算子的数值偏差、NaN、全零及精度测试失败。结合误差分布、实际源码与隔离实验判断根因；整模型质量问题不直接套用内核流程。
---

# AscendC 算子精度调试

按「由浅入深」五阶段定位根因：**先看数据分布，再查代码易错点，然后实验隔离，最后插桩定位。**

```
Phase 1: 误差分析 → Phase 2: 代码审查 → Phase 3: 实验隔离 → Phase 4: 插桩定位 → Phase 5: 修复验证
```

---

## Phase 1：误差分析

**原则：先看数据，再看代码。** 先搞清楚「错在哪、错多少、错成什么样」。

先复用失败用例及已有统计，收集 shape、dtype、MaxAbsErr/MeanAbsErr/CosineSim。需要补分析脚本时，可基于 [`scripts/debug_precision_template.py`](scripts/debug_precision_template.py) 在当前项目约定的诊断目录创建脚本（替换占位符后运行），不强制新增测试文件或重复采集：

1. **误差统计**：MaxAbsErr、MeanAbsErr、MaxRelErr
2. **首个错误元素**：多维坐标 + 线性下标 + NPU 值 vs 参考值
3. **错误分布**：错误元素数量/占比、错误间隔是否呈周期性
4. **特殊值**：输出是否全零、含 NaN/Inf
5. **自动对照**：固定输入 vs 随机输入、缩小 shape 二分

### 误差特征 → 待区分的候选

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
| 小 shape 过、大 shape 挂 | 数值范围、归约路径、分核或 tiling 变化 | 区分数值放大与执行几何变化，再选择隔离实验 |
| 常数输入过、随机输入挂 | 常数掩盖地址错误，或特定数值触发差异 | 同时检查规律输入、stride 与数值范围 |

---

## Phase 2：代码审查

**MANDATORY**：读取 `op_host/<op_name>.cpp`、`op_kernel/<op_name>.cpp`、`design.md`（若存在），按以下清单由浅入深排查。

### 第一层：基本正确性（最高频）

- [ ] **累积与中间精度**：按算子数学定义、数值范围和既定精度约定检查中间计算类型；归约或数值敏感步骤可能需要 FP32，但不能要求所有 BF16/FP16 计算无条件升精度。
- [ ] **计算公式错误**：API 调用序列与设计文档/PyTorch 逐步对照——运算顺序、标量符号、是否缺步骤。
- [ ] **GM 偏移单位混淆**：`xGm[progress * tileLength]` 是元素偏移，不要多乘 `sizeof(T)`。
- [ ] **tileLength vs curTileLength**：偏移用 `tileLength`，计算/搬运用 `curTileLength`（尾 tile 可能更小）。

### 第二层：搬运与对齐

- [ ] **DataCopyPad copyLen**：`DataCopyExtParams` 的 copyLen 是字节数 = `curTileLength * sizeof(T)`。
- [ ] **尾 tile 对齐**：尾 tile 不满足 32B 对齐时，`alignedTailLen` 计算及使用是否正确。
- [ ] **多输入偏移不一致**：多输入 tensor shape 不同时（如 RoPE 的 x vs cos/sin），各自的偏移计算是否正确。

### 第三层：Tiling 与多核

- [ ] **Host/Kernel tiling 不一致**：同一符号（如 `tileLength`）在 host 和 kernel 中含义是否一致。
- [ ] **核间边界重叠/遗漏**：formerNum × formerLength + tailNum × tailLength 是否恰好覆盖全部数据。
- [ ] **bufferCoefficient 错误**：与设计文档 UB 分配表核对，错误的系数会导致 tileLength 偏差。

### 第四层：API 陷阱

- [ ] **ReduceSum/Max 修改源数据**：归约可能改写源 tensor，后续若复用需先 `Adds(backup, src, 0.0f, len)` 备份。
- [ ] **AllocTensor/FreeTensor 未配对**：与 EnQue/DeQue 需严格配对，否则缓冲区泄漏。
- [ ] **向量长度参数**：AscendC 向量 API 长度是元素个数，非字节数。

### 第五层：边界情况

- [ ] **除零 / 定义域越界**：Div、Reciprocal 防零；Ln 要求正数；Sqrt 要求非负。
- [ ] **tiling 整数溢出**：乘法是否可能溢出 int32？建议 int64_t。

**检查点**：输出审查报告——**疑似问题列表（按可能性排序）**。若已锁定根因，跳到 Phase 5；否则进入 Phase 3。

---

## Phase 3：实验隔离

Phase 2 无法直接锁定根因时，通过控制变量实验缩小范围。**每次只改一个变量。**

### 实验 A：block_dim → 1（多核隔离）

在 op_host 临时硬编码 `blockDim = 1`，重编译测试。可配合缩小 shape。

| 结果 | 可支持的线索 |
|------|------|
| 单核过、多核挂 | 检查核间映射、重叠和同步，也确认单核改变了哪些 tiling/归约路径 |
| 单核也挂 | 单核路径仍可触发；不能据此排除额外的多核缺陷 |

### 实验 B：PipeBarrier\<PIPE_ALL\>（同步隔离）

保留必要的队列与事件协议，只在疑似缺少生产者到消费者依赖的边界，按当前 API 支持范围临时增加屏障，例如适用路径上的 `AscendC::PipeBarrier<PIPE_ALL>()`。先确认其覆盖的执行域，不能把不同同步原语机械替换成同一种屏障。

| 结果 | 可支持的线索 |
|------|------|
| 全屏障后过 | 同步/执行时序值得调查；逐步缩小到生产者、消费者及缺失依赖 |
| 仍失败 | 该屏障未消除问题；它不覆盖所有同步错误，不直接宣告“非同步” |

> `PIPE_ALL` 仅用于实验隔离，**绝不可作为最终方案**。

### 实验 C：固定/规律输入（地址隔离）

分别用全 1、等差序列（`torch.arange`）、随机输入测试。

| 结果 | 可支持的线索 |
|------|------|
| 全 1 过、等差/随机挂 | 检查被常数掩盖的地址/stride 问题，也比较数值范围与中间计算 |
| 全都挂 | 这些输入仍触发问题；检查共同的数据流与公式，不能仅据此锁定 tiling |
| 全都过 | 原始触发条件尚未重现；对照实际失败输入、数值范围、状态与执行路径 |

### 实验 D：缩小 shape（边界隔离）

`shape=(32,)` → `(tileLength,)` → `(tileLength*2,)` → 原始 shape，定位恰好开始失败的分界点，反推 tile/核边界。

### 首错下标 + tiling 反推

```
首错线性下标 → 第几个 tile → 哪个核 → 该核 GM 起始偏移 → 搬运预期字节数
```

周期与 tileLength、向量宽度或核边界对齐时，优先核对对应数据流；这种相关性是定位线索，仍需实际索引与中间值支撑根因。

---

## Phase 4：插桩定位

问题范围已收敛到某阶段/某 tile 后，用 `AscendC::printf` 和 `AscendC::DumpTensor` 精确定位。

### 核心规则

1. **限定核与 tile**：优先打印首错所属核/块；各核逻辑和输入条件可等价代表时才仅打印 0 核，避免漏掉尾核专属错误。
2. **同步后再读**：在 `DeQue` / `PipeBarrier` 之后才能读 `LocalTensor`，否则读到未完成搬运的脏数据。
3. **FP16 先转 float**：`AscendC::printf("v=%.6f\n", static_cast<float>(tensor.GetValue(idx)));`，直接打 half 会乱码。
4. **用 desc 区分阶段**：DumpTensor 的 desc 参数（0=CopyIn 后, 1=Compute 中间, 2=CopyOut 前）。
5. **小量起步**：DumpTensor 的 dumpSize 从小值开始，过大会导致缓冲满或截断。

### printf vs DumpTensor 选择

| 场景 | 工具 |
|------|------|
| 标量、分支判断、单个下标 | `AscendC::printf` |
| 连续一段 tensor 快速扫 | `AscendC::DumpTensor(tensor, desc, dumpSize)` |
| 全量逐元素对比 | **不在 kernel 内做** — Host 读 GM + Python 脚本 |

### 插桩策略

在 Compute 函数内 DeQue 之后，逐步骤插桩，与 Python 侧用相同输入手算的中间结果逐步对比。第一个观察到偏差的步骤用于缩小范围，仍需检查输入是否已错误及其依赖，不能直接把该步骤认定为根因。

```cpp
// 示意：0 核、第 0 个 tile
if (AscendC::GetBlockIdx() == 0 && progress == 0) {
    AscendC::printf("[step1] tmp[0]=%.6f\n", static_cast<float>(tmp.GetValue(0)));
}
```

---

## Phase 5：修复验证

### 常见修复模式

| 根因 | 修复 |
|------|------|
| 已确认中间精度或范围不满足契约 | 对受影响步骤升精度或调整数值算法，核查输出舍入与成本 |
| GM 偏移错 | 修正偏移公式（元素 vs 字节） |
| 尾 tile 长度错 | 计算/搬运用 curTileLength，偏移用 tileLength |
| tiling 参数错 | 修正 host 端 tiling 计算 |
| 同步缺失 | 添加正确的 EnQue/DeQue 或 PipeBarrier |
| ReduceSum 覆盖源 | 先 Adds 备份再 ReduceSum |
| 搬运长度错 | 修正 DataCopyExtParams 的 copyLen |

### 修复后

1. **移除所有调试插桩**（printf/DumpTensor），或用 `#ifdef DEBUG_PRECISION` 包裹
2. 重新编译安装
3. 运行原失败用例及受影响的已有精度测试，按本次变化覆盖边界、dtype、尾块；未变且仍适用的结果可以复用，注明绑定的源码与输入。
4. 仍失败时更新假设和最小反例；重复尝试没有区分新假设的价值时停止重跑，说明已排除项、剩余缺口及下一项有价值的验证。遵守用户约定的实验范围与预算。

区分数值误差、明确承诺的 batch/chunk 不变性与端到端生成质量。容差或 bitwise 比较由契约决定，数学等价不自动要求逐位相同；单算子通过也不证明整模型质量或性能通过。确认根因后按需检查共享 helper、配对操作和相邻 dtype 的同类实例，不扩成默认全库审计。

### 输出要求（MANDATORY）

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

> **不要一次性加载所有案例。** 仅在误差特征匹配时加载对应案例。

---

## 反模式（NEVER）

- **NEVER** 不分析误差分布就直接改代码
- **NEVER** 在 kernel 中 printf 循环打全量 tensor — 用 DumpTensor 或 Host 侧对比
- **NEVER** 多核同时大量打印 — 选择与首错有关的核和 tile
- **NEVER** 在未同步位置读 LocalTensor — 必须在 DeQue/PipeBarrier 之后
- **NEVER** 用 `PIPE_ALL` 作为最终修复 — 仅用于实验隔离
- **NEVER** 修复后不移除调试代码
- 不以单个失败用例转绿代替受影响范围验证；也不为无关改动重复整套昂贵实验。
- 不在输入、配置或原进程状态未知时机械重试；先解决当前阻断。

## 模板使用范围

此技能针对 AscendC 自定义算子；整模型 logits 或生成质量不直接套用内核阈值。模板中的 shape、dtype、设备和误差阈值须按实际契约填写，不能靠放宽阈值使已知错误通过。隔离实验提供线索，不单凭某次通过或失败宣告唯一根因。

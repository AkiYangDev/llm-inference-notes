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

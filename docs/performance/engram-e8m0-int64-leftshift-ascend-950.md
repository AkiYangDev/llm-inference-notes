# 已经转成 int32 了，为什么左移 23 位还吃掉 4.58 ms？Ascend 950 上 Engram E8M0 解码的算子替换

一段把 1 字节量化缩放因子拼成 FP32 的辅助代码，先调用了 `raw.to(torch.int32)`，再执行 `exps << 23`。单看源码，这像是整个推理链路里最不起眼的一步。

在 Ascend 950DT 上跑 DeepSeek-V4.1-Flash 的 decode-only trace 时，这行张量左移并没有留在轻量的 `int32` 路径上，而是下发执行了一个 `int64` `LeftShift` kernel。八个 rank 在四轮 target-verify replay 中各自跑了八次这个算子，按 rank 累计设备算子时长再除以四，中位数达到 **4.58 ms / replay**。

[PR #53702](https://github.com/sgl-project/sglang/pull/53702) 把 `exps << 23` 换成了 `exponent * (1 << 23)`。本文源码固定为该 PR 的最终清理提交 `AkiYangDev/sglang@9ed71fdc5b2bc0e41b2a294594d0d02fdfdcdc64`（首次实现提交为 `6dd9bd06a0e211c98a0c8ce9d26e5577e1d525c8`）；代码路径对照实际源码，正确性、孤立微基准、trace 与端到端服务结果取自该 PR 记录的 Ascend 950DT 实测数据。

## 一、这条解码路径何时会被走到

在 SGLang 中，Engram 是一层挂在残差流上的门控 n-gram 哈希查表模块。前向进入 [`Engram.forward()`](https://github.com/AkiYangDev/sglang/blob/9ed71fdc5b2bc0e41b2a294594d0d02fdfdcdc64/python/sglang/srt/layers/engram.py#L1844-L1885) 后，模型拿着当前层的 `hash_ids`（形状为 `[T, n_hash_cols]`，其中 `T` 是本次处理的 token 数，`n_hash_cols = (max_ngram_size - 1) * n_heads`）调用 `embed_rows()`，在未走 scheduler 预取分期时进入 `EngramEmbedding.forward()`，再经 `_lookup()` 调到每个分片自己的 [`_owned_rows(indices)`](https://github.com/AkiYangDev/sglang/blob/9ed71fdc5b2bc0e41b2a294594d0d02fdfdcdc64/python/sglang/srt/layers/engram.py#L1567-L1607)。

为了压缩表体积，Engram 权重按块量化存储。[`EngramEmbedding.__init__()`](https://github.com/AkiYangDev/sglang/blob/9ed71fdc5b2bc0e41b2a294594d0d02fdfdcdc64/python/sglang/srt/layers/engram.py#L1378-L1394) 在设备上保留两张表：`self.weight` 存量化权重行，`self.scale` 存每个分块的 E8M0 缩放因子，形状为 `[self.rows, dim // FP8_BLOCK_SIZE]`。每次查表只需要取出本 rank 分片拥有的行、反量化为 BF16，把非本 rank 拥有的行置零，再交给 TP all-reduce 汇总。

会不会走到本文讨论的 `_e8m0_to_float()`，取决于 `_owned_rows()` 里的后端分发：

```mermaid
flowchart TD
    A["EngramEmbedding._owned_rows(indices)"] --> B{"host_table is None 且非 _cuda_kernels(indices)?"}
    B -- "否 (CUDA / ROCm gfx950 或 host table)" --> C["Triton engram_gather kernel (寄存器内融合移位与反量化)"]
    B -- "是 (PyTorch gather 路径)" --> D{"表存储类型与硬件能力"}
    D -- "weight.dtype == torch.int8 (Ascend 910C / A3 INT8 路径)" --> E["scale = _e8m0_to_float(scale[local])"]
    D -- "_needs_fp8_byte_view() (Ascend 950 / A5, is_npu_arch35)" --> F["weight 按 uint8 索引再 view 为 FP8; scale 走 _e8m0_to_float()"]
    D -- "其他 PyTorch 路径" --> G["直接索引 weight[local], scale[local]"]
    E --> H["FP32 乘 scale 反量化 -> BF16 -> masked_fill 置零"]
    F --> H
    G --> H
```

这里有两条路径需要分开看。CUDA 和 ROCm `gfx950` 上 `_cuda_kernels(indices)` 为真，直接进入 [`engram_gather.py`](https://github.com/AkiYangDev/sglang/blob/9ed71fdc5b2bc0e41b2a294594d0d02fdfdcdc64/python/sglang/kernels/ops/embeddings/engram_gather.py#L129-L182) 的融合 Triton kernel，不经过 `_e8m0_to_float()`。

在 Ascend NPU 上，`_cuda_kernels(indices)` 为假，查询落入 PyTorch gather 路径。具体到 Ascend 950（源码中的 A5，通过 `_needs_fp8_byte_view()` 内的 `is_npu_arch35()` 判断），设备既没有 FP8 dtype 的 index 算子，也没有 E8M0 到 FP32 的原生 cast，因此权重和缩放因子都先 `view(torch.uint8)` 做整数索引，再把取出的缩放因子字节交给 `_e8m0_to_float()`。另一处调用点是 `weight.dtype == torch.int8` 分支（源码注释指向 A3，即 Ascend 910C 的 INT8 存储路径），该路径同样以 `uint8` 保存 `scale` 并在索引后调用 `_e8m0_to_float()`。

从张量维度也能直接对上后文微基准里的输入形状。`indices` 是二维的 `[T, n_hash_cols]`，用 `local` 索引 `[rows, dim // FP8_BLOCK_SIZE]` 的 `scale` 后，传入 `_e8m0_to_float()` 的张量就是三维的 `[T, n_hash_cols, dim // FP8_BLOCK_SIZE]`。后文 8 卡服务压测的并发上限是 768、DSpark verify width 是 5，一次 verify batch 的 token 数正好是 `768 × 5 = 3,840`，对应微基准第一组形状 `(3,840, 24, 8)`（737,280 个元素）；另一组更大的实测形状 `(25,728, 24, 8)` 则包含 4,939,776 个元素。

## 二、为什么原本写的是 `exps << 23`

E8M0 是一种纯指数的 8-bit 浮点缩放格式：没有符号位，没有尾数位，整个字节保存无符号整数 $e \in [0, 255]$，表示 $2^{e - 127}$。

IEEE-754 单精度浮点数（FP32）的指数偏置同样是 127，占据第 `30:23` 位。因此，只要把字节 $e$ 放到第 `30:23` 位，同时保持第 `31` 位（符号位）和第 `22:0` 位（尾数位）全为 `0`，按位重新解释成 FP32，就已经得到了 $2^{e - 127}$。这种做法不需要调用浮点 `exp2`，也没有舍入误差。

GPU 侧的 Triton 实现（[`_dequant_rows`](https://github.com/AkiYangDev/sglang/blob/9ed71fdc5b2bc0e41b2a294594d0d02fdfdcdc64/python/sglang/kernels/ops/embeddings/engram_gather.py#L54-L62)）就是按这个思路写的：

```python
exps = tl.load(
    s_base.to(tl.pointer_type(tl.uint8)) + row * (DIM // BLK) + offs // BLK,
    mask=mask,
    other=0,
).to(tl.int32)
# 2**(e - 127) from the exponent bits: exact, no exp2 rounding or denormal flush.
scale = (exps << 23).to(tl.float32, bitcast=True)
scale = tl.where(exps == 0, E8M0_ZERO, scale)
```

在 Triton kernel 里，`exps << 23` 是一条融在加载与反量化中间的寄存器移位指令，几乎没有独立调度或带宽代价。等到为 Ascend 写 PyTorch gather 路径时，`_e8m0_to_float()` 顺理成章地沿用了同样的表达式：

```python
# 修改前
def _e8m0_to_float(raw: torch.Tensor) -> torch.Tensor:
    exps = raw.to(torch.int32)
    # E == 0 is 2**-127, a subnormal, not what zero exponent bits bitcast to.
    return (exps << 23).view(torch.float32).masked_fill(exps == 0, 2.0**-127)
```

问题出在执行形态的变化。融合 kernel 里的寄存器移位，搬到 PyTorch 里就成了一个独立下发的张量算子。在 Ascend 950DT 上，即便 `exps` 已经显式转换成了 `torch.int32`，表达式 `exps << 23` 仍执行了一个 `int64` `LeftShift` kernel。

在 DeepSeek-V4.1-Flash 的 8 卡 decode-only trace 里，这个算子在四轮 target-verify replay 中每个 rank 各执行了八次，按 rank 求和设备任务时长再除以四，中位数是 **4.58 ms / replay**。相比后文端到端压测中二十多毫秒的平均 TPOT，单是一个缩放因子位拼接算子就占掉这个量级的设备耗时，显然值得单独拿掉。

## 三、用常量乘法替代移位：位模式、溢出与端点

PR #53702 对 [`_e8m0_to_float()`](https://github.com/AkiYangDev/sglang/blob/9ed71fdc5b2bc0e41b2a294594d0d02fdfdcdc64/python/sglang/srt/layers/engram.py#L114-L120) 的修改非常克制，只把张量移位换成了标量常量乘法：

```python
# 修改后
def _e8m0_to_float(raw: torch.Tensor) -> torch.Tensor:
    """Decode raw Engram scale bytes to FP32 for the embedding gather."""
    exponent = raw.to(torch.int32)
    # Place the byte in FP32 bits 30:23 without the int64 LeftShift used on A5.
    fp32_bits = exponent * (1 << 23)
    # Byte zero represents 2**-127, which needs a nonzero FP32 fraction.
    return fp32_bits.view(torch.float32).masked_fill(exponent == 0, 2.0**-127)
```

这里的 `(1 << 23)` 是 Python 整型常量，进入张量计算前就已经折叠为 `8388608`（`0x00800000`）。设备实际执行的是 `int32` 标量乘张量，不再触发 `int64` `LeftShift`。

把左移换成有符号 `int32` 乘法，必须核对两件事：乘积会不会在有符号 `int32` 里溢出，以及全部 256 个字节（尤其是两个端点）产生的 FP32 位模式是否和原来逐位一致。

先看位落点。在无溢出区间内，整数乘以 $2^{23}$ 与左移 23 位完全等价：

```text
输入 byte (uint8):                                [e7 e6 e5 e4 e3 e2 e1 e0]   范围 0..255
                                                         │
                                              exponent * (1 << 23)
                                                         ▼
FP32 32-bit 布局:   [ 0 ] [e7 e6 e5 e4 e3 e2 e1 e0] [0 0 0 ... 0 0 0]
                    bit 31        bits 30:23            bits 22:0
                    (符号位)       (8-bit 指数)          (23-bit 尾数)
```

再验算最大输入字节 `255`（`0xff`）：

$$255 \times 2^{23} = 2{,}139{,}095{,}040 = \text{0x7f800000}$$

有符号 `int32` 的上限是 $2^{31} - 1 = 2{,}147{,}483{,}647 = \text{0x7fffffff}$。最大乘积 `0x7f800000` 严格小于 `0x7fffffff`，第 31 位符号位始终是 `0`，不会发生有符号溢出，低 23 位尾数也全部为 `0`。

挑五个代表字节走一遍，就能把整个 `[0x00, 0xff]` 值域的正常值与端点看清：

| 输入字节 `raw` | 十进制 `e` | `exponent * (1 << 23)` | `.view(torch.float32)` | `masked_fill` 后结果 |
| --- | ---: | --- | --- | --- |
| `0x00` | `0` | `0x00000000` | `+0.0` | $2^{-127}$（次正规数 `0x00400000`） |
| `0x01` | `1` | `0x00800000` | $2^{-126}$ | $2^{-126}$（最小正规数） |
| `0x7f` | `127` | `0x3f800000` | `1.0` | $2^{0} = 1.0$ |
| `0x80` | `128` | `0x40000000` | `2.0` | $2^{1} = 2.0$ |
| `0xff` | `255` | `0x7f800000` | `+inf` | `+inf`（保持原行为） |

两个端点各自有明确理由。`0x00` 乘完是 `0x00000000`，直接 bitcast 会变成 `+0.0`，而 E8M0 的 `0x00` 表示 $2^{-127}$，对应的 FP32 位模式是次正规数 `0x00400000`（指数全 0、尾数最高位为 1），所以必须保留 `masked_fill(exponent == 0, 2.0**-127)`。`0xff` 乘完是 `0x7f800000`，bitcast 为 `+inf`，和修改前的 `exps << 23` 以及 Triton `_dequant_rows` 保持一致；性能替换不借机修改边界语义。

这套防溢出证明依赖一个前提：传入 `_e8m0_to_float()` 的 `raw` 必须是无符号字节（`0..255`）。对照 `_owned_rows()` 的两处调用点，INT8 路径上的 `self.scale` 本身是 `torch.uint8`，A5 路径则显式通过 `scale.view(torch.uint8)[local]` 取字节，当前所有调用者都满足这一前提。

## 四、正确性怎样穷举，以及为什么还要查 FX 图

输入值域只有 256 个字节时，不需要靠抽样估计误差，可以直接做全量穷举。PR #53702 记录了三层正确性验证。

在 CPU 上，作者把全部 256 个字节值分别与独立构造的 FP32 位模式以及 PR base 版本逐一比对。覆盖范围不仅包括标量端点和实测的两个三维 gather shape，还包括空张量、转置、非连续步长（strided）和广播展开（expanded）视图，并确认原输入张量未被修改。

在 Ascend 950DT 实机上，作者在两个实际 gather shape 中铺入全部 256 个字节值，对移位实现和乘法实现的输出做了逐位（bit-for-bit）比对，结果完全一致。

还有一处容易被略过但很扎实的核对：提交记录显示，首次实现 `6dd9bd06` 测完性能后，PR 又加了一次清理提交 `9ed71fdc`，把局部变量 `exps` 改名为 `exponent`、拆出 `fp32_bits` 并精简注释。作者额外核对了最终清理版与此前压测过的乘法版生成的 PyTorch FX 算子序列，确认两者完全一致。这样做能把“压测用的代码”和“最终提交的代码”锁成同一份图表达，避免收尾重构悄悄改变后端下发行为。

## 五、三层性能数据分别证明什么

只看微基准容易高估整机收益，只看端到端吞吐又很难排除系统波动。PR #53702 给出了单卡微基准、8 卡 trace 和 8 卡 serving 三层测量，把它们各自能证明和不能证明的范围分开看，结论才站得住。

### 单卡 Ascend 950DT 孤立微基准

微基准在单张 Ascend 950DT 上采集 8 组配对样本。每组连续执行 5 次调用，并在组前后做设备同步，取单次调用中位时延；相邻配对之间交替安排两个实现的执行顺序，抵消时钟爬坡、温度变化或缓存状态带来的次序偏差。

| Scale 张量形状 | 元素总数 | Tensor shift（旧） | Int32 multiply（新） | 差值 / 约计加速比 |
| --- | ---: | ---: | ---: | ---: |
| `(3,840, 24, 8)` | 737,280 | 2.415 ms | 0.055 ms | -2.360 ms (~44×) |
| `(25,728, 24, 8)` | 4,939,776 | 58.716 ms | 0.059 ms | -58.657 ms (~1,000×) |

由于新实现耗时只保留两位有效数字（0.055 ms 与 0.059 ms），这里按有效精度将加速比写为约 44× 和约 1,000×，避免对舍入值做过度精确的除法。

这两行数据里有一个很明显的尺度反差：元素总数增加约 6.7 倍时，`int32` 乘法基本仍停留在启动开销主导的量级，只从 `0.055 ms` 变为 `0.059 ms`；而原先的张量移位从 `2.415 ms` 跳到了 `58.716 ms`，放大了 24 倍以上。PR 材料没有包含 `int64` `LeftShift` 的内部算子剖析，本文不猜测其内部实现；但仅凭这组受控配对测量，已经足以确定原移位路径在这两个 gather shape 上存在数量级级别的额外开销。

### 8 卡 Decode Trace 核验

在打补丁后的 8 卡 DeepSeek-V4.1-Flash decode-only trace 里，对应 replay 窗口内的 `LeftShift` 调用次数变为 **0**。

这里需要把**算子累计时长**和**replay 墙钟时间**区分开。基线里的 4.58 ms / replay，是每个 rank 上八次 `LeftShift` 的设备任务时长相加再除以四。如果设备在运行期间与其他流或通信存在重叠，实际省下来的 replay 墙钟时间可能小于 4.58 ms。因此，trace 证明的是“热点算子已从真实执行路径中彻底消失”，不能直接把 4.58 ms 当作墙钟净收益。

### 8 卡端到端 Serving 对照

端到端压测跑在 8 张 Ascend 950DT 上，模型为 DeepSeek-V4.1-Flash，开启 DSpark 投机解码（verify width = 5），并发上限 768。每轮压测发送 6,144 条请求，每臂跑 2 轮（每臂总计 12,288 条请求），所有请求共享同一个 131,072-token prompt 并生成 1,024 output tokens，每条请求在设备侧命中 130,944 个缓存前缀 token。两臂使用同一个已调优分支（tuned branch），保持相同的静态专家放置与 identical-tail MoE 优化，仅切换 `_e8m0_to_float()` 实现（该套 128K 热前缀调优的完整演进过程见 [DeepSeek-V4.1-Flash 128K 解码调优实录](deepseek-v41-flash-128k-hot-decode-tuning.md)）。

| 指标 | Tensor shift（旧） | Int32 multiply（新） | 变化 |
| --- | ---: | ---: | ---: |
| 单轮全量输出吞吐（Run 1 / Run 2） | 28,357 / 28,645 tok/s | 29,034 / 30,092 tok/s | — |
| 合并输出吞吐（2 轮总输出 / 总耗时） | 28,500 tok/s | **29,554 tok/s** | **+3.70%** |
| Mean TPOT | 22.53 ms | 21.50 ms | -1.03 ms |
| Mean 端到端时延（E2E） | 26,477 ms | 25,418 ms | -1,059 ms |
| Mean DSpark 接受长度（AL） | 4.11 | 4.04 | -0.07 |
| 成功请求数（2 轮合计） | 12,288 / 12,288 | 12,288 / 12,288 | — |

读这张表时，有两处细节值得留意。

一是把输出吞吐和 DSpark 接受长度（AL）并排看。投机解码场景下，如果实验组碰巧出现更高的 AL，即使单步执行时间不变，输出吞吐也会上升。这里乘法组的平均 AL 反而略低（`4.11 → 4.04`），合并输出吞吐依然上升了 `+3.70%`，平均 TPOT 下降 `1.03 ms`，平均 E2E 下降 `1,059 ms`，且两轮单次吞吐（`29,034`、`30,092`）均高于基线两轮（`28,357`、`28,645`）。结合前两层证据，可以排除“仅靠投机接受率波动带来吞吐上涨”的解释。

二是守住这组 serving 数据的外推边界。每臂样本只有两轮（乘法组两轮之间也存在约 1,058 tok/s 的波动），负载是接近满命中的热前缀 decode（130,944 / 131,072 token 命中缓存），而且运行在已经压低了 MoE 尾块和专家分布瓶颈的 tuned branch 上。换到低前缀命中、prefill 占比更高或未做 MoE 调优的分支，端到端百分比会随其他算子占比变化而改变；真正稳定可复用的结论，是前两层已经锁死的事实——Ascend 950DT 上 Engram scale 解码不再触发昂贵的 `int64` `LeftShift`。

## 六、这处修改留下的几点判断

把这 14 行 diff 放回更大的跨平台推理工程里看，有三处判断能直接复用。

把 GPU Triton 里的位操作惯用法迁到 PyTorch 时，不能默认后端会生成同等轻量的指令。Triton 里的 `exps << 23` 融在单个 gather kernel 的寄存器里，脱离融合上下文进入 PyTorch 后，张量移位是否触发隐式 dtype 提升、落到什么算子，只能看目标设备上的真实 trace。

当输入值域天然有界时，先算一遍代数等价替换，往往比立刻写设备定制算子更省维护成本。正因为 E8M0 scale 是无符号字节（`0..255`），`exponent * (1 << 23)` 才能用一行标准 PyTorch 表达式保住全部 256 个值的位模式，既不引入额外架构分支，也不需要新增自定义 kernel。

最后，Ascend 910C 的 INT8 权重路径也会调用 `_e8m0_to_float()`，但 PR #53702 的设备实测集中在 Ascend 950DT 上，它在 Ascend 910C 或非热前缀生产负载上的实际时间占比仍需在对应环境下单独采样确认。

[返回性能分析](README.md)

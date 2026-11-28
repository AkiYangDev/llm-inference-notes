# DeepSeek-V4 W8A8 执行链：从量化权重到 Ascend INT8 算子

启动服务时加上 `--quantization modelslim`，加载器并不会把整张计算图一刀切全变成 INT8，而是去读模型目录里的量化描述文件，逐层挑出对应的执行方法。对 DeepSeek-V4-Flash 的动态 W8A8 Linear 来说，核心流程是把 BF16 激活现场量化成 INT8，和离线量化好的 INT8 权重相乘，再结合 scale 还原出浮点输出，而外围的 Attention、路由门控和激活函数依然各走自己的浮点路径。

哪怕同属动态 W8A8 矩阵乘，Dense 和 MoE 进入计算前的准备也不一样。Dense 每次都在算子门前当场做动态量化，而 MoE 入口接的是 DeepEP Dispatch 的结果，如果通信层已经把 INT8 payload 和 per-token scale 一起送过来了，W13 就能直接复用、省掉一次重复量化。下面我们就从 Checkpoint 里的 Scheme 一路往下追，打通 SGLang、Ascend op-plugin、ACLNN 直到 CANN 的 `QuantBatchMatmulV3` 与 AI Core Kernel。

<details markdown="1">
<summary>版本与源码入口</summary>

本篇使用以下固定源码。

| 组件 | 版本 / 快照 |
| --- | --- |
| SGLang | `b63f8416b3b73bafdec029005c5db36bad207b44` |
| msModelSlim | `85d6c6f0266fd1fd77aa19ac26086670ca92d1db` |
| Ascend op-plugin | `e89cc608309341298193f957fa87c964ee561781` |
| CANN ops-nn | 公开 `8.5.0` / master 代码，核对日期 2026-09-21 |

对外统一称 Ascend 910C，上游资料和 CI 的 Atlas A3 名字，只在解释对应分支时保留。

</details>

## 一、从量化描述确认哪些层使用 W8A8

模型加载阶段，`ModelConfig._find_quant_modelslim_config()` 会在权重目录里找到 `quant_model_description.json` 并解析 `modelslim` 配置，随后 `ModelSlimConfig` 按每个模块的权重描述，分别为普通 Linear 和 MoE 挑出对应的量化 Scheme。固定版本里，Linear 对应的三种执行路径如下。

| 量化描述 | Scheme | 执行 Method |
| --- | --- | --- |
| `W8A8` | `ModelSlimW8A8Int8` | `NPUW8A8Int8LinearMethod` |
| `W8A8_DYNAMIC` | `ModelSlimW8A8Int8` | `NPUW8A8Int8DynamicLinearMethod` |
| `FLOAT` | 非量化路径 | `UnquantizedLinearMethod` |

### W8A8 配方覆盖的模型层

打开官方 `deepseek_v4_flash_w8a8.yaml`，可以看到主配方采用的是对称的 `W8A8_DYNAMIC`，激活按 per-token 量化为 INT8，权重按 per-channel 量化为 INT8。

```yaml
act:
  scope: per_token
  dtype: int8
  symmetric: true

weight:
  scope: per_channel
  dtype: int8
  symmetric: true
```

但究竟哪些层落进这套配方，由 include / exclude 规则框定。

- Attention 匹配 `*attn*`，排除 `*wo_a`、`*wo_b`、`*compressor.wgate`、`*compressor.wkv`、`*indexer.weights_proj`、`*indexer.compressor.wgate`、`*indexer.compressor.wkv`。
- FFN 匹配 `*ffn*`，其中排除 `*gate`。

因此只有命中的模块才跑 INT8，周围被排除的投影与路由门控仍留在浮点路径。公开 Flash-0731 W8A8 部署资料虽然整体标注 `W8A8_DYNAMIC`，但实际到每一层走什么 Scheme，最终仍以该 Checkpoint 目录里的描述文件为准，不同导出流程可能存在出入。

<a id="expert"></a>

### MoE 怎样选择 W13 与 W2 的 Scheme

分派入口也分两条线，普通 Linear 调 `ModelSlimConfig.get_linear_scheme()`，MoE 则调 `ModelSlimConfig.get_moe_scheme()`。命中 `W8A8_DYNAMIC` 的专家层会映射到 `ModelSlimW8A8Int8MoE`，落到 `NPUW8A8Int8MoEMethod`。其中 `W13` 合并了 `gate_proj + up_proj`，`W2` 对应 `down_proj`，两者分别建立 Scheme。虽然和 Dense 一样都在做 W8A8 量化矩阵乘，但 MoE 专家进入的是 NPU MoE Runner 的 Grouped MatMul，输入形状与调度组织方式截然不同。

## 二、Dense：激活量化、INT8 MatMul 与输出还原

以普通 Linear 的 `Y = XW` 为例，输入 `X` 是 `[M, K]` 的 BF16 激活，加载进来的 Checkpoint 权重 `W` 则是 `[N, K]` 的 INT8。

### Weight 在加载阶段已经是 INT8

W8A8 Scheme 在创建参数容器时，就直接按 `torch.int8` 分配显存。

```python
weight = torch.empty(
    (output_size_per_partition,
     input_size_per_partition),
    dtype=torch.int8,
)
```

权重在离线 ModelSlim 导出时就已经完成了量化，运行时直接消费 INT8 权重，不需要每轮从 BF16 重量化。加载完成后还会一次性做两步格式准备，先把 `[N, K]` 转置成 `[K, N]`，再通过 `npu_format_cast()` 默认转为 `ACL_FORMAT_FRACTAL_NZ`（如果尺寸不满足对齐条件则回退 ND 并打印告警）。

```text
[N,K] INT8
   │
   ├── transpose
   ▼
[K,N] INT8
   │
   ├── npu_format_cast
   ▼
FRACTAL_NZ weight
```

转置和格式转换全部落在加载期，后续成千上万轮 Decode 直接复用准备好的 `FRACTAL_NZ` 权重，无需逐轮重做。

### Activation 是在 Forward 时动态量化的

动态激活则发生在前向计算现场。走进 `NPUW8A8Int8DynamicLinearMethod.apply()` 的普通 Tensor 路径，两行核心算子调用非常干净。

```python
quant_out, dynamic_scale =
    torch.ops.npu.npu_dynamic_quant(x)

output =
    torch.ops.npu.npu_quant_matmul(
        quant_out,
        layer.weight,
        layer.weight_scale,
        pertoken_scale=dynamic_scale.flatten(),
        bias=bias,
        output_dtype=original_dtype,
    )
```

数据沿着这条通路走一遍，张量类型正好画出一个“BF16 → INT8 → BF16”的局部量化岛。

```text
BF16 X
[M,K]
   │
   ├── npu_dynamic_quant
   ▼
INT8 X
[M,K]

同时生成：
per-token scale
[M]
   │
   ▼
npu_quant_matmul
   │
   ├── X: INT8
   ├── W: INT8
   ├── x scale: per-token
   └── W scale: per-channel
   │
   ▼
BF16 Y
[M,N]
```

因为 `output_dtype` 设为 `original_dtype`，输入如果是 BF16，`npu_quant_matmul` 会直接结合 per-token scale 与 per-channel weight scale 输出 BF16，无缝接回外围的 Attention、Residual 和 Norm。

```text
BF16
 ↓
INT8 GEMM Island
 ↓
BF16
 ↓
Attention / Residual / Norm
 ↓
INT8 GEMM Island
 ↓
BF16
```

顺便提醒一句，官方 W8A8 配置里依然可以独立设置 `--kv-cache-dtype bfloat16`，权重、激活的量化位宽和 KV Cache 的存储精度是分别控制的。至于静态 W8A8 的 `deq_scale` 与 `quant_bias` 导出推导，文末折叠段另作对照。

## 三、MoE：DeepEP 的 INT8 数据与 Scale 复用

到了 MoE 层，Router 把当前批次的 Token 分散给各个专家，每张卡本地各专家收到的行数各不相同，比如 Expert 0 收到 12 个 Token、Expert 1 收到 7 个、Expert 2 轮空、Expert 3 收到 19 个。固定 NPU Runner 用 `torch.ops.npu.npu_grouped_matmul(...)` 通过 `expert_tokens / group_list` 一次性把多组专家矩阵乘打包下发，避免在 Python 循环里逐个专家启动碎小的 GEMM。

### W13 与 W2 是两次不同的 Grouped GEMM

ModelSlim 为专家层的 `W13`（`[E, 2I, H]` INT8）和 `W2`（`[E, H, I]` INT8）分别建好量化权重，加载后同样转置并整理为 NPU 布局。在 Ascend Runner 中，数据按 `Routed Hidden → W13 Grouped MatMul → SwiGLU → Requant → W2 Grouped MatMul → BF16 Hidden` 推进，对应的 `NPUW8A8Int8MoEMethod` 持有 `GroupedMatmul()` 和 `HiddenStatesDynamicQuant(quant_dtype=torch.int8)` 两个组件，最终落进如下调用。

```python
torch.ops.npu.npu_grouped_matmul(
    x=[hidden_states],
    weight=[weight],
    scale=[weight_scale],
    per_token_scale=[pertoken_scale],
    group_list=expert_tokens,
    ...
)
```

这样 Dense Linear 走 `npu_quant_matmul`，MoE Expert 走 `npu_grouped_matmul`。两者底层都在做 INT8×INT8，但专家分组带来了完全不同的负载形状和调度约束。

### DeepEP INT8 Dispatch 到 W13：什么时候避免二次量化

虽然 `NPUW8A8Int8MoEMethod` 自己备着 `HiddenStatesDynamicQuant`，W13 并不总是要亲自动手量化，关键看上游 DeepEP Dispatch 交过来的是什么。

<a id="w8a8-expert-deepep-int8"></a>

在 W13 权重后处理阶段，SGLang 会把 Dispatcher 的 output dtype 设为 `int8`，要求 DeepEP 通信面直接走 INT8。较新的 Python API 显式接收 `quant_mode="int8"`；如果 Ascend 910C / A3 的 legacy pybind 没有暴露该参数，则交由 vendor runtime 按环境变量在 BF16 与 INT8 之间切换，固定 W8A8 CI 里保留的 `DEEP_NORMAL_MODE_USE_INT8_QUANT=1` 就是为了打开这条通道。条件满足时，Dispatch 在发送前就把本地 BF16 hidden 压成 INT8 并附带 per-token scale，跨 EP Group 搬运，省了通信带宽也省了后面的量化。

<a id="deepep-scale-payload-ascend-runner"></a>

接收端的 `DeepEPNormalDispatchOutput` 会一并带着 `hidden_states`、`hidden_states_scale`、`topk_ids`、`topk_weights` 和 `num_recv_tokens_per_expert`。当 Buffer 返回 `(hidden_states, hidden_states_scale)` 二元组时，SGLang 拆开传给 Runner，再由 `pre_permute_deepep_normal_to_ascend()` 把 hidden、scale 和 `expert_tokens` 组装进 `AscendRunnerInput`。

<a id="w13-scale"></a>

真正走进 W13 Method 时，代码先检查 `pertoken_scale` 是否已经就位，只有在缺失时才触发本地量化器。

```python
if pertoken_scale is None:
    hidden_states, pertoken_scale = self.hidden_states_quantizer(hidden_states)
```

也就是说，只有当 DeepEP 确实提供了 INT8 payload 及配套的 `hidden_states_scale`，W13 才能跳过二次激活量化；如果因为配置、Runtime 限制或 fallback 退回了 BF16（此时 `hidden_states_scale=None`），W13 仍会就地补做动态量化。还要注意，这种复用只发生在 W13 入口，算完 W13 和 SwiGLU 之后，进入 W2 前仍然要独立做一次 requant。

```mermaid
flowchart TD
    A["BF16 local hidden"]
    B["DeepEP INT8 dispatch"]
    C["INT8 recv hidden + per-token scale"]
    D["W13 npu_grouped_matmul"]
    E["BF16 / accumulator-side output"]
    F["SwiGLU + Requant"]
    G["INT8 + new per-token scale"]
    H["W2 npu_grouped_matmul"]
    I["BF16 output"]

    A --> B --> C --> D --> E --> F --> G --> H --> I
```

所以记录量化部署时，“模型 GEMM 的量化格式”和“Dispatcher 通信面实际 dtype”必须成对写清，单看前者并不能确定 W13 有没有用上 Dispatch 的量化结果。

## 四、从 PyTorch 接口进入 ACLNN 与 CANN

继续往软件栈下层看。从 Dense 动态主线的 `torch.ops.npu.npu_quant_matmul` 往下走，一次矩阵乘还会依次穿过 `Ascend op-plugin → ACLNN → CANN Operator Host / Tiling → AI Core Device Kernel`。

```python
torch.ops.npu.npu_quant_matmul(
    quant_out,
    layer.weight,
    layer.weight_scale,
    pertoken_scale=dynamic_scale,
    output_dtype=torch.bfloat16,
)
```

<a id="sglang-weight-fractal_nz"></a>
<a id="op-plugin-weight-nz"></a>
<a id="nz-weightnz"></a>

### 权重格式决定 ACLNN 入口

前面提到加载时权重会尽量转成 `ACL_FORMAT_FRACTAL_NZ`，对齐不满足才回退 ND。这个格式不仅关乎片上存储排布，还直接决定了 op-plugin 会把调用分流到哪个 ACLNN 入口。在固定版本的 `QuantMatmulKernelNpuOpApi.cpp` 里，代码通过 `is_nz_format(x2)` 检查权重格式，将 `ACL_FORMAT_FRACTAL_NZ`、`ACL_FORMAT_FRACTAL_NZ_C0_4` 与 `ACL_FORMAT_FRACTAL_NZ_C0_16` 统一归入 NZ 分支。

| 权重格式 | op-plugin 选择并检查的接口 |
| --- | --- |
| NZ | `aclnnQuantMatmulWeightNz` |
| ND | `aclnnQuantMatmulV5` |

因此 Python 层看到的虽然都是 `npu_quant_matmul`，只要加载后的 Weight 格式不同，落下去的 ACLNN 接口就可能分叉，排查算子性能时必须把权重格式一起对上。

### WeightNz 在当前 CANN 里落到 QuantBatchMatmulV3

继续追进公开 CANN `ops-nn` 仓库，8.5.0 版本的 `matmul/quant_batch_matmul_v3/`（包含 `op_api`、`op_host`、`op_kernel`、`tests`）在其 README 和 API 头文件中明确承接了 `aclnnQuantMatmulWeightNz`；而 `aclnnQuantMatmulV5` 在源码中另有对应的 `quant_batch_matmul_v4`。因此目前可以确认的映射是 `FRACTAL_NZ W8A8 → aclnnQuantMatmulWeightNz → QuantBatchMatmulV3`，而 ND 回退走的 V5 路径仍要按实际安装的 CANN 包版本确认，不能永久绑定到 V3。在公开说明里，Ascend 910C 对应的 Atlas A3 分支支持 `INT8 x1`、`INT8 x2`、`FLOAT32 per-token scale` 与 `BF16 output` 的组合，与本文的 `W8A8_DYNAMIC` Dense 路径完全吻合。

把从 SGLang Linear 到 CANN 算子族的全栈链路串起来如下。

```text
DeepSeek-V4 Linear
        ↓
ModelSlimW8A8Int8
(W8A8_DYNAMIC)
        ↓
NPUW8A8Int8DynamicLinearMethod
        ↓
npu_dynamic_quant
        ↓
INT8 activation + per-token scale
        ↓
torch.ops.npu.npu_quant_matmul
        ↓
Ascend op-plugin
QuantMatmulKernelNpuOpApi.cpp
        ↓
Weight = FRACTAL_NZ ?
        │
        ├── Yes
        │     ↓
        │  aclnnQuantMatmulWeightNz
        │     ↓
        │  QuantBatchMatmulV3
        │
        └── No
              ↓
           aclnnQuantMatmulV5
              ↓
           version-dependent V5 path
```

### 再往下就是 Host Tiling → AI Core Kernel

进到 `quant_batch_matmul_v3` 的 `op_host/` 和 `op_kernel/` 后，执行分成主机切分和设备计算两段，先由 Host 完成 shape / dtype / format 校验、挑选 Tiling 策略、规划 workspace 并组装 Tiling data，再下发 AI Core device kernel（固定列表将其标为 `AI Core`，而非 AICPU）。到这里，上层 Python 的一个 Linear 就真正接通了 Ascend 910C 的 AI Core 量化矩阵乘。

### Tiling Key 与 Kernel Variant 的选择条件

即便走的是同一个 `QuantBatchMatmulV3`，最终落到芯片上跑哪个 Tiling Key 和 Kernel Variant，依然高度依赖现场输入和环境，包括 `M`（Token / Batch 行数）、`N`（投影输出维）、`K`（输入宽度）、`FRACTAL_NZ` / ND 权重格式、INT8 输入、per-token / per-channel Scale、BF16 输出、Ascend 910C 型号以及容器里的 CANN 版本。Prefill 的 `M` 动辄几千，Decode 的 `M` 往往只有几十甚至个位数，同一算子族底下的 Tiling 策略和 Kernel 特化完全可能走不同分支。源码能帮我们锁定 API 到算子族的映射，真要解释某次 Prefill 与 Decode 为什么耗时差这么多，还得把设备 Profiler、operator dump 和 tiling metadata 对齐到具体的 `M / N / K` 与 Kernel 名称上。

## 五、串起 Dense 与 MoE 的执行路径

把前面的量化描述、激活准备、Dense 与 MoE 两条通路放进同一张全景图，就能看清“W8A8 模型”在卡上的真实样貌。

```mermaid
flowchart TD
    A["BF16 hidden"]

    A --> B{"quant_model_description.json"}

    B -->|"FLOAT / excluded"| C["BF16 path"]

    B -->|"W8A8_DYNAMIC Dense"| D["npu_dynamic_quant"]
    D --> E["INT8 activation + per-token scale"]
    E --> G["npu_quant_matmul"]
    F["INT8 FRACTAL_NZ weight"] --> G
    G --> H["op-plugin: QuantMatmulKernel"]
    H --> I{"Weight format"}
    I -->|"FRACTAL_NZ"| J["aclnnQuantMatmulWeightNz"]
    I -->|"ND fallback"| K["aclnnQuantMatmulV5"]
    J --> L["CANN QuantBatchMatmulV3"]
    K --> M["CANN QuantMatmul path"]
    L --> N["Host Tiling → AI Core Kernel"]
    M --> N
    N --> O["BF16 output"]

    B -->|"W8A8_DYNAMIC MoE"| P["Router / DeepEP"]
    P --> Q{"DeepEP wire dtype"}
    Q -->|"INT8"| R["INT8 hidden + scale"]
    Q -->|"BF16 fallback"| S["BF16 hidden"]
    S --> T["Dynamic Quant"]
    T --> R
    R --> U["W13 npu_grouped_matmul"]
    U --> V["SwiGLU + Requant"]
    V --> W["INT8 + new scale"]
    W --> X["W2 npu_grouped_matmul"]
    X --> O

    O --> Y["Residual / Norm / Attention / KV boundary"]
```

正因如此，打开一份 W8A8 部署的 Profile 时，照样会看到大量 BF16、RMSNorm、Attention、HCCL / DeepEP 和 KV Cache 算子，这完全正常。ModelSlim 选中的层用 INT8 权重和激活跑 GEMM，外围模块仍按各自所需的数据类型运行。

### 将源码路径对应到实际部署

拿到一份线上部署去核对这条执行链时，按顺序确认五件事就够了，逐层 Scheme、加载后的 Weight 格式（特殊形状可能回退 ND）、Dispatcher 通信面实际 dtype（决定 INT8 wire 有没有生效）、命中的 ACLNN 算子以及 Host Tiling 选出的 Kernel。这五项分别决定了量化覆盖面、权重排布、通信载荷和设备算子，把它们串起来，时间线里每一段开销的出处就都清楚了。

## 六、源码入口与版本

下面把本文涉及的五个关键核对节点和对应仓库版本集中列在一起，方便按需跳转。

<a id="checkpoint-scheme"></a>
<a id="deepseek-v4-flash-w8a8"></a>
<a id="dense-int8"></a>
<a id="moe-int8"></a>
<a id="pytorch-npu-cann"></a>

| 要核对的选择 | 入口 | 继续跟踪什么 |
| --- | --- | --- |
| Checkpoint 到 Scheme | `configs/model_config.py`、`quantization/modelslim/modelslim.py` | `_find_quant_modelslim_config()`、`ModelSlimConfig`、`get_linear_scheme()` / `get_moe_scheme()` |
| 官方量化配方 | `lab_practice/deepseek_v4/deepseek_v4_flash_w8a8.yaml` | `W8A8_DYNAMIC` 与 include / exclude |
| Dense INT8 | `modelslim_w8a8_int8.py`、`NPUW8A8Int8DynamicLinearMethod` | `npu_dynamic_quant` 到 `npu_quant_matmul` |
| MoE INT8 | `modelslim_w8a8_int8_moe.py`、`NPUW8A8Int8MoEMethod` | DeepEP dispatcher 到 `AscendMoeRunner`、`npu_grouped_matmul` |
| PyTorch NPU 到 CANN | `QuantMatmulKernelNpuOpApi.cpp`、`quant_batch_matmul_v3/` | NZ / ND 的 ACLNN 分流，以及 `op_host`、`op_kernel` |

### 参考源码

- [SGLang `b63f8416b3b73bafdec029005c5db36bad207b44`](https://github.com/sgl-project/sglang/tree/b63f8416b3b73bafdec029005c5db36bad207b44)
  - `python/sglang/srt/layers/quantization/modelslim/modelslim.py`
  - `python/sglang/srt/layers/quantization/modelslim/schemes/modelslim_w8a8_int8.py`
  - `python/sglang/srt/layers/quantization/modelslim/schemes/modelslim_w8a8_int8_moe.py`
  - `python/sglang/srt/hardware_backend/npu/quantization/linear_method_npu.py`
  - `python/sglang/srt/hardware_backend/npu/quantization/moe_methods.py`
  - `python/sglang/srt/layers/moe/moe_runner/ascend.py`
  - `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`
- [msModelSlim `85d6c6f0266fd1fd77aa19ac26086670ca92d1db`](https://github.com/Ascend/msmodelslim/tree/85d6c6f0266fd1fd77aa19ac26086670ca92d1db)
  - `lab_practice/deepseek_v4/deepseek_v4_flash_w8a8.yaml`
  - `msmodelslim/core/quant_service/modelslim_v1/save/ascendv1.py`
- [Ascend op-plugin `e89cc608309341298193f957fa87c964ee561781`](https://github.com/Ascend/op-plugin/tree/e89cc608309341298193f957fa87c964ee561781)
  - `op_plugin/ops/opapi/QuantMatmulKernelNpuOpApi.cpp`
- [CANN ops-nn / `quant_batch_matmul_v3`](https://gitcode.com/cann/ops-nn/tree/8.5.0/matmul/quant_batch_matmul_v3)
- [CANN ops-nn / `quant_batch_matmul_v4`](https://gitcode.com/cann/ops-nn/tree/8.5.0/matmul/quant_batch_matmul_v4)

切换版本后，Dispatcher dtype、ACLNN 分流和 Tiling 策略都可能调整，入口函数名没变并不保证底层实现没变。

<details markdown="1">
<summary>补充：静态 W8A8 的 Scale 与 Bias 推导</summary>

### 静态 W8A8 的 Scale 与 Bias

静态 W8A8 的导出公式解释另一套 `deq_scale` 与 `quant_bias` 机制，它和前面的动态激活量化走的是不同的参数与算子入口。

### ModelSlim 的导出公式

在固定版本的 [`AscendV1Saver.on_w8a8_static()`](https://github.com/Ascend/msmodelslim/blob/85d6c6f0266fd1fd77aa19ac26086670ca92d1db/msmodelslim/core/quant_service/modelslim_v1/save/ascendv1.py#L289-L312) 中，激活 scale 和权重 scale 相乘得到 `deq_scale`。设原浮点 Bias 为 `fp_bias`（无 Bias 时取零向量），量化权重为 `Qw`，激活偏移为 `input_offset`，省去维度整形后的核心推导如下。

```python
deq_scale = input_scale * weight_scale
correction = Qw.to(torch.float32).sum(dim=1) * input_offset.to(torch.float32)
quant_bias = torch.round(fp_bias / deq_scale - correction).to(torch.int32)
```

`quant_bias` 同时吸收了缩放后的浮点 Bias 和非零 `input_offset` 带来的累加偏移校正，其中 `Qw` 和 `input_offset` 参与求和前都会先转为 float32。

### 静态 W8A8 在 SGLang 中怎么使用这些量

对应的 SGLang 静态执行链先按固定的 `input_scale / input_offset` 调用 `npu_quantize` 把 BF16 转成 INT8，再把 Checkpoint 导出的 `deq_scale` 和 `quant_bias` 直接交给 `npu_quant_matmul` 还原出 BF16。

```text
BF16 X
   │
   ├── 固定 input_scale / input_offset
   ▼
npu_quantize
   │
   ▼
INT8 X
   │
   ├── INT8 W
   ├── deq_scale
   └── quant_bias
   ▼
npu_quant_matmul
   │
   ▼
BF16 Y
```

```python
torch.ops.npu.npu_quant_matmul(
    x,
    layer.weight,
    layer.deq_scale,
    bias=quant_bias,
    output_dtype=original_dtype,
)
```

### 动态配方与这组公式的对应范围

本文主线采用的是 `W8A8_DYNAMIC`，Dense 不会使用静态的 `input_scale`、`input_offset`、`deq_scale` 或 `quant_bias`，而是依靠 `weight_scale`、运行时 per-token scale 和可选浮点 Bias，走 `npu_dynamic_quant → INT8 + per-token scale → npu_quant_matmul`。这组静态公式用于对照其他 ModelSlim 静态 Checkpoint，两套输出还原方式各自独立。

</details>

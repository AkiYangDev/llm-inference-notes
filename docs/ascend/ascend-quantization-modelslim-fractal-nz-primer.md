# 昇腾大模型量化工具链入门：ModelSlim、W8A8 / W8A8_DYNAMIC / MXFP4 与 FRACTAL_NZ 权重打包

在 NVIDIA GPU 上习惯了直接拉一个 HuggingFace 原生 FP8 或 AWQ 权重起服的工程师，转到华为昇腾 NPU 上部署千亿大模型时，往往会在权重目录里碰上一连串没见过的新概念：`msModelSlim`（ModelSlim）、`quant_model_description.json`、`W8A8` 和 `W8A8_DYNAMIC`、`W4A8_MXFP`、`npu_dynamic_mx_quant`，以及加载完权重之后莫名其妙要跑一遍的 `npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` 和 3D `weight_scale` 重排。

把整套链路拆开看其实很清爽。磁盘上存的还是普通行优先的量化权重和一份逐层说明书；服务启动时，推理引擎照着说明书把不同层路由到对应的量化实现，再趁权重刚进显存，把它们打包成 Cube 单元爱吃的 `FRACTAL_NZ` 分形块、把缩放因子排成硬件顺手的布局，最后在推理期直接跑原生低比特 `npu_quant_matmul`。下面对照 SGLang 昇腾后端的真实源码，用具体矩阵维度和数值例子，把这四步从头串到底。

<details markdown="1">
<summary>源码基线说明</summary>

文中涉及的 ModelSlim Scheme 路由表、`RMSNorm` 偏置补丁、`W8A8 / W8A8_DYNAMIC` 权重结构、`W4A8_MXFP / MXFP4` 打包与 `FRACTAL_NZ` 转换逻辑核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14`（核心文件包括 `modelslim.py`、`modelslim_w8a8_int8.py`、`linear_method_npu.py` 与 `linear_utils.py`）。

</details>

## 先看全景，一套量化模型从 ModelSlim 导出到 AI Core 要过哪四步

无论你在昇腾 910C 上跑 `W8A8_DYNAMIC`，还是在 Ascend 950 上跑 `W4A8_MXFP` 或 `W4A4_MXFP4`，整套量化工具链都按同一套四阶段分工运转：

1. **ModelSlim 离线量化与导出**。华为的 `msModelSlim` 工具拿一小批校准数据跑一遍前向，做异常值抑制（如 SmoothQuant / 离群点平滑）或微缩放分块，把低比特权重（`int8` 或每字节打包两枚 FP4 的 `uint8`）与配套 `scale` 写成标准 Safetensors（磁盘上依然保持普通 `ND` 行优先格式），并额外吐出一份 `quant_model_description.json` 说明书。
2. **推理引擎逐层路由 Scheme**。启动 SGLang 时传 `--quantization modelslim`，[`modelslim.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/quantization/modelslim/modelslim.py#L821-L869) 读入这份 JSON，逐层决定是保留原生浮点（`FLOAT`），还是分派到 `W8A8`、`W8A8_DYNAMIC`、`W8A8_MXFP8`、`W4A8_MXFP` 或 `W4A4_MXFP4`。
3. **加载末期做 `FRACTAL_NZ` 打包与 Scale 重排**。权重从磁盘读进 NPU HBM 后，每层的 `process_weights_after_loading()` 会立刻把 `ND` 权重转成 `FRACTAL_NZ` 分形块并理顺转置维度；遇到 MXFP4 / MXFP8，还会把 2D 的 `UE8M0` 块缩放因子重排成硬件要求的 3D 形状。这笔重排只在起服时付一次，进入推理循环后零开销。
4. **推理期原生低比特执行**。请求进来时，动态量化算子（`npu_dynamic_quant` 或 `npu_dynamic_mx_quant`）把 BF16 激活现场压成 INT8 / MXFP8 / MXFP4，紧接着送进 `torch.ops.npu.npu_quant_matmul` 吃满 AI Core Cube 的低比特算力，再由 FixPipe 随路反量化还原回 BF16/FP16 输出。

![昇腾大模型量化从 ModelSlim 导出到 AI Core 执行的四阶段全链路图](../../assets/ascend-quantization-modelslim-fractal-nz-primer/01-modelslim-to-npu-end-to-end.svg)

第一次打开 ModelSlim 导出的权重目录时，你会看到它和普通 HuggingFace 目录几乎一模一样，只是多了一张配方清单，并且 Safetensors 里每个量化线性层多挂了几张配套小张量：

```text
deepseek-w8a8-dynamic/
├── config.json
├── quant_model_description.json          # 逐层量化方案字典（核心说明书）
├── model-00001-of-00060.safetensors      # 普通 ND 布局的 int8/uint8 权重与 scale
└── model.safetensors.index.json
```

之所以磁盘上不直接存 `FRACTAL_NZ`，道理很简单：不同 TP/EP 并行切分方式下，每张卡分到的列宽或行宽不一样，只有等加载器按当前部署的 `tp_size` / `ep_size` 把各自那一片权重切好读进 HBM 后，再就地转成 `FRACTAL_NZ`，同一份量化 Checkpoint 才能通吃 TP4、TP8、EP16 等任意集群拓扑。

## quant_model_description.json 怎么逐层分配精度，哪些层坚决不能量化

很多人第一次在昇腾上启动 `--quantization modelslim`，误以为它会把模型里所有线性层一刀切压成同一个比特数。真正拍板每一层精度的，是权重目录里的 **`quant_model_description.json`**。打开它，里面是一张“参数名 → 量化方案名”的精确字典：

```json
{
  "model_quant_type": "W8A8_DYNAMIC",
  "version": "1.0.0",
  "model.embed_tokens.weight": "FLOAT",
  "model.layers.0.self_attn.q_a_proj.weight": "W8A8_DYNAMIC",
  "model.layers.0.self_attn.q_a_proj.weight_scale": "W8A8_DYNAMIC",
  "model.layers.0.mlp.gate.weight": "FLOAT",
  "model.layers.0.mlp.experts.0.gate_proj.weight": "W4A8_MXFP",
  "lm_head.weight": "FLOAT"
}
```

SGLang 的 `get_linear_scheme()` 和 `get_moe_scheme()` 加载每一层时都会拿着层前缀去查这张表，自然把整张网络切成混精度执行。占整模型 95% 以上参数的主干大矩阵（Attention 的 `QKV / O_proj`、Dense MLP、共享专家以及 MoE 路由专家的 `W13 (gate_proj + up_proj)` 和 `W2 (down_proj)`）都会命中低比特 Scheme；同一个模型里甚至可以给 Dense 层配 `W8A8_MXFP8` 或 `W8A8_DYNAMIC`，给体积最庞大的 MoE 专家层配更激进的 `W4A8_MXFP` 或 `W4A4_MXFP4`。而 `embed_tokens`、`lm_head`、所有 `RMSNorm`、MoE 的路由门控 `mlp.gate` 以及 DeepSeek MLA 里敏感的低秩投影层，在配方里都会被标成 `"FLOAT"`，直接走未量化的 BF16/FP16 路径。

![quant_model_description.json 逐层混合精度分配与敏感层保护图](../../assets/ascend-quantization-modelslim-fractal-nz-primer/02-quant-model-description-layer-map.svg)

死守敏感层保 `FLOAT` 的账非常划算。MoE 的 Router `gate` 参数量微乎其微，可一旦量化误差让它的 Top-K 选错了一个专家，整层 FFN 的计算就全跑偏了；`lm_head` 直接决定十几万词表谁拿第一名，降比特极易在高概率候选之间翻盘。把这些总占比不到几个百分点的小层留在 BF16，几乎不费显存，却能把整模型精度稳稳托住。

另外一个实战里很好用的排障线索是：`modelslim.py` 查表时如果发现某个参数名在 JSON 里漏写了，并不会直接报错退出，而是打印一条告警并默认退回浮点加载。上线后如果你发现某几层耗时异常偏高、显存比预期多吃了一块，先搜启动日志里有没有漏键告警，十有八九是层名映射或 JSON 字段没对齐。

## 静态 W8A8 和动态 W8A8_DYNAMIC 差在哪，为什么 910C 生产主力都选动态

在 Ascend 910B / 910C 上，最常让人混淆的一对名字是 **`W8A8`**（静态）和 **`W8A8_DYNAMIC`**（动态）。打开 [`modelslim_w8a8_int8.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/quantization/modelslim/schemes/modelslim_w8a8_int8.py#L21-L115) 和 [`linear_method_npu.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/quantization/linear_method_npu.py#L60-L168)，两者的核心差别一眼就能看穿。

两者的权重 `weight` 在磁盘上完全一样，都是离线按输出通道量化好的 `torch.int8` 加上 `weight_scale`（形状 `[out, 1]`）。真正的分水岭在于**在线运行时，BF16/FP16 激活怎么变成 INT8**。

先看静态 **`W8A8`**。它在离线校准阶段就替整层激活写死了两个标量 `input_scale` 和 `input_offset`，同时预存好了 `int32` 的 `quant_bias` 和 `deq_scale`（一个容易踩到的类型细节：模型主精度是 BF16 时 `deq_scale` 是 `float32`，主精度是 FP16 时 `deq_scale` 必须打包成 `int64` 位描述符供 Cube FixPipe 读取）。如果 ModelSlim 离线还做了 SmoothQuant 激活平移，甚至会把平移偏置塞进前一层 `RMSNorm.bias` 里，这也是为什么 [`modelslim.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/quantization/modelslim/modelslim.py#L60-L117) 里专门有 `_patch_rmsnorm_with_bias()` 给昇腾 `RMSNorm` 动态打补丁。推理时，[`NPUW8A8Int8LinearMethod`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/quantization/linear_method_npu.py#L60-L119) 预先算好 `aclnn_input_scale_reciprocal = 1 / input_scale`，前向时调 `npu_quantize` 按写死的缩放比例把激活映射进 INT8，不用扫描整行最大值，前处理最快；而且在 `RowParallelLinear` 开启 TP 并行时，只有 rank 0 会把 `quant_bias` 融进 `npu_quant_matmul`，避免 AllReduce 后把偏置重复加 N 遍。

再看动态 **`W8A8_DYNAMIC`**。它直接扔掉了静态 `input_scale`、`input_offset` 和 `quant_bias`。每次进 Linear 前，调一次 **`torch.ops.npu.npu_dynamic_quant`**，按每一行 Token 现场算出这一行自己的绝对最大值和 `pertoken_scale`（形状 `[M]`），把激活紧贴上限压成 `X_int8`，再把 `pertoken_scale` 和 `weight_scale` 一起喂给 `npu_quant_matmul`（底层落到 CANN `QuantBatchMatmulV3`）随路反量化还原。

![静态 W8A8 与动态 W8A8_DYNAMIC 算子数据流对比图](../../assets/ascend-quantization-modelslim-fractal-nz-primer/03-w8a8-static-vs-dynamic-dataflow.svg)

拿一个只有 3 个元素的 Token 向量 `[0.5, -1.2, 48.0]` 算笔小账，马上就能体会为什么 910C 生产部署几乎清一色选动态。假设离线校准集里激活最大值只有 `16.0`，静态 `W8A8` 写死 `input_scale = 16.0 / 127 ≈ 0.126`；线上一旦长上下文或某个罕见代码 Token 冒出 `48.0` 这个离群峰值，除以 `0.126` 算出 `381`，会被硬生生截断在 INT8 上限 `127`，相当于把 `48.0` 削成了 `16.0`，丢掉三分之二幅值。换成 `W8A8_DYNAMIC`，这一行现场算出 `pertoken_scale = 48.0 / 127 ≈ 0.378`，`48.0` 完整落到 `127`，零截断，其他没有离群点的普通 Token 仍然各自用自己的小 scale，互不牵连。

虽然 `W8A8_DYNAMIC` 在 Dense 层门前多了一次轻量的 `npu_dynamic_quant`，但它保住了长上下文和 MoE 突发异常值下的精度底线。更划算的是在 MoE 和融合 MLA 路径上，`NPUW8A8Int8DynamicLinearMethod` 支持直接接收上游打包好的 `(quant_out, dynamic_scale)` 元组：比如 `mlaprolog` 核或者 DeepEP 跨卡 Dispatch 可以在发通信前就把激活压成 INT8 并捎带 `pertoken_scale` 发给对端卡，跨卡通信字节数直接砍半，对端卡进 `W13` 时直接复用现成的 INT8 激活，连那一次动态量化都省了。

## MXFP4 权重怎么打包进 FRACTAL_NZ，UE8M0 块缩放因子为什么要重排成 3D

走到微缩放浮点（`W8A8_MXFP8`、`W4A8_MXFP`、`W4A4_MXFP4`）这一步，权重打包和缩放因子布局比 INT8 更讲究。先把一个真实线性层（比如 `out = 4096, in = 7168`）的显存账算清楚：

| 方案 | 盘面权重形状与类型 | 权重体积 | 配套 Scale 形状与体积 | 单元素均摊比特 |
| --- | --- | --- | --- | --- |
| 原生 `BF16` | `[4096, 7168]` (`bfloat16`) | `56.00 MiB` | 无 | `16.00 bit` |
| `W8A8_DYNAMIC` | `[4096, 7168]` (`int8`) | `28.00 MiB` | `[4096, 1]` (`bf16`, `8 KiB`) | `8.00 bit` |
| `W4A8_MXFP` / `MXFP4` | `[4096, 3584]` (`uint8`, 2×FP4) | `14.00 MiB` | `[4096, 224]` (`uint8` `UE8M0`, `0.875 MiB`) | `4.25 bit` |

光把体积压到 `14.875 MiB` 还不够，想要在 AI Core Cube 上跑出满带宽和满算力，权重进 HBM 后必须重新排成 Cube 硬件原生吞吐的分形块格式 `FRACTAL_NZ`（例如 INT8 对应 16×32 的 512 字节分形块，一次搬进 L0B 矩阵寄存器刚好无缝铺满）。

有意思的是，INT8 和 packed MXFP4 在 `process_weights_after_loading()` 里的转置与格式转换顺序**刚好相反**。在 [`linear_utils.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/quantization/linear_utils.py#L71-L75) 里，INT8 权重是先在普通 `ND` 下把 `[out, in]` 物理转置成 `[in, out]` 再调用 `npu_format_cast`；而到了 [`linear_method_npu.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/quantization/linear_method_npu.py#L566-L655) 的 **`W4A8_MXFP`**（权重 4-bit MXFP4 + 激活 8-bit MXFP8），代码必须反过来做：

```python
# 1. 盘面 packed FP4 (uint8 [4096, 3584]) 先转 FRACTAL_NZ_C0_16，再做零拷贝视图转置 -> [3584, 4096]
layer.weight.data = npu_format_cast(
    layer.weight.data,
    NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
    customize_dtype=torch.float8_e4m3fn,
    input_dtype=fp4_dtype,  # float4_e2m1fn_x2
)
layer.weight.data = layer.weight.data.transpose(-1, -2)

# 2. UE8M0 块缩放因子 [4096, 224] 重排成 3D [112, 4096, 2]
n, k = layer.weight_scale.data.shape
layer.weight_scale.data = layer.weight_scale.data.reshape(
    n, k // 2, 2
).transpose(-3, -2)
```

这短短十几行代码，藏着昇腾低比特打包最关键的四条硬规则：

1. **两枚 FP4 沿 `in` 维塞进 1 个 `uint8`，靠 `input_dtype` 声明真实身份**。PyTorch 里 4-bit 无法单字节寻址，ModelSlim 导出时把沿 `in` 维相邻的两个 `E2M1` 打包进 1 个 `uint8`（类型记作 `float4_e2m1fn_x2`，`[4096, 7168]` 变成 `[4096, 3584]`）。正因为两个元素锁在同一个字节里沿 `in` 维拼接，绝对不能像 INT8 那样先转置再转 NZ，否则打包轴直接错位。调用 `npu_format_cast` 时保持 `uint8` 外壳，用 `input_dtype=float4_e2m1fn_x2` 和 `customize_dtype=torch.float8_e4m3fn` 通知底层按 FP4 语义重排成 Cube 专用的 **`FRACTAL_NZ_C0_16`（格式号 `50`）**。
2. **转完 `FRACTAL_NZ` 后的 `.transpose(-1, -2)` 绝不能接 `.contiguous()`**。`npu_quant_matmul` 要求权重逻辑形状是 `[K, N]`（打包后是 `[3584, 4096]`）。这里的 `.transpose(-1, -2)` 只改逻辑维度元信息、不动底层分形物理字节；一旦多写一个 `.contiguous()`，就会触发显存拷贝把分形排布彻底打散。
3. **`UE8M0` 缩放因子要拆成 3D `[in/64, out, 2]`（奇数块还得补零对齐）**。按 OCP MX 标准，每 `32` 个元素共用 `1` 字节 `UE8M0` 指数，所以 `in = 7168` 对应 `7168 / 32 = 224` 个缩放因子，盘面 `weight_scale` 是 2D `[4096, 224]`。昇腾 Cube 指令沿 `K` 维每次成对吞吐两个 32 元素块（共 64 元素），所以必须把 `224` 拆成 `(112, 2)` 再把 `112` 转置到第 0 维，变成 `[112, 4096, 2]`。顺带一提，遇到 `K / 32` 恰好是奇数的非整除维度（如 `NPUMXFP8LinearMethod` 源码注释里提到的 `K = 4304 → 135` 块），加载器还会先用 `F.pad(..., (0, 1))` 补成 `136` 块再拆成 `68` 对。
4. **前向动态激活缩放因子天然匹配同样的 3D 形状**。推理时调用 `torch.ops.npu.npu_dynamic_mx_quant(x_2d, dst_type=torch.float8_e4m3fn)`，硬件直接吐出 `[tokens, 112, 2]` 的 `UE8M0` 激活缩放因子，和权重的 `[112, 4096, 2]` 严丝合缝送入 `npu_quant_matmul(..., group_sizes=[0, 0, 32])`。

![MXFP4 双数打包进 FRACTAL_NZ_C0_16 与 UE8M0 3D Scale 重排解剖图](../../assets/ascend-quantization-modelslim-fractal-nz-primer/04-mxfp4-packing-and-scale-layout.svg)

如果手头只有原始 BF16 Checkpoint、暂时不想等 ModelSlim 离线校准，SGLang 也支持**加载期在线量化（Online MXFP4）**：在 [`linear_method_npu.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/quantization/linear_method_npu.py#L510-L535) 里，加载阶段直接调用 `npu_dynamic_mx_quant(weight_fp, dst_type=fp4_dtype, round_mode="rint", scale_alg=2, dst_type_max=7.25)`，现场把 BF16 权重压成 packed FP4 和 3D `UE8M0` scale，后面走的 NZ 打包和 `npu_quant_matmul` 路径和离线导出完全一致。

## 从 Ascend 910C 到 Ascend 950，为什么两代芯片的量化路线会彻底换挡

选量化方案最忌脱离芯片硬件盲抄启动命令。把 Ascend 910B/910C（`DAV_2201`）和 Ascend 950（`DAV_3510`）摆到同一张图里，就能看明白为什么两代芯片的推荐配方完全不同：

![Ascend 910C 与 Ascend 950 两代芯片量化路线对比图](../../assets/ascend-quantization-modelslim-fractal-nz-primer/05-910c-vs-950-quantization-roadmap.svg)

在 **Ascend 910B / 910C** 上，Cube 单元原生只加速 FP16 / BF16 和 **INT8**，没有原生 FP8 / FP4 硬件指令。因此在 910C 上想同时省一半显存、又让算力和访存双双提速，甜点方案就是 **`W8A8_DYNAMIC`（INT8）**。如果你拿到的是开源社区发布的 FP8 Checkpoint，直接往 910C 上硬塞，加载器只能先把权重反量化回 BF16 再算，显存又涨回两倍；正确做法是用 ModelSlim 重新校准导出 `W8A8_DYNAMIC`，或者在显存非常紧张时使用 `W4A8_DYNAMIC`。

到了 **Ascend 950（950DT / 950PR）**，Cube 硬件原生接入了 **FP8、MXFP8、MXFP4 和 HiF8**（950DT 高配档原生 MXFP4 峰值算力达 `1,946 TFLOPS`），再加上片上新增了 `L0C → UB` 随路量化直连通路，整个量化重心全面转向微缩放浮点：追求近无损精度选 **`W8A8_MXFP8` + `MXFP8 KV Cache`**（`QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL`）；追求极致 Decode 带宽和单卡吞吐，就切 **`W4A8_MXFP`**（权重 `4.25 bit` 省带宽、激活 `8.25 bit` 保精度）或全 4 比特 **`W4A4_MXFP4`**，直接走单级原生 `npu_quant_matmul`，不再绕道反量化回 BF16。

## 昇腾量化部署最容易踩的五个坑

下面把 SGLang 昇腾量化源码和线上排障里踩得最疼的五个真实坑收在一起，起服前逐条核对就能绕开大部分无谓折腾：

![昇腾量化部署与 FRACTAL_NZ 打包五个高频踩坑速查图](../../assets/ascend-quantization-modelslim-fractal-nz-primer/06-ascend-quant-five-pitfalls.svg)

1. **`FRACTAL_NZ` 视图转置后手滑接了 `.contiguous()`**。做完 `npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` 之后的 `.transpose(-1, -2)` 只是逻辑视角翻转，一旦接上 `.contiguous()` 就会强制把分形物理布局拷贝打散，轻则走慢路径性能暴跌，重则直接触发算子格式校验失败。
2. **给 FP16 模型喂了 `float32` 的 `deq_scale`（或者反过来）**。在静态 `W8A8` 路径里，[`modelslim_w8a8_int8.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/quantization/modelslim/schemes/modelslim_w8a8_int8.py#L103-L114) 明确规定 `bfloat16` 对应 `float32` `deq_scale`，而 `float16` 必须对应打包后的 `int64` `deq_scale`。导出配方与起服 `--dtype` 混用，轻则启动校验报错，重则算出来整片乱码。
3. **Ascend 950 旧版 `torch_npu` 报 `x2 should be in ... nz format, but it is 2`**。SGLang [`linear_method_npu.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/quantization/linear_method_npu.py#L585-L592) 源码里专门留了警告注释：Ascend 950 默认 `allow_internal_format=False`，但显式调用 `npu_format_cast` 依然会正确产出 `FRACTAL_NZ_C0_16`（格式号 `50`）。如果用旧版 `torch_npu`（如 `2.10.0.dev20260320`）跑 `W4A8_MXFP` Prefill 时撞上 `but it is 2`（把 NZ 误判成 ND 格式 `2`），正途是升级到包含 FP4 NZ 修复的 `torch_npu` 版本（`2.10.0.post1.dev20260624` 及之后），千万不要为了绕过报错把权重退回普通 `ND` 格式。
4. **`quant_model_description.json` 漏键静默回退浮点**。升级模型架构、改动层名映射（例如 MTP / DSpark 草稿头或融合 QKV）后，如果 JSON 里的参数键名和代码里对不上，对应层会悄悄退回 BF16。排查时直接搜启动日志里的回退告警，或者打印各层 `weight.dtype` 抽查一眼即可确认。
5. **在 Ascend 910C 上硬塞社区原生 FP8 权重，或者给 `npu_quant_matmul` 喂 0 行空张量**。前者因为 910C 没有原生 FP8 Cube 指令，退回反量化 BF16 后显存和延迟全线崩盘，必须用 ModelSlim 重导 `W8A8_DYNAMIC`；后者常见于开启 Attention DP 后空闲 Rank 收到 0-token 保活批次，直接调用 `npu_quant_matmul` 会抛 `QuantMatmul not support to process empty tensor currently`，自定义 NPU 量化算子封装时记得像 `_empty_quant_matmul_output` 一样对 `numel() == 0` 提前返回空输出张量。

## 延伸阅读

把昇腾量化工具链和权重打包摸透之后，顺着下面几篇可以继续往底层比特数学、W8A8 执行链源码和物理迁移走：

- 补齐 FP8 / MXFP4 / `UE8M0` 每个比特的精度、乘法器面积与带宽手算账：[FP16、BF16、FP8、MXFP4 与 UE8M0 缩放因子入门](../fundamentals/floating-point-formats-and-ue8m0-primer.md) 和 [推理量化入门](../fundamentals/what-is-llm-quantization.md)。
- 看 DeepSeek-V4 在 Ascend 910C 上从 ModelSlim 配方到 CANN `QuantBatchMatmulV3` 的源码级追踪与小 `M` 性能分析：[DeepSeek-V4 W8A8 执行链：从量化权重到 Ascend INT8 算子](deepseek-v4-w8a8-ascend-910c.md) 和 [DeepSeek-V4 W8A8 性能分析：小 M、NZ 布局与测量方法](../performance/deepseek-v4-w8a8-ascend-910c-performance.md)。
- 理解 `FRACTAL_NZ` 硬件原理与动态 EPLB 如何不拆 NZ 直接搬物理字节：[昇腾 NPU 架构完全入门](ascend-npu-architecture-primer.md) 和 [保留物理字节搬运：Ascend EPLB 物理存储迁移](../performance/ascend-eplb-physical-storage-migration.md)。
- 了解 `npu_format_cast` 和 ACLNN 两段式在昇腾软件栈里到底发生在哪一层：[CANN、torch_npu、op-plugin 与 ACLNN 入门](cann-torch-npu-op-plugin-aclnn-primer.md)。

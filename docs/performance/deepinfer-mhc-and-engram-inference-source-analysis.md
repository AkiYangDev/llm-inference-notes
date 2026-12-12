# mHC（流形约束超连接）与 Engram 在推理侧怎么落地：惰性合并、mega_mhc 融合与 Host 卸载

DeepSeek-V4.1-Flash 在模型结构上引入了两个让推理引擎非常头疼的新组件：**mHC（Manifold-Constrained Hyper-Connections，流形约束超连接）**把 Transformer 传统的单路残差流扩成了 4 路并加上 Sinkhorn 双随机矩阵约束；**Engram** 则在部分编码器层挂了一张按 n-gram 哈希查表的大容量静态嵌入表。

从论文视角看，mHC 改的是残差干线，Engram 改的是静态知识存储，像是两条互不相关的线。但把 DeepInfer 和 SGLang 的推理源码摊开，会发现它们不仅分别打中了推理系统最贵的两个资源（mHC 打中 HBM 读写带宽，Engram 打中 HBM 容量与并发上限），而且在前向执行的同一处层边界上直接撞在了一起：Engram 正是作为一个干线干预钩子（`hc_post_intervention`）插在 mHC 的 `post` 与 `pre` 之间，直接决定该层能不能走单核融合的 `mega_mhc`。

本文基于 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`、`sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047` 和 `sgl-project/sgl-kernel-npu@2308203e716b151cdee449ddca4aef9f56851fd5`，把 mHC 的惰性合并与 `mega_mhc` 五合一融合、Engram 的异步查表与 Host 卸载、两条主线的交汇约束，以及 SGLang 在 SM100 / AMD gfx950 / Ascend 950DT 上的最新进展完整拆透。

## 一、mHC 为什么很吃 HBM 带宽：4 路残差与双随机流形约束

常规 Transformer 每个子层（Attention 或 FFN）周围只有一根宽度为 `H` 的残差流：输入 `R` 形状是 `[n, H]`，算完子层输出 `x` 后直接做一次逐元素相加 `R_new = R + x`。

mHC 把这根残差流扩宽了 `hc_mult = 4` 倍（`H = 5120` 时，单条 token 的残差干线宽度从 5,120 变成 20,480），干线张量形状变成 `[n, 4, H]`。每个子层前后都要多跑一套动态混合（[hc.py L50-L93](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L50-L93)、[mhc_ops.py L55-L143](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mhc_ops.py#L55-L143)）：

[![常规单路残差与 DeepSeek-V4.1 四路 mHC（流形约束超连接）对比](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/01-mhc-four-stream-residual-math.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/01-mhc-four-stream-residual-math.svg)

*图 1　常规单路残差与 4 路 mHC 的张量形态对比。每个子层都要从 `[n, 4, H]` 算出 24 个混合系数、汇聚成 `[n, H]` 进入子层，算完再写回 `[n, 4, H]`。*

具体拆成前后两步：

1. 进入子层前（`pre`）：把 `[n, 4H]` 送进 FP32 投影矩阵 `fn`（形状 `[24, 4H]`，其中 `24 = 4 + 4 + 4 × 4`），用 Split-K TF32 GEMM 加 RMSNorm 算出每条 token 的 24 个原始混合系数，拆成 3 份：输入汇聚权重 `pre_layer_mix [n, 4, 1]`、输出回写权重 `post_layer_mix [n, 4, 1]`、以及 4 路内部混洗矩阵 `comb_res_mix [n, 4, 4]`。接着对 `comb_res_mix` 做多轮 **Sinkhorn 归一化**（[mhc_ops.py L90-L94](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mhc_ops.py#L90-L94)），把它投影到行和与列和均为 1 的**双随机矩阵流形**上，防止 4 路残差经过 40 余层后幅值爆炸。最后按 `pre_layer_mix` 把 4 路干线加权压回单路 `[n, H]`，再过子层的 `RMSNorm` 和 FP8 量化。
2. 离开子层后（`post`）：子层产出单路结果 `x [n, H]` 后，通过 `mhc_post` 把它写回 4 路干线：

\[
R_{\text{new}} = \text{comb\_res\_mix} \cdot R + \text{post\_layer\_mix} \cdot x
\]

DeepSeek-V4.1 还采用了一种 **Shifted mHC（`hc_shifted = True`）** 变体（[hc.py L57-L60, L335-L350](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L57-L60)）：每个子层的 `pre_layer_mix` 往后错半层，前一个子层算出来的 `pre_layer_mix` 交给下一个子层用；第 0 层的第一个子层直接取第 0 路残差 `next_residual[:, 0, :]`（无需计算），最后一个子层算出的 `pre_layer_mix` 在模型末尾直接把 4 路压回 1 路送给 `lm_head`，因此 Shifted 权重甚至不需要额外的 `HCHead` 参数。

这套结构对推理的最大冲击不是计算量（`[n, 24, 4H]` 的小矩阵乘 FLOPs 很小），而是 **HBM 读写带宽**：如果按教材顺序在 Attention 末尾先跑 `mhc_post` 把 `[n, 4, H]` 写回 HBM，到了 FFN 开头再把 `[n, 4, H]` 读出来算 `pre` 系数、再读一次 `pre_apply_mix` 写出 `[n, H]`、再读一次 `RMSNorm`、再读一次 FP8 量化，每个子层边界都要把 4 倍宽度的残差干线在 HBM 里来回倒腾四五趟。

## 二、惰性合并（`HCLazyPostData`）与跨子层 `mega_mhc` 五合一融合

要消掉这些 HBM 往返，核心思路很直白：**Attention 算完之后不要急着跑 `mhc_post` 更新 4 路干线，而是把待回写的单路输出 `x` 和回写所需的系数一起往后传，等到了 FFN 开头，用同一个大核把“上一子层的 `post` + 本子层的 `pre` + Sinkhorn + `RMSNorm` + MXFP8 量化”一口气全部在片上做完。**

DeepInfer 为这套延迟交接定义了一个极轻的数据包 [HCLazyPostData](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc_lazy.py#L14-L31)（故意做成零依赖的叶子模块，方便 YOCO 截断逻辑直接按行 gather 它而不引入整套 mHC 算子栈）：

```python
# deepinfer/model_executor/models/v4_modules/hc_lazy.py L14-L31
@dataclass
class HCLazyPostData:
    residual: torch.Tensor | None        # [1, n, hc_mult, hidden_size]
    post_layer_mix: torch.Tensor | None  # [1, n, hc_mult, 1]
    comb_res_mix: torch.Tensor | None    # [1, n, hc_mult, hc_mult]
    pre_layer_mix: torch.Tensor | None   # [1, n, hc_mult, 1]（仅 shifted HC）

    def clear(self) -> None:
        self.residual = self.post_layer_mix = self.comb_res_mix = self.pre_layer_mix = None
```

[![拆分执行与 HCLazyPostData 惰性合并加 mega_mhc 一核融合对比](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/02-lazy-post-and-mega-mhc-fusion.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/02-lazy-post-and-mega-mhc-fusion.svg)

*图 2　上：逐核拆分会让 4 路干线在 HBM 反复读写；下：`HCLazyPostData` 把 `post` 推迟到下一子层入口，由 `deep_gemm.mega_mhc` 一次核启动融掉全部 5 个操作。*

当下一子层进入 `HCLayerMixin._hc_fused_post_pre()`（[hc.py L188-L195](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L188-L195)），只要满足 `hc_post_intervention is None`、`hc_mult == 4`、`fn.shape[1]` 对齐 `4 × 1024`（Split-K 块约束）且 `prev_lazy_data` 完整，就直接进入 `_mega_mhc()`（[hc.py L220-L308](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220-L308)）：

```python
# deepinfer/model_executor/models/v4_modules/hc.py L237-L291 (节选)
residual = prev_lazy_data.residual.squeeze(0)
post_mix = prev_lazy_data.post_layer_mix.squeeze(0)
comb_res_mix = prev_lazy_data.comb_res_mix.squeeze(0)
prev_pre_mix = prev_lazy_data.pre_layer_mix.squeeze(0) if self.hc_shifted else None
prev_lazy_data.clear()  # 立刻释放旧引用，避免新旧两份 4 路残差同时驻留 HBM

if cast_kwargs:
    # FFN 侧接入 MegaMoE：直接把输出指针指向 sym_buffer.(x, x_sf)
    y_fp8, y_routed_sf = cast_kwargs["out"]
    y_shared_sf = cast_kwargs.get("extra_sf_out")
    shared_sf_block_m = cast_kwargs.get("extra_sf_block_m", 0)
...
deep_gemm.mega_mhc(
    x, residual, prev_pre_mix, post_mix, comb_res_mix,
    fn=hc_modules.fn, mix_scales=hc_modules.scale, mix_bases=hc_modules.base,
    ...,
    new_residual=new_residual, new_prev_mix=new_prev_mix,
    new_post_mix=new_post_mix, new_comb_res_mix=new_comb_res_mix,
    y_bf16=y_bf16, y_fp8=y_fp8, y_gemm_sf=y_gemm_sf,
    y_routed_sf=y_routed_sf, y_shared_sf=y_shared_sf, shared_sf_block_m=shared_sf_block_m,
)
```

这一处调用同时完成了三件非常值钱的工程优化：

1. 核启动前立刻调用 `prev_lazy_data.clear()` 解除旧包引用，避免在分配 `new_residual` 之后两个 `[n, 4, H]` 干线同时占用 HBM 峰值显存。
2. 一次 `deep_gemm.mega_mhc` 直接吐出**三路结果**：更新后的 `HCLazyPostData` 留给再下一个子层，`y_bf16` 留给 MoE 路由器门控 `bf16_mega_gate`，而 MXFP8 激活与 scale `(y_fp8, y_routed_sf)` 按 `cast_kwargs["out"]` 的指针契约**原地写进 MegaMoE 的 `sym_buffer`**，顺手省掉了 SGLang 现行 950DT MegaMoE 路径上实测 0.89 ms/步的 `_prepare_inputs()` 整理开销。
3. 在 Attention 侧没有 `cast_kwargs` 但启用了 per-32 MXFP8 时（L255-L261），`_mega_mhc()` 会直接按硬件对齐格式输出 `y_gemm_sf`（列主序、`m_pad` 4 行对齐，CUDA 用 `torch.int32` 每字打 4 个 UE8M0 scale，Ascend 950DT 用 `torch.int16` 每字打 2 个），同样省掉一次独立量化核。

## 三、Engram 推理全链路：词表压缩、素数哈希与第 0 层前异步预取

看完 mHC 的带宽优化，再看另一条主线 **Engram**。Engram 的本质是一张挂在部分编码器层上的超大容量静态 n-gram 查表嵌入表：每条 token 只按它最近的 n-gram 窗口算出几个哈希下标，从大表里取出极少几行特征，经投影门控融进残差干线，用低成本静态查表换取模型知识容量，几乎不增加矩阵计算量。

[![Engram 推理全链路：词表压缩、多头素数哈希、异步预取与门控融合](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/03-engram-lookup-to-gate-pipeline.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/03-engram-lookup-to-gate-pipeline.svg)

*图 3　Engram 在 DeepInfer 中的完整执行链路：离线建压缩词表与全局唯一素数哈希表，每次前向在第 0 层前即发起异步查表，到目标层后经融合投影原地门控写回 4 路干线。*

沿着 [engram_metadata.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram_metadata.py#L16-L116) 和 [engram.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L35-L253)，整条链路分为四步：

1. 启动时构建词表归一压缩表（`CompressedVocabulary`, `engram_metadata.py` L16-L55）。对原始词表逐 token 解码，顺序执行 NFKC、NFD、去重音、小写化和空白折叠，把大小写/空格变体合并到同一个压缩 ID 以提高 n-gram 命中密度；若遇到非法 UTF-8 字节片（含 `\ufffd`），则保留原始词表拼写防止不同字节片错误塌缩。生成的 `old2new` 表同时缓存为 CPU `np.ndarray` 和设备端 `lookup_table_gpu`，多模态图像 token 统一映射成哨兵值 `-1`（`IMAGE_SENTINEL`）。
2. 构建跨层全局唯一的素数哈希表（`EngramLayout` & `NgramHashMapping`, L58-L116）。按配置顺序，为每一个 `(layer_id, ngram_order, head)` 用 `sympy.nextprime` 分配一个**跨所有层和所有头全局不重复的素数**作为表长，再用 `seed + 10007 * layer_id` 生成奇数 64 位乘子（`* 2 + 1`），减少不同头之间的哈希碰撞。
3. 在第 0 层开始计算前发起异步预取（[deepseek.py L205-L216](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/deepseek.py#L205-L216)、[engram.py L233-L253](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L233-L253)）。因为 Engram 的查表键只依赖输入 token 的离散 n-gram 窗口（ZOS 异步 Decode 下由设备核 `gather_engram_tokens_zos_tl` 现场拼出），完全不依赖任何前序隐藏态，`EngramRuntime.fetch()` 在第 0 层还没跑之前就一次性算出所有 Engram 层的哈希，向 `EngramBuffer` 发起后台异步拉取，立刻返回一个 `{layer_id: hook}` 回调字典。
4. 运行到 Engram 挂载层时消费融合（[engram.py L130-L166](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L130-L166)）。调用 `embed_hook()` 拿到早已到达 HBM 的 FP8 嵌入向量，经 `fused_kv_projection` 一次性投影成 `[total_q, hc_mult + 1, n_embed]`（即 1 路 Key 加对应 4 路 mHC 的 4 路 Value），再调用 `tile_kernels.engram.engram_gate_fwd(..., inplace=True)`（使用初始化期预合并好的静态权重 `weight_fused = fused_weight(weight_hidden, weight_embed)`，并传入 `images_seq_mask` 跳过视觉 token），**原地**门控写回 4 路残差干线。

## 四、两条主线的交汇点：`hc_post_intervention` 为什么会打断 `mega_mhc`

看到 `engram_gate_fwd` 直接在 `[total_q, 4, n_embed]` 上做原地门控，就能马上明白 mHC 和 Engram 是怎么在层边界上咬合的。

翻开 [decoder_layer.py L111-L143](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/decoder_layer.py#L111-L143)，如果当前层挂了 Engram，它会构造一个回调函数 `hc_post_intervention` 传进 `self.attn_norm_forward(hidden_states, residual, hc_post_intervention)`：

```python
# deepinfer/model_executor/models/decoder_layer.py L111-L118
if self.engram is not None:
    assert self.hc_enabled and embed_hook is not None
    hc_post_intervention = lambda trunk: self.engram(
        trunk, embed_hook, getattr(input_metadata, "images_seq_mask", None)
    )
else:
    hc_post_intervention = None
```

[![mHC 与 Engram 的交汇点：hc_post_intervention 为什么会绕过 mega_mhc](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/04-mhc-engram-intervention-boundary.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/04-mhc-engram-intervention-boundary.svg)

*图 4　普通层走单核 `mega_mhc`；挂载了 Engram 的层因为必须在 `hc_post` 与 `hc_pre` 之间插入 4 路干线门控，会主动绕过 `mega_mhc` 退回拆分路径。*

回到 [hc.py L188-L218](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L188-L218)，这一层的执行流会故意分叉。绝大多数普通层满足 `hc_post_intervention is None`，直接走单核 `_mega_mhc()`；而到了 Engram 挂载层，由于无法把 `self.engram()` 塞进闭源大核 `deep_gemm.mega_mhc` 内部，代码会先显式调用 `self.hc_post()` 把上一子层输出合并进 4 路干线 `next_residual` 并清空旧 lazy 包，接着执行 `next_residual = hc_post_intervention(next_residual)` 完成 Engram 门控。如果是第 0 层且开启 `hc_shifted`，就在 Engram 干预**之后**直接取第 0 路视图 `next_residual[:, 0, :]`（RMSNorm 可直接消费 strided 视图），其余层调用 `mhc_pre_apply_mix`，最后走 `_hc_pre()` 生成新的 `HCLazyPostData`，从下一个子层起立刻恢复 `mega_mhc` 快路径。

另外，在 [yoco.py L129](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L129) 还能看到一条显式架构断言：Engram 只挂载在前半段编码器层（producer-only），因此绝不会把 Engram 清空后的 lazy 状态带到 YOCO 的 140-token 截断边界上。

## 五、Engram Host 卸载：GPU 单边 RDMA 预取与 950DT 现状

mHC 省的是 HBM 带宽，而 Engram 在部署期最大的难题是 **HBM 容量**。整张跨层静态大词表动辄占据数十 GB 显存，但每一步 Decode 实际被当前 batch 命中的行只是九牛一毛。如果整张表常驻 HBM，直接挤掉的就是长上下文 KV Cache 池空间。

[![DeepInfer Engram 存储架构对比：GPU 单边 RDMA 卸载 vs Ascend 950DT 常驻 HBM](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/05-engram-host-rdma-offload-vs-npu-hbm.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/05-engram-host-rdma-offload-vs-npu-hbm.svg)

*图 5　DeepInfer 在 GPU 上把大容量 FP8 词表分片放进主机内存由网卡单边 RDMA 拉取，仅把小体积 scale 留 HBM；Ascend 950DT 上目前写死全驻 HBM。*

DeepInfer 在 NVIDIA GPU 集群上的做法记录在 [Q&A L81-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88) 与 [engram.py L193-L253](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L193-L253) 里：

1. Engram 使用独立的词表并行组 **ENP** 沿词表维度做分片：Prefill 用 `ENP8`，Decode 的 `ENP` 规模与 `DP/EP` 齐平（如 64 卡），每张卡对应的本地主机内存只存 `1 / ENP` 的 FP8 权重分片，并注册为 RDMA 可读区域（[userbuffer.py L144](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/parallel_utils/userbuffer.py#L144) 的 `use_cpu_rdma_storage = not envs.DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`）。
2. 权重与缩放系数分离存放。[engram.py L214-L231](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L214-L231) 初始化时，大体积的 FP8 权重通过 `cuda_view_for_write()` 包装主机指针移交给 DeepEP `EngramBuffer` 后立刻 `release_storage()`；而体积极小的 UE8M0 scale 则调用 `gather_sf()` 打包后经 `all_gather_into_tensor` 留在 GPU HBM，走高速 NVLink 传输。
3. 前向第 0 层启动前发出单边 RDMA Read，网卡在后台把命中的极少几行 FP8 权重从各节点主机 DRAM 拉进 GPU HBM，整个传输耗时完全被前序编码器层的计算盖住。

[![Engram 前向开头异步预取与前序编码器层重叠时间线](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/06-engram-async-prefetch-timeline.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/06-engram-async-prefetch-timeline.svg)

*图 6　由于 Engram 哈希仅依赖离散输入 token，第 0 层前即可发起异步预取，把跨总线或跨网卡读取延迟藏在前序层计算之下。*

反观 Ascend 950DT，DeepInfer 在 [environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 写死了：

```python
# deepinfer/environ.py L155
DEEPINFER_ENGRAM_FORCE_GPU_STORAGE = EnvVar(lambda v: _bool(v) or envs.DEEPINFER_ACCELERATOR == "ascend")
```

也就是说，DeepInfer 目前在 NPU 上还没打通 CPU RDMA 卸载，所有 Engram 参数只能全塞在 950DT 的 HBM 里。这也是 950DT 线上稳态单卡并发停在约 53.7 req/卡（比 SM100 的 74.7 少 28%）的重要原因之一。

## 六、对照 SGLang `c92a64a1` 与在途 PR：mHC 的缺口与 Engram 的反超

把这两条线对照 `sgl-project/sglang@c92a64a1` 和社区在途 PR，会出现一个很有意思的不对称格局：**在 mHC 上，SGLang 950DT 还落后 DeepInfer 一截；但在 Engram Host 卸载上，SGLang 950DT 反而正在抢先落地。**

### 6.1 mHC：SGLang 三平台进度与 Ascend 950DT 剩余缺口

SGLang 在 [`models/deepseek_v4_mhc.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_mhc.py#L186-L251) 里已经抽象出了一套非常干净的 `HcState` / `HcPending` 状态机（带 `release()` 及时释放死残差引用，带 `take_rows()` 支持 YOCO 尾层行裁剪），但底层融合核在三个平台上的进度并不对齐：

[![mHC 融合程度跨平台对照：DeepInfer vs SGLang c92a64a1](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/07-sglang-vs-deepinfer-mhc-status.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/07-sglang-vs-deepinfer-mhc-status.svg)

*图 7　SGLang `c92a64a1` 中 SM100、AMD gfx950 与 Ascend 950DT 的 mHC 融合深度对比。*

Ascend 950 目前通过已合入的 [`#53057`](https://github.com/sgl-project/sglang/pull/53057) 实现了 `_npu_combine_premix()`（[`deepseek_v4_mhc.py` L548-L585](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_mhc.py#L548-L585)），用 `sgl_kernel_npu.operators.hyper_conn.mhc_pre_dpskv4` 融掉了上轮 `pre_mix` 折叠和本轮 `triplet + Sinkhorn`，但随后依然要单独调 `hc.norm(y)`，也没把前子层的 `post` 和下游 MegaMoE 的 `sym_buffer` MXFP8 直写融进去。下一步沿着 SM100 的 `#46056` 接口契约把 `post + pre + RMSNorm + sym_buffer MXFP8` 补成单个 950 核，才能彻底消除 4 路干线往返和 0.89 ms/步的 MegaMoE 输入整理开销。

### 6.2 Engram：SGLang 正在通过两条路线在 950DT 上抢先实现 Host 卸载

SGLang 主线的 [`layers/engram.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/layers/engram.py#L738-L1515) 原本就已经围绕 GPU 做了非常丰富的 Host 卸载设计（包括 `_HostTable` 节点共享表、`_PeerShards` 对等分片、无 ATS 时的 `EngramRowStager` 调度器提前暂存以及 `sort_ids` 排序聚合主机读）。虽然 `c92a64a1` 里 `_HostTable` 仍绑定 CUDA 的 `cudaHostRegister`，但 SGLang 社区已经在 Ascend 950 上并行推进两条 NPU Host 卸载方案：

[![Engram 主机内存卸载三条工程路线对比](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/08-engram-offload-three-routes.svg)](../../assets/deepinfer-mhc-and-engram-inference-source-analysis/08-engram-offload-three-routes.svg)

*图 8　DeepInfer GPU（单边 RDMA）与 SGLang Ascend 950 两条在途卸载路线（Mapped Host UVA 与 MemFabric `acc_offload`）对比。*

| 路线 | 对应 PR | 核心机制与优势 |
| :--- | :--- | :--- |
| Mapped Host UVA | [`sgl-kernel-npu #1138`](https://github.com/sgl-kernel-npu/pull/1138) + [`sglang #52582`](https://github.com/sgl-project/sglang/pull/52582) | 新增 `mapped_engram_gather` 核按 `int64` mapped-host 基址跨总线查表，覆盖 `E4M3FN / INT8` + packed E8M0 scale，配合 `engram_host_uva.py` 可直接进入 ACLGraph |
| MemFabric Offload | [`sglang #52723`](https://github.com/sgl-project/sglang/pull/52723) | 复用 `acc_offload` 卸载池同时覆盖 A3（910C）与 A5（950）的 DSV4.1 Engram 词表，与现有 HiCache 传输底座对齐 |
| 950 配套融合算子 | [`sglang #53837`](https://github.com/sgl-project/sglang/pull/53837) + [`#53702`](https://github.com/sgl-project/sglang/pull/53702) | 补齐 950 融合 Engram gate，并用乘法替代 E8M0 `int64` LeftShift（原理见本站 [Engram 乘法替代左移拆解](engram-e8m0-int64-leftshift-ascend-950.md)） |

这批 PR 合入后，SGLang 可以比 DeepInfer 更早在 Ascend 950DT 上把 Engram 词表移出 HBM，腾出显存承接更高并发，把 950DT 线上并发短板补上关键一块。

## 七、小结与延伸阅读

回看 mHC 与 Engram 在推理侧的落地方式，能看到一套贯穿整个 DeepSeek-V4.1-Flash 引擎的底层法则：**能延迟的绝不提前写 HBM**（`HCLazyPostData` + `mega_mhc` 五合一融合、只在 Engram 挂载层破例物化），**能提前算的绝不留在关键路径上等**（Engram 在第 0 层前按离散 n-gram 提前异步预取，把跨总线或跨网卡读取彻底藏进前序层计算）。

本篇与站内其余五篇 DeepInfer 950DT 系列文章构成完整拼图：

- 线上 53.7 并发、1.24:1 配比与 10 项移植总排序见 [DeepInfer Ascend 950DT 源码拆解与 SGLang 移植优先级](deepinfer-ascend-950dt-to-sglang-porting-analysis.md)。
- 线上部署 Q&A 与 ENP / Wide-EP 全局架构见 [DeepSeek 线上推理部署 Q&A 拆解](deepseek-production-inference-deployment-qa-explained.md)。
- `mega_mhc` 下游衔接的八卡 950DT 实测数据见 [八卡 Ascend 950DT MegaMoE Decode 实测](deepseek-v41-flash-megamoe-decode.md)。
- Decode 端三图共享内存池与 ZOS 异步调度见 [三图共享内存池与 ZOS 异步调度源码剖析](deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)。
- Prefill 端 YOCO 140-token 截断（以及为何 Engram 限定为 producer-only）见 [YOCO SWA 有界重放与 StateBlock 落盘布局](deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis.md)。
- 950DT 上 33 个 TileLang 生产算子（含 `gather_engram_tokens_zos` 与 LUT 量化）见 [DeepInfer 在 Ascend 950DT 上的 33 个 TileLang 算子模块](deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)。

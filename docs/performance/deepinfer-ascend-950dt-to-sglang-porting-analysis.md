# DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 最新主线与在途 PR，哪些优化还值得迁？

2026 年 12 月 1 日，DeepSeek 公开了一组 DeepSeek-V4.1-Flash 的线上运行数据，对比华为昇腾 **950DT-PC16 UBL128** 与一列标为“某竞品”的加速卡。翻开 DeepInfer 仓库里的 [推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L17)，对照卡直接写明为 **NVIDIA SM100**，两边的闲时单卡小时收入（17.6 美元与 47.5 美元）完全对应。

把表中几组数字并排看，立刻能抓出三处反差。950DT 的单卡 Prefill 非命中满载吞吐只有 SM100 的 **33.5%**（26.03K 对 77.74K tok/s），首字时延（TTFT）中位数却只慢了 **72 ms**（277 ms 对 205 ms）；SM100 集群按 **1:1** 配 Prefill 和 Decode 卡，950DT 集群配成了 **1.24:1**；拿单卡 Decode 吞吐除以单用户输出速度，950DT 稳态每卡大约挂着 **53.7 条**请求，比 SM100 的 **74.7 条**少了近三成。就在发布这组数据前三天（2026-11-28），DeepInfer 合并了一轮面向 Ascend 950DT 的系统更新，补齐了 1GB 大页 KV Cache、UDMA 专家权重重排、融合注意力、Mega-MHC 和采样校验全入图。

如果只翻 DeepInfer 不看 SGLang 上游最新代码，很容易把 SGLang 已经合入或者正在 PR 里推进的功能当成空白重复规划。截至 2026-12-02，SGLang 主线其实已经合入了 NPU P-core 绑核（`#53731`）、A5 mHC pre-mix 融合（`#53057`）、MoE A2A 共享专家融合（`#49341`）、LPLB（`#50975`）、NPU 批不变算子库以及面向 PP 的二次代价动态 Chunk 模型；同时，DSpark accept 入图（`#53224`）、融合 verify renorm（`#53002`）、HiCache 仅备份前 20 层 SWA（`#54431`）、TileLang-Ascend arch35 后端（`sgl-kernel-npu #1134`）以及 Ascend Engram Host UVA 卸载（`sgl-kernel-npu #1138`、`sglang #52582`）都已经在途。把这些扣除之后，剩下的才是真正值得从 DeepInfer 移植进 SGLang 的硬缺口。

本文全部源码核对固定在三个精确提交（核对日期 2026-12-02）：`deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`、`sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047` 与 `sgl-project/sgl-kernel-npu@2308203e716b151cdee449ddca4aef9f56851fd5`。文中明确区分四类证据：DeepSeek 公开的线上数据与 Q&A 实测表、上述三仓库可直接核实的源码与 PR 状态、本站此前在 SGLang Ascend 950DT 上采集的实测 trace，以及尚未跨框架实测的机制级判断。

## 一、从线上数据反推 950DT 的四个约束

对刚接触超节点命名的读者，先交代一下硬件规格。`950DT-PC16 UBL128` 指单台机器装 16 张 Ascend 950DT，多台机器通过 Unified Bus（灵衢高速总线）组成 128 卡互联域，用来在超节点内部跑大专家并行（Wide-EP64/128）。下面是 2026-12-01 16:00–18:00 观测窗口的公开数据原图。

[![DeepSeek-V4.1-Flash 2026-12-01 实际线上运行数据原图](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)

*图 1　DeepSeek-V4.1-Flash 线上数据原表（2026-12-01 16:00–18:00），对照平台为 950DT-PC16 UBL128 与 SM100。*

把两列数字折成比值，再补算原表没有直接写出的单 token 间隔和稳态并发，就能把 950DT 的瓶颈位置标出来。

| 指标 | 950DT-PC16 UBL128 | SM100（某竞品） | 950DT / SM100 | 推导出的运行特征 |
| --- | ---: | ---: | ---: | --- |
| Prefill 非命中满载吞吐 | 26.03K tps/卡 | 77.74K tps/卡 | 33.48% | 纯算力差距最大，约为 SM100 的 1/3 |
| Prefill 含命中满载吞吐 | 929.6K tps/卡 | 2.776M tps/卡 | 33.49% | 97.20% 命中率把有效吞吐放大了 35.7 倍 |
| TTFT P50 / P90 | 277 ms / 459 ms | 205 ms / 380 ms | 慢 72 / 79 ms | 平均输入 98.44K，实际非命中约 2.76K tokens |
| Decode 单卡吞吐 | 7.409K tps/卡 | 17.84K tps/卡 | 41.53% | 相对效率比 Prefill 高出约 8 个百分点 |
| Decode 单用户输出速度 | 137.9 tps | 238.9 tps | 57.72% | 单 token 平均间隔 7.25 ms（SM100 为 4.19 ms） |
| 反推稳态单卡并发请求数 | 约 53.7 req/卡 | 约 74.7 req/卡 | 71.9% | 单卡吞吐除以单用户速度，950DT 少 28% |
| P:D 卡数配比 | 1.24 : 1 | 1 : 1 | — | 41.53% ÷ 33.48% = 1.2404 |

[![从线上数据倒推 950DT 的四条瓶颈与 1.24:1 配比来源](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)

*图 2　以 SM100 为 100% 基准的 950DT 相对比例，以及闲时单卡创收的交叉验算。*

先看 **1.24:1** 这个配比是怎么算出来的。950DT 在 Prefill 阶段只能达到 SM100 的 33.48%，但在 Decode 阶段能跑到 41.53%。两数一除：

\[
\frac{41.53\%}{33.48\%} \approx 1.2404
\]

为了让 P 端供得上 D 端的消耗速率，950DT 集群必须多配 24% 的 Prefill 卡。把表底的闲时定价（命中 0.02 元/M、未命中 1 元/M、输出 4 元/M，Prefill 按 80% 负载计）代进去验算，950DT 单张 Prefill 卡每小时处理非命中 token 约 74.97M（收 74.97 元）加命中 token 约 2,602.3M（收 52.05 元），合计约 **127.0 元/卡·时**；单张 Decode 卡每小时产出 26.67M token，收 **106.7 元/卡·时**。按 1.24:1 加权平均正好是 **117.9 元/卡·时**，按 6.7 汇率折算就是表里的 **17.6 美元**（SM100 按同样口径算，P 卡 379.3 元/时、D 卡 256.9 元/时，1:1 平均正好 318.1 元/时即 47.5 美元）。在这套定价下，950DT 的 Prefill 单位卡时创收高于 Decode；凡是能把 Prefill 算力省下来一部分的优化，既降 TTFT，又能直接把 P:D 配比往 1:1 拉回。

再看为什么 Prefill 吞吐差 3 倍，TTFT 中位数却只差 72 ms。线上平均输入长达 98.44K tokens，靠着保存超过 72 小时的 3FS 持久化缓存，平均输入缓存命中率达到 **97.20%**。单次请求真正需要现场计算的后缀长度平均只有大约 2.76K tokens：

\[
98{,}440 \times (1 - 0.9720) \approx 2{,}756\text{ tokens}
\]

再叠加 DeepSeek-V4.1-Flash 的 YOCO 解码器有界重放只算末尾 140 个 token，实际 Prefill 计算量又砍掉近一半。纯计算时间被压缩到百毫秒级后，TTFT 里的非计算项就会凸显出来，比如访问近 100K 历史 KV 时的显存页表 TLB miss、KV 加载重叠，以及 DP 组里长短前缀互相等待的尾延迟。

视线转到 Decode 端，单用户 137.9 tps 折合每 token **7.25 ms**。在 DSpark 投机解码平均每步接受约 3.2 个 token 的工作点下，一整步（主模型验证前向 + 采样与拒绝判定 + 草稿模型生成）的总预算大约只有 **23 ms**。Ascend 950DT 搭配的是 aarch64 主机，单核主频与发射吞吐弱于高端 x86 CPU。一旦输出层的采样、结构化输出掩码或草稿模型留在 Eager 模式，几十个小算子的主机下发与同步开销很容易吃掉几毫秒，直接拉低单用户速度。

最后看并发差距。950DT 稳态每卡约 53.7 条并发请求，比 SM100 的 74.7 条少 28%。除了单卡算力带宽和延迟 SLA 约束，[推理部署 Q&A 的 Engram 部署说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88) 与 [environ.py 的配置定义](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 暴露了一个限制：**DeepInfer 在 Ascend NPU 上至今未实现 Engram 词表的 CPU Offload，所有 Engram 参数只能常驻 NPU HBM**。这批额外常驻权重直接挤压了 Decode 并发和 KV 空间，而这恰恰也是 SGLang 社区目前已经起跑准备率先补齐的方向。

## 二、开源边界与 SGLang 上游全景：哪些已合入，哪些在途，哪些真空白

图 3 标出了 DeepInfer 在 Ascend 950DT（Python 3.12 + torch-npu 2.13 + CANN 9.3）上的四层结构与开源边界。

[![DeepInfer Ascend 950DT 四层架构全景与开源边界](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)

*图 3　DeepInfer 950DT 四层结构与开源边界。虚线框为 DeepSeek 内部未开源的线上集群层，实线框为仓库内可直接核对源码的单实例与超节点引擎。*

DeepInfer 开源的是离线/单实例推理引擎本体（Apache-2.0）。底层算子与通信库由 [build_vendor.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L13-L17) 和 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L18-L25) 拉起，Ascend 平台编译安装 `DeepSelect`、`FlashMLA`、`DeepEP-Ascend`、`DeepGEMM-Ascend`，以及开启 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路开关的 `cann_shmem`；框架层在 `tilelang_ops/asc/` 下维护了 34 个 950DT TileLang 算子，并配套 1GB 大页 KV、UDMA 专家重排、`pinned_mem_register:True` 映射和三图共享内存池捕获。未开源的 3FS 存储、E/P/D 线上编排与集群级 DP 负载均衡，SGLang 社区本身已有成熟的在线 Serving、RadixAttention、PD 分离与 Mooncake/HiCache 体系。

直接把 `sgl-project/sglang@c92a64a1` 和 `sgl-project/sgl-kernel-npu@2308203e` 拉下来，逐项核对最新主线和待合入 PR 后，11 个点的真实位置立刻分化成四类：

| SGLang 上游现状 | 对应项目与关键提交 / PR | 后续策略 |
| :--- | :--- | :--- |
| 全仓纯空白，尚无在途 PR | NPU HBM 1GB 独占大页 KV Cache（`ACL_MEM_MALLOC_HUGE1G_ONLY`）、EPLB 传输层 ACLSHMEM + UDMA 单边异步 GET | 零冲突直接开干，优先补齐 |
| 主线已有 GPU / 通用骨架，950DT 未打通或被门禁挡住 | MegaMoE 零拷贝 `mHC / Gate → sym_buffer` 契约、YOCO Decoder 与 Encoder SWA 有界重放、DSpark 变长验证解禁 PD 分离、`DynamicChunkSizer` 从 PP 扩到 DP 组 | 复用主线框架，补 NPU 适配并解开平台门禁 |
| 已有密集在途 PR 推进，但留有缺口 | DSpark accept 与采样入图（`#53224`、`#53002`、`#53709`、`#53778`、`#53401`）、TileLang-Ascend arch35 算子链（`sgl-kernel-npu #1134`）、Ascend Engram Host UVA 卸载（`sgl-kernel-npu #1138`、`sglang #52582`） | 先协同推合在途 PR，再补最后一段缺口 |
| 主线已基本齐平，仅剩局部收尾 | NPU 进程级绑核（`#53731` 已合入）、HiCache Host 侧 `aclrtHostRegister(MAPPED)` 与 hugetlb（`#50676` 已合入）、NPU 批不变算子库（`npu_batch_invariant_ops.py` 已在主线，`#50295` / `#54335` 补测试与边界） | 只做 2–3 天轻量加固，不重造轮子 |

下面沿 **Decode 关键路径 → Prefill 关键路径 → 通信、主机与工具链** 三条物理主线，把每一处源码差异和在途 PR 的边界拆透，最后给出校准后的 10 项优先级总表。

## 三、Decode 23 ms 步长里的三道隐形税

按照图 1 的线上工作点，950DT 单卡 Decode 挂着约 54 条请求；开上 DSpark（`nextn=5`，每条请求送进主模型最多 6 个位置）时，主模型一轮大约消化 200–324 行输入，整步耗时紧卡在 23 ms 左右。沿着这一步穿过专家层、输出采样层和下轮调度，SGLang 最新主线与 DeepInfer 的真实差距落在三个具体位置。

### 3.1 MegaMoE 零拷贝契约：GPU 侧已有 `#46163 / #46056`，950DT 仍在付 0.89 ms 整理费

在本站此前的 [八卡 Ascend 950DT MegaMoE 实测](deepseek-v41-flash-megamoe-decode.md) 中，只把主模型 Decode 的专家后端从分段 MC2 换成 CANN `arch35` 的 MegaMoE（PR #50691），满载（C304，单卡 38 请求 / 190 行）下整批输出吞吐涨了 **6.02%**。但把设备时间线拉到上游算子结束位置后，40 层专家本体省了 **2.65 ms**，进入 MegaMoE 前的输入整理却多花了 **0.89 ms**；并发降到每卡 1 条请求时，这笔固定整理费甚至让 MegaMoE 反比分段 MC2 更慢。

查最新主线 [`hardware_backend/npu/moe/mega_moe.py` L292-L313](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L292-L313) 可以确认，这笔开销至今仍在：每次调 `mega_moe(...)` 之前，都必须经过 `_prepare_inputs()` 对 `x`、`topk_ids`、`topk_weights` 做补齐、连续化与掩码整理；而 [`models/deepseek_v4_mhc.py` L787-L873](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_mhc.py#L787-L873) 中的 `mega_mhc` 路径目前只覆盖 AMD HIP（`flydsl_mega_mhc`）。GPU 侧虽然已经通过主线 `#46163`（Decode/Verify 的 MegaGate 直写）和待合入 PR [`#46056`](https://github.com/sgl-project/sglang/pull/46056)（把大 batch eager prefill 的 mHC 输出直接写进 MegaMoE `sym_buffer`）在推进零拷贝，Ascend 950 侧目前只刚合入 [`#53057`](https://github.com/sgl-project/sglang/pull/53057)（CANN V2 `MhcPreSinkhorn` pre-mix 融合）和 [`#49341`](https://github.com/sgl-project/sglang/pull/49341)（A2A 共享专家融合），待合入的还有 [`#48923`](https://github.com/sgl-project/sglang/pull/48923)（draft，A5 MXFP 专家接 MegaMoE）与 [`#53385`](https://github.com/sgl-project/sglang/pull/53385)（950 原生 MXFP8 SwiGLU/RMSNorm 融合），**但尚未把 mHC 和 Gate 的输出直接落进 `sym_buffer`**。

[![SGLang 现行 MegaMoE 输入整理路径与 DeepInfer 零拷贝契约对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)

*图 4　SGLang 950DT 现行 MegaMoE 仍需经过 `_prepare_inputs()` 整理；DeepInfer 把 `sym_buffer` 指针直接下沉到上游 `mega_mhc` 和 `bf16_mega_gate`，原地写完直接算。*

DeepInfer 之所以敢在 [推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L283-L285) 声称超节点域内无论 EP 规模或 batch 大小 MegaMoE 都快于非融合路径，靠的就是这套锁死地址的指针契约：

1. 在 [hc.py 的 `_mega_mhc()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220-L291) 中，单次 `deep_gemm.mega_mhc` 融合了前层 residual post、本层 pre mix、RMSNorm 和 MXFP8 量化，并且一核双出。一份 BF16 结果 `y_bf16` 留给路由器门控，另一份 FP8 激活与 scale `(y_fp8, y_routed_sf)` 直接指向 [mlp.py 的 `fused_norm_cast_kwargs()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L280-L307) 提供的 `sym_buffer.x[:num_tokens]` 和 `sym_buffer.x_sf[:num_tokens]`。
2. 随后 [mlp.py 的 `mega_moe_forward()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L528-L561) 调用 `deep_gemm.bf16_mega_gate`，把 `out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens])` 原地写进同一块对称缓冲，同时把 `mask=input_metadata.valid_token_mask` 传进核内屏蔽图填充行，在同一核内完成逻辑到物理专家映射与 EPLB 逻辑计数。
3. 发起 `fp8_fp4_mega_moe`（950DT Decode 自动传入 `low_latency=True`）前，直接断言指针一致，彻底省去 `_prepare_inputs()`：

```python
# deepinfer/model_executor/models/v4_modules/mlp.py L537-L560 (节选)
self.gate_forward(
    hidden_states_bf16,
    input_metadata,
    out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens]),
)
if self.use_fp8_act:
    assert hidden_states[0].data_ptr() == sym_buffer.x.data_ptr()
    assert hidden_states[1].data_ptr() == sym_buffer.x_sf.data_ptr()
self.mega_moe_func(
    out, self._weight_and_sf(self.gate_up_proj_weight),
    self._weight_and_sf(self.down_proj_weight), sym_buffer,
    **self.shared_weights_kwargs,
    **({"low_latency": True} if PLATFORM.is_npu and not input_metadata.is_prompt else {}),
    cumulative_local_expert_recv_stats=self._eplb_layer().expert_count,
)
```

注意力侧的融合也是同样逻辑。[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L49-L117) 接入 `FlashMLA` 的 `fused_norm_rope_attn_rope_cast` 直接吐出 per-32 量化的 `(fp8, sf)`；[attn.py 的 `_wv_and_o_proj()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L219-L240) 用 `deep_gemm.fp8_einsum` 直出 FP8 喂给 `out_proj`；在 950DT 32 AI Core 的 V4.1-Flash 特定维度下，[v41f_projections.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L29-L154) 进一步融合 `v41f_qkv_lora` 与 `v41f_wv_o_proj`，Top-K 选块走原生 `deep_select.interface.topk`。

对 SGLang 950DT 而言，最务实的落地顺序是：把 GPU 侧 `#46163 / #46056` 的 `sym_buffer` 零拷贝契约平移到 Ascend 950（配合 `#48923` 与 `#53385`），先拿回实测那 **0.89 ms/步** 的整理费并消除低并发倒挂，再接入 `fused_norm_rope_attn_rope_cast` 与 `fp8_einsum` 直出 FP8。移植时务必注意一个 950DT 排布差异：**Ascend 上 UE8M0 scale 按 `torch.int16` 打包每 2 个 scale，而 CUDA 按 `torch.int32` 打包每 4 个 scale**（见 [platform.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L158) 与 [hc.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L259-L260)）。

### 3.2 采样、校验与草稿全入图：SGLang 已有 5 个在途 PR，真正缺口在 top-k/top-p 与 SO 掩码

核对 SGLang 最新主线 [`speculative/dspark_components/dspark_worker_v2.py` L498-L563](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L498-L563) 会发现，SGLang 在图捕获后半段并不是空白，而是卡在两道具体限制上：

1. 主线已经允许 NPU 开启 `DsparkVerifyEpilogue`（折叠 **greedy accept**），但 L550-L555 创建非贪心采样入图对象 `DsparkSamplingAcceptGraph` 时，硬编码了 `and is_cuda()`，把 Ascend NPU 直接拦在外面。
2. 即便在 CUDA 上，[`dspark_sampling_accept_graph.py` L24-L25](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_sampling_accept_graph.py#L24-L25) 也只处理“全采样且**不含 top-k / top-p、logit 修正或 grammar 结构化输出**”的批次；只要请求带了 top-p、top-k 或 JSON schema 约束，采样和拒绝验证立刻退回 Eager 模式。

社区已经针对 NPU 后半段开了多条密集 PR：[`#53224`](https://github.com/sgl-project/sglang/pull/53224) 正在把 DSpark accept 折叠进 NPU graph，[`#53002`](https://github.com/sgl-project/sglang/pull/53002) 把 verify 阶段的 `top_p_renorm_prob` 与 `top_k_renorm_prob` 融合成单核（原双排序在 910B `[216, 248320]` 上耗时达 25.8 ms），[`#53709`](https://github.com/sgl-project/sglang/pull/53709) 在 950 静态 verify replay 中砍掉无用的 CPU 长度同步拷贝，[`#53778`](https://github.com/sgl-project/sglang/pull/53778) 为 950 补上在线 MXFP8 草稿主干、LM-head 共享与 DFlash norm/SwiGLU 融合，[`#53401`](https://github.com/sgl-project/sglang/pull/53401) 给 `NPUCudaGraphBackend` 加 2-slot 乒乓异步更新，`sgl-kernel-npu` [`#1122`](https://github.com/sgl-project/sgl-kernel-npu/pull/1122) 则消除按 batch 重复编译采样核的开销。

对照 DeepInfer 的完整图化方案（图 5），推合上述 PR 之后，SGLang 还缺最后一块拼图：**把带 top-p/top-k 过滤、结构化输出 bitmask 和拒绝采样的完整 `TargetSampling` 流程，与主模型、DFlash 草稿收进同一个 `graph_memory_pool`**。

[![Decode 全链路三图共享内存池捕获与 ZOS 异步重叠时间线](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)

*图 5　DeepInfer 让主模型、TargetSampling 与 DFlash 三套设备图共用一个 `graph_memory_pool` 顺序回放，并在图内直接读取 pinned CPU 上的结构化输出掩码。*

DeepInfer 这一套能跑通全采样 + SO 约束，靠三个具体手法：第一，[cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L140-L142)、[target_sampling_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L36-L106) 和 [dflash_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L75) 同流顺序回放并共享显存池，词表级 `logits` 不重复占 HBM；第二，回放前用单个 TileLang 核 [asc/prepare_verification_input.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17-L111) 一次写入全部行级参数与 padding，图内的 [asc/structure_output.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17-L78) 则通过 [MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50) 直接跨总线读取 pinned CPU 上的 xgrammar bitmask；第三，[target_sampling_cuda_graph_runner.py L102-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L102-L105) 特意把 `self.replay_done.record()` 放在**图外**触发，避免等待静态图内节点导致 CPU 过早复写下一轮 bitmask。同时要注意 950DT 两处平台约束：ACLGraph 不支持 `keep_graph=True`（[cuda_graph_runner.py L125-L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L125-L126)），且图内节点插桩计时器 [graph_timer_asc.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/graph_timer/graph_timer_asc.cpp#L7-L19) 在 NPU 上尚未实现。

### 3.3 变长置信度投机验证：SGLang 已有 `compact` 规划器，卡在 PD `STATIC` 门禁与在线斜率校准

翻开 SGLang 主线 [`speculative/dspark_components/dspark_planner.py` L226-L520](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L226-L520)，SGLang 其实已经实现了 `compact` 变长验证规划器、Overlap 预计算预算以及设备端 `RaggedVerifyLayout.from_verify_lens_device`（数学原理见本站 [DSpark 自适应 Verify 拆解](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md)）。但核对 [`arg_groups/deepseek_v4_hook.py` L411-L425](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L411-L425) 会看到一条硬门禁：**PD 分离模式下的 DeepSeek-V4.1 DSpark 目前强行要求 `RaggedVerifyMode.STATIC`（定长验证）**，直接把变长验证挡在了线上 PD 之外。

从 DeepInfer 公开的 Open-PerfectBlend 实测（[inference_deployment_qa.md L309-L316](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L309-L316)）看，定长改可控变长在高并发上的收益很扎实：

| 单卡并发（seqs/rank） | 定长-5 平均验证长 | 变长平均验证长 | 定长-5 接受长 | 变长接受长 | 变长相对定长-5 吞吐收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5.00 | 4.44 | 3.32 | 3.24 | -1.5% |
| 32 | 5.00 | 3.65 | 3.25 | 3.17 | +1.6% |
| 48 | 5.00 | 3.94 | 3.30 | 3.26 | +3.6% |
| 60 | 5.00 | 3.58 | 3.30 | 3.21 | **+5.4%** |
| 72 | 5.00 | 3.24 | 3.29 | 3.12 | **+6.7%** |
| 96 | 5.00 | 3.24 | 3.30 | 3.15 | **+11.0%** |

在 950DT 线上稳态并发（~54）已经开始进入 +4%–5% 正收益区，96 并发可达 +11.0%。除了解开 PD 的 `STATIC` 门禁，DeepInfer 在 [mtp_varlen.hpp L172-L334](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L334) 与 [asc/schedule_mtp_varlen.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L160) 里还有三处值得吸纳进 `dspark_planner.py` 的细节：

- 用 `schedule_cnt / process_cnt` 精确解耦 ZOS 两步时序差：CPU 只拿已回传的 **第 `N-2` 步置信度**决定全组统一总图档 `total_q`，各请求具体验几行推迟到 NPU 单核读显存里最新的 **第 `N-1` 步置信度**现场切分，并经 mapped pinned memory 回写 `seqlens_q_cpu`。
- 用双堆动态中位数（`ForwardRuntimeEstimator`）在线跟踪上下文长度变化对每档图耗时的斜率残差 `(forward_ms - baseline_ms) / graph_size`，避免离线标定的 SPS 表在长上下文漂移后失准。
- DP 组内选图支持 `simple`（上中位数并钳位到最大请求数）和 `complex`（在候选区间 `[min_q, max_q]` 上对预期产出做 `AllReduce SUM`、对耗时做 `AllReduce MAX` 选全局吞吐最大档）。

## 四、缓解 1.24:1 的 Prefill 压力：解锁已有 YOCO 骨架、扩 DP 动态 Chunk 与 1GB HBM 大页

沿着平均 98.44K（其中 2.76K 非命中）的请求走完 Prefill，核对 SGLang `c92a64a1` 后发现的认知偏差最大：**YOCO 截断和二次动态 Chunk 在主线里都已经有了骨架，真正空白的反而是最容易落地的 1GB HBM 大页**。

### 4.1 YOCO SWA 有界重放：SGLang 主线已有骨架，但把 Ascend 950 拦在门禁外

DeepSeek-V4.1-Flash 采用 YOCO（You Only Cache Once）因果编码器-解码器架构：前半部分编码器产出全局块 KV，后半部分 20 层解码器的全局块 KV 直接由编码器末层隐藏态投影得到，每层只需维护 128-token 的 SWA 局部状态。如果精确还原 20 层解码器的 SWA，感受野逐层叠加要倒推重算 **2,560 个 token**；而开启有界重放（`compact` 模式，只保留末尾 140 token 进入后半部分解码器并将窗口截断在重放段内），总 Prefill 计算量就能砍掉将近一半（见 [推理部署 Q&A L235-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L235-L246) 与 [yoco.py L112-L144](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144)）。

[![YOCO SWA 有界重放与 ZOS 变长投机验证双机制示意](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)

*图 6　上：YOCO 边界 `compact` 截断只保留末尾 140 token 进入解码器层；下：ZOS 下变长投机验证的 CPU / NPU 时序解耦。*

很多人以为 SGLang 还没有 YOCO 有界重放，但直接查 `sglang@c92a64a1` 会看到一个截然不同的事实：

- SGLang 主线**已经实现了** Decoder SWA 有界重放核心模块 [`models/deepseek_v4_replay_tail.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_replay_tail.py#L1-L10) 与 Encoder SWA 有界重放逻辑，而且在途 PR [`#54431`](https://github.com/sgl-project/sglang/pull/54431) 已经开始对齐 DeepInfer 的 `StateBlock` 思路，在 Decoder bounded replay 开启时让 HiCache 只备份前 20 层编码器 SWA，省掉一半 Host SWA 缓存空间；[`#43009`](https://github.com/sgl-project/sglang/pull/43009) 与 [`#51749`](https://github.com/sgl-project/sglang/pull/51749) 也在补 SWA 被逐出后的重算和 PD-prefill CP 联用。
- **但 Ascend 950 目前被两处平台门禁卡住了**。在 [`arg_groups/deepseek_v4_hook.py` L469-L482](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L469-L482)，`enable_decoder_swa_bounded_replay` 自动开启条件写成 `get_platform().is_cuda or get_platform().is_hip`，Ascend NPU 默认关闭；而在同文件 [L335-L343](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L335-L343)，`enable_encoder_swa_bounded_replay` 直接对 CUDA 和 gfx950 以外的硬件抛 `ValueError` 拒绝启动。

因此 **950DT 在 SGLang 上不需要从零重写 YOCO 截断**，只需适配 NPU 注意力与图捕获路径（配合 [`#46920`](https://github.com/sgl-project/sglang/pull/46920) 与 [`#54431`](https://github.com/sgl-project/sglang/pull/54431)），解开这两道平台门禁，再借鉴 DeepInfer [cache_engine.py L160-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L160-L246) 的 `StateBlock` 低高地址分区布局即可：

```text
低地址 ───────────────────────────────────────────────── 高地址
[ stored region: 前 20 层编码器 SWA ] [ dropped region: 解码器 SWA | 压缩边界累加器 ]
|<─────── state_size_to_disk ──────>|
```

DeepInfer 里每条请求 `state_size_to_disk = 20 × 134 × 528 B = 1,415,040 B`（约 1.35 MB），P→D 搬整块、落盘只需按长度截断头部；每层多留的 6 个环形缓冲槽（`134 = 128 + 6`）刚好吸收投机解码跨越 128 边界时最多 5 个 token 的越界。因为 SGLang 主线骨架已经齐备，950DT 解锁 YOCO SWA 重放的剩余工作量远低于从零实现，优先级应直接提上 **P0**。

### 4.2 二次代价动态 Chunk：主线已有 PP 版 `DynamicChunkSizer`，只需扩到 DP 组

常规 Chunked Prefill 固定一个 token 上限（如 16K 或 32K），在长短前缀混跑的 DP 组里，算同样 4K 新 token，带着 100K 前缀的卡会明显慢于带着 4K 前缀的卡（见本站 [Prefill chunk 选型分析](deepseek-v4-prefill-chunk-size-selection.md)）。

核对 SGLang 主线发现，[`managers/scheduler_components/dynamic_chunk_sizer.py` L38-L90](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py#L38-L90) 与 [`managers/scheduler.py` L4805-L4810](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler.py#L4805-L4810) **已经内置了基于二次延迟拟合模型的 `DynamicChunkSizer`**，但它的适用范围目前仅限于 **PP（Pipeline Parallel）流水线均衡**。借鉴 DeepInfer [Prefill 负载均衡设计](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L135-L144) 的做法，复用 SGLang 现有的二次拟合器，把时间预算 `compute_quota_limit` 反解最大 `q` 扩展到 **DP 组内并做一次 `AllReduce MIN` 对齐**，再配合 [worker.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L89-L197) 的 P 末块到 D 首步设备端直连，改动量不到一周。

### 4.3 NPU HBM 1GB 独占大页 KV Cache：SGLang 全仓纯空白的 P0 快赢项

全仓检索 `sglang@c92a64a1` 和所有 open/merged PR 可以确认一个非常干净的边界：SGLang 通过 `#50676` 和 [`mem_cache/pool_host/npu_host_memory.py` L14-L73](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/mem_cache/pool_host/npu_host_memory.py#L14-L73) 已经支持把 `2MB / 1GB hugetlb` 用于 **Host 侧 HiCache 内存池**，但 **NPU 设备 HBM 上的 KV Cache 池仍然默认走 `torch.empty`（`NPUCachingAllocator`），全仓没有任何 `ACL_MEM_MALLOC_HUGE1G_ONLY` 或 `aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G)` 调用，也没有任何在途 PR**。

在接近 100K 的长上下文稀疏 MLA 访问下，64 GB HBM KV 池按 2MB 页切分需要 **32,768 条**页表项，随机跳读历史块时极易反复触发 TLB miss；换成 **1GB 独占大页**后，整个 64 GB 池只需要 **64 条**页表项，单条 TLB 覆盖面放大 512 倍。DeepInfer 的实现只有不到百行：

1. [asc_utils.cpp 的 `alloc_tensor()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L83-L103) 对 `is_kvcache=true` 按 1 GiB 向上对齐并传入 `ACL_MEM_MALLOC_HUGE1G_ONLY`：

```cpp
// deepinfer/csrc/asc_utils.cpp L88-L93
const aclrtMemMallocPolicy policy =
    is_kvcache ? ACL_MEM_MALLOC_HUGE1G_ONLY : ACL_MEM_MALLOC_HUGE_FIRST;
const size_t request =
    round_up_page_size(size, is_kvcache ? kHuge1GPageSize : kRequestAlignUnit);
const aclError ret = aclrtMalloc(&ptr, request, policy);
```

2. [platform.py 的 `get_free_1g_bytes()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L176-L238) 用 `ctypes` 调 `libascendcl.so` 的 `aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G=10)` 探测每张卡的真实 1G 剩余池。
3. [base.py L261-L289](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/base.py#L261-L289) 先对全组预算 `all_reduce(SUM)` 取均值并按 1 GiB 向下取整，再对各 rank 1G 可用块数做 `all_reduce(MIN)`，防止单卡碎片引发 OOM。

在 `sgl-kernel-npu` 暴露一个 `alloc_huge1g_tensor` 并在 SGLang NPU `TokenToKVPool` 初始化时接入这套 `MIN` 对齐，1–2 天即可在 64K–128K 长上下文上跑出干净对照，且与任何现有 PR 零冲突。

## 五、超节点通信、aarch64 主机与算子工具链

### 5.1 动态 EPLB 搬运换底：SGLang 仍在走 `batch_isend_irecv`，UDMA GET 是另一处纯空白

核对 SGLang 最新主线 [`hardware_backend/npu/eplb.py` L425-L429](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/eplb.py#L425-L429)，NPU 动态 EPLB 搬运专家权重至今仍然走 `torch.distributed.batch_isend_irecv`（HCCL 双边 P2P）。本站此前在 [Ascend PD 分离动态 EPLB 选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md) 中记录过实测代价：早期 950DT trace 里一次更新导致 `VERIFY → DRAFT` 宿主间隔被拉到 **1,687.56 ms**（正常中位数 20.74 ms），其中 **480 次 HCCL 批量收发并集占了 1,557.84 ms**。

社区在 EPLB 上已经铺了两条线：控制面有 [`#53290`](https://github.com/sgl-project/sglang/pull/53290)（NPU 动态间隔调优，已实测自动切 `D128` 提升 +29.4%）和 [`#50975`](https://github.com/sgl-project/sglang/pull/50975)（已合入的 NPU LPLB），异步调度框架有 [`#45282`](https://github.com/sgl-project/sglang/pull/45282)（非阻塞专家重排，基于后台 migrator 与 Mooncake），`sgl-kernel-npu` [`#1009`](https://github.com/sgl-project/sgl-kernel-npu/pull/1009) 在 DCP 场景开始引入 SHMEM 核。**但在 EPLB 权重搬运传输层，SGLang 与 `sgl-kernel-npu` 目前都没有 UDMA 单边异步 GET 的 PR**。

[![EPLB 专家权重搬运：常规 HCCL 批量 P2P 对比 950DT ACLSHMEM UDMA 单边异步 GET](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)

*图 7　常规 HCCL 批量 P2P 依赖双边握手排队；DeepInfer 用紧凑 SoA 描述符表驱动单个 AscendC 核发起多 QP 单边 UDMA GET，并在独立 `_remote_stream` 上重叠。*

DeepInfer 在 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L224)、[udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18-L56) 和 [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L94-L220) 里给出了一套约 500 行、高度自包含的 950DT 传输实现：单机 ≤8 卡开 **4 个 direct MESH QP** 分摊到 `NET_LAYER_0/1`，跨机超节点 >8 卡切 **1 个 CLOS QP** 按 peer 并行；Host 侧把待搬槽位按 `src_rank` 分组并按字节降序打包进连续 SoA 描述符表；设备侧单核按 `block = peer_index * qp_count + qp_idx` 独占一条 QP，先扣除本机 `local_heap` 基址再加对端注册地址 `remote_heap` 发起单边 `aclshmemi_udma_read`：

```cpp
// deepinfer/csrc/eplb/asc/udma_copy.asc L42-L55 (节选)
auto udma_info = aclshmemi_udma_qp_info_fetch();
auto remote_mem = aclshmemi_udma_get_mem_info(udma_info, peer, qp_idx);
const uint64_t local_heap = reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base);
const uint64_t remote_heap = remote_mem->addr;

for (uint32_t copy_index = start + qp_idx; copy_index < end; copy_index += slice_count) {
    const uint64_t row_bytes = size_table[copy_index];
    const uint64_t offset = static_cast<uint64_t>(src_table[copy_index]) - local_heap;
    __gm__ uint8_t *dst = reinterpret_cast<__gm__ uint8_t *>(dst_table[copy_index]);
    __gm__ uint8_t *src = reinterpret_cast<__gm__ uint8_t *>(remote_heap + offset);
    aclshmemi_udma_read<uint8_t, ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>(dst, src, peer, qp_idx, row_bytes);
}
aclshmemx_udma_qp_quiet(peer, qp_idx);
```

Python 侧 [NpuUdmaShuffleOps.remote_read()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L191-L220) 把远端 GET 放到独立 `_remote_stream` 与本卡本地拷贝、下层规划并行重叠。把这套后端嵌进 SGLang `hardware_backend/npu/eplb.py`，与 `#53290`（控制面）和 `#45282`（非阻塞框架）正交叠加，就能把“少搬”和“快搬”一起落地。前置依赖是按 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L23-L25) 编译带 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`，并保证待重排专家权重连续存储且 2MB 镜像对齐。

### 5.2 aarch64 主机细节：承接已合入的 `#53731` 与 `npu_host_memory.py` 做轻量加固

对照 SGLang 最新主线，主机侧两块地基其实已经铺好了：2026-11-28 刚合入的 [`#53731`](https://github.com/sgl-project/sglang/pull/53731) 实现了基于 `npu-smi info -t topo` 的进程级 P-core 绑核（`SGLANG_NPU_AFFINITY_PCORES_PER_PROC`）；[`mem_cache/pool_host/npu_host_memory.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/mem_cache/pool_host/npu_host_memory.py#L14-L62) 与 [`ple.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/ple.py#L82) 也已经通过 `aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)` 把 Host 内存映射进了设备 VA 空间。

因此 SGLang 不需要重造绑核和注册框架，只需从 DeepInfer 补齐三处 950DT 专属加固（约 2–3 天）：在导入 `torch_npu` 前强制为 `PYTORCH_NPU_ALLOC_CONF` 加上 `pinned_mem_register:True` 并断言拦截冲突项 `pin_memory_expandable_segments:True`（[platform.py L107-L116](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L107-L116)），同时把 `aclrtHostRegisterV2` 从 HiCache 复用推广到采样/SO bitmask 控制面；在 950DT 拓扑解析上参考 [deep_cluster/hardware/ascend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/hardware/ascend.py#L65-L176) 补 `/sys/class/ubcore/udma*` 直读与 `MPOL_BIND` 内存策略；多进程显存共享补全 [asc_utils.cpp L32-L72](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L32-L72) 的 2MB 对齐校验与 `DISABLE_PID_VALIDATION` / `ENABLE_PEER_ACCESS` 标志，避开 `507899` 报错。

### 5.3 TileLang-Ascend 算子链与 NPU 批不变性：社区均已落地或开局

算子开发路线上，`sgl-kernel-npu` 正在与 DeepInfer 汇合。2026-11-30 提交的 [`sgl-kernel-npu #1134`](https://github.com/sgl-project/sgl-kernel-npu/pull/1134) 已经正式引入 **TileLang-Ascend arch35 后端**优化 Hyper-Connection、QSA 和 RMSNorm，[`#1032`](https://github.com/sgl-project/sgl-kernel-npu/pull/1032) 在搭建 A5 TileLang CI runner，[`#1094–#1107`](https://github.com/sgl-project/sgl-kernel-npu/pull/1107) 则在密集补齐 Ascend 950 C8 CopySFA、Quant Lightning Indexer 和稀疏 KV offload 核。沿着 `#1134` 顺势引入 DeepInfer [asc/kv_quant.py L34-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L34-L105) 这类免除法 8 项寄存器 LUT 量化技巧非常自然，但必须吸取 [examples/README.md L28](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L28) 的教训：**Ascend 首次运行编译 TileLang 算子可能耗时超过 20 分钟**，线上必须把 AOT 产物或持久化 JIT 缓存打进容器镜像。

批不变推理方面，SGLang 主线其实已经走得很前：[`hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L1-L114) 已经集成 `sgl_kernel_npu.operators.batch_invariant` 的 `mm`、`matmul`、`reduce_mean`、`log_softmax`、`rms_norm` 与带图更新 handler 的 `fused_infer_attention_score_batch_invariant`，在途 PR [`#50295`](https://github.com/sgl-project/sglang/pull/50295) 和 [`#54335`](https://github.com/sgl-project/sglang/pull/54335) 正在补 RL 端到端测试和 V4 decoder tail 确定性路径（原理见本站 [换个 batch 为什么答案会变](same-prompt-different-batch-numerics.md)）。只需参照 DeepInfer [asc/fused_sample.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L22-L178) 补齐固定词表分块归约与无状态确定性采样收尾即可，且要记住开启后会牺牲部分激进融合核（如 DeepInfer 关闭 `v41f_*`）。

## 六、校准后的移植优先级总表、SGLang 抢跑线与不要照搬的部分

扣除 `sglang@c92a64a1` 已合入代码与全部在途 PR 之后，10 个移植点的真实剩余工作量与优先级发生了明显重排（尤其是 YOCO SWA 解锁升入 P0，主机绑核与批不变性降为轻量收尾）。

[![结合 SGLang 最新代码与待合入 PR 的 DeepInfer 950DT 移植矩阵](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)

*图 8　扣除 SGLang 主线已合入与在途 PR 覆盖部分后，10 项移植点与 Engram Host Offload 抢跑线的四象限分布。*

| 排名 | 梯队 | 移植点 | SGLang `c92a64a1` 与待合入 PR 现状 | 950DT 真实剩余工作量与净收益依据 |
| :---: | :---: | :--- | :--- | :--- |
| 1 | P0 | NPU HBM 1GB 独占大页 KV + 全 rank `MIN` 对齐 | **全仓空白、无在途 PR**（`#50676` 仅覆盖 Host HiCache 池） | 极低（1–2 天）；64 GB 池页表项 32,768 → 64，直击 100K 长上下文 TLB miss |
| 2 | P0 | MegaMoE 零拷贝契约 + 950 融合大核 | 主线已合 `#53057 / #49341`；GPU 有 `#46163 / #46056 [open]`；950 侧有 `#48923 / #53385 [open]`，但 `mega_moe.py` 仍走 `_prepare_inputs()` | 中（1–3 周，分步做）；直接回收实测 **0.89 ms/步** 整理费并消除注意力 BF16 往返 |
| 3 | P0 | 950DT 解锁 YOCO Decoder & Encoder SWA 有界重放 | 主线**已有** `deepseek_v4_replay_tail.py`，但 `deepseek_v4_hook.py` 拦截了 NPU；`#54431 / #43009 / #51749 / #46920 [open]` 在途 | 中（1–2 周，复用骨架）；DeepSeek 实测总 Prefill 算力省近半，直接缓解 1.24:1 失衡 |
| 4 | P0/P1 | EPLB 搬运换底：ACLSHMEM + UDMA 单边异步 GET | `npu/eplb.py` 仍走 `batch_isend_irecv`，**无 UDMA PR**；控制面有 `#53290 / #45282 [open]`，LPLB 已合 `#50975` | 中（1–2 周）；直击实测耗时 **1,557.84 ms** 的 480 次 HCCL P2P，稳住 `moe_lb` 1.05–1.09 |
| 5 | P1 | TargetSampling + SO Bitmask + DFlash 全入共享池 ACLGraph | `DsparkSamplingAcceptGraph` 硬编码 `is_cuda()` 且不接 top-k/top-p/SO；已有 `#53224 / #53002 / #53709 / #53778 / #53401 [open]` | 中（推合 PR + 1–2 周补齐采样入图）；压掉 23 ms 步长里 aarch64 的后半段发射与掩码拷贝气泡 |
| 6 | P1 | aarch64 主机加固（`pinned_mem_register`、`ubcore`、`ACL IPC`） | 已合 `#53731`（`npu-smi` 绑核），HiCache 已有 `aclrtHostRegister(MAPPED)` | 极低（2–3 天）；补 `pinned_mem_register:True` 校验、`MPOL_BIND` 与 IPC 2MB 对齐 |
| 7 | P1 | `DynamicChunkSizer` 从 PP 扩到 DP 组 + Prefill 末块直连 | 主线已有面向 PP 的二次模型 `DynamicChunkSizer`，缺 DP 组 `AllReduce MIN` | 低（3–5 天）；缓解混合前缀长度下 DP 组快卡等慢卡的同步尾延迟 |
| 8 | P2 | 解禁 PD 变长投机校验 + 在线斜率与 ZOS 设备重算 | 主线已有 `dspark_planner.py` `compact` 骨架，但 `deepseek_v4_hook.py` L412 锁死 PD 为 `STATIC` | 中（1–2 周）；DeepSeek Open-PerfectBlend 实测并发 60 **+5.4%**、96 **+11.0%** |
| 9 | P2 | TileLang-Ascend 950 算子链 + 寄存器 LUT 量化 | **`sgl-kernel-npu #1134 [open]`** 与 `#1032` 已开局引入 TileLang-Ascend arch35 | 中（含 AOT/JIT 缓存）；降低非 GEMM 维护成本，必须提前防 20+ 分钟首次冷编译 |
| 10 | P2 | 950DT 批不变与确定性采样收尾 | 主线**已有** `npu_batch_invariant_ops.py`，`#50295 / #54335 [open]` 补测试与边界 | 极低（2–3 天）；仅补采样侧固定分块归约与无状态确定性 PRNG 对齐 |

### 已经起跑的反超线：950DT Engram Host UVA Offload

回到开头 53.7 对 74.7 的并发差距。DeepInfer 在 [environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 把 Ascend 写死为全驻 HBM（`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=True`），尚未支持 NPU 侧 CPU Offload。

检查 SGLang 主线 [`layers/engram.py` L738-L782](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/layers/engram.py#L738-L782) 可以看到，当前 `_HostTable` 确实也还停在 `cudaHostRegister`（CUDA 专用）；**但 SGLang 社区已经在 Ascend 950 上抢先起跑了**。2026-12-01 开启的 [`sgl-kernel-npu #1138`](https://github.com/sgl-project/sgl-kernel-npu/pull/1138) 新增了 `mapped_engram_gather`，支持直接通过 `int64` mapped-host 基址查表且同时覆盖 `E4M3FN` 和 `INT8` 载荷加 packed E8M0 scale；配套的 [`sglang #52582`](https://github.com/sgl-project/sglang/pull/52582)（draft）则在新增 `hardware_backend/npu/dsv4/engram_host_uva.py`，外加 [`#53837`](https://github.com/sgl-project/sglang/pull/53837)（950 融合 Engram gate）和 [`#53702`](https://github.com/sgl-project/sglang/pull/53702)（消除 E8M0 int64 LeftShift）。只要把 `#1138 + #52582` 推合，并将 `_HostTable` 的 FP8/MXFP4 路径也切到 `aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)`，SGLang 就能比 DeepInfer 更早在 950DT 上释放这批常驻 HBM，直接拔高单卡 Decode 并发上限。

### 两块明确不要从 DeepInfer 照搬的代码

**离线 `LLMEngine` 与 C++ `Scheduler` 外壳不要搬。** DeepInfer 开源版为了离线评测与单实例剥离了在线 API、前缀树缓存与完整 PD 编排；SGLang 的 RadixAttention、Overlap Scheduler、PD 分离、HiCache/Mooncake 和 `#53290` / `#45282` 的动态 EPLB 控制面已经远比它完整。应只把 DeepInfer 的 950DT 能力拆成内存分配器、UDMA 传输后端、零拷贝指针契约和图捕获补丁嵌进 SGLang。

**[patch_imports.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/npu_ops/patch_imports.py#L96-L142) 的 `builtins.__import__` 全局劫持与 `transfer_to_npu` 重定向也不要搬。** 单模型家族引擎用 import hook 把 `torch.cuda` 伪装成 `torch.npu` 能省早期迁移代码，但放进承接数十种模型与多后端的 SGLang 会制造极高的排障成本。所有 950DT 逻辑都应继续走 SGLang 显式的 `hardware_backend/npu`、`AttentionBackend`、`FusedMoE` 和 `EPLB` 分发入口。

按当下 `sglang@c92a64a1` 与在途 PR 的实际进度，最顺手的推进顺序是：第一周先独立合入全仓空白的 `#1 HBM 1GB 大页 KV` 与轻量加固 `#6 Pinned / ubcore / IPC`，同时推动已有在途 PR（`#53224 / #53002 / #53709 / #53778` 与 `sgl-kernel-npu #1138`）合入；第二至三周集中啃下三块真正拉开代差的硬骨头：`#3 解锁 950DT YOCO SWA 重放`（复用主线骨架）、`#2 MegaMoE 零拷贝契约`（平移 `#46056` 到 950 消掉 0.89 ms 整理费）和 `#4 ACLSHMEM UDMA EPLB 传输层`（补齐 `#53290 / #45282` 的传输底座）；随后再把 `#5 SO Bitmask 进共享池 ACLGraph`、`#7 DP 动态 Chunk` 和 `#8 解禁 PD 变长校验` 逐项收口。

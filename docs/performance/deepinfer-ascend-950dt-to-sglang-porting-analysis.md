# DeepInfer 的 Ascend 950DT 源码拆解：哪些优化值得移植进 SGLang，怎么排优先级？

2026 年 12 月 1 日，DeepSeek 公开了一组 DeepSeek-V4.1-Flash 的线上运行数据，对比华为昇腾 **950DT-PC16 UBL128** 与一列标为“某竞品”的加速卡。翻开 DeepInfer 仓库里的 [推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L17)，对照卡直接写明为 **NVIDIA SM100**，两边的闲时单卡小时收入（17.6 美元与 47.5 美元）完全一致。

把表中几组数字并排看，立刻能发现三处反差。950DT 的单卡 Prefill 非命中满载吞吐只有 SM100 的 **33.5%**（26.03K 对 77.74K tok/s），首字时延（TTFT）中位数却只慢了 **72 ms**（277 ms 对 205 ms）；SM100 集群按 **1:1** 配 Prefill 和 Decode 卡，950DT 集群配成了 **1.24:1**；拿单卡 Decode 吞吐除以单用户输出速度，950DT 稳态每卡大约挂着 **53.7 条**请求，比 SM100 的 **74.7 条**少了近三成。就在发布这组数据前三天（2026-11-28），DeepInfer 合并了一轮面向 Ascend 950DT 的系统优化，补齐了 1GB 大页 KV Cache、UDMA 专家权重重排、融合注意力、Mega-MHC 和采样校验全入图。

如果我们已经在 Ascend 950DT 上用 **SGLang** 跑通了 DeepSeek-V4.1-Flash（包括 PR #50691 的 MegaMoE、DSpark 投机解码和 PR #53290 的动态 EPLB），真正需要弄清楚的问题只有一个：对照 DeepInfer 的源码实现，SGLang 在 950DT 上还差哪几块拼图，每一块各自解决什么物理瓶颈，又该按什么顺序往里搬。

全文源码核对固定在 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`（核对日期 2026-12-01）。文中严格区分四类信息：DeepSeek 公开的线上数据与 Q&A 实测表、DeepInfer 源码可直接核实的 950DT 实现、本站此前在 SGLang Ascend 950DT 上采集的真实压测与 trace 数据，以及尚未跨框架实测的机制级收益判断。

## 一、从线上数据反推 950DT 的四个约束

对初次接触超节点命名的读者，先交代一下硬件规格。`950DT-PC16 UBL128` 指单台机器装 16 张 Ascend 950DT，多台机器通过 Unified Bus（灵衢高速总线）组成 128 卡互联域，用来在超节点内部跑大专家并行（Wide-EP64/128）。下面是 2026-12-01 16:00–18:00 观测窗口的公开数据原图。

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

先看 **1.24:1** 这个配比是怎么出来的。950DT 在 Prefill 阶段只能达到 SM100 的 33.48%，但在 Decode 阶段能跑到 41.53%。两数一除：

\[
\frac{41.53\%}{33.48\%} \approx 1.2404
\]

为了让 P 端供得上 D 端的消耗速率，950DT 集群必须多配 24% 的 Prefill 卡。把表底的闲时定价（命中 0.02 元/M、未命中 1 元/M、输出 4 元/M，Prefill 按 80% 负载计）代进去验算，950DT 单张 Prefill 卡每小时处理非命中 token 约 74.97M（收 74.97 元）加命中 token 约 2,602.3M（收 52.05 元），合计约 **127.0 元/卡·时**；单张 Decode 卡每小时产出 26.67M token，收 **106.7 元/卡·时**。按 1.24:1 加权平均正好是 **117.9 元/卡·时**，按 6.7 汇率折算就是表里的 **17.6 美元**（SM100 按同样口径算，P 卡 379.3 元/时、D 卡 256.9 元/时，1:1 平均正好 318.1 元/时即 47.5 美元）。这个结果说明两件事：950DT 的 Prefill 单位卡时创收甚至高于 Decode，所以不能只优化 Decode；但凡能把 950DT 的 Prefill 算力省下来一部分，既降 TTFT，又能直接把 P:D 配比往 1:1 拉回。

再看为什么 Prefill 吞吐差 3 倍，TTFT 中位数却只差 72 ms。线上平均输入长达 98.44K tokens，但靠着保存超过 72 小时的 3FS 持久化缓存，平均输入缓存命中率高达 **97.20%**。单次请求真正需要现场计算的后缀长度平均只有大约 2.76K tokens：

\[
98{,}440 \times (1 - 0.9720) \approx 2{,}756\text{ tokens}
\]

再加上 DeepSeek-V4.1-Flash 的 YOCO 解码器有界重放只算末尾 140 个 token，实际 Prefill 计算量又砍掉近一半。纯计算时间被压缩到百毫秒级后，TTFT 里的非计算项就会凸显出来，比如访问近 100K 历史 KV 时的显存页表 TLB miss、KV 加载重叠，以及 DP 组里长短前缀互相等待的尾延迟。

视线转到 Decode 端，单用户 137.9 tps 折合每 token **7.25 ms**。在 DSpark 投机解码平均每步接受约 3.2 个 token 的工作点下，一整步（主模型验证前向 + 采样与拒绝判定 + 草稿模型生成）的总预算大约只有 **23 ms**。Ascend 950DT 搭配的是 aarch64 主机，单核主频和单线程发射能力弱于高端 x86 CPU。一旦输出层的采样、结构化输出掩码或草稿模型留在 Eager 模式，几十个小算子的主机下发与同步开销很容易吃掉几毫秒，直接拉低单用户速度。

最后看并发差距。950DT 稳态每卡大约 53.7 条并发请求，比 SM100 的 74.7 条少 28%。除了单卡算力带宽和延迟 SLA 约束，[推理部署 Q&A 的 Engram 部署说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88) 与 [environ.py 的配置定义](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 暴露了一个硬件侧限制：**DeepInfer 在 Ascend NPU 上至今未实现 Engram 词表的 CPU Offload，所有 Engram 参数只能常驻 NPU HBM**。这批额外常驻权重直接挤压了 Decode 并发和 KV 空间。

## 二、开源边界与 SGLang 现状：到底差什么，不用重复造什么

评估 DeepInfer 之前，必须先把仓库里“给了什么、没给什么”以及“SGLang 已经做到哪一步”摆在桌面。图 3 画出了 DeepInfer 在 Ascend 950DT（Python 3.12 + torch-npu 2.13 + CANN 9.3）上的四层结构。

[![DeepInfer Ascend 950DT 四层架构全景与开源边界](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)

*图 3　DeepInfer 950DT 四层结构与开源边界。虚线框为 DeepSeek 内部未开源的线上集群层，实线框为仓库内可直接核对源码的单实例与超节点引擎。*

DeepInfer 开源的是离线/单实例推理引擎本体（Apache-2.0），真正可迁移到 SGLang 的资产全在下方三层：

- 底层算子与通信库由 [build_vendor.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L13-L17) 和 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L18-L25) 统一拉起，Ascend 平台编译安装 `DeepSelect`、`FlashMLA`、`DeepEP-Ascend`、`DeepGEMM-Ascend`，以及开启 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路开关的 `cann_shmem`。
- 仓库 `deepinfer/model_executor/layers/tilelang_ops/asc/` 下维护了 34 个 Ascend 950DT TileLang 算子，用 `SimdVF` / `SimtVF` 覆盖 KV 量化读写、融合采样校验、结构化输出 bitmask 应用和设备端变长投机调度。
- 围绕 950DT 硬件特性沉淀了 1GB 大页 KV 分配、AscendC UDMA 动态专家搬运、`pinned_mem_register:True` 零拷贝主机映射、`/sys/class/ubcore` 拓扑绑核，以及主模型、目标采样和草稿三图共享内存池捕获。

而虚线框里未开源的三块（基于 3FS 10+2 纠删码的 100 PiB KV 存储、完整 E/P/D 分离线上编排、集群级 DP 负载均衡器），SGLang 社区本身已有成熟的在线 Serving、RadixAttention、PD 分离与 Mooncake/HiCache 体系，不存在“等 DeepInfer 开源”的依赖。

再对照本站此前在 Ascend 950DT 上落地的 SGLang 实测，差距其实很具体。SGLang 已经能在 950DT 上跑通 [单机 PD 分离与 DSpark](ascend-950dt-single-node-pd-optimization.md)、[八卡主模型 MegaMoE 解码](deepseek-v41-flash-megamoe-decode.md)（PR #50691）、[DSpark 自适应验证规划器](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md)、[动态 EPLB 间隔自适应与选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md)（PR #53290）和 [SWA 前缀尾部池预算](sglang-swa-prefix-tails-and-context-length.md)。真正造成性能落差的，并不是缺某个大功能名目，而是底层的指针契约、搬运通道、图捕获边界和页表/主机配置。下文按 **Decode 关键路径 → Prefill 关键路径 → 通信与主机工具链** 三条物理主线把源码逐层拆开，最后统一给出 10 项优先级排名。

## 三、Decode 23 ms 步长里的三道隐形税

按照图 1 的线上工作点，950DT 单卡 Decode 挂着约 54 条请求；开上 DSpark（`nextn=5`，每条请求送进主模型最多 6 个位置）时，主模型一轮大约消化 200–324 行输入，整步耗时紧卡在 23 ms 左右。沿着这一步从专家层走到采样层再走到下轮调度，DeepInfer 在三个节点上砍掉了 SGLang 目前还在付的隐形开销。

### 3.1 为什么 SGLang 的 MegaMoE 多付 0.89 ms，DeepInfer 却能零拷贝直入

在本站此前的 [八卡 Ascend 950DT MegaMoE 实测](deepseek-v41-flash-megamoe-decode.md) 中，只把主模型 Decode 的专家后端从分段 MC2 换成 CANN `arch35` 的 MegaMoE（PR #50691），满载（C304，单卡 38 请求 / 190 行）下整批输出吞吐涨了 **6.02%**。但把设备时间线对齐到上游算子结束位置后，我们抓到了一笔不小的“进门费”：40 层专家本体一共省了 **2.65 ms**，进入 MegaMoE 前的**输入整理（adapter）却多花了 0.89 ms**，用来逐行检查 6 个专家编号是否合法、过滤图捕获引入的填充行并重新打包张量。并发降到每卡 1 条请求时，这笔约 0.9 ms 的固定整理费直接超过专家本体省下的时间，导致 MegaMoE 反比分段 MC2 更慢。

DeepInfer 在 [推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L283-L285) 中则明确写道：超节点域内无论 EP 规模还是 batch 大小，Mega MoE 都快于非融合 MoE。它消掉这笔整理费的办法不是优化 adapter，而是**把对称缓冲 `sym_buffer` 的输出指针直接推给上游算子，让 adapter 彻底消失**。

[![SGLang 现行 MegaMoE 输入整理路径与 DeepInfer 零拷贝契约对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)

*图 4　SGLang 现行 MegaMoE 在进算子前多一道过滤与重打包；DeepInfer 让 `mega_mhc` 和 `bf16_mega_gate` 直接原地写入 `sym_buffer`。*

追一下源码里的数据交接，整个零拷贝契约严密到用 `assert` 锁死地址：

1. 在 [hc.py 的 `_mega_mhc()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220-L291) 里，单次 `deep_gemm.mega_mhc` 调用同时融合了前一层子块的 residual post、本层的 pre mix、RMSNorm 和 MXFP8 量化，并且一核双出。一份 BF16 结果 `y_bf16` 留给路由器门控，另一份 FP8 激活和 scale `(y_fp8, y_routed_sf)` 直接指向 [mlp.py 的 `fused_norm_cast_kwargs()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L280-L307) 传进来的 `sym_buffer.x[:num_tokens]` 与 `sym_buffer.x_sf[:num_tokens]`。
2. 随后 [mlp.py 的 `mega_moe_forward()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L528-L561) 调用 `deep_gemm.bf16_mega_gate`，直接把 `out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens])` 写进同一块对称缓冲，同时把 `mask=input_metadata.valid_token_mask` 传进核内屏蔽图填充行，在同一核内完成逻辑到物理专家映射与 EPLB 逻辑计数。
3. 真正发起 `fp8_fp4_mega_moe`（950DT Decode 会传入 `low_latency=True`）之前，代码直接断言数据已经在位，不再做任何拷贝或重打包：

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

同一思路也被搬到了注意力层，目标同样是砍掉中间 BF16 往返。[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L49-L117) 接入了 `FlashMLA` 的 `fused_norm_rope_attn_rope_cast`，直接吐出 per-32 量化的 `(fp8, sf)`；随后 [attn.py 的 `_wv_and_o_proj()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L219-L240) 用 `deep_gemm.fp8_einsum` 直接产出 FP8 给 `out_proj` 吃；在 950DT 32 AI Core 的特定 V4.1-Flash 形状下，[v41f_projections.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L29-L154) 还提供 `v41f_qkv_lora` 与 `v41f_wv_o_proj` 两个超融合投影，Top-K 选块与采样则走原生 `deep_select.interface.topk`。

把这套机制往 SGLang 迁时，最划算的拆法是先改 `mega_mhc / mega_gate → sym_buffer` 的零拷贝契约把实测那 **0.89 ms** 拿回来（按八卡 23 ms 左右周期算，仅这一项就相当于再挤出约 3%–4% 的 Decode 步长，并修好小并发倒挂），再逐步接入 `fused_norm_rope_attn_rope_cast`、`fp8_einsum` FP8 直出和 `v41f_*`。注意一个 950DT 专属的数据排布坑：**Ascend 上 UE8M0 scale 是按 `torch.int16` 打包每 2 个 scale，而 CUDA 按 `torch.int32` 打包每 4 个 scale**（见 [platform.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L158) 与 [hc.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L259-L260)），不能沿用 CUDA 的 `sf_words` 步长假设。

### 3.2 输出层之后：把采样、xgrammar 掩码与草稿全收进共享池 ACLGraph

主模型前向跑完，后面还有 `output_norm`、`lm_head`、结构化输出 bitmask、温度/top-p/top-k 过滤、投机拒绝采样，以及草稿模型（DFlash）前向与采样。SGLang 的主模型早已进入 ACLGraph，但输出层之后和草稿侧在 NPU 上如果仍有环节退回 Eager 模式，aarch64 主机在每步 23 ms 的紧凑节奏里就会反复冒出毫秒级发射空泡。

DeepInfer 在 2026.11.28 更新中把后半段也彻底收进了设备图，并解决了显存翻倍与 Host-Device 同步两个老大难问题。

[![Decode 全链路三图共享内存池捕获与 ZOS 异步重叠时间线](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)

*图 5　主模型、TargetSampling 与 DFlash 三套设备图共用一个 `graph_memory_pool` 顺序回放；结构化输出掩码留在 pinned CPU 内存由图内核直接读取，同时重叠 CPU 侧上一步后处理。*

先看显存怎么省。主模型 [cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L140-L142)、目标采样 [target_sampling_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L36-L106) 和草稿 [dflash_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L75) 始终在同一条流上顺序回放，三者共享同一个 `graph_memory_pool`。词表级 `logits` 这类庞大的瞬时张量全在共享池里复用，只有跨图持久的 `hidden_states`、校验输入和采样输出留在池外，不会因为多录两套图把 HBM 吃空。

再看图回放前后的主机交互怎么压到极简。常规采样准备阶段要把温度、top-p、top-k、seed、stop token、验证行偏移等十几个小张量依次拷上设备；DeepInfer 用单个 TileLang 核 [asc/prepare_verification_input.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17-L111) 在回放前一次性完成全部行级控制字段和图 padding 填充。更省事的是结构化输出掩码：xgrammar 在 CPU 上算好的 bitmask 根本不显式 H2D 拷贝，而是留在注册过同地址映射的 pinned CPU 内存里，由图内的 [asc/structure_output.py 的 `apply_token_bitmask_tl`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17-L78) 通过 [MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50) 直接跨总线读取。

这里藏着一个非常容易写错的并发边界：[target_sampling_cuda_graph_runner.py L102-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L102-L105) 明确把 `self.replay_done.record()` 放在**图捕获之外**、每次 `replay()` 之后触发。如果错误地把事件记录写进图内节点，CPU 等待的只是图内静态节点而不是整轮真实读取完成，下一轮复写 pinned CPU bitmask 时就会踩花正在计算的这一步。此外，950DT 上还有两处平台限制要绕开：ACLGraph **不支持 `keep_graph=True`**（[cuda_graph_runner.py L125-L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L125-L126)），且图内节点插桩计时器 [graph_timer_asc.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/graph_timer/graph_timer_asc.cpp#L7-L19) 在 NPU 上尚未实现，性能测量应继续在图外成对打点。

### 3.3 高并发下，变长投机验证怎么和异步调度（ZOS）和平共处

关于置信度驱动的变长验证数学原理，本站此前在 [DSpark 自适应 Verify 拆解](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md) 里已经推演过，核心思路是按前缀存活概率降序排序，把验证算力集中分给最可能通过的草稿位置。DeepInfer 公开的 Open-PerfectBlend 实测（[inference_deployment_qa.md L309-L316](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L309-L316)）把不同并发下的收益边界画得很清楚：

| 单卡并发（seqs/rank） | 定长-5 平均验证长 | 变长平均验证长 | 定长-5 接受长 | 变长接受长 | 变长相对定长-5 吞吐收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5.00 | 4.44 | 3.32 | 3.24 | -1.5% |
| 32 | 5.00 | 3.65 | 3.25 | 3.17 | +1.6% |
| 48 | 5.00 | 3.94 | 3.30 | 3.26 | +3.6% |
| 60 | 5.00 | 3.58 | 3.30 | 3.21 | **+5.4%** |
| 72 | 5.00 | 3.24 | 3.29 | 3.12 | **+6.7%** |
| 96 | 5.00 | 3.24 | 3.30 | 3.15 | **+11.0%** |

在 16 并发这种算力富余点，变长验证多付的调度成本反而略亏 1.5%；但进入 950DT 线上约 54 并发之后收益转正到约 **+4%–5%**，96 并发时验证 token 砍掉约 35%，吞吐净增 **+11.0%**，平均接受长度几乎不掉（3.30 对 3.15）。

对 SGLang 真正有启发价值的不是贪心公式，而是 **DeepInfer 如何解决“变长验证”与“零开销异步调度（ZOS / Overlap Scheduler）”的时序打架**。异步调度开启后，CPU 准备第 `N+1` 步批次时，第 `N` 步的前向和草稿置信度还在 NPU 上跑着，CPU 手里根本没有最新置信度。如果为了拿最新置信度强行同步等待，异步重叠立刻失效。

DeepInfer 把决策一刀切成两半，靠请求上的两个计数器 `schedule_cnt` 与 `process_cnt` 精确追踪每条序列的置信度代次（见 [mtp_varlen.hpp L172-L334](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L334)）：

- **CPU 只定全组总图档 `total_q`，而且故意慢两拍用第 `N-2` 步置信度**。当 `schedule_cnt == process_cnt + 1`（ZOS 在途）时，CPU 上的 `accept_rates` 正好是 `N-2` 步的值；非 ZOS 配对时则取 `prev_accept_rates`。因为启动时采的离线性能曲线 `decode_perf_curve` 没反映真实上下文长度变化，CPU 侧还用双堆动态中位数（`ForwardRuntimeEstimator`）在线维护残差斜率 `(forward_ms - baseline_ms) / graph_size`，叠加滑动窗口中位数 `SamplerRuntimeEstimator`，给每档图算预期耗时 `baseline_ms + slope_ms * graph_size + sampler_ms`。多卡 DP 同步时支持两档策略：`simple` 收集各 rank 局部最优 `Q` 取上中位数并钳位到最大请求数；`complex` 则在全组候选档位区间 `[min_q, max_q]` 上对预期产出做 `AllReduce SUM`、对耗时做 `AllReduce MAX`，挑全局吞吐最大的一档。
- **每条请求各自验几个位置，留给 NPU 在设备端用第 `N-1` 步最新置信度现场切分**。950DT 上由单个 TileLang 核 [asc/schedule_mtp_varlen.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L160) 直接读设备显存里刚算完的 `prev_confidence_rates`，在核内跑完前缀累乘、全局排名 Top-K 分配和前缀和 `cu_seqlens_q`，最后通过 mapped pinned memory 把最终的 `seqlens_q_cpu` 直接写回主机内存供采样阶段修正元数据。

这种“CPU 滞后定总桶 + 设备端即时切行长”的解耦，对 DSpark、EAGLE 和 MTP 通用，也正好补上 SGLang 自适应验证与 Overlap Scheduler 联动最难的一环。

## 四、缓解 1.24:1 的 Prefill 压力：截断重放、动态预算与 1GB 大页

回头看图 1 的另一半账：950DT Prefill 只有 SM100 的三分之一，导致集群不得不把 P:D 配成 1.24:1。跟着一条平均 98.44K（其中 2.76K 非命中）的请求穿过 Prefill，DeepInfer 在计算量、多卡均衡和长上下文访存三个地方各自削掉了一大块耗时。

### 4.1 YOCO 边界 `compact` 截断与低高地址分区的 `StateBlock`

DeepSeek-V4.1-Flash 采用 YOCO（You Only Cache Once）的因果编码器-解码器结构。前半部分编码器层读完非命中输入并产出全局块 KV；后半部分 20 层解码器层的全局块 KV 直接由最后一层编码器隐藏态投影得到，不必逐层重算全局历史，每层唯一还要自己维护的是 128-token 窗口的滑动窗口注意力（SWA）状态。

问题出在感受野传递上。如果要数学上精确还原第 20 层解码器的末尾 SWA 状态，每往下一层依赖窗口就要往前多退 128 个位置，20 层叠起来需要从末尾往前倒推重算 **2,560 个 token**。

DeepInfer 用**有界重放（SWA Bounded Replay）**绕开了这个线性膨胀：开启 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` 和 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`（覆盖 128 滑窗宽度加上投机回退冗余），在编码器到解码器的边界上，[yoco.py 的 `compact_yoco_boundary()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) 直接把 `hidden_states`、`residual`、`topk_indices` 的前序 token 裁掉，只把最后 140 个 token 送进后半部分解码器层，同时把 SWA 可见范围截断在重放段内。据 [推理部署 Q&A L235-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L235-L246) 披露，这把解码器侧的 Prefill 成本压成与上下文长度和层数无关的常数，**总 Prefill 计算量直接砍掉将近一半**；编码器层遇到 Block KV 命中但 SWA 缓存缺失时，同样只需退回 1 个 128-token 块做有界重放，不再整段报废前缀缓存。

[![YOCO SWA 有界重放与 ZOS 变长投机验证双机制示意](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)

*图 6　上：YOCO 边界 `compact` 截断只保留末尾 140 token 进入解码器层；下：ZOS 下变长投机验证的 CPU / NPU 时序解耦。*

存储布局上也有一处干净的工程设计。DeepInfer 不把 SWA 塞进 Paged Block KV，而是给每条序列单独分配定长 `StateBlock`（见 [cache_engine.py L160-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L160-L246)），物理地址从低到高严格排成两段：

```text
低地址 ───────────────────────────────────────────────── 高地址
[ stored region: 前 20 层编码器 SWA ] [ dropped region: 解码器 SWA | 压缩边界累加器 ]
|<─────── state_size_to_disk ──────>|
```

对于 V4.1-Flash，`state_size_to_disk = 20 层 × 134 tokens × 528 B（MXFP8 SWA 格式）= 1,415,040 B`（约 1.35 MB/请求）。P→D 跨机交接时整块搬走两段；往缓存落盘时只按 `state_size_to_disk` 长度做一次头截断，自动丢掉不需要持久化的解码器 SWA 和压缩累加器。至于为什么每层是 **134** 个槽位而不是 128 个，因为 Decode 期间只在跨越 128-token 边界时做设备内副本拷贝，而投机解码一步最多往前跨出 5 个 token，多留的 6 个环形缓冲槽刚好把这 5 个 token 的越界全部吃下，不破坏 128 边界对齐。

SGLang 目前已有 [SWA 尾部池预算（`--swa-prefix-tails`）](sglang-swa-prefix-tails-and-context-length.md)，但如果主力模型是 DeepSeek-V4.1-Flash，把 `ForwardBatch` 层中途 `compact` 截断与 128 对齐的独立 `StateBlock` 补进 SGLang，对缓解 950DT Prefill 吃紧的收益会远超单个算子微调。

### 4.2 Prefill 异步重叠与二次代价函数 `cost(q, c)`

即使单卡算力砍半，多卡 DP 组里如果长短前缀混跑，仍会被最慢那张卡拖垮。常规 Chunked Prefill 按固定 token 数（比如 16K 或 32K）切块，但算 4K 个新 token 时，前面带着 4K 缓存前缀与带着 100K 缓存前缀，注意力读流量和耗时差得远。我们在本站 [Prefill chunk 选型分析](deepseek-v4-prefill-chunk-size-selection.md) 里也观察过类似现象。

DeepInfer 在 [Prefill 负载均衡设计](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L135-L144) 中放弃了固定 token 切块，改给每步 Prefill 设一个纳秒级时间预算 `compute_quota_limit`：根据已缓存前缀长度 `c` 和新算长度 `q`，用拟合的二次代价模型 `cost(q, c)` 反解出刚好填满时间预算且不超过 32,768 token 的最大 `q`，再在 DP 组内做一次 `AllReduce MIN` 对齐预算，减少快 rank 干等慢 rank 的同步空隙。

同时，[worker.py 的 `execute_model_step()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L89-L197) 让 Prefill 和 Decode 走同一条 ZOS 异步流水：在途 Prefill 分块提前计入已缓存长度参与下轮 KV 预留，最后一块 Prefill 采样出的首 token 和占位草稿直接经设备张量交给首步 Decode，省掉 P 末块到 D 首步之间的一次 Host 往返。这两处改动对 SGLang 现有的 Overlap Scheduler 和 Chunked Prefill 侵入都很小，适合顺着调度器改造一并补上。

### 4.3 长上下文访存底座：KV Cache 1GB 独占大页

当单条上下文逼近 100K、整卡 KV 池达到数十 GB 时，Paged Attention 每次都要按页表随机跳读历史块。设备访问显存虚拟地址依赖 **TLB（转译后备缓冲器）** 做虚实地址翻译，但芯片上的 TLB 表项很有限。拿一个 64 GB 的 KV 池算账：按常规 2MB 页切分要占掉 **32,768 条**页表项，稀疏 MLA 跨块跳读时极易反复触发 TLB miss；换成 **1GB 大页**后，同样 64 GB 只需 **64 条**页表项，单条 TLB 覆盖面扩大 512 倍。

DeepInfer 这一块的实现短小干净，全部逻辑分布在三个文件：

1. [asc_utils.cpp 的 `alloc_tensor()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L83-L103) 在 `is_kvcache=true` 时把长度向上对齐到 1 GiB，并强制传入 `ACL_MEM_MALLOC_HUGE1G_ONLY`（其余普通显存走 `ACL_MEM_MALLOC_HUGE_FIRST`）：

```cpp
// deepinfer/csrc/asc_utils.cpp L88-L93
const aclrtMemMallocPolicy policy =
    is_kvcache ? ACL_MEM_MALLOC_HUGE1G_ONLY : ACL_MEM_MALLOC_HUGE_FIRST;
const size_t request =
    round_up_page_size(size, is_kvcache ? kHuge1GPageSize : kRequestAlignUnit);
const aclError ret = aclrtMalloc(&ptr, request, policy);
```

2. 多卡环境下每张卡的 1GB 连续大页剩余量未必一致，直接按单卡测算很容易触发某张卡 OOM。[platform.py 的 `get_free_1g_bytes()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L176-L238) 用 `ctypes` 调 `libascendcl.so` 的 `aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G=10)` 查真实剩余 1G 池。
3. [base.py L261-L289](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/base.py#L261-L289) 先对全组预算做 `all_reduce(SUM)` 取均值并按 1 GiB 向下取整，再对各 rank 的 1GB 可用块数做 `all_reduce(MIN)`，以最紧那张卡为准收缩 `num_gpu_blocks`。

SGLang 的 NPU `TokenToKVPool` 默认走 `torch.empty`（`NPUCachingAllocator`），并未独占 1GB 大页池。在 `sgl-kernel-npu` 暴露一个 `alloc_huge1g_tensor` 并在池初始化阶段接入这套 `MIN` 对齐协议，1–2 天即可在 64K–128K 长上下文上跑出干净的 A/B 对照，几乎零架构风险。

## 五、超节点通信、aarch64 主机与算子工具链

跳出单卡计算，超节点 EP64/128 稳态运行、aarch64 多路主机调度，以及 950DT 算子开发方式上，DeepInfer 还有三组值得逐一拿来对比的底层实现。

### 5.1 动态 EPLB 搬运换底：从 1.56 s 的 HCCL P2P 到 500 行 `udma_copy.asc`

本站此前在 [Ascend PD 分离动态 EPLB 选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md) 里记过一组很扎眼的实测数据：早期 950DT trace 里，一次动态 EPLB 权重更新把前台 `VERIFY → DRAFT` 宿主间隔拉到了 **1,687.56 ms**（正常中位数仅 20.74 ms），其中 **480 次 HCCL 批量收发事件的设备活动并集就占了 1,557.84 ms**。正因为 HCCL 双边 P2P 搬一次太重，PR #53290 及后续设计才要在控制面上做留出评分与选择性迁移门控，尽量少搬。

但控制面解决“少搬”，真要搬的时候还得靠传输面“快搬”。DeepInfer 在 950DT 上直接弃用双边 HCCL P2P，换成了 **ACLSHMEM 对称镜像 + AscendC UDMA 单边异步 GET**。

[![EPLB 专家权重搬运：常规 HCCL 批量 P2P 对比 950DT ACLSHMEM UDMA 单边异步 GET](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)

*图 7　常规 HCCL 批量 P2P 需要双边握手排队；DeepInfer 用紧凑 SoA 描述符表驱动单个 AscendC 核发起多 QP 单边 UDMA GET，并在独立 `_remote_stream` 上重叠。*

整套传输后端在 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L224)、[udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18-L56) 和 [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L94-L220) 里一共约 500 行，关键细节都在下面几处：

- 建链时按规模切 QP：`peer_count <= 8`（单机内）开 **4 个 direct MESH QP**，并把 QP 0 和其余 QP 分别绑到 `ACLSHMEM_NET_LAYER_0` 与 `ACLSHMEM_NET_LAYER_1` 吃满多链路；`peer_count > 8`（UBL128 超节点 EP64/128）退回 **1 个 CLOS QP**，改为按 peer 并行防拥塞。
- Host 侧把所有专家槽位 `(dst, src, bytes)` 按 `src_rank` 分组并按字节**降序排序**（先发大块再补小块，削平尾块拖尾），打包成紧凑 `int64` SoA 表经 pinned memory 一次异步上传。
- 设备侧一个 AscendC `__vector__` 核按 `block = peer_index * qp_count + qp_idx` 独占一条 QP。这里有一个容易忽略的地址换算：各 rank 的 SHMEM heap 基址可以不同，不能直接拿本机虚拟地址读对端，核内必须先减本机 `local_heap` 算出偏移，再加上对端注册地址 `remote_heap`：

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

因为是单边 GET，对端卡不用同步参与发包；Python 侧的 [NpuUdmaShuffleOps.remote_read()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L191-L220) 把它提交到专用 `_remote_stream`，和本卡本地拷贝、下一层路由规划并行重叠。DeepInfer 线上借此把 `moe_lb`（最慢 rank / 均值）压到了 **1.045–1.090**。SGLang 如果把这套 UDMA 传输后端接进 `EPLBManager`，配合 PR #53290 的自适应控制面，就能同时搞定“少搬”和“快搬”。前提是按 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L23-L25) 编译带 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`，并保证专家权重满足连续存储与 2MB 镜像对齐。

### 5.2 aarch64 主机底座的三处硬细节

前面提到的图内直读 CPU bitmask 和稳定低延迟，全都依赖主机运行时把三件小事配对，缺一件就会隐性退化。

在内存注册上，[platform.py L107-L116](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L107-L116) 会在导入 `torch_npu` 前强制为 `PYTORCH_NPU_ALLOC_CONF` 补上 `pinned_mem_register:True`，并直接断言拦截与之冲突的 `pin_memory_expandable_segments:True`。对外部分配的共享内存缓冲，再调用 [aclrtHostRegisterV2](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L240-L253)（标志 `ACL_HOST_REG_PINNED=0x10000000`），注册失败即打 warning，防止静默退化成 pageable 慢拷贝。

在 CPU 与内存亲和性上，多路 aarch64 主机的 worker 进程一旦漂到远端 NUMA，跨片访问 pinned 内存与驱动提交抖动都会拉大。[deep_cluster/hardware/ascend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/hardware/ascend.py#L65-L176) 在 import torch 之前直接扫描 `/sys/class/ubcore/udma*`，并通过 `/dev/davinci_manager` 的 `ioctl` 解析每张逻辑卡对应的真实 UB 端点与 NUMA 节点，随后由 [bind.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/bind.py#L82-L108) 同时锁死 CPU 亲和性和 `MPOL_BIND` 内存策略。

在跨进程显存共享上，[asc_utils.cpp L32-L72](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L32-L72) 显式校验导出地址 2MB 对齐，导出传 `ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION`，导入传 `ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS`，避开跨进程跨卡时的 `507899` 驱动报错。

### 5.3 TileLang 950DT 算子链与批不变性的现实代价

`deepinfer/model_executor/layers/tilelang_ops/asc/` 中的 34 个算子验证了另一条维护路线：大量非 GEMM 融合小算子不必全靠手写 AscendC C++，可以直接用 `tilelang.ascend.language` 的 `SimdVF` / `SimtVF` 操控向量寄存器和 UB 流水。以 [asc/kv_quant.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L34-L105) 为例，FP4 KV 的 `e4m3` scale 只有 3 位尾数（8 种取值），算子没做昂贵的向量 FP32 除法求倒数，而是在一个向量寄存器里放进 8 项倒数表 `_RECIPROCAL_BITS`，用 `vselr` 查尾数倒数再直接对指数做减法，兼顾速度与位级精确。

但引入 `tilelang-ascend` 有一个必须提前兜底的部署成本。[examples/README.md L28](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L28) 明确注明，**Ascend 平台首次运行编译模型与图像 TileLang 算子可能耗时超过 20 分钟**。如果迁入 SGLang，线上绝不能靠冷启动现场 JIT，必须同步把 AOT 产物或持久化 `DEEPINFER_JIT_CACHE_DIR` 打进镜像。

至于强化学习（RL）训推对齐与精度回归所需的批不变推理（原理可对照本站 [换个 batch 为什么答案会变](same-prompt-different-batch-numerics.md)），DeepInfer 在 950DT 上通过向 FlashMLA 透传 `enable_batch_invariant=True`（[attention_backend.py L133](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L133)）、以及在 [asc/fused_sample.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L22-L178) 中固定词表归约分块 `LSE_BD` 和无状态 `(seq_seed, sample_position)` 采样实现了跨 batch 一致。代价同样写死在源码里：开启 `DEEPINFER_BATCH_INVARIANT=1` 后，[v41f_projections.py L40](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L40) 会主动关闭 `v41f_wv_o_proj` 和 `v41f_qkv_lora` 两个融合投影，换取逐位确定性。

## 六、移植优先级总排名、独立突破点与不要照搬的代码

把前文拆完的所有能力放到同一张“950DT 收益 × 迁移难度”坐标系里，再结合工作量和前置依赖，就能排出一份可直接拉分支执行的顺序表。

[![DeepInfer 950DT 到 SGLang 移植点收益与难度矩阵](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)

*图 8　按 Ascend 950DT 端到端收益与迁移维护难度绘制的十项移植点四象限分布。*

| 排名 | 梯队 | 移植点 | 收益依据（已验证证据 / 攻击的瓶颈） | 迁移难度与周期 | 相对 SGLang 现有 950DT 的净增量 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| 1 | P0 | KV Cache 1GB 独占大页 + 全 rank `MIN` 对齐 | 64 GB 池页表项从 32,768 降到 64，直击 100K 长上下文稀疏 MLA 的 TLB miss | 极低（1–2 天） | 替换 `TokenToKVPool` 默认非 1G 池分配 |
| 2 | P0 | Pinned 零拷贝映射 + UB/NUMA 绑核 + ACL IPC | 消除 aarch64 跨 NUMA 抖动与隐性 pageable 退化，是图内读 Host 内存的前提 | 低（3–5 天） | 补 `ubcore` NUMA 解析与 `aclrtHostRegisterV2` |
| 3 | P0 | MegaMoE 零拷贝契约 + Mega-MHC / Fused Attn / FP8 einsum | 直接回收 SGLang 现行 MegaMoE 实测的 **0.89 ms/步** 整理费并消除 BF16 往返 | 中~高（2–4 周，可拆分） | `sym_buffer` 指针下沉到上游，补齐 Vendor 融合核 |
| 4 | P1 | TargetSampling + SO Bitmask + DFlash 全入共享池 ACLGraph | 压掉 23 ms Decode 步长中 aarch64 的后半段 Eager 发射与拷贝气泡 | 中（1–2 周） | 把游离在主图外的采样、掩码与草稿收进统一内存池 |
| 5 | P1 | EPLB 权重搬运换底：ACLSHMEM + UDMA 单边异步 GET | 攻击 SGLang 实测耗时 **1,557.84 ms** 的 480 次 HCCL P2P，稳住 `moe_lb`（1.05–1.09） | 中（1–2 周） | 替换 EPLB 传输层，与 PR #53290 控制面互补 |
| 6 | P1 | YOCO Decoder SWA 有界重放（`compact`）与 128 对齐 StateBlock | DeepSeek 实测总 Prefill 算力省近一半，直接缓解 950DT 1.24:1 配比失衡 | 中高（2–3 周） | 补 `ForwardBatch` 层中途 compact 与头截断 StateBlock |
| 7 | P1 | Prefill ZOS 后处理重叠 + 二次代价动态 Chunk `cost(q, c)` | 省去 P 末块到 D 首步往返，缓解混合前缀长度下 DP 组同步尾延迟 | 低~中（1 周） | 补齐动态时间预算与 `AllReduce MIN` 对齐 |
| 8 | P2 | 置信度变长投机验证（MTP Varlen）+ ZOS 设备端重算 | DeepSeek Open-PerfectBlend 实测并发 60 **+5.4%**、并发 96 **+11.0%** | 中高（2–3 周） | 补齐自适应验证与 Overlap Scheduler 的设备端解耦 |
| 9 | P2 | 950DT TileLang 算子链 + 寄存器 LUT FP4/FP8 KV 量化 | 降低非 GEMM 杂项带宽与 AscendC 维护成本；须防首次 20+ 分钟冷编译 | 中（含 AOT/缓存建设） | 为 `sgl-kernel-npu` 补轻量融合小算子路线 |
| 10 | P2 | 950DT 批不变推理与确定性采样 | RL 训推对齐与精度回归刚需；开启会关闭 `v41f_*` 融合核 | 低~中（1 周） | 对齐 SGLang GPU 侧 batch-invariant 能力 |

### SGLang 可以率先补齐的空白：950DT 的 Engram CPU Offload

回到开头那个 53.7 对 74.7 的并发缺口。DeepInfer 在 [environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 里直接把 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 对 Ascend 写死为 `True`，[engram.py L217](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L217) 也跳过了非 GPU 的 Host 指针零拷贝注册。在 SM100 上，Engram 词表常驻本地主机内存，前向开始时由网卡走单边 RDMA 读进显存；而在 Ascend 950DT 上，DeepInfer 还没做通这条卸载路。

SGLang 如果借助 Ascend 950DT 的主机卸载通道（异步 H2D 预取或 MemFabric），在模型前向开头与 Attention/MoE 重叠拉取 Engram 词表，就能率先把这批常驻 HBM 腾出来，直接换成更高的 Decode 并发和更充裕的 KV 空间。这是整张能力版图里，SGLang 不必追着 DeepInfer 复刻、反而能先交出结果的地方。

### 两块明确不要照搬的代码

**离线 `LLMEngine` 与 C++ `Scheduler` 外壳不要搬。** DeepInfer 开源版为了贴合离线评测与内部单实例，拿掉了在线 API 服务、前缀树缓存与完整 PD 编排；SGLang 自身的 RadixAttention、Overlap Scheduler、PD 分离、HiCache/Mooncake 和 PR #53290 的动态 EPLB 控制面已经完整得多。应该把 DeepInfer 的 950DT 能力拆成内存分配器、UDMA 搬运后端、融合算子契约和图捕获子模块嵌进 SGLang，而不是动摇 SGLang 的调度主干。

**[patch_imports.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/npu_ops/patch_imports.py#L96-L142) 的 `builtins.__import__` 全局劫持与 `transfer_to_npu` 重定向也不要搬。** 单模型家族引擎为了省早期迁移代码，用 import hook 和把 `torch.cuda` 伪装成 `torch.npu` 尚可忍受；放到承接数十种模型与多硬件后端的 SGLang 里，这类隐式拦截会让排障复杂度急剧放大。所有 950DT 路径都应继续走 SGLang 显式的 `Platform`、`AttentionBackend`、`FusedMoE` 和 `EPLB` 分发接口。

落到具体排期，第一周先合入 `#1 1GB 大页 KV` 和 `#2 Pinned 零拷贝 + UB/NUMA 绑核`，把地基和冷测对比拿稳；第二至四周双线推进 `#3 MegaMoE 零拷贝契约`（先拿回那 0.89 ms 整理费）和 `#5 UDMA EPLB 传输后端`（接上现有动态 EPLB 控制面）；之后看业务瓶颈二选一，长上下文 Prefill 吃紧优先做 `#6 YOCO SWA compact`，单用户 Decode 速度吃紧优先做 `#4 采样校验与草稿全入 ACLGraph`。

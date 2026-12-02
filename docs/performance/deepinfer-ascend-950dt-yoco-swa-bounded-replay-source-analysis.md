# Prefill 计算量减半的底层实现：DeepInfer YOCO SWA 有界重放（140-token Compact）与 StateBlock 落盘布局

在 DeepSeek-V4.1-Flash 的线上实测中，Ascend 950DT 的 Prefill 相对效率（只有 SM100 的 33.48%）比 Decode（41.53%）低了 8 个百分点，直接把整套集群的卡数配比拉成了 `P:D = 1.24:1`。对 950DT 来说，任何能直接削减 Prefill 计算量的优化都会同时带来两笔收益：一是压低首字延迟 TTFT，二是把多配出来的那 24% Prefill 卡数往 1:1 拉回。

DeepInfer 在 Prefill 端最核心的省算力手段就是 **YOCO 解码器 SWA 有界重放（`140-token compact`）**，按官方 [推理部署 Q&A L241](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L241) 的实测，这项机制直接把总 Prefill 计算量削掉了近一半。更关键的是，它还连带着改写了 SWA 状态的存储格式：通过 **`StateBlock` 低高地址分区布局**，把落盘缓存体积也砍掉了一半，同时保留了 Prefill 到 Decode（PE→CE）的整块零拼接搬运。

而对照 `sgl-project/sglang@c92a64a1` 主线代码会发现，SGLang 已经把 `DecoderReplayTail` 和 Encoder SWA 有界重放骨架写进主线了，Ascend 950DT 当前没跑起来，直接卡在三道硬编码的平台门禁上。本文沿着 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351` 与 `sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047` 的源码，把 140-token 截断数学、边界张量压缩、`StateBlock` 字节布局、宽环重排 TileLang 核以及两级等价性验收完整拆透。

## 一、为什么 20 层解码器精确重建要算 2,560 token，Compact 能压到 140

DeepSeek-V4.1-Flash 采用 **YOCO（You Only Cache Once，也称 CED）** 架构，模型沿深度在 `n_prefill_layer` 处分成前后两半（[yoco.py L14-L21](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L14-L21)）：

- 前半段是编码器层（producer layers），对整段未命中提示词做完整前向计算，产出全局稀疏块 KV（Block KV）和编码器各层的 128-token 局部滑动窗口（SWA）状态。
- 后半段是 20 层解码器层（consumer layers），它们的全局 KV 直接由最后一层编码器的隐藏态投影复用（[yoco.py L24-L52](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L24-L52) 的 `yoco_shared_hidden_required`），每层自己唯一私有的历史状态只有一个 128-token 局部滑窗。

既然全局 KV 已经有了，Prefill 阶段还要不要让整段提示词跑完后半段 20 层？从因果依赖上看，如果要在序列末尾精确还原第 20 层解码器的 128-token 滑动窗口，第 20 层每个位置需要看前 128 个位置在第 19 层的输出，第 19 层又要再往前看 128 个位置，20 层逐层向左扩张，精确重建的感受野高达 `20 × 128 = 2,560` 个 token。线上 97.2% 前缀命中率下，单条请求的平均未命中后缀本来也就 ~2.76K tokens；按精确重建跑，后半段 20 层几乎要把整段未命中后缀全部算完一遍，YOCO 省算力的优势会被吃掉大半。

**有界重放（Bounded Replay）**直接切断了这层感受野扩张：在编码器到解码器的边界上，只截出末尾一段定长窗口（`s .. data_len - 1`）送进后 20 层，并强制把每一层解码器的 SWA 注意力窗口截断在这段内部：位置 `i` 的 query 只看 `[max(s, i - 127), i]`，不跨越起点 `s` 往更早的前缀看。这样一来，20 层解码器的计算宽度锁死为常数，与提示词长度和层数彻底无关，总 Prefill 计算量下降近一半。

[![YOCO 20 层解码器 SWA 精确重建与 140-token 有界重放对比](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/01-yoco-exact-vs-compact-receptive-field.svg)](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/01-yoco-exact-vs-compact-receptive-field.svg)

*图 1　精确重建 20 层解码器 SWA 会把感受野拉到 2,560 token；`compact` 有界重放把边界固定在末尾 140 token，使 20 层等宽计算。*

一个常被问到的细节是：**既然滑窗是 128，为什么线上配置 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` 默认设为 140，而不是 128？**答案直接写在 [prepare_tensor_input_v4.cpp L381-L384](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L381-L384) 和 [model_runner.py L117-L118](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L117-L118) 的硬断言里：

```cpp
// csrc/engine/input_metadata/prepare_tensor_input_v4.cpp L381-L384
// 截断范围要 >= window_size + 回退 B，要保证回退后仍然有 window_size 个
TORCH_CHECK_GE(keep_tokens, args.window_size + args.max_backtracking_tokens);
```

投机解码（DSpark `nextn=5`）存在最多 6 个 token 的回退余量（`DEEPINFER_MAX_BACKTRACKING_TOKENS = 6`），为了保证即便发生回退、滑窗内依然保有完整的 128 个有效历史 token，保留长度的下限是 `128 + 6 = 134`。线上取 **140**，在 134 之上再留 6 个 token 的安全裕度。

## 二、边界截断的底层实现：C++ 元数据、张量压缩与 TileLang 展开

知道了截断的数学规则，接下来看代码在运行时怎么把 `total_q` 行的中间激活安全缩成 `total_q_c` 行，而且不把 Chunked Prefill、Hyper-Connection 和 Context Parallel（CP）搞乱。

[![YOCO 编码器到解码器边界的 Compact 张量压缩与元数据切换流程](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/02-yoco-boundary-compaction-pipeline.svg)](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/02-yoco-boundary-compaction-pipeline.svg)

*图 2　YOCO 边界 `compact` 截断的四段流水：C++ 预建 compact 索引、边界核压缩激活与稀疏候选、`get_consumer_view()` 切换元数据视图，最后由 Ascend TileLang 核展开 SWA 索引。*

### 2.1 C++ 预计算：`clip_prefix` 与 Chunked Prefill 单行占位保护

进入模型前向之前，C++ 侧的 [fill_yoco_truncation_metadata()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L230-L373) 会按每条请求的真实总长 `data_len` 和当前 chunk 区间 `[q_start, q_start + q_len)` 算出开头要裁掉多少行：

```cpp
// csrc/engine/input_metadata/prepare_tensor_input_v4.cpp L252, L294-L298
int32_t clip_prefix = compact ? std::clamp(data_len - keep_tokens - q_start, 0, q_len - 1) : 0;
...
bool in_rect = pos >= data_len - keep_tokens;
if (in_rect && q_len - j <= swa_block_size)
    p_slot_c[i_qc] = p_seq->state_id * swa_block_size + pos % swa_block_size;
else
    p_slot_c[i_qc] = -1;
```

这段不到 10 行的代码藏着一个非常实用的边界处理：**如果开启了 Chunked Prefill，前面几个 chunk 整体都落在 `[data_len - 140, data_len)` 之前，怎么办？**

如果直接把整个 chunk 裁成 0 行，后续所有按 `num_seqs` 对齐的 varlen 注意力、采样索引和图调度逻辑都会遇到空序列报错。DeepInfer 的做法是把 `clip_prefix` 上界钳位到 `q_len - 1`，强制保留该 chunk 的最后 **1 个占位 token**；同时在写 `slot_mapping_store_swa` 时检查 `in_rect = pos >= data_len - keep_tokens`，占位 token 不在保留矩形内，它的 `slot_mapping_store_swa` 被显式置为 `-1`，且 SWA 可见域为空，**既保证后半段张量不空，又绝不会往 SWA 环形缓冲里写脏数据**。

### 2.2 跨层边界：`compact_yoco_boundary()` 与 `get_consumer_view()`

当前向跑到第 `n_prefill_layer` 层边界时，[compact_yoco_boundary()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) 按严格顺序完成三件事：

1. 先把全长布局的合并索引 `cross_layer_runtime.prefill_kv_index` 置为 `None`，在分配压缩版张量前主动释放峰值显存。
2. 调用 `yoco_boundary_compact()`，按 C++ 生成的正向索引 `yoco_consumer_query_indices` 把 `hidden_states`、延迟归约的 Hyper-Connection 结构 `HCLazyPostData`（包含 `residual`、`post_layer_mix`、`comb_res_mix`、`pre_layer_mix`）、以及稀疏注意力的 `topk_indices` 和 `block_candidate_idxs` 全部压缩到 `total_q_c` 行。如果开启了 Context Parallel（`CP > 1`），由于末尾 140 个 token 可能只落在某一张 CP 卡上，代码还会通过 `yoco_consumer_cp_contrib_owner` 判断：单卡贡献时走轻量 `cp.broadcast`，多卡贡献时才走 `cp.all_gather`，重排后再切回各 CP 卡（[yoco.py L70-L95](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L70-L95)）。
3. 清空 `candidate_mqa_lens` 和 `candidate_mqa_schedule_metadata`，随后由 [InputMetadataV4.get_consumer_view()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/input_metadata/yoco.py#L98-L120) 创建一个浅拷贝元数据视图，把 `total_q`、`cu_seqlens_q`、`positions`、`slot_mapping_store_swa`、`ks / ke` 和 `kv_swa_full_index_pivots` 替换成 compact 版本，并把 `kv_swa_full_index` 置空触发重建。

到了解码器层的注意力准备阶段，Ascend 950DT 上的 TileLang 核 [expand_swa_index_tl](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/swa_index.py#L12-L62) 会接手 compact 版的 `[total_q_c, 4]` pivots（每行存两段可见区间的 `offset1, len1, offset2, len2`），在 4 级 UB 流水线里用 64 路 SIMD 指令（`vcmp`、`vadd`、`vsel`）把两段合法位置展开成完整的索引矩阵，落在窗口之外的槽位统一填 `-1`。解码器层本身完全不需要感知前面做过截断，照常读取 `kv_swa_full_index` 即可。

## 三、编码器与解码器两端怎么协同：命中上限 `L - 134` 与回退 128 重放

很多人看文档时会把“编码器 SWA 有界重放”和“解码器 SWA 有界重放”混在一起。虽然底层用的都是同一条截断公式 `[max(s, i - 127), i]`，但它们解决的是两个完全不同的工程问题（[Q&A L235-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L235-L246)）。

[![编码器 SWA 有界重放与解码器 SWA 有界重放的职责边界](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/03-encoder-vs-decoder-bounded-replay.svg)](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/03-encoder-vs-decoder-bounded-replay.svg)

*图 3　编码器有界重放解决“Block KV 命中但 SWA 状态缺失”时的低成本恢复；解码器有界重放解决“Prefill 计算量减半且解码器 SWA 不落盘”。*

先看前缀缓存的存储分工：3FS 分布式持久缓存里存的是长达 100 PiB 的 **Block KV**（Agent 保留 72 小时、Chatbot 保留 7 天），而 **SWA 状态**并不进 3FS 持久层，只留在产出它的机器内存中，由 Entrypoint 内存目录记录归属并支持 400G VLAN 跨机拉回（[Q&A L223-L231](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L223-L231)）。内存目录的淘汰周期远短于 3FS，所以线上经常出现“3FS 里的 Block KV 命中了 90K，但对应位置的 SWA 状态已经被内存淘汰了”的情况。

如果没有编码器有界重放，一旦 SWA 缺失，为了精确重建前 20 层编码器 SWA，要么整段 90K 全部作废重算，要么倒推 2,560 个 token。有了两套有界重放配合之后，线上前缀命中策略变成了一个干净的三步判定：

1. 对总长 `L` 的输入，先在 YOCO 截断约束下把最大允许命中长度封顶在 `L - 134`（确保无论命中多长，末尾至少留下 128 滑窗 + 6 投机回退位给解码器重建 SWA）。
2. 在该上限内先查 3FS 的 Block KV，拿到按 128 块对齐的命中长度 `L1`。
3. 再去内存目录查 `[L1 - 128, L1]` 区间内是否存在编码器 SWA 状态。如果存在，最终命中长度就是 `L1`；如果 SWA 缺失，只把命中长度往回退 **1 个 128 块**变成 `L1 - 128`，让 `[L1 - 128, L1)` 这 128 个 token 跟着未命中后缀一起过一遍编码器，这一小段回退重放**只用来重建编码器 SWA，原有 Block KV 直接复用，既不重算也不覆写**。

至此，Block KV 的高命中率（97.20%）和 SWA 状态的内存淘汰被彻底解耦：SWA 丢了最多多算 128 个 token，完全不会拖垮长上下文前缀命中率。

## 四、`StateBlock` 物理布局与宽环重排内核

既然解码器 SWA 永远由 Prefill 末尾 140 token 现算、绝不进缓存，而编码器 SWA 既要进缓存落盘又要随 PE→CE 传给 Decode，这就引出了一个存储布局问题：每条请求在显存里的所有状态（前 20 层编码器 SWA、后 20 层解码器 SWA、以及跨块压缩层的边界累加器）应该怎么排布，才能让“传给 Decode”和“落盘存储”两条路都尽量零开销？

### 4.1 低地址 `stored` / 高地址 `dropped` 与 `134 = 128 + 6` 环形缓冲

DeepInfer 在 [cache_engine.py L160-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L160-L246) 的 `StateBlock` 里采用了一套**低高地址两区连续布局**：

```text
低地址 ───────────────────────────────────────────────────────────── 高地址
[ stored region: 前 20 层编码器 SWA ] [ dropped region: 后 20 层解码器 SWA | compression state ]
|<─────── state_size_to_disk ──────>|
|<──────────────────────── total_bytes_inference (PE → CE) ────────────────────────>|
```

[![StateBlock 低高地址物理布局与 134 槽位环形缓冲设计](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/04-stateblock-physical-layout.svg)](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/04-stateblock-physical-layout.svg)

*图 4　`StateBlock` 把需要落盘的前 20 层编码器 SWA 压在低地址，把不落盘的后 20 层解码器 SWA 和压缩状态放在高地址；PE→CE 搬整块，落盘只按长度截断头部。*

把里面的精确字节账逐项核对一下：

| 字段 | 计算式（DeepSeek-V4.1-Flash） | 数值 | 设计含义 |
| :--- | :--- | ---: | :--- |
| 单 token SWA 字节数 | `512 B FP8 + 16 B UE8M0 scale` | 528 B | MXFP8 格式（[cache_engine.py L157](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L157)） |
| 单层 inference 环形槽位 | `window(128) + backtracking(6)` | 134 槽 | 吸收 Decode 投机越界（≤5 token） |
| 单层 SWA 字节数 | `134 × 528 B`（32 B 对齐） | 70,752 B | `70,752 / 32 = 2,211`，天然 32 B 对齐 |
| 落盘长度 `state_size_to_disk` | `20 × 70,752 B` | 1,415,040 B | 约 **1.35 MB/请求**，比 40 层全存省一半 |
| 整块对齐粒度 `align_to` | `math.lcm(32, 528)` | 1,056 B | 保证 `swa_cache.stride(0)` 跨整个 state slot 对齐 |

这里有三个很容易忽略的巧思：

1. **为什么 `compression state` 可以放心放进 `dropped region` 不落盘？** 因为存储落盘只在 `KVSTORE_GRAIN = 128` 的整倍数位置触发，而所有压缩比例（如 C1/C2）的窗口边界刚好都在 128 边界处结算清空，落盘点上不存在跨边界未完成的压缩累加状态（[cache_engine.py L224](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L224)）。
2. **为什么每层环形槽位是 `134 = 128 + 6`？** 在 Decode 阶段，请求每跨过一个 128-token 边界，引擎就会把当前滑窗拷进显存里的独立副本区，请求结束时取最近一次完整副本落盘（[Q&A L219](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L219)）。开启 DSpark `nextn=5` 后，单步最多同时吐出 6 个 token，触发拷贝时实际位置最多越过 128 边界 5 个 token；多留出的 6 个槽位刚好把这最多 5 个越界 token 吸收掉，不会覆写掉 128 边界对应的老历史，切出来依然是严格对齐 128 边界的干净窗口。
3. **后 20 层解码器 SWA 即使不落盘，在显存里依然保留相同的 `kvstore` 环形长度。** 这样前 20 层和后 20 层就能共用同一套 `slot_mapping` 计算逻辑（`pos % swa_block_size`），不用为解码器层单独维护一套槽位映射表（[cache_engine.py L178](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L178)）。

### 4.2 宽环到窄环的 TileLang 重排核：`select_state_slice_tl`

如果关闭 `DEEPINFER_PREFILL_STORE_EXTRA_STATE`，Prefill 显存里的环形大小就是 `134`，落盘或 PE→CE 时 [select_state_slice_to_store()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L734-L743) 直接按 `state_cache[state_id, :state_size]` 切片返回，零重排零拷贝。

但在生产 Prefill 场景中，提示词长度很少刚好是 128 的整倍数。假设当前算到了 `pos = 128 + 127 = 255`，如果环形缓冲只有 134 槽，前面 `pos = 128` 之前的那段窗口就已经被新算的 127 个 token 覆写掉了，无法在 128 边界处落盘。因此线上会打开 `DEEPINFER_PREFILL_STORE_EXTRA_STATE`，在 Prefill 显存里给每个序列分配更宽的 `block_size_kvstore`（[cache_engine.py L101-L110](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L101-L110)）：

\[
\text{block\_size\_kvstore} = 134 + \text{extra\_size} + \text{keep\_tokens}\,(140)
\]

当 Prefill 结束要把某一个 128 整倍数锚点 `last_hit_position` 对应的 134 个槽位切出来落盘（或把整块传给只维护 134 窄环的 Decode 节点）时，Ascend 950DT 上的 TileLang 核 [select_state_slice_tl / load_state_to_cache_tl](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L8-L96) 会负责在宽环与窄环之间做无损重排：

[![Prefill Extra-State 宽环到 Inference 窄环的 TileLang 重排内核](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/05-state-ring-remap-tilelang.svg)](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/05-state-ring-remap-tilelang.svg)

*图 5　`select_state_slice_tl` 用双取模坐标映射在 240 KB 片上 UB 中开最多 8 级流水，把宽环里的任意 128 对齐窗口直接重排为 134 槽位的 inference 环形布局。*

核心循环不到 15 行（[asc/state_cache.py L44-L60](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L44-L60)）：

```python
# deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py L44-L60 (节选)
start_pos = last_hit_position - block_size_inference
with T.Kernel(num_cores) as pid:
    state_ub = T.alloc_shared((B,), "uint8")
    T.annotate_buffer_versions({state_ub: num_stages})
    for task in T.Persistent([num_tasks], num_cores, pid, group_size=1, num_stages=num_stages):
        token = task % block_size_inference
        layer = task // block_size_inference
        cache_token = (start_pos + token + block_size_kvstore) % block_size_kvstore
        tensor_token = (start_pos + token + block_size_inference) % block_size_inference
        if cache_to_tensor:
            T.copy(state_cache[layer, cache_token, :feature_dim], state_ub[:feature_dim])
            T.copy(state_ub[:feature_dim], state_tensor[layer, tensor_token, :feature_dim])
```

这个双取模映射保证了同一个逻辑位置 `start_pos + token` 搬进目标 `state_tensor` 之后，恰好落在 Decode 推理端期望的 `pos % 134` 槽位里；单条 token 记录是连续的 528 B（含 FP8 数据和 UE8M0 scale），在 240 KB 片上 UB 里可以轻松拉满 8 级流水线并发搬运。落盘时只重排 `stored region` 前 20 层；PE→CE（`TO_CE=True`）时对 `stored` 和 `dropped` 两组 SWA 都跑一遍重排，再把末尾的 `compression state` 原样拷贝过去（[cache_engine.py L749-L763](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L749-L763)）。

## 五、怎么证明截断没改坏精度：`mask / compact` 两级验收体系

YOCO 截断同时动了张量长度、Chunked Prefill 占位、CP 边界重分布、SWA 槽位映射和 DFlash 草稿主缓存，一旦某个偏移算错 1 位，模型不会直接崩溃，而是静默掉精度。

DeepInfer 做了一个非常务实的测试设计：在环境变量 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` 中，除了 `off` 和 `compact`，还专门保留了一个 **`mask` 模式**（[input_metadata/yoco.py L35-L37, L90-L96](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/input_metadata/yoco.py#L35-L37)）。`mask` 模式不裁任何行（`clip_prefix = 0`），后 20 层照常算完整序列，但通过 `get_mask_view()` 把 `kv_swa_full_index_pivots` 替换成和 `compact` **完全同式**（共用 C++ `yoco_swa_visibility()`）的截断可见域，矩形之外展开全 `-1`。`mask` 模式虽然不省算力，但在数学上与 `compact` 严格等价，正好作为黄金对照基线（Golden Oracle）。

基于这层等价性，[examples/yoco/yoco_equiv.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/yoco/README.md) 搭了两级自动化验收：

| 验收级别 | 命令与开销 | 校验内容 |
| :--- | :--- | :--- |
| L1 元数据校验 | `python examples/yoco/yoco_equiv.py mask-compact --keep-tokens 140 --window 128`（单卡秒级，不加载权重） | 覆盖多长度、Chunked Prefill、命中偏移等用例，逐项比对 `mask` 与 `compact` 的 SWA pivots、可见 key 集合、store slot 和压缩层 `ks / ke` 范围 |
| L2 端到端数值校验 | `examples/yoco/run_yoco_equiv_l2.sh --model_name ... --mtp 5 --ep 8 --cp 1`（8 卡真权重） | 按固定 teacher-forcing 轨迹分别跑 `mask` 和 `compact`，逐元素比对每步 `logprob` 和 top-K；开启 `--mtp 5` 时还逐位校验 DFlash 置信度分数（直接探测 DFlash 主缓存是否受损） |

把“逻辑等价基线”内置进引擎开关里，再拆成秒级无权重 L1 和 8 卡真权重 L2，后续移植到 SGLang 950DT 时可以直接照搬这套验收思路。

## 六、对照 SGLang 主线：950DT 怎么解锁这三道平台门禁

回到 SGLang `c92a64a1`，好消息是核心算法骨架已经不需要从零重写了：[`models/deepseek_v4_replay_tail.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_replay_tail.py#L142-L256) 已经实现了 `DecoderReplayTail`（按 `SWA_WINDOW` 分桶捕获尾层图、支持 Breakable Prefill Graph 桥接缓冲以及 DP 组对齐），Encoder SWA 有界重放也已在主线，在途 PR [`#54431`](https://github.com/sgl-project/sglang/pull/54431) 也正在让 HiCache 只备份前 20 层编码器 SWA（思路与 DeepInfer `StateBlock` 一致），[`#43009`](https://github.com/sgl-project/sglang/pull/43009)、[`#51749`](https://github.com/sgl-project/sglang/pull/51749) 和 [`#46920`](https://github.com/sgl-project/sglang/pull/46920) 在补逐出重算与 CP 联用。

[![SGLang c92a64a1 主线 YOCO 骨架与 Ascend 950DT 三道门禁对照](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/06-sglang-950dt-yoco-unlock-map.svg)](../../assets/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis/06-sglang-950dt-yoco-unlock-map.svg)

*图 6　SGLang 主线与在途 PR 已搭好 YOCO 重放与 HiCache 骨架，Ascend 950DT 当前被三处显式平台门禁挡在门外。*

翻开具体代码，Ascend 950DT 目前卡在三处显式判断上：

1. [`arg_groups/deepseek_v4_hook.py` L469-L482](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L469-L482)：`enable_decoder_swa_bounded_replay` 的自动开启条件写的是 `get_platform().is_cuda or get_platform().is_hip`，并且 PD 分离模式下只放行 `get_platform().is_cuda`，NPU 默认被关掉。
2. 同文件 [L335-L343](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L335-L343)：`enable_encoder_swa_bounded_replay` 对 CUDA 和 `gfx950` 以外的硬件直接抛出 `ValueError`。
3. [`models/deepseek_v4_replay_tail.py` L165-L171](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_replay_tail.py#L165-L171)：`DecoderReplayTail.maybe_create()` 里写死了 `and is_cuda()`，导致 NPU 即使手动打开开关也无法复用按 `SWA_WINDOW` 分桶的尾层图。

在 950DT 上解锁这项 P0 优化的落地路径很清晰：先核对 NPU 注意力后端对截断 `kv_swa` 可见域和 `slot_mapping = -1` 占位行的处理，再顺次放开上述三道门禁并合入 `#54431` 省掉一半 Host SWA 缓存；移植 compact 路径时注意规避 [`DeepInfer PR #337`](https://github.com/deepseek-ai/DeepInfer/pull/337) 暴露过的重复分配 pinned 区间缓冲问题；最后仿照 `yoco_equiv.py` 先过无权重元数据单测，再跑 8 卡 teacher-forcing（含 DFlash 置信度比对）收口验收。

如果正在通读 DeepInfer 950DT 系列，可以按下面几篇串联全貌：

- 线上 1.24:1 配比、97.20% 前缀命中与 3FS 10+2 缓存架构见 [DeepSeek 线上推理部署 Q&A 拆解](deepseek-production-inference-deployment-qa-explained.md)。
- 10 项 950DT 移植点在 SGLang 主线的综合排序见 [DeepInfer Ascend 950DT 源码拆解与 SGLang 移植优先级](deepinfer-ascend-950dt-to-sglang-porting-analysis.md)。
- Decode 端的 23 ms 步长优化剖析见 [三图共享内存池与 ZOS 异步调度源码剖析](deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)。
- EPLB 权重搬运的 950DT 传输层拆解见 [从 HCCL P2P 到 UDMA 单边搬运：动态 EPLB 全链路源码剖析](deepinfer-ascend-950dt-udma-eplb-source-analysis.md)。

# DFlash 块级并行草稿与变长 MTP：DeepInfer 如何把投机解码塞进 ZOS 与静态图

> 源码基线：`deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`（对照 SGLang 主线 `sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047`）。如果你刚接触投机解码或静态图，可以顺着每节开头的小数字例子把原理看懂；如果你在做推理引擎开发，文中的张量形状、TileLang 算子与源码链接可以直接对照核验。

做大模型推理优化，迟早会撞上一堵物理墙。在逐词生成（Decode）阶段，每吐出 1 个词都要把几百 GB 的权重从显存完整搬进计算单元算一遍，算力单元绝大多数时间其实都在干等数据。投机解码的直觉非常朴素：既然搬一遍权重本来就这么贵，不如先让一个体量小、跑得快的“草稿机”一口气猜出后面 3 到 4 个词，再把这几个草稿词连同当前确认词打包送进主模型。权重还是只搬 1 遍，算力顺手把 4 个词一次验完；只要猜对一半，单步吐字速度就能翻倍，而且数学上还能保证最终输出分布与原模型严格一致。

听起来顺理成章，真正往高性能推理引擎里塞的时候，却会接连冒出三个棘手的问题。

第一个麻烦来自草稿机本身。经典的多词预测（MTP，Multi-Token Prediction）是串行执行的，猜第 2 个词之前必须先等第 1 个词算完。想一次提议 4 个词，就得串行跑 4 趟草稿层，把草稿权重重复搬运 4 遍，延迟直接线性累加，省下来的时间很快被吃掉一大截。

第二个麻烦来自批内请求的难度差异。同一个批（Batch）里，写代码的请求往往能连中 3 个词，而写诗或发散问答可能第 1 个词就会猜错。如果一刀切地让所有请求都送 4 个词进主模型验证，整批总 token 数会陡然膨胀，把主模型推到更大、更慢的静态图档位，整体吞吐不升反降。

第三个麻烦是投机解码和“零开销调度（ZOS）+ 静态图”天然打架。静态图要求输入形状和显存地址提前锁死；ZOS 要求 CPU 在第 N-1 步还没算完时就先把第 N 步排进设备流。偏偏投机解码每步接受了几个词、下一轮该给哪条请求分配多少验证名额，全都要等设备上一步跑完才有数。只要在中间插进一次 CPU 同步等待，零气泡流水线就会立刻破功。

DeepInfer 针对 DeepSeek-V4.1 给出的解法由四块紧密咬合的拼图组成，分别是 DFlash 块级并行草稿、SWA 环形槽位覆写不变量、“CPU 看第 N-2 轮定大桶 + 设备看第 N-1 轮分小格”的变长 MTP，以及共享同一显存池的三张静态图。下面从最基础的直觉出发，顺着一次 Decode 步的真实数据流逐层拆开。

## 1. 先懂直觉：传统串行 MTP 慢在哪，DFlash 怎么一次吐一整块草稿

如果你第一次看投机解码，可以把它类比成“助教先写草稿、教授一次批改”。主模型是教授，水平高但动作慢；草稿模型（MTP）是助教，体量轻、写得快。

传统串行 MTP 的助教有个绕不开的毛病，必须写完第 1 个空、把草稿层权重从显存读完一遍，才能把第 1 个词塞回自己继续猜第 2 个空。假设每次想提议 K = 4 个草稿词，草稿层权重就得串行搬运 4 遍，前后存在严格的数据依赖，计算单元根本吃不满。

DeepInfer 在 [dflash.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L238-L277) 中实现的 DFlash（在配置字段和 SGLang 主线中也常叫 DSpark）换了打法。既然助教能直接看到教授刚刚留下的完整笔记（主模型指定目标层的隐状态特征），就干脆不要一个词一个词串行猜，而是借鉴扩散式并行解码的思路，把 1 个刚确认的正确词 `golden_token` 和 K-1 个固定的噪声占位词 `noise_token_id` 拼成一条长度为 K 的输入块，一次塞进 `DFlashDecoderLayer` 并行前向。

![图 1：传统串行 MTP 与 DeepInfer DFlash 块级并行草稿对比](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/01-autoregressive-mtp-vs-dflash-block.svg)

这段输入构造在 `_embed_draft_init_tokens`（[dflash.py L238-L247](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L238-L247)）里直白得只有 10 行代码。它给批里的 `req_cnt` 条请求分配一个形状为 `[req_cnt, dflash_block_size]` 的整数矩阵，先全部填满 `cfg.dflash_cfg.dspark_noise_token_id`，再把第 0 列替换成每条请求刚刚确认的 `golden_tokens`，拉平后过一遍词嵌入 `embed_tokens`，变成 `[req_cnt * K, H]` 的草稿块张量。

随后 `forward_drafts` 让整块输入顺次经过 `self.layers`（若干层 `DFlashDecoderLayer`）。这一趟前向里，每一层只需要把自己的注意力和 FFN/MoE 权重从显存搬 1 遍，就能同时吐出整块 K 个位置的隐状态。顺着 [get_kv_index.py L251-L254](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/get_kv_index.py#L251-L254) 往下看，还能发现一个很关键的结构细节：同一条请求的 K 个草稿位置写入了完全一致的 `kv_index_out` 读窗，长度覆盖“主模型最近 `window_size` 个历史词 + 本块全部 K 个草稿词”。草稿块内部没有加下三角因果遮罩，块里的 K 个词彼此可见（双向注意力），可以共同盯着主模型留下的历史 Key 协作预测整段短语。

纯并行预测也有个小短板，如果 K 个位置完全各自独立采样，相邻两个草稿词偶尔会出现衔接不顺。DeepInfer 的折中很务实：把最重的多层 Transformer 前向和大词表 `lm_head` 矩阵乘全部一次并行算完，拿到整块 `logits_next`；到了真正逐位采样草稿的极轻量循环里（[dflash.py L310-L343](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L310-L343)），再叠加一个极小的低秩 Markov 双词偏置（只依赖刚刚采出来的上一步词），既保住了并行前向的速度，又把相邻词的转移概率补了回来。

## 2. 最反直觉的 SWA 环形缓存不变量：为什么 Graph 1 敢“盲写”草稿缓存

理解了块级并行之后，稍微多想一步就会冒出一个很扎心的疑问。

DFlash 层自己要读主模型的历史上下文特征。主模型在 [deepseek.py L71-L251](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/deepseek.py#L71-L251) 里会沿着若干指定层（`dspark_target_layer_ids`）把隐状态用 `dflash_input_store` 抽取出来（开启 4 路 mHC 时先把 4 路残差求均值再落盘，见 [tilelang_ops/asc/dflash.py L141-L153](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/dflash.py#L141-L153)），全部层跑完后在主模型前向尾声直接调用 `dflash.update_main_cache(...)`，把主干特征投影成每一层 DFlash 的 Key 写进 `nextn_kv_caches`。

问题就在这里。主模型前向（Graph 1）结束的那一刻，采样和验证（Graph 2）根本还没跑，没人知道送进去验证的 4 个词里哪几个会被接受、哪几个会被拒。如果 Graph 1 不管三七二十一，把全部 4 个词的主干 Key 都写进 DFlash 的滑动窗口缓存（`swa_cache`），被拒绝的词不就在缓存里留下了“脏数据”吗？下一轮草稿注意力读到脏 Key 岂不是全乱套了？

DeepInfer 在 [dflash.py L212-L216](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L212-L216) 的注释里给出了一个极其干净的几何证明。拿具体位置走一遍，对照图 2 一眼就能看透。

![图 2：DFlash SWA 环形缓存的“盲写 + 原地覆写”不变量](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/02-dflash-swa-ring-overwrite-invariant.svg)

假设某条请求当前已经生成到了位置 99，本步把位置 100、101、102、103 这 4 个词送进主模型做验证（其中 100 是上次的确认词，101 到 103 是草稿）。

到了阶段 1（Graph 1 尾声），`update_main_cache` 确实是在“盲写”。它直接借用主模型的 `slot_mapping_store_swa`，把 100、101、102、103 这四个位置的主干 Key 全部写进该序列在 `swa_cache` 里对应的环形物理槽位（偏移为 `so + pos % swa_block_size`）。

到了阶段 2（Graph 2 拒绝采样），批改结果出来了：位置 100 和 101 通过验证，位置 102 被拒绝，后面的 103 连带作废。Graph 2 算出两个关键标量交给下一阶段，一个是最后有效接受偏移 `last_valid_offset = 1`（对应绝对位置 `ap_var = 100 + 1 = 101`），另一个是主模型在 102 号位置修正出来的新确认词 `g`。此时环形缓存里，102 和 103 槽位里确实躺着刚才 Graph 1 盲写进去的脏 Key。

转折发生在阶段 3（Graph 3 DFlash 前向）。在真正执行草稿注意力之前，[get_kv_index.py L208-L225](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/get_kv_index.py#L208-L225) 的融合核 `get_fused_dflash_get_input_tl` 会以 `ap_var = 101` 为锚点，给长度为 4 的新草稿块 `[g, noise, noise, noise]` 算出写槽位和位置编号：

\[
\text{base}(\text{tid}) = \text{ap\_var} + 1 + \text{tid} \in \{102, 103, 104, 105\}, \quad \text{slot}(\text{tid}) = \text{so} + \text{base}(\text{tid}) \bmod S_{\text{swa}}
\]

紧接着，`DFlashAttention.forward_drafts`（[attn.py L1085-L1106](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L1085-L1106)）先把这 4 个新草稿词的 KV 写进 102、103、104、105 对应的槽位（并且用独立的 `kv_stream` 与 Q 投影并行掩盖），恰好在 `decode_mla_mqa_sparse` 读取缓存之前，把脏槽 102 和 103 原地覆盖洗净了。唯一的前提是草稿块宽度 `dflash_block_size` 不少于本步可能被拒的草稿长度；由于每步最多验证 `max_MTP_value` 个草稿且 `dflash_block_size == max_MTP_value`，被拒草稿数量永远不会超过草稿块宽度，覆写区间必然完整包住所有脏槽。

这个不变量的工程收益非常实在。它把 `update_main_cache` 和验证结果彻底解耦，`update_main_cache` 不需要条件分支、不需要等 Graph 2 跑完、也不需要额外的侧流暂存区，直接留在 Graph 1 内部跟着主模型一起录图与回放。而且在 PD 分离的 Prompt 节点开启 `prefill_only` 模式后（[dflash.py L121-L132](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L121-L132)），Prefill 节点压根不用加载 DFlash 的 MLP、LayerNorm 和解码头权重，只保留 `projection` 与 `main_kv_proj` 把首轮主干 Key 写好就够了。

## 3. DFlash 采样头与 `MTPInfoPool`：一边吐词、一边打分、一核双写主机

`forward_drafts` 跑完最后一层（开启 mHC 时按普通模式过 `HCHead` 或按 Shifted mHC 直接 `mhc_pre_apply_mix`，见 [dflash.py L266-L275](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L266-L275)），得到尚未做末尾归一化的隐状态 `hidden_states_before_norm`，形状是 `[req_cnt * K, H]`。接下来进入 `sample_drafts`，整段流程把算力复用、置信度打分和零拷贝写回揉成了一条直线。

![图 3：DFlash 采样头、低秩 Markov 修正、ConfidenceHead 与 MTPInfoPool 存储结构](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/03-dflash-sample-markov-confidence-pool.svg)

最前面是大词表投影。代码先对整块隐状态做 `post_norm`，再复用主模型的 `self.lm_head.weight` 一次矩阵乘产出全部 `req_cnt * K` 行的 `logits_next`（[dflash.py L299-L300](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L299-L300)），确保最重的大矩阵乘只在循环外跑一遍。

接着进入 `step_i = 0 .. K-1` 的极轻量步进循环，每次切片取出当前草稿位对应的 `logits_next[step_i::K]`，顺次完成三件事。

如果模型配置了 `dspark_markov_rank > 0`，先拿上一步的词（`step_i = 0` 时是 `golden_tokens`，之后是上一步刚采出的 `draft_token_ids`）查嵌入表 `markov_w1` 得到窄向量 `w1`，再乘以 `markov_w2` 原地累加进 `logits`（`out_acc=logits`），给并行预测出来的分布补上一项低秩二元文法偏置。

紧接着把该步归一化前的 `hidden_states_before_norm` 和 `w1` 喂给 Ascend 950DT 融合核 `confidence_head_fused_tl`（[tilelang_ops/asc/dflash.py L14-L101](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/dflash.py#L14-L101)）。单核内做完向量点积、温度缩放（为了避开 AICore 不支持 FP64 除法，宿主机侧先用 `fma(1.0 / temperature, 1.0, 0.0)` 算出高精度倒数再转 FP32）、`[-60, 60]` 截断和 Sigmoid，直接输出该草稿词预计被主模型接受的概率 `p_i`，落进 `confidence_rates[:, step_i]`。

如果开启了 `DEEPINFER_SAMPLER_FORCE_TOPK`，还会先取 Top-K 把概率分布宽度从全词表压到 `force_topk`，省下后续大量显存与带宽；随后调用 `fused_sample` 采样出草稿词和对应对数概率 `next_n_token_logprobs`。这里藏着一个很容易踩坑的随机数细节：代码把采样位置拆成 `sample_position_offsets = last_valid_offset` 和 `sample_position_delta = step_i + 1` 分开传给 kernel（配合 `DRAFT_POS_HASH_MUL` 编码，见 [dflash.py L112-L113](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L112-L113) 与 [L339-L342](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L339-L342)）。如果某个草稿位本轮被拒绝，下一轮还会针对同一个绝对位置重新采样；把生成起点和草稿序号分开编码，才能保证跨轮重算绝不会撞上同一个随机数种子。

循环跑完后，所有结果交由 `MTPInfoPool.store`（[mtp_info_pool.py L60-L90](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/mtp_info_pool.py#L60-L90)）统一落盘。

很多刚看源码的读者会纳闷，刚采出来的 `draft_token_ids` 和 `logprobs` 放进一个临时张量传给下一步不行吗，为什么非要专门建个叫 `MTPInfoPool` 的常驻显存池？原因出在 Continuous Batching 的动态进出队上。第 N 步在批里排第 5 的请求，到了第 N+1 步可能因为前面有请求结束而挪到第 2 位，也可能被插进来的 Prefill 短暂打断。如果按批内下标存放动辄几百 MB 的草稿 `logprobs`（总字节数约为 `(max_num_seqs + 1) * K * prob_width * 4`），每步都要重排搬运。

`MTPInfoPool` 的解法是给每条活跃序列绑定一个终身不变的调度槽号 `slot`（从 `1` 到 `max_num_seqs`，每槽固定占 K 行），并把 Slot 0 永久保留作 Padding 保护槽（填满 `pad_token_id = vocab_size - 1`、对应 `logprobs = 0`、其余 `-inf`）。底层的 Ascend TileLang 核 `store_mtp_info_tl`（[store_mtp_info.py L51-L103](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/store_mtp_info.py#L51-L103)）一次发射干完两件活：前半段把轻量的 `token_ids` 与 `confidence` 按 `write_slots[req]` 散射写进设备池（遇到 `slot == 0` 自动跳过，永不污染保护槽），若该请求本轮已经吐出停止词（`emitted_stop_token[req]` 为真），核内顺手把要写回主机的 `confidence` 清零，免得下轮还给即将退出的请求白分验证名额，并直接把元数据写进锁页映射主机内存 `MappedHostMemoryTensor`，省掉一次额外的 D2H 拷贝发起；后半段把 `nextn` 维拉平进搬运宽度，用多级 DMA 流水把大块 `logprobs`（及 `force_topk` 下的 `logprobs_index`）塞进对应槽位，留给下一轮 Graph 2 拒绝采样直接按槽号取用。

## 4. 变长 MTP（`MTPVarlen`）：用 4 个请求看懂“验证名额拍卖”

草稿词和每个词的预测通过率 `p_0, p_1, ..., p_{K-1}` 都算出来了。接下来回答第二个核心问题：为什么不要把批里所有请求的全部草稿一股脑送去验证？

拿一个只有 4 条请求的微缩例子手算一遍最直观。假设批里有请求 A、B、C、D，每条请求最多有 K = 3 个草稿。如果一刀切全验，总验证词数是 `4 × (1 + 3) = 16` 个。可这 4 条请求眼下的确定性天差地别：请求 A 正在写高度模板化的代码，单步置信度极高；请求 B 是常规问答，前两步很稳、第 3 步开始发散；请求 C 在自由写诗，第 1 个草稿就不太靠谱；请求 D 刚做完 Prefill 进入 Decode，手里根本还没有草稿。

DeepInfer 的做法是先给每条请求保底留出 1 个确认词（占 4 格），然后把本步剩下的验证名额当成一场按期望收益出价的公开拍卖。

![图 4：变长 MTP（MTPVarlen）的累积置信度“名额拍卖”示例](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/04-mtp-varlen-budget-auction.svg)

这里有一个对初学者非常关键的数学细节：竞拍出价用的不是单步置信度 `p_j`，而是从第 0 个草稿一路乘下来的累积通过率 `cum[j]`：

\[
\text{cum}[j] = \prod_{k=0}^{j} p_k \quad (0 \le j < K)
\]

道理很朴素。投机验证严格遵守前缀截断，只要第 1 个草稿被主模型拒绝，第 2 个草稿就算单步打分 0.99 也一定会跟着作废。所以第 j 个草稿真正能给系统贡献的期望新增词数，就是前面 0 到 j 步全部命中的联合概率 `cum[j]`。同时由于每个单步概率都在 0 到 1 之间，连乘出来的序列天然单调不增（`cum[0] >= cum[1] >= ... >= cum[K-1]`），从数学上杜绝了“后面的草稿反而比前面的草稿先拿到验证名额”的荒谬局面（[mtp_varlen.hpp L172](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172) 专门强调了这条约束）。

回到图 4 的数字。假设本步总预算 `total_q = 9`，扣掉 4 个保底确认词，剩下 `extra_budget = 5` 个草稿验证名额。把 4 条请求共 12 个草稿槽的 `cum` 放在一起从高到低排个队，前 5 名分别是 A 的 3 个草稿（0.95、0.86、0.75）和 B 的前 2 个草稿（0.82、0.62）。最终分配出来的每请求长度就成了 A 验 `1 + 3 = 4` 个词、B 验 `1 + 2 = 3` 个词、C 和 D 都只算 1 个确认词。总共只送了 9 个词进主模型，比固定长度省下 44% 的验证词数，却吃掉了全部期望命中收益的 93%。

那这个“总预算 `total_q = 9`”本身又是怎么定下来的？不是拍脑袋写死超参数，而是由 C++ 里的 `MTPVarlen`（[mtp_varlen.hpp L24-L335](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L24-L335)）实时求解吞吐最大化。

引擎启动时会先为每一档捕获的静态图大小录下基准耗时 `_decode_perf_curve = [(graph_size, baseline_ms), ...]`。不过上线跑久了，上下文越来越长，注意力耗时会缓慢上漂。`ForwardRuntimeEstimator`（[mtp_varlen.hpp L52-L135](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L52-L135)）用两个平衡树 `multiset` 维护最近 5000 步的两层中位数，动态拟合出每增加 1 个 token 的增量斜率 `slope_ms`（下界钳在 0，防止负斜率外推）；另一边的 `SamplerRuntimeEstimator` 用 9 步滑动中位数跟踪不同 `num_seqs` 下的采样耗时 `sampler_ms`。这样，选任意一档静态图 \(g\) 的预测单步总耗时就是：

\[
\text{cost}(g) = \text{baseline\_ms}(g) + \text{slope\_ms} \times g + \text{sampler\_ms}
\]

有了耗时公式，代码把全批草稿按 `cum` 降序排好，顺次扫过 `_decode_perf_curve` 里的每一档合法 `target_q`（必须大于等于 `num_seqs`，至少放得下保底确认词），一边累加期望产出词数 `expected[i]`，一边算出对应耗时 `times[i]`，直接挑出期望吞吐 `expected[i] / times[i]` 最大的那一档作为本卡最优 `local_best_q`。

到了数据并行（DP）多卡部署时，还要防着一手“快卡干等慢卡”。每张卡上的请求难度不同，如果卡 0 选了个小图 64、卡 1 选了个大图 192，到了 MoE 集合通信屏障卡 0 算完只能干等卡 1，小图反而白省了。DeepInfer 在 [mtp_varlen.hpp L280-L324](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L280-L324) 里给了三种跨卡同步策略：`disable` 各自为政；`simple` 把各卡的 `(local_best_q, num_seqs)` 做一次 allgather 后取上中位数，再对齐到不低于全集群最大 `num_seqs` 的图档位；`complex` 则在所有卡的最小/最大最优区间内，对每档的 `expected` 做 `AllReduce SUM`、对 `times` 做 `AllReduce MAX`，直接挑出全集群整体吞吐 `SUM(expected) / MAX(times)` 的全局最优档位。

## 5. 当变长 MTP 撞上 ZOS：为什么拆成“CPU 看第 N-2 轮定大桶，设备看第 N-1 轮分小格”

讲到这里，整套系统最精妙、也最容易把人绕晕的矛盾冒头了。

开启 ZOS（零开销调度）后，CPU 和设备是错开一步并行跑的：当 CPU 正在为第 N 步排班调度时，第 N-1 步的 DFlash 还在 NPU/GPU 上算着呢，CPU 根本拿不到第 N-1 步刚吐出来的 `confidence_rates`。

如果 CPU 停下来硬等第 N-1 步算完再跑 `MTPVarlen::schedule`，异步流水线立刻退化回同步停顿，前功尽弃。如果干脆全用过时的第 N-2 轮置信度去给每条请求分配 `seqlens_q`，万一某条请求在第 N-1 步刚写完模板代码转入自由发挥（置信度断崖下跌），拿两步前的旧高分给它塞 3 个验证名额，精准度又会大打折扣。

DeepInfer 在 [mtp_varlen.hpp L172-L219](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L219) 和 [worker.py L200-L265](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L200-L265) 里用了一个极其干脆的分工解法：把“定大桶”和“分小格”劈成两段，分别交给 CPU 和设备。

![图 5：ZOS 下变长 MTP 的“CPU 看第 N-2 轮定大桶、设备看第 N-1 轮分小格”机制](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/05-zos-n2-cpu-n1-device-split.svg)

CPU 侧只负责定大桶 `total_q`。每条序列的 `MtpState` 都维护着两个计数器 `schedule_cnt`（调度上车次数）和 `process_cnt`（后处理回收次数），以及相邻两轮的 `accept_rates` 与 `prev_accept_rates`。非 ZOS 模式下两者相等（`accept_rates` 是第 N-1 轮、`prev_accept_rates` 是第 N-2 轮）；ZOS 模式下 `schedule_cnt == process_cnt + 1`（第 N-1 步还没回收，所以手头的 `accept_rates` 恰好就是第 N-2 轮的值）。代码据此统一取出第 N-2 轮的置信度来算整批的总图档位 `best_bsz`（即 `total_q`）。几十上百条请求聚合出来的最佳静态图档位波动很小，滞后 1 步选出来的大桶几乎不会偏，而 CPU 从头到尾不需要等设备一眼。

设备侧则负责在 `total_q` 锁死的前提下精准分小格 `seqlens_q`。因为第 N-1 步和第 N 步提交在同一条计算流上，当第 N 步的第一个修正核真正在 NPU/GPU 上开跑时，第 N-1 步的 DFlash 已经百分之百结束，最新的 `prev.sampler_output.confidence_rates_gpu` 就热乎地躺在显存里。

于是 `worker.py` 在 `_correct_seqlens_qk`（[worker.py L241-L263](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L241-L263)）里直接发射 Ascend 950DT TileLang 核 `compute_seqlens_q_by_confidence_rates_tl`（[schedule_mtp_varlen.py L17-L164](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L164)），纯设备端走完四步：

1. 根据 `remap` 数组找到本步每条请求在上一步 batch 里的旧下标 `prev`（新入队或无草稿请求 `prev == -1`，直接清零），按顺序连乘 `prev_confidence_rates[prev, j]` 算出最新的 `cum_rates`，再做一次核间同步（`ascend_sync_inter_arrive/wait`）确保全批累积概率写齐。
2. 免去全局排序，改用 SIMD 直接数名次。在多核 NPU 上做跨核全局排序既重又容易同步卡顿，而单卡活跃请求数与草稿步数的乘积 `M = n_seq * K` 通常不大（核内直接留了 32 KB 片上 `rates_ub` 缓存整批 `cum_flat`）。每个核用向量指令拿自己那条请求的 `my_rate[t]` 扫一遍全批，直接数出有多少个槽位严格大于自己（相等时按扁平下标靠前者胜出，保证平局确定性）。只要名次 `rank[t] < extra_budget`（`extra_budget = total_q - n_seq`），这条请求的 `seqlens_q` 就加 1，全程无分支。
3. 随后 `pid == 0` 的核一边把刚算好的 `seqlens_q` 顺手抄进锁页映射内存 `seqlens_q_cpu`（接着记录极轻量的 `ready_evt`），一边用 6 轮倍增移位（Hillis-Steele 向量扫描）在片上算出前缀和 `cu_seqlens_q` 供后续打包元数据使用。
4. 紧跟在后面的 `compute_seqlens_k_zos` 利用第 N-1 步的实际接受长度 `num_accepted_tokens_gpu` 和刚出炉的 `seqlens_q`，把每条序列真实的 KV 上下文长度也原地改对，随后 Graph 1 主模型直接开工。

这步设计高明在吃透了两个决策对滞后的敏感度差异：粗粒度的“选哪一档图桶”对 1 步滞后极其钝感，交给 CPU 看第 N-2 步换来零停顿；细粒度的“名额到底分给谁”最怕滞后，沉进设备端用几十微秒的 TileLang 核直接读第 N-1 步最新置信度，兼得零气泡和高命中率。

## 6. Graph 2（`TargetSampling`）：怎么验草稿，还能顺手把结构化输出塞进静态图

主模型（Graph 1）带着变长打包好的 `total_q` 个词跑完全部层并写完 `update_main_cache` 后，交出隐状态 `hidden_states`。现在轮到 Graph 2，也就是 `TargetSamplingCudaGraphRunner`（[target_sampling_cuda_graph_runner.py L33-L138](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L33-L138)）上场批改草稿。

对基础偏弱的读者，先用一个小数字把“拒绝采样（Rejection Sampling）”和“前缀截断”讲透。

开了温度采样后，主模型不能简单看“我挑的词和草稿一不一样”，而要比对草稿给出该词的概率 \(q(x)\) 和主模型给该词的概率 \(p(x)\)。比如草稿猜“苹果”的概率是 0.8，主模型觉得“苹果”的概率只有 0.6，那就掷一枚概率为 \(0.6 / 0.8 = 75\%\) 的硬币决定是否接受；只要主模型比草稿更喜欢它（\(p(x) \ge q(x)\)），就 100% 接受。万一没通过，就从修正后的残差分布 \(\max(0, p - q)\) 里重新抽一个词补位。数学上可以严格证明，经过这一步，无论草稿机多差，最终输出词的分布都和主模型单步原生采样分毫不差。

至于前缀截断，看图 6 下半部分一眼就能明白。假设一条请求送进了 4 行（1 个确认词 + 3 个草稿），标记数组 `is_verify` 是 `[True, True, True, False]`（最后一行专门用来在全中时多送 1 个免费的 Bonus 词）。哪怕行 0 和行 2 的单独判定 `raw_accept` 都是 `True`，只要中间的行 1 判了 `False`，行 1 就会立刻成为本条请求的终止行 `is_final`（在这里吐出主模型修正词），后面的行 2 和行 3 全部标为 `alive = False` 作废。本步最终接受了 1 个草稿加上 1 个修正词（总共前进 2 个词），`last_valid_offset = final_row - ftp = 1`。如果 3 个草稿全中，行 3（`is_verify = False`）就会成为 `is_final`，白赚 1 个 Bonus 词，单步直接前进 4 个词。

![图 6：Graph 2 TargetSampling 拒绝采样、位图掩码与前缀截断流水线](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/06-target-sampling-rejection-pipeline.svg)

回到源码，[target_sampling.py L356-L605](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L356-L605) 把整段验算打包进了独立静态图，还顺带解决了三个线上部署极容易翻车的边界问题。

第一件是零拷贝汇集与结构化输出位图直读。回放 Graph 2 之前，`decode_forward` 先把需要采样的行 `gather` 进静态图绑定的固定 `hidden_states` 缓冲区，并用 `prepare_verification_input` 刷新行控制表。进图之后，`forward_logits` 跑完 `output_norm` 与 `lm_head` 得到 `logits`，紧接着调用 `apply_token_bitmask` 直接从锁页 CPU 内存读取 XGrammar 编译好的合法词位图（`so_mask_buffer.bitmask`）屏蔽非法 token，既省去了显式拷贝，又不用在开启 JSON 语法约束时被迫退回 Eager 模式。图外只靠一个 `replay_done` 事件确保 CPU 不会过早覆写正在被设备读取的位图。

第二件是 `force_topk` 下的草稿与目标空间对齐。开启 `DEEPINFER_SAMPLER_FORCE_TOPK` 后，上一轮 DFlash 只存了草稿自己 Top-K 词的 `logprobs` 和词号索引 `logprobs_index`；本轮主模型算完 `logits` 后取的是主模型自己的 Top-K 词集，两个集合并不完全重合，直接拿下标对比会算错残差分布。因此 `process_sampling`（[sampler_utils.py L165-L195](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/sampler_utils.py#L165-L195)）在进 `fused_sample` 之前会先跑 `remap_draft_topk`，把草稿概率重新映射到主模型当前 Top-K 坐标系下，并单独记录落在这个集合之外的草稿概率质量 `draft_outside_mass`，保住压缩 Top-K 空间下的拒绝采样无偏性。

第三件是前缀截断与纯设备端交接。`get_accept_result`（[tilelang_ops/sampler.py L138-L241](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L138-L241)）在算出 `effective_accept` 和 `is_final` 的同时，顺手按步位统计全批的预期接受率均值，直接写进锁页 CPU 缓冲 `predicted_accept_rates`。最后 `finalize_sampling` 汇总出本步每个请求的最终接受偏移 `last_valid_offset`、新确认词 `sampled_token_ids_gpu` 和停词标记 `emitted_stop_token`，打成一个纯设备端句柄 `VerifiedContext`，不经过 CPU 中转，直接递给紧跟其后的 Graph 3（DFlash）。

## 7. 拼回全景：三图共享显存池 + ZOS 下的一个完整 Decode 步

把前面 6 节的零件全部装回 `worker.py` 的统一入口 `execute_model_step`（[worker.py L90-L198](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L90-L198)），整个 Decode 步严丝合缝的节拍就完全浮现出来了。

![图 7：三图共享显存池 + ZOS 下的一个完整 Decode 步](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/07-three-graph-zos-decode-timeline.svg)

顺着图 7 的两条泳道从左往右看，第 N 个 Decode 步分成四拍推进。

第一拍，CPU 拿着第 N-2 轮定好的 `total_q`，异步拷入 `remap` 等控制数组，在设备计算流上依次发射 `compute_seqlens_q_by_confidence_rates`（记下 `ready_evt`）、`compute_seqlens_k_zos` 以及 Graph 1（主模型 Decode 图，尾声含 `dflash.update_main_cache`）。

第二拍，主模型几十层跑下来需要十多毫秒，CPU 正好趁这段窗口去等上一步的 `sample_end_evt`（通常早已结束），收割第 N-1 步的采样结果、更新前缀缓存与请求状态，并把图内计时器测出的上一步 `forward_ms` 与 `sampler_ms` 喂回 `MTPVarlen::update_runtime()` 修正耗时斜率。原本在同步引擎里白白卡住设备的 CPU 后处理，完整藏进了 Graph 1 的执行阴影里。

第三拍，第 N-1 步收完尾后，CPU 在调 `execute_sample` 之前先执行 `correction.ready_evt.synchronize()`（[worker.py L149-L154](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L149-L154)）。这个事件插在 Graph 1 开头之前，此时 Graph 1 早就跑过它了，所以这次同步几乎瞬间返回，只是为了确保设备核写进锁页内存的 `seqlens_q_cpu` 已经对 CPU 可见，好让 `update_metadata_for_sampling_zos` 刷好本步每条请求的精确起始行 `first_token_positions` 与 `row_to_req`。随后 CPU 一口气发射 Graph 2（TargetSampling 图）和 Graph 3（DFlash 图）。

第四拍，开启 ZOS 后，CPU 根本不等 Graph 2 和 Graph 3 跑完，记录完 `sample_end_evt` 就把状态塞进 `self.prev_step_state` 立刻返回，扭头去排第 N+1 步，让下一轮的 Graph 1 窗口继续掩盖本步的后处理。

很多读者看到这里会顺手追问：既然 Graph 1、Graph 2、Graph 3 都在同一条流上首尾相接，干嘛不把它们录成一张巨无霸静态图？背后的账其实算得很清楚。

首先，三张图的分桶维度天然不同。变长 MTP 开启后，同一个请求数 `req_cnt`（比如 64 条请求）在不同步里对应的总验证词数 `total_q` 可能是 96、128 或 192。Graph 1 和 Graph 2 的计算量取决于 `total_q`，所以按 `total_q` 分桶录图；而 Graph 3（DFlash）每条请求永远固定生成 `dflash_block_size` 个草稿，总输入恒为 `req_cnt * K`，所以 [DFlashCudaGraphRunner](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L32-L90) 按 `req_cnt` 分桶录图。硬揉进一张图会让图数量变成 `(total_q 档数 × req_cnt 档数)` 的笛卡尔积，显存和录图时间都会爆炸。

其次，Graph 1 和 Graph 2 之间必须留出一道缝，CPU 才能趁 Graph 1 跑主干时回收第 N-1 步，再在 Graph 2 之前拿到最新的 `seqlens_q_cpu` 刷好采样行控制表和 XGrammar 位图。

最后，拆成三张图并没有白费临时显存。[model_runner.py L535-L595](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L535-L595) 捕获三套图时传入的是同一个 `graph_memory_pool`。因为它们在同一条流上严格串行回放，Graph 1 的层间激活、Graph 2 的全词表 `logits` 和 Graph 3 的草稿中间缓冲全部复用同一片池子，只有跨图交接的 `hidden_states`、`MTPInfoPool` 和固定输出槽常驻池外。关于这套三图池化底座的更多细节，也可以对照前文 [三图共享内存池 + ZOS 零开销调度](./deepinfer-ascend-950dt-three-graph-zos-source-analysis.md) 一起看。

## 8. 对照 SGLang 主线（DSpark）：同一套算法，两套工程落地路线

如果你同时在跟踪 SGLang 主线（`sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047`），会发现 SGLang 已经把这套面向 DeepSeek-V4.1 的块级草稿与变长验证算法以 DSpark 的名字接进了 `python/sglang/srt/speculative/dspark_components/`，而且在 Ascend NPU 侧也已经给 [ascend_dsv4_backend.py](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L295-L3035) 铺好了 DSpark Ragged Verify 和草稿稀疏元数据通道。把两边源码摆在一起对照，能看到两套引擎在工程取舍上走出了几处很有意思的分叉。

![图 8：DeepInfer DFlash/Varlen MTP 与 SGLang DSpark 架构对照](../../assets/deepinfer-dflash-and-varlen-mtp-source-analysis/08-deepinfer-vs-sglang-dspark.svg)

第一处分叉在主干特征写进草稿缓存的方式。DeepInfer 靠 SWA 环形槽位覆写不变量，直接在 Graph 1 尾声盲写全部验证词的 `main_k`，由 Graph 3 写新草稿时原地覆写被拒脏槽，全程单流完成，没有任何跨步暂存状态。SGLang 的 [dspark_deferred_draft_kv.py](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_deferred_draft_kv.py#L1-L100) 则走了一条更通用但状态机更重的路线（`DeferredDraftKVStore`），在主模型 `logits_pre_hook` 里把特征投影拆到侧流 `_proj_stream` 与 LM Head 并行，只暂存通过验证的 committed 行，再推迟到下一轮草稿图开头由另一条侧流 `_store_stream` 写入缓存（遇到 Eager 模式或请求被撤回还要额外兜底）。DeepInfer 依赖“草稿块长度足以覆写全部被拒槽”的强前提，换来了极简的无状态主路径；SGLang 为了兼容多模型与复杂调度事件，用双侧流加 staging 状态换来了通用性。

第二处分叉在变长验证规划器与异步置信度传递。两边核心数学一致，都是按累积置信度在静态图档位上求吞吐最大，且都要解异步流水线下的 1 步滞后难题。DeepInfer 采用 C++ `MTPVarlen`（启动曲线 + 5000 步双 `multiset` 斜率 + DP 三种同步）配合设备端 TileLang 核 `schedule_mtp_varlen.py`；SGLang 则是 [dspark_planner.py](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L79-L120) 里的 `DSparkVerifyPlanner` 配离线 SPS 代价表（`SpsCostTable`）、STS 置信度温度校准表（`dspark_sts.py`）和重叠调度环形中继 `CONFIDENCE_RELAY_RING_LAG`。离线 SPS/STS 校准表方便做实验消融，而把估算器下沉 C++ 并在线跟踪上下文斜率则更贴近长稳线上环境。

第三处分叉在采样和验收的静态图覆盖面。DeepInfer 的 `TargetSamplingCudaGraphRunner` 从一开始就把 `output_norm`、`lm_head`、锁页位图 `apply_token_bitmask`、`force_topk` 重映射、温度拒绝采样和前缀截断整套录进了 Graph 2，哪怕线上同时开了温度采样、Top-P 和 JSON 结构化输出，依然稳稳走在图内零同步路径上。对照来看，SGLang 的 [dspark_sampling_accept_graph.py](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_sampling_accept_graph.py#L1-L28) 在验证图尾部只默认折叠了贪心验收（`DsparkVerifyEpilogue`），纯温度采样需要另录 `DsparkSamplingAcceptGraph`，一旦请求带有 `top-k`、`top-p`、logit 偏置或语法约束，就会回退到 Eager 验收路径。

第四处差异落在 Ascend NPU 的原生算子完整度上。DeepInfer 为 Ascend 950DT 补齐了整套 TileLang 小算子（`dflash_input_store_tl`、`confidence_head_fused_tl`、`get_fused_dflash_get_input_tl`、`compute_seqlens_q_by_confidence_rates_tl`、`store_mtp_info_tl` 以及 `get_accept_result_tl` / `finalize_sampling_tl`），把整条投机解码从头到尾锁死在无 Host 同步的设备流水里。SGLang 的 Ascend NPU 后端（`ascend_dsv4_backend.py`）已经打通了 DSpark Ragged Verify 和草稿稀疏索引，但像侧流延后提交、复杂采样与结构化位图的全图化，以及 Ascend 原生免排序变长调度核，目前仍以 CUDA 路径为主导，在 NPU 侧还有明显的吸收与对齐空间。

回头再看整篇链路，DeepInfer 把 DFlash 和变长 MTP 塞进 ZOS 与静态图，靠的不是某一个孤立的炫技核函数，而是四条彼此呼应的边界约束：用块级并行干掉串行草稿访存，用环形槽位覆写把缓存更新塞回主图，用“N-2 定大桶 + N-1 分小格”化解 ZOS 时间差，再用三图共享显存池把不同分桶维度的图拼回零气泡流水线。把这四道边界的来龙去脉想透，再回头读任何推理框架的投机解码源码，都会清晰很多。

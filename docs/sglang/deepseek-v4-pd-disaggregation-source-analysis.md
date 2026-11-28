# DeepSeek-V4 PD 分离：首 Token、KV 状态与 Decode 接管

Prefill（P）端算完一整段 Prompt，已经采样出了首枚输出 Token `h`；等 Decode（D）端接过这条请求，第一轮真正送进模型的输入正是 `h`。这里藏着 PD 交接最容易错位一个位置的细节，`h` 的整数 ID 虽然已经确定，但 `h` 自己的 KV 状态此时还没有生成。

想让 D 端从这里无缝往下续写，P 端必须把 Prompt 算好的缓存、辅助状态和 `h` 的 ID 完整交接过去，而接收端也要先预分配目标槽位、等传输落定、再把调度元数据恢复出来。数据传完和模型开算，中间还隔着好几道清晰的交接步骤。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

> 源码固定到 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37`，核对日期为 2026-09-20。主线为 DeepSeek-V4 的 SGLang PD Disaggregation，重点展开 Ascend NPU。是否值得拆分，取决于 P/D 负载差异、Prefill 对 Decode SLO 的干扰、分别形成资源池的流量，以及状态传输成本。

</details>

## 一、拆开 Prefill 与 Decode 的动机和成本

虽然 Prefill 和 Decode 跑的是同一套 Transformer 权重，但单次前向面对的输入矩阵形状完全不同。拿一条 8192 Token 的 Prompt 来说，Prefill 一次要处理的新增输入大致是下面这个规模（实际行数还会随缓存命中、分块和并行切分变化），比单请求普通 Decode 更容易组成大矩阵。

~~~text
Prompt = 8192 tokens

hidden_states
≈ [8192, H]
~~~

而到了普通 Decode，每条请求一轮只多出 1 枚新 Token，哪怕把 32 条活跃请求拼成一批，输入形状也才 `[32, H]`，与此同时每个 Query 还要反复回头读取此前攒下的历史状态。

~~~text
32 requests
×
1 new token

hidden_states
≈ [32, H]
~~~

两类任务对硬件资源的消耗比例和服务指标诉求截然不同。

| 阶段 | 主要工作形态 | Serving 更关心什么 |
| --- | --- | --- |
| Prefill | 一次处理大量新 Token，矩阵计算规模大，Prompt 长度差异明显 | TTFT、Prefill throughput |
| Decode | 大量连续小步迭代，反复读取已有上下文状态 | TPOT、Decode throughput、稳定尾延迟 |

在固定版本的 [PD Disaggregation 文档](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/advanced_features/pd_disaggregation.mdx) 中，合设调度面临的核心矛盾被归结为两条，分别是 Prefill 中断干扰（Prefill interruption）和 DP Attention 负载不均（DP Attention imbalance）。比如一个 Unified Worker 原本正按 `Decode → Decode → Decode → Decode → ...` 的均匀节奏吐字，突然插进来一条长输入，序列立刻变成 `Decode → Decode → 64K Prefill → Decode → Decode`。这条长 Prompt 抢走算力、带宽、通信和调度预算，正在吐字的请求间隔被拉宽，表现出来就是 TPOT 抖动。再叠加 DPA + MoE 时，各 DP shard 之间甚至会出现一边跑长 Prefill、其余几个跑 Decode 的明显偏斜，后面的同步与 MoE 执行也要接着处理这种不平衡。

~~~text
DP0 → long Prefill
DP1 → Decode
DP2 → Decode
DP3 → Decode
~~~

拆成 PD 分离之后，两类工作各自进驻独立资源池。P 池专门围绕长输入做大批次和吞吐优化，D 池专门围绕输出延迟选并发、Graph 和投机参数，两端可以分别定并行度和扩缩容比例。代价则是多出了状态交接、接收端预分配和跨机传输，拆分的隔离收益必须盖过这笔新账才划算。

~~~mermaid
flowchart TD
    R[Requests] --> P[Prefill Pool]
    P -->|state handoff| D[Decode Pool]
    D --> O[Generated Tokens]
~~~

### PD 两端分别配置，收益还要扣掉交接

从固定版本的 [DeepSeek-V4-Flash Ascend Best Practice](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash.mdx) 就能看出两端配置策略的明显分化。官方 1P1D 示例里，两端都指定了 `--disaggregation-transfer-backend ascend`，但 P 端偏向小并发、大 Prefill Token 预算、面向 Prefill 的调度且示例中关闭了 Graph。

~~~text
small prefill concurrency
large prefill token budget
prefill-oriented scheduling
example disables graph
~~~

D 端则截然相反，放宽 `max_running_requests`、打开 Decode Graph 档位、启用投机解码并针对 Decode 做 DeepEP 调优。

~~~text
much larger max_running_requests
decode graph buckets
speculative decoding
decode-oriented DeepEP tuning
~~~

需要说明，这些示例只用来解释两端的取向差异，不是放之四海而皆准的最优参数，本文也没有重跑对应的 Benchmark；真要复用，仍要按自己的输入输出分布、请求压力、缓存命中和网络条件实测 TTFT、TPOT 与吞吐。把 PD 带来的收益和新增成本列在一起对照，会更清醒。

~~~text
PD 收益
────────────────────
Prefill / Decode 独立扩缩
不同 batch policy
不同 graph policy
不同并行与并发策略
资源隔离
降低长 Prefill 对 Decode TPOT 的干扰


PD 成本
────────────────────
state transfer latency
network bandwidth
Decode destination preallocation
bootstrap / metadata coordination
failure / timeout handling
跨 Rank 一致性
更多 observability 与运维复杂度
~~~

请求量不大、P/D 互相干扰轻微时，合设服务反而更简单；只有长输入持续打断 Decode、两端时延目标又互不相容时，拆分才有机会赚回迁移开销。拿一组教学数估个量级，如果要传 2 GiB 状态、有效带宽 40 GiB/s，纯数据搬运的理想下限是 `2 / 40 = 0.05 s`，即 50 ms。真实请求延迟还会叠加上排队、预分配、Bootstrap 和计算依赖（同时部分阶段又可以重叠），绝不能把这几个数机械相加当实测，评估时必须用真实字节数与有效带宽，并确认传输到底有没有落在关键路径上。

把 P 端计算、D 端预分配和传输交接画在同一张图上，整条请求生命周期的汇合点如下。

~~~mermaid
flowchart TD
    R[Request] --> P1[Prefill Sender / Bootstrap]
    R --> D1[Decode Receiver / Prealloc]

    P1 --> P2[Prefill Forward]
    D1 --> D2[Publish destination layout]

    P2 --> T[Generate handoff token]
    D2 --> X[Transfer can start]
    T --> X

    X --> S[Prompt KV + model state + handoff metadata]
    S --> C[Decode transfer commit]

    C --> B[PREBUILT metadata reconstruction]
    B --> H[Relay handoff token]
    H --> D[First real Decode forward]
~~~

## 二、首 Token 与待传输的请求状态

P 端算完 Prefill 后，[`process_batch_result_disagg_prefill()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L723-L962) 从 `result.next_token_ids` 里取出首枚输出，执行 `req.output_ids.append(next_token_id)`，随后才发起最终的 KV 与状态发送，这枚首输出就是所谓的 handoff token。与此同时，[`MetadataBuffers.set_buf()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/utils.py#L288-L571) 把 `req.output_ids[0]` 写进 `self.output_ids[req.metadata_buffer_index][0]`，通过 PD metadata 通道把它递给 D 端。

### handoff Token 已采样，自身 KV 还没生成

这里必须把“在 P 端是输出”和“到 D 端是下一轮输入”分清。查看 D 端为新请求预分配 Prompt 状态长度的 [`DecodePreallocQueue._pre_alloc_fill_len()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode.py#L808-L829)，代码特意减去了一个 1，旁边的注释 `the last output token's KV has not been written yet` 直接点明了原因。

~~~python
return len(req.origin_input_ids) + max(len(req.output_ids) - 1, 0)
~~~

设 Prompt 长度为 `N`（下标 `0...N-1`，图中最后下标 `n` 对应 `N=n+1`），P 端算完这段 Prompt 并采样出位于位置 `N` 的 `h`。此时传给 D 端的是已经算好的 Prompt 持久状态、handoff ID 以及必要的辅助 metadata，待传 KV 里**并不包含 `h`**。

~~~text
Prefill 已完成：

Prompt tokens:
t0 t1 t2 ... tn

Prompt KV/state:
✓  ✓  ✓      ✓

Prefill sampled:
handoff_token = h

h 的 KV:
尚未计算
~~~

等 D 端跑第一轮真实 Decode 时，才会把 `h` 当作输入送进模型，读取已经传过来的 `0...N-1` 历史，算出并写入位置 `N` 的 KV 与状态，再预测下一枚 Token（以上针对正常 fresh handoff，rebootstrap 恢复另有长度规则）。这样 Prompt 无需重算，而 `h` 的状态也在正确的位置自然补齐。

## 三、Bootstrap 与目标资源预分配

既然要把 KV 从 P 发到 D，发送前当然得先知道 D 端的目标页在哪，但“发送要等目标页”并不等于“P 端计算也必须干等”。下面这种完全串行的理解，其实覆盖不了所有配置。

~~~text
Decode 完成全部 prealloc
        ↓
Prefill 才允许开始计算
~~~

Bootstrap 阶段负责在两端之间交换请求身份和目标页布局。普通路径按就绪状态顺序推进，而开启 optimistic prefill 后，P 端可以先动手算 Prompt，等目标端准备好再把结果发过去。

### 两边先各自建立 Sender / Receiver

请求落到 P 端后先进入 `PrefillBootstrapQueue`，由 [`PrefillBootstrapQueue.create_sender()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L349-L418) 建出 `KVSender`，同时打上 `req.pending_bootstrap = True` 标记，表示握手还在进行。

~~~python
req.disagg_kv_sender = kv_sender_class(
    mgr=self.kv_manager,
    bootstrap_addr=...,
    bootstrap_room=req.bootstrap_room,
    # 其余参数省略
)
req.pending_bootstrap = True
~~~

几乎同时，D 端在 [`DecodePreallocQueue.add()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode.py#L673-L785) 中创建对应的 `KVReceiver` 并把请求加入预分配队列。

~~~python
kv_receiver = kv_receiver_class(
    mgr=self.kv_manager,
    bootstrap_addr=_bootstrap_addr(req),
    bootstrap_room=req.bootstrap_room,
)
~~~

随后 D 端本地分配器依次留出请求记录行、目标 KV / 状态槽位以及 metadata 槽位。

~~~text
allocate req_pool row
allocate destination KV/state slots
allocate metadata slot
~~~

分好之后，D 端通过 `send_metadata(...)` 把目标页索引等信息发布出去，`pop_preallocated()` 收尾后请求转入 `DecodeTransferQueue` 等待数据落盘。要注意，此时目标槽位虽然划出来了，里面的数值要等传输完成才算数。

### Prefill 正常路径等到 WaitingForInput 再 finalize bootstrap

P 端持续轮询 Sender，一旦收到 `KVPoll.WaitingForInput`，就说明已经拿到了 D 端发来的可用目标 metadata。等本地 metadata buffer 也拿到槽位后，[`finalize_bootstrap()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L386-L406) 初始化 Sender 并清掉 `pending_bootstrap`。

~~~python
decode_prefix_len = req.disagg_kv_sender.pop_decode_prefix_len()
...
req.disagg_kv_sender.init(num_pages, req.metadata_buffer_index)
req.pending_bootstrap = False
~~~

P 和 D 各自管理本地的显存页池，两边不需要凑出相同的物理页号，只需按逻辑状态区间建立起源页到目标页的一一映射。

~~~text
Prefill                    Decode

physical page 100  ─────► physical page 501
physical page 101  ─────► physical page 803
physical page 102  ─────► physical page 804
~~~

源端的物理页 100 传进目标端的物理页 501 完全合法，只要逻辑区间和请求身份对齐，物理 page ID 各管各的。

<a id="optimistic-prefill-prealloc"></a>

### Optimistic Prefill 先算，再等目标位置

在 `pop_bootstrapped()` 里还留了一条提前开算的分支。只要重试次数还没超出 `optimistic_prefill_attempts`，即便轮询状态还是 `KVPoll.Bootstrapping`，P 端也可以先把 Prompt 算起来。

~~~python
elif poll == KVPoll.Bootstrapping:
    if req.prefill_attempt_count < optimistic_prefill_attempts:
        ...
        bootstrapped_reqs.append(req)
~~~

如果 P 端动作够快，算完时 D 端还没把目标页地址报过来，这条请求就会带着 `req.pending_bootstrap` 停在 `Prefill Inflight Queue` 里暂存。

~~~python
if req.pending_bootstrap:
    # Parked: prefill finished before bootstrap completed.
~~~

等 Sender 终于变成 `WaitingForInput`，[`process_disagg_prefill_inflight_queue()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L965-L1035) 再补做 `finalize_bootstrap()` 并发出最后一段 KV。提前计算省掉的是空等时间，源端缓存依然要保到目标就绪才允许释放，资源准备一步都没少。两条路径的对比非常直观。

| 路径 | Prefill 何时进入计算 | 传输前要满足什么 |
| --- | --- | --- |
| 普通 Bootstrap | 按正常就绪状态进入 | Sender 完成 Bootstrap，取得目标布局 |
| Optimistic Prefill | 在允许的尝试次数内提前计算 | 若目标尚未就绪，停留 Inflight 等待完成 Bootstrap |

无论走哪条路，真正发数据之前，源页和目标页的映射都必须建好。

## 四、传输完成后，Decode 怎样接管

Prefill 算到最后一个 chunk 时，[`_send_kv_chunk()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L1302-L1495) 先把 handoff metadata 填进 `MetadataBuffers`，备齐 state indices，再按当前请求的待传页调用 `send()`。

~~~python
if last_chunk:
    self.disagg_metadata_buffers.set_buf(req)
    ...

req.disagg_kv_sender.send(
    page_indices,
    send_state_indices,
    num_kv_tokens=...
)
~~~

发完调用返回，并不代表 D 端已经接住了请求。P 端还得在 Inflight Queue 里继续轮询，等所有相关 Rank 对成功终态达成一致后，才会安全释放本地缓存持有（如果失败则走对应的异常清理）。

另一头，D 端的 `DecodeTransferQueue` 确认 Receiver 接收成功后，调用 [`_commit_transfer_to_req()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode.py#L2215-L2350) 把传输过来的元数据落回本地 `Req`，包括由 P 端生成的 handoff output Token、缓存命中记账、logprob、采样参数、bootstrap 身份，以及启用投机解码时附带的 hidden / top-k 状态。

### PREBUILT 重建请求元数据与输出状态

提交完元数据的请求先落进 D 端的 waiting queue，接着由 [`_get_new_prebuilt_batch()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode.py#L2822-L2900) 组成 `ScheduleBatch`，走一遍 `PREBUILT` 流程。

~~~python
new_batch.prepare_for_prebuilt()
...
new_batch.process_prebuilt(self.future_map)
~~~

在 [`ScheduleBatchDisaggregationDecodeMixin.prepare_for_prebuilt()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py) 中，代码把 `req_pool_indices`、`seq_lens`、`prefix_lens`、`extend_lens`、`out_cache_loc` 和 `sampling_info` 等调度字段逐一复原。源码注释明确提醒 `PREBUILT never enters a model forward.`，已经收齐的 Prompt 状态绝不会在这里再进模型重算。随后 `process_prebuilt()` 取出 `req.output_ids[-1]`（即 P 交接过来的最后一枚输出），普通非投机路径把它塞进 `FutureMap` relay，留给下一轮真实 Decode 直接提取作为 `input_ids`。

~~~python
future_map.stash(
    self.req_pool_indices,
    RelayPayload(bonus_tokens=last_tokens_tensor),
)
~~~

整个 D 端接管的状态流转如下。

~~~mermaid
flowchart TD
    A[DecodePreallocQueue]
    A --> B[Destination KV/state allocated]
    B --> C[DecodeTransferQueue]
    C --> D{Transfer complete?}
    D -->|No| C
    D -->|Yes| E[Commit handoff metadata]
    E --> F[Decode Waiting Queue]
    F --> G[PREBUILT]
    G --> H[Restore seq / cache / sampling metadata]
    H --> I[Relay handoff token]
    I --> J[Merge into Running Batch]
    J --> K[First real Decode forward]
~~~

所以 `PREBUILT` 完成，只说明 D 端把调度元数据和 handoff 输入接上了轨，它自己既不调模型也不生成新 Token；`h` 的真正计算和缓存写入，要等到并入 Running Batch 后的第一轮真实 Decode forward。

## 五、DeepSeek-V4 的 KV 与辅助状态

对普通 MHA 模型来说，PD 传完一份 KV Cache 就差不多结束了；但放到 DeepSeek-V4 上，[`DSV4NPUTokenToKVPool`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py) 里除了 Attention 历史，还存着继续推进压缩和索引所需的辅助状态。它们有的按页寻址、有的按请求寻址，在 PD 协议上必须按各自的注册组件精准配对。

### C4 主数据走 main PD buffer

`DSV4NPUTokenToKVPool.get_contiguous_buf_infos()` 返回 C4 KV、C4 indexer K 和 C4 index scale，这三块沿用完整的 KV page ID 寻址，经由 main KV transfer component 交接。

### SWA KV 是独立 state component

[`setup_state_kv_args()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/utils.py#L1313-L1612) 会为 `BaseSWAKVPool` 注册 `StateType.SWA`。在 NPU DSV4 路径中，`get_state_buf_infos()` 总是先把 SWA KV buffer 放进来，走独立的 State Buffer 传输。

<a id="c4-compression-state-a3-a5-wire-layout"></a>

### C4 压缩状态在 A3 与 A5 上怎样传输

到了 C4 压缩状态，A3 和 A5 两种布局的 wire 归属出现了分叉。在 pre-A5 / explicit-location 路径（包含这里的 A3 语义）下，SWA KV 后面直接跟着 C4 Attention 和 C4 Indexer 两份 compression state，它们共用 SWA 的 page/state 索引语义，一起打包注册在 `StateType.SWA` 里。而在 A5 / CYCLE cache 路径下，由于采用了 request-local ring ownership，C4 state 被从 SWA component 里拆了出来，单独注册为 [`AscendStateType.DSV4_C4_STATE`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/ascend/conn.py#L24-L34)。收发两端的组件列表会随硬件与缓存布局改变，不能写死成一套。

### C128 KV 和 C128 request state 也是两件事

C128 同样一分为二。`token_to_kv_pool.get_c128_kv_buf_infos()` 提供的 C128 KV 保存的是已经压缩成形的历史，注册为 `AscendStateType.DSV4_C128`；而为了在 D 端继续把新生成的 Token 压进下一个 128 块，请求级的中间状态另由 `get_request_state_buf_infos()` 提供，注册为 `StateType.DSV4_REQUEST_STATE`。固定文档里，这份 request state 包含 C128 raw-token ring / online row（也可随配置带上其他 request-scoped pending state），它与 C128 KV 走的是不同的 Buffer 和索引，缺了它 D 端就没法接着往下压缩。

<a id="speculative-decode-wire-contract"></a>

### 投机生成还需交接 Draft 状态

如果 Target 和 Draft 都使用 DeepSeek-V4 pool，`setup_state_kv_args()` 还会校验 Draft NextN 层必须为 SWA-only，并把 Draft SWA buffers 注册成独立的 positional component。同时 Prefill metadata 也可能携带 `topk_p`、`topk_index`、`hidden_states` 以及 DSA top-k indices，供 D 端启动投机生成。

把这些组件收进一张 wire 角色表，就能直观看出为什么“只传完一块主 KV Buffer”远远不够。

| 组件 | 当前 PD wire 角色 |
| --- | --- |
| C4 KV + indexer K/scale | main KV buffers |
| SWA KV | `StateType.SWA` |
| C4 attention/indexer compression state，A3/pre-A5 | 随 `StateType.SWA` |
| C4 compression state，A5/CYCLE | `AscendStateType.DSV4_C4_STATE` |
| C128 KV | `AscendStateType.DSV4_C128` |
| request-scoped C128/compressed state | `StateType.DSV4_REQUEST_STATE` |
| DSpark/NextN Draft SWA（适用配置） | 独立 Draft SWA state component |

## 六、Ascend 传输组件怎样分工

再往下潜一层看通信栈。在 [`TransferBackend / get_kv_class()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/utils.py#L579-L698) 中，SGLang 枚举了五种 PD backend，并按名字解析出对应的 `KVManager`、`KVSender`、`KVReceiver` 和 `BootstrapServer`。

~~~python
class TransferBackend(Enum):
    MOONCAKE = "mooncake"
    MORI = "mori"
    NIXL = "nixl"
    ASCEND = "ascend"
    FAKE = "fake"
~~~

读 Ascend 传输代码时别被类名绕晕，[`AscendKVManager`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/ascend/conn.py) 等四个类直接继承了 Mooncake 同名类，以此复用上层的控制流和 Sender/Receiver 协议框架。

~~~python
class AscendKVManager(MooncakeKVManager):
    ...

class AscendKVSender(MooncakeKVSender):
    pass

class AscendKVReceiver(MooncakeKVReceiver):
    pass

class AscendKVBootstrapServer(MooncakeKVBootstrapServer):
    pass
~~~

真正决定底层怎么搬数据的，是 `AscendKVManager.init_engine()` 里构造出来的 [`AscendTransferEngine`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/ascend/transfer_engine.py#L26-L111)。它表面沿用了 [`MooncakeTransferEngine`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py) 的 register / transfer 封装接口，内部却把 `self.engine` 替换成了 `memfabric_hybrid.TransferEngine()`，并在初始化时传入 `ASCEND_MF_STORE_URL`、P/D 角色、NPU ID 与传输协议。从调度层一路落到硬件链路，实际经过的组件如下。

~~~mermaid
flowchart TD
    S[Prefill/Decode Scheduler]
    S --> K[AscendKVSender / Receiver]
    K --> M[AscendKVManager]
    M --> A[AscendTransferEngine]
    A --> F[memfabric_hybrid.TransferEngine]
    F --> X[SDMA or device_rdma]
~~~

底层传输协议默认选 `sdma`。当环境变量设为 `ASCEND_MF_TRANSFER_PROTOCOL=device_rdma` 时，代码会先探查当前安装的 MemFabric 是否支持该协议，不支持就打告警并回退到 SDMA，因此实际走了哪条链路务必去初始化日志里核实。另外在启用 `device_rdma` 时，MemFabric 初始化前会先在 NPU world 上做一次 `all_gather` 提前拉起 HCCL，避免与 RDMA 初始化冲突；这次 collective 只做初始化协调，后面的 PD Payload 依然全权交给传输引擎按选定协议搬运。

还有一个容易漏掉的部署硬约束。固定版本的 [Ascend Support Features](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx) 明确要求在 NPU 上跑 PD 时显式传入 `--disaggregation-transfer-backend ascend`，因为全局默认值依然是 NPU 不支持的 `mooncake`。

回头看整条交接链，D 端接住的是 P 端算好的 Prompt 持久状态，起点则是那枚尚未生成 KV 的 handoff Token `h`。对于 DeepSeek-V4，除了主 KV 之外，SWA、C4/C128 压缩历史、请求级中间状态和 Draft 状态都得按各自路径严密接上，这些数据搬运与状态重建，共同构成了评估 PD 分离时绕不开的真实交接成本。

### 源码阅读入口

| 目标 | 固定版本入口 |
| --- | --- |
| PD 官方说明 | [`pd_disaggregation.mdx`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/advanced_features/pd_disaggregation.mdx) |
| P/D Mode 与 Transfer Backend | [`disaggregation/utils.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/utils.py) |
| Prefill Bootstrap / Sender | [`PrefillBootstrapQueue`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L145-L545) |
| Prefill 结果与 handoff token | [`process_batch_result_disagg_prefill()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L723-L962) |
| Prefill KV/state send | [`_send_kv_chunk()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/prefill.py#L1302-L1495) |
| Decode Receiver / Preallocation | [`DecodePreallocQueue`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode.py) |
| Transfer commit | [`_commit_transfer_to_req()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode.py#L2215-L2350) |
| PREBUILT metadata reconstruction | [`decode_schedule_batch_mixin.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py) |
| Decode PD Scheduler | [`SchedulerDisaggregationDecodeMixin`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/decode.py#L2625-L2900) |
| DeepSeek-V4 generic KV/state registration | [`setup_state_kv_args()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/utils.py#L1313-L1612) |
| Ascend DSV4 Pool | [`DSV4NPUTokenToKVPool`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py) |
| Ascend DSV4 state payload | [`dsv4_common_hooks.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_common_hooks.py) |
| Ascend KV protocol classes | [`ascend/conn.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/ascend/conn.py) |
| Ascend MemFabric engine | [`AscendTransferEngine`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/disaggregation/ascend/transfer_engine.py) |
| DeepSeek-V4 Ascend Tutorial | [`deepseek_v4_flash.mdx`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx) |
| DeepSeek-V4 Ascend Best Practice | [`best-practices/deepseek_v4_flash.mdx`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash.mdx) |

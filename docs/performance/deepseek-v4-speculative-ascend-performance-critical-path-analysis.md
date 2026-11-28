# Ascend 910C 投机解码：Graph、多流与通信的执行依赖

假设当前有 5 条活跃请求，每条做 3 行 Verify，真实工作量是 15 行；但 Graph 只能向上匹配到请求档位 `bucket=8`，实际送进 NPU 执行的变成了 24 行。Graph 帮我们省掉了 Python 和算子提交开销，同时也多算了 9 行填充。这笔买卖到底划不划算，单看某一项都没法下结论，最终只能看完整一轮投机周期的总耗时是短了还是长了。

在 Ascend 910C 上跑 DeepSeek-V4 的 EAGLE / NextN 投机解码时，除了 Graph，同一轮周期里还交织着 Plan Stream、层内多流和 DeepEP 异步通信。它们分别管着“一次捕获多少活”“哪些准备能提前跑”和“通信等待能推迟到哪”。下面我们顺着真实源码调用，把每个分支汇合点一一拆开，看候选、metadata 和专家输出到底在哪里被消费。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37`，核对日期为 2026-09-21。主线为 V4、EAGLE/NextN、Ascend 910C、dsv4。图根据 Stream、Event、Wait、Graph 调用表达依赖，时长和重叠比例需与设备时间线对照。

</details>

## 一、Graph、Stream 与通信各自负责什么

先把这几套并行和固化机制在单轮周期里的分工摆到同一张表里。捕获范围决定一次 Replay 打包了多少活，而 `wait` 插在哪里决定了这些活还能和谁真正并发。

| 机制 | 本文对应的执行方式 |
| --- | --- |
| Draft Graph | 捕获完整 `draft_forward()`，执行 `num_steps - 1` 次 NextN Forward |
| Verify Graph | 按请求数选择档位，每请求保留固定 Verify 宽度 |
| Plan Stream | Verify Prep 等待 Draft；Draft-Extend Prep 可与已提交的主流尾部重叠 |
| Target 多流 | 重叠 Q、KV 与 Indexer 等独立工作；NextN 未接入这组 alt streams |
| DeepEP 异步通信 | 分开发起与等待，在中间安排独立计算 |
| Draft-Extend Graph | 用重复启动成本的节省，交换捕获与 workspace 内存开销 |

把它们放回一轮稳态投机解码的调用顺序里，整体骨架如下。

```text
上一轮 confirmed state
        │
        ▼
Draft Graph
(num_steps - 1 次 NextN forward)
        │
        ▼
Verify Planning
        │
        ▼
Target Verify Graph
        │
        ▼
Accept / Commit
        │
        ├──────── Draft-Extend Planning
        │           可与 main-stream tail overlap
        ▼
Draft Extend Forward / Graph
        │
        ▼
下一轮 candidate1
```

从 Draft 一路往后追，只有盯紧每一个分支汇合处的等待，才能判断究竟还有多少时间暴露在关键路径上。

## 二、Draft Graph 捕获哪些 NextN Forward

在 NPU 侧，Draft 阶段的图捕获由 [`EAGLEDraftNpuGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/graph_runner/eagle_draft_npu_graph_runner.py) 承接。虽然它继承自通用 CUDA Runner，底层实际调用的是 `torch.npu.NPUGraph`，捕获入口位于 [`EAGLEDraftCudaGraphRunner.capture_one_shape()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py)，一次 Replay 覆盖的是完整的 `draft_forward()` 调用。

```python
def run_once():
    ...
    ret = self.eagle_worker.draft_forward(
        forward_batch
    )
    ...
    return ret
```

### `draft_forward()` 的 NextN Forward 次数

点进 [`EagleDraftWorker.draft_forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L778-L951) 看 rollout 循环，会发现模型调用次数比步数少一次。循环每次先从已有输出里挑候选，到了最后一次迭代选完就直接 `break`，不再发起新一轮模型前向。

```python
for i in range(self.speculative_num_steps):
    ...
    select_top_k_tokens(...)

    if i == self.speculative_num_steps - 1:
        break

    logits_output = self.draft_runner.forward(
        forward_batch
    ).logits_output
```

因此整个 Draft Graph 内部实际只包含 `speculative_num_steps - 1` 次 NextN forward。第一枚候选早已在上一轮末尾的 Draft Extend 里算出来了，它的计算开销落在当前 Draft Graph 之前。举个具体例子，配置 `num_steps=2, topk=1, num_draft_tokens=3` 时，Replay 之前手里已经有 `candidate1`，Graph 内部只需再跑 1 次 NextN 产出 `candidate2`；如果 `num_steps=3`，Graph 内部就顺次跑 2 次 NextN 生成 `candidate2` 和 `candidate3`。

| num_steps | Graph 内候选阶段数 | Graph 内 NextN Forward 次数 |
| ---: | ---: | ---: |
| 2 | 2 | 1 |
| 3 | 3 | 2 |

候选阶段数永远比本轮模型前向多 1，差出来的正是已经传入的 seed。

<a id="draft-graph"></a>

### Draft Decode 的逐请求宽度

每条请求在 Draft Decode 里占几行，由 [`resolve_num_tokens_per_req()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L90-L119) 在 `phase="draft_decode"` 时直接返回 `speculative_eagle_topk`。当 `topk=1` 时，每次 NextN 只替每条请求算 1 行，在 Graph 内串行推进 `num_steps - 1` 次。因为 NextN 本身计算很轻，Python 调度、算子 launch 和 metadata 准备这类固定开销显得格外突出，把整个小循环打包进一次 Replay 就是为了压掉这部分提交成本，具体能省下多少仍需回到设备时间线上实测。

<a id="grapheager"></a>

### TP 组内协调 Graph 与 Eager 路由

在特定的 DSA IndexShare+DPA 分支里，各 Rank 不能各自决定走 Graph 还是回退 Eager，而是要把本地的 `can_run_graph` 和 `seed_ready` 判定在 model TP 组内做一次 `MIN` 归约。

```python
torch.distributed.all_reduce(
    decision,
    op=MIN,
    group=tp_group,
)
```

道理很直接，Draft 内部依然会跑 TP / EP collective；如果同一轮前向里 Rank0 走了 Graph 而 Rank1 走了 Eager，两边的通信次序就可能错位，因此执行路径本身也必须全组对齐。

## 三、Verify Graph 的 Batch Bucket 与 Token 宽度

Draft 算完后，Target 验证进入通用的 [`NPUGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py)。初始化时，它通过 [`ModelRunner.decode_num_tokens_per_req()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/model_runner.py#L825-L846) 与 [`resolve_num_tokens_per_req()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L90-L119) 确定每条请求的静态宽度，普通 EAGLE Target 直接取 `speculative_num_draft_tokens`。

```python
self.captured_req_width = model_runner.decode_num_tokens_per_req(
    num_draft_tokens=...
)
```

设定 `num_draft_tokens=3` 后，每条请求在 Verify 阶段就固定占 3 行。

<a id="eagle-ragged-verify"></a>

### EAGLE 使用固定 Verify 窗口

普通 EAGLE 和 DSpark Ragged 在 [`spec_info.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_info.py#L160-L164) 的能力判断处分道。

```python
return self.is_dspark()
```

普通 EAGLE 不走 ragged 变长路径，每条请求仍按完整宽度执行 `num_draft_tokens` 行。哪怕 Req0、Req1、Req2 最终分别只接受了 2、3、1 行，也改变不了已经算完的固定窗口，接受长度是在 Verify 之后才得出来的，用来指导后面的提交。

<a id="eagle-graph-request-batch-size-bucket"></a>

### EAGLE Graph 按请求数选 bucket

看 [`DecodeCudaGraphRunner.load_batch()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py) 的 non-ragged 逻辑，Graph 档位先按请求数向上对齐，再乘以固定的每请求宽度。

```python
raw_num_token = raw_bs * captured_req_width

bs = _pad_to_bucket(
    raw_bs,
    capture_bs,
)

padded_num_tokens = bs * captured_req_width
```

回到开头的例子，`raw_bs=5`、`num_draft_tokens=3`，捕获档位只有 `1、2、4、8`。真实验证需要 `5 × 3 = 15` 行，向上落进 `bucket=8` 后，NPU 实际要执行 `8 × 3 = 24` 行，多出 9 行 padding。Graph 省下来的提交开销，必须盖过这 9 行的计算成本才合算。

<a id="dp-attention-admission-rank-raw_bs"></a>

### DP Attention 使用参与者中的最大请求数

在需要 MLP TP gather 的 DP Attention 场景下，各 Rank 不能只看自己手里的请求数，admission 会统一取相关 Attention-DP 组里原始请求数的最大值。

```python
cuda_graph_bs = max(
    forward_batch.original_global_num_tokens_cpu
)
```

各参与者依据这个全局最大值挑出几何尺寸兼容的 bucket，因此这批 padding 除了凑图档位，还承担了让 captured collective 跨 Rank 对齐形状的作用。算总 Token 行数时记住顺序，先找相关 DP 的最大请求数，再向上选 Capture bucket，最后乘一次固定 Verify Width 就够了（bucket 已经是对齐后的请求数，不要重复乘最大请求数）。

<a id="-cuda-graph-bs-decode-request-bucket-eagle-verify-token-bucket"></a>

### cuda-graph-bs-decode 配置请求槽位

固定版本的 best-practice 里能看到 `--cuda-graph-bs-decode 1 2 4 8`，也有 `1 2 4 8 10`。在普通 EAGLE 下，这串数字代表的是请求 bucket 槽位，宽度为 3 时，实际落到矩阵上的 Token 行数是 `bucket_bs × 3`。支持 DSpark Ragged 的路径则改按 `graph_num_tokens` 档位挑选，具体设备支持范围可对照对应专题。

## 四、Plan Stream 与计算的依赖关系

打开 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1` 后，[`get_plan_stream()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L1132-L1140) 会通过 `torch.get_device_module(device).Stream()` 建出一条独立的 Plan Stream，专门承接阶段衔接时的规划与 metadata 准备。独立流只负责提供并发跑道，真正框定并发边界的，是入口和出口处插入的 `wait_stream`。

### Verify Planning 等待 Draft 结果

在 [`run_eagle_verify()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L462-L675) 里，Verify Planning 要读取刚刚算完的 Draft Tree metadata，必须等 Draft frontier 落地，因此进 `plan_stream_ctx` 之前先记下 `fwd_stream = current_stream()` 并显式等待它。

```python
with plan_stream_ctx:
    plan_stream.wait_stream(
        fwd_stream
    )

    eagle_prepare_for_verify(...)
```

等规划跑完，主流再反过来等 `plan_stream`，然后才放行 Target Verify。

```python
current_stream().wait_stream(
    plan_stream
)
```

两道 `wait` 一夹，这条路径在设备上的执行顺序依然是严格串行的 `Draft → Verify Plan → Target Verify`，Draft 计算与 Verify Prep 之间不存在设备重叠。在这里，Plan Stream 的价值在于把规划工作独立组织起来、理清 metadata 交接，并靠流间同步避免不必要的 Host 阻塞，并没有神奇地消除 Draft 到 Target 的数据依赖。

<a id="draft-extend-planning-overlap"></a>

### Draft-Extend Planning 可以提前开始

Verify 之后的 Draft Extend 则打开了一段真正可重叠的窗口。在 [`_draft_extend_for_decode()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py) 里，代码先准备好输入、`select_index` 以及在主流上做完 `next_token_ids = batch_result.next_token_ids.to(torch.int64)`（避免在计划流引入额外跨流同步或 data race），随后切进 `plan_stream_ctx` 时，**前面并没有插 `plan_stream.wait_stream(current_stream)`**。

```python
with self.plan_stream_ctx:
    forward_batch = prepare_for_draft_extend(...)
```

因为 Python 提交是异步的，此时主流上刚入队的 Verify / Accept 尾部算子很可能还在 NPU 上跑着；只要 `prepare_for_draft_extend()` 不去读取尚未就绪的张量值，它就可以和主流尾部在设备上并发推进，直到真正启动 Extend 模型前，主流再执行一次汇合等待。

```python
current_stream().wait_stream(
    self.plan_stream
)
```

把两处规划的同步点放到同一张表里，差异就很直观。

| 规划阶段 | 开始前等待 | 模型执行前等待 | 可重叠的部分 |
| --- | --- | --- | --- |
| Verify Prep | Plan 等 Draft 所在流 | Target 等 Plan | 此路径的 Draft compute 与 Verify Prep 串行 |
| Draft-Extend Prep | 此处没有先等主流尾部 | Extend 等 Plan 与所需结果 | 可能与已提交的 Verify/Accept 主流尾部并发 |

需要留心，代码里的 `wait` 只界定了“允许并发的上限”，设备上到底重叠了多少微秒，还得对照 NPU 时间线实测。

## 五、Target 与 Draft 的多流路径

和跨阶段的 Plan Stream 不同，`SGLANG_NPU_USE_MULTI_STREAM=1` 管的是单个模型层内部的并发。Target 模型在 [`DeepseekV4Model.__init__()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py) 开启该开关后，会初始化一组 `alt_streams` 传给各个 Decoder Layer；真正走到 [DeepSeek-V4 Attention forward](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py) 时，还要过五道准入条件。

```python
_is_npu
and SGLANG_NPU_USE_MULTI_STREAM
and self.alt_streams is not None
and x.shape[0] <= self._multi_stream_bs_limit
and not forward_batch.forward_mode
    .is_extend_or_draft_extend_or_mixed()
```

### TARGET_VERIFY 通过这层模式判断

看最后一行模式判断时容易被命名骗过去。在 [`ForwardMode`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/forward_batch_info.py#L176-L275) 定义里，`is_extend()` 把 `TARGET_VERIFY` 归进了 extend 家族，但多流准入实际调的是 `is_extend_or_draft_extend_or_mixed()`，而且默认参数 `include_draft_extend_v2 = False`。结果就是这一关排除了 `EXTEND`、`MIXED` 和 `SPLIT_PREFILL`，却把 `TARGET_VERIFY` 放行了。因此 Target 的 `DECODE` 和 `TARGET_VERIFY` 都能过模式关，能否真正进多流再看环境、行数上限和层条件。

<a id="draft_extend_v2-helper-nextn-alt-streams"></a>

### NextN 没有传入 alt_streams

按上面的模式 helper，`DRAFT_EXTEND_V2` 默认其实也没被挡住，但别忘了准入条件里还有一句 `self.alt_streams is not None`。翻开 [`deepseek_v4_nextn.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4_nextn.py#L97-L105) 创建唯一那层 Decoder 的代码，它直接写死了 `alt_streams=None`。

```python
self.decoder = DeepseekV4DecoderLayer(
    ...,
    alt_streams=None,
    ...
)
```

正因如此，这份 NextN 无论在 Draft Decode 还是 Draft Extend 阶段，都不会走进 Target 的层内多流路径。各阶段的可达性对照如下。

| Phase | ForwardMode | Model | Attention NPU Multi-Stream |
| --- | --- | --- | --- |
| 普通 Target Decode | `DECODE` | Target | **可达**，还需 env / token rows / layer 条件满足 |
| EAGLE Target Verify | `TARGET_VERIFY` | Target | **可达** |
| EAGLE Draft Decode | `DECODE` | NextN | **不可达**，NextN decoder 的 `alt_streams=None` |
| EAGLE Draft Extend | `DRAFT_EXTEND_V2` | NextN | **不可达**，同上 |
| 普通 Prefill | `EXTEND` | Target | 该 NPU Attention Multi-Stream path 被 mode 条件排除 |

### Target 多流中的独立计算分支

满足条件进入 [`_forward_prepare_multi_stream_npu()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L1537-L1635) 后，Target 把 Attention 之前的准备工作拆到三条流上并发推进。

| 流 | 工作 |
| --- | --- |
| `stream_kv` | KV projection、Norm、RoPE、KV cache store |
| `stream_q` | Q projection、RMSNorm、RoPE |
| current stream | Indexer / Compressor |

三路算完后在进入 Attention 之前同步汇合。

```python
current_stream.wait_stream(stream_kv)
current_stream.wait_stream(stream_q)
```

理想情况下，整段准备耗时接近最长那条分支，而不是三条流的 duration 直接相加。

```text
T_prepare
≈
T_prefix
+
max(
  T_Q,
  T_KV,
  T_indexer/compressor
)
```

不过硬件资源不是无限的，实际重叠度会受 Cube / Vector 单元竞争、HBM 带宽、occupancy、CANN 调度与输入行数影响，必须量出三条分支各自的起止时刻和 join 点，才能看清汇合处究竟在等谁。另有一处上限值得记牢，固定版本的非 Blackwell 分支把 row limit 设在 `64`，判断对象是当前张量的 `x.shape[0]`，和调度层的 `max_running_requests` 不是同一个数。

## 六、DeepEP 从异步 Launch 到等待结果

Verify 阶段的 MoE 按官方 recipe 配置了 `--moe-a2a-backend deepep` 与 `--deepep-mode auto`，在 [`fused_moe_triton/layer.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/fused_moe_triton/layer.py) 里创建 Dispatcher 时会传入 `async_finish=True` 和 `return_recv_hook=True`。核心逻辑不变，Routed Expert GEMM 必须等 Dispatch 把 Token 送到手里才能开算；异步 launch 只是把“发起通信”和“等待接收”拆成两步，把中间那段空档腾给互不依赖的计算。

<a id="normal-deepep-launch-expert-wait"></a>

### Normal DeepEP 在专家消费前等待

在 [`_DeepEPDispatcherImplNormal`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L537-L735) 中，Dispatch 先在 Comm Stream 上异步发出，把等待留到 `dispatch_b` 交给专家消费之前。

```python
previous_event = Buffer.capture()

buffer.dispatch(
    ...,
    async_finish=True,
    allocate_on_comm_stream=True,
)
```

到了 `dispatch_b` 这一步，再通过 `event.current_stream_wait()` 确认数据已经到齐。后面的 Combine 如法炮制，同样先异步发起，再在下游隐藏状态消费者读取前做 `event.current_stream_wait()`。只要两次调用之间塞进了独立计算，就有机会把一部分通信延迟盖住。

<a id="shared-expert-branch"></a>

### Shared Expert 可独立于 routed 路径计算

最常见用来填这段空档的就是未融合的 Shared Expert。在 [`DeepseekV2MoE.forward_deepep()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v2.py#L1418-L1665) 里，Shared Expert 被放进 `alt_stream` 独立执行，而主路径同时推进 TopK、Dispatch、Routed Experts 和 Combine，直到最后两边输出相加前才汇合等待。

```python
self.alt_stream.wait_stream(
    current_stream
)

with alt_stream:
    shared_output = _forward_shared_experts(...)
```

两路在时间线上的重叠关系大致如下。

```text
Routed path
Router
  ↓
Dispatch ───────── Expert ───── Combine
██████████████████████████████████████

Shared side stream
Shared Expert
████████████████
```

分析这类时间线时，不要只盯着 DeepEP 的总耗时，要把通信总长和汇合点暴露出来的等待一起量，后者才反映究竟有多少通信没被 Shared Expert 盖住。

<a id="low-latency-deepeprecv_hook-wait-consumer-boundary"></a>

### Low-Latency DeepEP 在 recv_hook 消费接收结果

走到 [`_DeepEPDispatcherImplLowLatency`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py) 路径，接口换成了返回 event 与 `recv_hook`。

```python
buffer.low_latency_dispatch(
    ...,
    async_finish=False,
    return_recv_hook=True,
)
```

外层依次跑完 `dispatch_a()`、`deepep_dispatch_hooks` 和 `dispatch_b()`，直到 `dispatch_b` 才真正调用 `hook()` 等待接收完成并交出输入。从发起 dispatch 到调用 `recv_hook()` 之间的空档，正是 SBO 插入 Shared Expert 这类独立工作的位置；Combine 侧的 `overlap_args` 也能按同样思路协调 overlap stream，但终点一样要 join。

<a id="exposed-communication-total-communication"></a>

### DeepEP 汇合点的通信等待

把通信耗时 `T_comm` 和这段空档里塞进去的独立计算 `T_independent` 放在一起，暴露在关键路径上的等待近似为下面这个式子。

```text
T_exposed_comm
=
max(
  0,
  T_comm - T_independent
)
```

如果刚异步发起就立刻掉头等待，`T_independent = 0`，暴露出来的耗时基本等于全部 `T_comm`。异步接口本身不加速网络，它到底值不值，全看中间成功覆盖掉了多少等待。

## 七、Draft-Extend Graph 的配置与版本差异

读固定版本的 best-practice 文档时，会在部分负载配置里看到下面这组环境变量，与 EAGLE、NPU Graph 和 DeepEP 搭配出现。

```bash
export SGLANG_DISABLE_DRAFT_EXTEND_GRAPH=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_NPU_USE_MULTI_STREAM=1
```

但直接照抄文档之前，务必去 Runtime 里核对真正的读取方。

### Runtime 读取的环境变量名

翻看 [`environ.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/environ.py#L1371-L1375)，Runtime 注册的变量名其实是 `SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH`，注释清晰写明了它的用途。

> 当捕获内存池的成本超过 Graph 节省时，可用此开关回退，例如按完整 Dispatch 容量捕获 DeepEP MoE workspace 的情况。

在 [`EagleDraftWorker._capture_cuda_graphs()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py) 判断是否捕获 Graph 时，检查的也是同一个带 `_CUDA_` 的名字。

```python
not envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
```

文档里写的 `SGLANG_DISABLE_DRAFT_EXTEND_GRAPH` 少了一段 `_CUDA_`，而且在这个提交里查不到任何旧名字的 alias、consumer 或兼容转换。也就是说，文档与 Runtime 名称已经发生漂移。在当前版本里要控制这个开关，必须使用 Runtime 实际读取的名字，并从启动日志里核实 Graph 是否真的关闭，不能单凭环境变量设了旧名就以为生效。

<a id="kill-switch"></a>

### Draft-Extend Graph 的 workspace 代价

之所以需要一个单独关掉 Draft Extend Graph 的开关，原因很实际。NextN Extend 本身执行很短，套一层 Graph 能省下来的 launch 和控制开销往往有限；反过来，某些 DeepEP MoE workspace 却会按完整的 Dispatch 容量被一起捕获进常驻内存池，显存账单相当可观。因此保留 Draft Decode 与 Target Verify 的 Graph、只让 Draft Extend 回退到 Eager，就成了一个值得实测的组合，具体谁快谁省，必须在目标负载下把时间、padding 准备和显存一起比过才能定。

### Draft-Extend Graph 的捕获宽度

还需注意 [`EAGLEDraftExtendCudaGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py) 对宽度的约定。它直接按 `phase="draft_extend"` 算出静态宽度，数值等于 `speculative_num_draft_tokens`。

```python
captured_req_width = resolve_num_tokens_per_req(
    phase="draft_extend"
)
```

哪怕本轮实际接受长度很短，buffer 和捕获图依然按完整窗口分配，最后再由 LM Head 挑出最后一行有效输出。这份按完整窗口预留的显存占用，也应该一起算进保留 Graph 的成本里。

## 八、将执行依赖与实测时间线对齐

把前面拆完的跨阶段 Plan Stream、NextN 单流准备、Target 层内多流和 DeepEP 汇合拼回一张依赖图（线条只表达先后依赖，不代表真实耗时比例）。

```mermaid
flowchart TD
    D["Draft 完成"] --> VP["Verify Plan"]
    VP --> V["Host 提交 Verify 与 Accept"]
    V --> A["Main Stream 执行验证与接受"]
    V --> EP["Plan Stream 准备 Draft Extend"]
    A --> J["所需结果与 Plan 就绪"]
    EP --> J
    J --> E["Draft Extend"]
```

落到单层内部，三类并行分支各自的汇合点同样清晰。

| 层内分支 | 独立工作 | 汇合依赖 |
| --- | --- | --- |
| Target Attention | Q、KV、Indexer / Compressor 的对应分支 | Attention 消费前等待所需结果 |
| Routed MoE | Dispatch、Expert GEMM、Combine | GEMM 等待收到 Token；后续消费等待 Combine |
| Shared Expert | 可独立执行的专家计算 | 与 routed 输出合并前完成 |

真正打开 NPU Profile 时间线核对瓶颈时，可以照着下面这张清单逐项勾稽源码与实测。

| 观察点 | 对应源码问题 |
| --- | --- |
| Draft | Graph replay 还是 eager？`num_steps` 对应几次 NextN forward？ |
| Draft Graph | raw request count pad 到哪个 bucket？ |
| Verify seam | Draft 结束到 Verify start 中间，Verify Plan gap 多长？这段不能与 Draft overlap。 |
| Target Verify | 固定 Verify width 是多少？`bucket_bs × num_draft_tokens` 有多少 padding rows？ |
| Plan overlap | Draft-Extend Plan 是否真的与 Verify / Accept tail 同时出现在 NPU timeline？ |
| Attention | Q / KV / Indexer 三条 branch 哪条最长？Multi-Stream Join 最终等谁？ |
| MoE | DeepEP 总 duration 中，有多少被 Shared Expert / SBO 覆盖？ exposed tail 是多少？ |
| Rank control | 是否因为某 Rank Graph fallback 导致整个 TP group 一起 eager？ |
| Draft Extend | Graph 还是 eager？Capture memory / workspace 是否值得？ |

在同一批次里，单 Token 的平均生成成本近似等于“单轮周期关键路径时长除以有效推进 Token 数”。Graph 压低提交成本，多流把独立计算铺开，异步通信把等待推到消费门前，所有优化最终都要通过“周期是否缩短”来兑现。把候选宽度、请求 bucket、实际接受长度和各个 join 点的等待拼到一起，时间线上的每一次起伏才能真正讲通。

### 源码阅读入口

| 目标 | 固定版本源码 |
| --- | --- |
| EAGLE Worker | [`eagle_worker_v2.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py) |
| Draft NPU Graph Runner | [`EAGLEDraftNpuGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/graph_runner/eagle_draft_npu_graph_runner.py) |
| Draft Graph Capture Body | [`EAGLEDraftCudaGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py) |
| Draft Multi-Step Loop | [`EagleDraftWorker.draft_forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L778-L951) |
| Spec Phase Static Width | [`resolve_num_tokens_per_req()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L90-L119) |
| Target NPU Graph | [`NPUGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py) |
| Target Graph Fixed Width / Bucket | [`DecodeCudaGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py) |
| EAGLE / DSpark Ragged Verify 边界 | [`SpeculativeAlgorithm.supports_ragged_verify()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_info.py#L160-L164) |
| Verify Preparation | [`eagle_prepare_for_verify()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L520-L622) |
| Verify + Plan Stream Dependency | [`run_eagle_verify()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L462-L675) |
| Plan Stream Creation | [`get_plan_stream()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L1132-L1140) |
| Draft-Extend Planning Overlap | [`_draft_extend_for_decode()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py) |
| Draft-Extend NPU Graph | [`EAGLEDraftExtendNpuGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/graph_runner/eagle_draft_extend_npu_graph_runner.py) |
| Draft-Extend Graph Buffer / Width | [`EAGLEDraftExtendCudaGraphRunner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py) |
| Target NPU Multi-Stream Pool | [`DeepseekV4Model.__init__()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py) |
| NPU Attention Multi-Stream | [`_forward_prepare_multi_stream_npu()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L1537-L1635) |
| NextN Explicit `alt_streams=None` | [`deepseek_v4_nextn.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4_nextn.py#L97-L105) |
| ForwardMode Boundary | [`ForwardMode`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/forward_batch_info.py#L176-L275) |
| DeepEP Normal Async Boundary | [`_DeepEPDispatcherImplNormal`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L537-L735) |
| DeepEP Low-Latency Recv Hook | [`_DeepEPDispatcherImplLowLatency`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py) |
| DeepSeek Shared-Expert Overlap | [`DeepseekV2MoE.forward_deepep()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v2.py#L1418-L1665) |
| Draft-Extend Graph Kill Switch | [`environ.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/environ.py#L1371-L1375) |
| Ascend DeepSeek-V4 Best Practice | [`deepseek_v4_flash.mdx`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v4_flash.mdx) |

# SGLang Scheduler：请求怎样组批、执行和持续生成

假设现在进来两条请求，输入长度都是 6 个 token，其中一条完全没有命中前缀缓存，另一条复用了前 3 个位置的 KV。如果这一轮可以把它们并在一起算，模型实际需要计算的是 9 行输入；等到下一轮转入生成阶段，同样这两条请求又只需要 2 行输入。

SGLang Scheduler 干的正是这件持续拼装的工作，每轮选出哪些请求上车、每条各自算哪一段，等模型跑完再把新吐出来的 token 接回原请求，留给下一轮继续推进。下面我们就跟着这两条具体请求，从等待队列一路走到持续 Decode。关于服务接入和流式返回的完整前后链路，可以配合查阅[请求生命周期](sglang-ascend-request-lifecycle.md)。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

> 源码固定到 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37`，核对日期为 2026-09-20。主线为普通文本生成、非 PD 分离、非投机 Scheduler，并说明 overlap schedule、Chunked Prefill、mixed batch 的影响。例子采用 DeepSeek serving，但这里多数机制与具体 Transformer 结构解耦。下文调用关系均以这个提交为准。

</details>

<a id="_1"></a>

## 谁留在队列，谁进入本轮 batch

在常规模式下，[`Scheduler.event_loop_normal()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L1932-L1963) 做的事情非常规整，就是不断接收新请求、挑选本轮批次、丢给设备执行，再处理返回结果。省去空闲与暂停等分支后，主循环的骨架只有四步。

```text
ingest_requests()
      |
      v
get_next_batch_to_run()
      |
      v
run_batch(batch)
      |
      v
process_batch_result(batch, result)
      |
      v
下一轮
```

每一轮里，[`get_next_batch_to_run()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L3648-L3794) 会返回一个 `NextBatchPlan`，其中的 `batch_to_run` 就是这一轮真正交付执行的工作。为了不让单条请求一直霸占设备直到吐完最后一个字，调度器在内部维护了三个关键集合，数据流向如下。

```mermaid
flowchart TD
    A[新请求到达] --> B[waiting_queue]
    B --> C[get_next_batch_to_run]
    R[running_batch · 已经进入生成阶段的请求] --> C
    L[last_batch · 上一轮实际运行的 batch] --> C

    C --> P[本轮 ScheduleBatch]
    P --> X[run_batch]
    X --> Y[GenerationBatchResult]
    Y --> Z[process_batch_result]
    Z --> R
    Z --> O[输出 / 完成]
```

刚到达的新请求先留在 `waiting_queue` 等接纳；`running_batch` 存着已经进入持续生成、还需要继续 Decode 的请求；`last_batch` 则记住上一轮实际跑过的那一批。如果上一轮刚跑完一批 Prefill / Extend，下一次选批就可以把它们并进 `running_batch` 继续往下生成。不过，一条请求还在 `running_batch` 里并不代表它每一轮都一定能上场，新请求的抢占、已有请求的状态、剩余 KV 空间和单轮 Token 预算，都会决定这一轮到底挑谁。

如果开启了重叠调度，[`event_loop_overlap()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L1966-L2021) 会把上一轮 CPU 侧的结果后处理和下一轮设备前向交错排开。两轮计算叠在一起跑之后，输入与结果的交接多了一层时序依赖，但无论怎么重叠，最终每份采样结果仍必须准确对应回原请求。

<a id="_2"></a>

## 接入时创建的 Req 会一直保留

请求在进入调度队列之前，先由 TokenizerManager 打包成 `TokenizedGenerateReqInput` 发给 Scheduler。经由[请求分发入口](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L1752-L1764)转入 `handle_generate_request()` 后，调度器会为这条请求[创建专属的 `Req` 对象](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L2776-L2845)。

这条请求的原始输入、已生成输出、采样参数、缓存进度和停止条件全都挂在 `Req` 上；如果开启了 LoRA、会话状态、reasoning 或 logprob，对应的可选字段也在这里一并绑定。在[`Req` 定义](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L977-L1060)中，与生成推进最直接相关的字段集中在下面这几项。

| 字段 | 含义 |
| --- | --- |
| `origin_input_ids` | 原始输入 token |
| `output_ids` | 已经生成并确认的输出 token |
| `full_untruncated_fill_ids` | 当前完整输入序列视图 |
| `prefix_indices` | 已被 Prefix Cache 命中的 KV 位置 |
| `extend_range` | 本轮需要 Extend / Prefill 的 token 范围 |
| `kv` | 这条请求自己的 KV 相关状态 |
| `finished_reason` | 请求是否以及为什么结束 |

之后不管是 Prefill 产出的第一枚 token，还是后续多轮 Decode 采出来的 token，都会持续追加到同一个 `Req.output_ids` 里。哪怕每一轮同批执行的其他请求换了一茬，它自己的进度始终保留，直到命中 EOS、长度上限或外部中止才退出。

校验通过之后，代码调用[`_add_request_to_queue(req)`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L3277-L3292)把这条非 PD 普通请求推进 `waiting_queue` 并打上入队时间戳。

```text
TokenizedGenerateReqInput
          |
          v
         Req
          |
          v
    waiting_queue
```

走到这里，请求只是拿到了排队号，还没有拿到任何计算额度和 KV 槽位，真正决定它这一轮能算多少输入的是下一关的 admission 检查。

<a id="_3"></a>

## Prefill 怎样选出这九行输入

当调度器准备接纳新请求时，[`get_new_batch_prefill()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L3816-L3901) 会从等待队列里挑候选、确定每条的输入区间并打包成批。具体筛选分成三步。

第一步是排队顺序。[`SchedulePolicy.calc_priority()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_policy.py#L259-L341) 负责给候选请求排优先级，除了基础的 FCFS，还支持 LPM、HRRN、shortest-prefill-first 这类感知前缀缓存的策略，需要时也会在这里提前准备好 Prefix Cache 的匹配信息。

第二步是核对预算。接纳记账由 [`PrefillAdder`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_policy.py#L620-L664) 负责，它综合读取 page size、前缀缓存状态、KV 分配器和当前正在运行的请求，在 Prefill Token 上限、chunk 大小和并发请求数上限的约束下，每放进来一条就扣掉对应的预算。这里有一点很实际，命中前缀缓存确实能省掉这几段输入的前向计算，但历史 KV 和后续输出仍然要占显存空间，所以单看 Prompt 总长度并不足以决定一条请求要扣多少预算。

第三步是逐条切定区间。每考察一条候选请求，代码先通过[`req.init_next_round_input(self.tree_cache)`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L1556-L1657) 刷新完整输入并查找可复用前缀，把命中的位置记入 `prefix_indices`，由此划出剩余待计算的范围。接着 [`PrefillAdder.add_one_req()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_policy.py#L1232-L1430) 把未缓存输入、潜在后续输出和分页开销算到一起，调用 `_select_prefill_admission()`；如果整条 Prompt 太长，就只接纳一个 chunk，剩下部分留给后续轮次。确定接纳后，[`_commit_prefill_admission()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_policy.py#L1432-L1452) 把区间写回请求，起点是已复用前缀长度，终点加上本轮新输入长度，并把该请求加入 `can_run_list`、扣减剩余预算。

```python
req.set_extend_range(
    admission.prefix_len,
    admission.prefix_len + admission.extend_len,
)
```

把开头的两条具体请求代入进来（下面的整数仅作 Token ID 示意；这里假设 R2 命中前 3 个位置的 KV，用来演示长度关系，不代表 DeepSeek-V4 专用缓存支持 3-token 粒度的匹配）。

| 请求 | 当前完整序列 | 已命中的 Prefix Cache | 本轮 `extend_range` | 本轮要计算 |
| --- | --- | ---: | --- | ---: |
| R1 | `[11,12,13,14,15,16]` | 0 token | `[0,6)` | 6 token |
| R2 | `[21,22,23,24,25,26]` | 3 token | `[3,6)` | 3 token |

预算足够时，R1 拿出 6 行，R2 拿出后 3 行，组成 `can_run_list = [R1, R2]`。两条请求总长都是 6，但本轮真正需要送进模型算的新增输入一共是 9 行。

接下来在 [`Scheduler._get_new_batch_prefill_raw()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L4063-L4111) 中，这份接纳清单会被组装成真正的 [`ScheduleBatch`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L2305-L2393) 并调用扩展准备。

```python
new_batch = ScheduleBatch.init_new(can_run_list, ...)
new_batch.prepare_for_extend()
```

[`prepare_for_extend()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L2686-L2753) 把两条请求的区间整理成下面这组批次字段。

| Batch 字段 | 示例 |
| --- | --- |
| `forward_mode` | `EXTEND` |
| `prefix_lens` | `[0, 3]` |
| `extend_lens` | `[6, 3]` |
| `seq_lens` | `[6, 6]` |
| `extend_num_tokens` | `9` |
| Prefill 输入 | R1 的 6 个 token + R2 未命中的 3 个 token |
| `out_cache_loc` | 为这 9 个新增 KV token 分配的写入位置 |

读这一段源码时有一个很容易看漏的细节。在这个固定版本里，[`prepare_for_extend()` 先把扁平化的输入放进 pinned CPU staging](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L2686-L2728)，在[字段写入阶段](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L2870-L2915)存为 `prefill_input_ids_cpu`，而 `self.input_ids` 此时暂时还是 `None`，真正变成 NPU 读取的设备 Tensor 要等到后面的执行入口。

```mermaid
flowchart TD
    W[waiting_queue] --> P[SchedulePolicy.calc_priority]
    P --> M[Req.init_next_round_input · Prefix Cache match]
    M --> A[PrefillAdder.add_one_req]
    A -->|预算允许| C[can_run_list]
    A -->|预算不足| W2[留在等待队列 / chunk / 其他处理]
    C --> S[ScheduleBatch.init_new]
    S --> E[prepare_for_extend]
    E --> T[CPU pinned input staging · seq_lens / prefix_lens / out_cache_loc]
```

到这里，`seq_lens` 记下了两条完整序列的长度，`extend_lens` 记下了各自新增的 token 数，`out_cache_loc` 也为这 9 个新增 KV 分好了写入槽位。调度层已经算清了范围，只等后面把 CPU 上的输入搬进设备。

<a id="prefill-decode"></a>

## T1 和 T2 成为下一轮 Decode 的输入

假设这 9 行 Prefill 已经顺利算完，两条请求各自采样出了首枚输出 `T1` 和 `T2`，且都还没触发停止条件。到了下一次普通 Decode，模型只需吃进这两枚新输出，前面那段 Prompt 不用再算一遍。

不过它们也不一定立刻在下一轮就能执行。在常规的[`get_next_batch_to_run()` 主路径](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L3736-L3794)里，调度器会先尝试有没有新的 Prefill 可以组批。

```python
prefill_plan = self.get_new_batch_prefill(running_batch)
new_batch = prefill_plan.batch_to_run
```

只要拿到了 `new_batch`，主路径就会优先跑 Prefill；只有没有新 Prefill、同时 `running_batch` 非空时，才会转去调用 [`update_running_batch()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L4193-L4275) 推进 Decode。Continuous Batching 让请求可以逐轮加入、完成或退出，执行集合始终动态变化，至于新 Prefill 能不能和 Decode 拼进同一个物理 batch，还要看后面提到的 Mixed 分支。

`update_running_batch()` 先把已经结束的请求剔除干净，再核算剩余请求做一轮 Decode 所需的 KV 空间。空间充裕就直接走 [`prepare_for_decode()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L3504-L3566)；一旦显存吃紧，调度器会主动 retract 一部分请求，回收它们的 KV 并重新塞回队列。比如 R1 和 R2 都还没说完，但空间只够留一条，另一条就会被暂时撤回，后续需要重新排队并结合缓存策略恢复，绝不能把它当成正常结束。

留下来继续跑的请求，在 `prepare_for_decode()` 里完成四件状态切换。

| 动作 | 为什么 |
| --- | --- |
| `forward_mode = DECODE` | 这一轮不再处理整段 prompt |
| `alloc_for_decode(..., token_per_req=1)` | 每个活跃请求为一个新 token 分配 KV 写入位置 |
| `seq_lens = seq_lens + 1` | 每条序列向前推进一个位置 |
| 清理 Prefill 专属状态 | 避免上一阶段的输入或 CP 元数据泄漏进 Decode |

因为上一轮的结果处理已经把 `T1` 和 `T2` 写进了各自的 `req.output_ids`，这次 Decode 虽然 batch size 仍然是 2，但送进来的新输入只有 2 行，分别落在各自序列的位置 6，算完后继续预测下一枚 `T1'` 和 `T2'`。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant SB as ScheduleBatch
    participant W as Model Worker
    participant R as Req State

    S->>SB: R1 + R2 prepare_for_extend()
    SB->>W: Prefill / EXTEND forward
    W-->>S: sample T1, T2
    S->>R: output_ids append T1, T2
    S->>SB: merge into running_batch
    S->>SB: prepare_for_decode()
    SB->>W: Decode forward with T1, T2
    W-->>S: sample T1', T2'
    S->>R: output_ids append T1', T2'
    Note over S,R: 未结束则继续下一轮 Decode
```

如果部署满足 mixed-style Chunked Prefill 的条件，新请求的输入块和正在生成的 Decode tail 也可以合并到同一轮。在[混合批次分支](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L4130-L4163)中，代码先对 `running_batch` 执行 `prepare_for_decode()`，再调用 [`new_batch.mix_with_running(running_batch)`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L3096-L3167)，把这些 Decode tail 当成长度为 1 的 extend 拼进去，同时把模式设为 `forward_mode=MIXED`。

<a id="schedulebatch-forwardbatch"></a>

## input_ids 到执行入口才变成设备输入

前面提到调度刚结束时 `ScheduleBatch.input_ids` 还可能是 `None`，真正把输入变成设备张量，发生在 [`Scheduler.run_batch()` 主路径](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L4337-L4598) 调用 [`resolve_forward_inputs()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/overlap_utils.py#L82-L119) 的那一刻。三种执行模式的输入来源各不相同。

| 模式 | `input_ids` 从哪里来 |
| --- | --- |
| Prefill | `prefill_input_ids_cpu` 从 pinned CPU staging H2D 到设备 |
| Decode | 从 `FutureMap.output_tokens_buf` 取上一轮采样 token |
| Mixed | Prefill staging 与正在 Decode 的 tail token 拼起来 |

Prefill 把 pinned CPU 暂存的数据做一次 H2D 拷贝，普通 Decode 直接从上一轮的设备输出缓冲取 token（避免无谓的回主机绕路），Mixed 则把两路拼在一起。

```text
调度阶段：
ScheduleBatch.input_ids 可能还是 None
        |
        | resolve_forward_inputs()
        v
forward 入口：
ScheduleBatch.input_ids 已物化为本轮设备输入
```

把输入物化推迟到 forward 门前，是为了让 Prefill H2D、上一轮采样结果交接与当前轮计算能沿设备执行流顺滑衔接。调试调度器时如果看到 `input_ids=None`，先核对代码是不是还没走到 `resolve_forward_inputs()`，别误以为输入丢了。

输入就绪后，`Scheduler.run_batch()` 把批次交给 [`TpModelWorker.forward_batch_generation()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/tp_worker.py#L631-L678)，由它把调度对象转译成面向执行层的 [`ForwardBatch`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/forward_batch_info.py#L468-L605) 再送进模型。

```python
forward_batch = ForwardBatch.init_new(
    batch,
    self.model_runner,
    ...
)

out = self.model_runner.forward(forward_batch)
```

到了执行层，模型真正关心的字段收敛成下面这张清单。

| 字段 | 执行层关心什么 |
| --- | --- |
| `forward_mode` | 这是 Decode、Extend、Mixed 还是其他执行模式 |
| `input_ids` | 本轮送入模型的 token |
| `req_pool_indices` | batch 中每条请求在 request-token pool 的位置 |
| `seq_lens` | 每条序列当前长度 |
| `out_cache_loc` | 本轮新 KV 要写到哪里 |
| `positions` | 本轮 token 对应的位置 |
| `sampling_info` | 采样阶段需要的 batch 信息 |
| `spec_info` | 若启用投机推理，本轮需要的额外状态 |

在 [`ForwardBatch.init_new()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/forward_batch_info.py#L847-L1073) 里，代码会复用或整理 `ScheduleBatch` 的字段并补齐派生信息，例如 Decode 的 `positions` 直接由当前 `seq_lens` 推出，Extend 则依赖 `extend_prefix_lens`、`extend_seq_lens` 和 `extend_num_tokens`。把三层对象的职责放在一起看非常清晰，`Req` 保存跨轮长期进度，`ScheduleBatch` 承载调度器的本轮计划，`ForwardBatch` 则是交给模型的一次性执行快照。

```mermaid
flowchart TD
    R[Req · 长期请求状态]
    S[ScheduleBatch · Scheduler 本轮计划]
    F[ForwardBatch · 一次 forward 输入快照]
    M[ModelRunner]
    O[logits / sample result]

    R -->|admission + batching| S
    S -->|resolve inputs| S
    S -->|ForwardBatch.init_new| F
    F -->|forward| M
    M --> O
    O -->|process_batch_result| R
```

接着 [`ModelRunner.forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/model_runner.py#L1703-L1799) 接管输入，并通过[`_forward_raw()` 执行分派](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/model_runner.py#L1849-L1947) 按模式与能力落到 Graph Replay、Prefill Graph 或 Eager Runner。

<a id="_4"></a>

## 采样结果回到同一个 Req

模型前向和采样完成后，结果处理器把本轮产出的 token 追加进对应的 `req.output_ids` 并刷新完成标记。Prefill 吐出的第一枚 token 从这里接力成为后续 Decode 的输入；下一轮哪怕执行批次彻底重组，这条请求依然顺着自己的 `Req` 状态继续往前走。

一旦命中 EOS、自定义停止条件、长度上限或外部中止，请求就正式退出并按缓存策略释放资源、保留可复用前缀；其余未结束的请求则在下一轮重新接受显存与预算检查。

```mermaid
stateDiagram-v2
    [*] --> Waiting: 请求入队
    Waiting --> Prefill: 预算与资源允许
    Prefill --> Running: 首 Token 已产生
    Running --> Decode: 准备下一轮输入
    Decode --> Running: 写回输出与进度
    Running --> Waiting: 资源不足时回退
    Running --> Finished: 满足停止条件
    Finished --> [*]
```

至此，Scheduler 已经把两条请求的计算区间、KV 写入槽位和下一轮输入完整串了起来。至于那 9 行 Prefill 输入进入模型之后怎样变成 2 行待采样的 Logits，可以继续阅读[ModelRunner 的九 Token 示例](sglang-modelrunner-source-analysis.md)。

<a id="_5"></a>

### Scheduler 源码入口

| 目标 | 固定版本入口 |
| --- | --- |
| Scheduler 主循环 | [`scheduler.py::event_loop_normal`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L1932-L1963) |
| 请求进入 `Req` / waiting queue | [`handle_generate_request`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L2776-L3130)、[`_add_request_to_queue`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L3277-L3306) |
| 选择本轮 Prefill / Decode | [`get_next_batch_to_run`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L3648-L3794) |
| Prefill admission | [`get_new_batch_prefill`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler.py#L3816-L4163)、[`PrefillAdder`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_policy.py#L620-L664) |
| `ScheduleBatch` | [`schedule_batch.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L2305-L2393) |
| Prefill 准备 | [`prepare_for_extend`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L2686-L2915) |
| Decode 准备 | [`prepare_for_decode`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/schedule_batch.py#L3504-L3566) |
| Forward 入口输入物化 | [`resolve_forward_inputs`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/overlap_utils.py#L82-L119) |
| `ScheduleBatch -> ForwardBatch` | [`TpModelWorker.forward_batch_generation`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/tp_worker.py#L631-L749) |
| `ForwardBatch` 构造 | [`ForwardBatch.init_new`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/forward_batch_info.py#L847-L1073) |
| ModelRunner 执行入口 | [`ModelRunner.forward`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/model_executor/model_runner.py#L1703-L1947) |
| Prefill / Decode 结果写回 | [Prefill](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L286-L414)、[Decode](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L921-L1069) |

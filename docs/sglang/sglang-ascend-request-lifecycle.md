# SGLang 请求生命周期：从 Chat Completion 到 Ascend NPU

客户端发来一句“中国的首都是哪里？”，服务端收到的其实是一份带角色和轮次结构的聊天消息。真正送到模型面前时，文本已经被切成了整数 Token ID；等模型采样出新 ID，还要再经过文本解码，客户端的屏幕上才会逐段蹦出汉字。

而且生成并不是跑完一次前向计算就收工。服务端先算完输入并采样出第一枚 Token，之后不断把刚吐出来的新 Token 喂回模型，一轮接一轮推进，直到命中停止条件。顺着这条具体请求往下走，既能看清各个进程之间如何交接数据，也能看懂每一轮计算怎样衔接上下文。涉及 DeepSeek-V4 特有的多级缓存与 Ascend NPU 算子细节，文中收在了可展开的折叠段里，按需查阅即可。

关于 Prefill 与 Decode 两个阶段为何性能特征截然不同，可以配合阅读[两个阶段的性能差别](../fundamentals/prefill-vs-decode-performance.md)。下面先从一条请求在服务端经过的进程拓扑看起。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

> 源码固定到 `sgl-project/sglang @ dd83b54611897a5f80f4df59e69756bd2fb4b8ab`，核对日期为 2026-09-20。模型使用公开 DeepSeek-V4 文本实现和 NPU `dsv4` 后端，主线为合设服务、普通自回归、直接执行，并展开非 A5 的 BF16 缓存路径，最后说明 DSPARK 的变化。Tensor 例子只观察一个参与 Rank，不逐项展开多机、量化和图回放。分析止于源码算子入口，Flash/Pro 的具体尺寸和部署镜像行为仍需对应配置与源码。

</details>

## 一、请求经过哪些进程

读服务端代码前，先把“请求”和“batch”两个时间尺度分开。一条请求会从进门一直存活到回答结束，而 batch 只描述当前这一轮的计算工作。一条请求往往要跨过几十上百个 batch，同行拼批的其他请求随时都在加入或完成；客户端的 HTTP 连接看似只是安静地等回复，背后的 Scheduler 其实已经轮转了很多拍。

接收 HTTP 流量、组织设备前向计算、把整数 ID 还原成文本，这三类工作的节奏完全不同。SGLang 索性把它们拆进不同职责的模块，让接入和流式返回可以独立运转，不用被某一轮模型计算卡住。在一个服务实例内部，HTTP 与请求管理侧负责收发，Scheduler 组织模型执行，Detokenizer 专管文本解码。

```mermaid
flowchart TD
    C[客户端]
    subgraph H[HTTP 与请求管理侧]
        A[HTTP 路由与 OpenAI Serving]
        T[TokenizerManager]
        A -->|归一化生成请求| T
        T -->|请求输出| A
    end
    subgraph S[Scheduler 进程]
        Q[Scheduler]
        W[模型 Worker 与 ModelRunner]
        Q -->|提交本轮 batch| W
        W -->|本轮结果| Q
    end
    D[Detokenizer 进程]
    C -->|Chat Completion| A
    A -->|SSE 或 JSON| C
    T -->|进程间请求消息| Q
    Q -->|生成的 token ID 与状态| D
    D -->|解码后的文本与状态| T
```

整张图里有两次主要的跨进程消息交接，先由 TokenizerManager 把请求发往 Scheduler，再由 Scheduler 把生成的 token ID 和状态发给 Detokenizer。外层的 Serving 负责对齐 HTTP 协议，调度侧的 Worker 与 ModelRunner 则负责把批次落到设备上执行。

在多卡部署里，执行侧实际上由多个协作 Rank 组成，图里为了看清主线把它们画在了一起。Scheduler 经由 Worker 提交任务，CPU 侧打理请求与调度逻辑，NPU 跑真正的计算算子；开启重叠调度的路径还会把主机处理和设备计算交错排开。消息沿输入链变成可调度任务，算完后沿输出链精准接回等待中的 HTTP 连接，对应源码分别落在 [HTTP 路由](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/entrypoints/http_server.py)、[TokenizerManager](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/tokenizer_manager.py) 和 [DetokenizerManager](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/detokenizer_manager.py)。

## 二、聊天消息怎样变成可调度请求

客户端发出的请求体通常长下面这样（仅示意协议结构，`model` 填服务实际暴露的名称）。

```json
{
  "model": "your-served-model",
  "messages": [
    {"role": "user", "content": "中国的首都是哪里？"}
  ],
  "max_tokens": 32,
  "temperature": 0.7,
  "stream": true
}
```

聊天接口收到的并不是一段裸文本，Chat Template 会按模型约定加上角色边界、分隔符和 assistant 续写提示，再拼成真正送进模型的序列。所以底层算子实际吃进去的长度，总是大于用户问题本身的字数。

在固定实现里，[`OpenAIServingChat._convert_to_internal_request()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/entrypoints/openai/serving_chat.py#L1143-L1268) 负责解析 `ChatCompletionRequest`，整理消息并构造采样参数，转成内部的 `GenerateReqInput`，把 prompt、流式开关、采样要求以及路由和会话信息一并交进 Runtime。随后 [`TokenizerManager`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/tokenizer_manager.py) 视上游形式处理输入（内部输入既可以是尚未分词的文本，也可以是上游模板已经编好的 Token ID），打包成 `TokenizedGenerateReqInput` 发往调度侧。

为了方便后文追踪长度和位置，我们用 `[A, B, C, D, E, F]` 六个符号代替这句输入的整数 Token ID。这只是演示用的占位写法，不能据此推断这句中文在实际词表里究竟切成几个 Token。

同一条请求穿过服务端各层时，会依次换装成六个不同对象，每一层只关心自己职责内的字段。

| 对象 | 主要由谁使用 | 此时关心的问题 |
|---|---|---|
| `ChatCompletionRequest` | OpenAI Serving | 用户提交了什么对话和生成要求？ |
| `GenerateReqInput` | Serving、TokenizerManager | 怎样用内部生成接口表达这些要求？ |
| `TokenizedGenerateReqInput` | 输入消息处理链路 | token ID 和执行所需的请求参数是否准备好？ |
| `Req` | Scheduler | 这条请求进行了多少、生成了什么、是否结束？ |
| `ScheduleBatch` | 调度与批处理逻辑 | 这一轮把哪些请求、哪些 token 放在一起计算？ |
| `ForwardBatch` | 模型执行层 | 本轮计算所需的输入 Tensor、位置和执行信息是什么？ |

记住一个分界线就行，`Req` 负责跨轮保存单条请求的全部进度，而本轮究竟要算哪些位置，则交给 `ScheduleBatch` 和 `ForwardBatch` 去组织。如果想对照真实代码走一遍，下面折叠表列出了从接入到 Ascend 算子的七个关键入口。

<details markdown="1">
<summary>沿固定版本源码继续追踪</summary>

固定版本中，请求会经过这些入口。

| 阅读顺序 | 固定版本中的入口 | 这一站只确认什么 | 接下来带着什么继续追 |
|---:|---|---|---|
| 1 | [`OpenAIServingChat._convert_to_internal_request()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/entrypoints/openai/serving_chat.py#L1143-L1268) | OpenAI 请求怎样变成内部生成请求 | `GenerateReqInput` |
| 2 | [`TokenizerManager`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/tokenizer_manager.py) | 文本、token ID 和生成参数怎样送往调度侧 | `TokenizedGenerateReqInput` |
| 3 | [`Scheduler.event_loop_normal()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/scheduler.py#L1932-L2020) | 请求何时被选入下一轮计算 | `Req` 与本轮 `ScheduleBatch` |
| 4 | [`ScheduleBatch.prepare_for_extend()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/schedule_batch.py#L2685-L2728) | 新增 token、序列长度和缓存位置怎样整理 | CPU 暂存输入与缓存映射 |
| 5 | [`TpModelWorker.forward_batch_generation()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/tp_worker.py#L631-L725) | 执行侧怎样构造输入、运行模型并采样 | `ForwardBatch` 与模型输出 |
| 6 | [`DeepseekV4ForCausalLM.forward()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L5081-L5155) | token 表示怎样进入 V4 模型层 | hidden states 与 Attention 输入 |
| 7 | [`DeepseekV4AscendAttnBackend.forward()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2047-L2189) | 窗口和压缩历史怎样进入 Ascend 算子 | Q、页表、缓存与算子参数 |

七个入口之间还有进程消息、batch 转换和模型调用，这张表表示阅读路线，不是七个函数直接相接的调用栈。

</details>

请求送达 Scheduler 时，Token ID、采样参数和停止条件都已经备齐，接下来就是排队等计算预算和缓存空间。往后每跑完一轮，增长的是输出序列与执行进度，原始 Prompt 始终安静地留在同一条 `Req` 里。

## 三、本轮处理哪些请求与 Token

Scheduler 的日常是把刚进来的新输入和正在吐字的老请求统一排进计划，核对单轮 Token 预算与剩余缓存，定下本轮 batch 之后才真正准备设备输入。两个阶段的工作形态不同，Prefill 负责一次性算完 Prompt、建好历史状态并采样首枚输出；普通 Decode 则翻看这份历史，只把上一轮刚采出的那一枚喂进去预测下一枚。放到 DeepSeek-V4 上，所谓“历史”不仅包含滑窗状态，还包含压缩表示，不能简单套用标准多头 K/V 的直觉。

省去空闲检查和暂停逻辑，[`Scheduler` 主循环](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/scheduler.py#L1932-L2020)的脉络非常简洁。

```python
while service_running:
    ingest_requests()
    plan = choose_next_batch(running_requests, previous_batch)
    batch = plan.batch_to_run
    if batch is not None:
        result = run_batch(batch)
        process_batch_result(batch, result)
```

`event_loop_normal()` 就这样周而复始地接收、选批、执行、处理结果；重叠调度模式则允许把上一轮的结果处理和新一轮的设备提交交错起来。不管哪种模式，每轮谁能上场，都受 Token 预算、缓存空间和请求当前状态的共同约束。

```mermaid
flowchart TD
    I[接收请求与更新状态] --> B{本轮是否有可运行 batch}
    B -->|有| P[准备输入与分配缓存]
    P --> F[执行本轮模型计算]
    F --> R[处理生成结果]
    R --> E{请求是否结束}
    E -->|否| K[保留状态等待下一轮]
    E -->|是| X[输出结束状态并处理资源]
    K --> I
    X --> I
    B -->|无| W[空闲检查]
    W --> I
```

回到 `[A, B, C, D, E, F]` 这条请求，假设完全没有命中前缀缓存。Prefill 阶段会一口气算完位置 `[0, 1, 2, 3, 4, 5]` 这六个位置，采样得到 `y1`，下一轮再把 `y1` 作为新输入送回模型。观察同一个 `Req` 在三个关键时刻的状态变化，就能摸清执行节奏。

| 观察时点 | `Req` 持有的输入与已生成结果 | 本轮 batch 的任务 | 本轮结束后的变化 |
|---|---|---|---|
| 刚进入 Scheduler | prompt 为 `[A, B, C, D, E, F]`，尚无输出 token | 还在等待，没有设备计算 | 等待满足预算与缓存条件 |
| 被选入 Prefill | prompt 不变，输出仍为空 | 计算 A 到 F 六个位置 | 采样得到 y1，记录首个生成结果；请求若未结束则继续保留 |
| 再次被选入普通 Decode | prompt 不变，已生成结果为 `[y1]` | 只把 y1 作为本轮新增模型输入 | 采样得到 y2，已生成结果推进为 `[y1, y2]` |

这里有一个读源码时很关键的“一拍之差”。算完 A 到 F 只是采样出了 `y1` 的整数 ID，`y1` 自己并没有经过模型计算，也没有写进 KV Cache，要等到下一轮 Decode 才会真正计算 `y1` 并填入缓存。

如果这条请求碰巧和历史请求共享相同前缀，而且缓存池里还能恢复出模型所需的完整状态，Prefill 就不用从头重算。比如逻辑上复用了前四个位置，这一轮只需接着算 E 和 F 两个位置（实际匹配粒度取决于 DeepSeek-V4 专用缓存的实现，这里仅说明输入区间划分）。具体在[请求前缀准备](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/schedule_batch.py#L1585-L1668)里，Radix 索引只负责查找命中前缀，真正的 Tensor 仍待在设备缓存池中，请求通过 `tree_cache.match_prefix()` 拿到索引后划定剩余后缀。对于带压缩状态的模型，文本前缀一致只是必要条件之一，能不能复用还要看压缩粒度与中间状态是否完备。

```mermaid
flowchart TD
    P[完整 prompt] --> M[前缀匹配]
    M --> H[可复用长度与缓存状态]
    H --> U[确定本轮待算后缀]
    H --> C[恢复历史访问关系]
    U --> A[分配新增位置]
    A --> B[本轮 batch]
    C --> B
    B --> F[模型读取历史并计算新增位置]
```

还有一个细节保证生成不会卡死。因为首枚输出 Token 必须由最后一个输入位置算出的 Logits 采样得来，通用的[前缀长度上限检查](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/schedule_batch.py#L1677-L1682) `_compute_max_prefix_len()` 会把可复用上限钉在 `input_len - 1`（开启输入 logprob 或特定缓存时还可能进一步缩短），确保至少留出必要的模型计算。选出的请求与区间组装进 `ScheduleBatch` 后，每轮结束完成的退出、新请求补进、未完成的继续留场，这正是 Continuous Batching 的运转方式。

## 四、输入与缓存怎样准备给 NPU

批选定之后，整数 Token ID 必须先经过 Embedding 才能变成浮点向量；至于张量里的哪几行属于哪条请求、对应序列里的第几个位置、算出的新 KV 该写到哪块物理槽位，则全部交给长度、位置和映射元数据来交代。

在固定实现里，输入数据并非在调度阶段就立刻搬上 NPU。先由 [`prepare_for_extend()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/schedule_batch.py#L2685-L2728) 把 Token ID 放进 CPU staging 并记好设备和主机侧序列长度，临到前向执行前，再由 [`resolve_forward_inputs()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/overlap_utils.py#L87-L114) 把暂存 ID 上传设备，最后由 [Worker 构造 `ForwardBatch`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/tp_worker.py#L631-L685) 把输入、位置和执行模式打包交付给模型。

拿六 Token 主例看，打包好的核心字段对应关系如下。

| 信息 | 六 token 主例 | 用途 |
|---|---|---|
| `input_ids` | A 到 F 的整数 ID，设备上的 `[6]` Tensor | Embedding 查表 |
| `positions` | `[0, 1, 2, 3, 4, 5]` | 位置编码和相关元数据 |
| `extend_seq_lens_cpu` | `[6]` | 本轮新增输入的长度 |
| `seq_lens` / `seq_lens_cpu` | `[6]` | 请求当前总长度，供设备或主机逻辑使用 |
| `out_cache_loc` | 为六个新位置分配的槽位索引 | 关联本轮输入与缓存写入位置 |
| `out_cache_loc_dsv4` | DeepSeek-V4 专用位置集合 | 关联压缩缓存等独立分配结果 |

如果这一轮刚好又拼进来一条需要新增 3 个 Token 的请求，打包后的 `input_ids` 就会首尾相接排成一维的 `[9]`，过完 Embedding 变成 `[9, H]`。虽然 9 行在显存里紧挨着排在一起，元数据仍然清清楚楚标出了两条请求各自的起止边界和历史长度。

```mermaid
flowchart TD
    S[ScheduleBatch] --> I[CPU 暂存 token ID]
    S --> L[长度与缓存位置]
    I -->|执行前搬运| D[设备 input_ids]
    D --> F[ForwardBatch]
    L --> F
    F --> E[Embedding 与模型层]
    F --> M[后端长度和页表元数据]
    M --> A[Attention 执行]
    E --> A
```

需要分清两个字段的语义，`positions` 是序列内部的逻辑位置编号，`out_cache_loc` 则是设备缓存里的写入槽位。进入 DSV4 NPU 后端后，[`store_cache()` 在写入滑窗缓存时](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2192-L2224)还会调用 `get_swa_out_cache_loc()` 把它换算成滑窗位置（有预备 metadata 就直接取，没有则从缓存池映射）。关于 DeepSeek-V4 的三套缓存池与非 A5 路径布局，详见下面折叠段。

<details markdown="1">
<summary>深入：V4 的 SWA、C4/C128 与 NPU 缓存布局</summary>

SWA（Sliding Window Attention）用较细的粒度保留近期上下文，更远的历史则交给压缩表示来承载。固定 V4 后端中，不同层按 `compress_ratio` 组合历史来源。

| 当前层的 `compress_ratio` | Attention 使用的历史来源 |
|---|---|
| `0` | 滑窗缓存 |
| `4` | 滑窗缓存，加上索引器选出的 C4 压缩条目 |
| `128` | 滑窗缓存，加上 C128 压缩历史 |

C4 和 C128 代表压缩比例，但它们并不是把每 4 个或 128 个 Token 简单取平均，也不只是改个 K/V shape，而是由[压缩器与索引器](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L1115-L1150)结合模型参数、输入与中间状态算出来的，其中 C4 还要在[压缩历史分发路径](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2047-L2189)里由索引器挑出后续读取的候选位置。

```mermaid
flowchart TD
    X[当前层新增输入] --> Q[生成查询 Q]
    X --> K[生成并写入滑窗 KV]
    X --> C[更新压缩器状态]
    C --> V[生成压缩 KV]
    V --> I{当前层压缩比例}
    I -->|C4| T[索引器选择压缩条目]
    I -->|C128| H[压缩历史]
    Q --> A[当前层 Attention]
    K --> A
    T --> A
    H --> A
```

图里画出的是逻辑数据依赖。真实执行时，写入、压缩和索引各有排布，多流环境下还会重叠，最终决定当前 Query 看到哪些历史表示的是这些状态的汇合结果。

在非 A5 的 BF16 路径上，[NPU 缓存池](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L40-L95)采用 `PA_ND` 布局，单池形状可写为 `[页数, 每页槽位数, 1, D]`，其中 `1` 代表共享 KV head，`D` 同时装下非旋转和旋转分量。查看[共享缓存访问与写入逻辑](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L481-L569)可以看到，`get_value_buffer()` 返回的就是同一个 key buffer，K 和 V 共享这一份存储。

寻址映射同样因池而异。SWA 走滑窗位置，[C4 与 C128 页表](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L316-L391)里 C4 从完整 Token 映射派生，C128 则有自己独立的请求页表，专用分配结果由 `DSV4OutCacheLoc` 经[公共钩子接入](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_common_hooks.py#L1-L65)。回到 A 到 F 这条请求，逻辑位置虽然一直记作 0 到 5，但各层实际落盘的历史形态随压缩路径变化，并不是每层都保存六份独立的多头 K/V。

</details>

## 五、DeepSeek-V4 一层怎样进入 Ascend 算子

在直接执行模式下，请求经由 ModelRunner 和 [`EagerRunner`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/model_executor/runner/eager_runner.py#L213-L378) 跨入 [`DeepseekV4ForCausalLM.forward()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L5081-L5155)，依次跑完 Embedding、多层 Decoder Layers 和末端归约，再经 LM Head 和 logits processor 算出词表分数，最终采样得到新 Token ID。

穿过 Embedding 之后，DeepSeek-V4 在[多路状态初始化阶段](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L4679-L4701)把二维的 `[T, H]` 扩展成 `[T, hc_mult, H]`。这里的 `hc_mult` 统计的是层间传递的多路状态流，和 Attention head 数不是一回事。每一层内部，mHC 先在子层前把多路状态混成供 Attention 或 MoE 使用的二维输入，算完后再把结果混回多路状态传给下一层。

```mermaid
flowchart TD
    X[多路 hidden states] --> P[mHC 前处理与归一化]
    X --> R[保留的多路状态]
    P --> A[MQALayer]
    A --> M[mHC 合并与下一子层准备]
    R --> M
    M --> F[MoE 专家计算]
    M --> R2[保留的多路状态]
    F --> O[mHC 合并]
    R2 --> O
    O --> Y[传给下一层]
```

实际融合实现里，图上相邻的几个操作常常会被合进同一个算子。从 [Decoder Layer 构造](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L2603-L2705)与[子层执行代码](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L3006-L3250)可以看到，`DeepseekV4DecoderLayer` 内部把注意力交给 `MQALayer`，专家前馈则复用了开启 `is_deepseek_v4=True` 的 `DeepseekV2MoE`，MoE 选出专家算完后合并贡献，至于是否触发跨卡通信取决于当前的并行布局与通信 backend。想一路追到底层 Ascend 共享 KV 算子入参，可以展开下面这段。

<details markdown="1">
<summary>深入：从 Query、缓存写入到 Ascend Attention 算子</summary>

在 NPU 的普通单流准备里，[查询前段投影](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L1750-L1774)先让输入依次通过 `wq_a`、归一化和 `wq_b` 得到本地 Q，同时[在 NPU Q 与共享 KV 准备路径中](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L1955-L1998)经 `wkv` 和归一化生成共享 KV 表示，再对对应位置分量施加 RoPE。虽然前段投影可能做算子融合，输入输出之间的逻辑关系不变。

设当前 Rank 分到 `n_local_heads` 个 Attention heads，head 维度为 `D`，查询中间维度为 `R`，六 Token 输入在各站的张量形状变化如下（这里保留符号维度，Flash 与 Pro 的具体数值各随模型配置）。

| 位置 | Tensor shape | 含义 |
|---|---|---|
| Embedding 输出 | `[6, H]` | 六个 token 的初始向量 |
| mHC 多路状态 | `[6, hc_mult, H]` | 在模型层间传递的多路表示 |
| Attention 子层输入 | `[6, H]` | 经过 mHC 前处理的输入 |
| 查询中间表示 | `[6, R]` | `wq_a` 对应的中间维度 |
| 投影并整理后的 Q | `[6, n_local_heads, D]` | 本 Rank 的有效查询 head |
| 送入 Attention 后端的 Q | `[6, n_kernel_heads, D]` | 可能按内核要求补齐 head 维 |
| 共享 KV 的写入数据 | `[6, D]` | 写入池时补成 `[6, 1, D]` |

Attention TP 切分之后，`n_local_heads` 是本 Rank 的有效分片数，而 [`_kernel_num_heads()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L960-L980) 还会按底层算子约束挑选实际执行宽度，必要时在[补齐与切片阶段](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L2219-L2255)先把 Q 的 head 维垫齐，算完再切回有效输出。

缓存写入和后端调用之间也有一次防重设计。在 [NPU `_forward_prepare()` 的准备、压缩与索引阶段](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L1955-L2095)，代码已经通过 `store_cache()` 把新增状态写进 SWA 并按层更新索引和压缩；返回之后，[`MQALayer.forward()` 直接调用 `attn_backend.forward(...)`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L2260-L2380) 并显式传入 `save_kv_cache=False`，避免重复写盘。注意 `attn_mqa` 虽然类型是 `RadixAttention`，这里只借用它保存的 head 数、缩放因子和 layer ID 等参数，真正执行时直接跳到后端的 `forward`。

在 [Attention 后端注册表](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/layers/attention/attention_registry.py#L166-L174)里，NPU 把 `dsv4` 绑定到 `DeepseekV4AscendAttnBackend`。进入[V4 后端分发入口](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2047-L2077)后，`compress_ratio` 为 0 的层走 `_forward_swa()`，其余受支持的压缩层走 `_forward_compressed()`，Prefill 与 Decode 通过查询数、长度、页表和状态区分，这条专用路径和通用 `ascend` 后端的 FIA 分支并不相同。

```mermaid
flowchart TD
    M[MQALayer.forward] --> P[准备 Q 并写入滑窗缓存]
    P --> C[按层更新压缩与索引]
    C --> B[DeepseekV4AscendAttnBackend.forward]
    B --> R{compress_ratio}
    R -->|0| S[仅滑窗路径]
    R -->|4 或 128| K[滑窗与压缩路径]
    S --> O[shared-KV Attention 算子]
    K --> O
    O --> V[输出位置变换与投影]
```

具体落到设备上，非 A5 目标路径在 [`_sparse_attn_ops()`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L41-L55) 中选中 `torch.ops.custom.npu_sparse_attn_sharedkv` 及配套 metadata 算子。在[窗口及压缩 Attention 参数组装处](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2078-L2189)，Q 采用 `TND`（Token、head、head_dim）排布，缓存采用 `PA_ND`，压缩层会额外传入压缩缓存与页表，C4 层再附带 `cmp_sparse_indices`。

至于多条请求拼在一起怎么切边界，看[查询边界构造代码](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1837-L1925)最直观。单条 6 Token Prefill 的 `cu_seqlens_q` 是 `[0, 6]`、序列长是 6；再拼进一条 3 Token 的新请求，边界就变成 `[0, 6, 9]`，算子据此切分每条请求的新 Q 区间，再配合 SWA 与压缩页表定位历史。

| 算子参数 | 回答的问题 |
|---|---|
| `q`、`cu_seqlens_q` | 本轮有哪些查询，每条请求占哪一段？ |
| `seqused_kv` | 各请求当前推进到多长？ |
| `ori_kv`、`ori_block_table` | 窗口内的历史表示在哪里？ |
| `ori_win_left`、`ori_win_right` | 查询可以访问怎样的窗口？ |
| `cmp_kv`、`cmp_block_table`、`cmp_ratio` | 使用哪种压缩历史，如何定位？ |
| `cmp_sparse_indices` | C4 查询选择哪些压缩条目？ |
| `sinks`、`softmax_scale`、`metadata` | 这层 Attention 需要的其他计算参数 |

就算有效长度同样是 6，每个 Query 实际能读到哪些历史，还要受滑窗范围、因果掩码、压缩比例和索引选择共同约束。Query 边界划分本轮请求，序列长度记录推进进度，池容量决定可分配上限，三个数各管各的。

算完 Attention 后，输出在[后处理阶段](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/models/deepseek_v4.py#L2380-L2600)做位置变换与输出投影，再回到 mHC 和 MoE。全部层跑完，Prompt 最后一个位置的隐藏表示送进 LM Head 和 logits processor，在 [Worker 的采样返回环节](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/tp_worker.py#L631-L725)得出首枚输出 `y1`。

下一轮普通 Decode，输入换成 `y1`（逻辑位置 6）。本地有效 Q 缩成 `[1, n_local_heads, D]`，后端补齐为 `[1, n_kernel_heads, D]`，Query 边界为 `[0, 1]`，序列长度推进到 7。之后照例写入新增 SWA、更新压缩状态并进入同一套 Attention 分支。压缩器还会按[Decode 压缩边界逻辑](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L393-L408)核对比例边界，普通 C4 Decode 要走到长度 8 才跨入下一个 4 Token 边界；停在长度 7 时虽然仍维护进行中的状态，却不会凭空多产出一条有效 C4 条目。上层 Python 负责组织这套调用，`torch_npu` 与 Ascend 执行栈承接真正的设备算子，而开启 Graph Replay 后则复用捕获好的算子序列以省去逐轮重复提交（但底层数据依赖依然成立）。

</details>

## 六、结果返回与持续生成

只要 `y1` 还没触发停止条件，服务端就会把 `y1` 喂回去预测 `y2`，再把 `y2` 喂回去预测 `y3`。把前三轮放在一张表里，缓存进度、C4 边界和采样输出之间的先后错位非常清楚。

| 轮次 | 执行前已经形成缓存的位置 | 本轮新增模型输入 | 本轮结束后的缓存进度 | C4 状态变化 | 采样输出 |
|---|---|---|---|---|---|
| Prefill | 无 | A 到 F，位置 0～5 | 位置 0～5 已处理，总长度 6 | 已处理到第一个四 token 边界之后 | y1 |
| 第一次普通 Decode | 位置 0～5 | y1，位置 6 | 位置 0～6 已处理，总长度 7 | 没有跨过新的四 token 边界 | y2 |
| 第二次普通 Decode | 位置 0～6 | y2，位置 7 | 位置 0～7 已处理，总长度 8 | 到达新的四 token 边界，可形成本边界对应的有效更新 | y3 |

表里的“缓存进度”记录的是哪些逻辑位置已经作为输入算过了，并不意味着显存连续或每层都存着一模一样的 K/V；C4 一列也只标明是否跨过压缩比例边界，具体内容仍由压缩器与索引器算出。如果 `y3` 触发了停止条件，请求当场结束，无需再为 `y3` 跑一轮前向；而开启 Chunked Prefill 时，整段 Prompt 可能拆成多轮算完，中间的 chunk 未必产生输出。

采出来的新 Token 会同时送往两个去向，一路留给下一轮生成，一路送往文本返回链。生成侧可以在[后续设备输入解析处](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/overlap_utils.py#L87-L114)直接从设备输出缓冲接走下一轮输入，省去一趟回主机再上传的折腾；但输出链终究要把数据交给 CPU 解码。因为任务提交给 NPU 时设备还没必算完，普通路径转成 Python 列表时要等真实数值就绪，而重叠调度会在[结果复制](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/utils.py#L150-L217)与[结果处理流程](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/scheduler_components/batch_result_processor.py)里先安排异步拷贝、随后再等待 `copy_done`，非阻塞提交只是允许后面的任务继续排队，并不会提前变出拷贝结果。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant H as 服务侧
    participant S as Scheduler
    participant E as 执行侧
    participant D as Detokenizer
    C->>H: Chat Completion
    H->>S: token ID 与生成参数
    S->>E: Prefill batch
    E-->>S: 首 token 与结果
    S->>S: 更新状态并检查停止条件
    S->>D: 已确认输出与状态
    D-->>H: 可输出文本
    H-->>C: SSE 增量
    loop 请求未结束
        S->>E: 下一轮生成工作
        E-->>S: 已确认 token 与新状态
        S->>S: 更新长度与停止状态
        S->>D: 已确认输出与状态
        D-->>H: 可输出文本
        H-->>C: 可用时发送 SSE 增量
    end
    S->>S: 结束请求并处理资源
    H-->>C: 结束事件
```

上面的时序图把 HTTP、Serving 和 TokenizerManager 简画为服务侧，把 Worker、ModelRunner 和设备计算合称为执行侧。Scheduler 更新完请求状态后，输出 ID 交给 [`DetokenizerManager`](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/managers/detokenizer_manager.py#L443-L490) 解码，再经 [Chat 流式返回入口](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/entrypoints/openai/serving_chat.py)以 SSE 推给客户端。需要注意，一次模型计算和一条 SSE 消息并不必一一对应，一个 Token 也不等于一个汉字，解码缓冲、流式发送间隔以及停止字符串检测都会影响每次推送出来的文本片段。如果线上启用了 DSPARK 投机解码，内部循环会多出候选与验证环节，具体差异收在下面折叠段里。

<details markdown="1">
<summary>启用 DSPARK 后，生成循环怎样变化</summary>

开启 DSPARK 后，外部的请求接入与返回链保持不变，变化发生在执行侧内部。公开 Worker 在 [DSPARK Prefill 路径](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L528-L640)跑完目标模型的同时，会一并取出草稿模型需要的 hidden states；随后在[候选、验证与提交循环](https://github.com/sgl-project/sglang/blob/dd83b54611897a5f80f4df59e69756bd2fb4b8ab/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L689-L939)中，由 proposer 提出候选块、目标模型并行验证，再按验证结果提交有效输出并推进状态。

```mermaid
flowchart TD
    S[已确认的请求状态] --> D[提出候选 token 块]
    D --> V[目标模型验证]
    V --> A[确定接受结果与下一状态]
    A --> U[提交有效长度和缓存状态]
    U --> O[已确认输出送往返回链]
    U --> E{请求是否结束}
    E -->|否| S
    E -->|是| F[结束请求]
```

草稿提出来的候选在通过验证前绝不会发给用户。`accept_lens` 和 `new_seq_lens` 决定这一轮究竟往前推进了几步，而 `TARGET_VERIFY` 会按每条请求的验证窗口同时组织多个 Query，因此不再像普通 Decode 那样只用 `[0, 1]` 表达单 Token 边界。普通生成的时间线框架依然成立，DSPARK 只是在其中叠加了接受数量与状态可见性的约束，具体窗口长度和并行方式各随配置与实现而定。

</details>

等请求命中 EOS、最大长度上限或其他停止条件后，Scheduler 会把它移出运行集合并回收独占资源。不过，如果命中的前缀符合缓存复用策略，相关物理块会被保留在缓存池里供后续请求使用，所以单条请求结束并不代表占用的显存会立刻全部退回分配器。

至于一条请求在调度器内部究竟如何从等待队列过审、组批 Prefill，又怎样无缝转入持续 Decode，下一篇 [Scheduler](sglang-scheduler-source-analysis.md) 会沿着源码继续展开。

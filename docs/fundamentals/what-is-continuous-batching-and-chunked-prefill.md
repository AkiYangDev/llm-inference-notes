# 什么是 Continuous Batching 与 Chunked Prefill？大模型推理调度器到底在调度什么

刚把大模型服务跑起来的人，往往很快会撞上两个看起来很矛盾的现象。

第一个现象出现在最朴素的批处理里。假设你把 4 条用户请求打包成一批送进 GPU，其中 3 个人只问了一句“今天适合洗车吗”，模型生成十来个字就结束了；第 4 个人让模型写一篇两千字的长文。结果前面 3 个人全都干等着，卡上的 3 个槽位白白空转，排队的新请求也进不来，必须等第 4 个人吐完最后一个字，整批才一起放行。

于是你换上了现代推理引擎，打开了 Continuous Batching（连续批处理）。前几分钟非常丝滑，64 个并发用户都在流畅地往外蹦字。可突然有一位用户贴了一份 32K 甚至 128K 的长文档进来，就在那一瞬间，正在流式输出的其他 63 个人同时卡住了一两秒，屏幕上的光标一动不动，等长文档读完才又一起恢复跳动。

这两个现象，正好对应了大模型推理调度器（Scheduler）演进中最核心的两步：**Continuous Batching** 和 **Chunked Prefill**。这篇文章不预设任何框架源码背景，用小数字算例和 7 张示意图，从头讲清大模型推理调度器每一轮到底在调度什么，以及它怎么在吞吐、首字延迟和吐字流畅度之间做取舍。

## 为什么传统静态批处理（Static Batching）在大模型上会失效

在早期的图像分类或 BERT 文本分类服务里，批处理（Batching）是一件非常直白的事。把 32 张图片拼成一个 `[32, 3, 224, 224]` 的张量，一次前向计算跑完，32 个分类结果同时出来，再接下一批 32 张图片。大家同进同出，步调完全一致。

大模型文本生成（Autoregressive Generation）彻底打破了这个前提，原因有两条：

1. **输出长度事先未知**：模型是一个字（Token）接一个字往外吐的，直到吐出结束符 `<EOS>` 或者撞上 `max_tokens` 上限才停。请求进来那一刻，调度器根本不知道它要跑 5 步还是跑 500 步。
2. **Decode 阶段极度吃显存带宽**：每生成一个 Token，显卡都要把几十到几百 GB 的模型权重从 HBM 显存完整读一遍。如果这一步只算 1 条请求，算力单元几乎全在晒太阳；只有把多条请求凑成一批一起算，读一次权重摊给几十条请求，机器吞吐才能上来（底层算术强度分析可参考 [Prefill 与 Decode 为什么性能不同](prefill-vs-decode-performance.md)）。

如果硬把传统的 **Static Batching（静态批处理）** 套在大模型上，就会出现严重的“木桶气泡”。来看一个只有 4 个槽位的小例子：

- 请求 A 只需要生成 **3** 个 Token；
- 请求 B 需要生成 **12** 个 Token；
- 请求 C 需要生成 **5** 个 Token；
- 请求 D 需要生成 **200** 个 Token；
- 此时请求 E 已经在队列外排队，急着进来计算。

在静态批处理下，整批必须对齐最慢的请求 D，一直跑到第 200 步才一起释放：

```mermaid
flowchart LR
    subgraph SB["Static Batching（静态批处理：整批必须等最慢的 D 跑完 200 步）"]
        direction TB
        A["槽位 1 · 请求 A<br/>3 步完成 → 空转 197 步"]
        B["槽位 2 · 请求 B<br/>12 步完成 → 空转 188 步"]
        C["槽位 3 · 请求 C<br/>5 步完成 → 空转 195 步"]
        D["槽位 4 · 请求 D<br/>持续生成 200 步（拖住整批）"]
    end

    Q["等待队列<br/>请求 E / F / G"] -. "干等 200 步才能入场" .-> SB
```

算一笔简单的账：4 个槽位 × 200 步 = 800 个槽位步，实际产出有效 Token 只有 `3 + 12 + 5 + 200 = 220` 个，**超过 72% 的槽位时间都在算毫无意义的 Padding**。不仅吞吐上不去，请求 A、B、C 明明早就生成完了，还要陪着 D 干等，端到端延迟也被拖垮。

这也是为什么 Anyscale 在经典的推理吞吐评测里，把静态批处理换成连续批处理后，在典型变长负载下能观察到高达 **23 倍**的吞吐提升，同时中位延迟反而明显下降（具体倍率取决于请求长度分布和硬件，但数量级差距就来自消灭这些空转气泡）。

## Continuous Batching：把“按整批等”改成“按单步换人”

2022 年 OSDI 论文 **Orca** 提出了一个如今几乎所有主流推理引擎（vLLM、SGLang、TensorRT-LLM 等）都在用的核心思路：**迭代级调度（Iteration-level Scheduling）**，在工业界通常叫做 **Continuous Batching**（TensorRT-LLM 称为 In-Flight Batching）。

它的想法非常朴素：既然模型本来就是一步一步（Iteration by Iteration）往前算的，为什么非要等整批结束才重新排班？调度器完全可以在**每一个生成步结束时**检查一次当前批次的状态：

1. **完成即退场**：第 3 步一结束，发现请求 A 吐出了 `<EOS>`，立刻把结果返回给用户，释放请求 A 占用的 KV Cache 显存页，把它移出运行批次。
2. **空位即补入**：紧接着在第 4 步开始前，看一眼等待队列和剩余 KV Cache 预算，直接把排队的请求 E 塞进刚空出来的槽位。

同样还是刚才那几条请求，换成 Continuous Batching 后，时间线立刻变紧实了：

```mermaid
flowchart LR
    subgraph CB["Continuous Batching（迭代级调度：每一步都能退场和插队）"]
        direction TB
        S1["槽位 1：请求 A (1~3步) → 立刻退场 → 请求 E 补位 (4~25步) → 请求 H 补位"]
        S2["槽位 2：请求 B (1~12步) → 立刻退场 → 请求 G 补位 (13~40步)"]
        S3["槽位 3：请求 C (1~5步) → 立刻退场 → 请求 F 补位 (6~30步)"]
        S4["槽位 4：请求 D (1~200步，全程不受干扰继续生成)"]
    end
```

这里有一个新手读到这里经常会冒出来的疑问：**请求 E 刚进来，它要先做 Prefill（比如输入 500 个 Token），而正在跑的请求 B、C、D 处于 Decode 阶段（每条只算 1 个新 Token），它们长度和阶段都不一样，怎么塞进同一次 GPU 前向计算？**

答案是 Orca 同期提出的 **Selective Batching（选择性批处理）**，在今天的代码里通常体现为 **Ragged / Packed Token Batching**。把 Transformer 一层的算子拆成两类，你会立刻明白为什么能拼：

- **Token 无关的线性层（QKV 投影、O 投影、MLP / MoE）**：它们只做矩阵乘法，本质上是把每个 Token 的隐藏向量乘上同一套权重矩阵。这些层根本不在乎第 17 个 Token 来自请求 E 的 Prompt，还是来自请求 B 的第 8 个生成字。把所有请求的 Token 压扁拼成一个一维序列 `[T_total, hidden_size]`，就能直接送进一次大矩阵乘法一起算完，连 Padding 都不需要。
- **依赖上下文的 Attention 层**：只有 Attention 需要区分“哪些 Token 属于同一条请求、要去读哪几页历史 KV Cache”。所以现代引擎（如 FlashAttention varlen、PagedAttention、FlashInfer）会附带一份轻量元数据（每条请求的序列长度、KV 页表索引），在 Attention 算子内部按请求各自隔离开来算，算完之后输出又拼回 `[T_total, hidden_size]`，继续走下一层线性层。

```mermaid
flowchart TD
    IN["混批输入 Token（无 Padding 压平拼接）<br/>Req E (Prefill 500 tok) + Req B/C/D (Decode 各 1 tok) → 共 503 tok"]
    IN --> LIN1["QKV 线性投影<br/>所有 503 个 Token 合并成一次大 GEMM"]
    LIN1 --> ATTN["Attention 层（按请求元数据隔离）"]
    ATTN --> A1["Req E：500 × 500 因果自注意力<br/>写入 E 的新 KV 页"]
    ATTN --> A2["Req B / C / D：各自 1 × 历史长度<br/>读取各自 Paged KV Cache"]
    A1 --> MERGE["重新拼回 [503, H]"]
    A2 --> MERGE
    MERGE --> LIN2["O 投影 + MLP / MoE<br/>再次合并成一次大 GEMM"]
```

把 **Continuous Batching**、**Selective Batching** 和 **PagedAttention**（把 KV Cache 切成固定大小的显存页按需分配，避免连续显存碎片，详见 [什么是 KV Cache](what-is-kv-cache.md)）三块拼在一起，现代大模型推理引擎的第一代骨架就搭成了。

## 新麻烦来了：为什么长 Prompt 一进来，所有人还是会一起卡住？

Continuous Batching 解决了“短请求陪长请求空转”的问题，但它马上暴露了第二个棘手的矛盾：**Prefill 和 Decode 的单步耗时差得太远了**。

来看一组贴近真实线上服务的数量级对比：

- 32 个正在 Decode 的并发用户，这一步一共只需要算 32 个新 Token，在显卡上可能只要 **30 ms**。每个用户每秒能看到三十多个字，体感非常流畅。
- 此时突然来了一条带长文档的请求 X，输入 Prompt 长达 **16,384 个 Token**。显卡要把这 16K Token 一次性算完 Prefill，可能需要 **1,200 ms**。

现在调度器面临一个两难选择：

- **如果选“Prefill 优先”（抢占插入）**：为了不让请求 X 的首字等太久，调度器先暂停 Decode，或者把 16K Prefill 整块塞进当前迭代。结果这一轮计算瞬间从 30 ms 飙升到 1,200 ms，正在流畅看字的 32 个用户全部被硬生生卡住 1.2 秒。这就是 **Generation Stall（生成停顿）**，体现在指标上就是 TPOT / ITL 的 P99 尾延迟剧烈抖动。
- **如果选“Decode 优先”（先让老用户说完）**：32 个老用户是不卡了，但请求 X 只能在队列里一直干等，可能等上十几秒才能开始算第一个字，TTFT（首字延迟）直接崩掉。

```mermaid
flowchart LR
    T1["Iter 1 · Decode 32条<br/>30 ms"] --> T2["Iter 2 · Decode 32条<br/>30 ms"]
    T2 --> STALL["Iter 3 · 整块长 Prefill (16,384 tok)<br/>耗时 1,200 ms<br/>32 个 Decode 用户集体卡死 1.2 秒"]
    STALL --> T4["Iter 4 · Decode 32条<br/>30 ms"]
    T4 --> T5["Iter 5 · Decode 32条<br/>30 ms"]
```

这种“一条长输入拖垮全场输出流畅度”的现象，就是大模型推理里著名的 **Prefill-Decode 干扰（PD 干扰）**。在只有单一集群、不想把机器拆成两套时，怎么化解它？

## Chunked Prefill：把大象切成均匀小块，塞进每一次 Decode

2024 年 OSDI 论文 **Sarathi-Serve** 给出了一个非常优雅的解法：**Chunked Prefill（分块预填充）** 搭配 **Stall-Free Batching（无停顿混批）**。如今 vLLM 和 SGLang（通过 `--chunked-prefill-size` 参数）都已经把它做成了标配能力。

核心动作只有一句话：**不再一口气算完一条超长 Prompt，而是按固定的 Token 预算把它切成若干个均匀的小块（Chunk），每一轮迭代只算其中一块，同时把正在 Decode 的请求绑在同一轮里一起算。**

还是刚才那条 16,384 Token 的请求 X，假如我们把 `chunked_prefill_size` 设为 `2048`：

1. 请求 X 的 Prompt 被切成 **8 块**，每块 2,048 个 Token。
2. 第 1 轮迭代：把 **Chunk 1（2,048 tok）** 和 **32 个 Decode Token** 拼成一个 2,080 Token 的混合批（Hybrid Batch），一次前向跑完。32 个用户各自拿到新字，请求 X 算完前 2,048 个 Token 并把它们的 KV 写进显存。
3. 第 2 轮迭代：算 **Chunk 2（2,048 tok，Attention 时顺便读取 Chunk 1 刚写好的 KV）** + **32 个 Decode Token**。
4. 如此循环 8 轮，直到第 8 轮算完最后一个 Chunk，请求 X 吐出自己的首字，下一轮正式加入 Decode 队伍。

```mermaid
flowchart LR
    I1["Iter 1 · 混合批<br/>Chunk 1 (2048) + 32 Decode<br/>~160 ms"] --> I2["Iter 2 · 混合批<br/>Chunk 2 (2048) + 32 Decode<br/>~160 ms"]
    I2 --> I3["Iter 3 · 混合批<br/>Chunk 3 (2048) + 32 Decode<br/>~160 ms"]
    I3 --> I4["... 共 8 轮平稳推进 ...<br/>Chunk 8 结束输出 X 首字"]
    I4 --> I5["Iter 9 · 纯 Decode<br/>33 条 Decode<br/>~30 ms"]
```

Chunked Prefill 带来的好处不只是“把 1.2 秒的大卡顿摊薄成几次百毫秒的小延迟”，它其实同时赚到了**三笔工程红利**：

1. **消除长尾停顿（Stall-Free）**：每一轮迭代的计算量都被 `chunked_prefill_size` 锁在可控上限内，不会因为某一个用户突然贴了 100K 文本就把整台机器的 ITL 砸穿。
2. **让 Decode 搭 Prefill 的算力便车（Piggybacking）**：单独跑 32 条 Decode 时，显卡把庞大的模型权重读进片上，算力单元却只用了不到 10%；现在顺手捎带一块 2,048 Token 的 Prefill，在线性层和 MLP 里共用**同一遍权重读取**，相当于用几乎不额外增加权重搬运的代价，把闲置的矩阵算力吃满。
3. **压低长上下文的峰值显存，防止 Prefill OOM**：如果不分块，一条 128K 的 Prompt 一次性前向，中间层激活张量（Activations）和临时缓冲会瞬间暴涨几十 GB，极易直接 OOM；分块之后，每一轮只需要为 `chunked_prefill_size`（比如 4096 或 8192）个 Token 分配激活显存，大幅拉高了单机能承接的最大上下文长度。

### 但 Chunk 并不是越小越好

刚接触 Chunked Prefill 时，很容易觉得“既然切块能防卡顿，那我把 chunk 设成 256 或 512，岂不是最丝滑？”。真实线上跑一圈就会发现，Chunk 大小是一个典型的**双向权衡**：

- **Chunk 太小，Attention 会重复读历史 KV Cache**：算第 1 块时读 0 历史 KV；算第 2 块时要读第 1 块的 KV；算第 \(k\) 块时要把前面 \(1 \sim k-1\) 块的 KV 全读一遍。一条 128K 的长文档，如果切成 64 块（每块 2K）而不是 16 块（每块 8K），前面写进 HBM 的 KV Cache 会被反复读取好几倍，Attention 带宽开销暴增，长文档的 TTFT 明显变慢。同时在多卡分布式下，每多切一块就多跑一轮通信和尾块对齐开销。
- **Chunk 太大，又退化回大卡顿与高显存**：Chunk 设到 16K 或 32K 时，单轮混合批的耗时重新拉长，Decode 的延迟毛刺回来，峰值激活显存也会逼近 OOM 红线。

所以在生产调优里，Chunk 大小既要看延迟门槛和峰值显存，还要配合 DP 折算、页对齐和通信轮次来定（具体在 Ascend 910C 上为什么把 chunk 从 8192 改到 8320 吞吐反而略降，可以看实测分析 [Prefill chunk 应该怎么选](../performance/deepseek-v4-prefill-chunk-size-selection.md)）。

## 调度器每一轮到底在算哪四笔账？

讲完 Continuous Batching 和 Chunked Prefill，我们回到标题的后半句：**大模型推理调度器（比如 SGLang 的 Scheduler）每一轮循环，到底在干什么？**

很多初学者以为调度器就是个简单的 `FIFO` 队列，来一条塞一条。其实一个成熟的推理调度器每一轮都在同时盯紧四笔账：

```mermaid
flowchart TD
    Q["1. 等待队列（Waiting Queue）<br/>按前缀复用（LPM）或先来先服务排序"] --> ADM["2. KV Cache 准入检查<br/>查 RadixCache 命中长度 + 剩余空闲 KV 页够不够"]
    ADM -- "显存足够" --> POLICY["3. 选批与预算决策<br/>跑纯 Decode / 纯 Prefill / Chunked 混合批？<br/>是否达到补批间隔与最大 Token 预算？"]
    ADM -- "KV 池快满" --> RETRACT["退避 / 抢占（Retract / Preemption）<br/>暂存或换出部分正在 Decode 的请求<br/>防止整批死锁 OOM"]
    POLICY --> DISPATCH["4. 组装 ForwardBatch 下发执行<br/>CPU 准备下一轮元数据与 GPU/NPU 计算异步重叠"]
    DISPATCH --> DONE["本轮结束：过滤出已完成请求释放 KV<br/>未完成请求留回 Running Batch 进入下一轮"]
    DONE --> Q
```

把这四笔账拆开看，很多平时让人困惑的调度参数立刻就对上号了：

1. **排队策略与前缀缓存命中（Prefix-Aware Scheduling）**：在 SGLang 里，等待队列并不只是傻等先来后到。默认常用 **LPM（Longest Prefix Match，最长前缀匹配）** 策略，优先把共享同一段 System Prompt 或同一份长文档的请求排在一起调度，让它们连续命中 RadixCache，省掉大片重复 Prefill 计算。
2. **KV Cache 准入与防死锁退避（Admission & Retract）**：即使等待队列排了 500 条请求，只要当前剩余 KV 页不足以容纳新请求的输入（再加上一点安全余量），调度器就会拒之门外。更棘手的是，**正在 Decode 的老请求每步都在变长，它们自己就能把剩下的 KV 池吃光**。一旦发生这种情况，调度器必须触发 **Retract（退避/抢占）**，忍痛把少数正在生成的请求先踢回等待队列、释放它们的 KV 页，等其他请求跑完释放显存后再重新接回来续算。
3. **Token 预算与补批节奏（Budget & Refill Cadence）**：这一轮最多允许塞多少个 Token？什么时候该把等待队列里的新请求补进 Decode 批次？这里有一个反直觉的工程细节：在开启计算图（CUDA Graph / ACL Graph）的 SGLang 服务里，**解码批次空出一个位置时，并不总是立刻插一条 Prefill 进来**，因为频繁打断纯 Decode 节奏去跑小 Prefill，反而可能破坏图重放效率、拉低整机吞吐。有时攒够几轮再集中补批，整体吞吐和延迟反而更稳（具体机制可看 [解码批次空出一个位置，为什么不立刻补一条请求？](../performance/decode-batch-prefill-refill.md) 和 [SGLang 补批怎么调](../performance/sglang-prefill-decode-interval-tuning.md)）。
4. **CPU 调度与设备计算的异步重叠（Overlap Scheduling）**：Decode 一步有时只有十几二十毫秒。如果 CPU 每次都傻等 GPU/NPU 算完、把采样结果拷回主机、再慢悠悠跑 Python 调度逻辑，设备时间线上就会出现大片空白空泡。现代引擎（如 SGLang 的 Overlap Scheduler）会让 CPU 提前一拍把下一轮的 `ForwardBatch` 准备好送进执行队列，把调度开销藏进设备计算时间里。

## 有了 Chunked Prefill，为什么还要做 PD 分离？

学完 Chunked Prefill，几乎所有人都会问同一个问题：**既然切片混批已经能把长 Prefill 和 Decode 揉在一起跑、还能互相搭算力便车，那为什么大规模线上集群还要折腾 [PD 分离](../sglang/what-is-pd-disaggregation.md)？**

把两者的核心差异摆在一张表里，边界就非常清楚了：

| 对比维度 | Chunked Prefill（单实例内混批） | PD 分离（跨实例物理拆分） |
|---|---|---|
| **隔离方式** | 软隔离：把大 Prefill 切碎，控制单轮干扰上限 | 硬隔离：Prefill 机和 Decode 机彻底分开，互不抢卡 |
| **ITL / TPOT 稳定性** | 明显优于不切片，但混批轮次仍比纯 Decode 慢 | 极稳，D 端可以全程跑纯 Decode 和满血计算图 |
| **并行拓扑灵活度** | P 和 D 必须共用同一套 TP / DP / EP 配置 | P 端和 D 端可各自配最适合的并行策略和量化方案 |
| **硬件与运维前提** | 部署最简单，单机即可生效，无需跨机传 KV | 需要高带宽 RDMA / HCCS 互联传 KV，且要管好 P/D 配比 |
| **典型适用场景** | 中小集群、并发不大、追求简单高性价比部署 | 大规模高并发在线服务、严格 TTFT + TPOT 双 SLO 场景 |

在实际生产里，**两者并不是二选一的替代关系，常常同时开启**。哪怕集群已经拆成了 PD 分离，P 端机器面对 128K 超长文档时依然需要开 Chunked Prefill，此时它的首要作用不再是保护 Decode，而是**把单步峰值激活显存压在安全线以内，同时让多条长 Prefill 请求更平滑地推进**。

把四代调度架构放在同一张演进图里，你可以一眼看清每一代技术到底是在解决上一代留下的哪个问题：

```mermaid
flowchart LR
    G1["1. Static Batching<br/>同进同出，短请求陪长请求空转"] -- "按单步退场与补位" --> G2["2. Continuous Batching<br/>消除空转气泡，吞吐暴涨"]
    G2 -- "长 Prompt 整块插入拖垮 ITL" --> G3["3. Chunked Prefill<br/>大块切片 + 混批搭便车<br/>单实例内平衡 TTFT 与 ITL"]
    G3 -- "高并发严格 SLO + 异构并行诉求" --> G4["4. PD 分离 + P 端 Chunked<br/>物理硬隔离，各自配最优并行与图档"]
```

## 新手最容易踩的 4 个理解误区

1. **把“客户端并发数”当成“调度器每步同时算的 Batch Size”**：你在压测工具里开了 1,024 并发，不代表显卡里每一步真的在同时算 1,024 条请求。受限于 KV Cache 池容量、`max_running_requests` 和补批策略，真正进到 `running_batch` 里的可能只有每卡几十条，剩下的全在等待队列里排队（真实日志对照见 [压测开了 1,024 并发，为什么每卡只有 90 多条请求在解码？](../performance/sglang-concurrency-vs-decode-batch.md)）。
2. **以为开了 Chunked Prefill 就完全不影响 Decode 延迟**：切片只是把 1.2 秒的悬崖拆成了多次百毫秒的小坡，只要还在同一张卡上混批，带 Chunk 的那一轮一定比纯 Decode 慢；想要彻底消除干扰，才需要走 PD 分离。
3. **以为 Chunk 切得越小，系统越快越稳**：切太碎会造成前面已算完的 KV Cache 被反复从 HBM 读出，反而拖慢长文档 TTFT，还会增加多卡通信次数。
4. **以为调度器只管排队列，不管显存**：在推理引擎里，调度器是 KV Cache 显存池的唯一大管家。接纳多少请求、什么时候拒绝、显存吃紧时把谁 Retract 出去，全部由调度器说了算。

## 下一步怎么接着读

如果你已经对 Continuous Batching、Chunked Prefill 和调度器的四笔账有了清晰画面，接下来可以按自己的兴趣往两条路深入：

- **想直接看真实代码怎么写**：先读 [SGLang Decode 源码第一课](sglang-decode-source-reading-primer.md)，再进入 [SGLang Scheduler 源码解析](../sglang/sglang-scheduler-source-analysis.md)，把今天看到的 Waiting Queue、Running Batch 和 ForwardBatch 对应到真实源码行。
- **想看线上调参和性能实战**：顺着读 [解码批次空出一个位置，为什么不立刻补一条请求？](../performance/decode-batch-prefill-refill.md)、[SGLang 补批怎么调](../performance/sglang-prefill-decode-interval-tuning.md) 和 [Prefill chunk 应该怎么选](../performance/deepseek-v4-prefill-chunk-size-selection.md)，看看这些调度参数在真实 Ascend 集群上是怎么影响吞吐和延迟的。

## 参考资料

- Gyeong-In Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022（提出 Iteration-level Scheduling 与 Selective Batching）。
- Amey Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024（提出 Chunked Prefill 与 Stall-Free Batching）。
- Anyscale Blog, *How continuous batching enables 23x throughput in LLM inference while reducing p50 latency*, 2023。

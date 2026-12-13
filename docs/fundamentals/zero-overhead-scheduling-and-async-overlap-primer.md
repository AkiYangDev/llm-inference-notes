# 什么是零开销调度（Zero-Overhead Scheduling）与异步 Overlap？CPU 调度是怎么拖慢 GPU / NPU 的

很多做大模型推理优化的人都踩过同一个坑：明明已经把模型完整录进了 CUDA Graph 或昇腾 ACL Graph，单层算子之间的发射碎片全都消掉了，可拉出 Profiling Trace 一看，**每两步 Decode 之间依然横着一道 2 到 4 毫秒的纯白空泡**。

算一笔直接的账。线上稳态 Decode 跑一次模型前向往往只有 **8 到 15 毫秒**（开启 5 草稿投机解码也只有 **20 到 25 毫秒**）。每步末尾因为等 CPU 干活白白空转 3 毫秒，整台 8 卡甚至 64 卡超节点 **15% 到 30% 的昂贵算力** 就这样原地蒸发了。

这道空泡的根源很清晰：**CUDA Graph / ACL Graph 只消灭了单步前向内部的算子发射开销，却拦不住两步前向之间的 CPU 同步等待。**

现代高性能推理引擎（SGLang、vLLM V1、DeepInfer）解决这道空泡的核心架构，就是**零开销调度（Zero-Overhead Scheduling，简称 ZOS）与异步 Overlap**。它的目标不是把 CPU 代码加速到 0 毫秒，而是让 CPU 干活的时间**完全藏在 GPU / NPU 算模型的窗口里**。只要 CPU 单步耗时短于设备单步耗时（\(T_{\text{cpu}} < T_{\text{device}}\)），从设备时间线上看，主机调度开销就真正降到了 **0**。

这篇文章用 7 张图把这套机制从头拆透：

1. 两步 Decode 之间，CPU 到底在干哪 5 件事，为什么能拖慢几毫秒。
2. 核心难题怎么解：CPU 连第 `N-1` 步吐了什么字都还不知道，怎么提前把第 `N` 步发给 GPU / NPU。
3. SGLang、vLLM V1 和 DeepInfer 三套引擎分别怎么把异步调度落到代码里。
4. 工程落地最容易翻车的 4 条红线（结构化输出、KV 提前释放踩脏、双缓冲隔离、隐形同步刺客）。
5. 怎么用 \(T_{\text{cpu}}\) 与 \(T_{\text{device}}\) 的比例，一眼判断你的业务开了 ZOS 到底能赚多少。

```mermaid
flowchart LR
    subgraph Sync["传统同步调度：CPU 与设备交替发呆"]
        direction LR
        C1["CPU 调度 N-1"] --> G1["GPU/NPU 算 N-1"] --> W1["synchronize 等结果<br/>+ CPU 后处理 + 调度 N<br/>（设备完全空转 2-4 ms）"] --> G2["GPU/NPU 算 N"]
    end
    subgraph Async["零开销调度 / 异步 Overlap：CPU 完全藏进设备窗口"]
        direction TB
        DEV["设备流：算 N-1（前向+采样） =====> 设备端微核修补 =====> 算 N（前向+采样） =====> 算 N+1"]
        HOST["CPU 侧：提前发 N --------> 趁设备算 N 结算 N-1 并回包 ---> 提前发 N+1 --------> 结算 N"]
    end
```

## 一、两步 Decode 之间，CPU 到底在干哪 5 件事？

同步调度的推理循环非常直觉，写成伪代码只有四行：

```python
while True:
    batch = scheduler.schedule_next_batch()      # 1. 选请求、分 KV、拼元数据
    output = model_runner.forward(batch)         # 2. 发给 GPU / NPU 执行
    token_ids = output.sampled_ids.cpu().tolist()# 3. 同步死等结果拷回主存
    scheduler.process_result(batch, token_ids)   # 4. 判 EOS、推进状态机、发 SSE
```

问题就锁死在第 3 行那次 `.cpu().tolist()`（或显式 `synchronize()`）上。只要 CPU 等着拿回第 `N-1` 步的采样结果，整条时间线就被切成“设备干完停下来 → CPU 干完再发车”的串行接力。

在这个步间空窗里，CPU 实际要串行跑完 5 项躲不掉的工作：

1. 先做同步等待与 D2H 拷贝。CPU 停在栅栏处等设备流跑完最后一层算子和采样核，再跨 PCIe 把 `sampled_token_ids`（以及投机解码的 `num_accepted_tokens`）拷回主存。
2. 接着更新请求状态并回收 KV。把新 token 追加进每条请求的 `output_ids`，逐条检查是否命中 `eos_token_id`、`stop_strings` 或 `max_tokens` 上限，把结束请求的 KV Cache 物理页归还给页表分配器。
3. 随后推进结构化输出状态机。如果请求带了 JSON Schema 或正则约束，CPU 必须把刚吐出的 token 喂给 XGrammar / Outlines 状态机，再算出下一步覆盖 128K 到 256K 词表的合法掩码（Bitmask）。
4. 再做增量反分词与流式回包。把新 token ID 转成 UTF-8 文本碎片，通过 ZMQ / IPC 发给前端进程或刷进 SSE 网络流。
5. 最后执行下一轮合批与元数据打包。扫描等待队列看有没有新请求入批、计算 KV 预算、重新组装 `input_ids`、`positions`、`block_tables`（KV 页表）和 Attention 辅助索引，最后异步拷贝到设备端。

```mermaid
flowchart TD
    S["第 N-1 步设备计算完成"] --> A["1. D2H 拷贝与 synchronize<br/>拉回 token_ids / 接受数"]
    A --> B["2. 更新请求历史、判 EOS<br/>回收已完成请求的 KV 页"]
    B --> C["3. 推进 XGrammar 状态机<br/>生成下一步大词表 Bitmask"]
    C --> D["4. 增量 Detokenizer<br/>跨进程 IPC 推送流式 SSE"]
    D --> E["5. 第 N 步重新组批<br/>拼装页表与元数据并 H2D"]
    E --> NEXT["GPU / NPU 才收到第 N 步指令！<br/>上述全程设备都在原地空转"]
```

并发拉到 64 到 256 条请求时，上面 5 步叠在 Python GIL 竞争上，x86 主机就会花掉 1 到 3 毫秒；放到单核性能更弱的 ARM / aarch64 主机（如昇腾 950DT 服务器）上，这笔主机开销会直接拉到 3 到 5 毫秒。

## 二、核心悖论：不知道上一步吐了什么字，怎么提前发下一步？

要让设备不停下来，唯一办法是**不等第 `N-1` 步算完，CPU 就提前把第 `N` 步的前向计算塞进设备命令队列**。

到这里立刻会撞上一堵看似绕不过去的逻辑墙：CPU 准备发第 `N` 步时，第 `N-1` 步的采样和草稿还跑在 GPU / NPU 上，结果压根没回到主存。CPU 手里缺了三项关键事实：

1. **不知道上一步采出的 `next_token_id`**，而它正是老请求在第 `N` 步的输入 token。
2. **不知道上一步有没有请求撞到 `EOS` 结束**，CPU 还没法把它从 Batch 里踢出去。
3. **开了投机解码（MTP / EAGLE / DSpark）时，不知道上一步到底接受了几个草稿**，因此连第 `N` 步真实的上下文总长度 `seq_len`（`seqlens_k`）都算不准。

现代推理引擎用三招严丝合缝的工程设计，直接把这三项数据依赖全部解开。

### 第一招：输入 Token 滞后 → 占位符先发车，设备端微核现场拼接

仔细想一想，第 `N-1` 步刚采出来的 `next_token_id` 算完后躺在什么地方？**它本来就躺在 GPU / NPU 显存里！**

传统同步调度非要把它 `GPU → CPU → GPU` 绕一圈，纯粹是自己给自己找事。异步调度的做法极其干脆：
- 对刚进批次的**新请求**，CPU 把真实的 `input_ids` 写进输入缓冲。
- 对上一轮就在跑的**老请求**，CPU 不填具体词表 ID，只填一个**索引指针**，告诉设备“你去显存里上一轮输出缓冲的第 `j` 号槽位自己取”（在 SGLang 里叫 `future_indices` / `FutureMap`，在 DeepInfer 里叫 `remap[i] = j`）。
- 因为第 `N` 步和第 `N-1` 步排在**同一条设备计算流（Stream）**上，硬件严格保证第 `N-1` 步采样写完显存之后，才启动第 `N` 步开头那个极小的**设备端修补 Kernel**（耗时仅几微秒）。修补核当场把显存里的 `prev_sampled_token[j]` 拷贝到第 `N` 步的 `input_ids[i]`，紧接着直接启动主模型！

```mermaid
flowchart LR
    CPU["CPU 提前准备第 N 步输入"] --> NEW["新请求（remap = -1）<br/>CPU 填入真实 fresh_input_ids"]
    CPU --> OLD["老请求（remap[i] = j）<br/>CPU 只填槽位索引，不等 D2H"]
    PREV["设备端显存（第 N-1 步刚算完）<br/>prev_sampled_ids / prev_accepted"] --> PATCH["设备端修补微核（耗时微秒级）<br/>按 remap 现场拼接 input_ids<br/>并修正真实 seqlens_k"]
    NEW --> PATCH
    OLD --> PATCH
    PATCH --> MAIN["立刻执行第 N 步主模型前向<br/>全程零 CPU-GPU 往返！"]
```

### 第二招：投机解码接受长度未知 → 乐观预留页表 + 设备端差值修正

开启投机解码后，如果每轮最多提议 `nextn = 5` 个草稿，CPU 发射第 `N` 步时并不知道上一步实际接受了 1 个、3 个还是 5 个。

引擎用两步配合完成**乐观推进与现场纠偏**。第一步由 CPU 侧按最坏上限提前分配 KV 页表，假设上一步接受了满额 `nextn` 个草稿，先按最大值 `max_k` 把物理 KV 块表预分配齐，从物理上杜绝设备端现场写越界。第二步由设备端微核在第 `N` 步前向开始前做 1 行标量修正，读取显存里上一步的真实接受数 `prev_num_accepted[j]`，把 CPU 乐观写入的 `seqlens_k` 扣掉多余的假定步数、加回真实接受数（`sk = sk - nextn + prev_accepted`），精确无误地喂给 Attention 核。

### 第三招：EOS 停止滞后 → 允许“多算 1 步，结算时静默丢弃”

如果请求 A 其实在第 `N-1` 步已经生成了 `EOS` 结束符，但 CPU 要等到第 `N` 步已经发车、正在后处理第 `N-1` 步结果时，才会发现请求 A 结束了。

系统处理方式非常干脆：**第 `N` 步里，请求 A 在设备端确实多跑了 1 步（产出 1 个无用 token），CPU 在结算第 `N-1` 步时直接向用户返回结束信号，并在后续结算时直接丢弃多跑的那 1 个废 token，绝不发送给客户端。**

```mermaid
flowchart TD
    S1["设备执行第 N-1 步：请求 A 采出 EOS（此时 CPU 还不知道）"] --> S2["CPU 提前发射第 N 步（批次里仍包含请求 A）"]
    S2 --> S3["趁设备跑第 N 步，CPU 结算第 N-1 步：发现请求 A 命中 EOS！"]
    S3 --> S4["CPU 立刻向客户端推送请求 A 完成"]
    S4 --> S5["第 N 步算完后，静默丢弃请求 A 多算的 1 个废 token，安全回收 KV"]
```

算一笔收益账：一条平均输出 500 个 token 的请求，多算 1 步浪费的计算量只有 **0.2%**（1 / 500），换来的却是整条请求 500 步全程砍掉 **15% 到 30%** 的步间主机气泡。这就是异步调度成立的核心经济性。

## 三、三大主流引擎怎么落地？SGLang、vLLM V1 与 DeepInfer 对照

原理相通，但不同引擎因为目标硬件和特性重点不同，工程落地各有侧重。

### 3.1 SGLang：Zero-Overhead Batch Scheduler（`event_loop_overlap`）

SGLang 是业界最早把零开销调度做成默认主路径的推理框架之一。它的核心结构由三块咬合。第一块是负数索引约定（`FutureMap`），调度器提前准备第 `N` 步 Batch 时，把所有等待上一步结果的槽位映射成负的 `future_indices`；设备端进入模型前向之前，通过 `resolve_future_token_ids` 核直接用索引从显存里的 `future_token_ids_map` 取出真实 token 替换掉负数占位符。第二块是独立 `copy_stream` 异步回传，上一步采样结果通过专用拷贝流异步 D2H，不阻塞主计算流。第三块是三套错峰时钟，在 Overlap 模式下，CPU 侧的 `Req.seqlen`、设备端前向边界以及异步中继缓冲永远故意错开 1 步（具体源码字段交接可见 [SGLang 投机解码调度源码解析](../speculative-decoding/sglang-speculative-decoding-scheduler-source-analysis.md)）。

### 3.2 vLLM V1：独立 EngineCore 进程 + 持久化增量输入 + 异步占位

vLLM 在 V1 架构重构中把异步调度和主机瘦身结合到了一起。首先它把 HTTP API Server、Tokenizer 和 Detokenizer 彻底剥离到独立前端进程，让核心调度器 `EngineCore` 避开 Python GIL 争抢，专注跑极简热路径。其次引入持久化输入缓冲（Persistent Input Batch），利用稳态 Decode 连续两步活跃请求 95% 以上重合的特征，只在持久化数组上做增量增删（Diff Update），不再每步从零重拼整张元数据表，把 CPU 准备时间本身压到亚毫秒级。最后再叠加前一步占位发射、设备端原地回填真实 token、延迟 1 步结算停止的异步流水线。

### 3.3 DeepInfer Ascend 950DT：三图共享池 + ZOS 四阶段环 + 零拷贝映射内存

在昇腾 950DT 这类 aarch64 主机且启用 DSpark 投机解码与 XGrammar 结构化输出的 23 ms 极限场景里，DeepInfer 把 ZOS 推到了更细的粒度（详见 [三图共享内存池与 ZOS 异步调度源码拆解](../performance/deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)）。

它没有把一整步录成单张大图，而是**刻意拆成三张同流串行的 ACLGraph（主模型图 → 采样验证图 → DFlash 草稿图，共用同一块 `graph_memory_pool` 零额外显存）**，再配合四阶段异步环把 XGrammar 也严丝合缝藏进了重叠窗口：

```mermaid
flowchart LR
    P1["阶段 1：CPU 写 remap<br/>发射图 1（Main 主模型 40+ 层）"] --> P2["阶段 2（NPU 正算图 1 的十余 ms）：<br/>CPU 结算第 N-1 步结果<br/>+ 推进第 N 步 XGrammar 状态机"] --> P3["阶段 3：CPU 发射图 2（采样，用刚算好的 Mask）<br/>+ 图 3（DFlash 草稿）"] --> P4["阶段 4：只记录 sample_end_evt<br/>严禁 synchronize，立刻返回调度第 N+1 步"]
    P4 -->|"进入下一轮"| P1
```

注意图里最精妙的一刀：**因为把 Main 和 TargetSampling 拆成了图 1 和图 2，CPU 才能在发射图 1 之后、发射图 2 之前，趁着 NPU 埋头算 40 层主模型的十几毫秒，从容拿到第 `N-1` 步结果并把第 `N` 步的 XGrammar Bitmask 算出来！** 同时它用 `MappedHostMemoryTensor` 锁页同址映射内存打通主机与 NPU 双向零拷贝，直接省掉 Bitmask H2D 和采样结果 D2H 搬运。

把三套引擎的实现拉到一张表里对照：

| 对比维度 | SGLang（`event_loop_overlap`） | vLLM V1（Async Scheduling） | DeepInfer（950DT ZOS） |
| :--- | :--- | :--- | :--- |
| **占位与设备修补方式** | 负数 `future_indices` + 设备端 `FutureMap` 查表替换 | Placeholder Token + 设备端原地回填 | `remap` 索引数组 + 两个 TileLang 修补微核（同时修正变长 `seqlens_k`） |
| **设备图编排** | 主模型 / Draft 图回放 + 独立 `copy_stream` | Piecewise / Full CUDA Graph + 持久化增量输入 | **三图共享内存池**（Main / Sampling / DFlash 同流串行） |
| **结构化输出兼容** | Overlap 下需同步回退或特定前瞻处理 | 结合状态机异步/同步边界控制 | 拆开图 1 与图 2，把 XGrammar 状态机精准卡进图 1 执行窗口 |
| **主机侧减负亮点** | 轻量 Python 事件循环 + 独立 Tokenizer 进程 | 独立 EngineCore 进程 + Persistent Batch 增量更新 | C++ `zos.cpp` + Mapped Host 零拷贝 + `forbid_cuda_sync()` 硬拦截 |

## 四、写错一行就会竞态或乱码：零开销调度的 4 条工程红线

异步 Overlap 看着只是把两段代码错位叠在一起，但在真实生产里是出了名的 Bug 高发区。下面 4 条红线只要踩破任何一条，就会直接引发死锁、输出乱码或性能打回原形。

```mermaid
flowchart TD
    R["零开销调度 4 条工程红线"]
    R --> H1["红线 1：结构化输出状态机依赖<br/>必须拿到 N-1 的 token 才能算第 N 步词表 Mask"]
    R --> H2["红线 2：KV 物理页延迟释放<br/>第 N 步还在读结束请求的旧 KV，绝不能当场分给新请求"]
    R --> H3["红线 3：跨步结果双缓冲隔离<br/>输出槽必须在 graph_memory_pool 之外，且不能单缓冲覆写"]
    R --> H4["红线 4：严防隐形同步刺客<br/>杜绝 .item() / Pageable H2D / 条件分支读设备张量"]
```

### 红线 1：结构化输出（JSON / Regex）的跨步强依赖

普通自由生成时，第 `N` 步的采样核只依赖第 `N` 步的 `logits`，完全不需要 CPU 介入。但开启 JSON 约束解码后，第 `N` 步采样前必须拿到合法词表掩码，而这份掩码依赖第 `N-1` 步刚生成的 token 推进语法状态机。

因此要么在结构化输出场景拆开“主模型”和“采样”的发射时机（像 DeepInfer 那样利用主模型十几毫秒窗口推进状态机），要么对受约束请求退回局部同步，因为强行盲目异步会导致掩码滞后一步，直接吐出非法 JSON。

### 红线 2：已完成请求的 KV 物理页必须“延迟 1 步安全释放”

这是最容易制造随机乱码的 **Use-After-Free（释放后使用）** 竞态。假设请求 A 在第 `N-1` 步命中了 EOS，CPU 在第 `N` 步已经发车后才结算发现它结束了。此时设备端的第 `N` 步**正在读取请求 A 的 KV 物理页**。

如果 CPU 立刻把请求 A 的物理页还进空闲池，并在紧接着的第 `N+1` 步分给了新请求 B，新请求 B 的 KV 写入就可能在异步流交错时直接覆盖掉尚未读完的旧数据，导致同批次输出莫名乱码。正确做法是**持有引用或推迟到第 `N` 步完成事件触发后再回收物理页**。

### 红线 3：跨步张量必须放进图内存池之外，且做好多槽隔离

如果开启了 CUDA Graph / ACL Graph，图内部使用的临时内存池（`graph_memory_pool`）会在下一次回放时被直接覆写。任何要留到下一步由设备修补核读取、或者留到下一步由 CPU 后处理读取的张量（如 `sampled_token_ids`、`prev_num_accepted_tokens`、Pinned CPU 输出视图），**绝对不能落在图内存池内部**，而且必须配独立环缓冲或同步事件守住“CPU 读完上一轮结果之前，设备不覆写同一块主存缓冲”。

### 红线 4：揪出热路径里的“隐形同步刺客”

很多团队明明打开了异步调度开关，拉 Profiling Trace 一看，设备时间线上依然满是同步断崖。九成是因为热路径里不知不觉混进了隐形 Host-Device 同步：
- Python 代码里写了 `if tensor.any():`、`if loss > 0:`、`tensor.item()` 或 `print(tensor)`。
- 调了 `tensor.to("cuda", non_blocking=True)`，但源 CPU 张量忘了设 `pin_memory=True`。对未锁页的普通内存（Pageable Memory），`non_blocking=True` 会被底层驱动静默忽略，退化成阻塞同步拷贝。
- 动态创建或释放显存触发了 PyTorch Caching Allocator 的显存碎片整理同步。

最彻底的工程防线，是在异步发射热路径里挂上断言守卫（例如 DeepInfer 的 `forbid_cuda_sync()`），只要有任何代码在禁止窗口里偷偷触发设备同步，测试阶段当场报错拦截。

## 五、什么时候收益最大？什么时候根本救不了你？

异步 Overlap 不是万能加速卡，它的理论收益完全由**主机单步耗时 \(T_{\text{cpu}}\)** 和**设备单步耗时 \(T_{\text{device}}\)** 的比值决定。

同步模式下单步总耗时是 \(T_{\text{sync}} = T_{\text{device}} + T_{\text{cpu}}\)，理想异步模式下总耗时降到 \(T_{\text{async}} = \max(T_{\text{device}}, T_{\text{cpu}})\)。由此直接划分出三个清晰的区间：

```mermaid
flowchart LR
    Z1["区间 A：长上下文 Prefill<br/>T_device = 300 ms, T_cpu = 2 ms<br/>理论提速 < 1%，几乎无感"] --> Z2["区间 B：稳态 Decode / 投机解码<br/>T_device = 12 ms, T_cpu = 3 ms<br/>ZOS 黄金甜点区：直接提速 25%"] --> Z3["区间 C：极小模型 / 重 CPU 逻辑<br/>T_device = 3 ms, T_cpu = 6 ms<br/>被 CPU 彻底卡死，光靠 Overlap 救不回来"]
```

落在**黄金甜点区（提速 15% 到 40%）**的是已经开了 CUDA / ACL Graph 的稳态 Decode、高频 MoE Decode、小批量投机解码，以及搭配 aarch64 主机的昇腾推理服务。此时 \(T_{\text{cpu}}\) 刚好占到 \(T_{\text{device}}\) 的 15% 到 40%，开启 ZOS 后能直接把这块纯气泡全部吃回来。

落在**几乎无收益区间（< 2%）**的是 128K 长文 Prefill 或极大 Batch 算力打满场景。单步设备计算本身就要跑几百毫秒，省掉 2 毫秒主机时间在端到端指标上看不出波澜。

落在**Host-Bound 封顶区间（\(T_{\text{cpu}} > T_{\text{device}}\)）**的是小模型极低并发，或者 Python 调度器本身写得太重的服务（单步 CPU 就要跑 6 ms，GPU 只要 3 ms）。即使开了 Overlap，整体步长依然被锁死在 6 ms；这时必须先做主机侧瘦身（独立进程解耦 Tokenizer、C++ 写元数据打包、持久化增量 Batch），把 \(T_{\text{cpu}}\) 压到 \(T_{\text{device}}\) 以下，再谈零开销调度。

## 六、延伸阅读与站内实战入口

把零开销调度与异步 Overlap 的直觉建起来之后，可以顺着下面几篇站内文章直接切入真实源码与 Trace 排障：

- 理解单步**内部**怎么消灭算子发射碎片（与本文的**步间**零开销调度正好互补）：[什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？](what-is-cuda-graph-and-acl-graph.md)。
- 理解调度器每步到底在算哪四笔账（入批、KV 预算、混批切片）：[什么是 Continuous Batching 与 Chunked Prefill？大模型推理调度器到底在调度什么](what-is-continuous-batching-and-chunked-prefill.md)。
- 直接进入 DeepInfer 源码，逐行看三图共享内存池、ZOS 四阶段环、TileLang 长度修补核与 Mapped Host 零拷贝实现：[三图共享内存池与 ZOS 异步调度：DeepInfer 如何在 Ascend 950DT 压掉 23 ms Decode 里的主机气泡](../performance/deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)。
- 进入 SGLang 源码，看 Overlap 模式下 `FutureMap`、KV 预留区间与三套错峰时钟如何交接：[SGLang 投机解码调度：请求进度、设备状态与跨轮交接](../speculative-decoding/sglang-speculative-decoding-scheduler-source-analysis.md)。
- 学会在自己的 Profiling Trace 上一眼认出发射空泡、步间同步断崖与隐形同步刺客：[GPU / NPU Profiling Trace 怎么看：从时间线定位 5 类常见性能瓶颈](how-to-read-gpu-npu-profiling-trace.md)。

# AI 推理基础设施名词表：从 Token 到 Ascend Kernel

排查线上推理问题时，`Token`、`KV Cache`、`TP`、`Backend`、`Kernel` 经常挤在同一屏日志里。其实它们描述的都是同一条请求在不同层次上的切面：Token 是模型处理的数据，KV Cache 负责留住历史上下文，TP 规定多张卡怎样分工，Backend 和 Kernel 则决定这些计算最终怎样落到硬件上。

这篇名词表按一条请求的真实旅程展开，依次经过文本与模型计算、运行时缓存与调度、多卡分布式通信、投机解码，最后落到 Ascend 910C 的底层执行。日常查单个词可以直接从下方速查表跳转；想把几个零散概念拼成完整画面，顺着第一章的全局地图往下读就行。

<details markdown="1">
<summary>源码基线与范围说明</summary>

SGLang 源码入口固定到 `sgl-project/sglang @ 176dbcb85d3b7737564e4911947035cc0af65f0a`，核对日期为 2026-09-21。本文聚焦模块定位与概念边界，完整调用链会在文末关联的专题文章中展开。

</details>

## 速查：按当前问题找术语

按排查时常遇到的模块分组，点击术语可直接跳到对应小节。

| 所属层级 | 看到这个词 | 第一反应 |
| --- | --- | --- |
| 模型语义 | [Token / Hidden States](#hidden-statesresidual-norm) | 模型输入与中间表示 |
| 模型语义 | [Q / K / V / Attention](#attentionqkv-head) | Token 怎样读取上下文 |
| 模型语义 | [MLA](#attentionqkv-head) | Attention / KV 表示方式 |
| 模型语义 | [MoE / Router / Expert](#mlpgemm-moe) | Token 怎样选择稀疏 FFN |
| 模型语义 | [Logits / Sampler](#logits-sampling) | 怎样决定下一个 Token |
| 推理与缓存 | [Prefill / Decode](#prefill-decode) | 当前处于哪种推理阶段 |
| 推理与缓存 | [KV Cache / Page](#kv-cache-page) | 历史 Attention 状态放在哪里 |
| 推理与缓存 | [RadixCache](#prefix-cache-radixcache) | Prefix KV 怎样复用 |
| Runtime 调度 | [Req](#reqschedulerschedulebatchforwardbatchmodelrunner) | 单请求跨轮次状态 |
| Runtime 调度 | [Scheduler](#reqschedulerschedulebatchforwardbatchmodelrunner) | 下一轮谁能跑 |
| Runtime 调度 | [ScheduleBatch](#reqschedulerschedulebatchforwardbatchmodelrunner) | 调度侧的本轮计算计划 |
| Runtime 调度 | [ForwardBatch](#reqschedulerschedulebatchforwardbatchmodelrunner) | Device Forward 的执行视图 |
| Runtime 调度 | [ModelRunner](#reqschedulerschedulebatchforwardbatchmodelrunner) | Runtime 到模型执行的关键边界 |
| 分布式并行 | [Rank / Group](#rankworld-size-process-group) | 当前进程在什么通信坐标系 |
| 分布式并行 | [TP](#tptensor-parallelism) | 一个 Layer 的 Tensor/GEMM 怎样分片 |
| 分布式并行 | [DP Attention](#dp-dp-attention) | Attention 请求/KV 怎样按 DP 布局 |
| 分布式并行 | [EP](#epexpert-parallelism) | Expert 怎样分布在不同 Rank |
| 分布式并行 | [DeepEP](#deepep) | MoE Token 怎样 Dispatch / Combine |
| 分布式并行 | [AllReduce / A2A](#collectiveallreduceallgatherreducescatterall-to-all) | 需要执行什么 Collective |
| 分布式并行 | [HCCL](#collectiveallreduceallgatherreducescatterall-to-all) | Ascend Collective 通信基础库 |
| 分布式并行 | [RDMA](#collectiveallreduceallgatherreducescatterall-to-all) | 跨机器数据怎么高效搬 |
| 投机解码 | [Draft / Verify / Accept](#verify-accept) | 投机未来怎样收敛成正式历史 |
| 投机解码 | [DSpark](#dspark) | DeepSeek-V4 speculative 路径 |
| Ascend 执行 | [Backend](#backend) | 当前语义选择哪套具体实现 |
| Ascend 执行 | [CANN / Operator](#operator-kernel) | 上层 Forward 如何进入 Ascend 计算栈 |
| Ascend 执行 | [Tiling](#canntiling-tilingkey) | 大 Tensor 如何切成 Device 可执行任务 |
| Ascend 执行 | [Kernel](#operator-kernel) | 在 Device 上跑的计算程序 |
| 量化精度 | [BF16 / W8A8](#bf16w8a8-modelslim) | 数据精度与量化格式 |
| 量化精度 | [ModelSlim](#bf16w8a8-modelslim) | Ascend 量化格式/方法如何接入 Runtime |
| 服务架构 | [PD Disaggregation](#pd-disaggregation) | Prefill 与 Decode 的状态如何跨实例交接 |

## 一、一次请求的全局地图

以用户输入 `请解释一下 DeepSeek 的 MoE 是怎么工作的？` 为例。从这段文本进来，到模型吐出下一个词，整条请求会依次穿过接入调度、模型计算、分布式通信和硬件执行四个区域。

```mermaid
flowchart TD
    subgraph RT["1. 接入与 Runtime 调度"]
        U["用户 Prompt"] --> T["Tokenizer / Token IDs"]
        T --> R["Req / Scheduler"]
        R --> SB["ScheduleBatch"]
        SB --> FB["ForwardBatch"]
        FB --> MR["ModelRunner"]
    end

    subgraph MODEL["2. 模型计算与分布式协作"]
        M["DeepSeek Model"] --> A["Attention"]
        M --> E["MoE"]
        A --> KV["KV Cache / Prefix Cache"]
        A --> DIST["TP / DP Attention / CP"]
        E --> ROUTE["Router / Dispatch / Expert / Combine"]
        E --> DIST2["EP / DeepEP / All-to-All"]
        DIST --> COMM["Process Group / Collective / HCCL"]
        DIST2 --> COMM
        M --> L["Logits / Sampling"] --> O["Next Token"]
    end

    subgraph DEV["3. Backend 与 Ascend 910C 执行"]
        B["Attention / MoE / Quantization Backend"] --> C["CANN / Custom Operator"]
        C --> TI["Tiling / Dispatch"]
        TI --> K["NPU Kernel"]
        K --> NPU["Ascend 910C"]
    end

    MR --> M
    MR --> B
```

把图里的概念按工程职责拆成七层，排障时就能迅速判断问题出在哪一层，避免拿着内存指标去猜通信组：

| 层级 | 你会看到的词 | 核心问题 |
| --- | --- | --- |
| 模型语义 | Token、Embedding、Q/K/V、Attention、MLA、MoE、Logits | 模型数学上在算什么？ |
| 推理生命周期 | Prefill、Decode、KV Cache、Prefix Cache | 一条请求如何逐步生成？ |
| Runtime | Req、Scheduler、ScheduleBatch、ForwardBatch、ModelRunner | 哪些请求在这一轮执行？ |
| 内存 | Page、KV Pool、Activation、Workspace、Buffer | 状态放在哪里，显存怎么分配？ |
| 分布式 | Rank、Group、TP、DP、DPA、EP、CP、Collective | 谁拥有哪部分数据，谁和谁通信？ |
| 投机解码 | Draft、Verify、Accept、DSpark | 怎样用更便宜的预测换取更少的 Target Decode？ |
| Device 执行 | Backend、CANN、Operator、Tiling、Kernel、Stream | Python 里的 Forward 最终怎样落到 910C？ |

一个对象所处的位置，决定了它接收什么输入、又把结果交给谁。比如 Attention 的历史访问，会从模型输入出发，带上 Runtime 准备好的 metadata（长度、位置、缓存索引等解释 Tensor 所需的辅助信息），最后交给对应平台的 backend 缓存与算子。

### 快速源码入口索引

看日志或追参数时，需要立刻定位某个对象在 SGLang 中的源码文件，可以展开下方索引表直接跳转。

<details markdown="1">
<summary>展开 SGLang 核心模块源码入口（共 26 项）</summary>

| 核心词 | SGLang 当前入口 | 进去先看什么 |
| --- | --- | --- |
| OpenAI Chat 请求 | [serving_chat.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/entrypoints/openai/serving_chat.py) | ChatCompletionRequest 如何转成内部生成请求 |
| Tokenizer / 输入管理 | [tokenizer_manager.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/tokenizer_manager.py) | 文本、token IDs 和请求消息如何进入调度侧 |
| Req | [schedule_batch.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/schedule_batch.py) | 单请求跨多轮生成保存哪些状态 |
| Scheduler | [scheduler.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/scheduler.py) | waiting/running 请求如何被选入下一轮 |
| ScheduleBatch | [schedule_batch.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/schedule_batch.py) | 调度侧如何组织本轮请求、长度和缓存位置 |
| ForwardBatch | [forward_batch_info.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/model_executor/forward_batch_info.py) | ScheduleBatch 如何变成 Device Forward 所需 Tensor / Metadata |
| ModelRunner | [model_runner.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/model_executor/model_runner.py) | eager / graph、backend、model forward 如何汇合 |
| KV Cache / Page | [memory_pool.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/mem_cache/memory_pool.py) | ReqToTokenPool、KVCache、物理 token location |
| Prefix Cache / RadixCache | [radix_cache.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/mem_cache/radix_cache.py) | prefix match、radix tree 与 KV 复用 |
| DeepSeek-V4 Model | [deepseek_v4.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/models/deepseek_v4.py) | Decoder Layer、Attention、MoE、LM Head 的模型边界 |
| Attention Backend 注册 | [attention_registry.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/attention/attention_registry.py) | dsv4 等 backend 如何按平台选择 |
| Ascend DSV4 Attention | [ascend_dsv4_backend.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py) | NPU 上 DSV4 attention 的 metadata、KV 与 dispatch |
| Logits | [logits_processor.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/logits_processor.py) | hidden states 如何变成 vocab logits |
| Sampling | [sampler.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/sampler.py) | temperature / top-k / top-p 等如何参与 token 选择 |
| TP / DP / EP 宽度派生 | [runtime_context.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py) | derive_attention_widths / derive_parallel_widths |
| Process Group / Rank | [parallel_state.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/distributed/parallel_state.py) | TP/EP/PP 等 group 如何初始化 |
| DP Attention | [dp_attention.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/dp_attention.py) | attn_dp / attn_tp rank 与数据布局 |
| EP MoE | [ep_moe/layer.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/ep_moe/layer.py) | dispatch → expert runner → combine 的主流程 |
| DeepEP | [deepep.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/token_dispatcher/deepep.py) / [deepep_v2.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py) | MoE Token 的跨 Rank Dispatch / Combine |
| Ascend MoE Runner | [moe_runner/ascend.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/moe_runner/ascend.py) | 通信之后 Expert 计算如何落到 Ascend runner |
| DSpark Worker | [dspark_worker_v2.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) | Draft / Verify / Commit 的 worker 级状态机 |
| DSpark Model | [deepseek_v4_dspark.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/models/deepseek_v4_dspark.py) | DeepSeek-V4 的 DSpark stage / head 如何进入 forward |
| Speculative 元数据 | [spec_info.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/speculative/spec_info.py) | Draft / Verify 之间传递哪些候选与布局信息 |
| NPU Graph | [npu_graph_runner.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py) | Decode 图捕获 / replay 与 NPU graph runner |
| ModelSlim | [modelslim.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/quantization/modelslim/modelslim.py) | ModelSlim quantization scheme 怎样接入 Linear / MoE |
| PD 分离 | [disaggregation/prefill.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/disaggregation/prefill.py) / [Ascend transfer_engine.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/disaggregation/ascend/transfer_engine.py) | Prefill / Decode ownership 与 KV/state transfer |

</details>

## 二、模型：从 Token 与 Tensor 到 Logits

文本进入模型的第一步，是由 Tokenizer 切成片段并映射为整数 ID。片段可能是一个字、一个词根或标点符号，和汉字个数并不保证一一对应。随后 Embedding 把每个整数 ID 查表换成 `H` 维向量，拼在一起就成了模型真正处理的 Tensor（带 shape 和 dtype 的多维数组）。

解读日志里的任何一个 Tensor，都必须把内容、各维 shape 和 dtype 放在一起看。比如 `[T, H]` 通常表示本轮有 `T` 行 Token 表示、每行 `H` 个特征，但它可能把多条请求打包在了一起，也可能尾部带着 padding，具体含义取决于当前执行路径；同样是二维数组，在另一处也可能是权重矩阵或临时工作 buffer。

```mermaid
flowchart LR
    ID["Token IDs"] --> EMB["Embedding 输出 [T, H]"]
    EMB --> ATTN["Attention（Q/K/V 与历史 KV）"]
    ATTN --> NORM["Residual + RMSNorm"]
    NORM --> MOE["MoE（Router -> Dispatch -> Expert GEMM -> Combine）"]
    MOE --> LM["LM Head / Logits Processor"]
    LM --> SMP["Sampler（Greedy / Top-K / Top-P）"]
    SMP --> OUT["Next Token ID"]
```

### Hidden States、Residual 与 Norm

Hidden states 是当前层里所有 Token 的特征表示，最初来自 Embedding，之后在每一层 Decoder Layer 里被反复变换。

层内常见的两个小算子是 Residual 和 RMSNorm。Residual 把子模块输出加回原表示，保证梯度和信息顺畅传递；RMSNorm 按均方根做归一化，再乘上可学习的缩放权重。工程里经常看到 `Add+RMSNorm` 这类融合算子，目的是把相邻读写合到一次 Kernel 里，减少中间显存搬运或 Kernel 启动开销，具体能融进哪些步骤随接口实现而定。

### Attention、Q/K/V 与 Head

Attention 负责从可见上下文中为当前 Token 聚合信息。经典形式先把输入投影出三个量：

```text
Q = XWq
K = XWk
V = XWv
```

直觉上，`Q` 发出查询，`K` 用来和它匹配相关性，`V` 提供实际要聚合的内容。`Q` 和 `K` 算出的分数经过缩放、因果 mask（屏蔽未来位置，只允许读取当前可见上下文）和归一化形成权重，再对 `V` 加权求和。Multi-Head 则是把计算拆到多个不同投影子空间里建模关联；head 的实际分工由训练自然形成，平时常听到的“某个 head 负责语法或实体”只是局部观察类比，并非硬编码职责。

MLA（Multi-head Latent Attention）通过改变 `K/V` 的表示与压缩方式来减轻显存压力，而这种模型层的设计会一路向下传导到系统和分布式布局：

```mermaid
flowchart LR
    A["Attention 结构（如 MLA / 滑窗）"] --> B["决定历史状态怎么压缩保存"]
    B --> C["决定 KV Cache 物理 Layout"]
    C --> D["影响单卡显存容量与分布式切分"]
```

DeepSeek-V4 还带有专用的滑窗与压缩历史机制，具体怎么存、怎么读分别落在模型定义 [deepseek_v4.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/models/deepseek_v4.py) 与 NPU 后端 [ascend_dsv4_backend.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py) 中。

### MLP、GEMM 与 MoE

MLP / FFN 由线性变换与非线性激活组成，其中绝大部分 Linear 投影最终都落成矩阵乘（GEMM）。在性能分析工具里常会看到类似 `Grouped BF16/INT8 Expert GEMM` 的名字：BF16、INT8 指计算精度，Grouped 表示把多组专家矩阵打包一起算，Expert 说明来自专家模块，但真实计算量仍要结合矩阵形状和内存布局来算。

MoE（Mixture of Experts）不再让所有 Token 走同一套 FFN，而是由 Router 为每个 Token 挑出 Top-K 个专家。跨多卡时，这段逻辑展开成清晰的分工：Router 负责选专家，EP 决定专家权重放在哪张卡，DeepEP 等通信层把 Token 输入发过去、算完再把贡献收回来，Expert Runner 则负责本卡上的专家前馈计算。正因为环节多，做性能定位时必须把 Router、重排、Dispatch / Combine 和 Expert GEMM 的耗时分开量。

### Logits 与 Sampling

最后一层输出的 Hidden States 经过 LM Head 投影，得到覆盖整个词表的原始分数，这就是 Logits。它还不是最终的 Token ID，需要交给 Sampler 决定具体选哪一个词：Greedy 直接取分数最大值，temperature 用来调整概率分布的平缓程度，top-k 限制候选词个数，top-p 按累计概率截断候选集合，具体执行顺序取决于实现。读代码时注意别把两个 Top-K 混了，这里的 Top-K 筛的是词表，而 Router 里的 Top-K 选的是专家。

这两步在 SGLang 中分别对应 [logits_processor.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/logits_processor.py) 和 [sampler.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/sampler.py)。拿到输出 ID 后，模型单轮计算结束，接下来轮到 Runtime 保存状态、安排下一轮，并把结果送回客户端。

## 三、运行时：生成阶段、缓存与调度

在线推理服务要同时照看几十甚至上百条请求：决定这一轮让谁上车、给每条请求批多少 Token 预算、显存快满时怎么处理、完成的请求退出后怎么接新任务。推理 Runtime 管的就是这套跨轮状态与调度节奏。

### Prefill 与 Decode

普通自回归生成分成截然不同的两个阶段。Prefill 负责一次性吃进已知的 Prompt，单次能并行计算大量新 Token，矩阵够大，通常更容易喂饱算力单元。Decode 则是逐轮续接输出，单条请求每轮只新增很少输入，却要把整段历史 KV 搬出来读一遍，因此常见瓶颈往往落在显存带宽、缓存读取、小矩阵 GEMM、Host 启动或跨卡通信延迟上。

看压测报告时，三个核心指标分别对应不同口径：

| 指标 | 衡量什么 | 看报告时的注意点 |
| --- | --- | --- |
| TTFT | 发请求到收到首 Token 的耗时 | 客户端口径通常混入了排队、网络与输入处理 |
| TPOT | 首 Token 之后平均每生成一个 Token 的耗时 | 具体算式取决于压测工具，需与逐段间隔 ITL 区分 |
| Throughput | 单位时间完成的请求数或 Token 数 | 必须标明口径是输入、输出还是合计 |

并发拉高时，总吞吐往往会涨，但单条请求的等待延迟也可能跟着变长，评估方案时吞吐和延迟两边都得摆出来。

### KV Cache 与 Page

KV Cache 用来保存历史 Token 的 Attention 状态，避免每生成一个新词就把前面所有 K/V 从头重算一遍。上下文越长，单条请求占用的 KV 越多；同时在线的并发越高，所有在跑请求的 KV 叠在一起，HBM 显存压力就会成倍放大（具体增长曲线取决于模型的缓存结构）。

为了不给每条请求死板地预留一大块连续显存，Runtime 通常像操作系统管理内存一样，把缓存池切成固定大小的 Page / Block，用映射表连接“请求的逻辑序列位置”和“物理显存槽位”。在 SGLang 的 [memory_pool.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/mem_cache/memory_pool.py) 里，`ReqToTokenPool` 负责记录请求与物理位置的映射，`KVCache` 提供底层存储抽象，本质上就是一套面向显存池的分配、寻址与回收机制。

### Prefix Cache 与 RadixCache

如果两条请求共享很长一段系统提示词（前缀相同、后缀不同），只要前缀对应的 KV 还留在缓存里且满足匹配条件，第二条请求就可以直接复用，只计算后缀部分。注意，光靠“肉眼看文本一样”还不够，Token ID 序列、命名空间以及缓存条目的生命周期都必须严格匹配。

```mermaid
flowchart LR
    subgraph REQS["两条共享系统前缀的请求"]
        R1["Req A：系统前缀 + 问题 1"]
        R2["Req B：系统前缀 + 问题 2"]
    end

    subgraph RADIX["RadixCache 前缀树与 ReqToTokenPool 映射"]
        P0["共享前缀节点（复用同一批物理 Page）"]
        PA["问题 1 后缀节点"]
        PB["问题 2 后缀节点"]
        P0 --> PA
        P0 --> PB
    end

    subgraph POOL["物理 KV Pool（非连续 Page）"]
        M1["Page 0, 1（共享前缀 KV）"]
        M2["Page 5（Req A 独有 KV）"]
        M3["Page 9（Req B 独有 KV）"]
    end

    R1 --> P0
    R2 --> P0
    P0 --> M1
    PA --> M2
    PB --> M3
```

读资料和代码时，顺手分清两个容易混用的名字：`RadixAttention` 通常指整体的 prefix reuse 算法与系统设计，而 `RadixCache` 则是 SGLang 固定版本中具体落地的树状前缀缓存数据结构，源码入口在 [radix_cache.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/mem_cache/radix_cache.py)。

### Req、Scheduler、ScheduleBatch、ForwardBatch、ModelRunner

这五个对象像齿轮一样，把一条持续存在的用户请求，一步步咬合到多轮设备执行上：

- `Req` 跨多轮保存单条请求的全部状态，包括输入输出、采样参数、当前长度、缓存位置、停止条件与 metadata。
- `Scheduler` 每轮在 waiting 和 running 集合里做决策，结合 Token 预算、KV 剩余容量和阶段状态选出本轮要跑的请求。
- `ScheduleBatch` 是调度侧产出的本轮计划，记录选中了哪些请求、各自要算哪段输入以及缓存怎么安排。
- `ForwardBatch` 把调度计划翻译成设备前向真正吃的执行视图（输入 Tensor、`positions`、`seq_lens`、`cache locations` 等）。读代码时，`seq_lens` 必须连同对象和阶段一起解释，因为它直接决定位置编码和 KV 准备，而 Attention metadata 的具体准备时机则由对应 backend 决定。
- `ModelRunner` 站在 Runtime 和模型计算的交界处，负责把 `ForwardBatch` 交给模型，并协调 backend 以及 Eager、Graph 等执行模式。

```mermaid
flowchart LR
    A["Req（跨轮持久状态）"] --> B["Scheduler（选本轮请求）"]
    B --> C["ScheduleBatch（调度侧本轮计划）"]
    C --> D["ForwardBatch（Device 执行视图）"]
    D --> E["ModelRunner（协调 Backend / Graph）"]
    E --> F["Model Forward"]
    F --> G["Logits / Sampling"]
    G --> H["更新 Req 状态"]
    H -->|"未结束则进入下一轮"| B
```

这五个对象的源码分布在四个核心文件中：Req 与 ScheduleBatch 在 [schedule_batch.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/schedule_batch.py)，Scheduler 在 [scheduler.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/scheduler.py)，ForwardBatch 在 [forward_batch_info.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/model_executor/forward_batch_info.py)，ModelRunner 在 [model_runner.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/model_executor/model_runner.py)。如果同时开了投机解码和 Overlap，逻辑输出、KV 预留和正式提交会落在不同时间点，这几个对象之间更要严格维持状态对应。

### Continuous Batching、Chunked Prefill、Graph 与 Overlap

这四个词经常在性能调优文档里一起出现，它们瞄准的其实是四类完全不同的浪费：

| 机制 | 解决什么问题 | 代价或边界 |
| --- | --- | --- |
| Continuous Batching | 完成的请求逐轮退出、新请求逐轮插队，不必死等整批跑完 | 调度状态管理更复杂 |
| Chunked Prefill | 把长 Prompt 切块分轮算，控制单轮预算，给 Decode 留出插缝机会 | 属于 Runtime 调度策略，切得过细会降低 Prefill 利用率 |
| Graph Capture / Replay | Kernel 很小时复用录好的执行图，压低 Host 反复提交的启动开销 | 受限于静态 shape/图桶，NPU 入口见 [npu_graph_runner.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py) |
| Overlap | 让互不依赖的计算、通信、结果处理或下一轮准备并行推进 | 可能带来资源争用、额外 buffer 与同步开销，是否划算以实测为准 |

### PD Disaggregation

Prefill 吃算力、Decode 吃带宽，混在同一台机器上容易互相干扰。PD Disaggregation 把这两个阶段拆到不同实例上各自调度：P 实例算完 Prompt 后，把生成的 KV 和请求状态交给 D 实例，由 D 接着往下生成。

```mermaid
flowchart LR
    P["Prefill 实例（计算 Prompt 并写入 KV）"] -->|"KV 数据 + Handoff Metadata（身份 / 长度 / 位置）"| TE["Transfer Engine（内存注册与跨实例搬运）"]
    TE -->|"Ownership 移交后释放 P 侧资源"| D["Decode 实例（预分配 KV 并续接生成）"]
```

跨实例交接最核心的两个概念是 `ownership`（谁拥有、修改和释放这份状态）和 `handoff metadata`（传递请求身份、长度与缓存位置）。目标端预分配、内存注册、网络传输和状态恢复都是新增成本，必须和阶段隔离带来的收益放在一起算。SGLang 的 P 侧逻辑与 Ascend 传输实现分别见 [disaggregation/prefill.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/disaggregation/prefill.py) 和 [disaggregation/ascend/transfer_engine.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/disaggregation/ascend/transfer_engine.py)。排障时别只看发送接收日志，状态的写入完成时刻、对端可读时刻以及哪一端负责释放，才是决定接续会不会出错的关键。

## 四、分布式：Rank、TP、DP Attention 与 EP

单张卡装不下模型，或者单卡吞吐撑不住并发时，存储和计算就必须铺到多张卡上。整套分布式体系可以分成三层理解：并行策略规定怎么分工，Rank 和 Group 标明谁跟谁一组，Collective 和通信 backend 完成实际的数据交换。

### Rank、World Size 与 Process Group

Process Group 是一个通信集合，Rank 是进程在这个组里的编号，World Size 是组里的成员总数。平时说 Global Rank 一般指默认全局组，说 TP Rank、EP Rank 则是在各自子组里的局部编号，World Size 也同理随所指的组变化。另外，即使是一进程绑一卡，本地设备号也不等于 Rank：多台机器上的本地设备号都会从 0 开始重复，只有全局 Rank 能唯一区分进程。

同一个进程往往同时身处多个组。下面这个例子很直观：全局编号为 6 的进程，在 TP 组 `[4, 5, 6, 7]` 里排第三（局部 `TP Rank = 2`），在 DP 组 `[2, 6, 10, 14]` 里排第二（局部 `DP Rank = 1`）：

```mermaid
flowchart TD
    G["同一个进程：Global Rank = 6"]
    G --> TP["TP Group = [4, 5, 6, 7] -> 局部 TP Rank = 2"]
    G --> DP["DP Group = [2, 6, 10, 14] -> 局部 DP Rank = 1"]
```

真实成员由并行配置决定，投机解码里的 Draft、Verify 编号也必须带上组名才能说清；读 `attn_tp_group` 时更要核对有序成员和当前 Attention 坐标。这些通信组的初始化都在 [parallel_state.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/distributed/parallel_state.py) 中完成。

### TP：Tensor Parallelism

TP 把同一层的 Tensor 和 GEMM 切开交给多个 Rank 协作计算。以 `Y = XW` 为例，权重 `W` 沿某一维切成 shards，各 Rank 在本地算完自己的那一块，再通过 collective 汇总成下游需要的完整或分片结果。TP 组里的所有 Rank 服务的是同一条请求、同一层计算，用通信换来了单卡显存减负与延迟降低。

### DP 与 DP Attention

普通 DP 是起多套完整的模型副本，每个 Replica 独立接不同请求，用来拉高整套服务的吞吐。DP Attention（DPA）则不同，它是在同一个模型并行 world 内部，把 Attention 阶段的请求和 KV 按 DP 组拆开管理。

在固定版本的 [runtime_context.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py) 中，开启 DPA 后会派生出 `attn_dp_size`、`attn_cp_size` 和 `attn_tp_size` 三个宽度。比如这组配置：

```text
tp_size = 16
dp_size = 8
enable_dp_attention = true
```

这里 `dp_size = 8` 划出了 8 个 Attention DP 请求组，组内 Attention TP 宽度再结合总宽 `16` 和 CP 宽度算出来（CP=1 时每组 2 卡）；每个进程只管自己那组的请求与 KV，等走出 Attention 进入 MoE，这同一批 16 个 Rank 又会按专家并行布局重新组织。每个进程在 Attention 阶段的局部 metadata 实现在 [dp_attention.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/dp_attention.py)。

### EP：Expert Parallelism

EP 把不同的专家权重分散存到不同 Rank 上（例如 Rank 0 放 Experts A/B，Rank 1 放 Experts C/D，Rank 2 放 Experts E/F），每张卡不必复制全部专家。一旦 Token 选中的专家住在远端卡上，就必须把输入发过去，算完再把结果收回来。

于是模型语义里的“Router 选专家”，在多卡设备上就展开成了 `Router → Top-K → Dispatch → Expert Runner → Combine` 这条协作链，专家并行层的主入口见 [ep_moe/layer.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/ep_moe/layer.py)。

### DeepEP 与专家计算的边界

排查 MoE 性能时，要先把“跨卡搬运”和“本地计算”切开看：DeepEP 负责的是 Dispatch 和 Combine（决定 Token 怎么跨 Rank 送到目标专家、算完怎么合回来），具体实现在 [deepep.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/token_dispatcher/deepep.py) 和 [deepep_v2.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py)；而 Token 到达本卡后的专家矩阵乘，则交给 Ascend MoE Runner（[moe_runner/ascend.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/moe_runner/ascend.py)）去算。

另外，trace 里看到的 Dispatch 耗时往往不只是纯网络传输，还混着本地重排和等待慢卡同步的时间；如果这段通信本身已经被其他计算覆盖，把它单独压短也未必能等量缩短整轮周期。

### Collective：AllReduce、AllGather、ReduceScatter、All-to-All

四种最常见的集合通信原语，各自搬运和归约的对象完全不同：

| 通信原语 | 核心操作 | 常见说明 |
| --- | --- | --- |
| AllReduce | 合并各 Rank 的局部贡献，并把归约结果交给所有 Rank | 常见算法可用 ReduceScatter + AllGather 解释，但底层未必真拆成两次 API 调用 |
| AllGather | 收齐各个 Rank 手里的分片，拼成完整张量 | 常用于把分片激活还原为完整表示 |
| ReduceScatter | 合并局部贡献后，把结果的不同区间分别交回各 Rank | 兼具归约与分片输出 |
| All-to-All | 各 Rank 按目的地把不同数据块互发给彼此 | MoE 的 Dispatch 与 Combine 的底层通信形态 |

往上往下看，并行策略、通信原语和底层通信栈处在不同层次：TP / EP 规定谁算什么，原语定义怎么交换，HCCL（Ascend collective library）承接分布式调用，更下层的 RDMA 则提供跨机器的远程内存高速搬运能力。

```mermaid
flowchart TD
    L1["并行策略层：TP / DP / DPA / EP / CP"] -->|"产生跨卡数据交换需求"| L2["通信原语层：AllReduce / AllGather / ReduceScatter / All-to-All"]
    L2 -->|"交由底层通信栈执行"| L3["执行与传输层：HCCL / DeepEP 等专用 MoE Backend / RDMA"]
```

### PP、CP、SP

除了 TP、DP、EP，还有三个高频缩写容易记混：

| 缩写 | 切分维度 | 关键特征 |
| --- | --- | --- |
| PP（Pipeline Parallelism） | 模型深度（按层切分） | 不同 stage 持有并执行不同层 |
| CP（Context Parallelism） | 上下文序列维度 | Attention 往往要跨 Rank 读其他卡的历史，协作不止切开 Token 数组 |
| SP（Sequence Parallelism） | 序列维度（经典用于 TP 激活分片） | 常见目的是省激活显存，与 CP 的长上下文 Attention 协作是两回事 |

具体到某个框架里，这三个词的实际边界仍要结合 Group 成员、本地 Tensor 形状与数据交换方式来确认。

## 五、投机解码：Draft、Verify 与 Accept

普通 Target Decode 每次跑完一整遍大模型，通常只推进很少的输出。投机解码的思路是先用一条便宜得多的路径猜出一串候选 Token，再让大模型（Target）一次性并行验证，猜对的前缀直接收下，猜错的后续丢掉重来。

```mermaid
flowchart TD
    A["Committed History（已提交正式历史）"] --> B["Draft（轻量提议）"]
    B --> C["Candidate Tokens（候选序列）"]
    C --> D["Target Verify（大模型并行验证）"]
    D --> E{"Accept 判定"}
    E -->|"接受有效前缀"| F["Commit Token / KV State"]
    E -->|"拒绝后续候选"| G["Rollback / Reclaim"]
    F --> B
    G --> B
```

### Draft 是角色，不一定是独立小模型

Draft 指的是“提出候选”这个角色，而不一定非得挂一个独立小模型。常见提议路径包括独立 Draft Model、MTP / NextN Head、EAGLE 风格 Draft、DSpark Head，以及 N-gram 等非神经匹配路径。比如 DeepSeek-V4 既可以直接用 Checkpoint 自带的 DSpark head，部分 Ascend CI 也会显式传入独立的 draft model path。两者干的都是提议的活，但权重组织方式截然不同，独立权重、独立实例和附加 head 各自对应不同的算法与 Checkpoint 安排。

### Verify 与 Accept

Verify 用 Target 模型算出候选位置的输出，Accept 再按算法规则敲定哪些候选可以转正。在 Accept 拍板之前，候选写进缓存的临时状态还不算正式历史。一旦确认接受结果，系统必须同步更新 Sequence Length、Position、KV Cache、Draft/Verify Metadata 以及下一轮的 Draft State。

围绕这套临时态到正式态的收敛，代码里常会出现四个动词：

| 动作 | 职责 |
| --- | --- |
| Commit | 确认有效候选及其 KV 状态转正为正式历史 |
| Compact | 把分散或带空洞的缓存整理成下游算子期待的布局 |
| Rollback | 撤销被拒绝候选的影响，防止脏状态继续生效 |
| Reclaim | 回收被拒绝候选占用的显存或槽位空间 |

具体操作哪些对象、按什么顺序执行，取决于投机算法和缓存实现。

### 接受长度怎样与周期成本一起决定收益

投机解码到底能不能加速，看的是每单位时间多推进了多少有效输出：

```text
单位时间有效产出 ∝ 有效接受的 Token 数 ÷ (Draft + Verify + KV + Scheduler + Communication 的总成本)
```

读指标时要分清两个口径：接受长度反映每轮推进了多少输出，而严格接受率必须给出实际接受数与提出候选总数这两个分母，并说明 bonus token 怎么算。如果 Draft 太慢、Verify 宽度太大，或者 KV 搬运与多卡同步把周期拉得太长，投机解码完全可能比普通 Decode 还慢。

### DSpark 在源码里从哪里看

想追 DeepSeek-V4 的 DSpark 实现，可以顺着三个入口看：数据结构与元数据定义在 [spec_info.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/speculative/spec_info.py)，Draft / Target / Verify 的 worker 状态机在 [dspark_worker_v2.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py)，模型侧的 stage 和 head forward 在 [deepseek_v4_dspark.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/models/deepseek_v4_dspark.py)。

放到多卡环境里，DSpark 的协调会更复杂：Draft 有自己的 TP/DP/EP 布局，Verify 走对应的通信 Group，Accept 要对齐同步参与者，KV 有自己的坐标和所有权，两种布局之间还得完成转换。因此“支持一种新并行配置”绝不只是放开参数校验，而是要求下面六个条件同时成立：参数放行、所有 Tensor Layout 正确、所有 Process Group 正确、Collective 语义正确、KV / Sequence State 正确，以及最终输出精度正确。从候选生成到 Verify、Accept、Commit，DSpark 在每个节点都有自己严格的更新时刻。

## 六、Ascend：Backend、CANN、Kernel 与量化

前面所有模型语义、调度和并行通信，最终都要通过 Backend、算子和 Kernel 落到 Ascend 910C 上执行。

### Backend：同一高层语义的具体实现选择

推理框架通常把四类核心计算抽象成可插拔的 Backend：Attention Backend、MoE A2A Backend、MoE Runner Backend 和 Quantization Backend。它们负责把高层计算语义翻译成具体平台的内存布局、算子调用和执行分支。一旦换了硬件、模型、精度或推理阶段，实际跑到的分支就可能完全不同，所以做性能分析前必须先确认当前到底落在了哪个实现上。

以 Attention 为例，`dsv4` 给出的是对应平台的具体实现路径，注册选择入口在 [attention_registry.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/attention/attention_registry.py)，NPU 实现在 [ascend_dsv4_backend.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py)。

### Operator 怎样映射到 Kernel

高层 Operator 和底层设备 Kernel 并不是一对一关系：一个 Operator 可能拆成多个 Kernel 依次启动，相邻的高层操作也可能被融合成一个 Kernel。同一个 Operator 在不同 shape、dtype 和运行模式下会切到不同 Kernel，调用前后还可能夹着 Host 准备、workspace 分配或通信同步。

以 Attention 为例，最终耗时由实际 dispatch 分支、输入 shape 与 dtype、Tiling 执行安排、计算与搬运瓶颈，以及额外的布局转换共同决定。

### CANN、Tiling 与 TilingKey

CANN 向上承接框架的算子接口，向下组织 Ascend 硬件执行。因为 NPU 片上高速缓冲容量有限，大 Tensor 没法整块塞进去算，必须切成小块（Tile），分批搬入、计算、写回。

`Tiling` 决定的就是这套切分与调度方案：每块 Tile 切多大、每个 Core 分哪一部分、循环几轮、Local Buffer 怎么复用，以及数据搬运和计算怎么重叠衔接。`TilingKey` 则用来按当前的形状、精度和模式选中对应的 Kernel 实现分支，日志里读到某个 TilingKey，还得回到算子源码核对它对应的设备路径。这也是为什么同名算子在不同输入下可能走完全不同的内部实现。

```mermaid
flowchart LR
    subgraph HOST["Host 侧（CPU 准备与异步下发）"]
        MF["Model Forward"] --> BK["Backend 分支选择"]
        BK --> OP["CANN / Custom Operator"]
        OP --> TI["读取 Shape/Attr -> 计算 Tiling 与 TilingKey"]
    end

    subgraph DEVICE["Device 侧（Ascend 910C Stream 异步执行）"]
        KN["按 TilingKey 启动 NPU Kernel"] --> LB["按 Tile 搬入片上缓冲 -> 计算 -> 写回 HBM"]
    end

    TI -->|"异步提交至 Stream（API 返回不代表算完）"| KN
```

### Stream、Graph 与异步执行

Host 把任务提交给设备后，计算通常在 Stream 上异步推进，Python API 返回并不意味着设备已经算完。因此在 profiling 时间线上，需要把四个区间分开看：Host API 下发时间、Device Kernel 实际执行时间、Stream Synchronization 等待时间，以及 Compute / Communication overlap 重叠区间。

当单个 Kernel 执行很短时，Host 逐个下发算子的开销会非常刺眼。NPU Graph 通过提前捕获并复用整段执行安排来压低重复 Launch 和 Host 调度成本，SGLang 中的入口在 [npu_graph_runner.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py)。

### BF16、W8A8 与 ModelSlim

BF16 是 16-bit 浮点，相比 FP32 显存占一半，在硬件和算子支持良好时往往能拉高吞吐，但加速比并不保证和位宽缩减严格成比例。

W8A8 说明权重和激活都是 8-bit，但光说“W8A8”还远不够对齐口径。同样是 8-bit，两套方案在七个细节上仍可能完全不同：权重的 per-tensor / channel / group 量化粒度、激活是静态还是动态量化、是否做 per-token 量化、对称还是非对称、scale 与 zero point 的存储格式、哪些层被排除在量化之外，以及 Dense 和 MoE 各自落到了哪个 Kernel。比较量化效果前，必须把这些条件和实际执行路径一起对齐。

在 Ascend 上，ModelSlim 量化方案通过 [modelslim.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/quantization/modelslim/modelslim.py) 接入 SGLang，各类 Scheme 位于对应目录下。落到单层执行时，权重、激活和 scale 会变成算子的具体实参，量化、矩阵乘和格式转换各自都会在时间线上占一席之地。

## 七、按工作任务继续阅读

名词表负责建立坐标系，想把这些术语放回真实请求和源码调用链里，可以按眼下正在查的问题选读对应专题。

### 从一次请求开始

想顺着一条请求从入口一直追到设备执行，按顺序看这三篇（分别覆盖接入、组批和模型执行）：

1. [SGLang 请求生命周期](../sglang/sglang-ascend-request-lifecycle.md)
2. [SGLang Scheduler](../sglang/sglang-scheduler-source-analysis.md)
3. [SGLang ModelRunner](../sglang/sglang-modelrunner-source-analysis.md)

### 如果你在看 Attention / KV Cache

Query 怎样写缓存、沿长度和位置读取历史，以及最后把哪些参数传给 Ascend backend，见 [DeepSeek-V4 Attention 源码解析](../sglang/deepseek-v4-attention-source-analysis.md)。

### 如果你在看 MoE / TP / DP / EP

前一篇从选专家走到输出，后一篇拆解同一批 Rank 怎样切换 Attention 与 MoE 的数据布局和通信组：

1. [DeepSeek-V4 MoE：从路由到专家计算](../sglang/deepseek-v4-moe-source-analysis.md)
2. [DeepSeek-V4 分布式 Forward](../sglang/deepseek-v4-distributed-parallel-source-analysis.md)

### 如果你在看 DSpark / 投机解码

投机的主流程、多卡一致性、状态提交与性能模型整理在下面七篇：

1. [DeepSeek-V4 Speculative Decoding 总链路](../speculative-decoding/deepseek-v4-speculative-decoding-source-analysis.md)
2. [DeepSeek-V4 DSpark Parallel Layout](../distributed/deepseek-v4-dspark-parallel-layout-analysis.md)
3. [SGLang Speculative Scheduler](../speculative-decoding/sglang-speculative-decoding-scheduler-source-analysis.md)
4. [Accept Decision](../speculative-decoding/deepseek-v4-accept-decision-source-analysis.md)
5. [KV Commit / Compact / Rollback](../speculative-decoding/deepseek-v4-speculative-kv-commit-compact-rollback-source-analysis.md)
6. [多卡一致性](../distributed/deepseek-v4-speculative-distributed-consistency-source-analysis.md)
7. [Speculative 性能模型](../performance/deepseek-v4-speculative-performance-analysis.md)

如果进一步关注候选生成与树结构，可以接着看 [MTP / NextN](../speculative-decoding/deepseek-v4-mtp-speculative-decoding-source-analysis.md)、[EAGLE Draft Tree](../speculative-decoding/deepseek-v4-eagle-draft-tree-source-analysis.md) 和 [Tree Attention](../speculative-decoding/deepseek-v4-tree-attention-source-analysis.md)。

### 如果你在看 PD 分离

KV 与请求状态如何从 Prefill 实例安全交接到 Decode 实例，见 [DeepSeek-V4 Prefill / Decode Disaggregation 源码解析](../sglang/deepseek-v4-pd-disaggregation-source-analysis.md)。

### 把术语放回正在排查的问题

最后把整篇名词表串回一条排障因果链：从模型结构一路走到线上看到的延迟、吞吐和显存数字，每一环都咬着下一环。

```mermaid
flowchart LR
    subgraph L1["模型与显存层"]
        A["Model Architecture"] --> B["Tensor / Attention / MoE"]
        B --> C["KV / Weight / Activation Layout"]
        C --> D["Memory Consumption"]
    end

    subgraph L2["调度与并行层"]
        E["Batch / Scheduler Policy"] --> F["TP / DP / EP / CP"]
        F --> G["Collective / DeepEP / HCCL"]
    end

    subgraph L3["硬件执行与结果"]
        H["Runtime Backend"] --> I["Operator / Tiling"]
        I --> J["Kernel"]
        J --> K["Ascend 910C"]
        K --> L["Latency / Throughput / Memory"]
    end

    D --> E
    G --> H
```

比如遇到一次 Decode 变慢，不能孤立地只盯某一行日志，必须把当前请求的上下文长度、历史 KV 访问方式、参与的通信 Group 和设备时间线对齐到同一轮执行里看。本文提供的是词义边界与源码入口，线上真实行为仍要以固定源码版本和当次运行记录为准。

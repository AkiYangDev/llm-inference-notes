# 大模型采样与解码入门：从 Logits、Temperature、Top-K/P 到 Greedy 漂移与结构化输出

用过大模型 API 的开发者，几乎都遇到过两件让人挠头的事。

第一件是：明明把 `temperature` 设成了 `0`（贪心解码，Greedy Decoding），满心以为同一个问题每次都会吐出一字不差的答案；结果放到线上高并发环境里一跑，同一条 Prompt 发两遍，回答却在第几十个字突然分了叉。

第二件是：做 Agent 工具调用时，你在 Prompt 里反复叮嘱“请严格只输出合法 JSON，绝对不要加任何解释”，可跑一百次还是会有三五次冒出一句“好的，以下是 JSON：”把下游解析器干崩；可一旦打开推理引擎的**结构化输出（Structured Output）**开关，没改任何模型权重，输出却立刻 100% 严丝合缝。

这两件事的答案，都藏在每一次前向计算的最后一公里：**采样与解码（Sampling & Constrained Decoding）**。这篇文章面向零基础读者，用 6 张示意图和 5 个候选词的手算例子，把从十几万维 Logits 到最终下一个 Token 的全部门道一次讲清。

## 从隐藏状态到下一个字：采样流水线全景

经过几十层 Attention 和 MLP / MoE 计算后，模型为当前正在生成的位置产出一个隐藏向量 \(h\)（比如 4,096 或 7,168 维）。接下来还要走完最后一段流水线，才能真正选出一个字（Token ID）：

1. **`lm_head` 投影到全词表**：把隐藏向量乘上词表投影矩阵，得到一个长度等于词表大小 \(V\)（现代模型通常为 128,000 到 152,000）的原始打分向量，叫做 **Logits**（\(z_1, z_2, \dots, z_V\)）。分数越高，代表模型越倾向于选这个词，但此时它们还不是概率（可以是任意正负数）。
2. **前置处理器（Logit Processors）**：在转成概率之前，可选地施加重复惩罚（Repetition / Presence Penalty）或结构化输出的语法掩码（Logit Mask）。
3. **Temperature 缩放与 Softmax**：把所有 Logits 除以温度 \(T\)，再经过 Softmax 归一化成和为 1 的概率分布 \(P\)。
4. **候选截断（Top-K / Top-P）**：把概率极低的长尾词砍掉，只留下靠谱的候选子集并重新归一化。
5. **最终抽取**：`temperature = 0` 时直接取最大值的下标（`argmax`，即 Greedy）；否则按概率分布随机抽样（Multinomial Sampling），产出最终的 Next Token ID。

```mermaid
flowchart LR
    H["最后一层隐藏向量 h"] --> LM["lm_head 线性投影<br/>得到 128K~152K 维 Logits"]
    LM --> MASK["前置处理（可选）<br/>重复惩罚 / JSON 语法掩码"]
    MASK --> TEMP["除以 Temperature<br/>再经 Softmax 转概率分布"]
    TEMP --> FILTER["截断过滤<br/>Top-K / Top-P 砍长尾并重归一化"]
    FILTER --> PICK["最终选字<br/>Greedy (argmax) 或按概率随机抽样"]
```

## Temperature、Top-K、Top-P 到底怎么改概率？用 5 个词手算一遍

假设用户问“中国的首都是哪里？”，模型算完 `lm_head` 后，词表里排名前 5 的候选词原始 Logits 分别是：

- `"北京"`：`4.0`
- `"上海"`：`3.5`
- `"杭州"`：`2.0`
- `"地球"`：`1.0`
- `"香蕉"`：`-1.0`

### 1. Temperature（温度 \(T\)）：控制概率分布的“胖瘦”

Softmax 的公式是：

\[P_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}\]

把上面 5 个原始分数代进不同温度里算一下，变化立竿见影：

| 候选词 | 原始 Logit | \(T = 0.2\)（低温锐化） | \(T = 1.0\)（原分布） | \(T = 2.0\)（高温拉平） |
|---|---|---|---|---|
| **北京** | `4.0` | **92.4%** | 56.4% | 36.1% |
| **上海** | `3.5` | 7.6% | 34.2% | 28.1% |
| **杭州** | `2.0` | `< 0.01%` | 7.6% | 13.3% |
| **地球** | `1.0` | `< 0.01%` | 2.8% | 8.1% |
| **香蕉** | `-1.0` | `< 0.01%` | 0.4% | 3.0% |

- **低温（如 \(T = 0.2\)）**：除以小数等于把差距拉大 5 倍，高分项瞬间一骑绝尘，模型回答稳定、保守，适合写代码和做题。
- **高温（如 \(T = 2.0\)）**：除以大数等于把差距压扁，连 `"香蕉"` 都分到了 3% 的机会，表达更有发散性，但也更容易跑偏和产生幻觉。
- **\(T = 0\)（Greedy Decoding）**：工程上不会真的除以 0，而是直接跳过随机抽样，永远选 Logit 最大的第一名（`"北京"`）。

### 2. Top-K 与 Top-P（核采样）：为什么线上更偏爱 Top-P？

即使在 \(T = 1.0\) 下，十几万个不相关的词每个占 0.0001%，加起来也有不可忽视的概率被抽中，一旦抽中一个离谱的词，后面整段话就崩了。因此通常会在抽样前做截断：

- **Top-K（按名次硬砍）**：只保留概率最高的前 \(K\) 个词（比如 `K = 3`，只留北京、上海、杭州），其余全部清零后重新归一化。它的短板在于**太死板**：当模型非常笃定（第 1 名占 99.5%）时，它仍硬塞进另外 \(K-1\) 个烂词；当模型需要发散（比如“列举一个水果”，前 20 个词都很合理）时，它又硬砍成 3 个。
- **Top-P（Nucleus Sampling，按累计概率动态截断）**：把所有词按概率从高到低排，从头累加，加到总和刚好达到 \(P\)（比如 `P = 0.9`）就立刻切一刀。
  - 在上面 \(T = 1.0\) 的例子里，`"北京" (56.4%) + "上海" (34.2%) = 90.6% ≥ 90%`，于是只保留前 2 个词，自动剔除后面的干扰项；
  - 如果换成一个开放问题，前 15 个词平分 90% 概率，Top-P 就会自动放宽到保留 15 个词。

```mermaid
flowchart TD
    DIST["经过 Temperature 缩放后的概率分布"]
    DIST --> TK["Top-K（固定留 K 个）<br/>无论模型笃定还是发散，数量写死"]
    DIST --> TP["Top-P（核采样，累计到 P 为止）<br/>模型笃定时只留 1~2 个，发散时自动放宽"]
    TK --> RENORM["剔除剩余长尾词 → 剩余候选重新归一化 → 抽样"]
    TP --> RENORM
```

## 为什么 `temperature = 0`（Greedy）换个 Batch 答案还是会变？

这是 AI Infra 面试和线上精度排查里最经典的问题之一。很多人的第一反应是：“GPU 多线程并发有随机竞态，所以每次算出来不一样。”

但 Thinking Machines Lab（Horace He 等人）的深入分析指出，这个直觉其实抓错了方向。**在完全相同的输入和完全相同的 Batch 大小下，单个 GPU / NPU 算子绝大多数时候是逐比特确定性的（Run-to-Run Deterministic）。**

真正让 `temperature = 0` 发生漂移的元凶，是 **浮点非结合律** 遇上了 **缺乏批次不变性（Batch Invariance）**：

1. **浮点加法不满足结合律**：在计算机里，受限于 BF16 / FP16 / FP32 的尾数精度，\((a + b) + c\) 与 \(a + (b + c)\) 的舍入结果往往在最后几位比特上存在微小差异。
2. **线上 Batch 大小一直在变**：推理引擎开着 Continuous Batching，你的请求这一秒恰好和另外 3 个用户拼成 `Batch = 4`，下一秒可能和 31 个用户拼成 `Batch = 32`。
3. **底层算子会根据 Batch 动态切换归约方式**：为了在不同形状下把硬件算力吃满，矩阵乘法（GEMM）、RMSNorm 和 Attention 内核会随 Batch 大小动态调整切块（Tiling）策略和并行归约顺序。
4. **蝴蝶效应放大微小差异**：归约顺序一变，某一步两个势均力敌的候选词 Logits 就可能从 `(4.001, 4.000)` 漂成 `(3.999, 4.001)`。`argmax` 在这一步选了不同的词，后面自回归生成的几百个字就会彻底走上另一条分支（真实实测与定位方法见 [换 Batch，为什么答案会变](../performance/same-prompt-different-batch-numerics.md) 和 [GSM8K 精度排查：从 200 题失败到全量与逐题对照](../sglang/gsm8k-accuracy-debugging-from-200-to-full-evaluation.md)）。

```mermaid
flowchart LR
    P["同一条 Prompt（temperature = 0）"]
    P --> B4["进入 Batch = 4<br/>Tiling 归约顺序 A → Logits (4.001, 4.000)<br/>argmax 选词 X → 后续走分支 A"]
    P --> B32["进入 Batch = 32<br/>Tiling 归约顺序 B → Logits (3.999, 4.001)<br/>argmax 选词 Y → 后续走分支 B"]
```

要彻底根除这种漂移，必须重写所有关键算子实现 **Batch-Invariant Kernels（批次不变算子）**，强行锁死不同 Batch 下的归约顺序，但代价是牺牲一部分硬件 Tiling 优化、带来可观的吞吐折扣。因此在大多数线上服务里，大家接受“同路径确定、跨 Batch 允许微小数值分叉”，而在精度评测和回归测试时则严格固定并发与输入序列。

## 结构化输出（Structured Output）：怎么把模型 100% 锁死在合法 JSON 里？

回到开头的第二个问题：不重新训练模型，SGLang 和 vLLM 是怎么保证模型输出 100% 符合你给定的 JSON Schema 或正则表达式的？

答案叫做 **Constrained Decoding（约束解码）**，核心只有两步：**状态机编译** 和 **Logit Mask（词表掩码）**。

1. **把规则编译成自动机**：你传入一个 JSON Schema 或正则表达式，推理引擎在后台（例如 SGLang / vLLM 广泛采用的 **XGrammar** C++ 引擎）把它编译成**有限状态机（FSM）**或支持嵌套递归的**下推自动机（PDA）**。
2. **每步屏蔽非法 Token**：在模型算完 `lm_head` 拿到十几万维 Logits 之后、做 Softmax 之前，引擎查询状态机“当前位置允许接哪些 Token”，然后**把所有非法 Token 的 Logits 全部强行设为 \(-\infty\)**。经过 Softmax 后，\(e^{-\infty} = 0\)，非法 Token 的概率严格等于零，数学上绝对不可能被选出来！

```mermaid
flowchart LR
    CTX["已生成前缀：左花括号 city 冒号 引号"] --> FSM["XGrammar 状态机<br/>查当前合法字符集（允许字符串内容或闭合引号）"]
    FSM --> MASK["构造词表掩码（Bitmask）<br/>合法 Token 保留原分 · 非法 Token（如右花括号或多余解释）置 -∞"]
    MASK --> SM["Softmax 归一化<br/>非法 Token 概率严格 = 0 → 100% 合法输出"]
```

### 为什么 SGLang 的结构化输出能跑得飞快？Jump-Forward 跳步解码

如果只做 Logit Mask，还有一个很浪费算力的地方。看看一个典型的 JSON 输出：

`{"status": "ok", "user_name": "Alice", "retry_count": 3}`

注意里面大量的固定语法壳子，比如 `{"status": "`、`", "user_name": "`、`", "retry_count": `。在状态机眼里，走到这些位置时**只有唯一一条合法出边**，模型根本没有选择权！如果傻傻地让大模型为这些固定字符一个 Token 一个 Token 地跑 Decode 前向，既慢又浪费算力。

SGLang 提出的 **Jump-Forward Decoding（压缩状态机跳步解码）** 专门解决这个浪费：只要状态机检测到前方是一串**唯一确定的固定语法文本**，引擎直接跳过多轮 Decode 采样，把整段固定文本一次性直接拼进上下文、批量推进状态机并统一更新 KV Cache，把宝贵的模型前向算力全部留给真正需要模型思考的字段值（如 `"Alice"` 和 `3`）。

```mermaid
flowchart LR
    subgraph OLD["传统逐 Token 约束解码"]
        O1["Decode 1: 逗号与引号"] --> O2["Decode 2: user"] --> O3["Decode 3: _name"] --> O4["Decode 4: 引号与冒号"] --> O5["Decode 5: Alice"]
    end

    subgraph JF["SGLang Jump-Forward 跳步解码"]
        J1["状态机识别唯一确定键名壳子<br/>user_name 字段前缀"] -- "直接跳过 4 轮 Decode" --> J2["一次性填入并推进 KV<br/>模型只算真正的值：Alice"]
    end
```

## 采样配置速查与新手 4 大误区

别以为采样只是模型最后一行“不花时间的小尾巴”。在词表高达 152,000 维的现代大模型上，**采样本身也会吃掉可观的延迟**：大并发下的 `lm_head` 矩阵乘、对 15 万个浮点数做全词表排序以实现 Top-P，以及如果在 CPU 上同步计算语法掩码，都会在几十毫秒的 Decode 步里制造明显空泡。因此现代引擎会把采样做成 GPU / NPU 融合算子，并让 XGrammar 的掩码计算与设备前向异步重叠。

日常调用或配置服务时，可以按场景直接对照下表选策略：

```mermaid
flowchart TD
    S["按任务场景选采样策略"]
    S --> T1["代码生成 / 数学推理 / 评测基准<br/>Temperature = 0 或 0.1~0.2 · 追求准确与稳定"]
    S --> T2["通用对话 / 创意写作<br/>Temperature = 0.7~1.0 + Top-P = 0.9 · 兼顾自然与防胡说"]
    S --> T3["Agent 工具调用 / 结构化抽取<br/>低 Temperature + JSON Schema（XGrammar 约束解码）"]
    S --> T4["高并发低延迟线上服务<br/>优先融合 GPU/NPU 采样，避免同步 CPU 排序拖慢单步"]
```

最后收拢四个新手最容易踩的误区：

1. **以为“`temperature = 0` 就能保证线上跨并发 100% 一字不差”**：只要底层算子不具备 Batch Invariance，并发批量变化导致的浮点归约顺序差异依然可能让个别 Token 翻盘并引发蝴蝶效应。
2. **以为“Top-K 和 Top-P 只是写法不同，效果差不多”**：Top-K 写死了保留个数，容易在模型笃定时混入低质词或在发散时截断过狠；Top-P 按累计概率自适应伸缩，泛用性明显更好。
3. **以为“结构化输出是靠微调模型学会的”**：推理引擎里的 JSON Schema / 正则约束解码完全发生在采样前的 Logit Mask 阶段，不改任何模型参数就能做到 100% 语法合规。
4. **以为“投机解码不能和随机采样配合”**：前面在 [什么是投机解码](../speculative-decoding/what-is-speculative-decoding.md) 里讲过，通过无损拒绝采样（Rejection Sampling），投机解码在非零 Temperature 和 Top-P 下同样能严格保持与原模型完全一致的输出分布。

## 下一步怎么接着读

如果你想把今天看到的 Logits、Sampling 和数值漂移对应到真实源码与线上实测，推荐接着读这三篇：

- **看 SGLang 里一次 Decode 从前向到 Logits 与 Sampling 的真实代码流**：读 [从一次 Decode 读懂 SGLang：Tensor、缓存与下一枚 Token](sglang-decode-source-reading-primer.md)。
- **看跨 Batch 数值分叉的完整定位实录**：读 [换 Batch，为什么答案会变](../performance/same-prompt-different-batch-numerics.md)。
- **看两轮全量评测只差两题、逐题却翻转 168 道的真实排查**：读 [GSM8K 精度排查：从 200 题失败到全量与逐题对照](../sglang/gsm8k-accuracy-debugging-from-200-to-full-evaluation.md)。

## 参考资料

- Ari Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020（提出 Nucleus / Top-P Sampling）。
- Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, NeurIPS 2024；Yixin Dong et al., *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models*, 2024（说明压缩状态机 Jump-Forward 与高性能约束解码）。
- Horace He & Thinking Machines Lab, *Defeating Nondeterminism in LLM Inference*, 2025（深入分析 Greedy 解码非确定性与 Batch Invariance 根因）。

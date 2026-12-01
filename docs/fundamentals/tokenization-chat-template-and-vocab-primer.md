# Tokenization、Chat Template 与词表入门：一句话是怎么变成 Tensor 的，为什么错一个换行符就能废掉前缀缓存？

线上做大模型推理优化时，经常会碰到一件让人哭笑不得的事。

团队花了好几天把 128K 的长 System Prompt 调通了 RadixCache / Prefix Cache，满心期待 90% 以上的缓存命中率。结果业务一接入，监控面板上的缓存命中率直接掉成 **0%**。一查请求原文，仅仅是因为业务方在 System Prompt 第一行顺手插了一句“当前时间：2026-05-01 14:23:01”，或者在固定模板末尾多带了一个换行符，导致整段前缀的 Token ID 在开头就分了叉。

另一个常见困惑是：把模型从早期的 32K 词表升级到现在的 128K 或 152K 词表后，为什么显存突然多吃了好几个 GB，`lm_head` 和采样耗时也跟着变长了？

其实，在第一行矩阵乘法真正跑起来之前，用户发来的对话 JSON 还要先穿过 **Chat Template、Tokenizer（分词器）和 Embedding 查表**；而在模型吐出数字之后，还要经过 **Detokenizer（反分词器）** 才能变成屏幕上不乱码的流式中文。这篇文章面向零基础读者，用 6 张示意图和具体例子，把这条“文本进、文本出”的底层链路一次讲透。

## 从一句话到 Tensor：大模型入口与出口全链路

大模型内部的显卡或 NPU 只认识浮点数矩阵，不认识中文、英文或 JSON。一条典型的 Chat Completions 请求在进入和离开推理引擎时，必须完整走完下面这条流水线：

```mermaid
flowchart LR
    MSG["1. 对话 JSON<br/>system / user / assistant"] --> TPL["2. Chat Template<br/>按模板拼成带特殊标记的单条文本"]
    TPL --> TOK["3. BPE Tokenizer<br/>切分成整数 Token ID 序列"]
    TOK --> EMB["4. Embedding 查表<br/>把 [T] 整数变成 [T, H] 浮点张量"]
    EMB --> LLM["5. Transformer 主干<br/>Attention + MLP / MoE"]
    LLM --> HEAD["6. lm_head + Sampling<br/>产出下一个整数 Token ID"]
    HEAD --> DETOK["7. 增量 Detokenizer<br/>拼齐 UTF-8 字节后流式推 SSE"]
```

在 SGLang 和 vLLM 这类生产引擎里，第 2、3 步（Tokenize）和第 7 步（Detokenize）通常会**拆到独立的 CPU 进程里异步执行**，绝不放在主调度循环里同步跑。原因很实在：把一条 128K 的长文档做纯 CPU 分词，动辄需要几十到上百毫秒，如果堵在 Scheduler 主进程里，整张卡的 Decode 批次都会跟着停摆（完整多进程链路见 [SGLang 请求执行全链路](../sglang/sglang-ascend-request-lifecycle.md)）。

## BPE 分词是怎么工作的？为什么“字数”不等于“Token 数”？

把文本切成整数 ID 时，如果按**单个字符**切，一段话会变得极长，直接把 \(O(N^2)\) 的 Attention 算炸；如果按**整个词**切，中英文加上代码变量名、拼写错误和数字组合，词表会膨胀到几百万，Embedding 矩阵根本塞不进显存。

现代大模型（GPT、Llama-3、DeepSeek、Qwen 等）几乎清一色采用 **Byte-level BPE（字节级字节对编码）**，在两者之间取了最优雅的折中：

1. **起点是 256 个基础 UTF-8 字节**：任何人类文字、代码甚至冷门 Emoji 都可以拆成 0~255 的字节序列，所以永远不会出现“不认识的词（OOV）”。
2. **训练词表时反复合并最高频的相邻对**：在海量语料里统计哪两个相邻片段出现最频繁（比如 `"t"` 和 `"h"` → `"th"`，再和 `"e"` 合并成 `"the"`；中文里 `"大"` 和 `"模"`、`"型"` 合并成 `"大模型"`），合并一次就在词表里新增一个编号，直到词表涨到目标大小（如 128,000 或 152,000）。
3. **推理期按合并规则贪心查表**：文本进来先拆成基础片段，再沿词表里的合并优先级一路拼成最紧凑的 Token ID 序列。

```mermaid
flowchart TD
    RAW["原始文本：“大模型推理”"] --> UTF8["1. 转为原始 UTF-8 字节序列（永无未知词）"]
    UTF8 --> MERGE["2. 按 BPE 词表高频合并规则贪心拼接<br/>常见词合并为 1 个 Token，生僻字保留为 2~3 个字节 Token"]
    MERGE --> IDS["3. 输出整数序列 input_ids<br/>例如 [84321, 99102]"]
```

这也直接解释了**为什么早期模型跑中文特别费钱又费显存**：早期的 32K 英文为主词表（如 Llama-2）里几乎没收录常用中文词，一个汉字只能退化成 **2 到 3 个原始 UTF-8 字节 Token**；同样的意思，中文消耗的 Token 数和 KV Cache 是英文的两三倍。而 DeepSeek（128K）和 Qwen（152K）大幅扩充了中文常用词表，把中文压缩率降到了约 0.6–1.5 Token/字，既省了 KV Cache，又直接减少了生成步数。

## Chat Template 与 Special Tokens：多轮对话怎么变成一维序列？

很多刚接入 API 的开发者会以为模型原生支持 `role: system / user / assistant / tool` 这种 JSON 结构。其实 Transformer 根本看不懂 JSON，它只接收**一维的整数数组**。

负责把结构化 `messages` 翻译成一维文本的，叫做 **Chat Template**（通常以 Jinja2 模板形式保存在模型目录的 `tokenizer_config.json` 里）。它会在不同角色的消息前后插入专门的 **Special Tokens（特殊控制标记）**：

```mermaid
flowchart LR
    JSON["结构化 messages 数组<br/>system + user + assistant + user"] --> JINJA["Chat Template 渲染"]
    JINJA --> FLAT["扁平文本<br/>im_start system ... im_end<br/>im_start user ... im_end<br/>im_start assistant"]
    FLAT --> ID["Special Token 独占固定 ID<br/>绝不会被 BPE 拆碎"]
```

Special Tokens 在推理引擎里扮演着两个生死攸关的角色：

1. **角色与工具调用边界**：告诉模型哪一段是系统指令、哪一段是用户输入、哪一段是工具返回结果，防止提示词注入或角色错乱。
2. **停止符（Stop Token / EOS）**：模型吐出 `<|im_end|>` 或 `<|eos|>` 对应的特殊 ID 时，Scheduler 才会判定这条请求生成完毕并立刻释放它的 KV Cache。如果客户端自己手拼模板、拼错了特殊标记，模型要么答非所问，要么根本吐不出停止符，一直胡言乱语直到撞上 `max_tokens` 上限！

## 为什么错一个换行符或时间戳，就能废掉 128K 前缀缓存？

理解了 Chat Template 和 BPE 之后，就能一眼看穿线上 Prefix Cache / RadixCache 最常见的两类“莫名其妙全 Miss”事故。

RadixCache（前缀树缓存）复用的前提非常严格：**新请求和历史缓存的 Token ID 序列必须从第 0 个位置开始逐位完全一致**。只要在第 \(k\) 个 Token 处出现哪怕 1 个 ID 不同，后面全部 \(N - k\) 个 Token 的 Attention 上下文都已经变了，KV Cache 无法复用，只能从第 \(k\) 个位置开始全部重算（原理见 [什么是 KV Cache](what-is-kv-cache.md)）。

实际业务里，最容易触发前缀失效的是两种写法：

1. **把动态字段塞在 Prompt 开头**：比如在 System Prompt 第一行写上“当前时间：`2026-05-01 14:23:01`”或“会话 ID：`req_98123`”。每条请求在第 5 个 Token 就分了叉，后面 128K 固定文档和规则全部作废。**正确做法是把所有稳定不变的内容（系统指令、工具定义、长文档）放最前面，把时间戳、用户当前提问放最后面。**
2. **换行符与空格引发的 BPE 边界漂移**：假设缓存里有一段固定前缀以 `"结果如下"` 结尾，对应 Token ID `[1024, 2048]`。如果新请求紧挨着拼了一个换行符或空格，BPE 词表里恰好把 `"如下\n"` 合并成了另一个完全不同的单 ID `[88912]`，那么缓存匹配就会在拼接边界处提前断开！

```mermaid
flowchart TD
    subgraph MISS["反例：动态时间戳放在 System Prompt 开头"]
        M1["Req 1: [时间 14:23:01] + [128K 固定文档]"] --> M3["第 5 个 Token 即分叉<br/>128K 缓存命中率 = 0%"]
        M2["Req 2: [时间 14:23:05] + [128K 固定文档]"] --> M3
    end

    subgraph HIT["正例：稳定前缀置顶，动态信息放末尾"]
        H1["Req 1: [128K 固定文档] + [时间 14:23:01 + 问题 A]"] --> H3["前 128K Token 逐位一致<br/>RadixCache 几乎 100% 命中！"]
        H2["Req 2: [128K 固定文档] + [时间 14:23:05 + 问题 B]"] --> H3
    end
```

## 词表变大（32K → 152K）的隐形代价与流式防乱码

### 1. 词表扩容的双向工程账

把词表从 32K 扩到 152K，对推理系统来说是一笔非常典型的双向权衡。假设模型隐藏维度 \(H = 5,120\)、BF16 精度（每参数 2 字节），且输入 `Embedding` 和输出 `lm_head` 不共享权重：

- **`V = 32,000`**：词表相关权重约 `2 × 32,000 × 5,120 × 2 字节 ≈ 0.65 GB`；
- **`V = 152,000`**：词表相关权重暴涨到 `2 × 152,000 × 5,120 × 2 字节 ≈ 3.11 GB`（翻了近 5 倍）。

不仅常驻显存涨了，Decode 每一步最后的 `lm_head` 矩阵乘（`[B, H] × [H, V]`）和采样阶段对 `V` 维 Logits 做 Softmax / Top-P 排序的计算量也跟着翻了近 5 倍（所以多卡推理往往用 **Vocab Parallel** 把词表切到多张卡上分摊显存与计算）。但因为它把同样一段中文或代码压缩掉了 30%–50% 的 Token 数，省下来的 KV Cache 和 Decode 总步数收益远超单步增量，总体依然非常划算。

```mermaid
flowchart LR
    BIG["词表扩大：32K → 152K"]
    BIG --> COST["单步代价上升<br/>Embedding + lm_head 显存涨 ~5 倍<br/>每步 lm_head GEMM 与 Sampling 变重"]
    BIG --> GAIN["全局收益更大<br/>中文与代码 Token 数大降 30%~50%<br/>KV Cache 更省、生成总步数大幅减少"]
```

### 2. 流式输出中文为什么不会闪现乱码 ``？

在 Byte-level BPE 下，一个生僻汉字或 Emoji 经常被拆成 2 到 4 个连续的 UTF-8 字节 Token 逐个吐出。如果服务端每生成一个 Token 就急着解码成字符串发给前端，第 1 个字节单独根本不是合法的 UTF-8 字符，用户屏幕上就会先闪出一个乱码符号 ``，下一毫秒再跳回正常汉字。

因此，SGLang 和 vLLM 的 **Incremental Detokenizer（增量反分词器）** 都会在后台维护一个极轻量的滑动缓冲区：每收到一个新 Token ID，先查字节并判断末尾是不是未闭合的多字节 UTF-8 序列；如果还没凑齐，就先在缓冲区里多等 1 到 2 个 Token，等凑成一个完整的合法汉字或 Emoji 后，再通过 SSE 推送给客户端。

```mermaid
flowchart LR
    T1["Step 1 吐出字节 Token 0xF0"] --> BUF["增量 Detokenizer 缓冲区<br/>检测到 UTF-8 序列未闭合，暂缓发送"]
    T2["Step 2~4 吐出剩余 3 个字节"] --> BUF
    BUF -- "凑齐完整 4 字节 Emoji / 汉字" --> SSE["通过 SSE 推送合法字符，前端零乱码"]
```

## 新手最容易踩的 4 个坑与下一步怎么读

1. **在 System Prompt 开头拼接动态时间、用户昵称或随机数**：直接让整个长上下文 Prefix Cache 归零，所有动态字段务必挪到最后。
2. **手写拼接对话模板而不调用官方 Chat Template**：漏一个换行符或写错一个 Special Token，轻则回答质量明显下降，重则模型吐不出停止符一直刷满 `max_tokens`。
3. **用“中文字数”直接估 KV Cache 和压测吞吐**：中文、英文、JSON 和代码的字/Token 比例差别极大，做显存估算和压测校准时，一定要用目标模型自己的 Tokenizer 跑出真实 Token 数。
4. **忽略长文本 CPU 分词耗时**：在压测客户端或同步脚本里对 128K 文本反复做分词，很可能把瓶颈卡在客户端 CPU 而不是卡在 GPU/NPU 上。

如果你想顺着这条入口与出口链路继续往深处读，推荐接着看：

- **看采样与结构化输出底层机制**：读 [大模型采样与解码入门：从 Logits、Temperature、Top-K/P 到 Greedy 漂移与结构化输出](llm-sampling-and-structured-output-primer.md)。
- **看 Prefix Cache 与 RadixCache 如何按 Token ID 复用 KV**：读 [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md) 和 [把 128K 前缀缓存场景跑准](../performance/128k-prefix-cache-benchmark-calibration.md)。
- **看 SGLang 里 Tokenizer、Scheduler 和 Detokenizer 多进程如何衔接**：读 [SGLang 请求执行全链路](../sglang/sglang-ascend-request-lifecycle.md)。

## 参考资料

- Rico Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units*, ACL 2016；OpenAI *tiktoken* & Hugging Face *Tokenizers* Documentation（说明 Byte-level BPE 与 Chat Template 规范）。
- SGLang Documentation, *RadixAttention & Tokenizer/Detokenizer Architecture*（说明前缀树严格 Token ID 匹配与独立异步分词/反分词进程）。

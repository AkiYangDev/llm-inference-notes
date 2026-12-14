# DeepSeek-V4.1-Flash-1214 深度拆解：763B 参数怎么做到 Prefill 只算 8B、1M 上下文 KV 压到 890 字节

2026 年 12 月 14 日，DeepSeek 开源了最新模型 **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**（MIT 协议，API 仍沿用 `deepseek-flash` 且价格不变）。官方榜单放出来时，最抓人眼球的是一组跨代级的 Agent 跳分：相比两个月前的 `DeepSeek-V4.1-Flash-1017`，`Terminal-Bench 4.1` 从 `39.2` 拉到 `61.1`，`Terminal-Bench Science 0.1` 从 `11.3` 翻了四倍到 `46.5`，`SWE-sweep` 从 `4.9` 涨到 `13.1`（压过榜单上的 `GPT 6.2 Sol` 和 `Claude Opus 5.5`），`OSWorld V2.1` 冲上 `83.3`，清华求真书院 65 题研究级数学私有集 `THU-ResearchMath` 也从 `42.7` 涨到 `65.7`。同时官方明确披露，这一版由英伟达与华为昇腾 950DT 算力联合训练完成。

如果你把 `DeepSeek-V4.1-Flash-1214` 和 `DeepSeek-V4.1-Flash-1017` 两个 Hugging Face 仓库的 `config.json` 拉下来做一次 `diff`，会撞见一个非常有意思的结果：**两份 `config.json` 逐字节完全一致，一行都没改。**

这个结果刚好把我们要搞明白的事劈成了两半。第一半是 `1214` 这一版到底把什么能力练出来了，为什么总输出 Token 数没怎么涨，端到端任务耗时却能缩短一大截；第二半则是藏在这份 `config.json` 与官方参考实现 `inference/model.py` 背后的整套 V4.1-Flash 硬件友好架构。一个总参数高达 **763B**、支持 **1M（1,048,576）上下文** 的原生多模态大模型，凭什么在 Prefill 阶段每 Token 只激活约 **8B** 参数、Decode 阶段激活约 **16B** 参数，还能把全局 HBM KV Cache 死死压到 **890 字节/Token**（1M 上下文不到 1 GB）？

<details markdown="1">
<summary>源码基线与数据来源说明</summary>

本文全部维度、层号、量化粒度与模块计算流程均逐行核对自官方开源仓库 `deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f477ea07125394e8be834696f6f9b13cfe` 中的 `config.json`、`README.md` 与 `inference/model.py`，架构论文参考 `arXiv:2609.19969`（*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*），`GPT-6.3 Astra` 横向对照数据核对自 OpenAI 2026 年 12 月 11 日官方发布评测表（两表在 `Claude Opus 5.5` 的 `Terminal-Bench-Science 0.1` 得分同为 `63.3`），生产推理侧核对 SGLang 的 `DeepSeek-V4_1.mdx` 与 `deepseek_v41.py` / `deepseek_v4_replay_tail.py` / `deepseek_v4_boundary.py`。

</details>

```mermaid
flowchart LR
    IMG["输入图像<br/>32 层 ViT (0.41B)<br/>14x14 Patch + 3x3 下采样"] --> EMB["词表 Embedding (129,280)<br/>展开为 4 路 mHC 残差流"]
    TXT["输入文本 Token"] --> EMB
    EMB --> ENC["Causal Encoder (Layer 0..19)<br/>第 1/14 层挂载 Engram 查表 (196.9B)<br/>仅 Layer 2 / 8 / 14 产出 2:1 压缩 KV"]
    ENC --> L20["Layer 20 全局枢纽<br/>产出唯一 1:1 解码器全局 KV<br/>同步做 Level-1 候选块粗筛 (2048 块)"]
    L20 --> DEC["Decoder (Layer 20..39)<br/>20 层共享 Layer 20 全局 KV<br/>Layer 24/28/32/36 仅在候选池内精排"]
    DEC --> HEAD["LM Head 输出主预测<br/>单步全局 KV 仅 890 B/tok"]
    DEC -->|"提取 Layer 37/38/39 输入隐状态"| DSP["原生 DSpark 投机草稿 (Layer 40..42, 14.1B)<br/>一次并行猜 5 词 + Markov 修正 + 置信度打分"]
```

## 先看 1214 这一版到底升级了什么

因为 `1214` 的模型骨架与 `1017` 完全同构，所有跳分都来自后训练、数据工程、多算力联合训练以及 Agent 交互范式的重塑。把官方模型卡里的评测成绩直接摆出来，变化集中在**长程编程、科学研究终端操作、自主操作电脑（CUA）和前沿数学推理**四条硬核赛道上：

| 评测基准 | DS-V4.1-Flash-1214 | DS-V4.1-Flash-1017 | MiniMax M4 | Kimi K3.1 Pro | GPT-6.2 Sol | Claude Opus 5.5 | GPT-6.3 Astra* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Terminal-Bench 4.1 | **61.1** | 39.2 | 56.6 | 68.2 | 61.5 | 66.4 | **67.3** |
| Terminal-Bench Science 0.1 | **46.5** | 11.3 | 42.9 | 38.1 | 67.1 | 63.3 | **78.9** |
| SWE-sweep | **13.1** | 4.9 | 3.9 | 2.9 | 11.6 | 10.1 | 未公开 |
| OSWorld V2.1 | **83.3** | 74.9 | 80.0 | 79.6 | 75.5 | **87.2** | 未公开 |
| THU-ResearchMath | **65.7** | 42.7 | 44.3 | 53.9 | **86.2** | 81.3 | 未公开 |

官方注明，前六列数据来自 DeepSeek-V4.1-Flash-1214 模型卡（代码智能体跑在 Claude Code 框架下，`THU-ResearchMath` 为清华大学求真书院 65 题研究级数学私有集）；最右列 `GPT-6.3 Astra*` 数据来自 OpenAI 2026 年 12 月 11 日官方发布表（中等思考强度，与 DeepSeek 表在 `Claude Opus 5.5` 的 `Terminal-Bench Science 0.1` 均为 `63.3`、`Terminal-Bench 4.1` 为 `65.8` vs `66.4`，口径高度可比；`GPT-6.3 Astra` 官方未单独公布新版 `OSWorld V2.1` 与 `SWE-sweep` 同口径分）。

比单纯涨分更值得推理工程师琢磨的，是 `1214` 在 **性能-墙钟时间帕累托前沿（Performance vs. Wall-Clock Time Pareto Frontier）** 上的改法。做过 Coding Agent 或 Computer Use 的人都知道，真正把用户等疯的往往不是模型吐字慢，而是“模型思考一下 → 调一次 `grep` → 等工具返回 → 重新 Prefill → 再调一次 `read_file` → 再等返回”的串行乒乓轮次。`1214` 保持总输出 Token 数与 `1017` 基本持平，但通过强化**并行工具调用（Parallel Tool Calling）**，把原本拆成四五轮独立来回的读文件、查日志、跑测试合并进同一轮发出，大幅削减工具等待与多轮重进队列的次数，直接把端到端完成任务的时间压了一大截。

```mermaid
flowchart LR
    subgraph OLD["1017 串行工具调用：总 Token 接近，但等待轮次多"]
        direction LR
        A1["思考 + 调工具 A"] --> W1["等待 A 返回<br/>再排队 Prefill"] --> A2["思考 + 调工具 B"] --> W2["等待 B 返回<br/>再排队 Prefill"] --> A3["思考 + 调工具 C"] --> W3["等待 C 返回"] --> A4["产出修改"]
    end
    subgraph NEW["1214 并行工具调用：单轮合并下发，大幅压短墙钟时间"]
        direction LR
        B1["思考 + 同轮并发下发<br/>工具 A / 工具 B / 工具 C"] --> WB["单次并发等待全部返回<br/>只需 1 次回灌 Prefill"] --> B2["直接产出修改"]
    end
```

除了并行工具调用，`1214` 还释放了三个务实的工程信号。首先是 **CUA（Computer Use Agent）能力成体系开放**：搭配原生 32 层 ViT 视觉编码器，模型能在后台读取屏幕、获取权限并连续操作操作系统完成长程任务，直接接入 DeepSeek Harness（`dsh`）、Claude Code、Codex、OpenCode 及对应的 CUA 后端，把 `OSWorld V2.1` 推到了 `83.3`。

其次是**英伟达与华为昇腾 950DT 联合训练**。过去国产算力多停留在推理适配层，这次 `1214` 明确由异构集群联合训练产出 763B 级开源权重，再配合官方持续开源的昇腾生产级推理框架 DeepInfer，训练与推理两端都在向跨硬件同构收敛。

最后是**权重零改造替换与协议工程化**。因为 `config.json` 与 `1017` 完全一致，已部署 SGLang、vLLM 或 DeepInfer 的服务直接换权重就能起服。仓库还把 `encoding/encoding.py` 定为提示词编码的权威参考（明确写出与 `chat_template.jinja` 冲突时以 `encoding` 为准），并同步开源了 Rust 编写、带 Python 绑定的 `deepseek-recipe`，把 Messages / Chat Completions / Responses API 到 DeepSeek V4/V4.1 词元及流式思考、工具调用的编解码收进统一协议库。

## 这组 Benchmark 分数到底处在什么水平

光看上面那张 7 列数字表，没天天盯榜单的读者很容易犯迷糊：为什么 `SWE-sweep` 全场最高才 `13.1`，而 `OSWorld V2.1` 动辄八十多分？`MiniMax M4`、`Kimi K3.1 Pro`、`GPT-6.2 Sol`、`Claude Opus 5.5` 和三天前刚发布的 `GPT-6.3 Astra` 各自是什么体量、什么价位？把“考什么”和“对手是谁”摊开，才能看清 `DeepSeek-V4.1-Flash-1214` 的真实站位。

### 先看清五道考题分别在考什么

这五个基准覆盖的是 2026 年底最硬的五类 Agent 与前沿推理能力，题型难度和打分口径差异极大：

| 评测基准 | 考什么任务 | 为什么分数落在当前区间 |
| --- | --- | --- |
| Terminal-Bench 4.1 | 跨软件、运维、安全、科研的容器隔离命令行长程任务 | v4.1 专门封堵了 Agent 篡改判题脚本的 Reward Hacking，每步都吃实打实的 Shell 排障与环境操作能力 |
| Terminal-Bench Science 0.1 | 在终端里完成跨学科科研计算、代码复现与实验验证 | 同时压榨深层专业知识密度和长链条科学推理，最容易拉开小激活模型和顶级闭源旗舰的差距 |
| SWE-sweep | Meta 与 SWE-bench 原班作者提出，**不给任何 Issue 描述或报错线索**，把 Agent 直接丢进真实大仓库自主巡检、找 Bug 并修复 | 没有任务提示、完全靠自主探索和代码审计，目前所有顶级模型都只在个位数到十出头区间 |
| OSWorld V2.1 | XLANG Lab 2026 年 9 月发布的 108 道真实桌面操作题（人类中位耗时约 1.6 小时，动辄数百步鼠标键盘与视觉交互） | 榜单采用检查点部分得分（Partial Credit）口径，所以头部模型落在 75–87 分区间，极度考验原生视觉定位与长程状态记忆 |
| THU-ResearchMath | 清华大学求真书院 65 道本科高年级到研究生研究级数学私有题 | 题库未公开、无训练数据污染风险，直测模型纯粹的数学推理天花板 |

### 把六款参照模型的体量、激活参数与价格摆到同一张桌子上

很多评测只比分数、不比体重和价格，这在推理工程里是不完整的。把 `1214` 和榜上五款 2026 年底主流模型（含 12 月 11 日刚发布的 OpenAI 旗舰 `GPT-6.3 Astra`）拉到同一张参数与价格对照表里，反差立刻一目了然：

| 模型（发布时间） | 开源 / 定位 | 总参数 / 每 Token 激活 | 上下文窗口 | 官方 API 标准价（输入 / 缓存命中 / 输出，美元每百万 Token） |
| --- | --- | --- | ---: | --- |
| **DeepSeek-V4.1-Flash-1214**（2026.12.14） | MIT 开源 / 极速 Flash | **763B / Prefill 8B + Decode 16B** | 1M | 错峰 **0.15 / 0.003 / 0.60**；高峰 **0.30 / 0.006 / 1.20** |
| MiniMax M4（2026.12） | 开放权重 / 开源旗舰 | 约 2.74T / 约 **66B**（68 层） | 1M | 标准 0.80 / 0.05 / 3.10（高速档 1.60 / 0.10 / 6.20） |
| Kimi K3.1 Pro（2026.11） | 开放权重 / 开源旗舰 | 约 2.8T / 约 **104B**（93 层，1.56 TB） | 1M | 标准 2.00 / 0.20 / 10.00（高速档 4.00 / 20.00） |
| GPT-6.2 Sol（2026.11.17） | 闭源 / OpenAI 中档高效主力 | 未公开 | 1.05M | 2.00 / 0.10 / 10.00（超 272K 输入涨至 4.00） |
| Claude Opus 5.5（2026.09.22） | 闭源 / Anthropic 旗舰 | 未公开 | 1M | 4.00 / 0.20 / 20.00（Fast 模式 8.00 / 40.00） |
| **GPT-6.3 Astra**（2026.12.11） | 闭源 / OpenAI 顶配旗舰 | 未公开 | 约 1.1M | **8.00 / 0.40 / 40.00**（超 272K 涨至 16.00 / 0.80 / 60.00） |

先看两张同口径的横向柱状图。第一张是检验综合命令行编程与工程实操的 `Terminal-Bench 4.1`：

```mermaid
xychart-beta
    title "Terminal-Bench 4.1 横向对比（命令行工程与长程 Agent）"
    x-axis ["V4.1-1017", "MiniMax M4", "V4.1-1214", "GPT-6.2 Sol", "Opus 5.5", "GPT-6.3 Astra", "Kimi K3.1 Pro"]
    y-axis "Score (%)" 0 --> 80
    bar [39.2, 56.6, 61.1, 61.5, 66.4, 67.3, 68.2]
```

第二张是最吃深层知识储备与科学推理上限的 `Terminal-Bench-Science 0.1`（OpenAI 12 月 11 日表与 DeepSeek 12 月 14 日表在 `Claude Opus 5.5 = 63.3` 处精确同口径对齐）：

```mermaid
xychart-beta
    title "Terminal-Bench-Science 0.1 横向对比（科研终端硬核推理）"
    x-axis ["V4.1-1017", "Kimi K3.1 Pro", "MiniMax M4", "V4.1-1214", "Opus 5.5", "GPT-6.2 Sol", "GPT-6.3 Astra"]
    y-axis "Score (%)" 0 --> 90
    bar [11.3, 38.1, 42.9, 46.5, 63.3, 67.1, 78.9]
```

### 一句话定性：越级压过万亿级开源旗舰，逼近闭源主力，但距 GPT-6.3 Astra 的科研天花板仍有明确代差

把上面两张图和另外三项指标（`SWE-sweep`、`OSWorld V2.1`、`THU-ResearchMath`）合在一起看，`DeepSeek-V4.1-Flash-1214` 的真实能力画像可以切得非常精准，不拔高也不贬低：

1. **横扫开源阵营：用 1/4 到 1/6 的激活参数，打赢 2.7T–2.8T 级开源旗舰**。`MiniMax M4` 总参约 2.74T、激活 66B（Decode 激活量是 `1214` 的 4.1 倍，Prefill 是 8.2 倍），`1214` 在全部 5 项测试里打出 **5:0 全胜**（`SWE-sweep` 13.1 vs 3.9，`THU-ResearchMath` 65.7 vs 44.3）。`Kimi K3.1 Pro` 总参约 2.8T、激活高达 104B（Decode 激活量是 `1214` 的 6.5 倍，Prefill 更是 13 倍，单权重就要 1.56 TB 必须多机部署），`1214` 照样在 5 项里赢下 4 项，只在 `Terminal-Bench 4.1` 落后 7.1 分（61.1 vs 68.2）。DeepSeek 官方说“整体性能追平体量数倍于它的开源模型”，指的就是这组硬数据。
2. **对比闭源中档主力与旧旗舰：工程 Agent 局部反超，硬科研和数学退居次席**。面对 OpenAI 11 月的中档主力 `GPT-6.2 Sol`（价位约 `1214` 的 7–17 倍），`1214` 在 `Terminal-Bench 4.1` 打平（61.1 vs 61.5），在自主找 Bug 的 `SWE-sweep`（13.1 vs 11.6）和桌面操作 `OSWorld V2.1`（83.3 vs 75.5）实现反超；面对 Anthropic 旗舰 `Claude Opus 5.5`（价位约 `1214` 的 13–33 倍），`1214` 在 `SWE-sweep` 夺得全场第一（13.1 vs 10.1），`OSWorld V2.1`（83.3 vs 87.2）与 `Terminal-Bench 4.1`（61.1 vs 66.4）也咬在 4–5 分以内。但一旦切到纯科研终端（`46.5` vs `63.3 / 67.1`）和研究级数学（`65.7` vs `81.3 / 86.2`），16B 激活参数的物理上限就显露出来，稳定落后 16–21 分。
3. **直面闭源顶配天花板 `GPT-6.3 Astra`：日常工程省出几十倍账单，科研上限留给超重旗舰**。OpenAI 于 12 月 11 日发布的 `GPT-6.3 Astra` 代表当下闭源算力堆出来的最高上限：在 `Terminal-Bench 4.1` 上拿到 `67.3`（领先 `1214` 6.2 分），在 `Terminal-Bench-Science 0.1` 上直接飙到 **`78.9`**，拉开 `1214` 整整 **32.4 分**的代差，还自带原生音视频流理解和 24 小时 Persistent 持久推理模式。但对应的账单也极重：标准输出价 40 美元/百万 Token 是 `1214` 错峰价的 **67 倍**、高峰价的 **33 倍**；而超过 272K 长上下文时 `GPT-6.3 Astra` 还会触发双倍计费（16 / 0.80 / 60 美元），此时长上下文高频 Agent 缓存命中单价更是达到 `1214`（0.003–0.006 美元）的 **133 到 266 倍**。

把这六款模型按“能力梯队 × 体量与成本”放进一张业务选型全景图，团队落地方案一眼就能拍板：

```mermaid
flowchart TD
    subgraph T1["顶配闭源天花板（输入 4–8 美元 / 输出 20–40 美元）"]
        M_A["GPT-6.3 Astra<br/>Science 78.9 / TB4.1 67.3<br/>科研深水区与 24h 持久推理首选，长上下文成本极高"]
        M_C["Claude Opus 5.5<br/>OSWorld 87.2 / THU-Math 81.3<br/>综合桌面操作与复杂数学推理标杆"]
    end
    subgraph T2["闭源主力 & 万亿级开源巨无霸（输入 0.8–2 美元 / 输出 3.1–10 美元）"]
        M_S["GPT-6.2 Sol<br/>THU-Math 86.2 / Science 67.1<br/>数理均衡主力，CUA 偏弱"]
        M_K["Kimi K3.1 Pro (2.8T / 104B 激活)<br/>TB4.1 68.2 领跑开源，需多机 1.56 TB 部署"]
        M_M["MiniMax M4 (2.74T / 66B 激活)<br/>全模态开源大杯，5 项均被 1214 越级反超"]
    end
    subgraph T3["轻量极速 Flash 越级层（输入 0.15–0.30 美元 / 缓存 0.003–0.006 美元 / 输出 0.60–1.20 美元）"]
        M_D["DeepSeek-V4.1-Flash-1214 (763B / 8B Prefill + 16B Decode)<br/>SWE-sweep 13.1 全场第一 / OSWorld 83.3 / TB4.1 61.1<br/>高频 Coding Agent、批量 CUA 与私有化单机部署性价比之王"]
    end
    T3 -->|"遇到科研计算 / 前沿数学硬瓶颈再路由升级"| T1
    T3 -->|"单机 8 卡私有部署即可打出超越 2.7T 开源旗舰的表现"| T2
```

这也正是 2026 年底很多一线 Agent 团队采用**分层路由（Model Routing）**的标准范式：把占全天请求量 85%–90% 的代码巡检、仓库检索、常规修复、多步桌面操作和长上下文工具循环全部交给 `DeepSeek-V4.1-Flash-1214`（既能吃到 0.003 美元/百万 Token 的超低缓存命中价和并行工具调用的极速墙钟，又能在单台 8 卡机器上私有化部署）；只有遇到跨学科科研推导、极难数学证明或超长周期高价值攻关任务时，再按需升级路由给 `GPT-6.3 Astra` 或 `Claude Opus 5.5` 收口。

## 拆开 763B 的参数账和显存账

看大模型架构，最怕只盯着宣传稿里的总参数量和激活参数量。拿官方 `config.json` 里的确切维度手算一遍，整个 763B 的重量分布和显存占用立刻透明。

先核对主干核心维度：`num_hidden_layers = 40`，`hidden_size = 5120`，`moe_intermediate_size = 2304`，`n_routed_experts = 384`，`n_shared_experts = 1`，`num_experts_per_tok = 6`，`vocab_size = 129280`。Attention 侧每层 64 个 Query 头、单头 512 维，但 `num_key_value_heads = 1`，且 Q 投影做了 `q_lora_rank = 1280` 低秩压缩，输出投影做了 `o_groups = 8` 分组、`o_lora_rank = 1024` 的分组低秩压缩，算下来单层 Attention 仅占约 `126.6M` 参数，单个 SwiGLU 专家占 `3 × 5120 × 2304 = 35.39M` 参数，单层 384 个路由专家占 `13.59B` 参数。

把全模型四大块全部加起来，正好对上 Hugging Face 上标出的 **763B**：

| 模块构成 | 精确计算口径（来源 `config.json` & `model.py`） | 参数量 | 量化格式（`quantization_config`） | 约占存储体积（不含 Scale） |
| --- | --- | ---: | --- | ---: |
| 40 层 MoE 主干 | 40 × (Attention 126.6M + 385 专家 × 35.39M + Gate) | **550.14B** | 路由专家 **FP4** / 稠密层 **FP8 (32×32 UE8M0)** | 约 277.6 GB |
| 词表 Embedding + LM Head | 2 × 129,280 × 5,120（不共享权重） | **1.32B** | **BF16** | 约 2.6 GB |
| Engram 条件记忆（第 1、14 层） | (384,006,168 + 384,016,682) × 256 + 两层 `wkv` 投影 | **196.93B** | **FP8 E4M3**（按行切分，查表时反量化） | 约 196.6 GB |
| 原生 DSpark 草稿（第 40–42 层） | 3 × (129 专家 × 35.39M + Attn) + 256 秩 Markov 头 | **14.14B** | 路由专家 **FP4** / 稠密 **FP8** | 约 7.7 GB |
| 32 层原生 ViT 视觉编码器 | 32 层，`hidden_size = 1024`，`inter = 2816` | **0.41B** | **BF16 / FP8** | 约 0.8 GB |
| **全模型合计** | **主干 551.5B + Engram 196.9B + DSpark 14.1B + ViT 0.4B** | **762.95B** | 混合精度原生出厂 | **约 485 GB（裸权重）** |

再看每个 Token 真正算到的激活参数：

\[
\text{单层激活} = \text{Attn } (126.6\text{M}) + (6\text{ 路由} + 1\text{ 共享}) \times 35.39\text{M} + \text{Gate} \approx 376.3\text{M}
\]

乘以 40 层再加上 Embedding / LM Head，**Decode 每 Token 激活约 16.38B**（不含词表层约 15.05B）；而在 Prefill 阶段，凭借下面要讲的 Causal Encoder-Decoder 与 SWA 有界重放，绝大多数 Prompt Token 只跑前 20 层编码器，**Prefill 每 Token 激活直接腰斩到约 8.19B**（不含词表层约 7.53B）。

这张参数账里藏着一个对部署极其友好的巧思：全模型 763B 里，有近 **197B（约 197 GB）是纯查表、零矩阵乘的 Engram 哈希表**，而主干里占绝对体积大头的 384×40 个路由专家直接以 **FP4（`float4_e2m1fn_x2`）** 存储，总计只有约 279 GB。只要在推理时把 197 GB 的 Engram 表卸载到宿主机大页内存（Host RAM），真正必须常驻 GPU / NPU HBM 的主模型裸权重只有约 **288 GB**（加上 Scale 和对齐开销约 330 GB 左右）。这就是为什么一台普通的 8 卡 80GB/96GB 机器（甚至 PCIe 互联的 8×RTX PRO 6000 96GB）就能把 763B 的完整模型稳稳装进显存，还留出充裕空间跑高并发长上下文。

```mermaid
flowchart TD
    ALL["DeepSeek-V4.1-Flash-1214 总参数 762.95B"]
    ALL --> HBM["常驻 GPU / NPU HBM（约 288 GB 裸权重 + Scale）"]
    ALL --> HOST["可整块卸载到宿主机大页内存（位级输出完全不变）"]
    HBM --> M1["40 层路由专家 FP4：543.6B 参数 -> 约 271.8 GB"]
    HBM --> M2["稠密 Attention + 共享专家 FP8 (32x32 UE8M0)：约 7.0 GB"]
    HBM --> M3["3 层 DSpark 草稿 + Embedding / Head / ViT：约 10 GB"]
    HOST --> E1["第 1 层 & 第 14 层 Engram FP8 哈希表<br/>196.6B 参数 -> 约 196.6 GB<br/>O(1) 查表，省下近 200 GB 宝贵 HBM 留给 KV Pool"]
```

另外在 `model.py` 的 `Expert.forward` 里还能看到一个服务于 FP4/FP8 训练与推理稳定性的硬约束：`swiglu_limit = 10.0`。代码里把 SwiGLU 的 `up` 分支双向截断在 `[-10, 10]`，把 `gate` 分支单向上限截断在 `10`，专门用来压住低比特激活值里的极端异常值（Outliers），避免 FP8/FP4 量化崩精度。

## 为什么非对称 CED 架构能让 Prefill 只算一半层

传统大模型（Llama、Qwen、DeepSeek-V3 等）清一色是均质 Decoder-only 结构：40 层也好、64 层也罢，输入端 10 万字 Prompt 和输出端 500 字回复跑的是完全相同的层数、完全相同的激活参数量，每层各自算一份 KV Cache 存进显存。

但到了 Coding Agent 和 Computer Use 场景，输入和输出的比例极度失衡。Agent 经常要反复读入 10 万字代码库、报错栈和屏幕截图，最后只输出几百字思考和一条工具调用。如果给“读 10 万字输入”和“写 500 字推理”花同样贵的计算量和显存，成本根本扛不住。

DeepSeek-V4.1-Flash 的宏架构解法是把 40 层 Transformer 从正中间劈开，做成 **非对称因果编码器-解码器（Causal Encoder-Decoder，简称 CED）**，设计思路与 YOCO 一脉相承，但把编码器内部的压缩与共享推得更彻底。打开 `config.json` 里的 `compress_ratios` 和 `kv_source_layer_ids`，整张 40 层的蓝图写得明明白白：

- `Layer 0 – 1`（前 2 层，`compress_ratio = 0`）只跑 **128-token 滑动窗口注意力（SWA）**，既不存全局 KV，也不跑稀疏索引，专注局部词法与短程特征提取（Layer 1 顺便接入第一张 Engram 表）。
- `Layer 2 – 19`（18 层，`compress_ratio = 2`）与前 2 层合起来组成 **20 层因果编码器（Causal Encoder）**。这 18 层全部采用 2:1 压缩注意力，但并不是每层都自己压缩存一份 KV，只有 **Layer 2、Layer 8、Layer 14** 三个源层运行 `Compressor` 把连续 2 个 Token 融合成 1 个隐向量；Layer 3–7 直接读 Layer 2 的缓存，Layer 9–13 读 Layer 8 的缓存，Layer 15–19 读 Layer 14 的缓存。
- `Layer 20 – 39`（后 20 层，`compress_ratio = 1`）组成 **20 层解码器（Decoder）**。关键一刀切在 **Layer 20**，它是整个后半段 20 层唯一的全局 KV 源层（`kv_source_layer_ids = [2, 8, 14, 20]`），直接对第 19 层编码器的最终隐状态做 1:1 投影（不做 2:1 池化），生成全解码器共享的唯一一份全局 KV Cache；后面的 **Layer 21 – 39 全部只读 Layer 20 的全局 KV，不再生产任何全局 KV**，只各自维护一个极小的 128-token 本地滑动窗口 SWA。

理解了“Layer 20–39 不产出任何全局 KV”这一条物理事实，就能一眼看懂 **SWA 有界重放（SWA Bounded Replay）** 为什么能让 Prefill 算力直接减半。

假设用户送进一条 100,000 Token 的代码仓库 Prompt。在 Prefill 阶段，前 20 层编码器必须老老实实把全部 100,000 Token 跑完，并在 Layer 20 投影出这 100,000 Token 的全局 KV Cache。可一旦 Layer 20 的全局 KV 写好了，进入 Decode 阶段生成第 100,001 个 Token 时，Layer 20–39 真正需要用到什么历史状态？两样东西：第一是 Layer 20 已经写好的全量全局 KV，第二是每层自己的 **128-token 局部滑动窗口**（也就是 Prompt 末尾最后 128 个 Token 的本地 SWA 状态）。

Prompt 前面那 **99,872 个 Token** 在 Layer 20–39 里的本地 SWA 状态，早就被滑出 128 窗口淘汰掉了，对生成下一个字毫无用处。因此推理引擎在 Prefill 阶段根本不需要把 100,000 Token 全部送进 Layer 20–39，而是**只截取最后 128 个 Token 送进后 20 层重放**，填满它们的滑动窗口即可直接吐出首字并切入 Decode。

```mermaid
flowchart TD
    IN["100K 长 Prompt 输入（Prefill 阶段）"] --> ENC["前 20 层 Causal Encoder（Layer 0..19）<br/>全量 100K Token 通过（约 8B 激活/tok）<br/>Layer 2 / 8 / 14 写入 2:1 压缩全局 KV"]
    ENC --> L20KV["Layer 20 Compressor / Indexer<br/>全量 100K Token 投影出唯一 1:1 全局 KV 与 Indexer K"]
    ENC -->|"仅截取末尾最后 128 Token"| DEC["后 20 层 Decoder（Layer 20..39）<br/>SWA 有界重放：只算末尾 128 Token 填满本地滑窗<br/>前 99,872 Token 直接跳过后半段 20 层计算"]
    L20KV -->|"全部 20 层只读共享"| DEC
    DEC --> OUT["吐出首 Token，转入稳态 Decode<br/>Decode 每步 1 Token 走完 40 层（约 16B 激活/tok）"]
```

这套设计同时拿下三笔收益。第一，长输入 Prefill 计算量近乎腰斩：前 20 层算 100K，后 20 层只算 128（占比不到 0.13%），等价把 Prefill 激活参数从 16B 压到 **8B**，长上下文 TTFT 与计算成本直接砍半。第二，SSD / Host 前缀缓存持久化体积压到约 1/8：多轮 Agent 对话把前缀缓存落盘到 Host RAM 或 3FS SSD 时，所有 40 层的 128-token SWA 窗口一字节都不需要持久化，只存 4 个源层的全局 KV；下次前缀命中时，加载全局 KV 后拿末尾 128 个 Token 现场重放一遍，立刻恢复全部 40 层的滑动窗口状态。第三，数值边界同样干净透明：正如 SGLang `DeepSeek-V4_1.mdx` 里特意标明的，SWA 有界重放跳过了前部 Token 在后 20 层的滑窗链式传播，与全量 Prefill **并非逐比特数值等价**；常规在线对话和 Agent 推理默认开启以换取翻倍 Prefill 速度，若需要全量 Prompt logprobs 或做强化学习（RL）Rollout、要求严格对齐训练端 logprobs，只需加上 `--no-enable-decoder-swa-bounded-replay` 即可退回全量 40 层 Prefill。

## CSA2 与 890 字节/Token 的 KV Cache 精确手算

论文标题直接叫 *Pushing the Limits of KV Cache Compression*，给出了一个极其震撼的指标：**全局 HBM KV Cache 压到 890 字节/Token**（约为前代 DeepSeek-V4-Flash 的 1/4，更是 DeepSeek-V3 MLA 68.625 KiB/token 的 **1/79**）。很多文章只转述了“890 字节”这个结论，我们直接照着 `inference/model.py` 第 518–764 行把这 890 字节一分不差地手算出来。

### 第一刀：单隐向量兼任 K 和 V + 输出端逆向 RoPE

看 `Attention.__init__` 和 `Attention.forward`（`model.py` L623–791）：

- `num_attention_heads = 64`，`num_key_value_heads = 1`，`head_dim = 512`，`qk_rope_head_dim = 64`。
- 每层每个位置**只存一根 512 维的共享隐向量**，不再分开存 Key 和 Value，也不给 64 个头各自配独立的 V 投影。64 个 Query 头在 `sparse_attn(q, kv, self.attn_sink, topk_idxs, ...)` 里全部共用这一根 512 维向量同时当 K 和 V。
- 这里有一个非常巧妙的数学细节：为了不把 RoPE 位置编码单独拆一份额外存储，代码直接把旋转位置编码加在了这根 512 维向量的末尾 64 维上（`apply_rotary_emb(kv[..., -64:], freqs_cis)`）。可这根向量同时还要当 V 用，乘完注意力权重得到的输出 `o` 末尾 64 维就会沾上多余的旋转相位。看 `model.py` 第 782 行的解法，一行就彻底化解：
  ```python
  o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
  apply_rotary_emb(o[..., -rd:], freqs_cis, True)  # inverse=True 共轭逆旋转
  ```
  旋转矩阵是正交的，对输出 `o` 的末尾 64 维再乘一次共轭复数逆旋转 `freqs_cis.conj()`，就把绝对位置相位干净抵消掉，同时保留了相对位置信息，让整个 KV Cache 始终只存这一根紧凑的 512 维向量。
- 此外，Attention 内部还内置了每头 1 个可学习的 FP32 标量 **`attn_sink`**（原生吸收多余注意力权重，省去硬占初始 Token 槽位的 hack），输出端用 `wo_a`（8 组块对角低秩 `o_lora_rank = 1024`）接 `wo_b`（`8192 → 5120`），把注意力层权重压得极小。

### 第二刀：2:1 门控压缩器 + 40 层里只有 4 层存全局 KV

翻看 `Compressor`（`model.py` L429–485）：

- 在 `kv_source_layer_ids = [2, 8, 14]` 这 3 个编码器源层，`compress_ratio = 2`。它不是简单把相邻两个 Token 取平均，而是配了一路额外的 FP32 门控投影 `wgate`，每攒满 2 个 Token 就做一次 `softmax` 加权池化，把 2 个 Token 融成 1 个 512 维隐向量（Decode 阶段用 `kv_state / score_state` 缓存未满一组的半成品，每 2 步产出一个压缩槽位）。
- 在第 4 个源层 `Layer 20`，`compress_ratio = 1`，直接做 `RMSNorm(wkv(x))` 1:1 输出。
- 算一笔全模型隐向量总账：40 层模型加在一起，每进来 1 个原始 Token，在整个 HBM 里只产生：

\[
\underbrace{0.5}_{\text{Layer 2}} + \underbrace{0.5}_{\text{Layer 8}} + \underbrace{0.5}_{\text{Layer 14}} + \underbrace{1.0}_{\text{Layer 20}} = \mathbf{2.5\text{ 个压缩隐向量 / Token}}
\]

### 第三刀：主 KV 与 Indexer K 全链路 FP4 量化，凑出精确的 890 字节

看 `model.py` 第 760–762 行和第 546 行的原版注释与代码。主全局 KV Cache（每隐向量 `head_dim = 512`）采用 **FP4 E2M1** 量化，每 **16** 个通道共享 1 个 **FP8 E4M3** 缩放因子（`fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)`），单个隐向量占 `512 × 0.5 = 256` 字节数据加 `(512 / 16) × 1 = 32` 字节 Scale，合计 **288 字节**，乘以全模型 2.5 个隐向量/Token 等于 **720 字节/Token**。

另一边是 Indexer K Cache，同样只有 `Layer 2, 8, 14, 20` 这 4 个源层产出（每隐向量 `index_head_dim = 128`），采用 **FP4 E2M1** 量化、每 **32** 个通道共享 1 个 **UE8M0** 缩放因子，单个隐向量占 `128 × 0.5 = 64` 字节数据加 `(128 / 32) × 1 = 4` 字节 Scale，合计 **68 字节**，乘以 2.5 个隐向量/Token 等于 **170 字节/Token**。

两项相加：

\[
720\text{ 字节（主 FP4 KV）} + 170\text{ 字节（Indexer FP4 K）} = \mathbf{890\text{ 字节 / Token}}
\]

分毫不差，精确到个位字节。把这个数字放到历史坐标系里对照，压迫感立刻出来：

| 模型 / 注意力架构 | 单 Token 全局 KV 体积 | 128K 上下文（单请求） | 1M 上下文（单请求） | 相对 V4.1-Flash 倍数 |
| --- | ---: | ---: | ---: | ---: |
| 标准 70B MHA（BF16） | 2,621,440 B（2.5 MiB） | 320 GiB | 2,560 GiB（2.5 TiB） | **2,945×** |
| 70B GQA 8 组（BF16） | 327,680 B（320 KiB） | 40 GiB | 320 GiB | **368×** |
| DeepSeek-V3 MLA（BF16） | 70,272 B（68.625 KiB） | 8.58 GiB | 68.63 GiB | **79×** |
| DeepSeek-V4-Flash（约 4× 基线） | 约 3,560 B | 约 445 MiB | 约 3.48 GiB | **约 4×** |
| **DeepSeek-V4.1-Flash（CSA2 + FP4）** | **890 B** | **111.25 MiB** | **890 MiB（约 0.93 GB）** | **1×** |

一条完整的 **100 万 Token** 对话，全局 KV Cache 只占 **890 MiB**，连 1 GB 显存都用不满。哪怕在单机 8 卡上把 200 GB 显存留给 KV Pool，理论上也能同时兜住两百多条满载 1M 上下文的在途请求。

### 第四刀：两级分层稀疏索引器（Hierarchical Sparse Indexer）锁死深层扫描成本

在旧版稀疏注意力里，即便最终 Attention 只挑 Top-512，如果每一层都要拿 Indexer 去把 1M 长度的历史 Key 扫一遍，深层索引的计算量和带宽依然会随上下文长度 \(L\) 线性爆炸。

V4.1-Flash 在 CSA2 里把 40 层的 Attention 拆成三种静态角色：**Full（全量建索引 + 产 KV）**、**Reindex（复用 KV 和 Indexer K，只用自己的 Query 重打分选新 Top-512）** 和 **Reuse（连 Top-512 索引都直接复用上一组的）**。看 `config.json` 里的两组列表：

- `kv_source_layer_ids = [2, 8, 14, 20]`（全网仅 **4 层** 产全局 KV 与 Indexer K）
- `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`（全网 **8 层** 跑索引器，每 4 层刷新一次检索决策）
- `candidate_source_layer_id = 20`，`candidate_topk_blocks = 2048`，`candidate_block_size = 8`

这就是 **两级分层稀疏索引器** 的精妙所在：在 Decoder 入口的 **Layer 20**，索引器先对全量历史做一次完整 FP4 打分（32 个头、128 维、`ReLU` 激活后按 `weights_proj` 加权求和），一方面直接挑出 Top-512 给 Layer 20–23 用，另一方面调用 `select_candidate_blocks` 按每 **8 个位置为 1 块** 取块内最高分，筛出 **Top-2048 个候选块（最多 16,384 个位置）**，并特意把包含最新位置的未满尾块分数钉死为 `+\infty` 防止最新上下文被误杀。

走到 **Layer 24、28、32、36** 这 4 个 Reindex 层时，它们既不生成新 KV 也不生成新 Indexer K，而是拿自己的 Query 去重打分 Layer 20 的 Indexer K，并且**只在这 16,384 个候选位置里打分**（`index_score.masked_fill(~shared_attn.candidates, -inf)`）。不管上下文是 128K 还是 1M，整个 Decoder 后半段所有重索引层的计算量和访存量全部锁死在常数上限 `16,384` 上，彻底消除了深层检索随长度膨胀的瓶颈。

```mermaid
flowchart TD
    subgraph ENC_CSA["编码器 CSA2（Layer 2..19，压缩比 2:1）"]
        E2["Layer 2 (Full)<br/>产压缩 KV + Indexer K + Top-512"] --> E3["Layer 3..7 (Reuse)<br/>复用 Layer 2 KV 与 Top-512"]
        E8["Layer 8 (Full)<br/>产压缩 KV + Indexer K + Top-512"] --> E9["Layer 9..13 (Reuse)<br/>复用 Layer 8 KV 与 Top-512"]
        E14["Layer 14 (Full)<br/>产压缩 KV + Indexer K + Top-512"] --> E15["Layer 15..19 (Reuse)<br/>复用 Layer 14 KV 与 Top-512"]
    end
    subgraph DEC_CSA["解码器分层索引 CSA2（Layer 20..39，压缩比 1:1）"]
        D20["Layer 20 (Full + Level-1 候选源)<br/>产全局 KV + Indexer K<br/>筛出 Top-2048 块 x 8 = 16,384 候选池<br/>同时选 Top-512 供 Layer 20..23"]
        D20 -->|"只读共享 KV + 仅在 16,384 候选池内精排"| D24["Layer 24 (Reindex) -> 供 Layer 24..27"]
        D20 -->|"O(1) 常数成本，与 1M 长度无关"| D28["Layer 28 (Reindex) -> 供 Layer 28..31"]
        D20 --> D32["Layer 32 (Reindex) -> 供 Layer 32..35"]
        D20 --> D36["Layer 36 (Reindex) -> 供 Layer 36..39"]
    end
    ENC_CSA --> DEC_CSA
```

还有一处极其省事的工程细节：消费层寻址源层的压缩缓存时，不需要维护任何额外映射表，直接按 `loc // ratio` 整数除法寻址，压缩态与前缀树的生老病死天然对齐。

## mHC 四路残差、Engram 196B 查表与多模态路由

除了 CED 和 CSA2 这两根长上下文顶梁柱，V4.1-Flash 还把 DeepSeek 过去一年打磨成熟的三项微观组件（**mHC 流形约束超连接**、**Engram 条件查表记忆**和**原生视觉多模态路由**）拧进了同一个 Block 里。从 `model.py` 里能直接读到它们之间非常克制的软硬协同细节。

### mHC 的“错拍一步 `pre_mix`”流水线

传统 Transformer 只有 1 条宽为 5120 的残差流。V4.1-Flash 设了 `hc_mult = 4`、`hc_sinkhorn_iters = 20`，把主干扩成 **4 条并行残差流**（张量形状 `[B, S, 4, 5120]`），每次过完 Attention 或 MoE，都用一个由 20 步 Sinkhorn-Knopp 迭代约束成的 **4×4 双随机矩阵 `comb`** 把四条流安全混合，既拓宽了信息高速公路，又靠行和、列和严格等于 1 守住深层信号不爆炸。

如果按朴素顺序写代码，每层进 Attention 前得先做一遍 `hc_mixes`（投影 + 20 步 Sinkhorn）才能算出折叠系数 `pre_mix`，这会把一串小算子直接插在主 GEMM 的关键路径上。看 `Block.forward`（`model.py` L970–996）的破解手法：进入当前层 Attention 时，用来把 4 路流压成 1 路输入的 `pre_mix` 直接取用**上一层 FFN 提前算好的 `ffn_pre`**；而当前层 `hc_attn_fn` 算出的 `(attn_pre, attn_post, attn_comb)` 里，`attn_post` 和 `attn_comb` 等 Attention 算完做残差更新时才用，`attn_pre` 则留给**紧接着的 FFN** 用来做输入折叠。

这一拍错位让 `hc_mixes` 的统计量和 20 步 Sinkhorn 计算彻底脱离当前子层的输入依赖，推理引擎（SGLang `deepseek_v4_boundary.py` / DeepInfer）可以直接把它甩到一条独立副流（`stats_stream`）上，和主路径的 Attention / MoE 大矩阵乘完全并发掩盖掉。

### Engram 196B 查表与多模态隔离

Engram 挂在 **Layer 1** 和 **Layer 14** 两个编码器层进入 `Block` 之前，把高频静态知识（固定短语、专有名词、语法惯用法）从 MoE 专家的矩阵乘法里剥离出来，变成一次 \(O(1)\) 复杂度的哈希查表。整个查表路径分四步走完：先通过确定性映射表把 129,280 的原始词表压缩归并到 `engram_compressed_vocab_size = 99,092`，把大小写和前导空格变体（如 `" The"`、`"the"`、`"THE"`）归一到同一规范 ID，避免同一个词拆出多份重复记忆行；接着取 `2-gram`、`3-gram`、`4-gram`（`engram_max_ngram_size = 4`），每种 N-gram 配 8 个独立素数哈希头（`engram_n_heads = 8`），每个 Token 一共查 `(4 - 1) × 8 = 24` 行 256 维 FP8 嵌入向量；随后把查出来的 24 行拼成 6144 维，经 `wkv` 投射成 4 个对应 mHC 各流的 Key 和 1 个共享 Value，每条残差流各自计算与 Key 的归一化点积，过一次带符号平方根（`copysign(sqrt(|dot|), dot)`）再过 `sigmoid` 得到门控值按需注入残差流；最后对图像 Token 做严格隔离（`Transformer.forward` L1254：`engram_mask = ~image_mask`），图像区间内的 Token 既不参与 N-gram 哈希拼接，门控也会直接置零放行，绝不污染文本语义记忆。

### 原生多模态 ViT 与 MoE 双偏置路由

V4.1-Flash 的视觉编码器（`deepseek_v41_vision`）是一个 32 层、1024 维、16 头的 ViT，以 `14×14` 切 Patch，经过 `downsample_ratio = 3`（3×3 = 9 个视觉 Patch 压缩成 1 个视觉 Token，单图上限 `max_image_tokens = 1024`）后，直接用可学习的 `image_start`、`image_end`、`image_newline` 分隔向量嵌入到文本流里。

走到 MoE 门控 `Gate.forward`（`model.py` L811–829）时，还能看到两处与 V3 不同的精细改动。一是打分函数换成 `sqrtsoftplus`，路由分数用 \(\sqrt{\mathrm{softplus}(x)}\) 计算，选出 Top-6 路由专家后归一化再乘 `routed_scaling_factor = 1.5`；二是文本与图像分设两套无辅助损失均衡偏置（`noaux_tc_for_vl`），`Gate` 里同时存着文本用的 `bias` 和图像区间专用的 `bias_vl`，路由选择时按 `image_mask` 自动切换，既防止图像 Token 挤垮文本专家的负载均衡，又守住“偏置只管选专家、不参与最终加权”的原则。

```mermaid
flowchart TD
    IN["4 路 mHC 残差流 x [B, S, 4, 5120]<br/>沿用上一子层算好的 pre_mix"]
    IN -->|"仅 Layer 1 & Layer 14<br/>图像 Token 经 engram_mask 屏蔽"| ENG["Engram 查表门控<br/>99K 归一词表 -> 24 路 N-gram FP8 查表<br/>4 流独立门控注入残差"]
    ENG --> SPLIT1["并发两条流"]
    SPLIT1 -->|"主计算流"| ATTN["hc_pre (用旧 pre_mix) -> RMSNorm<br/>CSA2 Attention (SWA 128 + 稀疏 Top-512)<br/>逆向 RoPE + 分组低秩 wo_a / wo_b"]
    SPLIT1 -->|"独立副流并发掩盖"| MHC1["hc_attn_fn + 20 步 Sinkhorn<br/>算出 attn_post / attn_comb<br/>以及下一子层用的 attn_pre"]
    ATTN --> POST1["hc_post：4x4 双随机矩阵混合更新残差"]
    MHC1 --> POST1
    POST1 --> SPLIT2["并发两条流"]
    SPLIT2 -->|"主计算流"| MOE["hc_pre (用 attn_pre) -> RMSNorm<br/>MoE 路由：sqrtsoftplus + 文本 bias / 图像 bias_vl<br/>Top-6 FP4 路由专家 + 1 共享专家 (SwiGLU 限幅 10)"]
    SPLIT2 -->|"独立副流并发掩盖"| MHC2["hc_ffn_fn + 20 步 Sinkhorn<br/>算出 ffn_post / ffn_comb<br/>以及下一层用的 ffn_pre"]
    MOE --> POST2["hc_post 更新残差 -> 送入下一层"]
    MHC2 --> POST2
```

## 原生 DSpark 块级投机解码与生产部署启示

在 `config.json` 最底部，还打包了一套随权重出厂的投机解码器 **DSpark**（权重命名空间沿用 `mtp.*`，共 3 层 `Layer 40–42`）。SGLang 文档里写得很直接：DeepSeek-V4.1-Flash 没有传统 EAGLE 或单步 MTP 路径，原生唯一支持的投机算法就是 DSpark（启动参数 `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`）。

从 `DSparkBlock` 和 `DSparkAttention`（`model.py` L1034–1160）能一眼看清它比传统串行多步草稿省在哪里。首先它聚合主模型 **Layer 37、38、39** 三层 Attention 之前的输入隐状态（4 路 mHC 求平均后拼接成 `3 × 5120` 维），经 `main_proj` 压回 5120 维作为上下文锚点，送进 3 层极轻量的 `DSparkBlock`（每层路由专家缩减到 **128 个、只激活 Top-3**，注意力层走纯 128-token 滑动窗口 `compress_ratio = 0`，不碰全局稀疏索引）。其次它采用**块级并行起草（Block Drafting）**：把当前边界词和 4 个噪声占位符拼成长为 5 的块 `[input_id, noise, noise, noise, noise]`（`dspark_noise_token_id = 128799`），**只跑 1 次 3 层前向**就并行算出 5 个位置的隐状态和基础 Logits，把草稿串行启动开销砍到 1/5。最后为解决并行生成的 5 个词彼此不可见的问题，末尾接了一个秩仅 `256` 的极轻量 `DSparkMarkovHead`，做 5 步纯词元级串联，给第 `i` 个位置的 Logits 叠加前一个采样词的转移偏置，顺手把隐状态和 Markov 嵌入一起喂给 `DSparkConfidenceHead` 产出置信度分数，供生产引擎（如 DeepInfer）做自适应验证宽度截断。

```mermaid
flowchart LR
    MAIN["主模型抽取 Layer 37 / 38 / 39<br/>Attention 输入隐状态 (3 x 5120)"] --> PROJ["main_proj + RMSNorm<br/>压成上下文锚点 main_x"]
    IN["构造长为 5 的草稿块<br/>[当前边界词, noise, noise, noise, noise]"] --> BLK["3 层 DSparkBlock 并行 1 次前向<br/>纯 128 滑窗 SWA + 128 专家 Top-3"]
    PROJ --> BLK
    BLK --> LOG["ParallelHead 输出 5 位置基础 Logits"]
    LOG --> MK["DSparkMarkovHead (rank=256)<br/>逐位叠加前词转移偏置并采出 5 个草稿词"]
    MK --> CONF["DSparkConfidenceHead<br/>输出置信度供自适应 Verify 截断"]
```

把整套架构和 `1214` 版本的改动落回真实部署，四条经验可以直接照着用：

1. 老 V4.1-Flash / `1017` 集群原地换 `1214` 权重零结构改动，但 Parser 必须对号入座。SGLang 侧要启用 `--reasoning-parser auto`（解析为 `deepseek-v41`）和 `--tool-call-parser auto`（解析为 `deepseekv41`，专门匹配带空格的 DSML 工具标签，老的 V4 解析器解不出来）；思考模式默认关闭，通过 `reasoning_effort`（`low=50 / high=75 / max=100`）按请求开启。
2. 中小集群优先把 197 GB Engram 卸载到宿主机大页内存。在 SGLang 里传 `--engram-config '{"placement": "cpu"}'`，能以**位级完全一致**的输出腾出近 200 GB GPU/NPU HBM 给 KV Cache 和 Graph 池；多卡 NVLink / HCCS 充裕且不缺显存时，再用 `'{"lookup": "peer_read"}'` 把 Engram 留在显存里点对点直读，省掉每层 Engram 的集合通信。
3. 别随手覆盖算子后端。V4.1-Flash 的 32×32 UE8M0 FP8 稠密层与 FP4 路由专家对 Kernel 选型很敏感，一旦误配落回 Triton 通用回退核，小批量 Decode 速度会掉成预期值的一个零头。NVIDIA GB300 / B200 保持自动解析（`dsv4 / flashinfer_mxfp4 / flashinfer_cutedsl`），RTX PRO 6000（SM120）在 SGLang 实测中需固定 `--fp8-gemm-backend flashinfer_cutlass`（可比默认高出 17%–44%），AMD MI355X 固定 `aiter`，昇腾 950DT 则走 DeepInfer 或 SGLang Ascend 专属路径。
4. 按并发水位定 DSpark，按业务需求定有界重放。DSpark 单步有固定开销且不随块大小线性缩小，低中并发交互式 Coding / CUA Agent 打开它能显著压低 TPOT；大并发批处理吞吐场景算力已经吃满，关掉 DSpark 总吞吐更高。常规在线推理保持 SWA 有界重放开启吃满 8B Prefill 红利，做 RL Rollout 或需要严格对齐训练 Prompt logprobs 时显式关闭即可。

```mermaid
flowchart TD
    START["部署 DeepSeek-V4.1-Flash-1214"] --> Q1{"单机 HBM 是否吃紧？（如 8x80G / 8x96G）"}
    Q1 -->|"是"| A1["Engram 放宿主机大页内存<br/>placement=cpu 腾出约 200 GB HBM"]
    Q1 -->|"否（超大显存/多机）"| A2["Engram 留显存并启用 peer_read 免通信"]
    A1 --> Q2{"核心诉求是交互低延迟还是高并发吞吐？"}
    A2 --> Q2
    Q2 -->|"交互 Coding / CUA（低中并发）"| B1["开启原生 DSpark (block_size=5)<br/>配合并行工具调用压低端到端墙钟"]
    Q2 -->|"大并发高吞吐批处理"| B2["关闭 DSpark 省去固定验证成本"]
    B1 --> Q3{"是否要求 Prompt logprobs 与训练严格逐位对齐？"}
    B2 --> Q3
    Q3 -->|"否（常规在线推理与 Agent）"| C1["保持 SWA 有界重放开启<br/>Prefill 仅激活约 8B"]
    Q3 -->|"是（RL Rollout / 精确打分）"| C2["显式关闭有界重放，走全量 40 层 Prefill"]
```

## 延伸阅读

想把 `DeepSeek-V4.1-Flash-1214` 里的每一块架构继续下钻到生产源码、TileLang 算子和昇腾 950DT / 910C 实测调优，可以顺着站内这几篇专题接着读：

- 先补齐底层组件直觉：[什么是 mHC（多流超连接）与 Engram（条件查表记忆）？新一代模型架构为什么不只是加宽 MoE](mhc-and-engram-architecture-primer.md) 和 [稀疏注意力与长上下文新范式入门：NSA、DSA、Lightning Indexer 与 YOCO 怎么打破 128K 带宽墙](sparse-attention-nsa-dsa-yoco-primer.md)。
- 深入 SWA 128/140-token 有界重放与 `StateBlock` 落盘源码：[Prefill 计算量减半的底层实现：DeepInfer YOCO SWA 有界重放（140-token Compact）与 StateBlock 落盘布局](../performance/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis.md)。
- 深入 mHC 惰性合并、`mega_mhc` 五合一融合与 Engram 卸载源码：[mHC（流形约束超连接）与 Engram 在推理侧怎么落地：惰性合并、mega_mhc 融合与 Host 卸载](../performance/deepinfer-mhc-and-engram-inference-source-analysis.md)。
- 深入 DSpark / DFlash 块级草稿、Markov 头、Confidence 自适应验证与静态图编排：[DFlash 块级并行草稿与变长 MTP：DeepInfer 如何把投机解码塞进 ZOS 与静态图](../performance/deepinfer-dflash-and-varlen-mtp-source-analysis.md)。
- 看生产集群实机部署与 128K 热前缀八卡破 30,000 tok/s 调优记录：[DeepSeek-V4.1-Flash 线上部署 Q&A 拆解：E/P/D 架构、3FS 缓存与集群调度](../performance/deepseek-production-inference-deployment-qa-explained.md) 和 [DeepSeek-V4.1-Flash 128K 解码调优实录（八卡全程突破 30,000 tok/s）](../performance/deepseek-v41-flash-128k-hot-decode-tuning.md)。

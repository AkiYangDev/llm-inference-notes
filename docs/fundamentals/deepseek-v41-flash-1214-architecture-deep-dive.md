# 读懂 DeepSeek-V4.1-Flash-1214：能力处在什么梯队、比 1017 改了什么、底层架构怎么省显存

12 月 14 日，DeepSeek 放出了 `DeepSeek-V4.1-Flash-1214` 的 MIT 开源权重，官方 API 继续挂在 `deepseek-flash` 名下，价格没涨。

这批权重刚传上 Hugging Face，我把它的 `config.json`、`tokenizer.json` 和 `inference/model.py` 跟两个月前的 `1017` 版本做了一次逐文件比对，发现网络骨架一行都没变：还是 40 层主干、763B 总参数、3 层 DSpark 投机草稿，连 48 个权重分片的数量都完全一致。真正改动的，除了重新训练的权重本身，还有 `chat_template.jinja` 和 `encoding/encoding.py` 里几处面向工具回传图片、视觉坐标定位与防注入的协议升级。

同一套骨架，两个月里把 `Terminal-Bench 4.1` 从 `39.2` 拉到 `61.1`，把盲找代码 Bug 的 `SWE-sweep` 从 `4.9` 做到全场最高的 `13.1`。下面按三个最实际的问题把这篇文章拆开讲：先看 `1214` 比 `1017` 到底变了什么、没变什么；再把它的分数放到 2026 年底的榜单里，和 `GPT-6.3 Astra`、`Claude Opus 5.5`、`Kimi K3.1 Pro`、`MiniMax M4` 对照着看真实水平；最后顺着官方 `config.json` 和 `model.py`，把这套 763B 架构为什么读长输入只算一半层、100 万上下文全局 KV 只有 890 字节的底层设计手算清楚。

<details markdown="1">
<summary>源码基线与数据来源说明</summary>

本文全部维度、层号、量化粒度、模块计算流程与 `1017` 差异核对自官方开源仓库 `deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f477ea07125394e8be834696f6f9b13cfe` 与 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 的 `config.json`、`README.md`、`chat_template.jinja`、`encoding/encoding.py` 及 `inference/model.py`，架构论文参考 `arXiv:2609.19969`（*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*），`GPT-6.3 Astra` 横向数据核对自 OpenAI 2026 年 12 月 11 日官方发布评测表（两表在 `Claude Opus 5.5` 的 `Terminal-Bench-Science 0.1` 得分均为 `63.3`），推理侧部署细节核对 SGLang 的 `DeepSeek-V4_1.mdx` 及 `deepseek_v41.py` / `deepseek_v4_replay_tail.py` / `deepseek_v4_boundary.py`。

</details>

```mermaid
flowchart LR
    IMG["输入图像<br/>32 层 ViT (0.41B)<br/>14x14 Patch + 3x3 下采样"] --> EMB["词表 Embedding (129,280)<br/>展开为 4 路 mHC 残差流"]
    TXT["输入文本 Token"] --> EMB
    EMB --> ENC["前 20 层编码器 (Layer 0..19)<br/>第 1/14 层挂载 Engram 查表 (196.9B)<br/>仅 Layer 2 / 8 / 14 产出 2:1 压缩 KV"]
    ENC --> L20["Layer 20 全局枢纽<br/>产出唯一 1:1 解码器全局 KV<br/>同步做 Level-1 候选块粗筛 (2048 块)"]
    L20 --> DEC["后 20 层解码器 (Layer 20..39)<br/>20 层共享 Layer 20 全局 KV<br/>Layer 24/28/32/36 仅在候选池内精排"]
    DEC --> HEAD["LM Head 输出主预测<br/>全局 KV 仅 890 字节/Token"]
    DEC -->|"提取 Layer 37/38/39 输入隐状态"| DSP["原生 DSpark 草稿 (Layer 40..42, 14.1B)<br/>一次并行猜 5 词 + Markov 修正 + 置信度打分"]
```

## 和 1017 版本相比，哪些没变，哪些变了

如果团队手里已经跑着 `DeepSeek-V4.1-Flash-1017`（10 月底到 11 月初更新的那一版），升级 `1214` 前最该先核对的不是宣传文案，而是仓库里到底哪些文件动了、哪些没动。把两个 Hugging Face 仓库拉下来逐个文件做字节级比对，结果非常干净：

| 对比维度 | DeepSeek-V4.1-Flash-1017 | DeepSeek-V4.1-Flash-1214 | 对线上部署的实际影响 |
| --- | --- | --- | --- |
| 模型结构与量化（`config.json` / `model.py`） | 3,311 B / 61,665 B | **逐字节完全一致**（48 个分片不变） | SGLang / vLLM / DeepInfer 算子与图配置直接复用，零代码改造 |
| 分词器与词表（`tokenizer.json` / `tokenizer_config.json`） | 5,530,707 B / 777 B | **逐字节完全一致**（129,280 词表） | Token ID 映射与前缀缓存切分规则不变 |
| 聊天模板（`chat_template.jinja`） | 16,614 B（`tool` 角色只拼纯文本） | **16,969 B**（保留工具返回的多模态块，拦截文本伪造图片占位符） | 工具调用可以直接返回屏幕截图，支撑 CUA 截图交互 |
| 提示词编码器（`encoding/encoding.py`） | 37,882 B | **43,746 B**（新增 `_Prompt` 特殊标记边界隔离与 8 个视觉坐标标记） | 防止用户输入里的伪造控制符注入；多轮可回传框/点坐标 |
| 训练更新与后训练重点 | 偏向压短单轮输出长度、常规代码与视觉基准 | 权重全量更新，主攻并行工具调用、长程 CUA 与复杂科研/数学（官方同期披露系列由英伟达与昇腾 950DT 联合训练） | 同等输出字数下大幅缩短端到端墙钟时间，Agent 基准整体跳档 |
| API 入口与定价 | `deepseek-flash`（错峰 0.15 / 0.003 / 0.60 美元） | **同名同价无缝切换** | 接入方无需改模型名和预算口径 |

```mermaid
flowchart TD
    subgraph SAME["没变的部分（推理引擎原地兼容）"]
        S1["40 层 CED + CSA2 架构与 890 B/tok KV 布局"]
        S2["FP8 稠密 + FP4 路由专家 + 196.9B Engram + 3 层 DSpark"]
        S3["129,280 词表、48 个权重分片与 deepseek-flash 同价位"]
    end
    subgraph DIFF["真正改动的四个方面（能力跳档的来源）"]
        D1["权重迭代：全量重训强化长程 Agent 与科研数学（系列由英伟达与昇腾 950DT 联合训练）"]
        D2["交互范式：强化并行工具调用，输出字数持平但等待轮次大降"]
        D3["模板与协议：tool 消息保留图片块 + _Prompt 控制符隔离 + 8 个视觉坐标标记"]
        D4["配套工程库：同步发布 Rust + Python 协议库 deepseek-recipe"]
    end
    SAME --> UP["老 1017 集群可直接换权重起服<br/>用到 CUA 截图工具回传时需同步更新模板或 deepseek-recipe"]
    DIFF --> UP
```

### 同样在压任务耗时，1017 和 1214 走的是两条路

看两版 `README.md` 的表述差异很有意思。`1017` 当时优化端到端成本的手法偏传统：尽量把废话删掉、把单轮输出长度压短，从而跑得更快、花钱更少。

`1214` 换了打法。在总输出 Token 数和 `1017` 差不多一样多的前提下，它把重心放在了**并行工具调用（Parallel Tool Calling）**。写过 Coding Agent 的工程师都有体会，一个复杂排障任务拖慢进度的往往不是模型吐字慢，而是“想两句 → 调一次 `grep` → 等容器返回 → 重做 Prefill → 再调一次 `read_file` → 再等返回”的串行来回。`1214` 把原本拆成三四轮的读文件、查日志、跑单测并进同一轮下发，显著砍掉了工具等待和反复回灌的轮次，在 `DeepSWE v1.1` 和 `Terminal-Bench 4.1` 上把“分数-墙钟时间”前沿整体往左上角推了一大步。

```mermaid
flowchart LR
    subgraph OLD["1017 串行工具调用：输出字数接近，但来回等待轮次多"]
        direction LR
        A1["思考 + 调工具 A"] --> W1["等 A 返回<br/>重排 Prefill"] --> A2["思考 + 调工具 B"] --> W2["等 B 返回<br/>重排 Prefill"] --> A3["思考 + 调工具 C"] --> W3["等 C 返回"] --> A4["产出修改"]
    end
    subgraph NEW["1214 并行工具调用：同轮合并下发，显著压缩墙钟时间"]
        direction LR
        B1["思考 + 同轮并发下发<br/>工具 A / 工具 B / 工具 C"] --> WB["并发等待全部返回<br/>只需 1 次回灌 Prefill"] --> B2["直接产出修改"]
    end
```

### 藏在模板 diff 里的 CUA 协议升级

如果只看发布通稿，很容易忽略 `chat_template.jinja` 和 `encoding/encoding.py` 的改动，其实这两处代码改动正好解释了为什么 `1214` 的桌面操作能力能冲上 `OSWorld V2.1` 83.3 分：

在 `1017` 的 `chat_template.jinja` 里，第 99 行把 `role == "tool"` 的多模态内容块用 `joined_text(content)` 拍平了，工具返回的图片块会被直接丢掉或压成文字；`1214` 改成了原样保留 `content` 列表，工具调用（比如“截一张当前屏幕图”）现在可以直接把图像块喂回给模型。同时模板新增了一道校验：一旦普通文本块里混入了原始图片占位符，直接抛异常拒收，堵死了靠文本伪造视觉槽位的注入漏洞。

`encoding/encoding.py` 的 5.8 KB 增量同样很务实。它新写了 `_Prompt(str)` 子类用 `special_spans` 记录每一个模板控制符的真实字节区间，把模板控制符和用户/工具正文严格隔离；还显式声明了 `<｜box｜>`、`<｜/box｜>`、`<｜point｜>`、`<｜/point｜>`、`<｜polygon｜>`、`<｜/polygon｜>`、`<｜ref｜>`、`<｜/ref｜>` 八个视觉坐标定位标记，允许模型在多轮交互里持续输出并回传屏幕上的点击点位和边框坐标。仓库同时明确：`chat_template.jinja` 仅供参考，生产环境建议直接使用官方开源的 Rust 协议库 `deepseek-recipe`（带 Python 绑定），统一处理 Messages / Chat Completions / Responses API 的编解码与流式解析。

### 联合训练口径与跨版本跳分

官方同期披露，`DeepSeek-V4.1-Flash` 系列由**英伟达与华为昇腾 950DT 算力联合训练**并迭代更新至 `1214`（通稿未拆分预训练与后训练各自对应的硬件比例）。从 `1017` 到 `1214`，五项核心评测没有一项原地踏步：`Terminal-Bench 4.1` 涨了 **21.9 分**（39.2 → 61.1），`Terminal-Bench Science 0.1` 涨了 **35.2 分**（11.3 → 46.5，翻了四倍多），`SWE-sweep` 涨了 **8.2 分**（4.9 → 13.1），`OSWorld V2.1` 涨了 **8.4 分**（74.9 → 83.3），`THU-ResearchMath` 涨了 **23.0 分**（42.7 → 65.7）。

如果你的集群原本就在跑 `1017`，升级动作非常轻：直接替换权重目录即可兼容原有 SGLang / vLLM / DeepInfer 启动命令；只有业务里用到了工具返回截图、视觉定位标记或自定义模板渲染时，才需要同步更新 `chat_template.jinja` 或切到 `deepseek-recipe`。

## 放到 2026 年底的榜单里，1214 到底处在什么水平

看完和 `1017` 的纵向变化，再把它放回 2026 年 12 月的整个大模型坐标系里做横向定位。先直接看完整成绩单（前六列来自 DeepSeek 模型卡，最右列 `GPT-6.3 Astra*` 来自 OpenAI 12 月 11 日官方发布评测表）：

| 评测基准 | DS-V4.1-Flash-1214 | DS-V4.1-Flash-1017 | MiniMax M4 | Kimi K3.1 Pro | GPT-6.2 Sol | Claude Opus 5.5 | GPT-6.3 Astra* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Terminal-Bench 4.1 | **61.1** | 39.2 | 56.6 | 68.2 | 61.5 | 66.4 | **67.3** |
| Terminal-Bench Science 0.1 | **46.5** | 11.3 | 42.9 | 38.1 | 67.1 | 63.3 | **78.9** |
| SWE-sweep | **13.1** | 4.9 | 3.9 | 2.9 | 11.6 | 10.1 | 未公开 |
| OSWorld V2.1 | **83.3** | 74.9 | 80.0 | 79.6 | 75.5 | **87.2** | 未公开 |
| THU-ResearchMath | **65.7** | 42.7 | 44.3 | 53.9 | **86.2** | 81.3 | 未公开 |

口径先交代清楚：DeepSeek 榜单里的代码智能体统一跑在 Claude Code 框架下；OpenAI 12 月 11 日发布的 `GPT-6.3 Astra` 表格跑在中等思考强度（medium effort，高思考强度或 Codex 专配框架在 `Terminal-Bench 4.1` 上可达 68.2 左右）。两张表在 `Claude Opus 5.5` 的 `Terminal-Bench Science 0.1` 上都是精确的 `63.3`，在 `Terminal-Bench 4.1` 上为 `65.8` 对 `66.4`，主趋势完全可比，但不同智能体框架（Claude Code 与 Codex / Harbor）之间通常存在 1–3 分的宿主浮动，看一两分以内的贴身差距不必过度放大。`GPT-6.3 Astra` 官方发布材料没有单独给出新版 `OSWorld V2.1` 和 `SWE-sweep` 的同口径分，`THU-ResearchMath` 又是清华私有集，表里如实标为未公开。

### 五项基准分别考什么

不了解题型，很难看懂为什么 `SWE-sweep` 全场第一只有 `13.1`，而 `OSWorld V2.1` 动辄八十多分：

| 评测基准 | 考什么任务 | 分数落在当前区间的原因 |
| --- | --- | --- |
| Terminal-Bench 4.1 | 跨软件工程、运维、安全与科研的容器隔离命令行长程任务 | v4.1 重点封堵了 Agent 篡改判题脚本的 Reward Hacking，全靠真刀真枪的 Shell 排障能力 |
| Terminal-Bench Science 0.1 | 在终端环境里跑跨学科科研计算、实验复现与技术验证 | 同时考验深层学科知识密度与长链条科学推理，最容易暴露小激活模型和超大旗舰的代差 |
| SWE-sweep | Meta 与 SWE-bench 原班作者提出，**不给任何 Issue 描述或报错线索**，把 Agent 扔进真实大仓库自主找 Bug 并修复 | 完全没有任务提示，靠自主代码审计发现真缺陷，目前全球所有模型都还在个位数到十出头 |
| OSWorld V2.1 | XLANG Lab 2026 年 9 月发布的 108 道真实桌面操作题（人类中位耗时约 1.6 小时，动辄数百步交互） | 榜单采用检查点部分得分（Partial Credit）口径，因此头部集中在 75–87 分，重度考验视觉定位与长程状态保持 |
| THU-ResearchMath | 清华大学求真书院 65 道本科高年级到研究生研究级数学私有题 | 未公开防污染，直接量纯粹的前沿数学推理天花板 |

### 对照六款主流模型的体量与价格

单看分数不看体重和账单，容易得出失真的结论。把 `1214` 和榜上五款参照模型的参数规模、激活参数和官方 API 单价摆到同一张表里，站位立刻清晰：

| 模型（发布时间） | 开源 / 定位 | 总参数 / 每 Token 激活 | 上下文窗口 | 官方 API 标准价（输入 / 缓存命中 / 输出，美元每百万 Token） |
| --- | --- | --- | ---: | --- |
| **DeepSeek-V4.1-Flash-1214**（2026.12.14） | MIT 开源 / 极速 Flash | **763B / Prefill 8B + Decode 16B** | 1M | 错峰 **0.15 / 0.003 / 0.60**；高峰 **0.30 / 0.006 / 1.20** |
| MiniMax M4（2026.12） | 开放权重 / 开源旗舰 | 约 2.74T / 约 **66B**（68 层） | 1M | 标准 0.80 / 0.05 / 3.10（高速档 1.60 / 0.10 / 6.20） |
| Kimi K3.1 Pro（2026.11） | 开放权重 / 开源旗舰 | 约 2.8T / 约 **104B**（93 层，1.56 TB） | 1M | 标准 2.00 / 0.20 / 10.00（高速档 4.00 / 20.00） |
| GPT-6.2 Sol（2026.11.17） | 闭源 / OpenAI 中档高效主力 | 未公开 | 1.05M | 2.00 / 0.10 / 10.00（超 272K 输入涨至 4.00） |
| Claude Opus 5.5（2026.09.22） | 闭源 / Anthropic 旗舰 | 未公开 | 1M | 4.00 / 0.20 / 20.00（Fast 模式 8.00 / 40.00） |
| **GPT-6.3 Astra**（2026.12.11） | 闭源 / OpenAI 顶配旗舰 | 未公开 | 约 1.1M | **8.00 / 0.40 / 40.00**（超 272K 涨至 16.00 / 0.80 / 60.00） |

先看检验日常命令行工程实操的 `Terminal-Bench 4.1` 柱状图：

```mermaid
xychart-beta
    title "Terminal-Bench 4.1 横向对比（命令行工程与长程 Agent）"
    x-axis ["V4.1-1017", "MiniMax M4", "V4.1-1214", "GPT-6.2 Sol", "Opus 5.5", "GPT-6.3 Astra", "Kimi K3.1 Pro"]
    y-axis "Score (%)" 0 --> 80
    bar [39.2, 56.6, 61.1, 61.5, 66.4, 67.3, 68.2]
```

再看最容易拉开小激活模型与闭源顶配旗舰差距的 `Terminal-Bench-Science 0.1`：

```mermaid
xychart-beta
    title "Terminal-Bench-Science 0.1 横向对比（科研终端硬核推理）"
    x-axis ["V4.1-1017", "Kimi K3.1 Pro", "MiniMax M4", "V4.1-1214", "Opus 5.5", "GPT-6.2 Sol", "GPT-6.3 Astra"]
    y-axis "Score (%)" 0 --> 90
    bar [11.3, 38.1, 42.9, 46.5, 63.3, 67.1, 78.9]
```

### 赢在哪、输在哪，业务上怎么选

把五项分数和体量、价格合在一起看，`1214` 的位置很清楚：

对阵开源万亿级旗舰，它是标准的越级打击。`MiniMax M4` 总参约 2.74T、激活 66B（Decode 激活量是 `1214` 的 4.1 倍，Prefill 是 8.2 倍），`1214` 在全部 5 项测试里打出 **5:0 全胜**（`SWE-sweep` 13.1 对 3.9，`THU-ResearchMath` 65.7 对 44.3）。`Kimi K3.1 Pro` 总参约 2.8T、激活高达 104B（Decode 是 `1214` 的 6.5 倍，Prefill 是 13 倍，裸权重 1.56 TB 必须多机部署），`1214` 照样赢下其中 4 项，只在 `Terminal-Bench 4.1` 落后 7.1 分（61.1 对 68.2）。

对阵闭源中档主力 `GPT-6.2 Sol`（价位约 `1214` 的 7–17 倍）和 Anthropic 旗舰 `Claude Opus 5.5`（价位约 13–33 倍），工程实操和纯硬核科研裂成了两半。在工程落地维度，`1214` 在 `SWE-sweep` 拿到全场最高的 `13.1`（压过 `GPT-6.2 Sol` 的 11.6 和 `Claude Opus 5.5` 的 10.1），`OSWorld V2.1` 的 `83.3` 领先 `GPT-6.2 Sol` 近 8 分、咬紧 `Claude Opus 5.5`（87.2），`Terminal-Bench 4.1` 也和 `GPT-6.2 Sol` 打平（61.1 对 61.5）。可一旦进入科研终端（`46.5` 对 `63.3 / 67.1`）和研究级数学（`65.7` 对 `81.3 / 86.2`），16B 激活参数的物理容量上限立刻显露，稳定落后 16–21 分。

再看三天前刚发布的闭源天花板 `GPT-6.3 Astra`。在 `Terminal-Bench 4.1` 上它拿到 `67.3`，比 `1214` 高出 6.2 分；在 `Terminal-Bench-Science 0.1` 上它直接飙到 **`78.9`**，拉开 `1214` 整整 **32.4 分**的代差，还具备原生音视频流理解和 24 小时 Persistent 持久推理模式。但对应的账单差出了一到两个数量级：`GPT-6.3 Astra` 标准输出价 40 美元/百万 Token 是 `1214` 错峰价的 **67 倍**、高峰价的 **33 倍**；一旦上下文超过 272K，`GPT-6.3 Astra` 会触发双倍计费（16 / 0.80 / 60 美元），长上下文高频 Agent 的缓存命中价直接达到 `1214`（0.003–0.006 美元）的 **133 到 266 倍**。

```mermaid
flowchart TD
    subgraph T1["顶配闭源天花板（输入 4–8 美元 / 输出 20–40 美元）"]
        M_A["GPT-6.3 Astra<br/>Science 78.9 / TB4.1 67.3<br/>科研深水区与 24h 持久推理首选，长上下文成本极高"]
        M_C["Claude Opus 5.5<br/>OSWorld 87.2 / THU-Math 81.3<br/>综合桌面操作与复杂数学推理标杆"]
    end
    subgraph T2["闭源主力 & 万亿级开源旗舰（输入 0.8–2 美元 / 输出 3.1–10 美元）"]
        M_S["GPT-6.2 Sol<br/>THU-Math 86.2 / Science 67.1<br/>数理均衡主力，CUA 偏弱"]
        M_K["Kimi K3.1 Pro (2.8T / 104B 激活)<br/>TB4.1 68.2 领跑开源，需多机 1.56 TB 部署"]
        M_M["MiniMax M4 (2.74T / 66B 激活)<br/>全模态开源大杯，5 项均被 1214 反超"]
    end
    subgraph T3["轻量极速 Flash 越级层（输入 0.15–0.30 美元 / 缓存 0.003–0.006 美元 / 输出 0.60–1.20 美元）"]
        M_D["DeepSeek-V4.1-Flash-1214 (763B / 8B Prefill + 16B Decode)<br/>SWE-sweep 13.1 全场第一 / OSWorld 83.3 / TB4.1 61.1<br/>高频 Coding Agent、批量 CUA 与单机 8 卡私有部署主力"]
    end
    T3 -->|"遇到科研计算 / 前沿数学硬瓶颈再升级路由"| T1
    T3 -->|"单机 8 卡即可打出超越 2.7T 开源旗舰的表现"| T2
```

放在真实工程里，这就是一套很清晰的**分层路由**账单：把占全天调用 85%–90% 的代码巡检、仓库检索、常规修复、多步桌面操作和长上下文工具循环交给 `DeepSeek-V4.1-Flash-1214`（既能吃到 0.003 美元/百万 Token 的超低缓存价，也能在单台 8 卡机器上私有化跑起来）；真正碰上跨学科科研计算、研究级数学证明或高价值难题时，再切给 `GPT-6.3 Astra` 或 `Claude Opus 5.5` 收口。

## 763B 总参数拆开看，哪些必须进显存

为什么一个 763B 总参数的模型能定出 0.003 美元缓存命中、0.60 美元输出的价钱，还能塞进一台 8 卡服务器？光看宣传数字算不明白，直接拿官方 `config.json` 的真实维度把总参数和显存拆一遍，答案立刻落地。

主干的核心规格是：`num_hidden_layers = 40`，`hidden_size = 5120`，`moe_intermediate_size = 2304`，`n_routed_experts = 384`，`n_shared_experts = 1`，`num_experts_per_tok = 6`，`vocab_size = 129280`。Attention 侧每层 64 个 Query 头、单头 512 维，但 `num_key_value_heads = 1`，Q 投影做了 `q_lora_rank = 1280` 低秩压缩，输出投影做了 `o_groups = 8`、`o_lora_rank = 1024` 分组低秩压缩。算下来单层 Attention 只占约 `126.6M` 参数，单个 SwiGLU 专家占 `3 × 5120 × 2304 = 35.39M` 参数，单层 384 个路由专家占 `13.59B` 参数。

把全模型五大块加起来，参数总量刚好是 **762.95B**（模型卡写作 763B），对照官方 `model.safetensors.index.json` 的精确记录，含全部 UE8M0 量化缩放因子（Scale）在内的磁盘总权重为 **510,286,023,000 字节（510.29 GB / 475.24 GiB，48 个分片、96,085 个张量）**：

| 模块构成 | 精确计算口径（来源 `config.json` & `model.py`） | 参数量 | 量化格式（`quantization_config`） | 实际盘面体积（含 Scale） |
| --- | --- | ---: | --- | ---: |
| 40 层 MoE 主干 | 40 × (Attention 126.6M + 385 专家 × 35.39M + Gate / Indexer / mHC) | **550.14B** | 路由专家 **FP4 (per-32 UE8M0)** / 稠密层 **FP8 (32×32 UE8M0)** | 约 296.0 GB |
| 词表 Embedding + LM Head | 2 × 129,280 × 5,120（不共享权重） | **1.32B** | **BF16** | 约 2.6 GB |
| Engram 条件记忆（第 1、14 层） | (384,006,168 + 384,016,682) × 256 + 两层 `wkv` 投影 | **196.93B** | **FP8 E4M3**（per-32 UE8M0，按行切分查表反量化） | 约 202.8 GB |
| 原生 DSpark 草稿（第 40–42 层） | 3 × (129 专家 × 35.39M + Attn) + 256 秩 Markov 头 | **14.14B** | 路由专家 **FP4** / 稠密 **FP8** | 约 8.0 GB |
| 32 层原生 ViT 视觉编码器 | 32 层，`hidden_size = 1024`，`inter = 2816` | **0.41B** | **BF16** | 约 0.8 GB |
| **全模型合计** | **主干 551.5B + Engram 196.9B + DSpark 14.1B + ViT 0.4B** | **762.95B** | 混合精度原生出厂（48 分片 / 96,085 张量） | **510.29 GB（475.24 GiB）** |

再算单个 Token 经过一层激活的矩阵计算参数量：

\[
\text{单层激活} = \text{Attn } (126.6\text{M}) + (6\text{ 路由} + 1\text{ 共享}) \times 35.39\text{M} + \text{Gate} \approx 376.3\text{M}
\]

这里要注意把 `Embedding` 和 `LM Head` 区分开：`Embedding`（0.66B）本质是按 Token ID 取出一行的内存查表，不参与全矩阵乘；而 `LM Head`（0.66B）在每个 Decode 步都要做完整词表投影（Prefill 阶段只需在最后一个 Token 计算）。因此 40 层主干（15.05B）加上 `LM Head` 与稀疏索引投影，**Decode 实际矩阵激活约 15.7B**（官方口径写作约 16B）；Prefill 阶段绝大多数输入 Token 只走前 20 层编码器，**Prefill 实际矩阵激活减半到约 7.6B**（官方口径写作约 8B）。

这张账单里对部署最友好的一笔是显存切分：510.29 GB 总权重里有 **202.8 GB（196.6 GB FP8 表加 6.1 GB UE8M0 Scale）是纯查表、不做矩阵乘的 Engram 哈希表**，主干里体积最大的 384×40 个路由专家原生按 **FP4（`float4_e2m1fn_x2`）** 存盘，算上每 32 通道的 UE8M0 Scale 也只有约 **288.8 GB**。部署时只要把 202.8 GB 的 Engram 表放进宿主机大页内存（Host RAM），真正必须常驻 GPU / NPU HBM 的总权重（已含全部 Scale）精确落在 **约 307.5 GB（约 286 GiB）**，一台普通 8×80GB（640 GB）或 8×96GB（768 GB）单机装完权重后，依然能留出三四百 GB 显存给 KV Pool 和 CUDA Graph 池。

```mermaid
flowchart TD
    ALL["DeepSeek-V4.1-Flash-1214 总权重 510.29 GB (475.24 GiB / 762.95B)"]
    ALL --> HBM["常驻 GPU / NPU HBM（约 307.5 GB / 286 GiB，已含全部 Scale）"]
    ALL --> HOST["可整块卸载到宿主机大页内存（位级输出完全不变）"]
    HBM --> M1["40 层路由专家 FP4 + UE8M0 Scale：约 288.8 GB"]
    HBM --> M2["稠密 Attention + 共享专家 + Indexer / mHC：约 7.2 GB"]
    HBM --> M3["3 层 DSpark 草稿 (8.0 GB) + 词表 (2.6 GB) + ViT (0.8 GB)：约 11.5 GB"]
    HOST --> E1["第 1 层 & 第 14 层 Engram FP8 哈希表 + Scale<br/>196.9B 参数 -> 约 202.8 GB (189 GiB)<br/>O(1) 查表，省下超 200 GB 宝贵 HBM 留给 KV Pool"]
```

另外在 `model.py` 的 `Expert.forward` 里能看到一个为低比特量化护航的硬约束：`swiglu_limit = 10.0`。SwiGLU 的 `up` 分支被双向截断在 `[-10, 10]`，`gate` 分支单向上限截断在 `10`，专门用来压住激活里的极端异常值，避免 FP8/FP4 下出现精度崩塌。

## 为什么读 10 万字输入只需要算一半层

传统大模型（Llama、Qwen、DeepSeek-V3）都是均质 Decoder-only 结构：不管是读入 10 万字代码库，还是输出 500 字回复，每个 Token 都老老实实穿过全部层，每层各自算一份 KV Cache 落进显存。到了 Agent 时代，一次会话动辄读十万字、只吐几百字，让“读输入”和“写回复”花同样贵的算力明显不划算。

DeepSeek-V4.1-Flash 的做法是把 40 层从正中间一分为二，做成 **非对称因果编码器-解码器（Causal Encoder-Decoder，简称 CED）**。看 `config.json` 里的 `compress_ratios` 和 `kv_source_layer_ids = [2, 8, 14, 20]`，40 层的分工非常直白：

- `Layer 0 – 1`（前 2 层，`compress_ratio = 0`）只跑 **128-token 滑动窗口注意力（SWA）**，不存全局 KV，也不跑稀疏索引，专注局部特征提取（Layer 1 接入第一张 Engram 表）。
- `Layer 2 – 19`（18 层，`compress_ratio = 2`）与前 2 层合起来组成 **20 层因果编码器**。这 18 层采用 2:1 压缩注意力，但只有 **Layer 2、Layer 8、Layer 14** 三个源层运行 `Compressor` 把相邻 2 个 Token 融成 1 个隐向量，Layer 3–7 读 Layer 2 的缓存，Layer 9–13 读 Layer 8 的缓存，Layer 15–19 读 Layer 14 的缓存。
- `Layer 20 – 39`（后 20 层，`compress_ratio = 1`）组成 **20 层解码器**。**Layer 20** 是整个后半段唯一的全局 KV 源层，直接对第 19 层编码器的最终隐状态做 1:1 投影，生成全解码器共用的全局 KV Cache；后面的 **Layer 21 – 39 全都只读 Layer 20 的全局 KV，不再生产任何全局 KV**，只各自维护一个 128-token 本地滑动窗口 SWA。

看清“Layer 20–39 不生产全局 KV”这一条，就立刻明白 **SWA 有界重放（SWA Bounded Replay）** 为什么能把长输入 Prefill 算力砍掉一半。

假设用户贴进来一条 100,000 Token 的代码仓库 Prompt。Prefill 阶段，前 20 层编码器必须把 100,000 Token 全部跑完，并在 Layer 20 投影出这 100,000 Token 的全局 KV Cache。可一旦 Layer 20 的全局 KV 写完，后面进入 Decode 生成第 100,001 个 Token 时，Layer 20–39 需要什么历史状态？两样东西：Layer 20 已经写好的全量全局 KV，以及每层各自最后 **128 个 Token** 的局部 SWA 窗口。

严格从数学感受野讲，后 20 层解码器每层各带一个 128 长度的 SWA 窗口，逐层叠加后的理论级联感受野是 `20 × 128 = 2,560` 个 Token。不过在这套架构里，真正的长程语义已经由 Layer 20 的全局 KV 兜住了，后 20 层本地滑窗主要承担紧邻局部细节的建模。所以 SWA 有界重放做了一刀非常干脆的工程截断：Prefill 阶段不再把全部 100,000 Token 推进后 20 层，而是**只截取末尾最后 128 个 Token 送进 Layer 20–39 重放**（部分引擎如 DeepInfer 为了块对齐取 140 个 Token），填满各层本地滑窗后立刻吐首字切入 Decode。这也顺带解释了为什么它和全量 40 层 Prefill 并不是逐比特等价。

```mermaid
flowchart TD
    IN["100K 长 Prompt 输入（Prefill 阶段）"] --> ENC["前 20 层编码器（Layer 0..19）<br/>全量 100K Token 通过（约 8B 激活/tok）<br/>Layer 2 / 8 / 14 写入 2:1 压缩全局 KV"]
    ENC --> L20KV["Layer 20 Compressor / Indexer<br/>全量 100K Token 投影出唯一 1:1 全局 KV 与 Indexer K"]
    ENC -->|"仅截取末尾最后 128 Token"| DEC["后 20 层解码器（Layer 20..39）<br/>SWA 有界重放：只算末尾 128 Token 填满本地滑窗<br/>前 99,872 Token 跳过后半段 20 层计算"]
    L20KV -->|"全部 20 层只读共享"| DEC
    DEC --> OUT["吐出首 Token，转入稳态 Decode<br/>Decode 每步 1 Token 走完 40 层（约 16B 激活/tok）"]
```

这一招同时赚下三笔账。第一，长输入 Prefill 算力近乎腰斩：前 20 层算 100K、后 20 层只算 128（占比不到 0.13%），等价把 Prefill 激活参数从 16B 压到 **8B**。第二，前缀缓存落盘到 Host RAM 或 SSD 时，所有 40 层的 128-token SWA 窗口一字节都不需要持久化，持久化 KV 体积压到前代的约 1/8；下次前缀命中，加载 4 个源层的全局 KV 后拿末尾 128 个 Token 现场重放一遍即可恢复滑窗。第三，数值边界非常明确：SWA 有界重放跳过了前部 Token 在后 20 层的滑窗链式传播，与全量 Prefill 并非逐比特等价；常规线上推理和 Agent 默认开启以换取翻倍 Prefill 速度，但做强化学习（RL）Rollout 或需要拿全量 Prompt logprobs 与训练严格对齐时，在 SGLang 里加 `--no-enable-decoder-swa-bounded-replay` 即可退回全量 40 层 Prefill。

## 100 万上下文的全局 KV，怎么压到 890 字节

论文标题 *Pushing the Limits of KV Cache Compression* 给出的核心数字是 **890 字节/Token**（约为 DeepSeek-V4-Flash 的 1/4，更是 DeepSeek-V3 MLA 68.625 KiB/token 的 **1/79**）。直接照着 `inference/model.py` 第 518–764 行，四步就能把这 890 字节精确算出来。

### 一根 512 维向量同时当 K 和 V，再靠逆向 RoPE 消相位

在 `Attention` 类里（`model.py` L623–791），`num_attention_heads = 64`，`num_key_value_heads = 1`，`head_dim = 512`，`qk_rope_head_dim = 64`。每层每个位置只存**一根 512 维共享隐向量**，不再分开存 K 和 V，也不再给 64 个头配独立 V 投影，64 个 Query 头共用这一根向量同时充当 K 和 V。

为了让这根共享向量既能带上 RoPE 位置编码、又不把绝对位置旋转相位污染到 Value 加权输出上，代码直接对这根 512 维向量的末尾 64 维施加 RoPE，算完稀疏注意力输出 `o` 后，立刻在第 782 行补做一次共轭逆旋转（`inverse=True`）：

```python
o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
apply_rotary_emb(o[..., -rd:], freqs_cis, True)  # 共轭逆旋转，消去多余相位
```

旋转矩阵满足正交性，逆旋转干净抵消了绝对相位，只保留相对位置关系，省掉了单独存一份非旋转 V 的开销。此外，每头还内置了一个可学习的 FP32 标量 `attn_sink` 吸收多余注意力权重，输出端用 8 组块对角低秩矩阵 `wo_a`（`o_lora_rank = 1024`）接 `wo_b`（`8192 → 5120`），把注意力层自身参数压得很薄。

### 40 层里只有 4 层存全局 KV，每 Token 只产生 2.5 个隐向量

看 `Compressor`（`model.py` L429–485）：在 `kv_source_layer_ids = [2, 8, 14]` 这 3 个编码器源层，`compress_ratio = 2`，代码配了一路 FP32 门控 `wgate`，每攒满 2 个 Token 就用 `softmax` 加权池化成 1 个 512 维隐向量（Decode 时用 `kv_state / score_state` 暂存半组状态，每 2 步产出一个压缩槽位）；到了第 4 个源层 `Layer 20`，`compress_ratio = 1`，直接做 `RMSNorm(wkv(x))` 1:1 产出。

全模型 40 层加起来，每进来 1 个原始 Token，在 HBM 里总共只新写入：

\[
\underbrace{0.5}_{\text{Layer 2}} + \underbrace{0.5}_{\text{Layer 8}} + \underbrace{0.5}_{\text{Layer 14}} + \underbrace{1.0}_{\text{Layer 20}} = \mathbf{2.5\text{ 个压缩隐向量 / Token}}
\]

### 720 字节主 KV 加 170 字节索引 Key，凑出 890 字节

对照 `model.py` 第 546 行和第 760–762 行的量化配置，两项加起来严丝合缝：

主全局 KV Cache（每隐向量 `head_dim = 512`）走 **FP4 E2M1**，每 **16** 通道配 1 个 **FP8 E4M3** 缩放因子（`fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)`），单个隐向量占 `512 × 0.5 = 256` 字节数据加 `32` 字节 Scale，共 **288 字节**；乘以 2.5 个隐向量/Token 等于 **720 字节/Token**。

Indexer K Cache 同样只在 `Layer 2, 8, 14, 20` 四个源层存储（每隐向量 `index_head_dim = 128`），走 **FP4 E2M1**，每 **32** 通道配 1 个 **UE8M0** 缩放因子，单个隐向量占 `128 × 0.5 = 64` 字节数据加 `4` 字节 Scale，共 **68 字节**；乘以 2.5 个隐向量/Token 等于 **170 字节/Token**。

两项相加：

\[
720\text{ 字节（主 FP4 KV）} + 170\text{ 字节（Indexer FP4 K）} = \mathbf{890\text{ 字节 / Token}}
\]

放到主流架构的坐标系里对比，1M 上下文从 TB 级硬生生被压到了不到 1 GB：

| 模型 / 注意力架构 | 单 Token 全局 KV 体积 | 128K 上下文（单请求） | 1M 上下文（单请求） | 相对 V4.1-Flash 倍数 |
| --- | ---: | ---: | ---: | ---: |
| 标准 70B MHA（BF16） | 2,621,440 B（2.5 MiB） | 320 GiB | 2,560 GiB（2.5 TiB） | **2,945×** |
| 70B GQA 8 组（BF16） | 327,680 B（320 KiB） | 40 GiB | 320 GiB | **368×** |
| DeepSeek-V3 MLA（BF16） | 70,272 B（68.625 KiB） | 8.58 GiB | 68.63 GiB | **79×** |
| DeepSeek-V4-Flash（约 4× 基线） | 约 3,560 B | 约 445 MiB | 约 3.48 GiB | **约 4×** |
| **DeepSeek-V4.1-Flash（CSA2 + FP4）** | **890 B** | **111.25 MiB** | **890 MiB（约 0.93 GB）** | **1×** |

一条 100 万 Token 对话的全局 KV 只有 **890 MiB**，这也是为什么 `deepseek-flash` 敢把缓存命中输入价压到 **0.003 美元/百万 Token**（只有 `GPT-6.3 Astra` 272K 以上缓存价的 1/266）。

在规划集群显存时，还有一笔容易被忽略的**固定常数项**必须记账：全网 40 层（含 3 层 DSpark 则是 43 层）每层都各自维护一块长为 128 的本地滑动窗口 `window_kv_cache`（`model.py` L701–720）。它走 FP8 量化配每 32 通道 1 字节 UE8M0 Scale，单个槽位占 `512 + 16 = 528` 字节，单层 128 槽位是 `66 KiB`，40 层加起来是每条活跃请求固定占 **`2.58 MiB`**（加上 3 层 DSpark 是 **`2.77 MiB`**），而且和上下文长度无关。在 1M 超长上下文下，2.58 MiB 连 890 MiB 全局 KV 的 0.3% 都不到，几乎可以忽略；但如果线上跑的是 **1K 短文本 × 512 高并发**，全部请求的全局 KV 加起来只有 `445 MiB`，而 40 层本地 SWA 环形缓冲却要吃掉 **`1.29 GiB`**（含 DSpark 约 `1.39 GiB`），反而超过全局 KV 近三倍。算高并发短请求显存预算时，记得把这笔固定项加进去。

这套架构能把有效上下文从 64K 稳稳拉到 **1M（1,048,576）**，靠的是 `config.json` 与 `model.py`（L681–698）里一套分层的**双 RoPE 策略**：`Layer 0 – 1` 以及 3 层 DSpark 这种纯 128 滑窗层（`compress_ratio = 0`）直接用 `rope_theta = 10000` 并关闭 YaRN，专注局部位置分辨率；而承载全局稀疏注意力的 `Layer 2 – 39` 则切换为 `compress_rope_theta = 160000`，再叠加 YaRN 外推（`factor = 16`、`original_max_position_embeddings = 65536`、`beta_fast = 32`、`beta_slow = 1`），把 64K 原生窗口精确扩到 16 倍（1M）。

### 两级分层索引怎么把深层扫描锁死在 16,384 个候选

光把 KV 存小还不够，如果后 20 层解码器每层都要拿 Indexer 把 1M 长度的历史 Key 扫一遍，深层扫描带宽一样会炸。V4.1-Flash 的 CSA2 把 40 层拆成三种固定角色：**Full（产 KV + 全量建索引）**、**Reindex（复用已有 KV 和 Indexer K，只用自己的 Query 重选 Top-512）** 和 **Reuse（直接复用上一组的 Top-512 索引）**。

看 `config.json` 里的配置：`kv_source_layer_ids = [2, 8, 14, 20]`（全网仅 **4 层** 产全局 KV 与 Indexer K），`index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`（全网 **8 层** 跑索引器，每 4 层刷新一次选择），外加 `candidate_source_layer_id = 20`、`candidate_topk_blocks = 2048`、`candidate_block_size = 8`。

具体执行分两级：在 Decoder 入口 **Layer 20**，索引器先对全量历史做一次完整 FP4 打分（32 头、128 维、`ReLU` 后按 `weights_proj` 加权求和），直接挑出 Top-512 给 Layer 20–23，同时调用 `select_candidate_blocks` 按每 **8 个位置为 1 块** 取块内最高分，筛出 **Top-2048 个候选块（最多 16,384 个位置）**，并把包含最新位置的未满尾块分数钉死为 `+\infty` 防止最近上下文被误删。到了 **Layer 24、28、32、36** 这 4 个 Reindex 层，它们复用 Layer 20 的 Indexer K，且**只在这 16,384 个候选位置里打分**。不管上下文是 128K 还是 1M，整个解码器后半段所有重索引层的计算量和访存量全部锁死在常数 `16,384` 上。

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

另外消费层寻址源层压缩缓存时不需要额外页映射表，直接按 `loc // ratio` 整数除法定位，压缩态和前缀缓存天然共生死。

## 四路残差 mHC、196B 查表 Engram 与原生视觉路由

除了 CED 和 CSA2 两根长上下文支柱，V4.1-Flash 还把 **mHC（流形约束超连接）**、**Engram 条件查表记忆** 和 **原生视觉多模态路由** 整合进了同一个 Transformer Block 里，软硬协同写得非常克制。

### mHC 错拍一步算混合系数，把 20 步 Sinkhorn 藏进副流

传统 Transformer 只有 1 条 5120 维残差流。V4.1-Flash 设了 `hc_mult = 4`、`hc_sinkhorn_iters = 20`，把残差主干扩成 **4 条并行流**（`[B, S, 4, 5120]`），每次过完 Attention 或 MoE，都用一个经 20 步 Sinkhorn-Knopp 迭代压出来的 **4×4 双随机矩阵 `comb`** 把四条流安全混合，既拓宽特征带宽，又靠行和、列和等于 1 防止深层信号爆炸。

按直觉写代码，每层进 Attention 前得先跑完 `hc_mixes`（投影加 20 步 Sinkhorn）才能算出折叠系数 `pre_mix`，白白把一串小算子堵在主 GEMM 前面。看 `Block.forward`（`model.py` L970–996）的巧思：当前层 Attention 用来折叠 4 路流的 `pre_mix`，直接拿**上一层 FFN 提前算好的 `ffn_pre`**；当前层 `hc_attn_fn` 算出来的 `attn_post` 和 `attn_comb` 等 Attention 跑完更新残差时才用，而 `attn_pre` 留给**后面的 FFN** 用。错开这一拍，整套 mHC 统计量和 20 步 Sinkhorn 就能丢到独立副流（`stats_stream`）上，和主路径的 Attention / MoE 大矩阵乘完全并发掩盖。

### Engram 查表怎么把图像 Token 隔离开

Engram 挂在 **Layer 1** 和 **Layer 14** 进入 `Block` 之前，把高频静态知识（固定短语、专有名词、语法惯用法）从 MoE 矩阵乘里剥出来，变成 \(O(1)\) 哈希查表。具体走四步：先把 129,280 原始词表归一化压缩到 `engram_compressed_vocab_size = 99,092`，让 `" The"`、`"the"`、`"THE"` 落到同一规范 ID；接着取 `2-gram`、`3-gram`、`4-gram`（`engram_max_ngram_size = 4`）各配 8 个素数哈希头，每 Token 查 `(4 - 1) × 8 = 24` 行 256 维 FP8 嵌入；拼成 6144 维后经 `wkv` 投出 4 路残差流各自的 Key 和 1 个共享 Value，每条流分别算归一化点积并过带符号平方根加 `sigmoid` 门控注入残差；最后对图像 Token 做严格屏蔽（`Transformer.forward` L1254：`engram_mask = ~image_mask`），图像区间不参与 N-gram 拼接且门控强制归零，避免污染文本记忆。

### 32 层 ViT 与 MoE 的文本、图像双偏置路由

视觉编码器（`deepseek_v41_vision`）是一个 32 层、1024 维、16 头的原生 ViT，`14×14` 切 Patch 后经 `downsample_ratio = 3`（每 3×3 = 9 个视觉 Patch 压成 1 个视觉 Token，单图上限 `max_image_tokens = 1024`），再用可学习的 `image_start`、`image_end`、`image_newline` 分隔向量插进文本流。

走到 MoE 门控 `Gate.forward`（`model.py` L811–829）时，可以看到两处专门针对 V4.1 多模态的细节：路由打分函数换成 `sqrtsoftplus`（\(\sqrt{\mathrm{softplus}(x)}\)），选 Top-6 路由专家后归一化再乘 `routed_scaling_factor = 1.5`；同时 `Gate` 里分设了文本用的 `bias` 和图像区间专用的 `bias_vl`（`noaux_tc_for_vl`），按 `image_mask` 自动切换无辅助损失均衡偏置，防止图像 Token 冲垮文本专家的负载均衡，且偏置只用来选专家、不参与最终加权。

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

## 自带三层 DSpark 投机草稿，以及部署时要注意的四件事

在 `config.json` 最底部，权重原生打包了一套 3 层投机解码草稿器 **DSpark**（`Layer 40–42`，权重命名空间沿用 `mtp.*`）。SGLang 文档明确标出：DeepSeek-V4.1-Flash 没有传统 EAGLE 或单步 MTP 路径，原生支持的投机算法只有 DSpark（`--speculative-algorithm DSPARK --speculative-dspark-block-size 5`）。

从 `DSparkBlock`（`model.py` L1034–1160）看，它的提速靠三步接力：先抽取主模型 **Layer 37、38、39** 三层 Attention 之前的输入隐状态（4 路 mHC 求平均后拼接成 `3 × 5120` 维），经 `main_proj` 压回 5120 维作为上下文锚点，喂给 3 层轻量化 `DSparkBlock`（每层缩到 **128 个专家 Top-3**，纯 128-token 滑窗 SWA，不碰全局索引）；接着把当前边界词和 4 个噪声占位符拼成长为 5 的块 `[input_id, noise, noise, noise, noise]`（`dspark_noise_token_id = 128799`），**只跑 1 次 3 层前向**并行猜出 5 个位置的基础 Logits，把草稿串行启动开销压到 1/5；最后用秩仅 `256` 的轻量 `DSparkMarkovHead` 做 5 步快速串联，给第 `i` 个位置叠加前一个采样词的转移偏置，顺带经 `DSparkConfidenceHead` 输出置信度分数，供生产引擎做自适应验证宽度截断。

```mermaid
flowchart LR
    MAIN["主模型抽取 Layer 37 / 38 / 39<br/>Attention 输入隐状态 (3 x 5120)"] --> PROJ["main_proj + RMSNorm<br/>压成上下文锚点 main_x"]
    IN["构造长为 5 的草稿块<br/>[当前边界词, noise, noise, noise, noise]"] --> BLK["3 层 DSparkBlock 并行 1 次前向<br/>纯 128 滑窗 SWA + 128 专家 Top-3"]
    PROJ --> BLK
    BLK --> LOG["ParallelHead 输出 5 位置基础 Logits"]
    LOG --> MK["DSparkMarkovHead (rank=256)<br/>逐位叠加前词转移偏置并采出 5 个草稿词"]
    MK --> CONF["DSparkConfidenceHead<br/>输出置信度供自适应 Verify 截断"]
```

落到真实机房部署 `1214`，有四件事最容易踩坑：

1. 原地替换 `1017` 权重不用改模型代码，但解析器、模板和采样上限别用旧配置。SGLang 需开启 `--reasoning-parser auto`（`deepseek-v41`）和 `--tool-call-parser auto`（`deepseekv41`，专门识别带空格的 DSML 标签，旧 V4 解析器解不出来），思考模式默认关闭，按请求传 `reasoning_effort`（`low=50 / high=75 / max=100`）；官方模型卡推荐采样参数为 `temperature = 1.0`、`top_p = 1.0`、`max_tokens >= 256K`（跑长程科研或 Agent 任务时别留默认 4096 截断输出）；涉及工具返回图片或视觉坐标的 CUA 业务，务必同步更新到 `1214` 的模板或 `deepseek-recipe`。
2. 单机 8×80GB / 8×96GB 集群优先把 **202.8 GB（含 Scale）** Engram 放进宿主机大页内存。在 SGLang 配 `--engram-config '{"placement": "cpu"}'` 能以位级完全一致的输出腾出超 200 GB 显存留给 KV Pool 和 Graph 池；多机大显存且 NVLink / HCCS 宽裕时，再切 `'{"lookup": "peer_read"}'` 留显存直读省集合通信。
3. 不要随手覆盖算子后端。32×32 UE8M0 FP8 稠密层配 FP4 路由专家对 Kernel 选型很敏感，误配回退到 Triton 通用核会让小批量 Decode 掉成零头。NVIDIA GB300 / B200 保持自动解析（`dsv4 / flashinfer_mxfp4 / flashinfer_cutedsl`），RTX PRO 6000（SM120）在 SGLang 实测需固定 `--fp8-gemm-backend flashinfer_cutlass`（比默认高 17%–44%），AMD MI355X 固定 `aiter`，昇腾 950DT 走 DeepInfer 或 SGLang Ascend 路径。
4. 按并发开 DSpark，按业务开有界重放。DSpark 单步存在固定成本，低中并发交互式 Coding / CUA 打开能明显压低 TPOT，大并发批处理吞吐场景关闭反而更赚。常规在线服务保持 SWA 有界重放开启吃满 8B Prefill 红利，做 RL Rollout 或要求 Prompt logprobs 与训练严格逐位对齐时显式关闭。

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

想把本文涉及的每一块架构继续下钻到生产源码、TileLang 算子和昇腾 950DT / 910C 实测调优，可以接着读站内这几篇：

- 补齐底层组件直觉：[什么是 mHC（多流超连接）与 Engram（条件查表记忆）？新一代模型架构为什么不只是加宽 MoE](mhc-and-engram-architecture-primer.md) 和 [稀疏注意力与长上下文新范式入门：NSA、DSA、Lightning Indexer 与 YOCO 怎么打破 128K 带宽墙](sparse-attention-nsa-dsa-yoco-primer.md)。
- 深入 SWA 128/140-token 有界重放与 `StateBlock` 落盘源码：[Prefill 计算量减半的底层实现：DeepInfer YOCO SWA 有界重放（140-token Compact）与 StateBlock 落盘布局](../performance/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis.md)。
- 深入 mHC 惰性合并、`mega_mhc` 五合一融合与 Engram 卸载源码：[mHC（流形约束超连接）与 Engram 在推理侧怎么落地：惰性合并、mega_mhc 融合与 Host 卸载](../performance/deepinfer-mhc-and-engram-inference-source-analysis.md)。
- 深入 DSpark / DFlash 块级草稿、Markov 头、Confidence 自适应验证与静态图编排：[DFlash 块级并行草稿与变长 MTP：DeepInfer 如何把投机解码塞进 ZOS 与静态图](../performance/deepinfer-dflash-and-varlen-mtp-source-analysis.md)。
- 看生产集群实机部署与 128K 热前缀八卡破 30,000 tok/s 调优记录：[DeepSeek-V4.1-Flash 线上部署 Q&A 拆解：E/P/D 架构、3FS 缓存与集群调度](../performance/deepseek-production-inference-deployment-qa-explained.md) 和 [DeepSeek-V4.1-Flash 128K 解码调优实录（八卡全程突破 30,000 tok/s）](../performance/deepseek-v41-flash-128k-hot-decode-tuning.md)。

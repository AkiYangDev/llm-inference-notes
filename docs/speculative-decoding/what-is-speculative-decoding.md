# 什么是投机解码？从 Draft / Verify 到 MTP、EAGLE 与 DSpark 一次讲清

大模型推理有一个很反直觉的物理事实：在 Decode（逐字生成）阶段，芯片花 30 毫秒跑完一整遍 300B 参数的大模型，只吐出 1 个 Token；但如果一次性把 5 个 Token 塞给同一个模型一起算，它花的还是差不多 30 毫秒。

原因我们在[Prefill 与 Decode 为什么性能不同](../fundamentals/prefill-vs-decode-performance.md)里算过：普通 Decode 每次只处理很少的新输入，时间绝大部分花在把庞大的权重从显存搬进计算单元，真正干活的矩阵计算单元大半时间都在空转等数据。既然算力本来就闲着，多算几个 Token 几乎是“顺手白捡”的。

**投机解码（Speculative Decoding）** 盯上的就是这块白白闲置的算力。它的做法非常干脆：先让一个极轻、极快的草稿角色（Draft）一口气往后猜 3 到 5 个 Token，再把这些候选一起打包交给真正的大模型（Target），让大模型在**同一轮前向计算里并行核对**。猜对的前缀直接收下，猜错的地方当场修正。

```mermaid
flowchart TD
    subgraph NORM["普通 Decode（搬 4 次大模型权重，吐 4 个词）"]
        N1["Target 跑 1 轮 -> 吐词 1"] --> N2["Target 跑 1 轮 -> 吐词 2"] --> N3["Target 跑 1 轮 -> 吐词 3"] --> N4["Target 跑 1 轮 -> 吐词 4"]
    end

    subgraph SPEC["投机解码（轻量 Draft 猜，Target 只搬 1 次权重）"]
        S1["轻量 Draft 快速猜出：A, B, C"] --> S2["Target 1 轮并行核对 [R, A, B, C]"] --> S3["一次收下多个正确词 + 1 个 Bonus 词"]
    end
```

更妙的是，经过严格的接受判定与分布校正，投机解码**在数学上可以做到完全无损**，生成的文本分布和老老实实单跑大模型一模一样，不会因为用了便宜的草稿就让模型变笨。下面从零开始，把它的底层直觉、单轮状态交接、无损采样原理、从独立小模型到 MTP / EAGLE / DSpark 的演进，以及什么时候开了反而会变慢，一次讲清楚。

<details markdown="1">
<summary>源码基线与阅读范围说明</summary>

文中涉及的 SGLang 源码入口固定在 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37`，与本博客投机解码专题的 8 篇源码分析保持同一版本基线。文中的耗时算例用于解释收益与回本机制，不代表特定硬件的实测成绩。

</details>

## 一、为什么“先猜再验”反而更快？根源在 Decode 的闲置算力

把 Decode 阶段想象成一位做完题去图书馆查标准答案的学生。模型权重就是图书馆里厚厚的一整套参考书，每查一道题都要把书从书架搬到桌上翻一遍。普通 Decode 是做完第 1 题搬一次书、核对完再放回去，做完第 2 题再搬一次书，来回折腾 100 趟。

投机解码则是先拿手头一本很薄的速查手册（Draft）飞快写出 4 道题的草稿，然后只搬一次厚重的权威参考书（Target），在桌上把这 4 道题一口气核对完。只要速查手册猜对了两三道，原本要搬 4 次大书的工作就压缩成了 1 次。

落到 Transformer 的计算机制上，一次 **Target Verify** 之所以能同时核对多个候选，靠的是因果注意力掩码（Causal Mask）天然支持并行计算：假设当前已经确认的最后一个词是边界 Token `R`，Draft 顺着 `R` 猜出了 `A、B、C` 三个候选，我们把 `[R, A, B, C]` 这 4 个 Token 排成 4 行，一次性送进 Target 模型。

```mermaid
flowchart LR
    IN["本轮送入 Target 的 4 行：[R, A, B, C]"] --> FWD["Target 只跑 1 次 Forward（权重只搬 1 次）"]
    FWD --> P1["位置 1（看完 R）：检验 A 对不对"]
    FWD --> P2["位置 2（看完 R, A）：检验 B 对不对"]
    FWD --> P3["位置 3（看完 R, A, B）：检验 C 对不对"]
    FWD --> P4["位置 4（看完 R, A, B, C）：若全对，白赚 1 个 Bonus 词"]
```

这一轮 Target 只搬了一次权重，却同时算出了 4 个位置的预测分布：

- 位置 1 站在 `R` 的视角预测下一个词，正好用来检验 Draft 猜的 `A`；
- 位置 2 站在 `R, A` 的视角预测下一个词，正好用来检验 `B`；
- 位置 3 站在 `R, A, B` 的视角预测下一个词，正好用来检验 `C`；
- 如果 `A、B、C` 竟然全猜对了，位置 4 站在 `R, A, B, C` 之后顺手算出的下一个词，就能直接当成第 4 个输出白赚下来（通常称为 **Bonus Token**）。

也就是说，猜 `gamma` 个候选，一轮 Verify 最多能推进 `gamma + 1` 个 Token；哪怕运气差到第 1 个词 `A` 就猜错了，位置 1 算出的 Target 预测依然有效，保底也能推进 1 个 Token，绝不会原地踏步。

## 二、投机解码的一轮怎么走：以 `R → A, B, C` 为例

光看“一次吐多个词”还不够，工程上最容易写错的其实是 **KV Cache 到底该留哪些、删哪些**。拿一个最小例子走完完整一轮，你就彻底懂了。

假设当前已经提交的边界 Token 是 `R`，Draft 提出了 3 个候选 `A、B、C`。Target 并行核对 `[R, A, B, C]` 后：

- 位置 1：同意 `A`（接受）；
- 位置 2：同意 `B`（接受）；
- 位置 3：不同意 `C`，Target 自己选了 `X`（拒绝 `C`，并用 `X` 修正）。

这一轮最终交付给用户的输出是 **3 个词：`A、B、X`**。但请盯紧 KV Cache 里的状态变化：

```mermaid
flowchart TD
    IN["Target Verify 输入：[R, A, B, C]（为这 4 个位置写入临时 KV）"] --> CHK{"逐位比对结果"}
    CHK -->|"位置 1, 2 命中 A, B；位置 3 拒绝 C -> 改出 X"| OUT["交付给用户的新 Token：A, B, X"]
    CHK --> KV1["Commit 保留为正式历史 KV：R, A, B"]
    CHK --> KV2["Rollback / Reclaim 丢弃脏 KV：C"]
    CHK --> NEXT["X 尚未进过网络 -> 成为下一轮的新边界输入"]
```

这里藏着一个新手第一次读 SGLang 源码时几乎必踩的错位：**本轮输出的新词是 `A、B、X`，但本轮能正式提交进 KV Cache 的输入状态却是 `R、A、B`**。原因很实在：`C` 已经被拒绝了，它算出来的 KV 必须丢掉或回收，绝不能污染后面的注意力历史；而 `X` 是在位置 3 刚刚采样出来的结果，还没有作为输入穿过网络，所以 `X` 自己还没有 KV，它要留到下一轮充当新的边界 Token `R'`。

在推理引擎的代码里，为了把“候选写入的临时态”干净地收敛成“正式历史”，常会看到四个高频动作：

| 动作 | 干了什么 | 对应上面例子的动作 |
| --- | --- | --- |
| Commit | 把通过验证的候选及其 KV 状态转正为正式历史 | 正式确认 `R、A、B` 的 KV 与序列长度 |
| Compact | 把分散或带空洞的缓存整理成下游算子期待的紧凑布局 | 把有效位置整理对齐，不留断裂空洞 |
| Rollback | 撤销被拒绝候选带来的状态推进 | 防止被拒绝的 `C` 继续参与下一轮注意力 |
| Reclaim | 回收被拒绝候选占用的物理显存页或槽位 | 释放 `C` 占掉的 KV 槽位给后续请求用 |

## 三、核心保障：为什么投机解码不会让模型变笨？

刚听说投机解码时，大家最自然的怀疑是：“让一个小模型去猜词，生成质量肯定会掉吧？”其实只要做好接受判定，结果可以做到**数学级严格无损**。这里分两种采样模式来看。

### Greedy 模式（`temperature = 0`）

Greedy 模式最好理解：每个位置上，只要 Draft 猜的词正好等于 Target 算出来的最高分词（`argmax`），就接受；一旦遇到第一个对不上的位置，立刻换成 Target 的 `argmax` 词并截断后面所有候选。每一步留下的词都和单跑 Target 的 `argmax` 逐字一致，显然 100% 等价。

### 随机采样模式（`temperature > 0`）：拒绝采样（Rejection Sampling）

当开启随机采样时，Target 在某个位置给出的是整个词表的概率分布 \(p(x)\)，Draft 给出的是 \(q(x)\)。经典的拒绝采样（Leviathan et al., 2023）用一条非常漂亮的规则决定要不要收下 Draft 猜出来的词 \(x\)：

```mermaid
flowchart TD
    D["Draft 按分布 q 采出候选词 x"] --> C{"比较 Target 概率 p(x) 与 Draft 概率 q(x)"}
    C -->|"q(x) <= p(x)（草稿偏保守，大模型更喜欢 x）"| ACC1["100% 直接接受 x"]
    C -->|"q(x) > p(x)（草稿对 x 过于自信）"| PROB["以概率 p(x) / q(x) 接受 x"]
    PROB -->|"掷骰子命中"| ACC2["接受 x"]
    PROB -->|"掷骰子未命中（拒绝 x）"| RES["从残差分布 norm(max(0, p - q)) 重新采一个修正词并截断后续"]
```

用直觉体会一下为什么这条规则天衣无缝：

- 如果 Draft 猜词 `x` 的概率 \(q(x)\) 本身就比 Target 给的概率 \(p(x)\) 低，说明 Draft 没有高估 `x`，直接全部收下也不会让 `x` 出现得太频繁。
- 如果 Draft 对 `x` 过于自信（\(q(x) > p(x)\)），就按比例 \(p(x) / q(x)\) 削掉多出来的那部分概率，正好把“直接接受 `x`”的总概率压回 \(q(x) \times \frac{p(x)}{q(x)} = p(x)\)。
- 被拒绝后，系统并不是随便重抽，而是从**残差分布** \(\mathrm{norm}(\max(0, p - q))\) 里重新抽样。注意 \(\max(0, p - q)\) 只在那些“大模型很喜欢、但草稿低估了”的词上大于 0，正好把刚才因为 Draft 保守而少采的概率一分不少地补回来。

把“直接被接受”和“被拒绝后在残差分布里被补抽出来”两条路径的概率加在一起，词表里每一个词最终出现的概率都**严格等于** Target 原本的 \(p(x)\)。顺带提醒一句，真实框架里还会根据性能需求提供 Target-only Tree Sampling 等变体，是否严格等价于经典拒绝采样要以具体实现为准。

## 四、演进路线：从独立小模型，到 MTP、EAGLE 与 DSpark

理解了“Draft 猜 + Target 验”，你再看论文和 SGLang 日志里满屏的 `MTP`、`NextN`、`EAGLE`、`Tree Attention`、`DSpark`，其实全都在沿着两条主线迭代：**一是让 Draft 更轻、猜得更准，二是把单条候选链变成更聪明的验证结构**。

```mermaid
flowchart LR
    G1["第一代：独立小模型（同家族小模型猜、大模型验）"] --> G2["第二代：特征级轻量头（MTP / NextN 与 EAGLE，复用 Target 隐状态）"]
    G2 --> G3["结构升级：Draft Tree + Tree Attention（一次验多条候选分支）"]
    G2 --> G4["块级并行：DSpark（一次提出候选块 + 自适应 Verify 预算）"]
```

### 1. 独立 Draft Model：最直观，但有两道天花板

最早的投机解码直接配一大一小两个同家族模型（比如用 7B 模型给 70B 模型打草稿）。实现最直观，但在生产环境里有两个痛点：第一，你要在显存里同时维护两套权重、两套 KV Cache 和两套调度状态；第二，小模型只能看到生成的 Token ID，看不到大模型内部极其丰富的深层特征（hidden states），猜准率很快就会撞上天花板。

### 2. MTP 与 NextN：把预测能力直接训进大模型

DeepSeek-V3 / V4 采用的 **MTP（Multi-Token Prediction）** 换了思路：干脆在训练主模型的时候，就顺手训几个极轻量的“未来预测头”（只有 1 层左右的 Decoder 结构），并且直接把主模型最后一层算出来的 **hidden states** 喂给它。因为它能直接“偷看”大模型的深层思考结果，体量极小却猜得很准，还省掉了独立小模型的部署麻烦。

在 SGLang 的 DeepSeek-V4 代码里，新手经常把 **MTP、NextN、EAGLE** 三个词混为一谈，其实它们分属三个不同层次：`MTP` 指模型权重层面的未来预测能力（checkpoint 里的 `mtp.*` 权重）；`NextN` 指 SGLang 用来装载这组权重的轻量 Draft 模型结构（`DeepseekV4ForCausalLMNextN`，见 [model_config.py](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/configs/model_config.py#L878-L888)）；而 `EAGLE` 则是驱动 Draft Extend、多步 rollout、Target Verify 和状态推进的运行时框架，所以在 [speculative_hook.py](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/arg_groups/speculative_hook.py#L74-L111) 里，命令行传 `--speculative-algorithm NEXTN` 会被自动归一到 `EAGLE`。

### 3. EAGLE 与 Draft Tree（Tree Attention）：不把鸡蛋全放一条链上

传统的链式草稿有一个很可惜的毛病：只要第 2 个词猜错了，后面辛辛苦苦猜出来的第 3、4、5 个词就全作废了。

**EAGLE** 做了两项关键升级。一是在特征层做自回归预测，用一层极轻的头部同时吃进上一轮的 hidden states 和新采出的 Token，准确率大幅超过普通小模型；二是把单条候选链扩成一棵 **Draft Tree（候选树）**，在把握不大的位置同时留出 Top-K 个分支一起送去验证。

```mermaid
flowchart TD
    subgraph CHAIN["链式草稿（第 2 步猜错，后面全作废）"]
        C0["R"] --> C1["A（对）"] --> C2["B1（错）"] --> C3["C1（白算）"]
    end

    subgraph TREE["树形草稿 Draft Tree（1 次 Verify 同时验多条路）"]
        T0["R"] --> T1["A（对）"]
        T1 --> T2["B1（错）"]
        T1 --> T3["B2（对）"] --> T4["C2（对）"]
    end
```

那大模型怎么在**一次前向**里同时验证一棵树，又不让不同分支的候选互相“串台”呢？靠的就是 **Tree Attention**：它把树上的所有候选节点拉平放进同一个 batch，再用一张特制的树形注意力掩码（Tree Mask），规定**每个节点只能看见自己的祖先路径，看不见兄弟分支**。这样 Target 跑完一遍，就能从树里挑出最长的一条全对路径提交。

### 4. DSpark：块级提议 + 自适应 Verify

顺着 EAGLE / NextN 往下看，如果一轮想猜 5 个词，轻量 Draft 头自己也得串行滚 5 步，每一步都要付一次 Kernel 启动、通信和同步成本。

DeepSeek-V4 的 **DSpark** 路径进一步把这件事往前推了两步：一方面通过块级提议器（`DraftBlockProposer`，见 [dspark_draft.py](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L242-L344)）压低候选生成的串行开销，另一方面配合 Confidence / Verify Planner，根据草稿置信度为每条请求**自适应分配验证长度**，有把握的请求多验几个词，没把握的少验几个词，把无效 Verify 的计算浪费省下来（完整单轮编排见 [dspark_worker_v2.py](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L729-L979)）。

把这四代方案放到一张表里对比，各自定位立刻清楚：

| 方案 | Draft 权重来源 | 是否复用 Target 隐状态 | 候选形态 | 典型优势与代价 |
| --- | --- | --- | --- | --- |
| 独立 Draft Model | 独立小模型 | 否（只看 Token ID） | 链式为主 | 通用易搭，但显存双份、猜准率受限 |
| MTP / NextN | 主模型自带 `mtp.*` 权重 | 是 | 链式（SGLang 走 EAGLE 运行时） | 极轻量、免独立模型，多步需连续 rollout |
| EAGLE + Draft Tree | 轻量特征级 Draft 头 | 是 | 树形（配 Tree Attention） | 单轮命中率更高，Tree Mask 与状态整理更复杂 |
| DSpark | Checkpoint 自带 DSpark head / 专用 draft | 是 | 候选块 + 自适应 Verify 宽度 | 压低 Draft 串行与无效验证开销，多卡布局与调度耦合更深 |

## 五、投机解码一定更快吗？先算清这笔回本账

很多团队第一次开投机解码，会发现低并发下快得惊人，一上高并发压测，吞吐和延迟反而比关闭时还差。用一条简单的回本算式就能看透原因：

```text
相对普通 Decode 的加速比 ≈ 平均每轮有效接受长度 ÷ (单轮投机总耗时 ÷ 单轮普通 Decode 耗时)
```

分子是你平均一轮推进了多少个真正有效的 Token，分母是为了换取这些 Token，每一轮多花了多少倍时间（包括 Draft 耗时、变宽后的 Target Verify 耗时、KV 状态整理以及多卡同步）。

代入两组贴近日常压测的数字感受一下差距：

| 并发水位 | 普通 Decode | 开启投机解码（假设平均接受 3.0 词） | 折算每 Token 耗时 | 最终结果 |
| --- | --- | --- | --- | --- |
| 低并发（显存带宽受限） | 30 ms / 1 词 | 算力原本闲着，多验 4 词 + Draft 仅拉长到 45 ms（1.5 倍） | 45 ÷ 3.0 = 15 ms | 净赚 **2.0 倍加速** |
| 高并发（算力已经吃满） | 30 ms / 1 词 | 没有闲置算力，Verify 变宽把单轮推高到 120 ms（4.0 倍） | 120 ÷ 3.0 = 40 ms | **反而比不开更慢** |

```mermaid
flowchart LR
    subgraph LOW["低 / 中并发（Bandwidth-bound）"]
        L1["算力大量闲置 -> Verify 变宽几乎不加耗时"] --> L2["周期耗时 1.5x，但一次收 3.0 个词"] --> L3["净赚 2.0x 加速（TPOT 明显下降）"]
    end

    subgraph HIGH["超高并发（Compute-bound）"]
        H1["算力已吃满 -> Verify 变宽直接放大计算量"] --> H2["周期耗时飙到 4.0x，一次仍收 3.0 个词"] --> H3["收益倒挂，反而比普通 Decode 更慢"]
    end
```

除了并发水位，还有三个因素会直接左右最终成绩。首先是任务可预测性：代码补全、JSON 结构化输出、文档摘要与 RAG 改写往往有很强的局部规律，平均接受长度高；开放式创意写作或高温度发散生成则很难猜中，接受长度偏低。

其次是多卡通信与额外显存。Draft 和 Verify 可能使用不同的并行布局，每轮还要额外预留候选 KV 槽位、执行 Accept 广播与状态提交，多卡同步一旦拉长，就会吃掉分子赚回来的优势。

最后是看报告时别混掉两个指标。平均接受长度（AL）通常统计每轮总共交付了多少有效词（包含最后那个 Bonus Token），而严格接受率必须是“实际接受的草稿数 ÷ 提出的草稿总数”。只看一个很高的 AL，不看周期耗时和严格分母，很容易误判真实收益。

## 六、什么时候该开投机解码，以及下一步读什么

落到线上选型，可以顺着下面这条排查路径决定要不要开、怎么调：

```mermaid
flowchart TD
    Q1{"1. 业务处于低 / 中并发，且核心诉求是压低单请求 TPOT？"}
    Q1 -->|"否（超高并发跑满算力，只看极限吞吐）"| A1["谨慎开启，大概率收益很小甚至倒挂"]
    Q1 -->|"是"| Q2{"2. 业务任务具备一定可预测性（代码 / 摘要 / 常规问答）？"}
    Q2 -->|"否"| A2["接受长度偏低，先小流量实测再定"]
    Q2 -->|"是"| Q3{"3. 实测：平均接受长度 > 单轮耗时增长倍数？"}
    Q3 -->|"否"| A3["调小 gamma、优化 Draft 开销或检查多卡同步瓶颈"]
    Q3 -->|"是"| A4["正式开启，持续监控严格接受率、TPOT 与尾部延迟"]
```

### 延伸阅读

这篇入门帮你搭起了投机解码的完整心智地图。如果你想顺着 SGLang 与 DeepSeek-V4 的真实代码，把每一环的工程细节彻底抠透，可以按顺序接着看本专题的深度源码解析：

1. [DeepSeek-V4 DSpark：一轮 Draft、Verify、Accept 与 Commit](deepseek-v4-speculative-decoding-source-analysis.md)（顺着 `DSparkWorkerV2` 走完真实单轮状态机）
2. [DeepSeek-V4 MTP：NextN 怎样逐步生成候选](deepseek-v4-mtp-speculative-decoding-source-analysis.md)（拆解 `mtp.*` 权重、Draft Extend 与 NextN 多步滚动）
3. [EAGLE 候选树：从候选池到 Verify 与接受路径](deepseek-v4-eagle-draft-tree-source-analysis.md) & [Verify 为什么需要 Tree Attention？](deepseek-v4-tree-attention-source-analysis.md)（看懂候选树构建与 Tree Mask）
4. [Accept Decision 如何选择最终路径？](deepseek-v4-accept-decision-source-analysis.md) & [Accept 后缓存如何 Commit、Compact 与 Rollback？](deepseek-v4-speculative-kv-commit-compact-rollback-source-analysis.md)（深挖接受判定与 KV 生命周期）
5. [DSpark 自适应 Verify：怎样分配候选预算](deepseek-v4-dspark-adaptive-verify-scheduler.md)（看置信度如何动态调节每条请求的验证宽度）
6. [Speculative Decoding 性能模型](../performance/deepseek-v4-speculative-performance-analysis.md) & [Ascend 910C Profiling 指南](../performance/deepseek-v4-speculative-decoding-ascend-profiling.md)（量化回本模型与实机时间线定位）

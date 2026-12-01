# 什么是 MoE 模型推理？从稠密 MLP 到路由、All-to-All 通信与 GroupedMatmul

看到 DeepSeek-V3 / R1 的参数表时，新手几乎都会冒出同一个疑问：它的总参数量高达 **671B**，但每生成一个 Token 只激活 **37B** 参数（大约只用到总权重的 5.5%）。

既然每次只算 37B，那部署起来是不是就像跑一个 37B 稠密模型一样轻松，两张 80 GB 显卡就能搞定？现实很快会给出反例：你不仅要把整整 671B 权重全部常驻在多张卡的显存里，而且一旦把专家拆到多张卡上，原本单卡里普普通通的一次矩阵乘法，瞬间变成了 **Router 路由、All-to-All 跨卡发件、GroupedMatmul 分组矩阵乘、All-to-All 跨卡回件** 一整套复杂流水线，紧接着 DeepEP、MegaMoE、EPLB 这些新名词也扑面而来。

这篇文章不预设任何源码基础，用 7 张示意图和几笔简单的算术账，从稠密 MLP 出发，把 MoE（Mixture of Experts，混合专家）在推理阶段到底怎么算、慢在哪里，以及为什么需要 DeepEP、GroupedMatmul 和 EPLB 一次讲清。

## 从稠密 MLP 到 MoE：把一位“全能通才”拆成一群“专科医生”

在传统的稠密（Dense）Transformer 模型里（比如 Llama-3 70B），每一层都由两个大模块组成：**Attention**（看上下文关系）和 **FFN / MLP**（做特征变换和知识提取）。不管进来的是写 Python 代码的 Token、做微积分的 Token，还是日常聊天的 Token，统统都要穿过同一个硕大无比的 MLP 矩阵，把全部权重乘一遍。

**MoE（混合专家）** 改动的正是这个 MLP 层（Attention 层基本保持不变）。它把原本一整块巨大的 MLP，拆成几十甚至几百个规模更小的子网络，每个子网络叫做一个 **Expert（专家）**，并在前面加了一个轻量的 **Router（路由器 / 门控网络）**。

以开源代表 **DeepSeek-V3** 的 Fine-grained MoE（细粒度混合专家）设计为例，单个 MoE 层包含两部分：

1. **1 个 Shared Expert（共享专家）**：无论什么 Token 进来都**必定经过**，专门负责消化语法、基础语义等通用知识，避免路由专家各自重复学习相同的基础能力。
2. **256 个 Routed Experts（路由专家），每次选 Top-8**：Router 对当前 Token 做一个极小的线性打分，挑出分数最高的 **8 个专家**并算出各自的权重系数 \(g_1 \dots g_8\)。只有这 8 个被点名的专家参与计算，其余 248 个专家本轮直接跳过，最后把 8 个专家的输出按 \(g_i\) 加权求和，再加上共享专家的输出，就完成了这一层。

```mermaid
flowchart TD
    TOK["输入 Token 隐藏向量 x"]
    TOK --> SH["Shared Expert（共享专家）<br/>所有 Token 必经，负责通用知识"]
    TOK --> RT["Router（路由器打分）<br/>从 256 个专家中选出 Top-8 及权重 g1..g8"]
    RT --> E1["被选中的专家 #12 (权重 g1)"]
    RT --> E2["被选中的专家 #87 (权重 g2)"]
    RT --> E3["... 其余 6 个被选中专家 ..."]
    RT -. "其余 248 个专家本轮跳过" .-> SKIP["不参与计算"]
    SH --> SUM["加权求和输出 y = Shared(x) + Σ gi · Ei(x)"]
    E1 --> SUM
    E2 --> SUM
    E3 --> SUM
```

这样一来，模型同时拿到了两个过去互相冲突的好处：靠 671B 总参数量装下海量知识容量，同时把单个 Token 的计算量压到 37B 级别。

## MoE 的第一笔账：为什么“计算很轻，显存和带宽却很重”？

虽然单 Token 计算量只有 37B，但 MoE 在推理部署时的资源特征，和真正的 37B 稠密模型完全不是一回事。把两者的资源账并排放在一起，差距立刻显现：

| 对比维度 | 37B 稠密模型（Dense） | 671B-A37B MoE（DeepSeek-V3 口径） |
|---|---|---|
| **单 Token 计算量** | 约 37B 激活参数 | 约 37B 激活参数（两者接近） |
| **常驻权重显存（FP8/INT8 估算）** | 约 37 GB（单张 80 GB 卡轻松放下） | 约 670 GB（必须多卡甚至多机存放） |
| **Batch = 1 时每步读权重** | 读 37 GB | 读约 37 GB（仅读被激活的 8 个专家） |
| **Batch = 32 时每步读权重** | **依然只读 37 GB**（权重复用 32 次） | 32 × 8 = 256 次命中，**几乎唤醒全部 256 个专家**，权重读取量暴涨到接近 670 GB |

最后一行是新手最容易忽略的关键直觉。在稠密模型里，把 Decode 批量从 1 加到 32，读进显卡的权重总量完全不变，32 条请求共用同一遍权重读取，带宽利用率直接翻 32 倍。

但在 256 专家、Top-8 的 MoE 模型里，**不同请求选中的专家各不相同**。当批量从 1 涨到 32 时，32 个 Token 一共要发起 `32 × 8 = 256` 次专家访问，大概率会把绝大多数专家全部叫醒。结果显存带宽要扛着把几百 GB 的专家权重全搬一遍，可平均分到每个专家头上的 Token 却只有区区 **1 个**！

```mermaid
flowchart LR
    subgraph DENSE["37B 稠密模型（Batch = 32）"]
        D1["32 个 Token"] --> D2["共用 1 套 37B 权重<br/>每份权重复用 32 次，算力利用率高"]
    end

    subgraph MOE["256 专家 Top-8 MoE（Batch = 32）"]
        M1["32 个 Token × Top-8 = 256 次路由"] --> M2["散落到 256 个不同专家<br/>几乎读完 671B 权重，每专家平均仅算 1 个 Token"]
    end
```

这笔账直接决定了 MoE 推理的三个工程主战场：**多卡专家并行（EP）**、**GroupedMatmul 算子优化**，以及**凑大有效批量 \(M_e\)**。

## 多卡专家并行（EP）：一次 MoE 前向里的两趟 All-to-All 快递

既然 671B 权重单卡塞不下，部署 MoE 最自然的切分方式就是 **Expert Parallelism（EP，专家并行）**：把 256 个专家均匀分摊到多张卡上，每张卡只存自己负责的那一部分专家权重（例如 EP = 8 时每卡存 32 个专家，EP = 32 时每卡存 8 个专家；关于 TP、DP、EP 整体分工见 [模型怎样跨多卡运行](../distributed/why-large-models-need-multi-card-tp-dp-ep.md)）。

专家分散在不同卡上之后，一条 Token 在跑完本地 Attention、经过 Router 选出 8 个目标专家时，会发现其中 7 个专家根本不在自己这张卡上。于是每一层 MoE 推理都必须走完一个固定的四步流水线：

1. **Router 选专家与本地打包**：每张卡算出本地每个 Token 要去哪 8 个专家，按目标卡（Target Rank）把 Token 向量分组打包。
2. **All-to-All Dispatch（跨卡发件）**：所有卡同时把各自的 Token 发往对应专家所在的卡，同时接收别的卡发给本地专家的 Token。因为任意两张卡之间都可能需要互发数据，这种多对多通信就是 **All-to-All**。
3. **本地专家计算（Local Expert FFN）**：每张卡拿到发来的全部 Token，用本地常驻的专家权重把 FFN 算完。
4. **All-to-All Combine（跨卡回件与加权汇总）**：算完的结果再通过一次 All-to-All 寄回每个 Token 原本的出发卡，按 Router 权重 \(g_i\) 加权求和，再叠加上共享专家的输出，继续进入下一层。

```mermaid
flowchart LR
    R0["1. 本地 Attention + Router<br/>决定每个 Token 去哪 8 个专家"] --> DISP["2. All-to-All Dispatch<br/>跨卡把 Token 寄给目标专家所在卡"]
    DISP --> COMP["3. Local Experts 计算<br/>每张卡用本地专家算出 FFN 结果"]
    COMP --> COMB["4. All-to-All Combine<br/>把结果寄回原卡并加权求和"]
```

在标准训练或大 Prefill 场景里，单次传输的数据包很大，常规的 NCCL / HCCL AllToAll 就能跑满带宽。可到了 **Decode 阶段**，每张卡发给每张目标卡的数据可能只有寥寥几个 Token（几 KB 到几十 KB），常规集合通信的握手、元信息交换和内核启动开销瞬间盖过了传输本身。

这就是为什么 DeepSeek 专门开源了 **DeepEP**（而在昇腾上也有对应的 DeepEP 适配与通算融合 MC2 方案）：它们提前分配好固定的通信缓冲区（这也是为什么在 SGLang 里经常要按验证宽度手算 DeepEP 派发容量，见 [每卡 96 条请求，DeepEP 派发容量为什么要配到 480？](../performance/sglang-deepep-dispatch-capacity-96-to-480.md)），并用极低延迟的点对点或单边通信把小包发件、回件和本地计算尽可能重叠起来。

## 为什么不能直接用普通 `MatMul`？GroupedMatmul 与“小 \(M_e\) 瓶颈”

Token 通过 Dispatch 寄到了目标卡，现在看本地计算这一步。假设 Rank 0 上驻留着 32 个专家，本轮一共收到 160 个 Token，但分到每个专家头上的数量完全不均匀：

- 专家 #0 分到 **11** 个 Token；
- 专家 #1 分到 **2** 个 Token；
- 专家 #2 分到 **0** 个 Token；
- 专家 #3 分到 **19** 个 Token……

如果用最直白的写法，写一个 `for` 循环依次调用 32 次普通 `MatMul` 算子，马上会撞上两堵墙：第一，循环发射 32 次小算子会引入严重的 CPU 发射开销；第二，像专家 #1 只有 2 个 Token，单独跑一次 `MatMul` 连显卡上百分之一的算力核心都喂不饱，大量计算单元全部闲置。

推理引擎的解法是 **GroupedMatmul（分组矩阵乘法）**：先按专家编号把这 160 个 Token 紧凑排成一整块连续内存，再附带一个极短的偏移数组 `group_list = [11, 13, 13, 32, ...]` 告诉算子“每个专家的数据从哪一行到哪一行”。随后 CPU **只发射 1 次 GroupedMatmul 融合算子**，GPU / NPU 内部把 32 个大小不一的 `[M_e, K] × [K, N]` 子矩阵自动切块，同时铺满整张卡的所有计算核心并行算完。

```mermaid
flowchart TD
    TOK["Dispatch 收到的 160 个 Token<br/>（专家 #0 有 11 个，#1 有 2 个，#2 有 0 个，#3 有 19 个...）"]
    TOK --> BAD["朴素写法：for 循环跑 32 次小 MatMul<br/>发射开销大 + 单个小矩阵喂不饱硬件核心"]
    TOK --> GOOD["GroupedMatmul：Token 紧凑排布 + group_list 偏移表<br/>仅发射 1 次 Kernel，32 个变长子矩阵同时铺满全部算力核心"]
```

但即便用上了 GroupedMatmul，Decode 阶段依然绕不开一个核心瓶颈：**单个专家分到的有效 Token 数 \(M_e\) 太小了**。

只要 \(M_e\) 停留在 1、2、4 这种个位数级别，每个子矩阵乘法本质上还是“向量乘矩阵”，硬件依然卡在从 HBM 读取专家权重的带宽上，矩阵计算单元（Tensor Core / Cube Unit）根本吃不满。为了把每个专家的 \(M_e\) 尽量拉大，现代大模型推理栈发展出了三条互相配合的工程路线：

1. **大并发 DP Attention + 大 EP 汇流**：让 8 张、16 张甚至 32 张卡在 Attention 阶段各自独立跑不同请求（DP），到了 MoE 阶段再把所有卡上的 Token 汇集到同一个大 EP 通信组里。原来每卡 32 条请求只有 256 次命中，32 张卡汇流后变成 `32 × 256 = 8,192` 次命中，平均每专家 \(M_e\) 立刻从 1 拉升到 **32**！
2. **投机解码（MTP / EAGLE / DSpark）**：每条请求在 Verify 阶段不再只送 1 个 Token，而是一次送 \(1 + \gamma\) 个候选 Token（比如 \(\gamma = 4\) 时送 5 个），直接把进入 MoE 的总行数原地放大 5 倍（详见 [什么是投机解码](../speculative-decoding/what-is-speculative-decoding.md)）。
3. **通算融合（如 MegaMoE / MC2）**：把 Dispatch、GroupedMatmul 和 Combine 揉进融合算子或片上流水线里，减少小 \(M_e\) 场景下频繁往返 HBM 读写中间结果的固定开销（详见 [Decode 一次只生成一个 token，MegaMoE 为什么还能加速？](../performance/deepseek-v41-flash-megamoe-decode.md)）。

```mermaid
flowchart LR
    PROB["核心瓶颈：Decode 阶段单专家行数 Me 太小<br/>读权重多、计算少，算力核心吃不满"]
    PROB --> W1["路线 1：DP Attention + 大 EP 汇流<br/>把多张卡的请求汇到一起放大总 Token 数"]
    PROB --> W2["路线 2：投机解码（MTP / DSpark）<br/>单条请求一次验证 1+γ 个位置，行数翻倍"]
    PROB --> W3["路线 3：通算融合（MegaMoE / MC2）<br/>融合 Dispatch / GEMM / Combine 省掉中间访存"]
```

## 为什么 MoE 天生会遇到“热点专家木桶效应”？

假设我们已经通过大并发把平均每专家的 \(M_e\) 拉到了 8，是不是就天下太平了？并不是。

真实线上请求从来不是均匀分布的。如果这一分钟大量用户都在问代码题或数学题，Router 就会疯狂点名那几个擅长代码或数学的“热门专家”。结果同样是 8 张卡：

- Rank 0 上恰好挤着 3 个热门专家，本轮一共收到 **280 个 Token**；
- Rank 1 到 Rank 7 上的专家比较冷门，每张卡只收到 **40 到 60 个 Token**。

别忘了前面讲过的第四步：**All-to-All Combine 是一个多卡同步点**。哪怕另外 7 张卡 0.3 毫秒就算完了，它们也必须全部干等 Rank 0 花 1.5 毫秒把那 280 个 Token 算完，才能一起进入下一层。整台集群的速度，被最忙的那一张卡死死按住。

```mermaid
flowchart LR
    R0["Rank 0（含热门专家）<br/>收到 280 tok → 计算 1.5 ms（决定整轮耗时）"] --> SYNC["All-to-All Combine<br/>多卡同步栅栏"]
    R1["Rank 1（普通专家）<br/>收到 50 tok → 计算 0.3 ms → 干等 1.2 ms"] --> SYNC
    R2["Rank 2 ~ 7（普通专家）<br/>收到 45 tok → 计算 0.3 ms → 干等 1.2 ms"] --> SYNC
    SYNC --> FIX["解法：EPLB（专家负载均衡）<br/>给热门专家配冗余副本分摊流量，冷热动态重排"]
```

这正是 **EPLB（Expert Parallelism Load Balancer，专家并行负载均衡）** 诞生的原因：通过给热门逻辑专家多配几个物理副本、把它们分散放到不同的卡上，并在运行期根据热点变化动态搬移专家权重，把最忙那张卡的峰值压下去（完整零基础图解见 [什么是 EPLB 和动态 EPLB？](../distributed/what-is-eplb-and-dynamic-eplb.md)）。

## 全景串联：MoE 推理优化地图与新手 4 大误区

把整篇文章涉及的所有环节拼成一张全景图，你以后再看到任何 MoE 推理优化名词，都能立刻放回它该在的位置：

```mermaid
flowchart TD
    MOE["MoE 模型推理四大工程挑战"]
    MOE --> C1["挑战 1：全量权重巨大（如 671B）<br/>解法：EP 跨卡切分 + FP8 / W8A8 / FP4 量化"]
    MOE --> C2["挑战 2：每层两趟跨卡 All-to-All<br/>解法：DeepEP / MC2 低延迟通信 + 通信计算重叠"]
    MOE --> C3["挑战 3：Decode 小 Me 吃不满算力<br/>解法：GroupedMatmul + DP/EP 汇流 + 投机解码 + MegaMoE"]
    MOE --> C4["挑战 4：热门专家倾斜导致慢卡木桶<br/>解法：静态与动态 EPLB 冗余副本与热迁移"]
```

最后收拢四个新手最容易踩的认识误区：

1. **以为“激活参数只有 37B，显存就能按 37B 稠密模型配”**：激活参数决定的是单 Token 计算量，但因为你无法预知下一个 Token 会选中哪个专家，全量 671B 权重必须全部常驻显存。
2. **以为“MoE 推理在任何并发下都一定比同激活参数的稠密模型快”**：在极低并发（比如 Batch = 1~4）时，MoE 多出了 Router 打分、两趟跨卡 All-to-All 通信以及零碎的 GroupedMatmul，单请求延迟反而可能不如同激活参数的稠密模型；MoE 真正的威力在于用接近小模型的算力成本换取超大模型的知识容量，并在中高并发下释放高吞吐。
3. **以为“GroupedMatmul 是把所有专家拼成一次普通大矩阵乘法”**：每个专家拥有各自独立的权重矩阵，数学上不能拼成单一矩阵；GroupedMatmul 做的是在**单次 Kernel 启动内**，把多个变长子矩阵乘法并行调度到整张卡的计算核心上。
4. **以为“每张卡收到的总 Token 数相等，耗时就一定相等”**：哪怕两张卡都收到 200 个 Token，如果卡 A 的 200 个 Token 集中在 2 个专家里（每专家 100 行），卡 B 分散在 32 个专家里（每专家 6 行），两者的 GroupedMatmul 效率、尾块对齐和计算耗时依然会有明显差异（实测分析见 [计数相同仍有慢端](../performance/moe-equal-token-counts-unequal-latency.md)）。

## 下一步怎么接着读

如果你已经把 MoE 推理从 Router 到 GroupedMatmul 和 All-to-All 的全链路理顺了，可以按兴趣顺着本站专题继续深入：

- **看 MoE 负载均衡零基础入门与完整专题**：读 [什么是 EPLB 和动态 EPLB？](../distributed/what-is-eplb-and-dynamic-eplb.md)。
- **看真实引擎里的 MoE 源码实现**：读 [DeepSeek-V4 MoE 与 Expert Parallel 源码解析](../sglang/deepseek-v4-moe-source-analysis.md)。
- **看 Ascend 上的 DeepEP 与 MegaMoE 实战**：读 [Decode 一次只生成一个 token，MegaMoE 为什么还能加速？](../performance/deepseek-v41-flash-megamoe-decode.md) 和 [每卡 96 条请求，DeepEP 派发容量为什么要配到 480？](../performance/sglang-deepep-dispatch-capacity-96-to-480.md)。

## 参考资料

- DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024（说明 671B 总参数 / 37B 激活参数、256 路由专家 + 1 共享专家、Top-8 路由与无辅助损失负载均衡）。
- DeepSeek-AI, *DeepEP: An Efficient Expert-Parallel Communication Library* & *DeepGEMM*, 2025（说明稀疏 MoE 场景下的低延迟 All-to-All Dispatch / Combine 与分组矩阵乘法优化）。

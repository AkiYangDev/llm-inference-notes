# 读懂 DeepSeek 线上推理部署 Q&A：155 万亿 token/天背后的架构、存储与调度账本

单个集群每天处理 **155 万亿 tokens**，即便按夜间闲时折扣价结算，Ascend 950DT（950DT-PC16 UBL128）每张卡每小时仍能创造 **\$17.6** 收入，NVIDIA SM100 达到 **\$47.5**。

这两组数字出自 DeepSeek 随开源推理框架 `DeepInfer` 一同发布的线上部署说明（[doc/inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md)）。全文虽然只有 374 行问答，却罕见地摊开了超大规模线上推理集群最真实的工程账：约 100 PiB 的 3FS SSD 前缀缓存为什么对 Agent 保留 72 小时、对 Chatbot 保留 7 天；为什么 Prefill 宁可用 2–8 卡小分组、Decode 却尽量拉满 64–128 卡；为什么离线压测跑得满，线上做到离线基准的 80% 就已经非常不易；以及 64 张卡绑在同一个通信域里，真坏掉一张卡该怎么救急。

原文档是面向有大规模部署经验的团队写的，不少回答三两句带过，第一次接触分布式推理的读者很容易卡在术语和缩写里。这篇笔记基于固定版本 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`（结合官方 [architecture_overview.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/architecture_overview.png)、[wide_ep_decode_pareto.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/wide_ep_decode_pareto.png) 与集群拓扑源码），把整份 Q&A 的核心设计拆成 6 笔工程账、配 7 张机制图讲清楚。如果你刚接触推理容量规划，可以先搭配阅读同目录的[《大模型推理压测与容量规划入门》](llm-benchmark-and-capacity-planning-primer.md)；如果想深入 Ascend 950DT 的源码细节与 SGLang 对照，可续读[《DeepInfer 的 Ascend 950DT 源码拆解》](deepinfer-ascend-950dt-to-sglang-porting-analysis.md)。

## 一、集群骨架：为什么拆成 E / P / D 加独立存储，还要区分小 EP 和大 EP

DeepSeek-V4.1-Flash 推理系统从立项起就钉死了三条硬约束（见 [Q&A L7-L15](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L7-L15)）：支持多厂商加速卡（目前覆盖 NVIDIA SM100 与华为 Ascend 950）、围绕市面常规硬件组织计算（普通 8 卡机跑 Prefill，64–128 卡超节点跑 Decode）、把上下文 KV Cache 保留超过 72 小时以尽量省掉重复计算。后面所有看似复杂的架构决定，几乎都能倒推回这三条前提。

### 1.1 一条请求走完整个集群要经过哪些环节

大模型推理天然分为三个负载特征完全不同的阶段。如果用户输入带了图片，得先用 **Vision Encoder（E，视觉编码器）** 把图像像素转成视觉特征向量；接着进入 **Prefill（P，首字预填充）**，把整段提示词一口气并行算完、产出第一个输出 token 并生成历史 KV Cache；最后进入 **Decode（D，逐字解码）**，每一步只新吐几个 token，却要反复读取前面攒下的全部 KV Cache 和模型权重。

把这三件事混在同一批机器上跑，最直接的麻烦是互相抢资源：一条 10 万字长文档的 Prefill 冲进来，会把同机正在流畅吐字的 Decode 请求瞬间卡顿。因此 DeepSeek 在生产上采用 **E / P / D 完全分离 + 独立 3FS 存储集群** 的形态，请求控制流与 KV Cache 数据流按不同路径流转。

[![DeepSeek-V4.1-Flash 线上推理系统全景：E/P/D 分离与独立 3FS KV 存储](../../assets/deepseek-production-inference-deployment-qa-explained/01-epd-cluster-architecture.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/01-epd-cluster-architecture.svg)

*图 1　DeepSeek-V4.1-Flash 线上推理集群全链路示意（依据官方 architecture_overview.png 与 Q&A 整理）：黑色细线为请求控制流，蓝色粗线为 KV Cache 数据流。*

顺着图 1 走一遍，一条线上请求的完整生命周期非常清晰。用户的 HTTP/JSON 请求先进入用 Rust 编写的 **DeepSeek Recipe**，在这里完成多协议统一转换和分词，变成纯 token ID 列表和采样参数交给 **Entrypoint**。Entrypoint 先查前缀缓存命中了多长，再把请求交给 **Prefill 负载均衡器**；如果请求带图片，Prefill 集群会通过 **Vision Encoder 负载均衡器** 把图甩给单卡部署、可用更便宜芯片的视觉编码集群，拿到视觉特征后再继续算 Prefill。Prefill 算完后，通过 **Decode 负载均衡器** 选定目标 Decode 实例，并把算好的 KV Cache 直接发过去；Decode 逐字生成的结果沿着右路返回 Entrypoint 和 DeepSeek Recipe，流式吐给用户，同时把新生成的 KV 异步写回底部的 **3FS 共享存储集群**，供后续请求复用。

### 1.2 为什么 Prefill 用最小 EP（2–8），Decode 却要拉满 Wide-EP（64–128）

DeepSeek-V4.1-Flash 是混合专家（MoE）模型，每层藏着几百个路由专家（基准图里是 384 个原始专家），但每个 token 只会激活其中极少数几个。**专家并行（EP，Expert Parallelism）** 的思路很直白：把这 384 个专家均摊到多张卡上，每张卡只存自己那一份；同时 Attention 部分采用 **数据并行（DP，#DP = #EP）**，每张卡各自处理不同请求的注意力，到了 MoE 层再通过高速互联把 token 发往对应专家所在的卡。

这里有一个新手最容易困惑的问题：同样是 MoE，为什么 Q&A 明确建议 **Prefill 用显存允许范围内的最小 EP（EP2–8），Decode 却要尽量用最大的 Wide-EP（EP64–128）**？

原因藏在“每张卡每一步到底搬了多少专家权重”这笔带宽账里。Decode 阶段每次只为每条请求生成寥寥几个 token，单卡上的激活 token 数很少，GPU/NPU 的矩阵计算单元远没吃饱，性能死死卡在“把本卡存放的所有专家权重从 HBM 显存读进片上计算单元”的显存带宽上。拿官方基准里的 384 个原始专家算一笔账：如果只开 `EP8`（加 32 个冗余专家共 416 个），每张卡得背 **52 个专家**；一旦拉到 `EP64`（加 64 个冗余专家共 448 个），每张卡只背 **7 个专家**。同样跑一步 Decode，每张卡需要从显存里搬出来的专家权重瞬间砍掉七分之六，同时把 64 张卡的 token 汇总到这 7 个专家上，单个专家收到的批量也变大，矩阵乘效率顺带拉高。

[![EP64DP64 与 EP8DP8 在 128K 上下文下的 Decode Pareto 曲线对比](../../assets/deepseek-production-inference-deployment-qa-explained/02-wide-ep-pareto-ep64-vs-ep8.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/02-wide-ep-pareto-ep64-vs-ep8.svg)

*图 2　依据 DeepInfer 官方 [wide_ep_decode_pareto.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/wide_ep_decode_pareto.png) 读数重绘的 128K Decode Pareto 对照（`nextn=3` 固定 75% 接受率即 `τ=3.25`）。*

把图 2 的坐标读数列成表格，Wide-EP 的收益边界会更直观（坐标按原图轴刻度像素反推，单用户速度精度约 ±0.5 tps，单卡吞吐精度约 ±50 tps）：

| 单卡并发（req/rank） | EP8DP8（384+32 专家） | EP64DP64（384+64 专家） | EP64 相对 EP8 增速 |
| ---: | :--- | :--- | ---: |
| `8` | 238.5 tps/人，1,880 tps/卡 | **325.4 tps/人，2,610 tps/卡** | **+36.4%** |
| `16` | 230.1 tps/人，3,670 tps/卡 | **314.6 tps/人，5,020 tps/卡** | **+36.7%** |
| `32` | 220.1 tps/人，7,010 tps/卡 | **297.3 tps/人，9,480 tps/卡** | **+35.1%** |
| `64` | 197.7 tps/人，12,640 tps/卡 | **246.4 tps/人，15,700 tps/卡** | **+24.6%** |
| `128` | 150.1 tps/人，19,150 tps/卡 | **178.5 tps/人，22,790 tps/卡** | **+18.9%** |
| `256` | 97.7 tps/人，24,870 tps/卡 | **103.1 tps/人，26,280 tps/卡** | **+5.5%** |

看表就能明白两件事。在中低并发（每卡 8 到 64 条请求，正好覆盖真实线上兼顾吐字速度的区间），`EP64` 比 `EP8` 快出 **25% 到 37%**；而当并发冲到 256，两者的差距迅速收窄到 **+5.5%**。Q&A 里专门解释过这一现象（[L293-L297](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L293-L297)）：扩 EP 的本质是提高算术强度、摆脱显存带宽瓶颈；一旦并发大到算力本身吃满、不再卡带宽，继续放大 EP 只会增加跨卡通信和同步开销。此外，如果一个超节点内把 NVLink 切给多个独立小作业共用，作业之间会互相抢互联带宽拖慢速度，直接把整台 64 卡超节点划给一个 EP 组还能避开域内干扰。

Prefill 则恰好相反。Prefill 一步就能喂进几千上万个 token，每个专家原本就已经吃得很饱，不存在“单专家批量太小”的问题；强行拉大 EP 反而会把更多张卡绑在同一个同步屏障里，既增大跨卡通信量，又让最慢那张卡更容易拖垮全组。所以只要显存装得下，Prefill 越小越好（普通 8 卡机内跑 EP2–8 即可）。

### 1.3 为什么不用 TP 和 CP，以及跨机房、Engram 与最小部署单元

在并行策略上，Q&A 还给出了四个很务实的工程取舍（[L53-L98](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L53-L98)）。

第一是**目前关闭张量并行（TP）和上下文并行（CP）**。TP 每一层都要做高频率的集合通信，只要单卡显存装得下模型、且延迟达标就没必要开。CP 把一条超长序列切给多张卡一起算 Prefill，确实能压低长尾 TTFT，还能省掉原本复杂的 DP 负载均衡；但实测端到端会比纯 DP 慢最多 **5%**，还会把 MoE 的专家负载均衡搞差（一条序列切开后，各卡发给专家的分布更容易偏斜），加上额外核函数与 CPU 调度开销，而 V4.1 即使整条请求完全未命中缓存，尾延迟也已经能接受，所以线上暂不启用 CP。

第二是**最小高效部署单元是 64 卡 Prefill + 64 卡 Decode**。技术上 1 个 P 实例配 1 个 D 实例就能跑起来，但线上实际所需的 P 与 D 卡数配比接近 **1:1**，而 Decode 为了吃到 Wide-EP 收益推荐 EP64 起步，凑在一起最低高效单元就是 64P + 64D。与此同时，DeepSeek 把训练集群和推理集群放在同一套平台上统一管理，白天流量高峰和夜间低谷之间可以动态调拨卡数。

第三是 **Engram 静态词表使用独立并行组（ENP）**。Engram 可以理解为一张挂在模型外侧的超大容量静态词表，按词表维度切分：Prefill 用 `ENP8`，Decode 的 `ENP` 大小直接等于 `DP/EP`。在 NVIDIA GPU 上，这张大词表根本不占宝贵的 HBM 显存，而是每张卡只把属于自己的 `1/ENP` 切片放在本机主机内存里，并注册为 RDMA 可读；每步前向刚开始，设备端核函数发出单边 RDMA 读，让网卡在后台把查到的极少几行搬进显存，体积很小的缩放系数（scale）则留在显存里走 NVLink 传。但在 Ascend NPU 上，DeepInfer 目前还没支持 Engram 的主机卸载，只能整张常驻 NPU 显存。

第四是**跨机房拆 P 和 D 技术可行，但现实得防“挖断光纤”**。得益于 V4.1-Flash 极高的 KV 压缩率，每 8 张卡只需预留约 **400 Gbps** 互联带宽，就能把 Prefill 和 Decode 拆到两个机房跑；不过跨机房链路容易受市政施工挖断光纤等意外影响，DeepSeek 线上实际部署在**不同但彼此紧邻的数据中心**之间，在扩场地和控故障面之间折中。

## 二、四套负载均衡器：为什么离线能跑满，线上做到 80% 就已经很难

实验室离线跑基准，所有请求长度整齐、步调一致、没有突发流量，硬件利用率很容易顶到天花板。到了真实线上，有的用户只问一句“你好”，有的 Agent 一次丢进来 15 万字代码库，长度和到达节奏全在剧烈波动。Q&A 里给了一个很坦诚的线上数字（[L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L155)）：哪怕配齐了四套专用负载均衡器，真实线上也大约只能达到完美离线基准的 **80%**。

### 2.1 为什么 Prefill 让引擎自己“拉活”，Decode 却要全局“派活”

初看 Q&A 很容易觉得奇怪：为什么 Prefill 负载均衡器让引擎主动去**拉取（Pull）**请求，而 Decode 负载均衡器却由中央调度器主动往下**派发（Push）**？把两边的执行周期画在一起，区别立刻清楚。

[![为什么 Prefill 用引擎主动拉取（Pull），Decode 却用均衡器全局派发（Push）](../../assets/deepseek-production-inference-deployment-qa-explained/03-prefill-pull-vs-decode-push.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/03-prefill-pull-vs-decode-push.svg)

*图 3　Prefill 侧主动拉取（含四档分桶与时间预算动态 Chunk）与 Decode 侧全局双维度派发机制对比。*

Prefill 的单步耗时相对短、算完一批立刻交接，最怕的是“上一步算完，下一批还没准备好，卡空转等 CPU 组 batch”。而且由于后文要讲的 3FS 共享存储让**任意一台 Prefill 机器都能命中任意前缀**，根本不需要把同一用户的请求硬粘到同一台机上（无前缀亲和路由）。因此 Prefill 分为三层配合（[L135-L160](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L135-L160)）：

先按总上下文长度把请求分成 **4 个档位池子**（`<16K`、`16–64K`、`64–256K` 和 `≥256K`），每轮根据上一轮各档的计算配额需求占比动态重分引擎数，避免超长文档把短请求全堵死。接着，每台 Prefill 引擎盯着自己当前这一步还剩多少时间：当剩余时间刚好够把下一批请求拉过来、做好数据准备时，引擎主动伸手去拉一批，让“拉取与准备”完全重叠进“当前步计算”，算完无缝切下一步，既拉满利用率又压低首字等待。

拉到单机内部后，请求先交给当前负载配额最轻的 DP rank。更细的一手在于**不按固定 token 上限切分 Chunk，而是按纳秒级时间预算反解**。因为注意力耗时和“已缓存历史前缀长度 `c`”密切相关，同样算 4,096 个新 token，带着 100K 历史前缀的卡耗时远大于只带 4K 前缀的卡。DeepInfer 用一个拟合好的二次耗时模型 `cost(q, c)`（`q` 是本步新算的 token 数，`c` 是已有前缀长度），在不超过 32,768 token 上限的前提下反解出刚好填满时间预算 `compute_quota_limit` 的最大 `q`，再在 DP 组内做一次 `AllReduce MIN` 对齐预算，把快卡干等慢卡的气泡压到最低。

Decode 的情况截然不同。一条请求一旦落到某台 Decode 机器，就要在那里一直驻留几百甚至上千步直到吐完最后一个字，无法像 Prefill 那样“算完一步随时换下家”。单台 Decode 机器看不到整个集群其他机器忙不忙，如果各拉各的，很容易出现有的机器并发堆满、有的机器全是长上下文。所以必须由 **Decode 负载均衡器**站在全局视角统一派发：它持续收集所有 Decode 实例的**运行请求条数**（决定 batch 大小）和**总 KV 长度**（决定注意力计算和显存带宽耗时），算出全局均值，再按“短长搭配”的启发式规则派活，把短请求发给“并发条数少、但已有总 KV 很长”的卡补足批量，把长请求发给“总 KV 最小”的卡分摊注意力压力，让每张卡尽量向双维均值靠拢。

至于多模态的 **Vision Encoder 负载均衡器**（[L149-L152](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L149-L152)）则刻意做得很轻：Prefill 机器先随机挑一台装满单卡视觉编码器的机器，再把图片交给那台机器上当前在途图像块（patch）总数最少的 GPU，patch 数直接由 `(width / patch_size) × (height / patch_size)` 算出来，简单准确。

### 2.2 MoE 专家负载均衡（EPLB）：Prefill 和 Decode 为什么配了两套参数

解决了跨卡的请求均衡，MoE 内部还有一层不均衡：有些“热门专家”收到的 token 比冷门专家多出几倍，导致存放热门专家的那张卡变成全组木桶短板。**EPLB（专家并行负载均衡）** 的办法是给每张卡多留几个冗余专家槽位，用来多放几份热门专家的副本，定期统计过去 `N` 步各专家的真实热度，每隔 `M` 步重新规划布局，再通过高速互联（如 NVLink `symm_mem` 或 Ascend UDMA）把权重挪到位。

Q&A 披露了 Prefill 和 Decode 线上实测的 EPLB 参数与均衡度（[L123-L132](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L123-L132)），把两组数字并排看就能读出背后的节奏差异：

| 参数项 | Prefill EPLB | Decode EPLB | 差异原因 |
| :--- | :--- | :--- | :--- |
| 每卡起始冗余专家数 | **4 个**（向上凑整为 `ep_size` 倍数） | **1 个**（如 EP64 凑整后每卡共 7 专家，不含共享专家） | Prefill EP 小（2–8）、步计算重，多留副本收益高且显存宽裕；Decode EP 大（64）、每卡原本只背 6 个专家，多加 1 个冗余就已经占掉 1/7 权重读带宽 |
| 热度统计窗口 | 最近 **100 步** | 最近 **1,000 步** | Prefill 每步吃进几万个 token，100 步的样本量已足够反映热点；Decode 每步 token 数少，需要更长窗口攒够统计置信度 |
| 重排迁移周期 | 每 **1,000 步** 一次 | 每 **10,000 步** 一次 | Decode 每步只有十几毫秒，10,000 步折合数分钟，避免频繁搬权重干扰低延迟吐字 |
| 实测 `moe_lb`（最慢卡 / 均值） | **1.074**（EP4DP4）/ **1.045**（EP2DP2） | **1.090**（EP64） | 越接近 1.0 越均衡；64 卡大域能压到 1.09 已经非常紧 |

## 三、100 PiB 3FS 共享缓存：怎么用廉价 SSD 撑起 72 小时到 7 天的上下文复用

长上下文对话和 Agent 编程有一个共同特点：前几万个 token 往往反复出现（系统提示词、代码仓库文件、多轮对话历史）。如果每次请求都重算一遍 Prefill，算力全浪费在重复劳动上。DeepSeek 在 KV Cache 存储上做了一系列非常反直觉、却极度贴合大规模运维现实的选择（[L99-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L99-L246)）。

### 3.1 为什么把块级 KV 放进独立 3FS，而不是优先做本机分级缓存或 CXL L2

直觉上，把热 KV 缓存在计算节点自己的内存或本地 NVMe 盘里读取更快。但 DeepSeek 却把全部**块级主 KV（Main KV + Indexer K）**直接存进了独立的 **3FS 分布式文件存储集群**，根本不放在计算节点本机内存里。

[![三类 KV Cache 存储介质、3FS 10+2 纠删码并发读与三段重叠加载](../../assets/deepseek-production-inference-deployment-qa-explained/04-three-tier-kv-and-3fs-ec.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/04-three-tier-kv-and-3fs-ec.svg)

*图 4　三类 KV Cache 的介质切分、3FS 10+2 纠删码抗尾延迟读取，以及前缀查重 / 异步拉取 / GDR 换入三段流水。*

这个决定背后有三笔很实在的架构账。第一，一旦用了本机分层缓存，路由器为了命中缓存就得把同一个用户的请求死死绑定到上次那台计算节点上（前缀亲和路由），这会直接和负载均衡打架，热点用户扎堆的机器被压爆，旁边的机器闲着帮不上忙。改用全集群共享的 3FS 后，**任何一台 Prefill 机器都能平等命中任何前缀**，路由只管找最闲的机器就行。第二，计算节点和存储节点可以独立扩缩容。第三，线上**计算节点的故障率比存储节点高出一个数量级以上**，把缓存放在独立存储层，单台计算节点宕机不会连带把宝贵的前缀缓存一起清零。

这套 3FS 缓存集群的硬件账同样非常清晰：总容量约 **100 PiB SSD**，按线上 GPU 折算大约是 **每张线上 GPU 对应 14.4 TB 逻辑存储容量**（物理容量因纠删码冗余还要更大）。标准单台存储服务器配 **20 块 30.73 TB SSD**，单机提供至少 **40 GB/s 读带宽、5 GB/s 写带宽**，且能留存 24 小时以上的数据量，整体随推理集群规模线性横向扩展。

为了同时扛住硬件故障和网络尾延迟，3FS 采用 **10+2 纠删码（Erasure Coding）**：每个数据块切 10 份数据加 2 份校验，同组同时坏掉 2 台存储节点都不丢数据。读取策略也很直接：每次读同时向组内 11 台存储节点发请求，只要最快的任意 10 台返回结果就直接解码交付，天然把最慢那 1 台的磁盘或网络毛刺从关键路径上切掉。

为什么不顺便引入更快的 **CXL 集中式内存 L2 缓存**？Q&A 的回答非常冷静（[L203-L208](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L203-L208)）：第一，V4.1 的 KV 本身压得足够小，从 3FS SSD 读取的耗时已经能和请求排队、引擎前序计算重叠掉，换 CXL 对降 TTFT 帮助有限；第二，SSD 比 DRAM 便宜得多；CXL 唯一值得讨论的价值是挡掉一部分热写或一次性写入、延长 SSD 磨损寿命，目前线上并未采用。

在保留时长（TTL）上，DeepSeek 不在应用层 `kvcache-store` 里写过期逻辑，而是完全交给每台存储节点上的 3FS GC Worker 按 LRU 水位自动淘汰，并依据真实业务复用周期划出两条线：**Agent 流量保留 72 小时**，刚好完整跨过一个周末，让周一上班的开发者继续命中周五的工程上下文；**Chatbot 流量保留 7 天**，因为聊天流量的长尾命中特征更重，极少一部分高频 KV 会被反复读很多次，实测如果把 Chatbot 的 TTL 压到 3 天，整体缓存命中率会明显掉 **0.5%–1%**。

### 3.2 缓存读这么慢，怎么藏进推理时间里？

从远程 SSD 把几百 MB 的历史 KV 拉进显存听起来很慢，DeepSeek 把它拆成三步来消化（[L189-L202](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L189-L202)）：

第一步是**前缀匹配**。Entrypoint 向本地 `kvcache-store` 发起纯元数据的 Hash 链查重，算出精确的命中长度。这一步必须在路由之前做完，所以**无法隐藏**，只能靠纯元数据操作做到极轻。

第二步是**异步拉取**。一个独立的后台进程负责把命中的 KV 块从 3FS 拉进本机主机共享内存，这个过程完全和请求排队、引擎当前批次的计算并行重叠。

第三步是**逐层换入显存（Swap-in）**。引擎进程里的独立线程把共享内存里的 KV 逐层送进 HBM，与模型逐层前向计算重叠。这里藏着一个很接地气的硬件细节：常规 CUDA Copy Engine 在搬运大量细粒度 KV 块时性能不佳，如果改用计算核心去搬又会抢算力；DeepSeek 直接用 **GDR（GPUDirect RDMA）** 让 RDMA 网卡自己把数据灌满 PCIe 带宽送进 HBM，**既跑满带宽又不占一个计算核**。

此外，Decode 阶段本身不开启 KV 卸载（显存容量不是瓶颈，因此也没开 Hi-Sparse），但生成完的新 KV 依然采用 **write-back（异步写回）** 写进 3FS 以抬高后续命中率；写入失败不会报错打断推理引擎，但下次读取时会做严格的数据校验确保算不错。至于缓存版本兼容性，则由 `(部署配置, 模型权重, 用户组)` 三元组唯一标识，只要模型权重、块字节布局、分词器或影响数值的框架逻辑变了，旧缓存就自动失效，线上从不做存量缓存格式迁移。

### 3.3 滑动窗口 SWA KV 为什么只存本机内存，还偏要在 128-token 整数倍落盘

V4.1-Flash 除了长距离的块级稀疏 KV，还包含局部的 **滑动窗口注意力（SWA，窗口大小 128 tokens）**。SWA KV 有一个截然不同的特性：无论对话长到 10 万字还是 100 万字，只要保留**最后 128 个 token** 的窗口状态就够了，体积是个很小的定值。

按 Q&A 给出的数据手算一遍（[L215-L232](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L215-L232)）：需要持久化的 Encoder SWA 共 20 层，每层每个 token 采用 MXFP8 格式占 528 字节，每条请求存 134 个 token，算下来固定只有约 **1.42 MB**：

\[
20\text{ 层} \times 134\text{ tokens} \times 528\text{ B} = 1{,}415{,}040\text{ B} \approx 1.35\text{ MiB}
\]

正因为它体积微小、且丢了也能低成本重算，SWA KV 根本不进 3FS 磁盘，只以单副本留在产生它的那台机器的主机内存里。所有 Entrypoint 机器共同维护一个逻辑统一、按 key 分片的内存目录，记录每条 SWA 状态在哪台机器上；如果下次请求刚好调度到了另一台机器，就通过 **400G VLAN** 直接跨机拉过来。

它的存盘位置和补救机制里藏着两个关键数字：为什么非要存 **134 个 token**（而不是 128 个），又为什么只在 **128 的整数倍** 落盘？

[![SWA 滑动窗口 KV 的 128-token 存盘边界、缺失回退与有界重放](../../assets/deepseek-production-inference-deployment-qa-explained/05-swa-128-boundary-and-bounded-replay.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/05-swa-128-boundary-and-bounded-replay.svg)

*图 5　SWA KV 在 128 整数倍落盘、环形槽预留 6 位吸收投机越界，以及缺失时退回 128 token 局部重放与 Decoder 有界重放机制。*

答案就在图 5 的三个细节里（[L217-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L217-L246)）。首先，SWA 存在固定的 `StateBlock` 槽位里，里面切成两段：`[stored 区: 前 20 层 Encoder SWA]` 和 `[dropped 区: YOCO 消费层 SWA + C2 压缩边界累加器]`。由于 C2 压缩窗口天然对齐 128 的倍数，只要把存盘点卡死在 128 的整数倍，就完全不存在跨边界依赖，dropped 区可以直接扔掉不存。

其次，Decode 阶段开了投机解码，一步最多吐出好几个 token，跨过 128 整数倍边界时，实际停下的位置可能最多越界 **5 个 token**。槽位里的环形缓冲在 128 窗口之外多留了 **6 个空位（`128 + 6 = 134`）**，刚好把这最多 5 个 token 的越界全部兜住；请求结束时直接从设备副本区取出最近一次完整落下的 128 边界快照即可（Chunked Prefill 中途不落盘，只在最后一个 chunk 落盘）。

最后，如果本机内存重启把 SWA 弄丢了怎么办？得益于 **SWA 有界重放（Bounded Replay）**，这几乎不算事。给定长度 `L` 的输入，受 YOCO 截断要求限制，最大可命中长度封顶在 `L − 134`（留出 128 窗口 + 6 步回溯）。系统先查 3FS 块级 KV 拿到命中长度 `L1`（128 的倍数），再去内存目录查 `L1 − 128` 到 `L1` 区间有没有 SWA 状态：有，就直接命中 `L1`；没有，就只需**往回退 1 个块到 `L1 − 128`**，把退回的那 128 个 token 和未命中后缀合起来跑前向，且把注意力截断在这段内 `max(s, i − 127)` 到 `i`，只重建近似 SWA 状态，原本命中的块级 KV 原封不动、既不重算也不覆盖。

同一招还用在了 **Decoder 侧**：在 V4.1 的 YOCO 架构里，20 层 Decoder 的块级 KV 可以直接从最后一层 Encoder 投影出来，唯独 Decoder 自己的 SWA 窗口如果要严格精确恢复，得把末尾 `20 × 128 = 2,560` 个 token 全重跑一遍。改用有界重放后，每次 Prefill 只需在 Decoder 层重跑最后 128 个 token，结果只供本次 Decode 使用、不进前缀缓存，一刀把整个 Prefill 的总计算量砍掉将近一半。

## 四、把单卡算力榨干：FP4 精度边界、ZOS 异步调度与变长投机解码

集群骨架、均衡和缓存把请求和历史数据高效送到卡前之后，剩下的账就在单卡内部怎么把每一毫秒用到极致。

### 4.1 哪些地方用了 FP4，为什么开源内核和内部版端到端只差不到 5%

低精度最怕一刀切把精度压崩。Q&A 非常克制地列出了线上真正落到 **FP4** 的三处位置（[L269-L275](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L269-L275)）：主 KV Cache 用 per-16 `e4m3`（类似 NVFP4 但去掉了全局缩放系数）；稀疏检索用的 Indexer KV 用 per-32 `ue8m0` MXFP4；体积最大的 MoE 路由专家权重同样用 per-32 `ue8m0` MXFP4。而对精度更敏感的 SWA 滑动窗口 KV 则留在 8 位的 MXFP8。

至于大家很关心的“开源版内核库（DeepGEMM / FlashMLA）和 DeepSeek 内部版差多少”，官方给出了明确口径（[L287-L291](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L287-L291)）：整体基本一致，只在 Indexer 和 Mega 系列内核上略有差异；开源 FlashMLA 少了一项手调 SASS 汇编优化，导致 Decode 注意力核函数慢 **5%–10%**，摊到端到端服务性能上差距**不超过 5%**，开源出来的这套代码已非常接近线上真实性能。同时官方强调，在一个高速互联域（scale-up domain）内部，不管 EP 多大、batch 多小，融合算子 **Mega MoE** 都显著快于非融合 MoE，属于通用首选。

### 4.2 异步调度（ZOS）与 DSpark 变长验证：高并发多拿 5%–11% 吞吐的代价和边界

把 Decode 单步压进十几二十毫秒后，一个很容易被新手忽略的瓶颈会浮出水面：CPU 和 GPU/NPU 之间的“步间空等”。传统同步循环每一步按顺序跑 `schedule(N) → forward(N) → sample(N) → post-process(N)`，在后处理前必须等设备把采样结果同步回 CPU，这段时间昂贵的加速卡只能干坐着。

[![异步调度（ZOS）消除设备空等与 DSpark 变长验证吞吐增益](../../assets/deepseek-production-inference-deployment-qa-explained/06-zos-and-dspark-varlen-gain.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/06-zos-and-dspark-varlen-gain.svg)

*图 6　上：异步调度 ZOS 如何把 CPU 后处理藏进下一步前向；下：DSpark 置信度变长验证在 Open-PerfectBlend 上的实测吞吐增益。*

DeepInfer 默认开启 **异步调度（`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`，简称 ZOS）**，把执行顺序错开半拍（[L328-L337](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L328-L337)）：刚把第 `N` 步发射出去，CPU 不等结果，立刻跑 `schedule(N+1) → launch_forward(N+1)`，等设备忙着算第 `N+1` 步前向时，CPU 再回头做第 `N` 步的 `post-process(N)` 并紧接着发射 `launch_sample(N+1)`。这套重叠不只用在 Decode，Prefill 也一样：在途未算完的 Prefill chunk 会提前计入缓存长度用于调度和 KV 预留，最后一个 Prefill chunk 采出的首字和占位草稿 token 直接走设备端输入无缝交给第一步 Decode。

更巧妙的是 ZOS 和 **DSpark 变长投机解码**的配合（[L301-L325](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L301-L325)）。常规投机解码让小草稿模型每次统一猜 5 个 token，主模型一口气全验证；问题在于有的请求上下文确定性极高、5 个全中，有的请求发散性强、猜到第 2 个就注定被拒，把主模型宝贵的验证算力平均摊给低概率草稿非常浪费。DSpark 给草稿模型配了一个 **Confidence Head（置信度头）**，预测每个位置草稿的接受概率，再结合硬件吞吐曲线按期望接受率排序，只挑边际收益最高的前缀子集送去验证。

把 Q&A 公布的 Open-PerfectBlend 实测表整理出来，可以看到这条优化清晰的生效边界（EP64/DP64 基准折算）：

| 单卡并发（seqs/rank） | 固定 5 草稿平均验证长度 | 变长平均验证长度 | 固定 5 平均接受长度 | 变长平均接受长度 | 固定 5 估算吞吐（tok/s/卡） | 变长估算吞吐（tok/s/卡） | 变长相对固定 5 增益 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | 5.00 | 4.44 | 3.32 | 3.24 | 4,891 | 4,816 | **−1.5%** |
| `32` | 5.00 | 3.65 | 3.25 | 3.17 | 8,964 | 9,111 | **+1.6%** |
| `48` | 5.00 | 3.94 | 3.30 | 3.26 | 12,032 | 12,467 | **+3.6%** |
| `60`（线上工作点） | 5.00 | 3.58 | 3.30 | 3.21 | 13,730 | 14,466 | **+5.4%** |
| `72` | 5.00 | 3.24 | 3.29 | 3.12 | 14,962 | 15,961 | **+6.7%** |
| `96` | 5.00 | 3.24 | 3.30 | 3.15 | 16,817 | 18,660 | **+11.0%** |

这张表把道理讲得很透：变长验证把每步验证的草稿数砍掉了约 **30%**（从 5.00 压到 3.24–4.44），而平均每步接受的有效 token 数几乎没掉（3.29 vs 3.20）。但在低并发（16 并发）时，卡本身闲着，少验几个草稿省不下多少时间，微小的接受长度损失反而让吞吐倒退 **−1.5%**；等并发拉到线上常见的 60 乃至 96，算力吃紧，省下来的验证预算立刻兑现为 **+5.4% 到 +11.0%** 的净吞吐收益。

而一旦同时开启 ZOS 异步调度，就会撞上一个时间差难题：CPU 调度第 `N+1` 步时，第 `N` 步的置信度还没传回主机，CPU 根本不知道每条请求该分多长。DeepInfer 的解法很干脆：CPU 只定本步全 batch 的总验证预算，每条请求具体验几个草稿，直接交给设备端一个 TileLang 核函数现场做累积概率乘积、全局 top-k 排序和融合重排，再异步写回 pinned 缓冲区，全程不打断异步流水线。

## 五、生产运维的最后两块拼图：大 EP 容灾缩容、多机绑核与流式协议解析

跑通基准测试只完成了上线工作的一半，剩下那一半是流量暴涨暴跌、机器半夜坏卡、用户发来带恶意控制符的畸形提示词时，系统能不能稳稳接住。

### 5.1 大 EP 集群的扩缩容、长尾迁移与坏卡降级策略

大 EP（比如 64 卡编成一个 Decode 实例）带来高吞吐的同时，也把运维痛点放大了 64 倍：只要有一条极长的推理请求迟迟不结束，整组 64 张卡缩容时就被迫陪跑空烧；只要 64 张卡里坏掉 1 张，整组通信域就会报错停摆。

[![大 EP 推理集群的缩容长尾迁移与坏卡降级重启策略](../../assets/deepseek-production-inference-deployment-qa-explained/07-autoscaling-grace-and-ep-failover.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/07-autoscaling-grace-and-ep-failover.svg)

*图 7　大 EP 集群的缩容 1 分钟宽限期与长尾一次性 KV 迁移，以及单卡故障后的配额兜底与健康卡降级重编。*

针对这两类难题，Q&A 给出的方案非常务实（[L249-L266](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L249-L266)）。在**扩缩容指标**上，Prefill 盯着**未命中缓存的 token 数**（命中缓存的几乎不耗算力，不能按总输入算），Decode 盯着**当前运行请求数**，两边都加了速率限制和上下界防抖。同时系统常备两类冗余配额扛流量尖峰：一类是空池里随时待命的就绪机器，另一类是在线实例始终高于理论计算需求，具体红线是**只要配额利用率超过 0.8，就严禁触发缩容**。

真要对一个 Decode 实例执行缩容时，实例会先进入 **1 分钟宽限期（Grace Period）**，停止接新请求、尽量让大部分在途请求自然跑完；1 分钟一到，还没吐完的极少数长尾请求不再硬等，直接**连同在途 KV Cache 一次性转发给其他 Decode 实例继续生成**，把这 64 张卡立刻释放出来。

面对**坏卡与重启**，DeepSeek 的思路同样反常规：单个大 EP 实例冷启动重启本来就是**分钟级**的，与其拼命把重启时间压到秒级，不如承认重启就是慢，**容灾靠的是 PE / CE 常备冗余配额 + 请求级重路由**先把线上流量接住；而故障实例重启时，平台会自动清点当前剩余的全部健康卡，直接以实际分到的健康卡数重新决定新的 EP 大小拉起服务，不让 1 张坏卡连累剩下 63 张好卡长期闲置。

### 5.2 容易被忽略的两层工程底座：结构化输出离线编译、DeepSeek Recipe 与 NUMA 绑核

在引擎主体之外，还有三处细节虽然不占 GPU 算力大头，但线上流量一大就很容易拖垮尾延迟，值得单独拎出来看。

第一是**结构化输出（Structured Output）的编译解耦**（[L340-L351](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L340-L351)）。把复杂的 JSON Schema、正则或 EBNF 语法编译成状态机本身比较吃 CPU，DeepSeek 直接把编译拆到**专用的结构化输出编译机器**上异步完成，请求进入推理引擎前直接取编译好的语法自动机，Decode 阶段每步只做轻量的状态机推进和合法 token 掩码，不让语法编译卡住推理主机。

第二是同步开源的 Rust 协议层 **DeepSeek Recipe**（[L354-L374](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L354-L374)）。它把 Chat Completions、Responses、Messages 三套主流 API 统一转成同一套内部对话格式，并集中解决了三个线上高频痛点。首先是防特殊 token 注入：构建提示词时就记下系统显式插入的特殊控制符位置，用户输入或工具返回里哪怕字面上写着 `<｜User｜>`、`<｜image｜>`、`</think>` 或 `｜DSML｜`，也只会被编成普通文本 token，无法劫持模型推理结束或伪造工具调用；输出解析同样按 token ID 识别，模型拼出来的字面文本不会误触发事件。其次是超长上下文分段并行分词：既然特殊控制符的边界已知，按 BPE 分词规则，控制符之间的普通文本段彼此独立，Recipe 直接跳过段内特殊 token 匹配、多线程并行编码再按原序拼回，大幅压低 100K+ 长输入的预处理延迟。最后是跨块流式状态机与增量 KMP：推理引擎按 token 吐块，单个 UTF-8 汉字、DSML 标签或工具 JSON 参数常被拦腰截断在两个块里，Recipe 用带缓冲的流式状态机拼接残缺 UTF-8，并用增量 KMP 匹配分隔符保留跨块进度；一旦解析出工具名就立刻下发，字符串参数逐段转义、非字符串 JSON 原样透传，不用等整个几十 KB 的工具参数全生成完才吐第一个字节。

第三是源码里悄悄藏着的**零依赖拓扑绑核模块**（[deep_cluster/topology/bind.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/bind.py) 与 [cpu.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/cpu.py)）。多卡服务器上如果进程内存跨 NUMA 节点分配、或者多个 worker 抢同一批 CPU 物理核，前文提到的 ZOS 异步调度和 GDR 数据搬运都会抖动。DeepInfer 专门把拓扑探测做到了“不导入任何 CUDA/CANN 运行时即可运行”：先通过系统文件读出每张加速卡或 InfiniBand 网卡（`mlx5_*`）归属的 NUMA 节点，把本 NUMA 节点的物理核均分给该节点上的各张卡（主线程核与超线程兄弟核拆开记录），再直接调 `libnuma.so.1` 的 `numa_sched_setaffinity` 和 `set_mempolicy(MPOL_BIND)` 把 CPU 亲和与内存分配强锁在本地 NUMA 节点上。

## 六、中小团队能抄走什么，哪些不用急着照搬

看完 155 万亿 token/天和 100 PiB SSD 的数字，最容易走的两个极端是“全盘照搬重造轮子”或“体量太远觉得没法参考”。把 Q&A 里的核心机制按集群规模分个类，落地优先级会清晰很多：

| 机制 / 思路 | 8–64 卡中小规模集群 | 千卡级大规模集群 | 工程判断依据 |
| :--- | :--- | :--- | :--- |
| **Prefill 小 EP、Decode 尽量大 EP** | **立刻能抄**（单机 8 卡起就能按 P/D 分开配） | 标配（64–128 卡超节点） | 根因是 MoE 权重读带宽 vs 通信开销，不依赖特殊基础设施 |
| **异步调度（Overlap / ZOS）+ NUMA 绑核** | **立刻能抄**（SGLang/vLLM 已有成熟 Overlap，绑核零成本） | 标配 | 单步压到 20 ms 以内后，主机气泡和跨 NUMA 抖动在单机上就非常明显 |
| **Prefill 长度分桶 + 动态时间预算 Chunk** | **值得借鉴**（长短上下文混跑时收益大） | 标配 | 解决长前缀拖死短请求、快卡等慢卡，纯调度层改动 |
| **按 `(并发数, 总 KV 长)` 双维均衡 Decode** | **值得借鉴**（多实例路由器即可实现） | 标配 | 只看请求条数很容易把长上下文全堆到同一实例 |
| **严格防注入分词 + 增量流式解析（DeepSeek Recipe）** | **可直接复用开源库** | 标配 | 官方已开源对齐逻辑，省去自己踩残缺 UTF-8 与工具调用解析坑 |
| **DSpark 变长投机验证** | **视并发而定**（单卡并发 ≥ 48 再开） | 标配（+5%~11%） | 低并发（如 16 并发）实测反而小幅负收益（−1.5%） |
| **100 PiB 独立 3FS 共享 KV 存储（10+2 EC）** | **不必硬上**（先用本机内存 / 轻量级共享缓存 + 前缀路由） | **强烈推荐** | 只有多机 Prefill 路由和前缀亲和开始剧烈冲突、且需要跨天复用才划算 |
| **专用结构化输出编译机 + 大 EP 宽限期带 KV 迁移** | **不必硬上**（常规本机缓存编译即可） | **强烈推荐** | 只有 QPS 极高且单实例绑定 64+ 张卡时，缩容长尾和编译抖动才成大账 |

通读整份 Q&A 下来，最耐看的是每一条决策背后清晰的工程账：算清每张卡每步搬多少字节专家权重，算清多留 4 天 SSD 缓存能换回多少命中率，算清 64 张卡坏一张或被一条长尾拖住有多贵。不管手上管的是 8 张卡还是几千张卡，顺着“硬件特征 → 数据流瓶颈 → 调度与容灾成本”这条主线去拆自己的线上集群，往往就能避开绝大多数盲目跟风的坑。

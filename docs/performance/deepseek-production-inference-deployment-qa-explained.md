# DeepSeek-V4.1-Flash 线上部署 Q&A 拆解：E/P/D 架构、3FS 缓存与集群调度

DeepSeek 开源 `DeepInfer` 时，附带了一份 374 行的线上部署文档（[doc/inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md)）。文档里公开了一组很少见的生产数字：单个集群每天处理 **155 万亿 tokens**；即便按夜间闲时价格计算，Ascend 950DT（950DT-PC16 UBL128）每卡每小时收入为 **\$17.6**，NVIDIA SM100 为 **\$47.5**。

原文档按问答组织，很多条目只给了结论和参数，省略了中间推导。本文基于 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`，结合仓库里的架构图 [architecture_overview.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/architecture_overview.png)、基准图 [wide_ep_decode_pareto.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/wide_ep_decode_pareto.png) 和拓扑绑核代码，把这份 Q&A 里的并行策略、四套负载均衡、100 PiB 3FS 缓存、SWA 有界重放、DSpark 变长验证以及大 EP 容灾逐项拆开，补全背后的算例和前提。压测与算卡基础可先看[《大模型推理压测与容量规划入门》](llm-benchmark-and-capacity-planning-primer.md)，Ascend 950DT 源码对照见[《DeepInfer 的 Ascend 950DT 源码拆解》](deepinfer-ascend-950dt-to-sglang-porting-analysis.md)。

## 一、集群形态与并行策略：E/P/D 分离、小 EP 与 Wide-EP

DeepSeek-V4.1-Flash 的线上部署围绕三个目标展开（[Q&A L7-L15](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L7-L15)）：兼容多厂商加速卡（目前支持 NVIDIA SM100 和华为 Ascend 950），用常规 8 卡机跑 Prefill、64–128 卡超节点跑 Decode，以及把 KV Cache 保留超过 72 小时来减少重复计算。

### 1.1 一条请求在集群里的完整流向

大模型线上推理包含三个特征差异很大的阶段。带图片的请求要先经过 **Vision Encoder（E，视觉编码器）**，把图像像素转成视觉特征；之后进入 **Prefill（P，首字预填充）**，并行处理整段提示词、算出首字并生成历史 KV Cache；最后进入 **Decode（D，逐字解码）**，每步只吐几个新 token，但要反复读出整份模型权重和此前积累的全部 KV Cache。

把这三个阶段塞在同一批卡上跑，长输入 Prefill 进来就会打断同机正在逐字生成的 Decode 请求。DeepSeek 在线上把 E、P、D 完全拆成独立集群，再在底部挂一套共享的 3FS 存储集群。

[![DeepSeek-V4.1-Flash 线上推理系统全景：E/P/D 分离与独立 3FS KV 存储](../../assets/deepseek-production-inference-deployment-qa-explained/01-epd-cluster-architecture.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/01-epd-cluster-architecture.svg)

*图 1　DeepSeek-V4.1-Flash 线上推理集群全链路示意（依据官方 architecture_overview.png 与 Q&A 整理）：黑色细线为请求控制流，蓝色粗线为 KV Cache 数据流。*

按图 1 的路径看，用户的 JSON 请求先到 Rust 实现的 **DeepSeek Recipe**，在这里完成不同 API 协议的格式统一和分词，转成 token 列表和采样参数送进 **Entrypoint**。Entrypoint 查完前缀缓存命中长度后，把请求交给 **Prefill 负载均衡器**。若请求含图片，Prefill 节点通过 **Vision Encoder 负载均衡器**调用单卡部署的视觉编码实例（官方建议用更便宜的卡跑视觉编码），取回视觉特征后再做 Prefill。Prefill 算完后，经 **Decode 负载均衡器**选定目标 Decode 实例，并把 KV Cache 直接传过去；Decode 逐字生成的 token 沿右路经 Entrypoint 和 Recipe 流式返回给客户端，同时把新生成的 KV 异步写回底部的 **3FS 共享存储**。

### 1.2 为什么 Prefill 用 EP2–8，Decode 要拉到 EP64–128

DeepSeek-V4.1-Flash 是混合专家（MoE）架构，每层有 384 个原始路由专家，单个 token 每次只激活其中一小部分。**专家并行（EP）**把这 384 个专家切分到多张卡上，每卡只存自己那份；Attention 部分采用同等规模的**数据并行（DP，#DP = #EP）**，各卡独立算各自请求的注意力，进 MoE 前再通过高速互联把 token 发去对应专家所在的卡。

Q&A 给出的并行原则很明确：Prefill 在显存允许的前提下尽量用小 EP（EP2–8），Decode 尽量用大 EP（EP64–128，即 Wide-EP）。

Decode 阶段每条请求单步只生成几个 token，单卡上的激活 token 很少，矩阵计算单元吃不饱，耗时主要卡在把本卡所有专家权重从 HBM 显存搬进计算单元的带宽上。按 384 个原始专家算：`EP8` 加上 32 个冗余专家共 416 个，每张卡背 **52 个专家**；拉到 `EP64` 加上 64 个冗余专家共 448 个，每张卡只背 **7 个专家**。单步每张卡要读的专家权重减少到原来的七分之一左右，同时 64 张卡的 token 汇集到这 7 个专家上，单专家批量变大，矩阵乘效率也随之提高。

[![EP64DP64 与 EP8DP8 在 128K 上下文下的 Decode Pareto 曲线对比](../../assets/deepseek-production-inference-deployment-qa-explained/02-wide-ep-pareto-ep64-vs-ep8.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/02-wide-ep-pareto-ep64-vs-ep8.svg)

*图 2　依据 DeepInfer 官方 [wide_ep_decode_pareto.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/wide_ep_decode_pareto.png) 读数重绘的 128K Decode Pareto 对照（`nextn=3` 固定 75% 接受率即 `τ=3.25`）。*

按原图坐标轴像素反推的各档位读数如下（单用户速度误差约 ±0.5 tps，单卡吞吐误差约 ±50 tps）：

| 单卡并发（req/rank） | EP8DP8（384+32 专家） | EP64DP64（384+64 专家） | EP64 相对 EP8 增速 |
| ---: | :--- | :--- | ---: |
| `8` | 238.5 tps/人，1,880 tps/卡 | **325.4 tps/人，2,610 tps/卡** | **+36.4%** |
| `16` | 230.1 tps/人，3,670 tps/卡 | **314.6 tps/人，5,020 tps/卡** | **+36.7%** |
| `32` | 220.1 tps/人，7,010 tps/卡 | **297.3 tps/人，9,480 tps/卡** | **+35.1%** |
| `64` | 197.7 tps/人，12,640 tps/卡 | **246.4 tps/人，15,700 tps/卡** | **+24.6%** |
| `128` | 150.1 tps/人，19,150 tps/卡 | **178.5 tps/人，22,790 tps/卡** | **+18.9%** |
| `256` | 97.7 tps/人，24,870 tps/卡 | **103.1 tps/人，26,280 tps/卡** | **+5.5%** |

并发在 8 到 64 之间时，`EP64` 比 `EP8` 快 **24.6%–36.7%**；并发拉到 256 后，领先幅度掉到 **+5.5%**。Q&A 提到过原因（[L293-L297](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L293-L297)）：高并发下批量足够大，计算单元逐渐吃满、不再卡显存带宽，此时扩大 EP 只会增加跨卡通信和同步开销。另一个现实因素是超节点内多任务共享 NVLink 会互相干扰，把整台 64 卡超节点划给一个 EP 组可以避开域内争抢。

Prefill 一步就处理几千上万个 token，每个专家本来就不缺批量。把 EP 拉大只会增加 NVLink 流量、放大最慢卡的拖尾效应，所以只要显存装得下，Prefill 在普通 8 卡机内跑 EP2–8 即可。

### 1.3 TP/CP 取舍、最小部署单元、Engram 切分与跨机房约束

线上暂不开启**张量并行（TP）**和**上下文并行（CP）**（[L53-L70](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L53-L70)）。TP 每层都有高频通信，模型能放进显存且延迟达标就没必要开。CP 把单条长序列切给多卡合算 Prefill，可以压低长尾 TTFT，也能省去原本的 DP 负载均衡，但 DeepSeek 实测 CP 端到端比纯 DP 慢最多 **5%**，还会把专家负载均衡拉差（切分后的子序列更容易导致路由偏斜），并引入额外的核函数、通信与 CPU 调度开销；因为 V4.1 即使整条请求未命中缓存，尾 TTFT 也已在可接受范围内，所以目前保持关闭。

最小部署形态上，1 个 P 实例配 1 个 D 实例就能跑通，但线上 P 与 D 的卡数比例接近 **1:1**，Decode 推荐 EP64 起步，因此最低高效部署单元是 **64 卡 Prefill + 64 卡 Decode**（[L89-L91](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L89-L91)）。训练和推理集群由同一套平台纳管，卡数可随峰谷流量在训推之间动态调拨。

**Engram** 静态大词表使用独立的词表并行组（ENP）：Prefill 用 `ENP8`，Decode 的 `ENP` 规模与 `DP/EP` 相同（[L81-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88)）。在 GPU 上，每张卡只把 `1/ENP` 切片放在本机主机内存并注册为 RDMA 可读；每步前向刚开始，设备端核函数发出单边 RDMA 读，由网卡在后台把查中的极少几行搬进显存，体积很小的 scale 留在显存里走 NVLink 传输。Ascend NPU 上 DeepInfer 暂未实现 Engram 的 CPU 卸载，目前全部常驻 NPU 显存。

跨机房拆分 P 和 D 在带宽上可行：V4.1-Flash 的 KV 压缩率很高，每 8 张卡只需预留约 **400 Gbps** 互联带宽（[L95-L98](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L95-L98)）。限制主要在链路可靠性，跨机房光缆容易被施工挖断，DeepSeek 线上实际把节点布在不同但彼此紧邻的数据中心内。

## 二、四套负载均衡：Prefill 拉取、Decode 派发与 EPLB

离线压测的输入长度整齐、到达匀速，利用率容易拉满；线上流量的上下文长度从几十 token 到 256K+ 剧烈波动，Q&A 给出的线上实测水平大约是完美离线基准的 **80%**（[L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L155)）。支撑这 80% 效率的是四套分工不同的负载均衡器。

### 2.1 Prefill 主动拉取（Pull）vs Decode 全局派发（Push）

Prefill 和 Decode 的调度方向正好相反：Prefill 由引擎自己向均衡器拉取请求，Decode 由均衡器统一往下派发（[L135-L162](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L135-L162)）。

[![为什么 Prefill 用引擎主动拉取（Pull），Decode 却用均衡器全局派发（Push）](../../assets/deepseek-production-inference-deployment-qa-explained/03-prefill-pull-vs-decode-push.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/03-prefill-pull-vs-decode-push.svg)

*图 3　Prefill 侧主动拉取（含四档分桶与时间预算动态 Chunk）与 Decode 侧全局双维度派发机制对比。*

Prefill 请求按总上下文长度分成 `<16K`、`16–64K`、`64–256K` 和 `≥256K` 四档，每轮按上一轮各档的计算配额需求占比重分引擎数，防止超长请求堵死短请求。因为 3FS 共享存储让任意一台 Prefill 机器都能命中任意前缀，路由无需绑定前缀亲和。每台 Prefill 引擎根据当前步剩余执行时间判断拉取时机：当剩余时间刚好够拉取并准备下一批输入时主动拉活，使准备阶段与当前步计算重叠，当前步结束就能立刻开跑下一批。

进入单机后，请求先交给当前计算配额负载最低的 DP rank。单卡切分 Chunk 时不使用固定 token 上限，而是按纳秒级时间预算 `compute_quota_limit` 反解。因为注意力耗时随已缓存前缀长度 `c` 增长，DeepInfer 用拟合好的二次模型 `cost(q, c)`（`q` 为新算 token 数）在 `32,768` token 上限内反解刚好用完时间预算的最大 `q`，再在 DP 组内做一次 `AllReduce MIN` 对齐预算，减少长短前缀混跑导致的卡间空等。

Decode 请求一旦落到某台机器就会持续运行直到生成结束，单台机器看不到集群其余节点的负载水位。Decode 负载均衡器因此从全局收集每台 Decode 实例的**运行请求数**（决定单步 batch 大小）和**总 KV 长度**（决定注意力计算与访存耗时），算出全局均值后再派发：短请求发给“并发低、但总 KV 很长”的卡补足批量，长请求发给“总 KV 最小”的卡分摊注意力开销，尽量把所有实例拉向双维均值。

**Vision Encoder 负载均衡器**的做法更轻（[L149-L152](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L149-L152)）：Prefill 机器随机选一台视觉编码宿主机，再把图片交给机内当前在途 patch 数最少的 GPU，patch 数直接按 `(width / patch_size) × (height / patch_size)` 计算。

### 2.2 Prefill 与 Decode 的 EPLB 参数对照

MoE 层内部还存在专家冷热不均，热门专家所在的卡会拖慢整组同步。EPLB 给每张卡预留若干冗余槽位存放热门专家副本，每隔 `M` 步按过去 `N` 步的热度重排位置并通过域内高速互联搬运权重。Prefill 和 Decode 的步长与单步 token 数不同，线上采用的参数也不同（[L123-L132](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L123-L132)）：

| 参数项 | Prefill EPLB | Decode EPLB | 原因说明 |
| :--- | :--- | :--- | :--- |
| 每卡起始冗余专家数 | **4 个**（向上凑整为 `ep_size` 倍数） | **1 个**（如 EP64 凑整后每卡共 7 专家，不含共享专家） | Prefill 的 EP 小（2–8）、每步计算重，多留副本收益高；Decode 在 EP64 下每卡原本只存 6 个专家，多加 1 个冗余就会增加 1/7 权重读流量 |
| 热度统计窗口 | **100 步** | **1,000 步** | Prefill 单步输入几万个 token，100 步样本已够稳定；Decode 单步 token 少，需要更长窗口 |
| 重排迁移周期 | **1,000 步** | **10,000 步** | Decode 单步仅十几毫秒，10,000 步约合数分钟，避免频繁迁移干扰吐字延迟 |
| 实测 `moe_lb`（最慢卡 / 均值） | **1.074**（EP4DP4）/ **1.045**（EP2DP2） | **1.090**（EP64） | 越接近 1.0 越均衡 |

## 三、100 PiB 3FS 共享存储与 SWA 有界重放

长上下文对话和代码 Agent 有大量重复前缀（系统提示词、仓库文件、多轮历史）。DeepSeek 把推理中产生的 KV 数据按大小和生命周期切成了三层：在途 KV 留显存，短小的 SWA 窗口留本机主机内存，大体积的块级主 KV 全部放进独立的 3FS SSD 集群（[L99-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L99-L246)）。

### 3.1 为什么把块级 KV 放进独立 3FS，而不是本机分层缓存或 CXL L2

块级 KV（Main KV + Indexer K）不经过计算节点本机内存分级缓存，而是直接写进独立的 3FS 存储集群。这么做避开了本机分层缓存的三个麻烦：一是路由不必为了追缓存而做前缀亲和绑定，负载均衡器可以自由把请求发给最闲的 Prefill 节点；二是存储容量和计算卡数可以独立扩缩容；三是线上**计算节点的故障率比存储节点高出一个数量级以上**，存算分离后计算节点宕机不会丢失前缀缓存。

[![三类 KV Cache 存储介质、3FS 10+2 纠删码并发读与三段重叠加载](../../assets/deepseek-production-inference-deployment-qa-explained/04-three-tier-kv-and-3fs-ec.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/04-three-tier-kv-and-3fs-ec.svg)

*图 4　三类 KV Cache 的介质切分、3FS 10+2 纠删码抗尾延迟读取，以及前缀查重 / 异步拉取 / GDR 换入三段流水。*

硬件配置上，整套 3FS 为 KV Cache 提供约 **100 PiB SSD** 容量，按线上 GPU 折算约 **14.4 TB 逻辑容量 / GPU**（算上冗余物理容量更大）。单台标准存储服务器装 **20 块 30.73 TB SSD**，单机提供至少 **40 GB/s 读带宽、5 GB/s 写带宽**，容量满足留存 24 小时以上数据，随推理集群规模横向扩容。

3FS 采用 **10+2 纠删码（EC）**，每个 EC 组可同时容忍 2 台存储节点故障。读取时会**同时向组内 11 台存储节点发请求，只要最快返回的任意 10 台到位就立刻解码返回**，绕过最慢那 1 台的磁盘或网络抖动。

Q&A 也讨论了是否值得加一层 **CXL 集中式内存 L2 缓存**（[L203-L208](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L203-L208)）：V4.1 的 KV 体积小，从 SSD 读数据的延迟已经能藏进请求排队和引擎计算里，换 CXL 对降 TTFT 帮助有限，且 SSD 成本远低于 DRAM；CXL 的潜在收益主要是挡掉热写或一次性写入来延长 SSD 寿命，目前线上并未启用。

过期淘汰不由应用层 `kvcache-store` 处理，而是交给每台存储节点上的 3FS GC Worker 按 LRU 水位自动清理。实测保留周期按业务区分：**Agent 流量留 72 小时**，刚好跨过一个周末，周一上班仍能命中周五的上下文；**Chatbot 流量留 7 天**，因为聊天场景的长尾复用更明显，把 Chatbot 压到 3 天会让整体命中率掉 **0.5%–1%**。

### 3.2 缓存读写的延迟隐藏、写回与版本失效

从 3FS 恢复前缀 KV 的过程分为三段（[L189-L202](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L189-L202)）。Entrypoint 先对本地 `kvcache-store` 做纯元数据的 Hash 链前缀匹配，算出命中长度；因为路由决策依赖命中长度，这一步无法隐藏。命中之后，独立进程异步把 KV 块从 3FS 拉进本机主机共享内存，与请求排队和前序计算重叠。最后由引擎内的独立线程把共享内存里的 KV 逐层换入 HBM，与前向计算重叠；常规 CUDA Copy Engine 搬细粒度 KV 块效率不高，DeepSeek 改用 **GDR（GPUDirect RDMA）**让 RDMA 网卡直接打满 PCIe 带宽灌进显存，不占用算力核心。

Decode 阶段本身不卡显存容量，所以不开 KV 卸载也没开 Hi-Sparse，但生成出的新 KV 仍通过 **write-back（异步写回）**落盘到 3FS 以提高后续命中率。写回失败不向引擎报错，读取时靠严格的数据校验保证结果正确。缓存兼容性由 `(部署配置, 模型权重, 用户组)` 三元组标识，模型权重、块字节布局、分词器或影响 KV 数值的框架改动都会直接使旧缓存失效，线上不做存量格式迁移。

### 3.3 SWA 滑动窗口 KV：128 整数倍落盘、134-token 槽位与有界重放

V4.1-Flash 的局部**滑动窗口注意力（SWA）**窗口大小是 128 tokens。与随上下文线性增长的块级 KV 不同，SWA 只需保留末尾窗口状态，每条请求的存盘体积是固定的（[L215-L232](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L215-L232)）：前 20 层 Encoder SWA，每 token 按 MXFP8 占 528 字节，每条请求存 134 个 token，总计约 **1.42 MB**：

\[
20\text{ 层} \times 134\text{ tokens} \times 528\text{ B} = 1{,}415{,}040\text{ B} \approx 1.35\text{ MiB}
\]

因为体量小、丢失后也能以固定开销重建，SWA KV 不进 3FS，单副本留在生成它的宿主机内存里。各 Entrypoint 机器共同维护一张按 key 分片的内存目录记录归属机器，跨机命中时经 **400G VLAN** 直接拉回。

[![SWA 滑动窗口 KV 的 128-token 存盘边界、缺失回退与有界重放](../../assets/deepseek-production-inference-deployment-qa-explained/05-swa-128-boundary-and-bounded-replay.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/05-swa-128-boundary-and-bounded-replay.svg)

*图 5　SWA KV 在 128 整数倍落盘、环形槽预留 6 位吸收投机越界，以及缺失时退回 128 token 局部重放与 Decoder 有界重放机制。*

SWA 在 `StateBlock` 槽位里拆成 `[stored 区: 前 20 层 Encoder SWA]` 和 `[dropped 区: YOCO 消费层 SWA + C2 压缩边界累加器]` 两段（[L217-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L217-L246)）。C2 压缩窗口边界天然对齐 128 的整数倍，把 SWA 落盘点卡在 128 的整数倍就可以完全丢弃 dropped 区，不留跨边界依赖。Prefill 在最后一个 chunk 落盘（预留末尾 1 个 token 后向下取整到 128 倍数，不足 128 不存）；Decode 每跨过一次 128 边界就把当前窗口拷入设备副本区，由于投机解码单步可能多吐出最多 5 个 token，槽位环形缓冲在 128 窗口外多留了 **6 个空位（`128 + 6 = 134`）** 吸收越界。

如果内存里的 SWA 缓存丢失，系统通过**有界重放（Bounded Replay）**补救。对长度为 `L` 的输入，受 YOCO 截断要求限制，最大可命中长度为 `L − 134`（128 窗口 + 6 步回溯）。系统先查 3FS 块级 KV 得到命中长度 `L1`（128 的倍数），再查 `L1 − 128` 到 `L1` 区间是否存在 SWA 状态：存在则命中 `L1`；缺失则回退 1 个块到 `L1 − 128`，把这 128 个 token 和未命中后缀合起来跑前向，且把注意力截断在重放段内 `max(s, i − 127)` 到 `i`，只重建近似 SWA 状态，块级 KV 不重算也不覆盖。

Decoder 侧用了相同机制：在 YOCO 的 CED 架构里，20 层 Decoder 的块级 KV 直接从最后一层 Encoder 隐藏状态投影得到，如果要精确恢复 20 层 Decoder 的 SWA，需要把末尾 `20 × 128 = 2,560` 个 token 全部重跑一遍。改用有界重放后，每次 Prefill 只在 Decoder 层跑最后 128 个 token（结果仅用于本次 Decode，不写前缀缓存），使 Prefill 总计算量减少近一半。

## 四、单卡执行与投机解码：FP4 落点、ZOS 与变长验证

### 4.1 FP4 使用范围与开源内核差异

线上用到 **FP4** 的有三个位置（[L269-L275](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L269-L275)）：主 KV Cache 为 per-16 `e4m3`（类似 NVFP4，去掉全局 scale）；Indexer KV 为 per-32 `ue8m0` MXFP4；MoE 路由专家权重同样为 per-32 `ue8m0` MXFP4。SWA 滑动窗口 KV 保持在 MXFP8。

关于开源内核（DeepGEMM / FlashMLA）与内部版的差距，Q&A 给出的说法是整体接近，仅在 Indexer 和 Mega 系列内核上存在小幅差异；开源 FlashMLA 少了一项手调 SASS 优化，Decode 核函数慢 **5%–10%**，折算到端到端性能差距**不超过 5%**（[L287-L291](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L287-L291)）。在一个高速互联域内，无论 EP 多大、batch 多小，融合算子 **Mega MoE** 都明显快于非融合实现。

### 4.2 ZOS 异步调度与 DSpark 变长验证的收益边界

同步推理循环按 `schedule(N) → forward(N) → sample(N) → post-process(N)` 串联执行，后处理前必须等设备采样结果回传 CPU，期间加速卡在 `post-process(N)` 和 `schedule(N+1)` 阶段处于空等状态。

[![异步调度（ZOS）消除设备空等与 DSpark 变长验证吞吐增益](../../assets/deepseek-production-inference-deployment-qa-explained/06-zos-and-dspark-varlen-gain.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/06-zos-and-dspark-varlen-gain.svg)

*图 6　上：异步调度 ZOS 如何把 CPU 后处理藏进下一步前向；下：DSpark 置信度变长验证在 Open-PerfectBlend 上的实测吞吐增益。*

DeepInfer 的异步调度（`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`，ZOS）把步骤错位排列（[L328-L337](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L328-L337)）：发射第 `N` 步后，CPU 直接执行 `schedule(N+1) → launch_forward(N+1)`，趁设备算第 `N+1` 步前向时回头完成 `post-process(N)` 并紧接 `launch_sample(N+1)`。Prefill 同样做了重叠：在途 chunk 提前计入缓存长度用于调度和 KV 预留，最后一个 Prefill chunk 采出的首字和占位草稿 token 直接经设备输入交给第一步 Decode。

在投机解码上，**DSpark** 不采用每条请求固定验证 5 个草稿的做法，而是用草稿模型自带的 **Confidence Head** 预测每个草稿位置的接受率，再对照硬件吞吐曲线按期望接受率排序，只挑边际收益最高的前缀子集送入主模型验证（[L301-L325](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L301-L325)）。Open-PerfectBlend 数据集上按 EP64/DP64 基准折算的结果如下：

| 单卡并发（seqs/rank） | 固定 5 平均验证长度 | 变长平均验证长度 | 固定 5 平均接受长度 | 变长平均接受长度 | 固定 5 估算吞吐（tok/s/卡） | 变长估算吞吐（tok/s/卡） | 变长相对固定 5 增益 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | 5.00 | 4.44 | 3.32 | 3.24 | 4,891 | 4,816 | **−1.5%** |
| `32` | 5.00 | 3.65 | 3.25 | 3.17 | 8,964 | 9,111 | **+1.6%** |
| `48` | 5.00 | 3.94 | 3.30 | 3.26 | 12,032 | 12,467 | **+3.6%** |
| `60`（线上工作点） | 5.00 | 3.58 | 3.30 | 3.21 | 13,730 | 14,466 | **+5.4%** |
| `72` | 5.00 | 3.24 | 3.29 | 3.12 | 14,962 | 15,961 | **+6.7%** |
| `96` | 5.00 | 3.24 | 3.30 | 3.15 | 16,817 | 18,660 | **+11.0%** |

变长验证把单步验证草稿数压缩了约 **30%**（5.00 → 3.24–4.44），平均接受长度基本持平（3.29 vs 3.20）。但在 16 并发下计算单元本就富余，少验草稿省下的时间抵不过略微下降的接受长度，吞吐反而低 **1.5%**；并发升到 60–96 之后算力吃紧，净收益放大到 **+5.4% 至 +11.0%**。

由于 ZOS 下 CPU 调度第 `N+1` 步时第 `N` 步的置信度尚未返回主机，DeepInfer 让 CPU 只确定本步总验证预算，各请求实际验证长度改由设备端 TileLang 核函数现场计算累积概率、做全局 top-k 排序和融合重排，并把结果写回 pinned 缓冲。

## 五、扩缩容、坏卡降级与外围组件

### 5.1 大 EP 集群的扩缩容、宽限期迁移与坏卡重编

64 卡编成一个 Decode 实例后，单条超长请求会拖住整组 64 张卡无法下线，坏掉 1 张卡也会导致整个通信域离线。Q&A 给出了对应的运维机制（[L249-L266](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L249-L266)）。

[![大 EP 推理集群的缩容长尾迁移与坏卡降级重启策略](../../assets/deepseek-production-inference-deployment-qa-explained/07-autoscaling-grace-and-ep-failover.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/07-autoscaling-grace-and-ep-failover.svg)

*图 7　大 EP 集群的缩容 1 分钟宽限期与长尾一次性 KV 迁移，以及单卡故障后的配额兜底与健康卡降级重编。*

扩缩容指标上，Prefill 看**未命中缓存的 token 数**，Decode 看**当前运行请求数**，都配有变化速率限制与上下界。冗余配额分两种：空池里常备随时可拉起的待命机器，以及在线实例数始终高于实时需求；具体阈值是**配额利用率高于 0.8 时禁止缩容**。

Decode 实例收到缩容通知后会进入 **1 分钟宽限期**，停止接收新请求，让多数在途请求自然跑完；宽限期结束时仍未完成的极长尾请求，连同其 KV Cache 一次性转发给其他 Decode 实例继续生成，整组 64 卡随即释放。

单个大 EP 实例的冷启动重启耗时在**分钟级**，线上容灾靠的是 PE / CE 冗余配额加请求重路由，不指望把单机重启压到秒级。单卡故障触发重启时，平台清点当前剩余的健康卡，直接按实际拿到的卡数重新确定 EP 规模拉起实例，避免 1 张坏卡让其余 63 张卡一起闲置。

### 5.2 结构化输出编译、DeepSeek Recipe 与 NUMA 绑核

**结构化输出（Structured Output）**把语法编译和推理执行拆开（[L340-L351](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L340-L351)）。JSON Schema、正则或 EBNF 编译为语法自动机由专用编译机异步完成，请求进入推理引擎前取回编译产物，Decode 阶段每步只推进自动机并生成合法 token 掩码。

同步开源的 Rust 组件 **DeepSeek Recipe**（[L354-L374](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L354-L374)）负责把 Chat Completions、Responses、Messages 三种 API 转为统一内部格式。构造提示词时，Recipe 显式记录系统插入的特殊 token 位置并直接映射其 ID，用户输入或工具返回中出现的 `<｜User｜>`、`<｜image｜>`、`</think>`、`｜DSML｜` 只按普通文本编码，输出解析同样按 token ID 判断，防止文本内容伪造推理结束或工具调用。由于特殊 token 边界已知，BPE 编码可直接对各普通文本段并行分词再按序拼接，降低长输入预处理延迟。流式输出侧维护跨块状态机，缓存残缺 UTF-8 字节并用增量 KMP 匹配分隔符；工具名解析完立刻返回，字符串参数分段做 JSON 转义、数组/对象原样透传，不必等整个参数体生成完毕。

仓库里还包含一个不依赖 CUDA/CANN 运行时的拓扑绑核模块（[deep_cluster/topology/bind.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/bind.py) 与 [cpu.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/cpu.py)）。它直接读取系统拓扑确定每张加速卡或 InfiniBand 网卡（`mlx5_*`）对应的 NUMA 节点，将本地 NUMA 节点的物理核按卡均分（区分主核与超线程兄弟核），再调用 `libnuma.so.1` 的 `numa_sched_setaffinity` 和 `set_mempolicy(MPOL_BIND)` 把进程调度和内存分配绑定在本地 NUMA 节点，减少跨 NUMA 抖动对 ZOS 和 GDR 搬运的影响。

## 六、不同集群规模的落地对照

把 Q&A 里的主要机制按 8–64 卡中小集群和千卡级大集群的投入产出比做一次归类：

| 机制 / 设计 | 8–64 卡中小规模集群 | 千卡级大规模集群 | 适用条件与依据 |
| :--- | :--- | :--- | :--- |
| **Prefill 小 EP、Decode 尽量大 EP** | 适用（单机 8 卡起可按 P/D 分开配） | 标配（64–128 卡超节点） | 收益来自 MoE 权重读带宽与批量变化，无额外基础设施门槛 |
| **异步调度（Overlap / ZOS）+ NUMA 绑核** | 适用（SGLang/vLLM 已有成熟 Overlap） | 标配 | 单步进入 20 ms 以内后，CPU 空泡和跨 NUMA 抖动在单机即可见效 |
| **Prefill 长度分桶 + 动态时间预算 Chunk** | 适用（长短上下文混跑时收益明显） | 标配 | 纯调度层改造，减少长前缀阻塞短请求与 DP 卡间等待 |
| **按 `(并发数, 总 KV 长)` 双维均衡 Decode** | 适用（多实例路由层可实现） | 标配 | 单看请求条数容易把长上下文集中到少数实例 |
| **DeepSeek Recipe（防注入分词 + 流式解析）** | 直接复用开源库 | 标配 | 省去自研跨块 UTF-8 与工具调用流式状态机 |
| **DSpark 变长投机验证** | 看并发水位（建议单卡并发 ≥ 48 开启） | 标配（+5%–11%） | 16 并发下实测为 −1.5%，低负载时收益为负 |
| **独立 3FS 共享 KV 集群（10+2 EC）** | 通常不必自建（先用本机内存或轻量共享缓存） | 推荐 | 多机前缀亲和与负载均衡冲突明显、且需跨天复用时才划算 |
| **专用结构化输出编译机 + 缩容带 KV 迁移** | 通常不必单拆 | 推荐 | 仅在高 QPS 且单实例绑定 64+ 卡时，编译抖动与长尾空烧成本才突出 |

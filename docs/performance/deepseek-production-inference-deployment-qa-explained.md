# DeepSeek-V4.1-Flash 线上部署 Q&A 拆解：E/P/D 架构、3FS 缓存与集群调度

在 8 张卡上把大模型推理跑快，重心往往放在选算子和调 batch。可一旦单集群每天要扛住 **155 万亿 tokens**，而且在夜间闲时折扣价下仍要让 Ascend 950DT（950DT-PC16 UBL128）跑到 **\$17.6/卡·时**、SM100 跑到 **\$47.5/卡·时**，小集群里的很多直觉都会反过来拖后腿：

把热点 KV Cache 留在计算节点本机内存里，读取确实更快，但路由器会被迫把用户死绑在特定机器上，直接打乱负载均衡，而且线上计算节点坏得比存储节点勤一个数量级；把 Decode 的专家并行（EP）拉到 64 卡，中低并发吞吐能涨 25%–37%，但缩容时只要有一条长对话没跑完，整组 64 张卡就被迫空转，坏掉 1 张卡更会让整组通信域停摆；单步解码压到十几二十毫秒后，连 CPU 分词、JSON 语法编译和步间后处理都会直接顶出尾延迟。

DeepSeek 随 `DeepInfer` 开源的 374 行线上部署文档（[doc/inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md)），正面回应的就是这些超大规模线上取舍。原文档以问答条目列出结论，前后依赖关系较散。下面基于固定版本 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`（结合仓库内 [architecture_overview.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/architecture_overview.png)、[wide_ep_decode_pareto.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/wide_ep_decode_pareto.png) 和集群拓扑源码），沿着**“集群骨架与并行切分 → 存储底座 → 跨机负载均衡 → 单机执行与投机解码 → 大 EP 容灾与协议层”**的依赖顺序把整套设计串起来。压测口径与算卡入门可先看[《大模型推理压测与容量规划入门》](llm-benchmark-and-capacity-planning-primer.md)，Ascend 950DT 源码与 SGLang 移植对照见[《DeepInfer 的 Ascend 950DT 源码拆解》](deepinfer-ascend-950dt-to-sglang-porting-analysis.md)。

## 一、集群骨架与并行策略：E/P/D 分离与两条相反的 EP 原则

DeepSeek-V4.1-Flash 线上系统的顶层约束有三条（[Q&A L7-L15](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L7-L15)）：支持多厂商加速卡（NVIDIA SM100 与华为 Ascend 950）、围绕常规硬件组织计算（普通 8 卡机跑 Prefill，64–128 卡超节点跑 Decode），以及把上下文 KV Cache 保留超过 72 小时以减少重复计算。整套架构都从这三条约束往下长。

### 1.1 一条请求在集群里的完整流向

大模型推理分成三个负载特征完全不同的环节：带图片的请求先经 **Vision Encoder（E，视觉编码器）**把图像转成视觉特征；再进 **Prefill（P，首字预填充）**，并行算完整段提示词、输出首字并生成历史 KV Cache；最后进入 **Decode（D，逐字解码）**，每步只吐几个新 token，但要反复读出整份模型权重和此前积累的全部 KV Cache。

把三个环节混在同一批机器上跑，长输入 Prefill 冲进来就会卡住同机正在吐字的 Decode 请求。DeepSeek 在生产上把 E、P、D 拆成独立集群，底部再挂一套共享的 3FS 存储集群，控制流和 KV 数据流各自走独立的链路。

[![DeepSeek-V4.1-Flash 线上推理系统全景：E/P/D 分离与独立 3FS KV 存储](../../assets/deepseek-production-inference-deployment-qa-explained/01-epd-cluster-architecture.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/01-epd-cluster-architecture.svg)

*图 1　DeepSeek-V4.1-Flash 线上推理集群全链路示意（依据官方 architecture_overview.png 与 Q&A 整理）：黑色细线为请求控制流，蓝色粗线为 KV Cache 数据流。*

顺着图 1 走一遍，用户的 JSON 请求先到 Rust 编写的 **DeepSeek Recipe**，完成不同 API 协议转换和分词后，把 token 列表与采样参数交给 **Entrypoint**。Entrypoint 查完前缀缓存命中长度，把请求送入 **Prefill 负载均衡器**；若请求带图，Prefill 节点通过 **Vision Encoder 负载均衡器**调用单卡部署的视觉编码集群（官方建议用更便宜的卡跑视觉编码），取回视觉特征再继续计算。Prefill 完成后，经 **Decode 负载均衡器**选定目标 Decode 实例并直传 KV Cache；Decode 逐字生成的 token 沿右路经 Entrypoint 和 Recipe 流式吐回客户端，同时把新生成的 KV 异步写回底部的 **3FS 共享存储**。

### 1.2 为什么 Prefill 用 EP2–8，Decode 要拉到 EP64–128

DeepSeek-V4.1-Flash 是混合专家（MoE）模型，每层包含 384 个原始路由专家，每个 token 每次只激活其中极少数。**专家并行（EP）**把这 384 个专家均摊到多张卡上，每卡只存自己那份；Attention 部分采用同等规模的**数据并行（DP，#DP = #EP）**，各卡独立算各自请求的注意力，进 MoE 层前通过高速互联把 token 发往对应专家所在的卡。

线上并行配法对 P 和 D 截然相反：Prefill 在显存允许范围内尽量用小 EP（EP2–8），Decode 尽量拉满大 EP（EP64–128，即 Wide-EP）。

Decode 单步只为每条请求生成几个 token，单卡激活 token 很少，矩阵计算单元吃不饱，耗时主要卡在把本卡所有专家权重从 HBM 读进计算单元的带宽上。按 384 个原始专家手算：`EP8` 加 32 个冗余专家共 416 个，每张卡背 **52 个专家**；拉到 `EP64` 加 64 个冗余专家共 448 个，每张卡只背 **7 个专家**。单步每张卡要搬的专家权重降到原来的七分之一左右，同时 64 张卡的 token 汇总到这 7 个专家上，单专家批量变大，矩阵乘效率一起抬高。

[![EP64DP64 与 EP8DP8 在 128K 上下文下的 Decode Pareto 曲线对比](../../assets/deepseek-production-inference-deployment-qa-explained/02-wide-ep-pareto-ep64-vs-ep8.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/02-wide-ep-pareto-ep64-vs-ep8.svg)

*图 2　依据 DeepInfer 官方 [wide_ep_decode_pareto.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/wide_ep_decode_pareto.png) 读数重绘的 128K Decode Pareto 对照（`nextn=3` 固定 75% 接受率即 `τ=3.25`）。*

按原图坐标轴像素反推的各档位数据如下（单用户速度误差约 ±0.5 tps，单卡吞吐误差约 ±50 tps）：

| 单卡并发（req/rank） | EP8DP8（384+32 专家） | EP64DP64（384+64 专家） | EP64 相对 EP8 增速 |
| ---: | :--- | :--- | ---: |
| `8` | 238.5 tps/人，1,880 tps/卡 | **325.4 tps/人，2,610 tps/卡** | **+36.4%** |
| `16` | 230.1 tps/人，3,670 tps/卡 | **314.6 tps/人，5,020 tps/卡** | **+36.7%** |
| `32` | 220.1 tps/人，7,010 tps/卡 | **297.3 tps/人，9,480 tps/卡** | **+35.1%** |
| `64` | 197.7 tps/人，12,640 tps/卡 | **246.4 tps/人，15,700 tps/卡** | **+24.6%** |
| `128` | 150.1 tps/人，19,150 tps/卡 | **178.5 tps/人，22,790 tps/卡** | **+18.9%** |
| `256` | 97.7 tps/人，24,870 tps/卡 | **103.1 tps/人，26,280 tps/卡** | **+5.5%** |

在 8 到 64 并发区间，`EP64` 比 `EP8` 快 **24.6%–36.7%**；并发冲到 256 后，领先幅度收窄到 **+5.5%**。原因在于高并发下计算单元逐渐吃满、不再卡显存带宽，继续扩大 EP 只会多出跨卡通信和同步开销（[L293-L297](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L293-L297)）。同时，把整台 64 卡超节点划给一个 EP 组还能避开多任务共用 NVLink 造成的互联干扰。

Prefill 一步就吃进几千上万个 token，每个专家原本就不缺批量，放大 EP 只会加重互联流量并拉长最慢卡拖尾，因此只要显存装得下，Prefill 在普通 8 卡机内跑 EP2–8 即可。

### 1.3 TP/CP 取舍、最小部署单元与物理边界

线上目前关闭**张量并行（TP）**和**上下文并行（CP）**（[L53-L70](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L53-L70)）。TP 每层都要做高频通信，只要显存装得下且延迟达标就没必要开。CP 把单条长序列切给多卡合算 Prefill，虽然能压低长尾 TTFT 并省去原本的 DP 均衡，但实测端到端比纯 DP 慢最多 **5%**，还会拉差专家负载均衡（切分后的子序列更容易导致路由偏斜），并增加核函数、通信和 CPU 调度开销；因为 V4.1 即使完全未命中缓存，尾 TTFT 也已在可接受范围内，线上暂不启用 CP。

最小部署规模上，1 个 P 实例配 1 个 D 实例就能跑通，但线上 P 与 D 的卡数比例接近 **1:1**，而 Decode 推荐 EP64 起步，凑在一起的最小高效部署单元是 **64 卡 Prefill + 64 卡 Decode**（[L89-L91](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L89-L91)）。训练与推理集群统一纳管，卡数可随峰谷动态互调。

**Engram** 静态大词表使用独立的词表并行组（ENP）：Prefill 用 `ENP8`，Decode 的 `ENP` 规模等于 `DP/EP`（[L81-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88)）。GPU 上每张卡只把 `1/ENP` 切片放在本机主机内存并注册为 RDMA 可读，每步前向开始时由设备端核函数发出单边 RDMA 读，网卡在后台把查中的极少几行搬进显存，体积很小的 scale 留在显存里走 NVLink 传输；Ascend NPU 上 DeepInfer 暂未实现 Engram CPU 卸载，目前全部常驻 NPU 显存。

跨机房拆分 P 和 D 在带宽上可行：V4.1-Flash 的 KV 压缩率足够高，每 8 张卡只需预留约 **400 Gbps** 互联带宽（[L95-L98](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L95-L98)）。限制主要来自物理光缆容易被施工挖断，DeepSeek 线上实际部署在不同但彼此紧邻的数据中心内。

## 二、存储底座：100 PiB 3FS 共享缓存与 SWA 有界重放

集群怎么路由和均衡，很大程度上取决于 KV Cache 放在哪里。DeepSeek 把推理过程中的 KV 按体积与生命周期切成三层：在途 KV 留显存，定长短小的 SWA 窗口留本机主机内存，大体积的块级主 KV 全部放进独立的 3FS SSD 集群（[L99-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L99-L246)）。

### 2.1 块级 KV 为何直接进独立 3FS，而不是本机缓存或 CXL L2

块级 KV（Main KV + Indexer K）不经计算节点本机内存分层缓存，直接落入独立的 3FS 分布式存储。这样做同时避开了三个问题：所有 Prefill 机器都能平等命中任意前缀，路由不必为了追缓存而绑定前缀亲和，负载均衡器可以把请求发给最闲的机器；存储容量和计算卡数可以独立扩缩容；线上**计算节点的故障率比存储节点高出一个数量级以上**，存算分离后计算节点宕机不会把前缀缓存一起清空。

[![三类 KV Cache 存储介质、3FS 10+2 纠删码并发读与三段重叠加载](../../assets/deepseek-production-inference-deployment-qa-explained/04-three-tier-kv-and-3fs-ec.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/04-three-tier-kv-and-3fs-ec.svg)

*图 3　三类 KV Cache 的介质切分、3FS 10+2 纠删码抗尾延迟读取，以及前缀查重 / 异步拉取 / GDR 换入三段流水。*

硬件规模上，3FS 为 KV Cache 提供约 **100 PiB SSD**，按线上 GPU 折算约 **14.4 TB 逻辑容量 / GPU**（含纠删码冗余物理容量更大）。单台标准存储服务器配 **20 块 30.73 TB SSD**，单机提供至少 **40 GB/s 读带宽、5 GB/s 写带宽**，可留存 24 小时以上数据，随集群规模横向扩展。

3FS 采用 **10+2 纠删码（EC）**，每组可同时容忍 2 台存储节点故障。读取时**同时向组内 11 台节点发请求，只要最快返回的任意 10 台到位就立刻解码返回**，自动屏蔽最慢那 1 台的磁盘或网络抖动。

至于是否值得增加 **CXL 集中式内存 L2 缓存**（[L203-L208](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L203-L208)）：V4.1 的 KV 已经足够小，从 SSD 读数据的耗时能藏进排队与前序计算，换 CXL 对降 TTFT 帮助有限，且 SSD 远比 DRAM 便宜；CXL 的潜在价值主要是挡掉热写或一次性写入来延长 SSD 寿命，目前线上并未采用。

过期淘汰不由应用层 `kvcache-store` 处理，而是完全交给每台存储节点上的 3FS GC Worker 按 LRU 水位自动回收。保留时长按业务复用周期区分：**Agent 流量留 72 小时**，刚好跨过周末，周一上班仍能命中周五的上下文；**Chatbot 流量留 7 天**，因为聊天流量的长尾复用更重，压到 3 天会让整体命中率掉 **0.5%–1%**。

### 2.2 缓存读写的延迟隐藏、写回与版本失效

从 3FS 恢复前缀 KV 分三段推进（[L189-L202](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L189-L202)）：Entrypoint 先查本地 `kvcache-store` 做纯元数据的 Hash 链前缀匹配，算出命中长度（因路由依赖命中长度，这一步无法隐藏）；接着由独立后台进程异步把 KV 块从 3FS 拉入本机共享内存，与请求排队和前序计算重叠；最后由引擎内的独立线程把共享内存里的 KV 逐层换入 HBM，与前向计算重叠。由于常规 CUDA Copy Engine 搬细粒度 KV 块效率不佳，换入环节改用 **GDR（GPUDirect RDMA）**让 RDMA 网卡直接打满 PCIe 带宽灌进显存，不占用算力核心。

Decode 阶段本身不卡显存容量，因此既不开 KV 卸载也不开 Hi-Sparse，但生成出的新 KV 仍采用 **write-back（异步写回）**写进 3FS 抬高后续命中率。写回失败不向引擎报错，读取时靠严格数据校验保正确性。缓存兼容性由 `(部署配置, 模型权重, 用户组)` 三元组标识，模型权重、块字节布局、分词器或影响数值的框架改动都会直接令旧缓存失效，线上不做存量格式迁移。

### 2.3 固定 1.42 MB 的 SWA 缓存：128-token 边界与有界重放

V4.1-Flash 的局部**滑动窗口注意力（SWA）**窗口宽 128 tokens。无论输入多长，SWA 只需留住末尾窗口，单条请求的落盘体积是定值（[L215-L232](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L215-L232)）：前 20 层 Encoder SWA，每 token 按 MXFP8 占 528 字节，每条请求存 134 个 token，合 **1.42 MB**：

\[
20\text{ 层} \times 134\text{ tokens} \times 528\text{ B} = 1{,}415{,}040\text{ B} \approx 1.35\text{ MiB}
\]

正因体量小且丢失后可定常代价重建，SWA KV 不进 3FS，单副本留在生成它的宿主机内存里。Entrypoint 集群共同维护一张按 key 分片的内存目录记录归属机器，跨机命中时走 **400G VLAN** 直接拉回。

[![SWA 滑动窗口 KV 的 128-token 存盘边界、缺失回退与有界重放](../../assets/deepseek-production-inference-deployment-qa-explained/05-swa-128-boundary-and-bounded-replay.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/05-swa-128-boundary-and-bounded-replay.svg)

*图 4　SWA KV 在 128 整数倍落盘、环形槽预留 6 位吸收投机越界，以及缺失时退回 128 token 局部重放与 Decoder 有界重放机制。*

SWA 在 `StateBlock` 里切为 `[stored 区: 前 20 层 Encoder SWA]` 和 `[dropped 区: YOCO 消费层 SWA + C2 压缩边界累加器]` 两段（[L217-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L217-L246)）。C2 压缩窗口天然对齐 128 的倍数，把存盘点卡在 128 整数倍就能直接丢弃 dropped 区，不留跨边界依赖。Prefill 只在最后一个 chunk 落盘（预留末尾 1 个 token 后向下取整到 128 倍数，不足 128 不存）；Decode 每跨过一次 128 边界就把当前窗口拷入设备副本区，由于投机解码单步最多多吐 5 个 token，环形槽在 128 窗口外多留 **6 个空位（`128 + 6 = 134`）** 吸收越界。

宿主机重启导致 SWA 丢失时，靠**有界重放（Bounded Replay）**补救。对长度为 `L` 的输入，受 YOCO 截断要求限制，最大可命中长度为 `L − 134`（128 窗口 + 6 步回溯）。系统先查 3FS 块级 KV 得到命中长度 `L1`（128 的倍数），再查 `L1 − 128` 到 `L1` 区间是否有 SWA：有则直接命中 `L1`；缺失则回退 1 个块到 `L1 − 128`，把这 128 个 token 和未命中后缀合起来跑前向，并把注意力截断在重放段内 `max(s, i − 127)` 到 `i`，仅重建近似 SWA 状态，块级 KV 不重算也不覆盖。

Decoder 侧复用了同一招：在 YOCO 的 CED 架构里，20 层 Decoder 的块级 KV 由最后一层 Encoder 隐藏状态投影得到，精确恢复 20 层 Decoder 的 SWA 需要重跑末尾 `20 × 128 = 2,560` 个 token；改用有界重放后，每次 Prefill 只在 Decoder 层跑末尾 128 个 token（仅用于本次 Decode，不写前缀缓存），Prefill 总计算量减少近一半。

## 三、跨机负载均衡：为什么线上能做到离线基准的约 80%

有了 3FS 共享存储消除前缀亲和约束，Prefill 和 Decode 就可以各自按负载特征设计调度。即便配齐四套负载均衡器，面对从几十 token 到 256K+ 剧烈波动的线上流量，真实集群大约能做到完美离线基准的 **80%**（[L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L155)）。

### 3.1 Prefill 主动拉取（Pull）与时间预算动态 Chunk

Prefill 和 Decode 的请求分发方向恰好相反：Prefill 由引擎主动向均衡器拉取，Decode 由均衡器从全局统一往下派发（[L135-L162](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L135-L162)）。

[![为什么 Prefill 用引擎主动拉取（Pull），Decode 却用均衡器全局派发（Push）](../../assets/deepseek-production-inference-deployment-qa-explained/03-prefill-pull-vs-decode-push.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/03-prefill-pull-vs-decode-push.svg)

*图 5　Prefill 侧主动拉取（含四档分桶与时间预算动态 Chunk）与 Decode 侧全局双维度派发机制对比。*

Prefill 请求按总上下文长度分为 `<16K`、`16–64K`、`64–256K` 和 `≥256K` 四档，每轮根据上一轮各档的计算配额需求占比重分引擎数，避免长文档堵死短请求。因为任意 Prefill 机都能从 3FS 命中任意前缀，引擎只需盯着当前步的剩余执行时间：剩到刚好够拉取并准备下一批输入时主动拉活，让数据准备完全重叠进当前步计算，算完无缝切下一批。

进到单机后，请求交给当前配额负载最低的 DP rank。单卡切分 Chunk 时不按固定 token 上限，而是按纳秒级时间预算 `compute_quota_limit` 反解：因为注意力耗时随已缓存前缀长度 `c` 增大，DeepInfer 用拟合好的二次模型 `cost(q, c)`（`q` 为新算 token 数）在 `32,768` token 上限内反解刚好耗尽时间预算的最大 `q`，再在 DP 组内做一次 `AllReduce MIN` 对齐预算，压平长短前缀混跑引起的卡间空等。

### 3.2 Decode 全局双维派发（Push）与视觉编码路由

Decode 请求一旦落到某台机器就会一直跑到生成结束，单台机器看不到其余节点的负载水位。Decode 负载均衡器持续收集全部实例的**运行请求数**（决定单步 batch 大小）和**总 KV 长度**（决定注意力计算与访存耗时），算出全局均值后启发式派发：短请求发给“并发少、但总 KV 很长”的卡补足批量，长请求发给“总 KV 最小”的卡分摊注意力开销，让各实例向双维均值收敛。

**Vision Encoder 负载均衡器**只做两步轻路由（[L149-L152](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L149-L152)）：Prefill 机器随机挑一台视觉编码宿主机，再把图片交给机内当前在途图像块（patch）数最少的 GPU，patch 数直接由 `(width / patch_size) × (height / patch_size)` 得出。

### 3.3 组内热点拉平：Prefill 与 Decode 的两套 EPLB 参数

解决完跨卡的请求均衡后，MoE 内部仍存在热门专家拖慢全组的问题。EPLB 给每张卡预留冗余槽位放热门专家副本，每隔 `M` 步按过去 `N` 步的热度重排并通过域内高速互联搬运权重。Prefill 与 Decode 步长和单步 token 数不同，线上配置差异明显（[L123-L132](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L123-L132)）：

| 参数项 | Prefill EPLB | Decode EPLB | 原因说明 |
| :--- | :--- | :--- | :--- |
| 每卡起始冗余专家数 | **4 个**（向上凑整为 `ep_size` 倍数） | **1 个**（如 EP64 凑整后每卡共 7 专家，不含共享专家） | Prefill 的 EP 小（2–8）、单步计算重，多留副本收益高；Decode 在 EP64 下每卡原本只存 6 个专家，多加 1 个冗余就会增加 1/7 权重读流量 |
| 热度统计窗口 | **100 步** | **1,000 步** | Prefill 单步输入几万个 token，100 步样本已够稳定；Decode 单步 token 少，需要更长窗口 |
| 重排迁移周期 | **1,000 步** | **10,000 步** | Decode 单步仅十几毫秒，10,000 步约合数分钟，避免频繁迁移干扰吐字延迟 |
| 实测 `moe_lb`（最慢卡 / 均值） | **1.074**（EP4DP4）/ **1.045**（EP2DP2） | **1.090**（EP64） | 越接近 1.0 越均衡 |

## 四、单机执行与投机解码：FP4、ZOS、NUMA 绑核与 DSpark

### 4.1 FP4 的三处落点、Mega MoE 与开源内核差距

线上落到 **FP4** 的有三个位置（[L269-L275](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L269-L275)）：主 KV Cache 为 per-16 `e4m3`（类似去掉全局 scale 的 NVFP4）；Indexer KV 为 per-32 `ue8m0` MXFP4；MoE 路由专家权重同样为 per-32 `ue8m0` MXFP4。精度更敏感的 SWA 滑动窗口 KV 留在 MXFP8。

开源内核库（DeepGEMM / FlashMLA）与内部版整体接近，只在 Indexer 和 Mega 系列内核上略有差别；开源 FlashMLA 少了一项手调 SASS 优化，Decode 核慢 **5%–10%**，折算到端到端服务性能差距**不超过 5%**（[L287-L291](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L287-L291)）。在同一高速互联域内，不管 EP 多大、batch 多小，融合算子 **Mega MoE** 都显著快于非融合实现。

### 4.2 异步调度（ZOS）与零依赖 NUMA 绑核

同步推理循环按 `schedule(N) → forward(N) → sample(N) → post-process(N)` 串联执行，后处理前必须等设备把采样结果同步回 CPU，加速卡在 `post-process(N)` 和 `schedule(N+1)` 期间只能空等。

[![异步调度（ZOS）消除设备空等与 DSpark 变长验证吞吐增益](../../assets/deepseek-production-inference-deployment-qa-explained/06-zos-and-dspark-varlen-gain.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/06-zos-and-dspark-varlen-gain.svg)

*图 6　上：异步调度 ZOS 如何把 CPU 后处理藏进下一步前向；下：DSpark 置信度变长验证在 Open-PerfectBlend 上的实测吞吐增益。*

DeepInfer 的异步调度（`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`，ZOS）把步骤错位排列（[L328-L337](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L328-L337)）：发射第 `N` 步后，CPU 立刻跑 `schedule(N+1) → launch_forward(N+1)`，趁设备算第 `N+1` 步前向时回头做 `post-process(N)` 并紧接 `launch_sample(N+1)`。Prefill 同样做了重叠：在途 chunk 提前计入缓存长度用于调度和 KV 预留，最后一个 Prefill chunk 采出的首字与占位草稿 token 直接经设备输入交给第一步 Decode。

单步耗时压到十几毫秒后，主机侧的跨 NUMA 访存和核争抢也会立刻放大 ZOS 与 GDR 的抖动。仓库里的拓扑绑核模块（[deep_cluster/topology/bind.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/bind.py) 与 [cpu.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/cpu.py)）专门做成不依赖 CUDA/CANN 运行时即可执行：先读系统拓扑确定每张加速卡或 InfiniBand 网卡（`mlx5_*`）归属的 NUMA 节点，把本地物理核按卡均分（拆分主核与超线程兄弟核），再调 `libnuma.so.1` 的 `numa_sched_setaffinity` 与 `set_mempolicy(MPOL_BIND)` 把进程调度和内存分配锁死在本地 NUMA 节点上。

### 4.3 DSpark 变长验证与并发收益边界

投机解码上，**DSpark** 不采用每条请求固定验证 5 个草稿的做法，而是用草稿模型的 **Confidence Head** 预测每个草稿位置的接受概率，结合硬件吞吐曲线按期望接受率排序，只挑边际收益最高的前缀子集送入主模型验证（[L301-L325](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L301-L325)）。Open-PerfectBlend 数据集上按 EP64/DP64 基准折算的对照如下：

| 单卡并发（seqs/rank） | 固定 5 平均验证长度 | 变长平均验证长度 | 固定 5 平均接受长度 | 变长平均接受长度 | 固定 5 估算吞吐（tok/s/卡） | 变长估算吞吐（tok/s/卡） | 变长相对固定 5 增益 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | 5.00 | 4.44 | 3.32 | 3.24 | 4,891 | 4,816 | **−1.5%** |
| `32` | 5.00 | 3.65 | 3.25 | 3.17 | 8,964 | 9,111 | **+1.6%** |
| `48` | 5.00 | 3.94 | 3.30 | 3.26 | 12,032 | 12,467 | **+3.6%** |
| `60`（线上工作点） | 5.00 | 3.58 | 3.30 | 3.21 | 13,730 | 14,466 | **+5.4%** |
| `72` | 5.00 | 3.24 | 3.29 | 3.12 | 14,962 | 15,961 | **+6.7%** |
| `96` | 5.00 | 3.24 | 3.30 | 3.15 | 16,817 | 18,660 | **+11.0%** |

变长验证把单步验证草稿数压低了约 **30%**（5.00 → 3.24–4.44），平均接受长度基本不变（3.29 vs 3.20）。16 并发下计算单元本就富余，少验草稿省下的时间抵不过微小的接受长度回落，吞吐反而低 **1.5%**；并发升到 60–96 后算力吃紧，净收益放大到 **+5.4% 至 +11.0%**。

由于开启 ZOS 后 CPU 调度第 `N+1` 步时第 `N` 步的置信度尚未返回主机，DeepInfer 让 CPU 只定全 batch 总验证预算，各请求实际验证长度交由设备端 TileLang 核函数现场计算累积概率、做全局 top-k 排序和融合重排，并写回 pinned 缓冲。

## 五、生产容灾与协议层：大 EP 故障处理、结构化输出与 Recipe

### 5.1 64 卡大 EP 的扩缩容、1 分钟宽限期与坏卡降级

64 张卡编进同一个 Decode 实例后，单条超长对话会卡住整组 64 卡缩容，坏掉 1 张卡也会导致整组通信域离线。Q&A 给出了对应的生产机制（[L249-L266](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L249-L266)）。

[![大 EP 推理集群的缩容长尾迁移与坏卡降级重启策略](../../assets/deepseek-production-inference-deployment-qa-explained/07-autoscaling-grace-and-ep-failover.svg)](../../assets/deepseek-production-inference-deployment-qa-explained/07-autoscaling-grace-and-ep-failover.svg)

*图 7　大 EP 集群的缩容 1 分钟宽限期与长尾一次性 KV 迁移，以及单卡故障后的配额兜底与健康卡降级重编。*

扩缩容指标上，Prefill 盯**未命中缓存的 token 数**，Decode 盯**当前运行请求数**，都设变化速率上限与上下界。冗余配额由两部分组成：空池里随时待命的就绪机器，以及在线实例数始终高于实时计算需求；具体红线是**配额利用率高于 0.8 时禁止缩容**。

Decode 实例收到缩容通知后先进入 **1 分钟宽限期**，停止接新请求、尽量让在途请求自然跑完；宽限期一到，仍未完成的极长尾请求连同在途 KV Cache 一次性转发给其他 Decode 实例继续生成，整组 64 卡随即释放。

单个大 EP 实例的重启耗时在**分钟级**，线上容灾靠 PE / CE 冗余配额加请求重路由兜底，不依赖把单机冷启动压到秒级。单卡故障触发重启时，平台清点当前剩余的健康卡，直接按实际拿到的卡数重新确定 EP 规模拉起实例，不让 1 张坏卡拖着其余 63 张卡长期闲置。

### 5.2 高并发协议与约束层：结构化输出离线编译与 DeepSeek Recipe

**结构化输出（Structured Output）**把语法编译与推理拆开（[L340-L351](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L340-L351)）。JSON Schema、正则或 EBNF 编译为语法自动机由专用编译机异步完成，请求进推理引擎前取回编译产物，Decode 每步只做轻量的自动机推进和合法 token 掩码。

同步开源的 Rust 组件 **DeepSeek Recipe**（[L354-L374](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L354-L374)）把 Chat Completions、Responses、Messages 三套 API 转成统一内部格式。构造提示词时，Recipe 显式记录系统插入的特殊 token 位置并直接映射其 ID，用户输入或工具返回里字面写出的 `<｜User｜>`、`<｜image｜>`、`</think>`、`｜DSML｜` 只按普通文本编码，输出解析同样按 token ID 判断，防止文本内容伪造推理结束或工具调用。由于特殊 token 边界已知，BPE 可对各段普通文本并行分词再按序拼接，降低长输入预处理延迟。流式输出侧维护跨块状态机，缓存残缺 UTF-8 字节并用增量 KMP 匹配分隔符；工具名解析完立刻下发，字符串参数分段做 JSON 转义、数组和对象原样透传，不必等整个参数体生成完毕。

## 六、按集群规模对照：8–64 卡团队与千卡集群的取舍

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

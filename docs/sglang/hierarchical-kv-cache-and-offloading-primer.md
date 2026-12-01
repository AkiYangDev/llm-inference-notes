# 多级 KV Cache 与 Offloading 入门：显存塞不下百万上下文时，HiCache、Mooncake 与 LMCache 怎么用内存和 SSD 扛流量？

在 Coding Agent 和超长文档对话场景里，你会很快撞上一堵非常现实的显存墙。

假设你有一台 8 卡服务器，扣掉模型权重、Graph 池和动态余量后，整机留给 KV Cache 的 HBM 显存大约是 150 GB。这听起来不少，可一旦线上同时有 500 个用户在进行多轮长对话（每个用户带着 64K 上下文，看完模型回复停顿 30 秒再发下一句），这 30 秒里，他的 KV Cache 早就因为 HBM 空间不足被 LRU 踢出显存了。下一轮提问一进来，机器只能老老实实把 64K 历史重新做一遍冷 Prefill。

可你低头看看同一台服务器：**就在那 640 GB 寸土寸金的 HBM 显存旁边，还插着 1 TB 到 2 TB 平时空置的宿主机内存（Host DRAM），以及几十 TB 的 NVMe SSD 硬盘！**

把这些便宜、海量的内存和 SSD 利用起来，搭建类似 CPU L1 / L2 / L3 的**多级 KV Cache（Hierarchical KV Cache）**并按需做 **KV Offloading（卸载与换回）**，就是 **SGLang HiCache**、**Mooncake** 和 **LMCache** 共同解决的核心问题。这篇文章用 6 张示意图和两笔具体的带宽算账，带你从零看清这套“以存储换算力”的架构是怎么跑通的。

## 为什么单靠 HBM 显存永远不够？三级存储金字塔全景

在现代推理基础设施里，KV Cache 不再只是显存里的临时副产品，而是被拆成三个明确层级统一管理：

- **L1 缓存（GPU / NPU HBM 显存）**：容量最小（单机几十到几百 GB）、带宽最高（数 TB/s）、单机单卡私有，只存放当前正在计算的最热上下文。
- **L2 缓存（宿主机内存 Host DRAM）**：容量比 HBM 大一个数量级（单机 1–2 TB）、通过 PCIe Gen4/Gen5 总线连接（有效带宽约 25–50 GB/s）、单机私有，专门接住刚被 L1 驱逐出来的“温”前缀。
- **L3 缓存（本地 NVMe SSD / 分布式共享缓存池）**：容量可达几十到数百 TB，经本地 NVMe 通道或跨机 RDMA 网络访问，**可以被全集群所有推理实例共享**，专门承接热点系统提示词、企业知识库和跨轮次长对话。

```mermaid
flowchart TD
    L1["L1：GPU / NPU HBM 显存<br/>容量：几十~几百 GB · 带宽：数 TB/s · 单卡私有（最热活跃数据）"]
    L2["L2：宿主机内存 Host DRAM<br/>容量：1~2 TB · 带宽：PCIe 25~50 GB/s · 单机私有（刚驱逐的温数据）"]
    L3["L3：NVMe SSD / 分布式共享池（如 Mooncake Store）<br/>容量：数十~数百 TB · 带宽：RDMA / 多盘 NVMe · 全集群共享（海量长前缀）"]

    L1 -- "HBM 紧张时异步卸载（Offload）" --> L2
    L2 -- "跨机共享或继续下沉" --> L3
    L3 -- "命中前缀时异步预取回 L1（Prefetch）" --> L1
    L2 -- "命中温前缀时经 PCIe 拉回 L1" --> L1
```

## 核心算账：“从内存/SSD 拉 KV”和“重算一遍 Prefill”，谁更划算？

Offloading 并不是无脑开启就一定变快。判断要不要从 L2 / L3 拉缓存，只需要算一笔极简单的**时间回本账**：

\[T_{\text{拉缓存}} = \frac{\text{KV Cache 体积}}{\text{PCIe / RDMA / SSD 有效带宽}} \quad \text{vs} \quad T_{\text{重算 Prefill}}\]

我们拿一条 **64K Token（65,536）** 的长上下文实际算一遍。假设在这台机器上，从零重算一遍 64K Prefill 需要 **4,000 ms（4 秒）**：

- **场景 A：传统 GQA 模型（如 Llama-3 70B，每 Token KV 约 320 KB）**
  - 64K 的 KV 总体积 = `65,536 × 320 KB ≈ 20 GB`；
  - 从 **L2 Host DRAM** 经 PCIe Gen5（按有效 40 GB/s）拉回：`20 GB / 40 GB/s = 500 ms`（比 4 秒重算快 **8 倍**！）；
  - 从 **单块 NVMe SSD**（按有效 5 GB/s）拉回：`20 GB / 5 GB/s = 4,000 ms`（和重算打平，单盘 SSD 几乎没赚头，必须靠多盘并发或 RDMA 内存池）。
- **场景 B：DeepSeek MLA 压缩架构（每 Token KV 仅约 70 KB，576 维潜向量）**
  - 64K 的 KV 总体积骤降到仅 **`4.5 GB`**！
  - 从 **L2 Host DRAM** 拉回：`4.5 GB / 40 GB/s ≈ 112 ms`（比 4 秒重算快 **35 倍**！）；
  - 哪怕从 **单块 NVMe SSD** 拉回也只要约 `900 ms`，依然大幅跑赢重算！

看懂这两组数字，你会立刻抓住多级 KV Cache 最底层的规律：**重算 Prefill 的耗时随长度呈 \(O(N^2)\) 增长，而拉取 KV 的体积只随长度呈 \(O(N)\) 线性增长！** 上下文越长、KV 压缩率越高（如 DeepSeek MLA 或 FP8 KV 量化），从内存和存储拉缓存的优势就越悬殊；相反，如果是 1K~2K 的超短 Prompt，拉缓存的固定开销可能还不如直接重算。

```mermaid
flowchart LR
    SHORT["短上下文（如 1K~2K）<br/>重算只要几毫秒，拉缓存不划算 → 直接重算"] --> CROSS["成本交叉点（Break-even）<br/>由模型 KV 体积与总线带宽共同决定"]
    CROSS --> LONG["长上下文（如 32K~128K+，尤其是 MLA 压缩）<br/>重算耗时 O(N²) 暴涨，拉 KV 仅 O(N) 线性增长 → Offloading 巨赚！"]
```

## SGLang HiCache 怎么把三级缓存跑顺？

知道了“划算”，工程上要把三级缓存跑得不卡顿，还要解决四个很实际的问题。以 **SGLang HiCache** 为例，看看它是怎么设计的：

1. **HiRadixTree 跨层目录**：在原本只管显存的 RadixCache 之上扩展出 `HiRadixTree`，树的每个节点不仅记录一段前缀，还记录这份 KV 此刻究竟住在 L1、L2 还是 L3，统一协调命中、晋升和驱逐。
2. **三种写策略（`--hicache-write-policy`）**：
   - `Write-Through（直写）`：L1 刚算完就异步写一份到 L2 / L3，最不容易丢缓存，但会消耗较多写入带宽；
   - `Write-Through-Selective（选择性直写）`：结合命中计数过滤，只把确实被多次访问的热点前缀写到下层，避免一次性请求把内存和 SSD 带宽打爆；
   - `Write-Back（回写）`：平时不写，只有当 L1 显存满了准备驱逐时才把数据落到下层。
3. **异步预取与计算重叠（Prefetch Overlap）**：请求还在排队或正在算前几层时，后台通道提前把命中的 L2 / L3 数据流式搬回 L1，避免 GPU / NPU 干等 I/O。
4. **主机内存 `page-first` 布局**：GPU 计算偏好按层存放（`layer-first`），但如果把几十层零碎的小页直接走 PCIe 搬运，大量碎包会把 DMA 带宽拖垮；HiCache 在 Host DRAM 侧改用连续大块的 **`page-first`** 布局配合零拷贝传输，尽量榨干 PCIe 带宽。

```mermaid
flowchart TD
    REQ["新请求到来 → 查 HiRadixTree"] --> HIT{"前缀命中在哪一层？"}
    HIT -- "命中 L1 HBM" --> FAST["零搬运，直接进计算"]
    HIT -- "命中 L2 DRAM / L3 存储" --> PRE["后台异步预取（page-first 零拷贝 DMA）<br/>流式搬回 L1 并与计算重叠"]
    PRE --> RUN["只计算未命中的尾部新 Token"]
    RUN --> WP["新增前缀按 Write-Through-Selective<br/>异步备份至 L2 / L3"]
```

## Mooncake 与 LMCache：把多级缓存做成“全集群共享底座”

新手在看开源社区时，经常把 **HiCache、Mooncake、LMCache** 三个名字搞混，以为它们是三个互斥的推理引擎。其实它们处于不同层级，经常搭配使用：

| 组件 | 定位 | 核心特点 |
|---|---|---|
| **SGLang HiCache** | 推理引擎内置的分层 KV 管理框架 | 负责引擎内部的 L1 HBM / L2 DRAM 管理、HiRadixTree、写策略与预取，可插拔对接外部 L3 存储 |
| **Mooncake（月之暗面 Kimi，FAST '25 最佳论文）** | **KVCache-centric** 分离式集群存储与传输底座 | 把全集群闲置的 CPU DRAM、SSD 和 RDMA 网卡池化成全局 **Mooncake Store**，配合高性能 **Transfer Engine（RDMA / GPUDirect）**，同时支撑 L3 共享缓存与 PD 分离跨机传 KV |
| **LMCache** | 面向多引擎的通用 KV 卸载与共享层 | 同时支持 vLLM、SGLang 等引擎，提供内存/磁盘分层卸载、跨实例共享与非严格前缀复用（如 CacheBlend），也可直接对接 Mooncake Store |

```mermaid
flowchart LR
    S1["SGLang 实例 1（L1 HBM + L2 DRAM）"] <--> STORE["全局共享 L3 缓存池<br/>Mooncake Store / LMCache（集群 DRAM + NVMe SSD）<br/>经高速 RDMA Transfer Engine 互联"]
    S2["SGLang 实例 2（L1 HBM + L2 DRAM）"] <--> STORE
    S3["vLLM 实例 3（L1 HBM + L2 DRAM）"] <--> STORE
```

把这张图和上一篇 [大模型推理集群路由入门](llm-cluster-cache-aware-routing-primer.md) 拼在一起，你会发现一个极妙的联动效应：**有了全局共享的 L3 缓存池后，集群路由的“热点机两难”被大幅缓解了！** 以前如果热门前缀把 Worker 0 压爆，Router 把请求分流给空闲的 Worker 1 就只能忍痛重算 128K 冷 Prefill；现在 Worker 1 接到请求后，可以直接通过高速 RDMA 从 Mooncake / LMCache 全局池里把热 KV 拉进来，**既保住了负载均衡，又不用重算 Prefill**！

```mermaid
flowchart LR
    HOT["热门前缀把 Worker 0 压满"] -- "Router 触发负载均衡分流" --> IDLE["转给空闲的 Worker 1"]
    IDLE -- "经 RDMA 从全局 L3 池直拉热 KV" --> POOL["Mooncake / LMCache 全局 L3 池"]
    POOL --> WIN["免去冷 Prefill，兼得低排队延迟与高缓存命中！"]
```

## 选型速查与新手 4 大误区

并不是所有集群都需要一开始就拉起一整套分布式 L3 缓存池，按业务阶段逐步演进最稳妥：

```mermaid
flowchart TD
    B["你的业务处于哪个阶段？"]
    B --> T1["短上下文 / 一次性问答为主<br/>只用 L1 HBM（RadixCache）即可，无需 Offloading"]
    B --> T2["单机多轮长对话，HBM 频繁把温前缀踢出<br/>开启 L2 Host DRAM（如 SGLang HiCache L2）性价比最高"]
    B --> T3["多机高并发 Agent / 百万上下文 / PD 分离<br/>接入全局 L3 共享池（Mooncake Store / LMCache + RDMA）"]
```

最后避开四个最常见的理解误区：

1. **以为“开了 Offloading 就一定比不开快”**：如果请求很短、或者几乎没有重复前缀，把 KV 搬去内存和 SSD 只会平白消耗 PCIe 带宽和 CPU，必须结合复用率开启选择性直写。
2. **以为“Decode 阶段也能把 KV 放内存里边算边读”**：Decode 每生成一个 Token 都要扫一遍全部历史 KV，PCIe 带宽只有 HBM 的几十分之一，活跃 Decode 绝不能直接读内存里的 KV；Offloading 存的是**暂时挂起的历史前缀**，要算之前必须先拉回 HBM。
3. **以为“随便插一块普通 SSD 就能扛住全集群 L3”**：单块 NVMe 的有效读带宽往往只有 5–7 GB/s，如果模型 KV 体积很大（如传统 MHA/GQA），单盘很容易跑输重算；生产 L3 通常优先池化集群闲置 DRAM，或用多盘 NVMe 阵列配高速 RDMA。
4. **以为“HiCache、Mooncake 和 LMCache 是三选一的竞争推理引擎”**：HiCache 是 SGLang 引擎内的分层调度机制，而 Mooncake Store / LMCache 往往作为它底层的 L3 共享存储与传输后端协同工作。

## 下一步怎么接着读

如果你已经打通了从单卡 HBM、多级 Offloading 到集群路由的完整架构，推荐接着读这几篇实战与原理文章：

- **回看集群侧前缀感知路由**：读 [大模型推理集群路由入门：为什么不能用普通 Nginx 轮询？](llm-cluster-cache-aware-routing-primer.md)。
- **回看单机 KV 压缩与显存账**：读 [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](../fundamentals/what-is-kv-cache.md) 和 [大模型推理显存到底被谁吃光了？](../fundamentals/llm-inference-memory-budget-guide.md)。
- **看 PD 分离与跨机 KV 交接实战**：读 [什么是 PD 分离？为什么大模型推理要把 Prefill 和 Decode 拆到不同机器](what-is-pd-disaggregation.md)。

## 参考资料

- Ruoyu Qin et al., *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*, USENIX FAST 2025 Best Paper（提出以 KV Cache 为中心的集群 DRAM/SSD 池化与 RDMA Transfer Engine）。
- SGLang Documentation, *HiCache: Hierarchical KV Caching (`HiRadixTree`, Write Policies & `page-first` Layout)*。
- LMCache Project Documentation（多级 KV Cache 卸载与跨实例共享架构）。

# 大模型推理集群路由入门：为什么不能用普通 Nginx 轮询？Prefix Cache 感知路由与 SGLang Router 原理

很多团队把大模型从“单机测试”推向“多机上线”时，都会踩进同一个看似最稳妥的坑。

单机跑一台 SGLang 实例时，因为开了 RadixCache（前缀缓存），多轮对话和 Coding Agent 的缓存命中率高达 85%，首字延迟（TTFT）稳在几百毫秒。业务量上来后，大家顺手横向扩了 8 台一模一样的机器，前面挂一个标准的 Nginx 做 Round-Robin（轮询）负载均衡。

结果上线一监控，**全集群前缀缓存命中率瞬间从 85% 暴跌到 12% 左右**，每台机器都在疯狂重算早已算过的 64K 历史上下文，TTFT 直接飙升三四倍。

问题不在 Nginx 写得不好，而在于传统 Web 服务和大模型推理服务有一个本质区别：**传统 Web 节点是无状态的（Stateless），而大模型推理节点是高度有状态的（Stateful）**，每台机器的显存里都握着几十 GB 滚烫的 KV Cache。这篇文章用 6 张示意图，带你从零看懂为什么大模型集群需要专门的 **Prefix Cache 感知路由**，以及 **SGLang Router** 怎么在“吃满缓存”和“防止热点机过载”之间走钢丝。

## 为什么普通 Nginx 轮询在大模型集群上会“反优化”？

在传统 Web 架构里，每个 HTTP 请求处理只要几毫秒，节点之间没有昂贵的本地状态，轮询（Round-Robin）或随机分发非常高效。但把这套逻辑照搬到大模型集群，立刻会撞上两堵墙：

1. **缓存粉碎（Cache Thrashing）**：同一个用户的第 1、2、3、4 轮对话被 Nginx 轮流打到 Worker 0、1、2、3。每台机器上都没有前几轮算好的 KV Cache，只好每次都把几十 K 的历史对话从头做一遍 Prefill。机器越多，单个前缀撞上同一台老机器的概率就越低（\(1 / N\)），缓存几乎彻底失效。
2. **只看连接数，看不见真实算力开销**：在 Web 服务里，1 个连接和另 1 个连接的耗时差不多；但在大模型里，Worker 0 上可能正压着 4 条 128K 长文档在做重型 Prefill，Worker 1 上只是 4 条 20 字短问答马上要结束。普通负载均衡眼里两边都是“4 个活跃连接”，继续往 Worker 0 塞新请求，直接把 Worker 0 拖进长尾排队。

```mermaid
flowchart LR
    subgraph RR["普通 Nginx 轮询（缓存粉碎）"]
        U1["同一用户第 1~4 轮对话"] --> W0["Worker 0（重算历史）"]
        U1 --> W1["Worker 1（重算历史）"]
        U1 --> W2["Worker 2（重算历史）"]
        U1 --> W3["Worker 3（重算历史）"]
    end

    subgraph CA["Prefix Cache 感知路由"]
        U2["同一用户第 1~4 轮对话"] --> HIT["全部定向发往持有热 KV 的 Worker 0<br/>历史前缀 100% 复用，只算最新一轮提问"]
    end
```

## 一致性哈希（Session Affinity）够用吗？

有后端经验的工程师看到这里，马上会提出一个直觉方案：“按 `user_id` 或 `session_id` 做黏性会话（一致性哈希），让同一个用户永远落到同一台机器，不就解决了吗？”

黏性会话确实比纯轮询强得多，但它依然扛不住现代大模型业务里最常见的两个场景：

1. **跨用户共享前缀**：在企业知识库 RAG、客服系统 Prompt 或全团队共用同一代码仓库上下文的 Coding Agent 里，100 个不同的 `user_id` 会带着**同一份 64K 公共前缀**涌进来。如果只按 `user_id` 哈希，这 100 个人还是会被打散到 8 台机器，8 台机器各自重复算一遍、各自浪费 64K 显存！
2. **热门前缀引发单机雪崩**：如果某一个热门 Agent 模板突然迎来流量高峰，硬绑死在某一台 Worker 上，那台机器排队几十秒，而旁边的机器却空转晒太阳。

```mermaid
flowchart TD
    G1["第 1 代：Nginx 轮询 / 随机<br/>完全无视 KV Cache，缓存命中率跌至 1/N"] --> G2["第 2 代：Session 一致性哈希<br/>保住单用户多轮，但跨用户共享前缀依然碎裂且易单机过载"]
    G2 --> G3["第 3 代：Cache-Aware 路由（如 SGLang Router）<br/>按内容前缀匹配 + 动态负载安全阀，兼顾命中率与均衡"]
```

## SGLang Router 核心原理：近似前缀树 + 双阈值防热点

为了同时解决“跨用户共享前缀”和“热点机过载”，**SGLang Router（`sgl-router`）** 给出了一套非常轻量又实用的架构，核心由两个部件组成：

### 1. 网关侧的“近似前缀树（Approximate Radix Tree）”

Router 自己既不存 KV Cache，也不会每来一条请求就发 RPC 去挨个盘问 8 台 Worker“你显存里现在还有什么前缀”（那样网关延迟直接爆炸）。

它的做法是在 Router 内存里，为每台 Worker 维护一棵轻量的**字符级近似前缀树**：只要 Router 曾经把一条以某段前缀开头的请求发给过 Worker 2，就在 Worker 2 的树上记一笔。新请求到来时，Router 直接在本地内存里做一次极快的前缀树查找，就能算出每台 Worker 的**前缀匹配比例**；只要最高匹配比例超过 `--cache-threshold`（比如 `0.5`），说明那台 Worker 极有可能握着滚烫的 KV Cache。

### 2. 防热点安全阀：何时强行切回最短队列？

光有缓存亲和性还不够，必须防止热门前缀把单台 Worker 压垮。SGLang Router 实时统计各台 Worker 当前在途负载的最大值（\(\text{max\_load}\)）和最小值（\(\text{min\_load}\)），并用两个阈值共同判定集群是否失衡：

\[\text{max\_load} - \text{min\_load} > \text{balance\_abs\_threshold} \quad (\text{默认 } 32)\]

\[\text{max\_load} > \text{min\_load} \times \text{balance\_rel\_threshold} \quad (\text{默认 } 1.0001)\]

只有当**绝对差值和相对比例两个条件同时满足**时，Router 才判定集群严重倾斜，立刻从“缓存优先模式”切换到“负载均衡模式”，强行把新请求导流到当前最空闲的 Worker，宁可多做一次冷 Prefill，也绝不让热点机排队雪崩！

```mermaid
flowchart TD
    REQ["新请求到达 SGLang Router"] --> CHK{"集群是否严重失衡？<br/>max - min > abs_threshold 且<br/>max > min × rel_threshold"}
    CHK -- "是（过载保护触发）" --> LB["切换负载均衡模式<br/>直接发给当前负载最轻的 Worker"]
    CHK -- "否（集群尚均衡）" --> TREE["查询各 Worker 近似前缀树<br/>计算最长前缀匹配比例"]
    TREE --> HIT{"最高匹配比例 ≥ cache_threshold？"}
    HIT -- "是（命中热缓存）" --> CACHE["发往前缀匹配最长的 Worker<br/>吃满 RadixCache 红利"]
    HIT -- "否（全新请求）" --> LB
```

## PD 分离集群里，Router 还要多干哪两件事？

当集群规模进一步扩大、采用 [PD 分离](what-is-pd-disaggregation.md)（Prefill 节点池与 Decode 节点池物理拆开）时，Router 的角色会从单纯的“选 1 台机器”升级为**双池撮合调度器**（如 `sgl-router --pd-disaggregation`）：

1. **给 P 池选机（主打 Cache-Aware）**：Prefill 节点最怕重复算 128K 长前缀，因此 Router 优先用近似前缀树把共享前缀的请求送给已经有缓存的 P 节点，同时用双阈值防止单个 P 节点排队过长。
2. **给 D 池选机（主打负载与显存余量均衡）**：Decode 节点并不直接吃输入前缀缓存，它最怕显存池塞满触发 Retract 或并发超过最大图档，因此 Router 在 D 池侧更关注在途请求数与显存余量，挑选最轻的 D 节点。
3. **下发 P → D 交接配对**：Router 把选出的 P 节点和 D 节点配成一对，协调两者通过 RDMA / HCCS（例如 Mooncake 或 Ascend MemFabric）完成跨机 KV Cache 传输，随后由 D 节点直接向客户端流式吐字。

```mermaid
flowchart LR
    C["客户端请求"] --> R["SGLang PD Router<br/>双池协调网关"]
    R -- "1. 按前缀缓存亲和选 P 节点" --> P["Prefill 池（P0 / P1 / P2）<br/>复用热前缀，算出新增 KV"]
    R -- "2. 按负载与显存余量选 D 节点" --> D["Decode 池（D0 / D1 / D2）<br/>满血图重放，稳定流式吐字"]
    P -- "3. 跨机高速 KV 传输（RDMA / HCCS）" --> D
    D -- "4. 流式 SSE 返回用户" --> C
```

## 近似前缀树的现实挑战：Router 猜的缓存也会“过期”

虽然本地近似前缀树极快、几乎零延迟，但它有一个天生的工程边界：**Worker 真实显存里的 RadixCache 会因为显存紧张而按 LRU 策略把旧前缀踢掉（Eviction），而 Router 如果不知情，就可能出现“假命中（Stale Cache View）”**。

比如 10 分钟前 Worker 0 算过一份 64K 文档，Router 树上还记着它；但这 10 分钟里 Worker 0 涌进了大量新流量，早就把那份 64K KV 淘汰了。如果 Router 继续把新请求发给 Worker 0，结果到了本地一看还是冷计算。

工程上通常用两种手段把这种视图漂移控制在极小范围内：

- **定期树驱逐（Eviction Interval）**：Router 侧按固定周期清理长时间未命中的旧前缀分支，近似模拟 Worker 的 LRU 淘汰节奏；
- **异步状态上报（Telemetry / KV Event Sync）**：在更大型的集群路由器里，Worker 定期或按批把真实的 KV 淘汰和新增事件异步推回给 Router，让网关视图更贴近真实显存。

```mermaid
flowchart LR
    W["Worker 真实显存 RadixCache<br/>随新流量涌入按 LRU 淘汰旧前缀"] -. "无同步时产生视图漂移（假命中）" .-> R["Router 近似前缀树"]
    R --> FIX["工程校准手段：<br/>1. Router 侧定期超时衰减清理<br/>2. Worker 异步上报真实 KV 驱逐事件"]
```

## 路由选型速查与新手 4 大误区

不同阶段的集群，没必要一开始就上最重的架构，可以按当前规模对号入座：

```mermaid
flowchart TD
    Q["你的集群目前是什么形态？"]
    Q --> S1["单机多卡（1 个引擎实例）<br/>无需外部 Router，靠引擎内 DP / TP 调度即可"]
    Q --> S2["多机纯短问答、无共享前缀<br/>最少活跃请求数（Least-Requests）即可"]
    Q --> S3["多机长对话 / RAG / Coding Agent<br/>必上 Cache-Aware 路由（如 SGLang Router）"]
    Q --> S4["大规模 PD 分离集群<br/>采用 PD 双池协同 Router（P 吃缓存，D 保均衡）"]
```

最后再避开四个集群扩容时最常踩的误区：

1. **以为“挂个 Nginx 轮询就能让 8 台机器吞吐线性翻 8 倍”**：在长上下文和高前缀复用场景下，轮询会粉碎缓存，导致每台机器把大量算力浪费在重复 Prefill 上。
2. **以为“缓存命中率越高越好，应该把同一前缀永久锁死在一台机”**：如果不配负载保护阈值，热门前缀瞬间就会把单机排队打爆，排队等 10 秒换来的“缓存命中”远不如去空闲机花 1 秒冷算。
3. **以为“按 `user_id` 做黏性会话就能替代 Cache-Aware 路由”**：黏性会话只能救单用户多轮对话，救不了跨用户共享同一套 System Prompt、工具定义或知识库的场景。
4. **以为“路由做好了就万事大吉，不用管 Prompt 写法”**：哪怕 Router 精准把请求送到了同一台 Worker，只要前端在 System Prompt 开头塞了动态时间戳或错了一个换行符，本地 RadixCache 依然会全 Miss（详见 [为什么错一个换行符就能废掉前缀缓存？](../fundamentals/tokenization-chat-template-and-vocab-primer.md)）。

## 下一步怎么接着读

如果你已经把单机引擎和集群路由连成了一整张网，接下来可以顺着这几篇文章继续深入：

- **看 PD 分离底层交接与选型账**：读 [什么是 PD 分离？为什么大模型推理要把 Prefill 和 Decode 拆到不同机器](what-is-pd-disaggregation.md)。
- **看单机 RadixCache 与 KV 压缩原理**：读 [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](../fundamentals/what-is-kv-cache.md)。
- **看多 DP 场景下 128K 前缀缓存压测怎么防止预热跑偏**：读 [把 128K 前缀缓存场景跑准](../performance/128k-prefix-cache-benchmark-calibration.md)。

## 参考资料

- SGLang Documentation, *SGLang Router (`sgl-router`): Cache-Aware Load Balancing & PD Disaggregation Routing*（说明近似前缀树、`cache_threshold`、`balance_abs_threshold` 与 `balance_rel_threshold` 切换机制）。
- Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, NeurIPS 2024（RadixAttention 前缀树缓存原理）。

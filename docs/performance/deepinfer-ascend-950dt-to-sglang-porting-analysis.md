# DeepInfer 的 Ascend 950DT 源码拆解：哪些优化值得移植进 SGLang，怎么排优先级？

2026 年 12 月 1 日，DeepSeek 公布了 DeepSeek-V4.1-Flash 的线上运行数据，对照平台是华为昇腾 **950DT-PC16 UBL128** 和一列标着“某竞品”的对照卡。翻开 DeepInfer 仓库自带的 [推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L17)，对照硬件直接写明为 **NVIDIA SM100**，两边的闲时单卡小时收入（17.6 美元与 47.5 美元）完全对应。

表里有两组数字放在一起看很耐人寻味。950DT 的单卡 Prefill 非命中满载吞吐只有 SM100 的 **33.5%**（26.03K 对 77.74K tok/s），但首字时延（TTFT）中位数只比 SM100 慢了 **72 ms**（277 ms 对 205 ms）；与此同时，SM100 集群按 **1:1** 配 Prefill 和 Decode 卡，950DT 集群却配成了 **1.24:1**。而在几天前的 2026-11-28，DeepInfer 刚推送了一轮面向 Ascend 950DT 的系统更新，一口气补上了 1GB 大页 KV Cache、UDMA 动态专家重排、融合注意力、Mega-MHC、采样与校验全入图等一整套底层改造。

如果你正在用 **SGLang** 跑 Ascend 950DT，眼下最实际的问题不是泛泛评价 DeepInfer 强不强，而是我们在 SGLang 里已经落地了 MegaMoE、DSpark 和动态 EPLB，DeepInfer 还有哪些真正拉开差距的机制没有迁进来，按预估收益和迁移难度又该怎么排先后顺序。

本文源码核对基于固定版本 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`（核对日期 2026-12-01）。全文严格区分三类证据：DeepSeek 公开的线上运行数据与 Q&A 实测表、DeepInfer 源码中可直接核实的 950DT 实现路径，以及本站此前在 SGLang Ascend 950DT 上记录的同负载实测数据；对未上机验证的跨框架收益，一律标明为基于机制与瓶颈的预估区间。

## 从线上数据倒推 950DT 真正的瓶颈

开始翻源码前，先把 2026-12-01 下午 16:00–18:00 这一时段公开的线上数据原图和逐项比值放在一起算清楚。对刚接触超节点部署的读者，先交代一下硬件代号。`950DT-PC16 UBL128` 指的是单机 16 张 Ascend 950DT 加速卡，通过 Unified Bus（灵衢高速总线）互联成 128 卡规模的超节点域，用来承载大专家并行（Wide-EP64/128）。

[![DeepSeek-V4.1-Flash 2026-12-01 实际线上运行数据原图](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)

*图 1　DeepSeek-V4.1-Flash 线上数据原表（2026-12-01 16:00–18:00），对照平台为 950DT-PC16 UBL128 与 SM100。*

把两列数字拿来做比值，再反推出几个原表没有直接印出来的运行态指标，950DT 集群的强项和短板就清晰了。

| 指标 | 950DT-PC16 UBL128 | SM100（某竞品） | 950DT / SM100 | 背后的工程含义 |
| --- | ---: | ---: | ---: | --- |
| Prefill 非命中满载吞吐 | 26.03K tps/卡 | 77.74K tps/卡 | 33.48% | 纯算力差距最大的一环，约 SM100 的 1/3 |
| Prefill 含命中满载吞吐 | 929.6K tps/卡 | 2.776M tps/卡 | 33.49% | 97.20% 缓存命中把有效吞吐放大了 35.7 倍 |
| TTFT P50 / P90 | 277 ms / 459 ms | 205 ms / 380 ms | 慢 72 / 79 ms | 平均输入 98.44K，实际非命中仅约 2.76K tokens |
| Decode 单卡吞吐 | 7.409K tps/卡 | 17.84K tps/卡 | 41.53% | Decode 相对效率比 Prefill 高出约 8 个百分点 |
| Decode 单用户输出速度 | 137.9 tps | 238.9 tps | 57.72% | 单 token 平均间隔 7.25 ms（SM100 为 4.19 ms） |
| 反推稳态单卡并发请求数 | 约 53.7 req/卡 | 约 74.7 req/卡 | 71.9% | 用单卡吞吐除以单用户速度得到，950DT 少 28% |
| P:D 卡数配比 | 1.24 : 1 | 1 : 1 | — | 恰好等于 41.53% ÷ 33.48% = 1.2404 |

[![从线上数据倒推 950DT 的四条瓶颈与 1.24:1 配比来源](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)

*图 2　把 SM100 设为 100% 基准后，950DT 四项核心指标的相对比例与闲时收入验算。*

用四笔简单的算术，就能把开头那几个反直觉现象全部解开。

第一笔账解释 **1.24:1**。Prefill 阶段 950DT 只有 SM100 的 33.48%，Decode 阶段 950DT 能跑到 SM100 的 41.53%。两数相除正好是 1.24：

\[
\frac{41.53\%}{33.48\%} \approx 1.2404
\]

为了匹配同等比例的 Decode 吞吐，950DT 集群必须多配 24% 的 Prefill 卡。再按表底的闲时定价（缓存命中 0.02 元/M、未命中 1 元/M、输出 4 元/M，Prefill 按 80% 负载算）验算一遍收入。950DT 一张 Prefill 卡每小时消化非命中 token 约 74.97M（收 74.97 元）加上命中 token 约 2,602.3M（收 52.05 元），合计约 **127.0 元/卡·时**；一张 Decode 卡每小时产出 26.67M token，收 **106.7 元/卡·时**。按 1.24:1 加权平均正好是 **117.9 元/卡·时**（按 6.7 汇率折合 17.6 美元）。同样口径算 SM100，P 卡 379.3 元/时、D 卡 256.9 元/时，1:1 平均正好 318.1 元/时（47.5 美元）。在这套定价下，Prefill 卡的单位创收甚至略高于 Decode 卡，所以优化 950DT 时不能只盯着 Decode，**Prefill 降算力、提利用率与 Decode 提并发、压发射开销同样值钱**。

第二笔账解释 **为什么算力差 3 倍，TTFT P50 只差 72 ms**。线上平均输入长度高达 98.44K tokens，但平均缓存命中率达到 **97.20%**（背后是保存超过 72 小时的 3FS 持久化缓存），真正需要算的非命中后缀长度平均只有大约 2.76K tokens：

\[
98{,}440 \times (1 - 0.9720) \approx 2{,}756\text{ tokens}
\]

再配合 DeepSeek-V4.1-Flash 的 YOCO 解码器有界重放（后文详拆），后半部分解码器层只需算最后 140 个 token，几乎省掉一半 Prefill 计算量。实算段缩短之后，TTFT 里的固定成本就会浮出水面，包括长上下文访问近 100K 历史 KV 时的 TLB miss、KV 加载与计算的重叠效率，以及 aarch64 主机侧的调度和后处理延迟。

第三笔账解释 **137.9 tps 单用户速度对 Host 的苛刻要求**。单用户每秒吐 137.9 个 token，折算下来每 token 只有 **7.25 ms**。在 DSpark 投机解码平均每步接受 3.2 个左右 token 的工作点下，一整轮设备前向、采样验证和草稿生成加起来也只有大约 **23 ms**。Ascend 950DT 配套的是 aarch64 主机，单核频率低于高端 x86 服务器；如果采样、结构化输出掩码或草稿模型没有全部进计算图，每步几十次零碎小算子下发和隐式同步，很容易吃掉 2–4 ms，直接拉低 10%–20% 的输出速度。

第四笔账藏在 **53.7 对 74.7 的并发差距**里。用单卡 Decode 吞吐除以单用户输出速度，950DT 稳态每卡约 53.7 条并发请求，比 SM100 的 74.7 条少了 28%。除了算力带宽和延迟 SLA 限制，[推理部署 Q&A 的 Engram 章节](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88) 与 [environ.py 的开关定义](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 透露了一个关键事实：**DeepInfer 在 Ascend NPU 上目前还没有实现 Engram 词表的 CPU Offload，全部 Engram 权重被迫常驻 NPU HBM**。这既解释了 950DT 显存余量受挤压的原因，也给 SGLang 留出了一处可以率先补齐的空间。

## 先划清边界：DeepInfer 开源了什么，SGLang 又做到哪一步？

谈移植之前最容易犯两个错。一是把 DeepInfer 当成一套完整在线服务去照搬，二是忽略 SGLang 在 Ascend 950DT 上已经做完的工作，把已有能力当缺口重复列一遍。先看 DeepInfer 整个 950DT 软件栈的四层结构与开源边界。

[![DeepInfer Ascend 950DT 四层架构全景与开源边界](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)

*图 3　DeepInfer 950DT 技术栈的四层划分。虚线框为未开源的线上集群组件，实线框为仓库内可直接读到源码的离线引擎与算子层。*

DeepInfer 的开源定位非常克制，它只放出支撑线上服务的**单实例与超节点推理引擎核心**（Apache-2.0 协议），运行在 Python 3.12、torch-npu 2.13 和 CANN 9.3 之上。仓库里真正高价值的 950DT 资产分布在四处。

最底层是 **Vendor 四大 950DT 算子库与 SHMEM 构建链**。在 [build_vendor.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L13-L17) 和 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L18-L25) 中，Ascend 平台直接编译安装 `DeepSelect`、`FlashMLA`、`DeepEP-Ascend`、`DeepGEMM-Ascend`，以及启用 `ACLSHMEM_UDMA_SUPPORT=ON` 和 `-DACLSHMEM_MULTI_LINK_SUPPORT=ON` 的 `cann_shmem`。

往上一层是 **34 个 950DT 专属 TileLang 算子**，集中在 `deepinfer/model_executor/layers/tilelang_ops/asc/`。它们用 `tilelang.ascend.language` 的 `SimdVF` / `SimtVF` 和 UB 多缓冲流水写成，覆盖 KV 量化读写、融合采样校验、结构化输出 bitmask 应用、设备端变长 MTP 调度等所有非 GEMM 杂项。

并行配套的是 **950DT 专属内存、通信与主机拓扑代码**，包括 `ACL_MEM_MALLOC_HUGE1G_ONLY` 1GB 大页 KV 分配、AscendC `__vector__` 写的 UDMA 融合异步 GET 专家搬运核、`pinned_mem_register:True` 与 `aclrtHostRegisterV2` 零拷贝主机内存映射，以及通过 `/sys/class/ubcore` 读取 950DT 设备所属 NUMA 节点的绑核工具。

最上层是 **全链路图捕获与零开销异步调度（ZOS）**。主模型、目标采样验证和 DFlash 草稿三套计算图共享一个内存池顺序回放，Prefill 与 Decode 的 CPU 后处理全部与下一轮设备前向重叠。

至于 DeepInfer **没有开源**的三块（基于 3FS 10+2 纠删码与 100 PiB SSD 的分布式 KV 存储、完整 E/P/D 分离线上编排、集群级 Prefill/Decode 负载均衡器），恰恰是 SGLang 社区长期深耕的强项。对照本站此前在 Ascend 950DT 上的多轮 SGLang 实测与设计记录，可以先把 SGLang 的已有能力和真实缺口钉死。

SGLang 在 950DT 上已经跑通了 [单机 PD 分离与 DSpark 投机解码](ascend-950dt-single-node-pd-optimization.md)、[八卡主模型 MegaMoE 解码](deepseek-v41-flash-megamoe-decode.md)（PR #50691）、[DSpark 置信度自适应验证规划器](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md)、[动态 EPLB 间隔自适应与选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md)（PR #53290），以及 [SWA 共享前缀尾部池预算](sglang-swa-prefix-tails-and-context-length.md)。真正拉开差距的，往往不是“有没有这个功能”，而是**底层契约、传输通道、图捕获完整度和主机侧细节**。比如同样开了 MegaMoE，SGLang 每步多付了约 0.89 ms 的输入整理费；同样开了动态 EPLB，SGLang 走 HCCL 批量 P2P 一次搬运曾卡住 1.56 秒，而 DeepInfer 换成了 UDMA 单边异步 GET。

带着这些具体差距，下面把 DeepInfer 的 10 个 950DT 移植点按 **P0、P1、P2** 三个梯队逐一拆解。

## P0 梯队：投入最小，或直接决定 950DT 性能上限

P0 梯队放三件事。前两件改动面很小、几天就能落地，属于先拿稳收益、搭好地基的快赢项；第三件直接决定 950DT 算力与带宽上限，适合拆成子项持续推进。

### 第 1 位：KV Cache 1GB 大页分配与全 rank 最小可用对齐

在平均接近 100K 的长上下文场景里，Paged Attention 每次都要按页表在几十 GB 的 HBM KV 池里跳跃读取数据。硬件访问显存虚拟地址时，需要靠 **TLB（转译后备缓冲器）** 把虚拟地址翻译成物理地址。你可以把 TLB 想象成贴在字典封面上的速查索引，条目数量很有限。如果 KV Cache 按常规 2MB 页分配，64 GB 的池子要占掉 **32,768 条**页表项，随机查历史块时极容易反复触发 TLB miss，拖慢访存流水；换成 **1GB 大页**后，同样 64 GB 只需要 **64 条**页表项，单条 TLB 覆盖面直接放大 512 倍。

DeepInfer 在 950DT 上把这件事做得很彻底，全部代码不到百行。底层在 [asc_utils.cpp 的 `alloc_tensor()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L83-L103) 中，只要 `is_kvcache=true`，就把申请长度向上对齐到 `1ULL << 30`（1 GiB），并显式传入 `ACL_MEM_MALLOC_HUGE1G_ONLY` 强制走 1GB 独占大页池；其余普通分配走 `ACL_MEM_MALLOC_HUGE_FIRST`。更细致的是多卡防 OOM 保护。因为每张卡上的 1GB 连续大页剩余量可能不同，[platform.py 的 `get_free_1g_bytes()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L176-L238) 通过 `ctypes` 直接查 `libascendcl.so` 的 `aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G=10)`，随后 [base.py 的缓存规划逻辑](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/base.py#L266-L289) 先把计划总字节按 1 GiB 向下对齐，再对全组所有 rank 的 1GB 可用块数做一次 `all_reduce(MIN)`，按最紧那张卡收缩块数。

```cpp
// deepinfer/csrc/asc_utils.cpp L88-L93
const aclrtMemMallocPolicy policy =
    is_kvcache ? ACL_MEM_MALLOC_HUGE1G_ONLY : ACL_MEM_MALLOC_HUGE_FIRST;
const size_t request =
    round_up_page_size(size, is_kvcache ? kHuge1GPageSize : kRequestAlignUnit);
const aclError ret = aclrtMalloc(&ptr, request, policy);
```

SGLang 目前的 NPU `TokenToKVPool` 默认用 `torch.empty` 走 `NPUCachingAllocator`，没有强制走 1GB 大页池。这项改造几乎零架构侵入，在 `sgl-kernel-npu` 暴露一个 `alloc_huge1g_tensor` 并在池初始化阶段替换分配器，1–2 天就能跑出对照数据。在 64K–128K 长上下文稀疏 MLA 场景下，预期能稳定换来 **3%–10%** 的访存收益与更平稳的 P90 尾延迟，是整份清单里投入产出比最高的一项。

### 第 2 位：950DT 运行时三件套（Pinned 零拷贝、UB/NUMA 绑核与 ACL IPC）

这一项本身不一定把峰值算力拉高多少，但它直接决定 aarch64 主机抖不抖，以及后面“采样入图直读 CPU 内存”能不能成立。DeepInfer 在这里沉淀了三个非常实在的 950DT 工程细节。

第一块是强制 Pinned 零拷贝映射。[platform.py 初始化阶段](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L107-L116) 要求在导入 `torch_npu` 之前，把 `PYTORCH_NPU_ALLOC_CONF` 加上 `pinned_mem_register:True`，同时显式报错拦截与之冲突的 `pin_memory_expandable_segments:True`。对共享内存或外部分配的 Host 缓冲区，则通过 [platform.py 的 `pin_host_memory()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L240-L253) 调用 `aclrtHostRegisterV2(..., ACL_HOST_REG_PINNED=0x10000000)`，一旦注册失败立刻打 warning 告警，避免退化成 pageable 慢拷贝却悄无声息。有了同地址映射后，[MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50) 就能让 NPU 核函数直接零拷贝读写 CPU 上的 pinned 张量。

第二块是 950DT UB 控制器级 NUMA 绑核。aarch64 多路服务器 NUMA 节点多，如果卡 0 的 worker 进程漂到了远端 NUMA 的 CPU 上，跨片访问 pinned 内存与驱动提交延迟都会放大。[deep_cluster/hardware/ascend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/hardware/ascend.py#L65-L176) 不依赖 `torch_npu` 初始化，直接读取 `/sys/class/ubcore/udma*` 并通过 `/dev/davinci_manager` 的 `ioctl` 查询每张逻辑卡对应的真实 UB 端点与 NUMA 节点，再由 [bind.py 的 `bind_numa()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/topology/bind.py#L82-L108) 同时绑定 CPU 亲和性与 `MPOL_BIND` 内存策略。

第三块是 ACL IPC 2MB 对齐与跨进程标志。多进程间共享 NPU 显存时，[asc_utils.cpp 的 IPC 封装](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L32-L72) 踩过两个驱动坑并写成了硬校验：导出地址必须 2MB 对齐，且必须带 `ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION`；跨卡导入必须带 `ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS`，否则跨进程或跨卡访问会直接报 `507899` 内部错误。

这三块都是高内聚的独立模块，迁入 SGLang 的 NPU `Platform` 与进程启动器大约 3–5 天工作量，能先把主机侧抖动和零拷贝通道理顺。

### 第 3 位：升级 MegaMoE 零拷贝生产契约，补齐 950DT 融合大核

这一项是决定 950DT 算力上限的核心工程，但必须先把“SGLang 已经做了什么”和“DeepInfer 真正快在哪里”分清。

在本站之前的 [八卡 Ascend 950DT MegaMoE 实测](deepseek-v41-flash-megamoe-decode.md) 里，SGLang 通过 PR #50691 已经接上了 CANN `arch35` 的 MegaMoE，满载（C304）下整批输出吞吐提升了 **6.02%**。但把设备时间线拉大之后，我们抓到了一个刺眼的拖累：40 层专家本体一共省下 **2.65 ms**，进入 MegaMoE 之前的**输入整理（adapter）却多花了 0.89 ms**，抵消掉三分之一的收益；等到并发降到每卡 1 条请求时，这笔约 0.9 ms 的固定整理费甚至让 MegaMoE 反比分段 MC2 更慢。

那 DeepInfer 为什么敢在 [推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L283-L285) 里说“无论 EP 规模还是 batch 大小，超节点域内 Mega MoE 都明显快于非融合 MoE”？翻开源码，答案就在上游生产者的指针契约里。

[![SGLang 现行 MegaMoE 输入整理路径与 DeepInfer 零拷贝契约对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)

*图 4　SGLang 现行 MegaMoE 在进算子前多一道过滤与重打包整理；DeepInfer 把 `sym_buffer` 指针直接下沉到上游 `mega_mhc` 和 `bf16_mega_gate`，原地写完直接算。*

整条链路靠三处源码配合完成。首先，在 [hc.py 的 `_mega_mhc()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220-L260) 中，前一层子块的 residual post、本层的 pre mix、RMSNorm 和 MXFP8 量化被融合进单个 `deep_gemm.mega_mhc` 核，并直接接收 `out=(sym_buffer.x[:num_tokens], sym_buffer.x_sf[:num_tokens])`（由 [mlp.py 的 `fused_norm_cast_kwargs()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L280-L307) 构造），把量化后的激活和 scale 原地写进对称缓冲，省掉一次完整张量搬运。

紧接着，在 [mlp.py 的 `gate_forward()` 与 `mega_moe_forward()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L386-L403) 中，路由器直接调用 `deep_gemm.bf16_mega_gate`，不仅把输出目标直指 `out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens])`，还把 `mask=input_metadata.valid_token_mask` 传进核内屏蔽图填充行，同时完成逻辑到物理专家映射与 EPLB 逻辑计数。走到 [fp8_fp4_mega_moe](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L549-L560) 时（950DT Decode 自动传入 `low_latency=True`），完全不需要外挂 adapter 重打包。

注意力侧也遵循同样的“消除 BF16 中间往返”原则。[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L49-L117) 接入了 `FlashMLA` 的 `fused_norm_rope_attn_rope_cast`，直接吐出 per-32 量化的 `(fp8, sf)`；随后 [attn.py 的 `_wv_and_o_proj()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L219-L240) 用 `deep_gemm.fp8_einsum` 直接产出 FP8 供 `out_proj` 消费；在 950DT 32 AI Core 的特定形状下，[v41f_projections.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L29-L154) 进一步融合出 `v41f_qkv_lora` 与 `v41f_wv_o_proj`，Top-K 选块与采样则走原生 `deep_select.interface.topk`。

把这条 Vendor 融合核链条完整接进 SGLang，Decode 预期收益在 **25%–50%+**（相对纯分段路径；即便相对 SGLang 现有 MegaMoE，光消掉 0.89 ms 整理费加上 Mega-MHC 与 FP8 注意力融合也有可观增量），Prefill 预期 **15%–30%**。因为接口改造涉及 `SymmBuffer` 生命周期和权重预变换，建议拆成三步落地：先做 `mega_mhc / mega_gate → sym_buffer` 零拷贝改造打掉 0.89 ms 整理费，再接 `fused_norm_rope_attn_rope_cast + fp8_einsum` 直出 FP8，最后按需合入 32-Core 专用的 `v41f_*` 融合投影。

移植时有一个 950DT 专属细节必须盯紧。**Ascend 上 UE8M0 scale 是按 `torch.int16` 打包每 2 个 scale，而 CUDA 是按 `torch.int32` 打包每 4 个 scale**（见 [platform.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L158) 与 [hc.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L259-L260)），切不可直接照抄 CUDA 侧的 `sf_words` 步长公式。

## P1 梯队：把单卡效率推向超节点生产稳态

P0 打好算子与显存底子后，P1 的四项优化分别对应线上最痛的四个系统瓶颈：Decode 后半段发射气泡、动态 EPLB 搬运卡顿、Prefill 算力吃紧，以及多卡 DP 长短请求互等。

### 第 4 位：Target Sampling + 校验 + SO 掩码 + DFlash 全入 ACLGraph

前面算过，950DT 线上 Decode 每步只有约 23 ms。SGLang 的主模型前向已经跑在 ACLGraph 里，但只要到了输出层之后（如 `lm_head`、结构化输出的 xgrammar bitmask 应用、投机解码的拒绝采样以及草稿模型的前向与采样），一旦有一段退回 Eager 模式，在 aarch64 上每步就会多出一串 Host 发射延迟。

DeepInfer 2026.11.28 版本专门针对这一点做了彻底的图化收口，结构非常清晰。

[![Decode 全链路三图共享内存池捕获与 ZOS 异步重叠时间线](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)

*图 5　主模型、TargetSampling 和 DFlash 三套设备图共用一个 `graph_memory_pool` 顺序回放，结构化输出掩码留在 pinned CPU 内存由图内核直接读取，CPU 同步重叠上一步后处理。*

这里有三处设计非常实用。第一，主模型图 [cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L140-L142)、目标采样图 [target_sampling_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L36-L106) 和草稿图 [dflash_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L75) 顺序跑在同一条流上，**共用同一个 `graph_memory_pool`**，Logits 等巨型中间张量全部复用同一片图内存池，不会因为多录两张图就把显存翻倍。

第二，常规写法里准备温度、top-p、top-k、seed、验证位置、stop token 等参数往往要做十几次零碎 H2D 拷贝。DeepInfer 改用单个 TileLang 核 [asc/prepare_verification_input.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17-L111) 在回放前一次性把所有行级控制字段和图 padding 写到位；而在图内，[asc/structure_output.py 的 `apply_token_bitmask_tl`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17-L78) 直接通过第 2 项建立的 mapped pinned memory 读 CPU 上的 xgrammar 掩码，连 H2D 拷贝都省了，最后在图外 record `replay_done` 事件保护 CPU 下轮复用缓冲。

第三，950DT 移植时要注意两处平台限制。在 [cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L125-L126) 里明确写明 Ascend NPU **不支持 `keep_graph=True`**，同时 [graph_timer_asc.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/graph_timer/graph_timer_asc.cpp#L7-L19) 也尚未实现图内节点插桩计时，SGLang 迁移时应继续使用图外 event pair 测整图耗时。

对 SGLang 而言，把采样、投机校验、xgrammar 掩码和 Draft 完整收进共享池 ACLGraph，工作量约 1–2 周。在 950DT 低中并发以及开启结构化输出或 DSpark 时，预期可为单用户 Decode 速度带来 **10%–25%** 的改善。

### 第 5 位：动态 EPLB 权重搬运换底（ACLSHMEM + UDMA 单边异步 GET）

这一项和本站此前刚定稿的 [Ascend PD 分离动态 EPLB 选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md) 形成了很直接的互补。

在那篇设计文档的开篇，我们记录过一组真实的 950DT Profiling 证据：早期 trace 里，一次动态 EPLB 更新导致前台 `VERIFY → DRAFT` 宿主间隔被拉长到 **1,687.56 ms**（正常中位数只有 20.74 ms），其中 **480 次 HCCL 批量收发事件的设备活动并集就占了 1,557.84 ms**。正因为 HCCL 批量 P2P 搬一次太贵，我们才在控制面上设计了留出评分和选择性迁移门控，尽量跳过收益不大的搬运。

控制面负责“少搬”，传输面负责“真要搬时别卡死”。DeepInfer 给出的 950DT 传输面解法非常利落：弃用双边 HCCL P2P，改用 **ACLSHMEM 对称镜像 + AscendC UDMA 单边异步 GET**，整套代码只有大约 500 行，高度自包含。

[![EPLB 专家权重搬运：常规 HCCL 批量 P2P 对比 950DT ACLSHMEM UDMA 单边异步 GET](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)

*图 6　HCCL 批量 P2P 依赖双边握手排队；DeepInfer 把全部远端搬运打包进一张 SoA 描述符表，单核按 `(peer, qp)` 分片发起单边 UDMA GET，并在专用流上重叠。*

沿着 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L224)、[udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18-L56) 和 [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L94-L220) 读一遍，整套数据流分四步跑完。首先，建链时按集群规模自适应切换 QP 拓扑：`peer_count <= 8`（单机内）配置 **4 个 direct MESH QP**，并把 QP 0 和其余 QP 分别绑定到 `ACLSHMEM_NET_LAYER_0` 与 `ACLSHMEM_NET_LAYER_1` 打满多链路带宽；`peer_count > 8`（跨机超节点 EP64/128）自动切换为 **1 个 CLOS QP**，改为按 peer 并行避免拥塞。

接着，Host 端把所有待搬运专家槽位的 `(dst, src, bytes)` 按 `src_rank` 分组并按 `bytes` 降序排好（先发射大块、后补小块，压低尾块长尾），打包成连续 `int64` SoA 表，经 pinned memory 一次异步 H2D 上传。

随后，设备侧单个 AscendC `__global__ __vector__` 核按 `block = peer_index * qp_count + qp_idx` 分配任务，换算对端注册的 `remote_heap + offset`，循环发射 `aclshmemi_udma_read`，最后 `aclshmemx_udma_qp_quiet` 收尾。因为是单边 GET，对端卡不用参与发包编排。

最后，[NpuUdmaShuffleOps.remote_read()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L191-L220) 把远端 GET 丢到独立的 `_remote_stream`，与本卡本地专家拷贝和下一层的路由规划并行重叠，再用事件把结果交回主计算流。

把这套 `NpuUdmaShuffleOps` 和 `udma_copy.asc` 接进 SGLang `EPLBManager` 作为 950DT 传输后端，同时保留 SGLang PR #53290 已有的间隔自适应与选择性迁移控制面，就同时解决了“少搬”和“快搬”两件事。唯一前置依赖是按 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L23-L25) 编译开启 `ACLSHMEM_UDMA_SUPPORT=ON` 与多链路支持的 `cann_shmem`，并保证参与重排的专家权重满足连续存储与 2MB 镜像对齐。

### 第 6 位：YOCO Decoder SWA 有界重放（`compact` 模式）与独立 128 对齐状态槽

回到开头那个 1.24:1 的账本。950DT 的 Prefill 算力是 SM100 的 1/3，如果目标模型是 DeepSeek-V4.1-Flash 这种 **YOCO / CED（因果编码器-解码器）+ SWA 混合架构**，Prefill 每省掉 1% 的多余计算都能直接缓解 P 卡压力。

新手可以这样理解 YOCO（You Only Cache Once）的省算力原理。模型前半部分（编码器层）读完整个非命中输入段并产出全局块 KV；后半部分（解码器层）的全局块 KV 直接由最后一层编码器的隐藏态投影而来，**不需要每一层重新算一遍全局历史**。后半部分每层唯一还需要各自维护的，是滑动窗口注意力（SWA）的局部近期状态。按精确数学推导，要把 20 层解码器的 SWA 状态完全还原，每层依赖前面 128 个位置，20 层叠加就需要从末尾往前倒推重算 **2,560 个 token**。

DeepInfer 采用的折中方案是**有界重放（SWA Bounded Replay）**。在编码器到解码器的交界处，开启 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` 与 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`（128 滑窗宽度加上投机回退冗余），由 [yoco.py 的 `compact_yoco_boundary()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) 直接把前序 token 从 `hidden_states`、`residual`、`topk_indices` 中裁掉，只留最后 140 个 token 进入后半部分解码器层，并把注意力窗口截断在重放段以内。根据 [推理部署 Q&A 的说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L235-L246)，这让解码器层的 Prefill 重算开销降成与上下文长度和层数无关的常数，**总 Prefill 计算量直接省掉将近一半**；同时，编码器层如果遇到 Block KV 命中但 SWA 缓存缺失，也只需回退 1 个 128-token 块做有界重放，不再破坏整段 Block KV 的前缀复用。

[![YOCO SWA 有界重放与 ZOS 变长投机验证双机制示意](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)

*图 7　上：YOCO `compact` 模式在模型中途裁掉前序 token，仅保留末尾 140 token 进入解码器层；下：异步调度（ZOS）下变长投机验证如何解耦 CPU 总预算与 NPU 逐请求切分。*

配套存储上，DeepInfer 不把 SWA 混进 Paged Block KV，而是单独给每条请求分配固定大小的 `StateBlock`（[cache_engine.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L90-L160)），拆成“需持久化的编码器 SWA 区”和“仅存活于推理期的解码器 SWA 区”，并在每跨过 128-token 边界时在设备内做副本拷贝，额外多留 6 个环形缓冲槽吸收最多 5 token 的投机越界。

SGLang 目前已有 [SWA 尾部池预算（`--swa-prefix-tails`）](sglang-swa-prefix-tails-and-context-length.md)，但在 `ForwardBatch` 执行中途做 `compact` 截断（含 CP 跨卡重组）以及按 128 边界独立托管 StateBlock 仍有改造空间。如果业务主力模型就是 DeepSeek-V4.1-Flash，这一项的 Prefill 收益极高，优先级可以直逼 P0；若以标准 MLA 或 GQA 模型为主，则可按模型路线排在 P1。

### 第 7 位：Prefill 后处理 ZOS 重叠与二次代价模型动态 Chunk 预算

SGLang 已经具备成熟的 Overlap Scheduler，但把细节对照 DeepInfer 的 [worker.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L89-L197) 和 [Prefill 负载均衡说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L135-L144)，仍有两处可以补齐的实用机制。

第一处是 Prefill 侧完整后处理重叠。在 DeepInfer 的 ZOS 下，Prefill 与 Decode 走完全统一的 `execute_model_step()` 流水，在途 Prefill 分块提前计入已缓存长度参与下一轮调度与 KV 预留，且最后一块 Prefill 采样出的首 token 和占位草稿直接通过设备张量喂给首个 Decode step，省掉 P 末块到 D 首步之间的 Host 往返停顿。

第二处是二次代价模型反解动态 Chunk 大小。常规 Chunked Prefill 固定一个 token 上限（如 16K 或 32K）。但在长短请求混跑的 DP 组里，算 4K 个新 token 时，前面带着 4K 缓存前缀和带着 100K 缓存前缀，注意力计算耗时差别很大；固定 token 预算会让长前缀 rank 拖慢整个 DP 组的同步点（这与本站 [Prefill chunk 选型分析](deepseek-v4-prefill-chunk-size-selection.md) 的观察一致）。DeepInfer 给每步 Prefill 设一个纳秒级时间预算 `compute_quota_limit`，用拟合出的二次代价函数 `cost(q, c)`（`q` 是新算 token 数，`c` 是已缓存前缀长度）反解出刚好填满时间预算且不超过 32,768 token 的最大 `q`，再在 DP 组内做一次 `AllReduce MIN` 对齐预算。

这两处改动对 SGLang 现有调度器侵入度都不高（约 1 周工作量），在混合长度真实流量下对收敛 TTFT P90 和提升 950DT Prefill 利用率（预计 +3%–8%）非常划算。

## P2 梯队：高并发再榨 5%–10% 与长期工具链能力

### 第 8 位：置信度驱动的变长投机验证（MTP Varlen）与 ZOS 设备端重算

本站此前在 [DSpark 自适应 Verify 拆解](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md) 中已经讲透了置信度预算分配的数学原理：不是给每条请求一刀切验证 5 个草稿，而是按前缀存活概率降序排队，把验证算力集中投给最可能命中的位置。DeepInfer 公开的 Open-PerfectBlend 实测表（[inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L309-L316)）给出了很清楚的收益曲线。

| 单卡并发（seqs/rank） | 定长-5 平均验证长 | 变长平均验证长 | 定长-5 接受长 | 变长接受长 | 变长相对定长-5 吞吐收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5.00 | 4.44 | 3.32 | 3.24 | -1.5% |
| 32 | 5.00 | 3.65 | 3.25 | 3.17 | +1.6% |
| 48 | 5.00 | 3.94 | 3.30 | 3.26 | +3.6% |
| 60 | 5.00 | 3.58 | 3.30 | 3.21 | **+5.4%** |
| 72 | 5.00 | 3.24 | 3.29 | 3.12 | **+6.7%** |
| 96 | 5.00 | 3.24 | 3.30 | 3.15 | **+11.0%** |

这张表有两个很实在的落地点。第一，**低并发（16）时变长验证反而略亏（-1.5%），到了 950DT 线上稳态并发（约 54）开始拿到约 +4%–5% 净收益，高并发（96）能冲到 +11%**。第二，DeepInfer 真正值得借鉴的不是公式本身，而是**怎么让变长验证和异步调度（ZOS）和平共处**（见图 7 下半部分）。

异步调度时，CPU 正在排第 `N+1` 步的计划，可第 `N` 步的置信度还在 NPU 上算着、没回到 CPU。如果在 CPU 上干等，异步重叠就废了。DeepInfer 在 [mtp_varlen.hpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L24-L250) 中用双堆动态中位数（`ForwardRuntimeEstimator` 与 `SamplerRuntimeEstimator`）在线跟踪上下文长度变化对每档图耗时的斜率，只拿已经回到 CPU 的 **第 `N-2` 步置信度**来决定第 `N+1` 步全组统一的图档总预算 `total_q`（DP 间支持上中位数 `simple` 或联合归约 `complex` 同步）。

真正分配到每条请求各自验几个 token，则推迟到设备端完成。950DT 上用单个 TileLang 核 [asc/schedule_mtp_varlen.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L160) 直接读取设备显存里刚刚出炉的 **第 `N-1` 步最新置信度**，在核内完成累乘、全局 Top-K 排位、前缀和 `cu_seqlens_q` 生成，并通过 mapped pinned memory 把最终的 `seqlens_q_cpu` 写回主机供采样元数据修正。

这套机制对 DSpark、EAGLE 和 MTP 通用，但与异步调度器、图档选择和设备端元数据修正耦合较深，建议等 P0 和 P1 稳态跑通后再在 P2 阶段落地（预计 2–3 周）。

### 第 9 位：950DT TileLang 算子工程与寄存器 LUT 量化内核

`deepinfer/model_executor/layers/tilelang_ops/asc/` 里的 34 个算子展示了 Ascend 950DT 编写非 GEMM 融合小算子的另一条路：不必每个拼接、量化、掩码核都手写大段 AscendC C++，而是用 `tilelang.ascend.language` 的 `SimdVF` / `SimtVF` 直接操控向量寄存器与 UB 多级流水。

举一个很精巧的细节。在 [asc/kv_quant.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L34-L105) 中，FP4 KV Cache 使用 `e4m3` scale（只有 3 位尾数，共 8 种尾数取值），代码没有在向量单元上做昂贵的 FP32 除法求倒数，而是在一个向量寄存器里建了一张 8 项倒数查表 `_RECIPROCAL_BITS`，通过 `vselr` 指令查尾数倒数再直接对指数做减法，既避开了除法吞吐瓶颈，又严格保证解码后的量化 scale 与缓存存储值位级一致。

如果 SGLang 考虑在 950DT 镜像里引入 `tilelang-ascend` 来加速杂项算子迭代，必须提前防住一个生产坑。DeepInfer 在 [examples/README.md](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L28) 里明确提示，**Ascend 平台首次运行编译模型和图像 TileLang 算子可能耗时超过 20 分钟**。因此在 SGLang 里引入 TileLang 不能依赖线上冷启动现场 JIT，必须把预编译产物或持久化 `DEEPINFER_JIT_CACHE_DIR` 打包进容器镜像。

### 第 10 位：950DT 批不变推理与确定性采样

对于强化学习（RL）训推对齐和精度回归排查，我们在 [换个 batch 为什么答案会变](same-prompt-different-batch-numerics.md) 里讨论过浮点归约顺序引发的分叉。DeepInfer 在 950DT 上已经把批不变推理和确定性采样完整打通。注意力侧向 FlashMLA 透传 `enable_batch_invariant=True`（[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L133)）；采样侧 [asc/fused_sample.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L22-L178) 锁定词表归约分块 `LSE_BD` 保持归约树不变，并基于 `(seq_seed, sample_position)` 做无状态确定性伪随机采样。

需要注意它的性能代价。开启 `DEEPINFER_BATCH_INVARIANT=1` 后，[v41f_projections.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L40) 会主动关闭 `v41f_wv_o_proj` 和 `v41f_qkv_lora` 两个激进融合核，换取跨 batch 逐位一致。SGLang 的 GPU 侧已有 batch-invariant 支持，把这两处 950DT 开关和固定分块采样补齐大约 1 周，适合按 RL 或精度回归需求排入 P2。

## 全局排期总表、SGLang 的独立突破点与别照搬的两块代码

把上面 10 个移植点和 1 个独立突破点画到同一张“预估收益 × 迁移难度”四象限地图里，整个排期顺序很清楚。

[![DeepInfer 950DT 到 SGLang 移植点收益与难度矩阵](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)

*图 8　按 950DT 端到端预估收益与迁移难度绘制的四象限排期图。*

| 排名 | 梯队 | 移植点 | 950DT 预估收益 | 迁移难度 | 相对 SGLang 现有 950DT 实现的净增量 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| 1 | P0 | KV Cache 1GB 大页分配 + 全 rank 最小可用对齐 | 长上下文 3%–10%，降 TLB miss 与尾抖动 | 极低（1–2 天） | 补齐 `TokenToKVPool` 默认非 1G 独占池缺口 |
| 2 | P0 | Pinned 零拷贝映射 + UB/NUMA 精准绑核 + ACL IPC | 压稳 aarch64 主机抖动，解锁图内直读 | 低（3–5 天） | 补齐 `ubcore` NUMA 解析与 `aclrtHostRegisterV2` |
| 3 | P0 | MegaMoE 零拷贝契约 + Mega-MHC / Fused Attn / FP8 einsum | Decode +25%–50%+，Prefill +15%–30% | 中~高（2–4 周，可拆分） | 消掉现有 MegaMoE 约 0.89 ms 整理费并补齐融合核 |
| 4 | P1 | TargetSampling + SO Bitmask + DFlash 全入共享池 ACLGraph | Decode 单用户速度 +10%–25% | 中（1–2 周） | 把游离在主图外的采样、校验与草稿全部收进设备图 |
| 5 | P1 | EPLB 权重搬运：ACLSHMEM + UDMA 单边异步 GET | 攻克 EP64/128 搬运阻塞，稳住 `moe_lb` | 中（1–2 周） | 替换曾耗时 1.56 s 的 HCCL 批量 P2P，与 PR #53290 互补 |
| 6 | P1 | YOCO Decoder SWA 有界重放（`compact` 模式）与独立 StateBlock | V4.1-Flash Prefill 算力直省约 40%–50% | 中高（2–3 周） | 补齐层中途 token compact 截断与 128 对齐状态槽 |
| 7 | P1 | Prefill 后处理 ZOS 重叠 + 二次代价动态 Chunk `cost(q, c)` | Prefill +3%–8%，收敛 DP 同步尾延迟 | 低~中（1 周） | 补齐 P 末块到 D 首步直连与按前缀长度动态反解 chunk |
| 8 | P2 | 变长置信度投机验证（MTP Varlen）+ ZOS 设备端重算 | 稳态并发 +4%–6%，高并发可达 +11% | 中高（2–3 周） | 打通自适应验证规划与 Overlap Scheduler 的设备端联动 |
| 9 | P2 | 950DT TileLang 算子链 + 寄存器 LUT FP4/FP8 KV 量化 | 降低杂项带宽与 AscendC 维护成本 | 中（含 AOT/JIT 缓存建设） | 为 `sgl-kernel-npu` 补轻量融合小算子路径，须防冷编译 |
| 10 | P2 | 950DT 批不变推理与确定性采样 | RL 训推对齐与精度回归刚需（略损吞吐） | 低~中（1 周） | 对齐 SGLang GPU 侧 batch-invariant 能力 |

### SGLang 可以率先突破的一处：950DT 的 Engram CPU Offload

前面拆解线上数据时已经看到，950DT 稳态单卡 Decode 并发大约只有 **53.7 req/卡**，比 SM100 的 **74.7 req/卡**低了 28%。而 DeepInfer 在 [environ.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 里直接把 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 对 Ascend 写死为 `True`，在 [engram.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/engram.py#L217) 里也跳过非 GPU 的 Host 指针零拷贝注册。在 GPU 上，Engram 词表常驻本地主机内存，前向开始时由 NIC 发起单边 RDMA 读在后台把词表搬进显存，释放出大片 HBM 空间；但在 Ascend 950DT 上，DeepInfer 还没把这条路径做出来。

如果 SGLang 结合 Ascend 950DT 的 Host 内存卸载通道（例如异步 H2D 预取或 MemFabric），在模型前向开头与 Attention/MoE 重叠预取 Engram 词表，就能率先把这批常驻 HBM 腾出来，直接换成更高的 Decode 并发槽位与更宽裕的 KV 驻留空间。这是少数几处 SGLang 不必追着 DeepInfer 跑、反而有机会先交出更好结果的方向。

### 明确不要从 DeepInfer 照搬的两块代码

吸收外部框架的优化时，知道什么不搬和什么要搬同样重要。

第一块不要照搬的是 **DeepInfer 的离线 `LLMEngine` 与 C++ `Scheduler` 整体外壳**。DeepInfer 开源版为了贴合内部离线压测与生产单实例剥离了在线 API 服务、前缀树缓存管理与完整 PD 分离编排；而 SGLang 自身的 RadixAttention、Overlap Scheduler、PD 分离、HiCache/Mooncake 以及 PR #53290 的动态 EPLB 控制面已经非常完整。更合理的做法是把 DeepInfer 的 950DT 能力拆成**内存分配器、通信传输后端、融合算子契约和图捕获子模块**逐一嵌进 SGLang，而不是重构 SGLang 的调度骨架。

第二块不要照搬的是 **[patch_imports.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/npu_ops/patch_imports.py#L96-L142) 的 `builtins.__import__` 全局劫持与 `transfer_to_npu` 魔法重定向**。DeepInfer 作为单模型家族专用引擎，用 import hook 和 `torch.cuda` 伪装成 `torch.npu` 来减少早期跨平台改动量可以理解；但在需要长期承接数十种模型和多种后端的 SGLang 里，这类隐式劫持会显著增加排查成本。所有 950DT 能力都应继续走 SGLang 清晰的 `Platform`、`AttentionBackend`、`FusedMoE` 和 `EPLB` 后端分发接口。

如果现在就要拉分支动手，一条稳妥的推进节奏已经很明确：第一周拿下 `#1 1GB 大页 KV` 和 `#2 Pinned 零拷贝与 UB/NUMA 绑核`；第二至四周双线推进 `#3 MegaMoE 零拷贝契约`（先消掉 0.89 ms 整理费）和 `#5 UDMA EPLB 传输后端`（接上现有动态 EPLB 控制面）；接着按业务侧重点，长上下文 Prefill 吃紧先做 `#6 YOCO SWA compact`，单用户 Decode 延迟吃紧先做 `#4 采样校验全入 ACLGraph`。

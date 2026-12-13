# AI 推理的宿主机瓶颈入门：CPU 绑核、NUMA、PCIe 拓扑、Pinned Memory 与大页内存为什么能卡死千亿模型

一台装满 8 张 H100 或昇腾 910C/950DT 的推理服务器刚上线，模型权重、SGLang 配置和并发压测脚本跟实验室完全一样，TPOT 却比基线慢了 25%，长上下文切到主机 KV 卸载时带宽直接掉了一半，Profiling Trace 里还能看到规律性的几十毫秒空白断崖。把所有 GPU / NPU Kernel 查了一遍，算子本身一行没慢，慢全慢在“还没进卡”的宿主机上。

千亿模型推理虽然 99% 的浮点算力跑在 GPU 或 NPU 上，但每一步 Decode 的调度循环、Token 采样回传、Kernel 发射、PCIe 与 RDMA 网卡收发、Host KV Cache 换入换出，以及 Engram 静态表读取，全压在宿主机 CPU、主内存控制器和 PCIe 交换树上。只要宿主机在 NUMA 跨节点、CPU 绑核、PCIe 拓扑、Pinned Memory 或大页内存这五个环节里踩中任意一个，昂贵的加速卡就会大段空转等宿主机。

## 加速卡这么快，宿主机怎么能把它卡死

很多人刚接触推理性能调优时，习惯把服务器当成“一个大 CPU + 一堆加速卡”的扁平黑盒。实际上，现代八卡服务器内部是一张分区域、分总线、有物理距离约束的立交桥。

在一次在线推理请求里，宿主机有四条路径直接卡在加速卡的脖子上。

第一条是**步间调度与发射关键路径**。千亿 MoE 模型开图（CUDA Graph / ACL Graph）跑 Decode 时，单步设备计算往往只有 15 到 25 毫秒。如果宿主机 CPU 降频、线程跨核迁移、容器被 cgroup 限流，或者网卡中断冲进推理进程所在的核，Python 调度器和图发射队列只要晚吐出 3 毫秒，整张卡这一步就直接丢掉 15% 的吞吐。在单核性能偏弱的 aarch64 主机上，这条路径被放大得尤为明显。

第二条是**小体积控制面数据往返**。每一轮 Decode 都要在主机和设备之间传递新生成的 token ID、KV 页表映射、投机解码草稿元数据以及结构化输出 bitmask。体积只有几十 KB，但如果底层走了可分页内存的同步拷贝，就会强制卡住整条异步发射流水线。

第三条是**大体积数据面走 PCIe 搬运**。开启 HiCache / LMCache 把长上下文 KV Cache 卸载到主机 DRAM，或者把 Engram 几十 GB 的静态查表参数放在主机内存按需拉取，抑或是 PD 分离与 EP 专家并行走 GPUDirect RDMA 跨机传张量，数据必须穿过内存控制器、PCIe Root Complex、PCIe Switch 和网卡。只要物理拓扑没对齐，标称 64 GB/s 的总线实际跑出来不到 15 GB/s。

第四条是**Linux 内核后台机制的隐形打断**。AutoNUMA 自动迁页、透明大页同步内存整理（`defrag=always`）、Swap 换页和未隔离的网卡软中断，平时在监控均值里几乎看不见，发作一次却能把单步推理硬生生冻住几十甚至上百毫秒，直接打穿线上 P99 延迟 SLA。

```mermaid
flowchart TD
    subgraph S0["CPU Socket 0（NUMA Node 0）"]
        C0["CPU 核 0 到 63<br/>调度 / 图发射 / 采样"]
        D0["本地 DRAM 0<br/>Host KV / Pinned Pool / 大页"]
        RC0["PCIe Root Complex 0"]
        C0 --- D0
        C0 --- RC0
    end

    subgraph S1["CPU Socket 1（NUMA Node 1）"]
        C1["CPU 核 64 到 127"]
        D1["本地 DRAM 1"]
        RC1["PCIe Root Complex 1"]
        C1 --- D1
        C1 --- RC1
    end

    S0 <-->|"跨 Socket 互联总线<br/>UPI / xGMI / HCCS（带宽低、延迟翻倍）"| S1

    subgraph IO0["PCIe Switch 0（挂在 Node 0 下）"]
        G0["GPU / NPU 0..3"]
        N0["RDMA NIC 0..3"]
    end

    subgraph IO1["PCIe Switch 1（挂在 Node 1 下）"]
        G1["GPU / NPU 4..7"]
        N1["RDMA NIC 4..7"]
    end

    RC0 --- IO0
    RC1 --- IO1
```

*图 1　双路八卡 AI 推理服务器的宿主机物理骨架。CPU、内存、PCIe Switch、加速卡和网卡各自归属不同的 NUMA 域，跨区绕路是大量隐性瓶颈的根源。*

顺着图 1 里的数据物理路径，下面逐个拆解五类最常把千亿模型卡死的宿主机瓶颈。

## NUMA 亲和与跨节点访问，为什么内存带宽会直接腰斩

在一台双路服务器上，两颗物理 CPU 各自直接焊着一半的 DDR5 内存条（如果 BIOS 开启了 Sub-NUMA Clustering，即 SNC，或者 AMD EPYC 的 NPS 分区，一颗 CPU 内部还会再切成 2 个或 4 个更小的 NUMA Node）。这种结构叫 **NUMA（Non-Uniform Memory Access，非统一内存访问）**。

“非统一”三个字字面就是全部真相。CPU 0 访问焊在自己身边的本地内存 DRAM 0，直接走片上内存控制器，延迟大约 70 到 90 纳秒，整颗 CPU 的本地内存带宽可达 250 到 400 GB/s；但如果 CPU 0 去读写挂在 CPU 1 名下的远端内存 DRAM 1，请求必须穿过两颗 CPU 之间的互联总线（Intel UPI、AMD xGMI 或鲲鹏 HCCS），绕进 CPU 1 的内存控制器取完数再原路送回来。在 Linux 的 `/sys/devices/system/node/*/distance` 距离矩阵里，本地访问距离标为 `10`，跨 Socket 远端访问距离通常跳到 `21` 或更高，实测延迟上涨 1.5 到 2 倍，多核并发读带宽直接腰斩。

在大模型推理里，NUMA 错配最常以三种方式发作。

第一种是**进程与加速卡不在同一个 NUMA Node**。GPU 0 物理上插在 Node 0 的 PCIe 槽位上，驱动它的 Worker 进程却被 Linux 调度到了 Node 1 的 CPU 核上，同时按 Linux 默认的“首次接触分配策略（First-Touch）”把 Host KV Cache 内存申请在了 Node 1 的 DRAM 里。结果 GPU 0 每次从主机内存拉取 KV 块，数据都得从 DRAM 1 出发，穿过 UPI/xGMI 跨到 Node 0，再下到 PCIe Root Complex 0 进卡，把跨 Socket 总线塞得水泄不通。

第二种是**严格绑核后忘了关 AutoNUMA（`numa_balancing = 1`）**。Linux 默认开启 `/proc/sys/kernel/numa_balancing = 1`，内核会定期把正在使用的用户态内存页悄悄标成不可访问，故意触发次缺页异常（Minor Page Fault），借机统计“哪个 CPU 访问这页最多”，再把内存页在后台搬到对应节点。对已经按卡做好 CPU 和内存亲和绑定的推理服务来说，AutoNUMA 不仅多余，还会周期性地制造页表失效和迁页毛刺。

第三种是 **`zone_reclaim_mode = 1` 触发的提前回收卡顿**。如果 `/proc/sys/vm/zone_reclaim_mode` 被设成了 `1`，当本地 NUMA Node 内存吃紧时，内核不会借用对端节点的空闲内存，而是立刻原地冻结分配请求，强行扫描回收本地页缓存，直接拖出长尾卡顿。

```mermaid
flowchart LR
    subgraph GOOD["本地亲和路径（distance = 10）"]
        direction TB
        GC0["Worker 0 绑在 Node 0 CPU"]
        GD0["Pinned KV Pool 在 Node 0 DRAM"]
        GP0["PCIe RC 0 直达 GPU 0"]
        GC0 --> GD0 --> GP0
    end

    subgraph BAD["跨 NUMA 绕路路径（distance >= 21）"]
        direction TB
        BC1["Worker 0 跑在 Node 1 CPU"]
        BD1["First-Touch 把内存分在 Node 1 DRAM"]
        BUPI["被迫横穿 UPI / xGMI 互联总线<br/>延迟翻倍、多卡争抢带宽腰斩"]
        BP0["再下发 PCIe RC 0 进 GPU 0"]
        BC1 --> BD1 --> BUPI --> BP0
    end
```

*图 2　NUMA 本地亲和路径与跨节点绕路路径对比。加速卡、控制它的 Worker 进程和它的主机缓存必须落在同一个 NUMA 域内。*

## CPU 绑核、超线程争抢与隐藏的 OS 干扰源

解决了大方向上的 NUMA 归属，下一步要管的是 CPU 核级调度。

不绑核的情况下，Linux CFS 调度器为了均衡散热和整体负载，会不断把推理进程里的线程在几十个核之间挪来挪去。每次跨核迁移，原本热在当前核心 L1/L2 私有缓存里的 Python 对象、RadixCache 前缀树节点和页表项全部失效，必须重新从 L3 甚至主存里倒腾一遍。对于每步只有十几毫秒的 Decode 调度循环，这种缓存抖动叠加起来非常可观。

更常见、破坏力大十倍的事故是 **OpenMP 线程数爆炸**。一台 8 卡 128 核的服务器起 8 个 TP/DP Worker 进程，如果不显式设置 `OMP_NUM_THREADS`（比如设为 `1` 到 `4`），PyTorch 和底层科学计算库默认按整机逻辑核数开线程池。8 个进程瞬间拉起 `8 × 128 = 1024` 条计算线程抢 128 个核，上下文切换和自旋锁争抢直接把 CPU 打到 100%，GPU 却因为收不到发射指令大片闲置。

做好绑核时，还有四类容易被忽略的操作系统细节必须一并清理。

第一是 **SMT 超线程兄弟核争抢**。现代 x86 CPU 开启超线程后，1 个物理核暴露成 2 个逻辑核（可在 `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` 查到配对关系）。它们共享同一套物理运算单元和 L1 缓存。如果把 `ModelRunner` 主线程和日志采集、HTTP 网关或者重度 Tokenizer 线程绑进了同一个物理核的两个兄弟逻辑核上，主线程照样会被抢占抖动。

第二是 **CPU 频率策略与深睡状态（Governor 与 C-state）**。很多新上架的裸金属服务器默认把 `scaling_governor` 配成 `powersave` 省电模式，同时允许 CPU 进入 C6 以上的深度休眠状态。Decode 期间 CPU 发完一批 kernel 后会空闲几毫秒，省电策略立刻把频率压低甚至把核心睡死；等下一轮步间同步到来时，CPU 唤醒加爬频就会白白吃掉几十到上百微秒。推理主机必须把所有业务核锁死在 `performance` 模式。

第三是 **容器 cgroup CFS 限流（`nr_throttled`）**。在 Kubernetes 上部署推理 Pod 时，如果运维按常规微服务习惯配了过紧的 CPU `limits`（对应 cgroup v2 的 `cpu.max`），进程在 Prefill 分词或突发批处理时几毫秒内就把一个 100 ms 周期的配额花光了，内核会在剩下的几十毫秒里强行冻结整个容器里的所有线程。在 GPU Profiling Trace 上，这种冻结表现得像一段毫无征兆的 30 到 80 毫秒真空断崖，去查 `/sys/fs/cgroup/cpu.stat` 里的 `nr_throttled` 和 `throttled_usec` 就能当场抓现行。

第四是 **网卡与 NVMe 中断（IRQ / softirq）冲进业务核**。高并发 PD 分离或 RDMA 集群里，400G 网卡每秒会产生海量硬中断和 `NET_RX` 软中断。如果中断亲和（`/proc/irq/*/smp_affinity_list`）正好落在推理 Worker 绑定的核上，主线程会反复被打断。合理做法是在每个 NUMA 节点划出固定几个核专职处理 OS 杂务、HTTP 网关和网卡中断，把剩余干净的物理核按卡均匀分给各路 Worker。

这里补充一条昇腾 NPU 机型特有的拓扑事实。像双 die 封装的昇腾 910C（A3 机型，8 颗物理封装含 16 个逻辑 `davinci` die），同一颗物理封装里的两个 die 之间走高速片内 SIO 直连，绑核时绝对不能把同封装的两个 die 拆到不同 NUMA 节点，否则片内协同进程会跨节点通信；反过来，在采用 UB（灵衢）或 HCCS_SW 交换互联的等距机型上，NPU 到所有 CPU 节点天然等距，`npu-smi info -t topo` 本来就没有单卡 NUMA 亲和列，此时按 NUMA 节点均衡切片即可，不必强行硬配不存在的亲和映射。

```mermaid
flowchart TD
    subgraph CHAOS["未治理的宿主机 CPU 状态"]
        direction LR
        U1["8 个 Worker 未设 OMP_NUM_THREADS<br/>上千线程互抢 128 核"]
        U2["进程随 CFS 跨核跨 NUMA 漂移<br/>L1/L2 缓存反复失效"]
        U3["powersave 降频与 cgroup 限流<br/>网卡 IRQ 冲进业务核"]
    end

    subgraph CLEAN["按卡隔离的宿主机 CPU 编排"]
        direction LR
        P0["Node 0 杂务与 IRQ 专核<br/>OS / HTTP / Tokenizer / NIC 中断"]
        P1["Node 0 推理专核<br/>Rank 0..3 独占互不重叠物理核<br/>OMP_NUM_THREADS 受控"]
        P2["Node 1 推理专核<br/>Rank 4..7 独占互不重叠物理核<br/>performance 锁频 + 零 cgroup 限流"]
    end

    CHAOS --> CLEAN
```

*图 3　混乱争抢的宿主机 CPU 调度与按卡隔离绑核方案对比。把业务发射核与杂务、中断核物理切开，才能保住低抖动的 TPOT。*

## PCIe 拓扑错配，怎么把 64 GB/s 拖成 15 GB/s

算完 CPU 和内存，数据真正进出加速卡要走 **PCIe 总线**。先记住两条带宽基准线：

- **PCIe Gen4 x16** 理论单向带宽约 **31.5 GB/s**，扣除协议开销后的有效载荷大约在 **25 到 26 GB/s**。
- **PCIe Gen5 x16** 理论单向带宽约 **63 GB/s**，有效载荷大约在 **50 到 55 GB/s**。

在一台插了 8 张 GPU 和 8 张 400 Gbps（50 GB/s）RDMA 网卡的机器上，卡与卡、卡与网卡之间并不是两两直连的，而是挂在一棵树状的 PCIe 拓扑上。在 NVIDIA 机器上敲一句 `nvidia-smi topo -m`，屏幕上会跳出一张由 `PIX`、`PXB`、`PHB`、`NODE`、`SYS` 组成的矩阵。新手最容易直接略过这几个缩写，其实每个词都直接对应着物理走线和实测带宽：

| 拓扑代号 | 物理连接路径 | 经过 CPU Root Complex 吗 | 跨 Socket 总线吗 | 对 GPUDirect RDMA / P2P 的影响 |
| :--- | :--- | :--- | :--- | :--- |
| `PIX` | 挂在**同一个 PCIe Switch** 下 | 否（交换芯片内直接转发） | 否 | 最佳，可跑满 400G 网卡或单路 x16 线速 |
| `PXB` | 跨多个 PCIe Switch，但同属一个 Host Bridge | 否 | 否 | 良好，多一跳 Switch 延迟但带宽仍高 |
| `PHB` | 挂在**同一个 CPU PCIe Host Bridge**（Root Complex）下 | 是 | 否 | 带宽受 Root Complex P2P 转发能力制约 |
| `NODE` | 同属一个 NUMA Node，但跨不同 Host Bridge | 是 | 否 | 绕行 CPU 内部互联，P2P 吞吐明显下降 |
| `SYS` | 跨不同 NUMA Node 与 CPU Socket 互联总线 | 是 | 是（走 UPI/xGMI） | 最差，延迟暴增且与主存流量打架 |

线上最常踩中的 PCIe 拓扑坑有两个。

第一个坑是 **GPU 与 RDMA 网卡错配（`SYS` 代替了 `PIX`）**，以及 BIOS 里忘了关 **PCIe ACS（Access Control Services）**。一台设计良好的 8 卡 8 网卡推理机采用 1:1 轨道对齐（Rail-Optimized），GPU 0 和 NIC 0 挂在同一个 PCIe Switch 下形成 `PIX` 亲和。做 PD 分离跨机传 KV Cache 或做跨机 EP All-to-All 时，GPUDirect RDMA 数据直接从 GPU 0 显存经 PCIe Switch 拐进 NIC 0 发往对端，全程不进 CPU 也不碰主机 DRAM。但如果部署脚本把 GPU 0 配给了插在另一颗 CPU 下的 NIC 4（`SYS`），或者虚拟化环境默认打开了 PCIe Switch 的 ACS 安全隔离开关（强制所有 P2P 流量必须先绕回 CPU Root Complex 做 IOMMU 权限审计再原路折返），原本 `PIX` 级别的 50 GB/s 直通带宽就会瞬间腰斩甚至跌到 15 GB/s 以下。

第二个坑是 **多张卡共享一条通往 CPU 的 PCIe 上行链路**。很多八卡机型把 2 张或 4 张 GPU 挂在同一个 PCIe Switch 下面，每张 GPU 到 Switch 是独立的 Gen5 x16（63 GB/s），但这个 Switch 往上连到 CPU Root Complex 的上行口也只有 **1 条 Gen5 x16**。单张卡测试从主机 DRAM 拉取 HiCache KV Cache 时能跑出 52 GB/s，看着非常漂亮；一旦 2 张或 4 张卡在并发压测下同时向主机 DRAM 拉 KV 或读 Engram 大表，大家一起挤那唯一一条 x16 上行口，单卡有效带宽直接按卡数平分，变成 26 GB/s 甚至 13 GB/s。

```mermaid
flowchart TD
    CPU0["CPU Socket 0 + DRAM 0"]
    CPU1["CPU Socket 1 + DRAM 1"]
    CPU0 <-->|"UPI / xGMI（SYS 绕路瓶颈）"| CPU1

    RC0["Root Complex 0"]
    RC1["Root Complex 1"]
    CPU0 --- RC0
    CPU1 --- RC1

    SW0["PCIe Switch 0<br/>上行仅 1 条 x16（多卡拉 Host KV 时平分）"]
    SW1["PCIe Switch 1"]
    RC0 ===|"单条 x16 上行"| SW0
    RC1 ===|"单条 x16 上行"| SW1

    G0["GPU 0"]
    G1["GPU 1"]
    NIC0["NIC 0"]
    NIC4["NIC 4"]

    SW0 --- G0
    SW0 --- G1
    SW0 --- NIC0
    SW1 --- NIC4

    G0 <-->|"PIX 开关内直连（满速 50 GB/s）"| NIC0
    G0 -. "错配或开 ACS：绕行 RC0 -> UPI -> RC1" .-> NIC4
```

*图 4　PCIe 拓扑里的两条典型性能陷阱：`PIX` 直连 vs `SYS`/ACS 绕路，以及同 Switch 多卡访问 Host DRAM 时共享单条上行链路。*

## Pinned Memory 与 Pageable Memory，DMA 为什么必须多拷一趟

就算 NUMA 对齐了、PCIe 也是满血 Gen5 x16，把一份主机上的 Tensor 传进 GPU / NPU 显存时，如果内存属性没选对，实测带宽还是只能跑出标称值的四分之一，连异步流水重叠都会一起失效。背后的原因出在 Linux 虚拟内存和硬件 DMA 引擎的契约冲突上。

平时在 Python 或 C++ 里用普通 `malloc`、`numpy.empty` 或 `torch.empty` 申请出来的内存，全部属于 **Pageable Memory（可分页内存）**。Linux 操作系统保留了随时移动这些内存物理位置的权力，比如内存整理时把物理页搬到别处，或者内存吃紧时把它换出到磁盘 Swap 上，应用程序通过虚拟地址访问完全无感。

但 GPU / NPU 内部的 **DMA（Direct Memory Access，直接内存访问）搬运引擎** 不走 CPU 的虚拟地址翻译，它只认固定的**物理内存地址**，而且在高速搬运过程中绝不允许目标物理页突然被操作系统挪走或换出到硬盘。

于是，当你把一个普通的 Pageable Tensor 交给 `tensor.to("cuda", non_blocking=True)` 或 `cudaMemcpyAsync` 时，驱动为了保证安全，只能默默走一条**两跳退化路径**：

1. 驱动先在后台找一块自己持有的临时 **Pinned Staging Buffer（锁页中转区）**。
2. **宿主机 CPU** 亲自上阵，做一次同步 `memcpy`，把数据从你的 Pageable 内存拷进中转区。
3. 拷完之后，GPU / NPU 的 DMA 引擎才从这个物理地址锁死的中转区出发，经 PCIe 把数据搬进 HBM。

这两跳带来的伤害是双重的。第一，数据在主存里平白多读写了一遍，白烧 CPU 核和 DDR 带宽，PCIe Gen5 x16 原本 50 GB/s 以上的拷贝速度常常跌到 10 到 15 GB/s；第二，因为第 2 步 CPU 拷贝是**同步执行**的，你代码里辛苦写下的 `non_blocking=True` 会静默失效，主线程必须原地等 CPU 拷完才能继续往下发射下一个算子，计算与传输的重叠直接泡汤。

换成 **Pinned Memory（锁页内存，页锁定内存）**（通过 `cudaHostAlloc`、`torch.empty(..., pin_memory=True)` 或昇腾侧 `MappedHostMemoryTensor` 申请）之后，操作系统会把这批物理页帧钉死在 DRAM 里不许移动也不许换出。GPU / NPU 的 DMA 引擎直接拿着物理地址一步跨过 PCIe 搬进 HBM，零 CPU 拷贝、跑满总线带宽，并且 `non_blocking=True` 真正异步返回。在更激进的零拷贝路径里（例如 DeepInfer 在昇腾 950DT 上用 `execution_backend="cython"` 的 5 个 TileLang 核，或 SGLang 的 `mapped_engram_gather`），设备核甚至直接把锁页主机内存映射进设备统一地址空间（UVA），核内按指针跨总线直读直写，连单独发起一次 `MemcpyAsync` 都省了。

```mermaid
flowchart TD
    subgraph PAGEABLE["Pageable 可分页内存：两跳同步退化"]
        direction LR
        P1["用户态 Pageable 内存<br/>物理页随时可能被 OS 挪动"]
        P2["CPU 同步 memcpy<br/>烧 CPU 周期，破坏 non_blocking=True"]
        P3["驱动临时 Pinned 中转区"]
        P4["DMA 经 PCIe 拷入 HBM<br/>实测常跌至 10 到 15 GB/s"]
        P1 --> P2 --> P3 --> P4
    end

    subgraph PINNED["Pinned 锁页内存：一跳异步 DMA 直通"]
        direction LR
        L1["预分配 Pinned 内存池<br/>物理页帧锁定在本地 NUMA DRAM"]
        L2["DMA 引擎直接跨 PCIe 搬入 HBM<br/>零 CPU 参与，实测 50 GB/s 以上<br/>真正与设备计算异步重叠"]
        L1 --> L2
    end
```

*图 5　Pageable 内存的两跳同步拷贝退化与 Pinned 锁页内存的一跳异步 DMA 直通路径对比。*

但 Pinned Memory 绝不是“越猛越好、随手乱用”的免费午餐。它有两个硬约束必须守住：

- **禁止在热路径上动态现锁现用**。每次调用 `pin_memory()` 或 `cudaHostRegister` 都需要陷入 Linux 内核修改页表、锁住物理页并通知设备驱动建立 DMA 映射，锁几十 MB 就能花掉好几毫秒。生产推理引擎（如 HiCache L2 缓冲池、SGLang 传输池）一定是在**启动阶段一次性预分配固定大小的 Pinned Memory Pool**，运行期只做池内复用，绝不按请求临时锁页。
- **锁页总量必须给操作系统留足安全余量**。锁页内存无法被 Linux 回收或置换。如果把一台 1 TB 内存的机器硬锁掉 920 GB 当 Host KV 池，内核页缓存、RDMA 驱动缓冲和系统进程瞬间窒息，轻则触发极端内存抖动，重则直接被 OOM Killer 干掉整个推理进程。

## 4 KB 小页与 2 MB / 1 GB 大页，TLB 抖动和 THP 整理怎么制造毫秒毛刺

最后一个宿主机隐形杀手藏在**内存页大小**里。算一笔简单的账，马上就能明白为什么千亿模型时代不能无脑依赖 4 KB 默认小页。

Linux 默认把虚拟内存切成 **4 KB** 的小页。CPU 每次按虚拟地址访问内存，都要靠芯片里的地址翻译缓存 **TLB（Translation Lookaside Buffer）** 把虚拟页号翻译成物理页框号。现代服务器 CPU 的二级 TLB 大约能存 1,500 到 2,048 条映射记录。

现在看一台开了 **128 GB** Host KV Cache（HiCache / LMCache）或者挂载了大型 Engram 静态查表的推理机：

- 用 **4 KB 小页**装 128 GB 内存，一共需要 \(128\text{ GB} / 4\text{ KB} = 33,554,432\) 个页（**3,355 万页**）。单是保存四级页表元数据就要吃掉约 256 MB 内存；更致命的是，2,048 条 TLB 记录乘以 4 KB 只能覆盖 **8 MB** 地址空间，相对 128 GB 只是万分之一不到。每当 CPU 索引主机 KV 块、或者 RDMA 网卡与 PCIe IOMMU（IOTLB）按地址查表搬运分散的 KV 页时，TLB 几乎次次未命中，迫使硬件每次访存前先跑一遍 **4 级页表遍历（Page Table Walk）**，把 1 次内存读放大成 5 次内存读。
- 换成 **2 MB 大页（HugePages）**，128 GB 只需要 \(128\text{ GB} / 2\text{ MB} = 65,536\) 个页，页表项骤减 **512 倍**，2,048 条 TLB 一举覆盖 **4 GB** 地址空间。
- 换成 **1 GB 大页**，整整 128 GB 只需要 **128 个页表项**，整个缓存池的翻译记录可以稳稳常驻在 TLB 和网卡 IOTLB 里。

Linux 里用大页有两条路，**静态大页（Static HugePages）** 和 **透明大页（THP，Transparent HugePages）**。两者看似名字接近，线上行为却天差地别。

**静态大页**是在开机参数或运行前通过 `/proc/sys/vm/nr_hugepages` 提前划好的一块块连续物理大页（2 MB 或 1 GB）。它永不碎片化、永不被换出、零运行时整理开销，特别适合 Host KV Pool、RDMA 注册内存和 Engram 大表这类长期驻留的大块固定内存池。

**透明大页（THP）**让普通程序不用改代码就能享受 2 MB 大页，但它自带一个在 AI 推理生产环境里臭名昭著的定时炸弹，就是 `/sys/kernel/mm/transparent_hugepage/defrag`。

当宿主机跑久了、内存碎片增多时，如果 `defrag` 被设成了 `always`，只要你的推理进程新申请一块内存，Linux 内核就会**同步暂停你的进程线程**，在关键路径上原地扫描、迁移周围零散的 4 KB 页，硬拼出一个连续的 2 MB 大页再放行。一次同步内存整理就能冻住线程几十到几百毫秒，GPU Trace 上立刻出现一根孤零零的延迟尖刺。

```mermaid
flowchart LR
    subgraph SMALL["4 KB 小页 + THP defrag=always"]
        direction TB
        M1["128 GB 缓存 = 3,355 万页<br/>TLB 仅覆盖约 8 MB"]
        M2["随机查表频繁 TLB / IOTLB Miss<br/>每次触发 4 级页表遍历"]
        M3["内存碎片时 THP defrag=always<br/>同步暂停推理线程整理页面<br/>制造 50 到 200 ms P99 尖刺"]
        M1 --> M2 --> M3
    end

    subgraph HUGE["静态大页 或 THP defer+madvise"]
        direction TB
        H1["2 MB 大页：页数降 512 倍（65,536 页）<br/>1 GB 大页：整池仅 128 页"]
        H2["TLB 与网卡 IOTLB 高命中<br/>省去多层页表访存开销"]
        H3["预留连续大页或异步后台整理<br/>消除同步压缩导致的停顿毛刺"]
        H1 --> H2 --> H3
    end
```

*图 6　4 KB 小页及 THP 同步整理带来的 TLB 抖动与长尾停顿，对比静态大页与合理 THP 配置的稳定收益。*

大页配置在生产环境里守住三条铁律就行。固定超大缓存池优先配静态大页；通用 THP 保持 `enabled=madvise` 且绝不把 `defrag` 设为 `always`（改用 `defer+madvise` 或 `madvise` 让后台 `khugepaged` 异步整理）；同时关闭宿主机 Swap（`swapoff -a` 且 `/proc/sys/vm/swappiness = 0`），彻底杜绝热点推理内存被换出到磁盘。

## 一台新推理服务器上架前，10 分钟宿主机体检清单

把前面五类宿主机瓶颈收拢成一张可直接照着敲命令的上线体检表。新机器开箱、换容器镜像或者换集群节点时，10 分钟把这八项核对一遍，能提前拦住绝大多数“算子没变慢、整机跑不满”的怪问题：

| 体检域 | 核心核查命令 / 内核路径 | 正常基线 | 高危红灯信号 |
| :--- | :--- | :--- | :--- |
| NUMA 拓扑与距离 | `numactl --hardware`、`/sys/devices/system/node/*/distance` | 明确每张卡与网卡归属的 NUMA Node，各节点内存均衡 | Worker 与所控加速卡跨 Node（`distance >= 21`） |
| 自动迁页与本地回收 | `cat /proc/sys/kernel/numa_balancing`、`cat /proc/sys/vm/zone_reclaim_mode` | 严格绑核场景下均为 `0` | 设成 `1` 引发周期性缺页迁移或本地回收停顿 |
| CPU 绑核与线程数 | `taskset -cp <pid>`、`cat /proc/<pid>/status \| grep Cpus_allowed`、`env \| grep OMP` | 每卡 Worker 独占本 NUMA 物理核，`OMP_NUM_THREADS` 受控（如 `1` 到 `4`） | 允许核为全机所有核，或未设 `OMP_NUM_THREADS` 致千线程互抢 |
| 频率策略与深睡 | `cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` | `performance` | `powersave` 导致步间发射降频延迟飙升 |
| 容器 cgroup 限流 | `cat /sys/fs/cgroup/cpu.stat` | `nr_throttled` 保持为 `0` | `nr_throttled` 持续增长，GPU Trace 出现几十毫秒空白断崖 |
| PCIe / 网卡拓扑与 ACS | `nvidia-smi topo -m`、`npu-smi info -t topo`、`lspci -vvv \| grep ACSCtl` | 加速卡与同轨 RDMA 网卡呈 `PIX`（或等距 UB/HCCS_SW），ACS `SrcValid-` | 卡与网卡跨 `SYS`，或 ACS 开启迫使 P2P 绕回 Root Complex |
| Pinned Memory 与 Swap | `cat /proc/swaps`、`cat /proc/sys/vm/swappiness`、检查引擎池配置 | 无活跃 Swap，`swappiness = 0`，Host 缓存池启动期预锁页 | 运行期按请求动态 `pin_memory()`，或 Swap 活跃 |
| 大页、THP 与中断 | `grep Huge /proc/meminfo`、`cat /sys/kernel/mm/transparent_hugepage/{enabled,defrag}`、`cat /proc/interrupts` | 固定大池配静态大页，THP `defrag` 非 `always`，NIC 中断落在专核 | `defrag = always` 引发 P99 尖刺，或网卡 IRQ 占满推理业务核 |

如果线上已经出现性能异常，可以顺着下面这棵排障树，按症状反推是哪一段宿主机出了问题：

```mermaid
flowchart TD
    START{"线上推理异常症状是什么？"}

    START -->|"GPU/NPU Trace 出现规律或随机空白空泡<br/>算子单次耗时未变慢"| A1["先查 cgroup cpu.stat nr_throttled<br/>与 scaling_governor 是否为 powersave"]
    A1 --> A2["再查 taskset 绑核、OMP_NUM_THREADS<br/>与 /proc/interrupts 网卡中断分布"]
    A2 --> A3["若伴随 H2D/D2H 阻塞，排查是否用了<br/>Pageable 内存破坏 non_blocking=True"]

    START -->|"Host KV 卸载或跨机 RDMA 带宽腰斩<br/>实测远低于 PCIe / 网卡线速"| B1["先跑 nvidia-smi topo -m / npu-smi topo<br/>确认卡与网卡是否为 PIX 而非 SYS"]
    B1 --> B2["查 lspci ACSCtl 是否关闭<br/>及多卡是否挤爆同一条 Switch 上行 x16"]
    B2 --> B3["查 Worker 与 Pinned Pool 是否落在<br/>加速卡同一个本地 NUMA Node"]

    START -->|"均值正常，P99 偶发 50 到 200 ms 尖刺"| C1["立刻查 transparent_hugepage/defrag<br/>是否误设为了 always"]
    C1 --> C2["再查 numa_balancing=1、活跃 Swap<br/>以及热路径是否动态调用了 pin_memory"]
```

*图 7　从线上性能症状反推宿主机根因的排障路径。先用 Trace 与带宽测试分流三类症状，再对症查对应内核参数。*

## 站内延伸阅读

- 想看清宿主机步间调度和发射气泡是怎么通过零开销调度被隐藏掉的，看 [什么是零开销调度（Zero-Overhead Scheduling）与异步 Overlap？CPU 调度是怎么拖慢 GPU / NPU 的](zero-overhead-scheduling-and-async-overlap-primer.md)。
- 想学会直接在时间线里一眼认出 CPU 发射空泡、同步断崖与慢卡波形，看 [GPU / NPU Profiling Trace 怎么看：从时间线定位 5 类常见性能瓶颈](how-to-read-gpu-npu-profiling-trace.md)。
- 想把 PCIe、NVLink 与 GPU/NPU 芯片内部存储层级连成完整地图，看 [NVIDIA GPU 架构完全入门：SM、Warp、Tensor Core、HBM/SRAM 与 NVLink 到底怎么协同工作？](nvidia-gpu-architecture-primer.md)。
- 想深入理解 PCIe `PIX` 直连背后的 GPUDirect RDMA、RoCEv2 与单边 GET 原理，看 [大模型跨机高速网络入门：RDMA、RoCEv2、UDMA 与单边 GET 怎么让 KV 和专家权重绕过 CPU 直飞对端显存](../distributed/rdma-roce-udma-high-speed-network-primer.md)。
- 想看 Pinned Memory 与大页内存在多级 KV 卸载引擎里是怎么算回本账的，看 [多级 KV Cache 与 Offloading 入门：显存塞不下百万上下文时，HiCache / Mooncake / LMCache 怎么用内存和 SSD 扛流量？](../sglang/hierarchical-kv-cache-and-offloading-primer.md)。
- 想看昇腾 950DT 上如何用 `MappedHostMemoryTensor` 与 Cython 启动器绕过主机拷入开销、消除 aarch64 主机气泡，看 [三图共享内存池与 ZOS 异步调度源码剖析](../performance/deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)。

# 大模型跨机高速网络入门：RDMA、RoCEv2、UDMA 与单边 GET 怎么让 KV 和专家权重绕过 CPU 直飞对端显存

把大模型推理扩到多机之后，无论是 PD 分离跨机传 128K 上下文的 KV Cache，还是多卡 MoE 跑动态 EPLB 搬运几百 MB 的专家权重，都会立刻撞上一道硬约束：**留给跨机传输的时间窗口往往只有几毫秒到几十毫秒，而单次搬运的数据量动辄几百 MB 甚至几个 GB。**

新手常有一个直觉误区：服务器插着 400 Gbps（50 GB/s）的高速网卡，写个常规 TCP Socket 把张量发过去不就完了？

把普通 TCP/IP 的真实数据路径画出来，就能立刻看清为什么它在大模型集群里彻底跑不动。用标准 Linux Socket 把机器 A 显存里的 KV Cache 发给机器 B 的显存，数据必须来回折腾 **6 次拷贝**。先从 A 的 GPU/NPU HBM 拷进 A 的宿主机内存（Host DRAM），再经过系统调用拷进 Linux 内核态的 Socket 发送缓冲，封装完 TCP/IP 协议栈后才交给网卡发出；到达 B 端后，网卡先写进 B 的内核态接收缓冲、触发 CPU 中断、解包后再拷进用户态内存，最后才拷进 B 的 HBM。

这 6 趟搬运加上双端 CPU 处理百万级网络中断和协议校验，会把几十颗 CPU 核心瞬间跑满，有效吞吐卡死在几十 Gbps，尾延迟直接飙到毫秒甚至几十毫秒。

现代 AI 集群的解法把中间所有障碍一刀切掉：**用 RDMA + GPUDirect RDMA（以及昇腾超节点上的 SHMEM + 硬件 UDMA）实现内核旁路和显存直通，让字节流直接从源卡 HBM 飞进目标卡 HBM，双端操作系统内核、宿主机内存和远程 CPU 全程零参与。**

这篇文章用 7 张图把跨机高速网络的底层逻辑讲透：

1. RDMA 凭什么绕过内核和 CPU：MR 锁页注册、QP 队列对、Doorbell 按门铃与 GPUDirect RDMA。
2. InfiniBand（IB）和 RoCEv2 到底差在哪，为什么 RoCEv2 必须靠 ECN + PFC 硬撑无损以太网。
3. 双边 Send/Recv 和单边 RDMA READ / 昇腾 UDMA GET 差在哪，为什么 PD 分离 KV 传输和动态 EPLB 都在转向单边拉取。
4. 哪怕开了 RDMA，线上为什么还是跑不满 400G：PCIe 亲和、动态 MR 注册、QP 爆炸和 Incast 拥塞四条实战铁律。

```mermaid
flowchart LR
    subgraph TCP["传统 TCP/IP：6 次拷贝 + 两次内核态切换 + 双端 CPU 吃满"]
        direction LR
        TA["源 HBM"] --> TB["主机 DRAM"] --> TC["Linux 内核<br/>TCP 协议栈"] --> TD["网卡 -> 交换机 -> 对端网卡"] --> TE["对端内核<br/>中断解包"] --> TF["对端 DRAM"] --> TG["目标 HBM"]
    end
    subgraph RDMA["GPUDirect RDMA / UDMA：内核旁路 + 显存直通零拷贝"]
        direction LR
        RA["源 HBM<br/>（已注册 MR）"] -->|"PCIe / 超节点总线直读"| RB["源网卡 / DMA 引擎"] -->|"高速无损网"| RC["目标网卡 / DMA 引擎"] -->|"直写显存"| RD["目标 HBM<br/>（双端 CPU 零拷贝参与）"]
    end
```

## 一、RDMA 怎么做到“绕过内核、零拷贝”？把 MR、QP 和 Doorbell 讲透

翻开 Mooncake Transfer Engine、NIXL 或 NCCL 源码，满屏都是 `MR`、`lkey`、`rkey`、`QP`、`SQ`、`CQ`、`WQE`、`Doorbell` 这些缩写。其实它们对应的是网卡硬件干活的四件基本工具，串起来非常直观。

### 1.1 内存注册（MR）与锁页（Pinning）：给网卡发一张“显存通行证”

常规程序操作的是**虚拟地址**，操作系统随时可以把一块不常用的内存换出到磁盘，或者在后台悄悄换一个物理页框。但 RDMA 是让**网卡的 DMA 硬件直接按物理地址读写内存**，不经过 CPU 的 MMU 查页表；如果搬到一半操作系统把物理页挪走了，网卡就会直接把别人进程的显存踩炸。

因此，任何参与 RDMA 传输的显存或内存区域，都必须在传输前向网卡驱动注册成 **MR（Memory Region）**。驱动做三件事：把这片区域的物理页彻底**锁死（Pin）**不许移动；把虚拟地址到物理地址的翻译表写进网卡硬件内存；返回两把访问钥匙，即本地网卡读写用的 **`lkey`**，以及发给远端机器用来远程访问的 **`rkey`（Remote Key）**。

### 1.2 队列对（QP）与按门铃（Doorbell）：彻底踢掉 Linux 系统调用

操作系统内核慢，慢在每次 `send()` / `recv()` 都要做用户态到内核态的上下文切换。RDMA 直接把通信队列从内核搬进了**用户态共享内存**，每条连接配一组 **QP（Queue Pair）**，包含三个硬件队列：
- **SQ（Send Queue，发送队列）** 用来提交发送、远程读（READ）或远程写（WRITE）指令。
- **RQ（Receive Queue，接收队列）** 用来预挂接收缓冲区（双边通信时才用）。
- **CQ（Completion Queue，完成队列）** 用来接收网卡硬件写回的“任务已完工”通知（CQE）。

发起一次跨机传输时，用户态程序直接在 SQ 里填一条结构化指令 **WQE（Work Queue Element）**，写明源地址、`lkey`、目标虚拟地址、`rkey` 和字节长度，然后向网卡映射到用户态地址空间的 MMIO 寄存器写一个信号，行业里叫**按门铃（Ring Doorbell）**。网卡听见门铃，立刻自己启动 DMA 引擎读显存、组包、发上光纤，搬完后往 CQ 里放一条完成记录。整条数据面全程零系统调用、零 CPU 搬运。

### 1.3 GPUDirect RDMA（GDR）：连宿主机内存（Host DRAM）也一起绕掉

如果 MR 注册在宿主机内存上，GPU / NPU 仍需要先经 PCIe 把数据拷到 DRAM，网卡再从 DRAM 读走。**GPUDirect RDMA（GDR）** 直接把 GPU 显存通过 PCIe BAR1 物理地址窗口暴露给 PCIe 总线（依赖 `nvidia-peermem` 或 Linux `dma-buf` 驱动），把 MR 直接注册在 HBM 上。网卡 DMA 穿过 PCIe Switch 直接从 HBM 抓数据发出、到达对端后直接写进目标 HBM，宿主机内存从头到尾一字节都不沾。

```mermaid
flowchart TD
    INIT["1. 启动期控制面（走普通网络交换一次）<br/>两端注册显存 MR -> 拿到虚拟基址 VA + rkey 并互换"]
    INIT --> WQE["2. 用户态填 WQE 描述符入 SQ<br/>（源 VA/lkey、目标 VA/rkey、字节长度）"]
    WQE --> DB["3. 写 MMIO 寄存器“按门铃”（Ring Doorbell）<br/>全程不进 Linux 内核"]
    DB --> DMA["4. 网卡硬件 DMA 经 PCIe 直读本端 HBM<br/>封装网络包发出 -> 对端网卡直写对端 HBM"]
    DMA --> CQE["5. 网卡向完成队列 CQ 写入 CQE<br/>程序轮询或等事件确认搬运完成"]
```

## 二、InfiniBand 与 RoCEv2 差在哪？为什么 RoCEv2 离不开 ECN 和 PFC？

RDMA 定义的是上面这套零拷贝、内核旁路的传输机制，它跑在不同的物理网络底座上，就分成了工业界最常见的两条路线：**InfiniBand（IB）** 和 **RoCEv2**。

**InfiniBand** 从物理层到链路层全是为超算和 AI 集群专门造的。它最硬核的底牌是**链路级信用流控（Credit-Based Flow Control）**，下游交换机只有确认自己接收缓冲还有空位，才会向上游发放信用额度（Credit），上游没拿到额度绝不发包。这套硬件机制保证了 IB 网络天生 **100% 物理无损、亚微秒级交换延迟**，代价是网卡、交换机和线缆全套专有，采购和运维成本高。

**RoCEv2（RDMA over Converged Ethernet v2）** 把 RDMA 报文塞进标准的 **UDP / IP 数据包**里，直接跑在通用以太网交换机和 IP 路由网络上，成本和生态兼容性优势明显。

但以太网天生是“尽力而为、队列满了就丢包”的。**为什么普通网页业务丢 0.1% 的包毫无感觉，RoCEv2 只要丢 0.1% 的包吞吐就会直接雪崩？**

原因在硬件重传机制。为了让网卡硅片足够精简高速，传统 RDMA 网卡采用极简的 **Go-Back-N** 乱序重传：假设连续发了第 10 到第 50 号包，只要第 10 号包在半路丢了，对端收到第 11 号包时发现序号断了，会把 11 到 50 号全部作废丢弃，退回第 10 号重新发一遍！哪怕极低的丢包率都会把 400G 带宽砸成碎片。

为了在普通以太网上硬造出一个**无损以太网（Lossless Ethernet）**，RoCEv2 必须同时开启两道软硬结合的流控防线：
- 第一道软防线是 **ECN（显式拥塞通知）+ DCQCN 算法**。当交换机端口队列刚涨到浅水位（例如 30%）时，交换机不丢包，只是在经过的 IP 包头里打上 ECN 拥塞标记；接收端网卡收到带标记的包，立刻发回一个 CNP 通知包，发送端网卡收到后主动调低发包速率，把拥塞化解在丢包发生之前。
- 第二道硬刹车是 **PFC（Priority Flow Control，基于优先级的流控）**。当突发流量来得太猛、ECN 降速来不及、队列冲到高水位（例如 80%）时，交换机立刻向上游发出一帧 **PFC Pause 帧**，强行按停上游对应优先级队列的发送，死守零丢包底线。

PFC 是一把双刃剑。如果网络配置里 ECN 阈值没调好，导致交换机频繁靠 PFC 硬刹车，Pause 帧就会像高速堵车一样沿着交换机逐跳倒灌回上游，甚至冻住同一条物理链路上的其他健康流量，形成臭名昭著的 **PFC 反压风暴（PFC Storm / 队头阻塞）**。这也是为什么调通 RoCEv2 集群最花精力的不是装驱动，而是把 ECN 水位、PFC 阈值和路由哈希（ECMP）调稳。

```mermaid
flowchart LR
    subgraph IB["InfiniBand：原生信用流控"]
        direction TB
        I1["下游有空位才发 Credit"] --> I2["天生 100% 物理无损<br/>亚微秒延迟，专有生态造价高"]
    end
    subgraph ROCE["RoCEv2：通用以太网上的无损改造"]
        direction TB
        R1["浅水位（~30%）：ECN 标拥塞<br/>DCQCN 通知发送端主动降速"] --> R2["高水位（~80%）：PFC 发 Pause 帧<br/>硬停上游死守零丢包"]
        R2 -.->|"ECN 失灵触发反压倒灌"| R3["风险：PFC 死锁与风暴<br/>拖垮无关健康流"]
    end
```

把大模型集群里最常见的三类高速互联拉到一张表里对照（单卡带宽按 2025–2026 主流规格给出）：

| 互联技术 | 协议与拓扑层级 | 典型单卡带宽量级 | 无损保障方式 | 大模型推理典型角色 |
| :--- | :--- | :--- | :--- | :--- |
| **NVLink / 昇腾 HCCS（超节点总线）** | 机内 / 超节点域内存级互联 | 400–1,800 GB/s（双向） | 硬件链路级原生无损 | 高频同步 TP AllReduce、超节点 EP、SHMEM UDMA |
| **InfiniBand（NDR / XDR）** | 跨机专有 RDMA 网络 | 50–100 GB/s（400G/800G 单向） | 原生 Credit 信用流控 | 跨机 EP AllToAll、大规模 PD 分离 KV 传输 |
| **RoCEv2（200G / 400G 以太网）** | 跨机 UDP/IP 封装以太网 | 25–50 GB/s（单向） | ECN/DCQCN 软控速 + PFC 硬刹车 | 通用数据中心跨机 PD 分离、Mooncake / 3FS 存储网 |

## 三、双边 Send/Recv 与单边 READ / 昇腾 UDMA GET：为什么大模型偏爱“单边拉取”？

有了 RDMA 或超节点硬件 DMA 底座之后，上层通信语义还分成截然不同的两派：**双边通信（Two-Sided）** 和 **单边通信（One-Sided）**。分清它们，就能彻底看懂为什么 PD 分离 KV 传输和 DeepInfer 动态 EPLB 都要抛弃传统双边 P2P。

### 3.1 双边 Send / Recv：必须双方同步对暗号，错一位就死锁

双边通信（如 RDMA `Send/Recv`，以及 NCCL / HCCL 里的 `batch_isend_irecv`）就像必须本人当面签收的挂号信：发送方调一次 `Send`，接收方**必须提前在自己的 RQ 里挂好完全匹配的 `Recv` 缓冲和次序**，两端的 CPU 和通信流都要参与编排。

在多卡动态 EPLB 搬运专家权重时，双边批量 P2P 暴露出三块硬伤：
1. 全组 8 卡或 64 卡必须构造严格对称的 `isend` / `irecv` 配对表，任意两张卡顺序错位立刻死锁。
2. 为了防止大重排时设备侧通信队列积压挂死，不得不分块提交、每块串行等完成。
3. 因为本卡的旧权重可能正被另一张卡读取，接收方绝对不能把新权重直接收进主模型权重槽，只能先收进一块整层大小的临时缓冲 `recv_buffers`，等整轮通信全结束后再二次拷贝覆写回主权重。

在早期 Ascend 950DT 真实 trace 里，一次走 HCCL 双边批量 P2P 的动态 EPLB 重排，把正常的 20.74 ms 步间间隔硬生生拉长到了 **1,687.56 ms**，其中光是 **480 次 HCCL 批量收发并集就占掉了 1,557.84 ms**。

### 3.2 单边 RDMA READ / WRITE 与昇腾 UDMA GET：对端彻底隐身

单边通信（`RDMA READ` / `RDMA WRITE`，在 SHMEM / 昇腾超节点上对应硬件 **`UDMA GET` / `PUT`**）把控制权彻底交给单侧。只要对端提前把一块只读内存（或对称共享内存堆）的虚拟基址和 `rkey` 暴露出来，**发起方直接驱动本地硬件 DMA 引擎去对端显存里“自己伸手拿（READ/GET）”或“直接塞进去（WRITE/PUT）”**。

整个搬运期间，**对端既不需要调 `Send` 也不需要调 `Recv`，对端 CPU 和对端计算流全程零感知、零打断。**

```mermaid
flowchart LR
    subgraph TwoSided["双边 Send / Recv（如 HCCL batch_isend_irecv）"]
        direction LR
        TS1["发送端编排 isend"] <-->|"必须严格对称配对<br/>错序即死锁"| TS2["接收端编排 irecv<br/>先收进临时 recv_buffer"] --> TS3["等全轮结束后<br/>二次拷回目标槽位"]
    end
    subgraph OneSided["单边 RDMA READ / 昇腾 UDMA GET"]
        direction LR
        OS1["对端提前暴露只读区<br/>（KV Pool 或 SHMEM Mirror）<br/>搬运时零参与"] -->|"硬件 DMA 单边直拉"| OS2["接收端单核提交地址表<br/>直接写入最终目标槽位<br/>（零临时缓冲、零二次拷贝）"]
    end
```

这套单边拉取语义，直接撑起了当下大模型推理里最核心的两个跨卡/跨机场景：

```mermaid
flowchart LR
    subgraph PD["场景 A：PD 分离跨机 KV 传输（Prefill Pull）"]
        direction LR
        P1["P 节点算完 Prefill<br/>只发几百字节页表 VA + rkey"] --> D1["D 节点就绪时发起<br/>单边 RDMA READ 直拉 KV 页"] --> D2["直落 D 端 HBM<br/>P 节点全程不被打断"]
    end
    subgraph EPLB["场景 B：Ascend 950DT 动态 EPLB（UDMA GET）"]
        direction LR
        E1["各卡旧权重拷入单层<br/>2 MiB 对齐 SHMEM Mirror"] --> E2["过流级栅栏 B1<br/>发送端彻底退出编排"] --> E3["接收端发 1 个 UDMA 核<br/>直拉远端专家写进主权重槽<br/>同时主计算流并发卡内拷贝"]
    end
```

在场景 A（PD 分离跨机 KV 传输，如 Mooncake / NIXL / SGLang）里，P 节点算完 Prefill 后，KV 页原封不动留在已注册 MR 的显存池里，只通过控制面把块地址和 `rkey` 发给 D 节点。D 节点准备好本地空槽后，自己用 **单边 RDMA READ** 把需要的 KV 页拉进本地 HBM，再发一条极轻的释放通知让 P 节点回收旧页。P 节点无需配合发数据，彻底解耦两端的执行节奏。

在场景 B（Ascend 950DT 动态 EPLB 权重搬运，如 DeepInfer）里，每层搬运前，各卡先把旧权重拷入一块全组可见的单层 **SHMEM Mirror**（2 MiB 对齐，60 层逐层复用只占 1 层显存），压一道不阻塞 CPU 的流级设备栅栏 `B1`。随后发送端不再参与任何通信；接收端把整层缺口打成一张紧凑的 SoA 描述符表，**只启动 1 个 Ascend C UDMA 核**，驱动硬件 UDMA 引擎从对端 Mirror 直接把专家字节块写进本卡主权重槽（同时主计算流并发跑卡内搬运 `intra_copies`），既省掉二次写回，又守住了 ACL Graph 静态权重指针地址不变。

把三种语义的适用边界收在一张表里：

| 通信语义 | 对端是否参与发/收调用 | 是否需要临时缓冲二次拷贝 | 典型大模型推理场景 | 同步与控速特点 |
| :--- | :--- | :--- | :--- | :--- |
| **双边 `Send / Recv`** | 是（双方严格对称配对） | 搬权重时通常需要（防读写冲突） | 流水线并行（PP）激活传递、传统 HCCL/NCCL P2P | 错序易死锁，大批量需分块防积压 |
| **单边 `RDMA WRITE`（Push）** | 否（接收端零介入） | 不需要（直写目标地址） | P 推 D（Decode 预分配好固定接收槽后由 P 主动推送） | 需防多台 P 同时猛推一台 D 引发 Incast |
| **单边 `RDMA READ` / `UDMA GET`（Pull）** | 否（发送端零介入） | 不需要（搭配只读 KV / Mirror 直写目标槽） | PD 分离 D 端按需拉 KV、DeepInfer 950DT 动态 EPLB | 接收端天然掌握自身显存节奏，易控速防爆仓 |

## 四、开了 RDMA 还是跑不满 400G？4 条踩过血坑的实战铁律

很多集群明明插着顶配 400G IB / RoCE 网卡、也打开了 GPUDirect RDMA，一跑实测带宽却只有标称值的一半甚至三分之一。根因几乎都藏在下面 4 条硬件与系统铁律里。

### 铁律 1：GPU / NPU 与网卡必须挂在同一颗 PCIe Switch 下（Rail-Optimized 亲和）

一台双路 8 卡服务器里有两颗 CPU Socket（NUMA 0 和 NUMA 1），通常插着 4 到 8 张高速网卡。如果负责 0 号卡的进程把流量绑到了插在 Socket 1 下的 4 号网卡上，GPUDirect RDMA 数据就必须先爬上 CPU 0、穿过慢速跨路互连总线（Intel UPI / AMD xGMI）绕到 CPU 1，再下探到 4 号网卡，不仅延迟暴涨，跨路总线还会瞬间成为全机瓶颈。

```mermaid
flowchart TD
    subgraph Good["正确绑定（PIX 同 PCIe Switch 直通）"]
        direction LR
        G0["GPU / NPU 0"] <-->|"PCIe Switch 内部直通<br/>不经 CPU 跨路总线"| N0["NIC 0（同槽近端）"]
    end
    subgraph Bad["错误绑定（跨 NUMA 绕远路）"]
        direction LR
        G1["GPU / NPU 0<br/>（NUMA 0）"] -->|"穿 UPI / xGMI 慢速跨路总线<br/>带宽腰斩、延迟飙升"| CPU1["CPU Socket 1<br/>（NUMA 1）"] --> N4["NIC 4"]
    end
```

上线前必须用 `nvidia-smi topo -m` 或昇腾拓扑工具核对每张卡与每张网卡之间的连接层级，确保只走 **PIX（同 PCIe Switch）** 或 **PXB** 亲和路径，严禁跨 NUMA 错绑网卡。

### 铁律 2：内存注册（MR）极其昂贵，绝对不能按请求动态注册

调用一次 `ibv_reg_mr` 锁定物理页并刷新网卡硬件页表，耗时在几百微秒到数毫秒量级。如果每来一条新请求才给它的 KV 临时张量做一次 MR 注册、发完再注销，网络延迟会被彻底毁掉。

所有高性能传输引擎（Mooncake、NIXL、SGLang、DeepInfer ACLSHMEM）都严守同一条铁律：**在服务启动阶段一次性把整块 KV Cache 池或 2 MiB 对齐的共享内存堆注册成持久 MR**，运行期每次搬运只传偏移量（Offset），把注册开销彻底摊平到零。

### 铁律 3：提防大规模集群下的 QP 爆炸与网卡 SRAM 缓存抖动

在最常用的可靠连接模式（RC）下，每对需要互通的卡都要建至少 1 条 QP；一个 128 卡集群如果全互联两两建连，QP 数量按 \(O(N^2)\) 膨胀到上万条。而一块 400G 网卡芯片内部用来存放活跃 QP 上下文的片上 SRAM 只有几十 MB。一旦活跃 QP 数量超过网卡 SRAM 容量，网卡发每个包前都要反复经 PCIe 从主机 DRAM 换入换出 QP 上下文（QP Cache Thrashing），带宽直接断崖暴跌。

工程解法有三条：在支持 IB 的硬件上改用动态连接（DC / XRC）削减常驻 QP；在网络物理布线上采用 **Rail-Only 分层拓扑**（同号卡优先直连同一轨道交换机）；在软件层按 EP 组或按需控制连接域，不无脑建全量 Mesh QP。

### 铁律 4：用发端均摊与 Pull 控速，掐灭多对一 Incast 风暴

单边拉取也不是高枕无忧。当某个超级热点专家只存在于 Rank 0，而其余 15 张卡同时向 Rank 0 发起 UDMA GET；或者 PD 分离下 8 台 P 节点同时把 KV 猛推给 1 台 D 节点时，所有流量瞬间挤进同一张网卡入口，就会触发 **Incast 拥塞**，在 RoCEv2 上直接打爆交换机缓存引爆 PFC。

解法在两端配合：源端有多个副本时，软件层用确定性轮询把接收方均摊到不同源卡（例如 DeepInfer 的 `_paired_sender()`）；跨机 KV 传输优先采用 **接收方主导的 Pull（单边 RDMA READ）** 配合并发限流，由接收端按自己网卡入口带宽匀速拉取，从源头避免多对一打爆端口。

```mermaid
flowchart LR
    K1["1. 跨 NUMA 错绑网卡<br/>-> 查 topo 死守 PIX 同槽亲和"]
    K2["2. 按请求动态 reg_mr<br/>-> 启动期整池预注册持久 MR"]
    K3["3. 全互联 QP 爆炸<br/>-> 控连接域 / 用 DC / 轨道拓扑"]
    K4["4. 多对一 Incast 拥塞<br/>-> 源副本均摊 + Pull 接收端限流"]
```

## 五、延伸阅读与站内实战入口

把跨机 RDMA / RoCEv2 / UDMA 的底层搬运机制吃透之后，可以顺着下面几篇站内文章直接把网络底座接到真实大模型推理架构与源码里：

- 看逻辑层的集合通信算法怎么跑在高速互联之上：[大模型集合通信入门：AllReduce、AllGather、ReduceScatter、AllToAll 与 Ring / Tree 算法](collective-communication-primer.md)。
- 逐行拆解本文提到的 64 行 Ascend C UDMA 单边 GET 核、2 MiB SHMEM Mirror 与双流栅栏源码：[从 HCCL P2P 到 UDMA 单边搬运：DeepInfer 的 Ascend 950DT 动态 EPLB 全链路源码剖析](../performance/deepinfer-ascend-950dt-udma-eplb-source-analysis.md)。
- 结合跨机 KV 传输账，理解 PD 分离集群的业务与架构设计：[什么是 PD 分离？为什么大模型推理要把 Prefill 和 Decode 拆到不同机器](../sglang/what-is-pd-disaggregation.md)。
- 看 Mooncake Transfer Engine、HiCache 与 LMCache 如何用 RDMA 与多级存储扛起百万上下文：[多级 KV Cache 与 Offloading 入门：HiCache、Mooncake 与 LMCache 如何用内存和 SSD 扛长上下文](../sglang/hierarchical-kv-cache-and-offloading-primer.md)。
- 回顾单机内 NVLink / NVSwitch 与昇腾 HCCS 硬件底座：[NVIDIA GPU 架构完全入门](../fundamentals/nvidia-gpu-architecture-primer.md) 与 [昇腾 Ascend NPU 架构入门](../ascend/ascend-npu-architecture-primer.md)。

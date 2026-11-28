# 一次 Ascend EPLB 显存优化：为什么逐层处理，仍然堆出了多层临时张量？

> 版本提示：本文记录旧 ND 中转路径及其问题。后续实现改用[原权重物理字节视图](ascend-eplb-physical-storage-migration.md)，阅读当前方案请接着看该文。

动态 EPLB 迁移专家权重时，代码明明已经改成逐层转换、逐层通信、逐层写回，也没有用列表把所有层的中转张量留下来。可只要跑完一轮更新，缓存分配器的 `reserved` 还是会凭空鼓出几个 GiB。

顺着显存地址把生命周期追到底才真相大白：Python 早就一路狂奔去提交下一层了，NPU 设备上其实还在消费上一层的临时存储。Python 局部变量退出作用域后，allocator 虽然收到了释放请求，但跨 stream 的通信和拷贝还没跑完，旧块根本不能立刻复用。后续层继续要新内存，用不完的临时张量就这样在设备队列里越堆越高。

最终我们保留了原有的格式转换、通信与原位写回逻辑，只在 NPU staging 里加了一条定长完成事件队列来限流。放回完整 PD 服务对照，在请求排空后、清理缓存前，每芯片平均 `reserved` 在 P 端省下 `3.05 GiB`，D 端省下 `3.32 GiB`，模型权重和 KV 容量一字节没动。

实验于 2026 年 10 月 29 至 30 日完成，基线为 `AkiYangDev/sglang @ f6ad2f4f922d0df111dc66153f543a453267455c`，候选版在其上替换 NPU staging 实现；部署文件校验值与逐 rank 数值保存在[实验数据](../../assets/ascend-eplb-memory-bounded-staging/evidence.json)中。后来合入发布的事件实现见 [`bf8fa563`](https://github.com/AkiYangDev/sglang/blob/bf8fa56315f86388f1941ff2358ea0fccec65741/python/sglang/srt/hardware_backend/npu/eplb.py#L196-L246)，下文按实验当时的类名与顺序展开。

<a id="_1"></a>

## reserved 上涨了，张量却没有留下

两组对照均采用 DeepSeek-V4-Flash-0731 W8A8、PD 分离部署，P 和 D 各用 16 个 Ascend 910C 逻辑设备（下文把逻辑设备简称“芯片”，以区别于双芯片物理卡）。两边都开启动态 EPLB，唯一变量就是是否限制跨层迁移的排队深度：

| 指标 | P 优化前 | P 优化后 | D 优化前 | D 优化后 |
| --- | ---: | ---: | ---: | ---: |
| 请求排空后 reserved，GiB/芯片 | 45.215 | 42.167 | 48.781 | 45.457 |
| 迁移张量 active 峰值，GiB | 5.579 | 1.993 | 5.180 | 1.993 |
| reserved 减少，GiB/芯片 | — | **3.048** | — | **3.324** |

读表时注意口径区别：第一行是每端 16 个 rank 的均值，取在请求全部排空、`empty_cache` 尚未调用之时；第二行专门盯迁移张量，取每端 rank 0、8 完整更新事件的执行期峰值。一个是全 rank 结束水位，一个是采样 rank 的瞬时峰值，不能直接相加（单位按 `1 GiB = 1024 MiB` 换算）。

这里很容易把 `active`、`reserved` 和设备总占用搅成一团。`active` 里算进了那些 Python 已经放手、但设备还没用完的显存块；哪怕 `active` 回落了，空出来的块照样留在缓存分配器的池子里，`reserved` 不会自己缩回去；而设备总占用又叠上了常驻权重、KV Cache 和分配器之外的通信资源，单看一次总显存读数根本分不清谁涨了。

翻看 32 个 rank 的 160 条 rank-update 记录，更新返回后 `allocated` 和 `active` 相对更新前的净增量全数归零，被追踪的 EPLB 分配块也都老老实实释放了。等空闲时清一次缓存，两组 `reserved` 会落回同一条基线：P 端 `40,264 MiB`，D 端 `44,448 MiB`。常驻权重一分没多，真正把缓存池撑胖的，是更新瞬间来不及复用的临时存储。

<a id="_7"></a>

顺带一提，拿 EPLB ON 和 OFF 比设备总占用时也必须对齐阶段：如果 OFF 在后续推理里同样会激活那批通信资源，ON 只是提前申请了，并不能算稳态净增。先把实际 KV 容量、权重、通信配置和测点全部对齐，再单独追踪迁移分配，这几笔显存账才算得明白。

<a id="_2"></a>

## Python 提交完一层，NPU 未必用完一层

动态 EPLB 会按近期专家热点重算布局，一次更新往往要扫过几十层 MoE，而每个专家底下又挂着主矩阵和量化辅助张量（普通 forward 当然不会每轮都跑全量迁移）。

Ascend 上的模型权重默认存成内部 NZ 格式，不能直接丢给现有迁移路径，于是每一层都要走一遍“转换 → 通信 → 恢复格式 → 原位写回”的绕行路线。为了不破坏已捕获 NPU Graph 绑定的原权重地址，最后还必须 `copy_` 回原存储：

```text
模型原权重（NZ，地址固定）
        │ NZ → ND
        ▼
本层 ND 中转权重 ←→ 本地重排 / P2P / 接收缓冲区
        │ ND → 原格式
        ▼
恢复格式的临时张量
        │ copy_
        ▼
模型原权重（原地址，新内容）
```

这张图只画了需要迁移和写回的单层主链，略去了层筛选、空闲 rank 与 sender-only 分支。其中接收缓冲区已经在一个迁移 chunk 内跨层复用，真正撑高显存的是 `load` 产出的 ND 中转结果和 `store` 恢复格式时的临时张量（如果权重本身就是合适的连续 ND 张量，则会直接使用原张量，不额外拷贝）。

问题就藏在主机与设备的异步差里。Python 这一层刚跑完循环体，局部引用就释放了，但格式转换、HCCL 通信和 `copy_` 全都还在设备 stream 上排队。代码里那句 `work.wait()` 的名字尤其具有迷惑性——很多人看到 `wait` 就以为 CPU 会停下来等通信跑完。

查核对应版本的 torch_npu 源码 [ProcessGroupHCCL.cpp](https://github.com/Ascend/pytorch/blob/38e483ee79ec8a3286517808740a811c0f0ae66c/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1055-L1150) 就能看清：`WorkHCCL::wait()` 调的 `synchronizeInternal()` 默认只是用 HCCL 完成事件让**当前 NPU stream** 等通信，只有走到 blocking wait 等特定分支时才会把主机线程拦住。也就是说，设备侧“写回排在通信之后”的顺序一点没少，缺的是拦住 CPU、别让它无节制地提前替后续几十层申请临时显存。

<a id="_3"></a>

## free_requested 到 free_completed 之间

为了拿到铁证，我们按地址和分配代际重放了 allocator 事件流。同一块显存地址会被反复借出归还，必须按代际把“分配 → 释放请求 → 最终释放”逐一配对，才不会把不同生命周期的张量混成一块：

| 状态 | 在本次排查中的含义 |
| --- | --- |
| allocated | 当前仍由张量分配占用的部分 |
| active | 仍活跃的分配，包括已经申请释放、但设备尚未用完的部分 |
| reserved | 缓存分配器保留的内存池，包括可复用的空闲块 |
| 设备总占用 | 还包括分配器之外的通信和运行时资源 |

观察器只记地址、形状等标量，并用弱引用追踪 Python 对象析构，防止观察器自己把张量多攥一会儿。典型事件流清清楚楚地画出了堆叠现场：ND 中转张量一进跨 stream 通信，Python 释放引用后 allocator 立刻收到 `free_requested`，但设备仍在读取这块存储，直到真正走到 `free_completed` 才能回池复用；偏偏在这段空档里，CPU 已经冲进第 `L+1` 层继续伸手要新内存了：

```mermaid
sequenceDiagram
    participant H as CPU / Python
    participant S as 当前 NPU stream
    participant C as HCCL stream
    participant A as 缓存分配器
    H->>A: 为第 L 层申请 ND 中转
    H->>S: 提交格式转换
    S-->>C: 建立转换到通信的依赖
    H->>C: 提交专家权重收发
    C-->>S: 完成事件约束后续写回
    H->>S: 提交恢复格式与原位写回
    H->>A: 释放第 L 层的 Python 引用
    Note over A: 存储仍被设备使用，等待释放完成
    H->>A: 为第 L+1 层继续申请 ND 中转
    Note over H,C: 主机继续提交，设备按依赖推进
```

图中箭头只表依赖不表时长。逐层 `for` 循环约束的只是主机侧的提交次序，从没要求第 `L` 层在设备上用完才准给第 `L+1` 层分配张量。

在 43 层的两 rank 小实验里（每层两块主矩阵分别是 `272 MiB` 和 `136 MiB`），这个现象暴露得淋漓尽致：原本每种主矩阵做 43 次逻辑分配，不同 rank 竟先后向分配器要了 `12～14` 个不同地址；加上排队限制后，同样 43 次分配，每种主矩阵只来回复用了 `3` 个地址。转换次数一次没少，旧存储开始及时回池周转。至于每轮结束后调用 `empty_cache`，最多只能把已经空闲的池子退还给系统，根本治不了设备还占着旧块、主机又拼命要新块造成的峰值膨胀。

<a id="_4"></a>

## 两个 Event，限制下一层何时申请

怎么给跨层提交装刹车？每层做一次整卡同步固然能把显存压到最低，但主机和设备的流水重叠也会被掐得太死；预分配一块公共 ND buffer 再拷贝转换结果，则会平白多出一次大张量 copy，而且转换算子本身的临时张量照样省不掉。我们也试过原位格式转换和缓冲区复用的方案，结果完整服务验证失败，最终撤回。

最后落地的方案出奇干净：保留原有的功能式转换和原位写回，只在每次新一层 `load()` 之前，用一条长度为 2 的 `torch.npu.Event` 队列做背压（以下省略同类其他方法，顺序与当时实现一致）：

```python
# staging 对象初始化时
self._pending_layers = deque(maxlen=2)

# 每次 load() 准备新一层之前
if len(self._pending_layers) == self._pending_layers.maxlen:
    self._pending_layers.popleft().synchronize()

done = torch.npu.Event()
done.record()
self._pending_layers.append(done)

# 后面继续原有的 NZ → ND 转换，不增加 ND → ND copy
```

妙处在于记录事件的时机：走到下一层 `load()` 入口时，上一层的通信依赖、格式恢复和原位写回全都已经按序排进了当前 stream。此时在当前 stream 上打一个 Event，它的完成点就严严实实覆盖了上一层的全部中转和写回工作；等这个点即可，用不着清空整张卡上的所有 stream。

注意 `deque(maxlen=2)` 并不等于任意时刻最多只有两层在途。层号从 `0` 起算，把事件落点排成表一看就明白：

| 进入哪一层 | 等待什么 | 随后记录的事件 |
| --- | --- | --- |
| L0 | 无 | E0，位于 L0 工作之前 |
| L1 | 无 | E1，覆盖 L0 |
| L2 | E0 | E2，覆盖 L1 |
| L3 | E1，确保 L0 已到达完成点 | E3，覆盖 L2 |

直到进入 `L3` 时才等 `E1`、确认 `L0` 跑完。这样 CPU 依然能适度超前提交、保留流水重叠，又绝不会一口气把几十层的临时张量全塞进分配器，也正好解释了前面小实验里每种主矩阵为什么稳定复用 `3` 个地址。

还要踩实一个容易写错的细节：真正挡住主机继续超前申请的，是分配前的 `popleft().synchronize()`。只调用 `record()` 不会阻塞 CPU，靠 `deque(maxlen=2)` 挤掉旧元素也不会触发任何等待。并且这个落点强依赖原有的流顺序（HCCL 完成事件先卡住当前 stream、写回排在后面、下一层入口再打 Event），只有链条不断，等到的完成点才算真正覆盖了通信中转与写回临时结果。

<a id="_5"></a>

## 从 43 层小实验放回完整 PD 服务

先看两 rank、43 层真实 NZ 权重的 P2P 小实验：一共跑三轮迁移，计时取后两轮（每轮先取较慢 rank 再求均值），`active` 峰值记相对基线的增量：

| 方案 | active 峰值增量，MiB | 后两轮平均更新耗时，ms | 每种主矩阵使用的地址数 |
| --- | ---: | ---: | ---: |
| 原始逐层提交 | 8568.02 | 358.48 | 12～14 |
| 两个历史完成事件 | 1632.00 | 357.73 | 3 |

迁移峰值一下砍掉八成，耗时几乎持平（`357.73` 对 `358.48 ms`），两组全部元素和模型权重地址校验全部通过，逐 rank 地址计数保留在[小实验结果](../../assets/ascend-eplb-memory-bounded-staging/micro-results.json)里。随后我们把它放回完整的 32 芯片 PD 分离服务，检验它在真实权重、迁移与 NPU Graph 回放共存时的表现。

两组完整服务对齐了相同的输入文件、模型、KV 上限、HCCL 配置和观察器口径（基线复用 10 月 29 日同配置数据，候选测于 10 月 30 日）：

| 项目 | 配置 |
| --- | --- |
| 模型与并行 | DeepSeek-V4-Flash-0731 W8A8 / ModelSlim；P、D 各 TP16、EP16、attention DP16 |
| 设备 | P、D 各 16 个 Ascend 910C 逻辑设备 |
| 软件 | PyTorch 2.10.0+cpu、torch_npu 2.10.0.post6、CANN 9.1.0 B243 |
| 负载 | 512 请求、客户端并发 128；输入 16,388、输出 8,192 token |
| EPLB | P：I50/W50；D：I1000/W1000；各 16 个冗余专家 |
| 投机与缓存 | DSpark gamma5 / verify6；关闭 radix cache，D 保留图回放 |
| KV 容量 | P 369,024、D 524,288 token；静态内存比例均为 0.70 |
| 通信 | 两组均复用 TP HCCL 组，D 保持 `HCCL_BUFFSIZE=1200` |

更新间隔 `I` 与统计窗口 `W` 两侧完全锁死，没有靠偷工减料（少更新、缩窗口或减冗余专家）去换显存。两组都跑完 `512/512` 条请求、零失败；优化后 P 端更新 3 轮、D 端更新 7 轮，每端 16 个 rank 全员参与。采样 rank 0、8 覆盖了总共 20 次完整更新，按地址与代际重放后就得到了文章开头的迁移 `active` 峰值。

把 D 端 7 轮更新后的平均 `reserved` 排成一条线，可以看到缓存池从第二轮起就彻底稳住了：

```text
46528 → 46548 → 46548 → 46548 → 46548 → 46548 → 46548 MiB
```

结合全部 rank-update 结束后活跃增量归零、分配块悉数释放，足以确认更新建立的是一块可复用的固定周转池，没有每轮漏留一批新张量。逐 rank、逐轮的原始明细保存在[缓存对照](../../assets/ascend-eplb-memory-bounded-staging/memory-per-rank.csv)与[更新记录](../../assets/ascend-eplb-memory-bounded-staging/update-per-rank.csv)中。

<a id="_6"></a>

## update 有没有因为等待而变慢

既然让 CPU 稍微等了一下，就必须正面验算更新耗时到底有没有变长。读取 `EPLBManager` 原生重平衡日志，每轮取 16 个 rank 的最大值，把包含首次运行开销的第 1 轮单列，后续均值取 P 端第 2～3 轮、D 端第 2～7 轮：

| 重平衡耗时，ms | P 优化前 | P 优化后 | D 优化前 | D 优化后 |
| --- | ---: | ---: | ---: | ---: |
| 第一轮 | 2259.0 | 2290.0 | 1711.0 | 1707.0 |
| 后续轮平均 | 885.50 | 851.50 | 906.83 | 899.83 |

后续热更新均值不仅没涨，还略有回落；P 端首轮慢了 `31 ms`，对照省下的 3 GiB 以上显存完全值得保留。不过这里也要说清边界：两组的动态规划结果略有差异，实际发送量也有微调（P 端平均每 rank 每轮从约 `15,139.51 MiB` 变为 `14,973.69 MiB`，D 端从约 `16,287.46 MiB` 变为 `16,279.30 MiB`），因此那几毫秒的波动不能全算成事件队列的功劳或代价。

道理很朴素：CPU 等待的那一小会儿，设备本来就在满负荷消化前面排进去的层；卡着完成点再申请新层，既刹住了内存堆叠，又保住了大部分流水重叠。队列太短会伤重叠，太长又会抬峰值，具体深度仍需在同工作量下实测权衡。

这次留用方案的依据很明确：迁移峰值和缓存池水位显著下降，后续更新均值停在原有区间；至于端到端生成速度有没有收益，仍要靠同负载下的 TPOT 与稳态吞吐另行回答。完成事件队列后来一直留在 NPU staging 内部，只管专家迁移的生命周期，绝不会给普通 forward 添一丁点同步。

全部原始记录可从[汇总与来源校验值](../../assets/ascend-eplb-memory-bounded-staging/evidence.json)、[小实验](../../assets/ascend-eplb-memory-bounded-staging/micro-results.json)、[逐 rank 缓存](../../assets/ascend-eplb-memory-bounded-staging/memory-per-rank.csv)、[逐轮更新](../../assets/ascend-eplb-memory-bounded-staging/update-per-rank.csv)和[迁移峰值](../../assets/ascend-eplb-memory-bounded-staging/lifecycle-peaks.csv)逐项复核。专家身份、物理槽位与迁移算法本身见[动态专家负载均衡怎样安全地迁移权重](../distributed/ascend-dynamic-eplb-weight-migration.md)（该篇固定了更早版本，本文接续其后的临时存储排查）。

再往后的[物理存储迁移重构](ascend-eplb-physical-storage-migration.md)则更进一步，直接替原权重建物理字节视图、去掉了整层 NZ↔ND 中转，只保留迁移算法必需的 scratch。这两次优化先后解决了“临时张量排得太多”和“临时中转本身太大”两层问题，各自版本与实测数据也都独立留档。

[返回 EPLB 专题](../distributed/eplb-study-guide.md)。

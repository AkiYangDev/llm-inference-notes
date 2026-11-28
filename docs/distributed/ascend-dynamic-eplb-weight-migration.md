# 静态 EPLB 之后：动态专家负载均衡怎样安全地迁移权重？

> 版本提示：本文记录旧 ND 中转路径及其问题。后续实现改用[原权重物理字节视图](../performance/ascend-eplb-physical-storage-migration.md)，阅读当前方案请接着看该文。

静态 EPLB 在模型加载时就把各专家的位置定死了。一旦换成动态 EPLB，就必须在服务持续运行的过程中搬动权重：上一轮住在 `rank 0` 的专家，下一轮可能要搬到 `rank 1`，空出来的槽位再腾给别的专家。

最棘手的问题藏在切换顺序里。如果新路由先切过去，token 会被送进还装着旧专家的槽位；反过来如果先动手覆盖旧槽位，又可能把对端还没拉完的源权重冲毁。更要命的是，这两种错都不会让进程立刻崩溃，只会静悄悄地把后续推理算偏。

本文接续[场景静态 EPLB](../performance/ascend-910c-prefill-scenario-static-eplb.md)，顺着一次完整更新追踪负载计数、权重迁移与路由生效。源码固定为 `AkiYangDev/sglang @ 70d8a7a43b52826377618efa618730d4634fb9ac`（对应社区 [PR #46233](https://github.com/sgl-project/sglang/pull/46233) 查阅时尚未合并的公开快照），限定在固定 EP 拓扑内，不涉及 Elastic EP 扩缩容、故障恢复或任意后台热更新，相关材料摘录保存在[源码与验证范围摘录](../../assets/ascend-dynamic-eplb-weight-migration/evidence.json)中。

## 一、专家身份没有变，变的是物理槽位

动态 EPLB 动的是“住址”，不是“身份”：Router 选的始终是逻辑专家，设备上每个槽位存放的是它的一份物理副本。把整个模型缩成 `A`、`B`、`C`、`D` 四位逻辑专家、两张卡各两个槽位，看一次 `B`、`C` 互换就能把全貌立住：

| 位置 | 旧布局 | 新布局 |
| --- | --- | --- |
| rank 0 / slot 0 | A | A |
| rank 0 / slot 1 | B | C |
| rank 1 / slot 0 | C | B |
| rank 1 / slot 1 | D | D |

互换完成后，Router 依然照模型原样选 `B` 或 `C`，只是 dispatch 查新表时把它们引到了新槽位；加冗余槽位也同理，多出来的是物理副本，逻辑专家的身份并未改变。

[ExpertLocationMetadata](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/expert_location.py#L312-L340) 里维护着这套双向坐标：`physical_to_logical_map` 记每个槽位住着谁，反向映射列每位专家有哪些可用槽位，连同 CPU 副本、有效副本数和按 rank 分发的映射都必须同步更新。顺便区分两个开关：`ep_dispatch_algorithm=static` 管前向如何消费当前 dispatch map，`--enable-eplb` 管管理器是否按负载动态重算布局，两者可以同时开启；后文单机 OFF/ON 对照就保持了相同的 static dispatch 与冗余预算，只切 EPLB 开关。

回到上面那次交换：必须让 `rank 0` 先拿到完整的 `C`、`rank 1` 先拿到完整的 `B`，才能放行新映射。同时没参与搬家的 `A` 和 `D` 也必须原封不动，尤其要防住底层整块复制把相邻槽位顺带冲花。

## 二、先知道谁真的忙，才能决定搬谁

规划算法吃的是逻辑专家负载。物理 `slot 3` 迁完一次后可能换了主人，因此必须先把物理槽位上的旧计数归回当时对应的逻辑专家身份。

具体实现分为三步：先统计有效 TopK 的物理专家选中次数，再按当前布局折合成逻辑专家计数并在参与进程间求和，最后把逻辑负载、槽位预算和拓扑交给社区的 `rebalance_experts()` 生成新布局，对应代码见[计数转换与归约](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/expert_distribution.py#L1042-L1064)与[规划入口](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/expert_location.py#L175-L223)。

采集过程中要扫清两类脏数：一是排除图捕获补齐行并按 shared expert 规则拆分，只留 routed expert 的真实计数；二是在投机解码下隔离 Draft 与 Target。两者可能共用进程级 recorder，但 EPLB 只迁移 Target 权重，因此[Draft 隔离上下文](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/model_executor/model_runner.py#L1603-L1615)会阻止 Draft 写入 Target 的计数 buffer。

为了压低逐层统计的开销，[NPU 统计实现](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/npu_statistics.py#L24-L67)里的 `BatchedTopKStatisticsMixin` 会先把各层 route 攒进预分配 buffer 再批量计数，遇到容量不足或同层调用越界时退回原精确路径、不丢任何一条 route；同时由于 Graph warmup/capture 可能绕过常规 reset，完整捕获前向启动时会专门重置 Python 写入偏移，但保持设备 buffer 指针稳定。至于副本数量与物理落位具体如何算出来，可接着看[16 个冗余专家分配实例](eplb-redundant-expert-allocation.md)。

需要注意，这套计数和日志里的 balancedness 只衡量“路由分布是否更均匀”，至于 NPU 实际跑得快没快、整服务吞吐涨没涨，还得看后面的实机压测。

## 三、先搬完整的专家数据，再覆盖模型槽位

回到 `B`、`C` 互换的现场：`rank 0` 要发 `B`、收 `C`，`rank 1` 要发 `C`、收 `B`。假如 `rank 0` 直接把收到的 `C` 写进 `B` 的模型槽位，而发往 `rank 1` 的通信还在读这块内存，对端收到的就是一锅半新不旧的夹生数据。哪怕是单卡本地交换 `[A, B] → [B, A]`，直接 `slot0 ← slot1` 也会把 `A` 当场覆盖掉。

为了避开读写踩踏，Updater 会先给接收目标建好临时缓冲区。每一层先分析新旧差异、安排发送并等通信落稳，最后才统一拷回模型槽位。找源数据时遵循一套优先级：没变的槽位直接跳过；本卡已有副本就本地拷贝；同卡要补多份相同专家就复用已收到的结果；其余才找同机或跨机远端来源，详见[单层入口与接收分支](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/expert_location_updater.py#L246-L427)。

```mermaid
sequenceDiagram
    participant M as EPLB manager
    participant W as Model weight storage
    participant T as Temporary buffers
    participant P as Peer rank
    participant R as Routing metadata
    M->>W: Read sources using old layout
    M->>T: Stage local moves / receive destinations
    W->>P: Send old expert values
    P->>T: Receive required expert values
    M->>M: Wait for submitted communication
    T->>W: Copy completed values into model slots
    M->>R: Update metadata for completed layers
    Note over W,R: Subsequent execution must observe matching weights and maps
```

图里的箭头对应严格依赖。在[通信与回填](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/expert_location_updater.py#L549-L582)中，提交 `isend/irecv` 拿到 Work 后必须先 `wait()`，再执行接收回填和 buffer-to-weight 拷贝；Python 刚把通信提交出去时，目标权重远没到可读状态。

还要记住，搬一位专家绝不止搬两块权重矩阵。W8A8 后处理后的 routed expert 挂着 `w13`、`w2` 以及配套的 scale 和 offset 共 6 个张量，必须沿专家维打包一起搬；哪怕矩阵换成了 `B`，只要 scale 还留着 `C`，张量形状完全合法，算出来的结果却全错了。[迁移检查脚本](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/test/manual/ep/test_eplb_weight_migration.py#L53-L129)通过真实后处理和注册接口构造这组张量，并区分 routed view、完整存储与 fused shared 区域，用作逐值验收入口（当前尚未覆盖全部模型与所有层）。

## 四、Ascend 的特殊之处：逻辑切片不等于可直接传输的存储

在普通连续张量上，`weights[expert_id]` 拿到的就是一位专家的自包含数据。但在 Ascend 内部格式下，逻辑切片和底层物理存储并不总是一一对应。

比如某个 NZ 视图逻辑上只切了一位专家，它的 backing storage 却依然挂着一整层。此次适配直接拿这类视图做迁移时，既撞上了 offset view 的通信限制，又碰到某些 NZ-to-NZ 切片拷贝会波及整块 backing storage、把旁边根本没搬的槽位一并改写的问题——这类静默破坏光核对 shape 根本查不出来。

因此该快照采用的稳妥方案，是在[ND buffer、逐层复用与写回](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/expert_location_updater.py#L135-L243)里先将内部格式权重整层转成普通 ND 工作区，在 ND 视图上完成槽位搬运与 P2P（P2P 保留必要的内部格式 staging），最后再用 `copy_` 原位写回模型 Parameter。

![Model storage, ND workspace and receive buffers](../../assets/ascend-dynamic-eplb-weight-migration/nd-staging.svg)

原位写回保住了原 Parameter 的底层存储、内部格式和指针地址，已捕获的 NPU Graph 与现有张量视图不会失效，映射张量同样原位更新；至于设备何时读到新权重，则由执行顺序兜底。

显存上，这条路径同时占着原权重、ND 层工作区和接收临时 buffer。代码按样本层建一份兼容工作区并在各待更新层之间复用，避免了每层长期留一份或反复物化整层，但格式转换与复制本身的带宽和内存成本仍在。通信方面，固定快照里的[组创建代码](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/comm_utils.py#L15-L36)让 `get_eplb_device_group()` 沿用 WORLD 成员新建并缓存专用 HCCL 组，配了 `hccl_buffer_size=32` MiB 与 host expansion，用来和前向通信的大 MoE buffer 隔离（注意这 `32 MiB` 只是通信参数，不是整次迁移的全部显存开销）。

## 五、什么时候让新路由生效？

直到新权重稳稳落回目标槽位，[Updater 的提交顺序](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/expert_location_updater.py#L38-L81)才调用旧 metadata 的 `update()`，原位改写本次选中层的双向映射：已更新的层切到新权重和新映射，未更新的层维持旧状态。

整套动作挂在[forward 尾部](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/model_executor/model_runner.py#L1905-L1907)触发：`ModelRunner` 步步推进 `EPLBManager`，攒够约定迭代数后，[manager 更新循环](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/eplb_manager.py#L145-L222)读统计、做规划并执行更新。默认不分块时重平衡前后都会同步设备；若走分层分块 generator，则是在多个推进边界分段切换，不能当成全模型一瞬间原子切完。

因此“服务运行中迁移”依然牢牢受执行边界约束。当前依赖设备顺序、通信等待与逐层 metadata 提交；日后若想改成异步迁移流、并发执行器或双版本权重，就必须重设读写同步，单靠原位 `copy_` 扛不住并发读写。同时，所有参与 rank 必须拿到一模一样的计划，按逻辑专家编号和统一区间提交 P2P 批次；本轮没收到 token 的 rank 也可能得参加归约和发送，如果日后改成 EP 子组，还要重新核对 WORLD 编号、成员与映射假设。

还要看清容错边界：这套顺序保证了正常路径不出错，但并不提供中途失败的自动回滚。要是前面几层已经盖上了新权重、后面某层通信失败，旧 metadata 可救不回已被覆盖的槽位（Elastic EP 的缺失专家恢复另有前提，不能当成通用兜底）。

## 六、验证要覆盖数据、地址和执行窗口

日志里刷出一句 `rebalance end`，顶多证明流程没中途抛异常。真正验收迁移正确性，必须同时看到四样东西：布局确实变了、目标槽位落进了正确数值、未迁移槽位原值丝毫未动、以及接下来的模型前向确实按新状态算出了正确结果。

目前已公开的验证材料分属三层（详细版本与边界见[社区移植报告](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/test/manual/ep/reports/ascend_dynamic_eplb_upstream_20261024.md)与[早期集成报告](https://github.com/chenxu214/ci_sglang/blob/f040177346d5eca8ea38ce8d569444f4a5176206/test/manual/ep/reports/ascend_dynamic_eplb_delivery_20261024.md)）：

| 范围 | 已有证据 | 证明边界 |
| --- | --- | --- |
| 固定社区移植快照的 CPU 检查 | 8 组、39 项：计数、Draft 隔离、阈值、通信组复用、W8A8 注册、首次周期等 | mock 与 CPU 逻辑通过，不代表实机吞吐 |
| 同次移植的 NPU 计数探针 | 8 个 replay 场景与独立整数 oracle 相等，2 个 eager overflow 场景不丢计数，buffer 指针稳定 | 使用真实 capture 回调及 model/attention stub，不是完整模型迁移性能 |
| 较早集成版本的模型与 PD | 单机 16/16 复制检查；PD 两臂共 192 条计划请求成功、64 对正式输出一致，ON 窗口 P/D 各 rank 有真实布局更新 | 固定源版本的功能覆盖，不是完整任务精度或社区新基线的重测 |

写逐值测试时有个小坑：不能给所有专家填同一个常数，否则 `B`、`C` 搬反了照样通过；必须让不同专家以及张量内部不同位置都有可区分的值，并把未变槽位、shared 区域、量化辅助张量、内部格式和原指针全都验一遍，才算兜住上面那次交换的核心风险。

在 PD 功能验证里，OFF 组所有 rank 零更新；ON 组在含准备请求的窗口内，P 端每 rank 更新 4 次、D 端每 rank 更新 10 次，全部产生了非零布局变化（窗口严格排除了启动前和请求结束后的日志）。不过这组正式用例输入只有 `689–708` token、输出 `128`，证明的是短请求上的真实迁移能力，并未覆盖 `16K` 长测，复制输出一致也还不能等同于通用任务精度评估。

## 七、搬得正确之后，还要偿还迁移成本

搬得正确只是入场券。动态 EPLB 额外引入了 route 采集、负载归约、规划、暂存迁移和 metadata 切换，还会挤占前向调度时间，新布局必须在后续请求里把这笔开销挣回来才算划算。

短测里，第一次重平衡何时发生尤为敏感。[首次周期与窗口约束](https://github.com/AkiYangDev/sglang/blob/70d8a7a43b52826377618efa618730d4634fb9ac/python/sglang/srt/eplb/eplb_manager.py#L49-L95)规定，仅在 NPU、单节点、static dispatch、trivial 初始布局且关闭 Elastic EP 等条件下，才把首个学习周期缩到 64 次推进，之后恢复配置周期，并强制重平衡间隔不小于统计窗口。首次短窗口之所以敢依赖未写区域初始为零，是因为此前尚未切过布局；一旦已经换过布局，若窗口里混着旧布局的物理计数，新映射就会把负载算到错的专家头上。

较早的冻结集成版本在单节点复制负载上跑过三轮对照（Ascend 910C、DeepSeek-V4-Flash W8A8、16 逻辑设备、TP/EP/attention-DP=16、DP1；`N320/C128`、目标 `6 req/s`，实际输入 `16388`、输出 `1024`、cache 0%，关闭 DSpark/Compact；每轮全新进程与 trivial 初始布局，仅切 EPLB 开关）：

| 执行顺序 | whole 输出总吞吐（token/s） | TTFT 平均（s） | TPOT 平均（ms） | E2E 平均（s） |
| --- | ---: | ---: | ---: | ---: |
| 第一次 ON | 1397.65 | 19.79 | 55.10 | 76.19 |
| 全新 OFF | 1311.01 | 25.62 | 55.80 | 82.67 |
| 全新 ON | 1385.85 | 20.45 | 55.20 | 76.90 |

三轮均为 `320` 请求成功、`0` 失败，两轮 ON 的整机总吞吐分别比 OFF 高约 `6.61%` 和 `5.71%`。但要注意这组数据的边界：它是特定冻结版本的固定负载复核，没有置信区间，也没在当前社区移植版重测；本测关掉了投机解码（AL 与严格草稿接受率不适用），整机口径也不能直接套用其他 P8+D8 的 PD16 分母。另外，正式请求前两边都发了 16 条各输出 64 token 的准备请求，ON 可能在准备期就已经学习并完成迁移，所以这组结果衡量的是整套动态适配策略（准备加正式总时长降约 `3.17%`，不含加载、AIS 初始化与编排收集），而非固定新布局的纯前向速度。

放到 PD 分离里，早期版本的表现则起伏得多：正序测过约 `+7.39%`，反序却出现过约 `−7.35%`；后来刻意调高迁移频率的短功能测试里，准备加正式窗口耗时反而是 OFF `31.867` 秒、ON `36.623` 秒。这些早期材料证明了 PD 上确实能安全搬动专家，但单机正向结果不能替代 PD 实测，尚不足以据此断言 PD 必然有稳定净收益。

关键在于更新周期怎么卡：周期太短，样本少又频繁交迁移学费；周期太长，短突发负载都跑完了布局还没来得及换。迁移次数、字节量和路由均衡度只能解释机理，要不要在线上打开，最终还是看同口径下的端到端服务耗时。

顺着这条旧 ND 路径再往下追，还会冒出一个隐藏的显存坑：哪怕 Python 已经改成逐层提交，异步执行依然会让多层临时存储堆在分配器里。后续的[显存优化一文](../performance/ascend-eplb-memory-bounded-staging.md)用完成事件和地址代际记录把这段生命周期彻底查清了。

[返回 EPLB 专题](eplb-study-guide.md)。

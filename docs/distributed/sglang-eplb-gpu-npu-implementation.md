# SGLang 的动态 EPLB：GPU 和 NPU 到底共用了什么，又差在哪里？

把动态 EPLB 接到 Ascend NPU 上时，最先绕不开的是一道架构边界题：SGLang 现有的 GPU 代码里，哪些可以直接复用，哪些必须针对 NPU 另做适配？

顺着调用链拉通看，两边解决的是同一个问题：统计有效专家负载，算出一份新布局，把权重安全搬到位，再切换路由映射。整条主流程和布局规划算法完全可以共用；真正需要分道扬镳的，集中在四处贴近硬件的接口：怎么数清剔除 padding 后的有效路由、怎么把设备特有的权重存储递给公共搬运函数、走哪一个通信组，以及 NPU 图捕获怎样绕过或进入模型入口。下文就按执行顺序一段段对照。

本文基于 PR #49701 整理后的固定源码截面 `2914be608009b65099c4c52ba118a597bf1b1421`，对比常规 CUDA GPU 路径与该 NPU 路径（GPU 侧不同通信与量化后端会走各自子分支，下文按实际条件展开）。文中四张架构图均对应这一固定提交。

## 一、先把整条链放在一起

一轮动态 EPLB 更新按数据流正好分成四段：先记录专家收到的路由工作量；再把窗口统计交给 Planner 算出新的物理布局；接着由 Updater 把权重搬进新槽位；最后切换路由映射，让后续前向生效。

拿专家 `E0` 的一次迁移串起来看最直观。统计发现 `E0` 过热，算法决定在另一张卡上增放一份 `E0`；搬运函数把权重送到指定槽位，等数据彻底落稳，新映射才会放行后续 token 走向新槽位。GPU 和 NPU 都要走完这四步，差异只在每一步怎样接触底层设备数据。

![GPU 与 NPU 共用的主链及各自接入位置](../../assets/sglang-eplb-gpu-npu-implementation/shared-pipeline.svg)

这里“规划”和“搬运”两层各守边界：Planner 只看逻辑专家负载，输出副本数和物理槽位表；Updater 对比新旧映射，负责挑出本卡可复用的权重、选定远端发送源，并在覆盖前保护源数据。迁移到 NPU，根本不需要重造一套副本分配算法。

[`EPLBManager`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/eplb_manager.py#L115-L177) 负责读统计、判断是否触发重平衡并调用更新入口；`ExpertLocationUpdater.update()` 则严格保证先搬完权重、再更新当前 metadata。新映射生效时目标槽位必须已有完整权重，这条先后铁律在 GPU 和 NPU 上一模一样。

至于更新间隔 `I`、统计窗口 `W`、冗余预算和算法选择，也都是跨硬件的公共概念。我们在 NPU 实测里用过的 `P50/W50`、`D4000/W1000` 只是针对当时服务的参数取值，并不是写死在硬件路径里的常量，实际该配多大仍取决于各自请求长度与 batch 节奏。

## 二、计数目标一致，计数入口不必一样

两边喂给 Planner 的目标完全一样，都是“真实 token 的有效路由热度”。但不同 dispatch 后端暴露的字段和图 padding 行为各不相同，因此[工厂选择](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_distribution.py#L418-L455)并没有按设备硬拆两套 recorder 类，而是在 `stat` 配合 DeepEP 的路径下按后端语义分配两类入口：

- CUDA 的 `normal` 模式走 `_SelectExpertsSinglePassGatherer`，直接从选中的专家 ID 计数；
- CUDA 的 `low-latency` 模式走 `_DeepepLowLatencySinglePassGatherer`，直接消费后端返回的接收计数；
- NPU 上 DeepEP 的 `normal`、`low-latency` 和 `auto` 三种模式则统一走前者，读取已经把无效 padding 行屏蔽为 `-1` 的 TopK ID（`stat_approx` 走另一条近似统计分支，不与这张图混用）。

![有效路由经过不同入口进入同一个统计窗口](../../assets/sglang-eplb-gpu-npu-implementation/route-counting.svg)

NPU 之所以不能在 low-latency 下照搬接收计数，是因为图捕获回放会把输入补齐到固定档位。补齐行虽然路由权重被清零、不会影响最终数值，却仍保留着合法的专家 ID 并进入 dispatch，导致后端接收计数把 padding 也一并算了进去。图中用 4 行示意（2 行真实工作 + 2 行 padding）：接收端看到 4 行，均衡器真正需要的有效负载只有 2 行。此前双设备实测里“接收计数 `64/64`、有效计数 `64/0`”的完整现场，详见[接收数量与有效路由的对照文章](../performance/deepep-received-vs-valid-routes.md)。

即便复用了同一个 `_SelectExpertsSinglePassGatherer`，[计数实现](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_distribution.py#L643-L659)内部依然按设备切了底层算子：`topk_ids.is_cuda` 为真时调专用计数 kernel，为假时则把 ID 展平、屏蔽越界项并用 `scatter_add_` 累加。

另外，CUDA 的部分 TopK 后处理还有一条融合优化路径。当 recorder 提供了当前层计数 buffer 且映射方式满足[融合映射的选择条件](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_location_dispatch.py#L123-L137)时，[TopK 调用处](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/layers/moe/topk.py#L2634-L2662)会在一个 kernel 里顺带完成逻辑到物理 ID 映射与计数，随后跳过重复的 recorder hook；未命中才退回常规后处理。所以图里标作“TopK 计数”只代表数据来源，不能据此断定每层必然多起了一个独立计数 kernel。

维护者看这两个入口，只需守住同一条底线：只要最终进窗口的数字准确表达了真实 token 的有效专家分配，后面就能无缝共用同一套窗口与规划算法。

## 三、最主要的权重差异，发生在进入 updater 以前

真正体现硬件差异的分水岭，其实卡在把权重交给搬运函数之前。

GPU 常规路径从模型取出专家权重列表，按原张量创建 scratch，再送进 `update_expert_weights_single_layer()`。对于连续 `[E, M, N]` 权重，切片 `weight[e]` 就是一位专家的完整数据。当然，[公共 raw 更新与单层准备](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_location_updater.py#L148-L296)同样要处理非稠密切片，会先检查单专家布局，没法直接发的就准备连续发送区，满足条件时改用 `int64` view 搬运。GPU 侧并非没有存储布局适配，只是复杂度相对可控。

到了 Ascend NPU，权重常常同时叠着 NZ 内部格式、物理 padding、内层转置和量化打包。此时逻辑上的 `numel()` 只描述可见张量，未必等于一张物理专家块的真实字节长度。旧 NPU 方案为此绕了大弯：整层先转成连续 ND 工作权重，迁完再转回 NZ 写回；当前方案则干脆给原存储建一层字节别名。

![连续权重与 NZ 存储都转交给同一个单层搬运器](../../assets/sglang-eplb-gpu-npu-implementation/weight-adapter.svg)

`_ExpertWeightAdapter` 对外交付的是形状为 `[路由专家数, 每专家物理字节数]` 的 `uint8` 视图：每一行严丝合缝对应一位专家的完整物理存储，写这一行就直接落回模型原存储，而原张量的 shape、stride、dtype 和 NZ 描述符纹丝不动。

图里的“ND 字节描述”只存在于这层临时通信视图，底层比特没有经历任何解码、矩阵重排或重新量化，就像把一整箱分格整齐的货物原封不动抬上搬运车，箱子里怎么分格继续留给原来的计算内核解释。当然，装箱前必须严格验清每箱边界，绝不能因为“底层都是字节”就假设任意 view 都安全；ND 打包与 NZ 分块两类边界校验细节，分别见[合法 int32 view 的修复](../performance/eplb-packed-nd-byte-boundaries.md)和[FP4 格式和严格块检查](../performance/eplb-fp4-nz-format-validation.md)。

## 四、进入单层搬运后，源保护和 P2P 计划共用

权重经过适配器整理成“一行一位专家的可写字节视图”后，[NPU 迁移入口](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py#L57-L106)就能直接把它们塞进公共单层更新函数（以下省略参数准备）：

```python
update_layer_fn(
    routed_experts_weights=adapter.make_weight_views(weights),
    temp_buffers=temp_buffers,
    old_physical_to_logical_map=old_placement,
    new_physical_to_logical_map=new_placement,
    group=group,
    # 其余拓扑与诊断参数省略
)
```

从这一行往下，GPU 和 NPU 彻底合流：来源筛选、本地暂存、远端 P2P 收发和目标写回全跑同一份代码。维护者查搬运计划只需看公共 updater，只有碰到 NZ 字节边界时才需要钻进 NPU 适配器。

![两边共享的迁移依赖与映射提交顺序](../../assets/sglang-eplb-gpu-npu-implementation/update-order.svg)

字节视图虽然省掉了整层格式转换，但并没有改变迁移的数据依赖。假设本卡旧槽位装着 `B`、`C`，新布局要求换成 `C`、`B`：要是直接把 `C` 盖进 `B` 的位置，再回头读旧槽位里的 `B`，源数据早就没了。公共流程因此始终先保护待读源数据，把本地搬移和远端接收先落进临时缓冲区，等通信完成后再按计划写回原槽位。

跨卡传输由 `P2POp` 组织收发并经 `batch_isend_irecv` 提交，按 expert ID 区间分批等待对应 work，再从临时区拷回权重。注意这里的 P2P 发生在权重更新阶段，和前向推理里搬运 token 的 MoE all-to-all 是两套互不相干的通信。

NPU 在入口处额外加了一层筛选，跳过未变化的层和无需参与的 rank，但判断本 rank 能不能退出时，绝不能只看“本卡新旧槽位一样”——本卡自己可能不用收新专家，却可能是别张卡要拉的源头，所以 `_rank_may_send_experts` 必须参与判定。它只用来省掉无谓的准备工作，并不替代公共算法挑选具体发送对象。

## 五、通信器不同，预热的目的相同

在通信组选择上，[`get_eplb_group`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_location.py#L41-L50) 给两边走了不同分支：固定版本里，GPU 返回 `None`（走 PyTorch 默认通信组）；NPU 在非弹性、`PP=1` 且 TP 覆盖整个 WORLD 时，直接复用已有的 TP device group，并在迁移入口严格校验 TP、EP、EPLB 组与 WORLD 规模一致（模型前向所用的 TP、EP 等其他通信组和专用通信器另按各自入口查看）。

NPU 复用 TP 组的直接动机是省显存，避免为了 EPLB 额外激活默认 WORLD 的 HCCL 设备通信资源。不过这层复用不能只凭“都是 HCCL”就随意放开：一旦 TP 退化成 WORLD 的子组，rank 编号和 root 语义都会改变，绝不能原样替换，当前版本也刻意守住检查、不宣称支持 PP。

虽然通信器不同，两边在[初始化与预热入口](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/distributed/bootstrap.py)做预热的目的却完全一致：GPU 为符合条件的 CUDA/NCCL 静态完整 EP 路径预热默认组 EPLB P2P，NPU 则在开启 EPLB 且非对应弹性分支时预热 TP 组的 P2P 与归约，目的都是把通信资源的显存占用提前显露在 KV 容量规划之前，免得等到第一次重平衡才突然把显存打爆。

顺带厘清两个容易误读的常数：NPU 预热里的 `4 MiB` 只是每 peer 的测试 payload，不是 HCCL 缓冲区上限；早期专用小组用过的 `32 MiB` 配置，也不再适用于最终复用 TP 组的版本。排查显存占用时务必对齐当前通信器、首次激活与稳态 OFF/ON 阶段，详见[TP 与 WORLD 资源实验](../performance/ascend-eplb-tp-world-memory.md)。

## 六、图与 draft 的约束，也不能按设备名省略

不管跑在 GPU 还是 NPU 上，捕获好的计算图在回放时都必须读到迁移后的新权重。当前 NPU 字节视图直接原位写回原分配、保留张量元数据，保住了图里绑定的权重地址关系；但地址不变只回答了“去哪读”，还要靠正确的流依赖保证“写完再读”。

投机解码下的 draft 计数隔离则属于公共统计生命周期。`ModelRunner.forward` 会依据 `is_draft_worker` 进入 recorder 的禁用上下文，确保禁用期间既不重置也不发布 target 的统计；这条规则在公共入口生效，绝不是 NPU 独有的补丁。

之所以在 NPU 的[图后端 capture 方法](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py)里还要额外套一层保护，是因为部分捕获回调会绕过 `ModelRunner.forward` 直接调模型；因此 warmup 和 capture 都复用了同一个 recorder 禁用上下文。看这段代码时要顺着真实调用链核对覆盖范围，别因为文件名里带着 `cudagraph` 就以为它只服务 CUDA。

把上面几处边界摆在一起，分层原则就很清楚了：窗口、规划算法和单层搬运计划留在公共层；存储描述符、原地址字节视图和设备图回调留在 NPU 层；公共工厂只保留能讲清统计语义的最小分支。减少设备分支的前提，是接口本身的含义依然清澈。

## 七、已有实验支持哪些比较

| 问题 | CUDA 常规路径 | 本文固定的 NPU 路径 |
|---|---|---|
| 统计对象和窗口 | 公共 recorder / accumulator | 同一套对象与窗口 |
| Planner | 公共副本分配与布局算法 | 复用相同算法入口 |
| 交给 updater 的权重 | 原张量，必要时做稠密发送准备 | 原存储的可写 uint8 专家行 |
| 单层来源、通信、写入 | 公共 updater | 调用同一个 updater |
| 本条 EPLB 通信组 | 默认组 | 满足约束时复用 TP device group |
| 当前 NPU 拓扑约束 | 不能据此列举全部 GPU 支持范围 | PP=1，TP=EP=组规模=WORLD |

之前公开过的那组实测数据（P 端更新 `696 → 611 ms`、D 端更新 `730 → 658 ms`，以及相同实际 KV 容量下 P / D 每芯片采样 HBM 中位数减少 `839.5` / `1641.5 MiB`），比较的是 NPU 上旧 ND 中转路径与新物理存储路径的差异（两轮各自按负载生成迁移计划，完整条件见[原始存储路径文章](../performance/ascend-eplb-physical-storage-migration.md)）。

如果后续要横向对比 GPU 与 NPU 两条迁移实现，至少要对齐布局变化、每专家物理字节数、源与目的分布、参与 rank、网络拓扑和计时完成边界；对比完整服务时，还要把实际 batch、上下文长度、KV 容量、投机配置与请求负载一起拉齐。顺着这组对照口径往下测，才能把权重表示、通信组和后端执行各自贡献的时间差拆得明明白白。

文中四张图的 [SVG 原文件与固定源码索引](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/sglang-eplb-gpu-npu-implementation/diagrams.zip)支持直接下载。给团队做技术串讲时，建议先拿第一张共用主链定框架，再用第三张讲透 NPU 权重适配器，遇到计数或通信组问题再按需切回对应分支，不必一上来就把所有文件从头背到尾。

[返回 EPLB 专题](eplb-study-guide.md)。

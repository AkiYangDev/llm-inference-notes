# 专家收到的 token 一样多，为什么有的卡还是更慢？

盯 EPLB 热度表时常会遇到一件让人挠头的事：几张卡上的专家收到的 token 总数差不多，均衡度都贴近 `1` 了；一拉开 profiling 时间线，却照样有一张卡早就干完活在干等，另一张卡迟迟进不了下一阶段。哪怕继续搬专家把热度表拉得更平，整轮 forward 耗时也纹丝不动。

遇到这种情况，必须把账拆开算。卡上的路由总数只是工作量的一维汇总；真正落到硬件执行，算子还要面对每位专家的矩阵形状、分块尾块和权重访存，通信要等对端数据与流依赖就绪，MoE 前面的 Attention 也各自扛着不同的本地请求。单凭一张路由计数表，根本装不下这些时间。

下面沿一层 DeepSeek MoE 逐步拆解：先核清热度表到底在数什么，再看同样的总数怎么拆出截然不同的分组和块容量，最后用一张双 rank 时间线厘清通信等待究竟该记在谁头上。源码固定在 SGLang [`2914be60`](https://github.com/sgl-project/sglang/tree/2914be608009b65099c4c52ba118a597bf1b1421)；正文用教学矩阵分组、64 行分块与双 rank 时间线拆解机理，第一节先摆一组 Ascend 910C 实测的有效路由数据。

## 一、先问“一样多”是在数哪一层

单个 token 经过 TopK 路由会同时选中多位专家。以 TopK 8 为例，一行有效 token 会生出 8 条 `token → expert` 关系；热度表把这 8 次选择分别记到对应专家名下，数的是**路由条数**，而不是客户端看到的单枚生成 token。

在 EP 并行下，专家分散在不同 rank 上，本卡的本地专家会接住来自整个 EP 组多个源 rank 的路由，因此它们的合计并不等于本卡在 Attention 阶段处理的原始 token 行数；真正进专家计算之前，这些路由通常已经按本地专家重新归类。

说两张卡“一样多”之前，至少要追问三层：两张卡的专家路由总和是否相等、卡内每位专家的计数向量是否一致、以及两份统计是不是取自同一层的同一次 forward。只比总和是最弱的条件，一求和就把卡内分布全抹平了。

翻开固定源码里的 [`compute_gpu_physical_count`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_distribution.py#L1183-L1211)，它会先把每个 rank 的物理专家计数加总，再拿各 rank 均值除以最大值算均衡度（带防除零小量）。只要两张卡合计都是 `1,024` 条，比值就是 `1`；函数里叫 `utilization_rate`，其实只度量这份计数的均匀度，并没有读取任何设备忙碌率或 kernel 时长。

更早一步还得验明这些路由到底是不是真实 token。此前我们在两张 Ascend 910C 逻辑设备上做过对照：每张卡分配 8 行、只有 4 行有效，真实行全部发往 rank 0，padding 行发往 rank 1：

| 同一次双 rank 实验 | rank 0 专家合计 | rank 1 专家合计 |
| --- | ---: | ---: |
| DeepEP 接收条目 | 64 | 64 |
| 有效 TopK 路由 | 64 | 0 |

虽然 padding 行的路由权重清了零，dispatch 依然老老实实把它们送到了接收端。这组实验验证的是计数语义与 combine 正确性（未测专家 MLP 耗时），但它首先敲了一记警钟：看到 `64/64` 时，真实负载未必均匀（完整数据见[有效路由与接收计数](deepep-received-vs-valid-routes.md)）。下文暂且假定已经排除了 padding 干扰，只看真实有效路由总数也相等的情形。

## 二、1,024 条路由，可以交给四位专家，也可以交给十六位

假设两张卡各挂着 16 个本地专家槽位，同一层各自收到了 `1,024` 条有效路由，但卡内分布完全不同：

```text
rank 0：[256, 256, 256, 256, 0, 0, ...]，4 位专家有工作
rank 1：[ 64,  64,  64,  64, ...   ]，16 位专家各 64 条
```

这里的数字是本 rank 从全 EP 组汇集而来的路由数，不受本 rank 原始 token 数约束。每位被选中的专家都会接到一块 `[M, H]` 的输入矩阵（`M` 是分给它的行数，`H` 是 hidden 维度）。

在普通 DeepSeek MoE 的同一层里，所有路由专家的矩阵维度一模一样，不会因为某句提示词“更难”就让 MLP 多算几遍。记专家中间层宽度为 `I`，忽略量化辅助操作，`gate`、`up`、`down` 的主矩阵乘计算量与 `M × H × I` 成正比。把卡内所有专家的 `M` 加起来，两张卡的理论主计算量分毫不差。

但算子执行看到的不是那个总数 `1,024`，而是完整的分组向量。Grouped GEMM 把多位专家的矩阵乘收进同一个分组算子，每组依然各自读各自专家的权重：一边是 4 组 `[256, H]`，另一边是 16 组 `[64, H]`，绝不能把 16 位不同专家的输入硬拼成一个大矩阵。在固定源码的 [NPU GroupedMatmul](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/moe/matmul.py#L24-L50) 里，代码直接把 `expert_tokens` 传给 `group_list`，[官方接口说明](https://ascend.github.io/docs/sources/pytorch/api_doc.html#torch_npu.npu_grouped_matmul)也明确将其定义为输入 M 轴的分组边界。

分组形态一变，硬件代价就变了：`M` 较大时，一份专家权重读进来能被更多行复用；`M` 很小时，读权重、切分组和吃尾块的固定成本被摊到寥寥几行上。上例一边只读 4 份专家权重，另一边要扫 16 份，实际访存集合和缓存压力早已不同。

当然，这绝不是说“4 个大组一定比 16 个小组快”。更多分组有时能喂出更高并行度，单组变大也可能触发不同的 tiling 和分核策略，而且 Grouped GEMM 也不会蠢到为每位专家各起一次独立 kernel。具体谁快谁慢，必须回到真实算子的调度与 profiling 上核对。反过来，如果两张卡连**每位专家的计数向量**都完全重合，就可以把本节的分组差异直接划掉，转去查通信、依赖或系统状态。

## 三、有效行数相同，设备处理的块数还能不同

矩阵乘在底层大多按固定块大小切分调度。为了直观演示为什么总行数决定不了实际工作块数，我们做一个纯教学设定：每位专家的 M 轴按 `64` 行分块，只要有非空尾块就占满一整块（这里的 `64` 仅用于演示机理，并非本文测得的 Ascend kernel 参数，也不代表任何特定后端的对齐值）。

按此规则，一位拿到 `m` 行的专家要吃掉 `ceil(m / 64)` 个 M 块。把卡内所有专家加总，三种总数同样是 `1,024` 的分布算出来的块容量大相径庭：

| 本地专家分布 | 有效路由总数 | 活跃专家 | 按 64 行块折算的行容量 |
| --- | ---: | ---: | ---: |
| 四位各 256，其余为零 | 1,024 | 4 | 1,024 |
| 十六位各 64 | 1,024 | 16 | 1,024 |
| 一位 1,009，其余十五位各 1 | 1,024 | 16 | 1,984 |

看第三行：`1,009` 行占 `16` 个块（折合 `1,024` 行容量），剩下的 `15` 个单行小组各占 1 块（再吃掉 `960` 行容量），合计 `1,984`，达到了 `1.9375` 倍块容量。有效工作一模一样，尾部留下的空转位置却暴涨了一倍。

需要把握好尺度：`1.9375` 倍块容量并不直接等于耗时变成 `1.9375` 倍，真实 kernel 会屏蔽无效元素、跳过部分访存，还受 N/K 方向切分、分核与量化流水影响。这个算例想戳破的是“总行数相等 = 执行形状相同”的错觉。同时也要把两种 padding 分开：前面图桶的 padding 发生在 TopK 和 dispatch 之前，影响的是有效行与交付条目；本节的尾块发生在单个专家的矩阵分组内部，把前者从热度表屏蔽掉，并不会替后者消除尾块开销。

不同后端还会有自己的对齐要求。比如固定源码的 [DeepEP normal dispatch 调用](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L638-L690)显式传入 `expert_alignment`（依是否启用对应 DeepGEMM 实现取 `128` 或 `1`），这是该分支的具体约定，不能直接套到 NPU `GroupedMatmul` 上。真实排障时，先保留每专家有效 `M`，再对照 dispatcher 交付计数、真实输入 shape 与 kernel 执行信息，确认某项 padding 真进来了再记账。

## 四、收得一样多，也不代表走了相同的通信路径

专家热度表记的是目的端收到了多少条路由，至于这些路由从哪张卡发来、走了哪条链路、发端何时才准备好，热度表一概不知。

同样收满 `1,024` 条路由，一张卡的输入可能大多来自同机邻近卡，另一张卡却主要跨节点而来；即便激活 dtype 和 hidden size 相同，链路带宽、拓扑跳数和拥塞状况完全两码事，发给 1 个 peer 还是分散给多个 peer 的收发组织方式也不一样。而且如果一条 token 在同一目标 rank 上同时命中多位专家，后端有机会复用传过去的激活并在目的端本地展开。固定源码的 normal 路径同时维护 `num_tokens_per_rank`、`num_tokens_per_rdma_rank`、`num_tokens_per_expert` 等不同维度，再加上元数据、量化 scale、对齐与打包，绝不能直接拿“专家路由数 × hidden 字节数”冒充实测网络流量。

这也直接关系到 EPLB 搬专家的得失：把一位热点专家挪到计数更少的卡上，虽然拉平了目的端计算，却同时改写了全网激活的流向，必须把计数改善和新通信路径绑在一起验收。不过，就算在 trace 里看到某张卡的通信条带特别长，也别急着怪网络慢——它很可能只是在傻等对端。

## 五、最长的通信区间，可能出现在先准备好的卡上

举一个极简的双卡例子就能把这件事看透：设两张卡这一层的有效计数、专家分组和 GEMM 耗时完全一致（都是 `3 ms`），但 rank 0 在第 `2 ms` 就备齐了 dispatch 输入，rank 1 拖到第 `5 ms` 才备齐。为了单独拆出等待效应，设两端就绪后传输耗时 `1 ms`、combine 再花 `1 ms`：

![相同专家计算时间，通信区间仍会因对端晚到而不同](../../assets/moe-equal-token-counts-unequal-latency/arrival-timeline.svg)

图里结果很反直觉：早早就绪的 rank 0，它的 dispatch 条带从第 `2 ms` 一直拉到第 `6 ms`，足足 `4 ms`；晚到的 rank 1 反倒只占了第 `5 ms` 到 `6 ms` 的 `1 ms`。随后两边各自跑 `3 ms` GEMM，全链在第 `10 ms` 结束（真实通信支持分块、提前发和计算重叠，此处用共同就绪模型方便手算）。

如果只把两张卡的 dispatch 时长从大到小排序，你一定会把矛头指向耗时 `4 ms` 的 rank 0。但真正拖慢整段链路的那 `3 ms`，其实出在 rank 1 的准备阶段。把 rank 1 提前到 `2 ms` 就绪，全链瞬间从 `10 ms` 缩到 `7 ms`；反过来盯着 rank 0 改“等待代码”，无论怎么改都不可能让还没算出来的数据提前飞过来。

线上真实的准备阶段里，塞着本卡的 Attention、路由、permute、量化乃至 Host 提交延迟；开启 Attention DP 后，各卡在进 MoE 之前扛的本地请求数与上下文长度天然各不相同。专家热度表根本看不见这些上游活儿，哪怕 MoE 内部已经严丝合缝地均摊了，上游慢卡照样会把整轮通信拖住。

因此看 profiling 一定要倒着追：从专家 GEMM 的起点往前找它在等哪份 dispatch，再追这份数据在发端何时就绪、之前被谁卡住了。通信条带里已经含进去的等待就留在原区间解释，算完整 forward 时按依赖链核算，千万别把各流时间重复累加。跨机比对开始时间前要先校准时钟，没校准就用单条 trace 里的事件依赖建立因果（计时区间闭合方法可参考[设备区间与时间线分析](npu-timeline-gaps-and-recoverable-speedup.md)）。

## 六、热度表和时间线怎样放在一起看

把计数和 profiling 拼到一张桌上，第一步是先把口径缩到**同一层、同一次 forward**，并带上当时的物理专家映射。动态 EPLB 一旦搬完家，同一个物理槽号已经换了主人，跨更新直接按槽号累加会把两位专家的负载揉成一团。

第二步是防住窗口聚合掩盖瞬时倾斜。设两轮路由合计分别是 `[1024, 0]` 和 `[0, 1024]`：把整个窗口加总得到 `[1024, 1024]`，窗口均衡度满分 `1`；拆回单轮，却每一轮都是单卡干活、逐轮均衡度仅约 `0.5`。固定版本 SGLang 里两处代码恰好采用了不同顺序：[均衡度报告入口](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_distribution.py#L828-L885)先算单次记录再存历史，而普通 [DeepSeek planner 的入口](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/eplb_algorithms/__init__.py#L18-L38)会沿记录维求和。自己画热度表时务必标明聚合次序。

拿齐同轮计数后，再按实际后端拆开路由/permute、dispatch、专家矩阵乘与激活、combine（融合 kernel 保持原范围，不硬拆；多流重叠按依赖算墙时）。遇到不同现象时，可以照着下表直接补抓对应信号：

| 看到的现象 | 同轮需要补看的信息 |
| --- | --- |
| rank 合计相同，专家 GEMM 时长不同 | 每专家 M、活跃组数、实际 shape、dtype、量化与算子路径 |
| GEMM 接近，dispatch/combine 区间不同 | peer 分布、各 rank 的到达时间、数据就绪依赖和链路活动 |
| 单轮接近，完整 forward 不同 | Attention、共享专家、Host 提交和其他阶段的执行与重叠 |
| 窗口合计接近，逐轮有尖峰 | 每步、每层的计数和最慢 rank，更新前后的映射与负载变化 |

只有把上面所有软件与负载条件全都对齐了，同形状 kernel 的耗时差依然稳稳复现，才轮到去查降频、温度、硬件报错、邻近进程争用或访存异常。硬件归因必须靠监控与隔离对照坐实，不能凭一句“这张卡老慢”就直接判设备故障。

## 七、这对 EPLB 优化意味着什么

并不是说路由计数没用。在同一模型、同一层和同一套算子路径下，它开销低、好聚合，抓出明显过热的专家和卡依然非常灵敏。

固定源码里的 [DeepSeek 副本分配](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/eplb_algorithms/deepseek.py#L57-L83)用 `逻辑负载 / 副本数` 估算单份负担，再用 [packing](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/eplb_algorithms/deepseek.py#L140-L150) 尽力把预计负载装平。它本质上是一套基于计数的代理模型，并没有把每次通信等待反馈回去。看到均衡度冲到 `1`，一定要多问一句：它拉平的那截计算，是不是眼下真正卡脖子的环节？

如果慢卡确实卡在专家 GEMM 上，且分流后慢端 GEMM 与整层耗时同步下降，继续打磨专家布局就师出有名；反之，如果计数已经差不多，差距全来自上游 Attention 或对端晚到，继续折腾搬专家不仅治不了根因，还会白交迁移和显存学费。

同样也别急着把 kernel 耗时直接塞回 planner 替代计数：计时区间常混着通信等待，分组形态、batch 与系统状态又随时在变。更稳的迭代路线，是先锁死模型、层、量化与算子，在有代表性的 `M` 分布上量出真实执行成本曲线，摸清计数代理在哪一段显著失准，再决定要不要引入分段成本或通信拓扑约束，最后全部落回整层 forward 与端到端服务指标验收。

文中的三组计数分布、窗口聚合与等待时间线已经整理成[可运行示例](../../examples/moe-equal-token-counts-unequal-latency/count_examples.py)，在博客仓库根目录或解压后的示例包根目录运行即可复算：

```bash
python examples/moe-equal-token-counts-unequal-latency/count_examples.py --output results
```

运行后会生成 [count_profiles.csv](../../assets/moe-equal-token-counts-unequal-latency/data/count_profiles.csv)、[dependency_timeline.csv](../../assets/moe-equal-token-counts-unequal-latency/data/dependency_timeline.csv) 和 [checks.json](../../assets/moe-equal-token-counts-unequal-latency/data/checks.json)；也可以直接[下载示例包](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/moe-equal-token-counts-unequal-latency/examples.zip)，固定源码与证据范围见 [evidence.json](../../assets/moe-equal-token-counts-unequal-latency/evidence.json)。

下次再撞上“收到一样多却更慢”，先抓下同一轮完整的逐专家计数向量，把 dispatch、GEMM 和 combine 的结束时刻齐齐摆在桌上：GEMM 本身拉长了就查逐专家 `M` 与执行形状，GEMM 起步晚了就顺着输入依赖往前追。先把慢端钉死在具体一步，再决定要不要动专家布局。

改动迁移路径或布局后，如何一步步验证权重数值与模型输出没有算偏，可接着看[权重搬完没报错，怎样证明模型还在算对的东西？](eplb-weight-migration-correctness.md)。

[返回 EPLB 专题](../distributed/eplb-study-guide.md)。

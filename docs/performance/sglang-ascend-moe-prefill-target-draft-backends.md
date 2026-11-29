# Prefill、主模型 Decode、草稿模型，MoE 后端怎么分别配？

给 DeepSeek-V4.1-Flash 改 MoE 后端时，启动脚本里有三项参数。我们试过只把 JSON 里的 `decode` 改成 `fused_op`。结果主模型捕完了图，草稿模型却在捕图时卡在权重形状检查上。参数只改了一处，受影响的有两个模型。

实操可以从两份配置开始。**先用 `alltoallv + low_latency` 跑稳基线，再在确认支持草稿分流的构建上测 `fused_op`。** 后一种配置跑通时，主模型读提示词用 `alltoallv`，生成时的验证用 `fused_op`，草稿生成仍用 `low_latency`。这里用单机八张 Ascend 950DT、TP8、Attention DP8、Prefill 和 Decode 共用服务的实测讲这两份配置。 [128K 启动配置](deepseek-v41-flash-128k-launch-config.md)

## 先跟着一条请求走，三个名字各指什么

用户发来一段提示词，主模型先做 **Prefill**，处理输入并为后续生成准备缓存。输入长时可以切成几个分块，命中的前缀也会省掉一部分计算。开始生成后，这套 DSpark 会让**草稿模型**先猜几个后续 token，再由**主模型**做验证，并提交可以确定的输出。接下来继续猜下一段、验下一段。

[![请求先由主模型处理输入，再由草稿模型提出候选、主模型核对，循环生成](../../assets/sglang-ascend-moe-prefill-target-draft-backends/01-request-path.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/01-request-path.svg)

*图 1　主模型的验证属于生成阶段。草稿模型也有自己的输入准备路径，图里只抽出一轮猜测和验证。*

这几个阶段都会经过各自模型里的 **MoE（混合专家）层**。每个专家是一小套前馈网络。单个 token 位置经过这一层时，路由器先挑出要执行的专家。比如选中的专家分布在第 2 张和第 5 张卡，同一行输入就要送到这两张卡，算好的结果再送回来合并。MoE 后端决定怎么组织这段跨卡派发、专家计算和结果合并。 [派发与合并的图解](sglang-deepep-dispatch-capacity-96-to-480.md)

## 三项配置各管哪一层

可以把配置分两层读。先选后端家族，再看这个家族内部有哪些执行模式。

| 启动项 | 生效范围 |
| --- | --- |
| `--moe-a2a-backend` | 主模型的后端家族，例如 `deepep` 或 `ascend_ops`。A2A 是 all-to-all，指这段 MoE 跨卡交换。 |
| `--speculative-moe-a2a-backend` | 草稿模型的后端家族。本文核对的版本在省略此项时有默认规则，DeepEP 和 AscendOps 会沿用主模型家族。 |
| `--moe-ascend-ops-config` | AscendOps 的阶段 JSON。用 `prefill` 选读入模式，用 `decode` 选生成模式。 |

在脚本里给主模型和草稿都选 `ascend_ops`，表示两边都用这套后端实现。下图中的阶段 JSON 也会供两边读取。 [阶段 JSON 的定义](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/exec_.py#L1085-L1092) · [草稿后端选择](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/spec.py#L209-L226) · [运行时读取](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L556-L584)

[![主模型 A2A 参数选家族，阶段 JSON 选前填和解码分支，speculative A2A 参数选草稿家族](../../assets/sglang-ascend-moe-prefill-target-draft-backends/02-argument-map.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/02-argument-map.svg)

*图 2　选中了 `ascend_ops` 家族以后，还要看它在这个模型、这个阶段解析出的实际模式。*

**阶段 JSON 的两个键区分 Prefill 和 Decode。** 主模型验证候选和草稿提出候选都发生在 Decode 阶段。两个模型从同一个 `decode` 值出发，实际执行还要看构建给草稿应用了什么兼容逻辑。 [阶段 JSON 的使用范围](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/exec_.py#L1085-L1092) · [草稿模型的阶段选择](https://github.com/sgl-project/sglang/pull/53715)

如果你当前跑的是 `--moe-a2a-backend deepep --deepep-mode auto`，这条路径另有自己的阶段选择。基线实现会在处理新输入的 Extend 上选 `normal`，其余走 `low_latency`。换成 `ascend_ops` 后，当前三条 MoE 路径要从阶段 JSON 和草稿运行分支核对。 [DeepEP auto 的选择逻辑](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L344-L362)

## 先跑通分段配置，再只切主模型 Decode

**配置 A 用来跑基线。** 在支持 AscendOps 的环境里，把下面三项并入现有的 `python3 -m sglang.launch_server`，逐项替换已有值。模式配置是单个 JSON 参数。对照时固定模型、并行、图档、缓存和请求条件。

```bash
    --moe-a2a-backend ascend_ops \
    --speculative-moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}'
```

`alltoallv` 按各目标 rank 的实际接收量，把 Prefill 的输入送到持有目标专家的卡。配置里的另一个选项 `allgather` 会先让组里的卡看到汇集后的输入，再取本地专家要处理的部分。这轮只比较 Decode，Prefill 一直用 `alltoallv`。 [AscendOps 的阶段分支](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L175-L205)

`low_latency` 在这个 AscendOps 实现里走 MC2 的派发、专家计算、再合并。切 `fused_op` 时，把派发、专家前馈计算和合并交给 MegaMoE 这条融合路径。它仍然要把数据送到专家、把结果收回来，省下了多少要看实际批量和输入整理的成本。 [MegaMoE 实测与时间线](deepseek-v41-flash-megamoe-decode.md)

[![分段路径先派发再专家计算再合并，融合路径由一个算子接管这三段](../../assets/sglang-ascend-moe-prefill-target-draft-backends/03-split-vs-fused.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/03-split-vs-fused.svg)

*图 3　图只表示执行路径的分段方式，方块宽度不代表耗时。*

**配置 B 用来测融合。** 相对 A，脚本中只改 JSON 的 `decode` 值。这个对照用的是同一套支持 `fused_op`、并能按专家形状分流草稿的构建。本文用来对照参数定义的上游提交 `2e4eebbc58` 会在解析配置时拒绝 `fused_op`。复制前先核对容器里的 SGLang 版本和对应实现。 [该基线的解析代码](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L127-L150)

```bash
    --moe-a2a-backend ascend_ops \
    --speculative-moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}'
```

下面是这套实测构建中三条路径的实际模式。对照 B 能只改变主模型 Decode，靠的是构建在加载草稿专家层时做的兼容处理。

| 配置 | 主模型 Prefill | 主模型 Decode 验证 | 草稿模型 Decode |
| --- | --- | --- | --- |
| A · 分段基线 | `alltoallv` | `low_latency` | `low_latency` |
| B · 融合候选 | `alltoallv` | `fused_op` | `low_latency` |

## 草稿和主模型的专家形状不同，后端怎样分开

在这次复现里，主模型一层有 **384 个路由专家，每个位置选 6 个**。草稿一层有 **128 个，每个位置选 3 个**。每个位置选几个专家，就是日志和代码里的 **Top‑K**。八卡均匀放置时，每张卡要存一部分专家的权重。主模型是 `384 ÷ 8 = 48` 个，草稿是 `128 ÷ 8 = 16` 个。两个模型都走 `fused_op` 时，这个 MegaMoE 实现按专家并行组登记通信缓冲。主模型先捕图后，草稿在同一组上调用算子，算子拿到实际 16 个本地专家的权重，却读到已有缓冲区记录的 48 个本地专家，`weight1` 的形状检查于是报 `EZ0024`。 [复现与报错记录](https://github.com/sgl-project/sglang/pull/53715)

[![主模型每卡四十八个专家，草稿每卡十六个；共享组的融合路径发生形状不匹配，草稿改走 MC2](../../assets/sglang-ascend-moe-prefill-target-draft-backends/04-draft-geometry.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/04-draft-geometry.svg)

*图 4　384/6 和 128/3 是这份模型的专家规模和 Top‑K。失败时算子报告的本地专家数是 48 对 16。*

实测过的修正是在**建草稿专家层之前**检查两边的专家数与 Top‑K。若不匹配，并且草稿某个阶段原本请求了 `fused_op`，草稿 Prefill 改走 `alltoallv`，草稿 Decode 改走 `low_latency`。草稿层用当场解析出的模式完成构造，退出这一小段构造作用域后恢复主模型配置。因此主模型的 Decode 仍能用融合，草稿在同一个服务里走 MC2。原本已经选了分段模式的阶段可以沿用。 [草稿阶段构造的改动](https://github.com/sgl-project/sglang/pull/53715/files)

这套改法在 PR #53715 的实机验证提交 `416399706cdc` 上，八个 rank 都完成了主模型和草稿捕图，之后还跑完了 C256 的 1,536 条正式 128K/1K 请求。启动日志里能找到 `DSpark draft uses AscendOps`，这一轮日志记录了草稿 `prefill=alltoallv`、`decode=low_latency`。这组用来验证配置和捕图都能走通。性能选择则要看有可用基线的主模型单变量对照。 [八卡验证记录](https://github.com/sgl-project/sglang/pull/53715)

## 只切主模型 Decode，满载和小批各是什么结果

先看高并发那组。C304 表示客户端并发 304，每轮 1,536 条，输入 131,072 token、输出 1,024，设备前缀命中约 99.90%。Prefill 固定 `alltoallv`，草稿固定 `low_latency`，只把主模型 Decode 从 `low_latency` 换成 `fused_op`。两边各跑两轮。吞吐按两轮合计输出除以合计时长，延迟按两个等请求数轮次的均值汇总。

| C304 八卡结果 | 主模型 `low_latency` | 主模型 `fused_op` |
| --- | ---: | ---: |
| 全程合并输出吞吐（tok/s） | 12,779.35 | **13,548.89** |
| 原生稳态合并输出吞吐（tok/s） | 14,938.64 | **15,242.24** |
| 全程平均 TTFT（ms，开始出 token 前的时间） | 4,963.85 | 5,123.62 |
| 全程平均 TPOT（ms/token，首 token 后平均单 token 用时） | 16.89 | **15.87** |
| 全程平均 E2E（ms，发出到完整响应） | 22,241.23 | **21,360.75** |
| 每轮完成 / 失败 | 1,536 / 0 | 1,536 / 0 |
| 草稿数 / 验证宽度 | 4 / 5 | 4 / 5 |
| 正式平均接受长度 AL（输出 token/次验证，近似） | 4.042 / 4.106 | 4.004 / 3.971 |
| 正式严格草稿接受率 | 未采到 | 未采到 |

全程吞吐 **+6.02%**，原生稳态 **+2.03%**。开始生成后的每 token 更快，平均首 token 反而多等约 160 ms。独立的 304 条诊断里，`low_latency` 实际接受 233,673 / 312,300 个草稿，78,075 次验证，严格接受率为 74.82%。`fused_op` 接受 234,390 / 309,544 个，77,386 次验证，严格接受率为 75.72%。这两组诊断用实际接受数除以实际提议数，正式压测只报告逐轮的近似 AL。 [逐轮结果与设备时间线](deepseek-v41-flash-megamoe-decode.md)

[![同负载只切主模型 Decode，从每秒 12779.35 提到 13548.89，全程吞吐增 6.02%，平均首 token 延迟从 4963.85 增到 5123.62 毫秒](../../assets/sglang-ascend-moe-prefill-target-draft-backends/05-c304-results.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/05-c304-results.svg)

*图 5　同一个改动对吞吐和首 token 等待时间的影响方向不同，选配置时把两项一起看。*

再看每卡只跑一条请求的 C8。对照按反序启动重测，每个后端各跑两批。分段配置 A 的平均 TPOT 是 **5.55、5.85 ms/token**，融合配置 B 是 **6.26、6.01 ms/token**。C304 的主模型满批每 rank 约 `38 × 5 = 190` 行，C8 只有 `1 × 5 = 5` 行。输入少时，融合路径仍有输入整理的成本。这一轮 C8 的结果更适合用来提醒自己测目标批量，再决定是否让日常低并发也走融合。 [低并发反序复测](deepseek-v41-flash-megamoe-decode.md)

[![C8 反序复测每卡一条时，分段两批 TPOT 为 5.55 与 5.85，融合为 6.26 与 6.01，单位毫秒每 token](../../assets/sglang-ascend-moe-prefill-target-draft-backends/06-c8-results.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/06-c8-results.svg)

*图 6　每个点是一批请求的平均 TPOT。C8 和上图的满载测试使用各自的负载，适合对照调优方向。*

## 换配置之后，怎样确认三条路都跑到了

把 `SERVER_LOG` 换成服务容器里的实际日志路径。先比对启动参数和草稿实际模式，再确认两套图都捕完了。参数打印能确认传入的 JSON，`DSpark draft uses AscendOps` 一类日志才能说明草稿构造时选到了哪条路。日志名称随构建变化，缺少角色信息时可用对应构建的代码或设备 trace 核对。

```bash
SERVER_LOG=./server.log
rg -n -i -C 2 'moe_a2a_backend|speculative_moe_a2a_backend|moe_ascend_ops_config|DSpark draft uses AscendOps|MegaMoe|EZ0024|capture|Prefill batch|Decode batch' "$SERVER_LOG"
```

1. **把报错定位到阶段。** 参数解析就拒绝 `fused_op` 时，检查本地构建支持的枚举。草稿捕图时报 `weight1` 形状错时，查报错 rank 的草稿专家数、Top‑K 和实际后端。
2. **先确认两套图，再跑真实最长输入。** 核对主模型最大验证档、草稿最大档和输入行数。用与业务相同的输入长度和缓存条件走 Prefill，再确认实际长请求能跑到完整输出。 [派发容量的算法](sglang-deepep-dispatch-capacity-96-to-480.md)
3. **只换主模型 Decode，再对比性能和输出。** 固定另两条路径、图档、缓存、请求数据、并发和投机配置。以目标并发测吞吐，以典型低并发测延迟，分开记录全程、稳态、TTFT、TPOT 和失败数。出字速度之外，也用业务样本核对输出。已有的 64 道数学小样本里，分段答对 46 道、融合答对 44 道；24 道长文检索两边全通过。这些数据给出了该次输出变化的范围，实际上线还要用自己的精度集。 [精度探针与复测](deepseek-v41-flash-megamoe-decode.md)

第一次在 AscendOps 上调这组参数，可以先用 A 确认长请求和低并发延迟。业务经常跑到稳定大批时，再用 B 做单变量对照。是否留下融合，看实际负载的吞吐增量能否覆盖首 token 等待和输出差异带来的代价。

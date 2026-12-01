# SGLang Ascend MoE 后端配置指南：Prefill（alltoallv）、主模型 Decode（MegaMoE）与草稿模型（low_latency）怎么分开配？

给 DeepSeek-V4.1-Flash 切换 MoE 后端时，启动脚本里一共涉及三项参数。我们最初试过只把配置 JSON 里的 `decode` 从分段模式改成融合模式 `fused_op`，结果主模型顺利捕完了图，草稿模型却在捕图阶段直接卡在权重形状检查上报错。表面上看只改了一个字段，背后其实同时牵动了主模型和草稿两个模型。

实际落地可以从两份配置起步。**先用 `alltoallv + low_latency` 跑稳分段基线，再在确认支持草稿自动分流的构建上试跑 `fused_op`。** 第二份配置跑通时，主模型读提示词走 `alltoallv`，主模型生成验证走 `fused_op`，而草稿模型生成依然走 `low_latency`。下文所有实测都基于单机八张 Ascend 950DT、TP8 加 Attention DP8、Prefill 与 Decode 共置的 [128K 启动配置](deepseek-v41-flash-128k-launch-config.md)。

## 先跟着一条请求走，三个名字各指什么

用户发来一段提示词，主模型先执行 **Prefill**，一次性读完输入并建好后续生成需要的缓存（输入很长时会切成几块算，命中已有前缀的部分会省掉重算）。进入生成阶段后，开启 **DSpark** 投机解码的服务会按循环推进，先由轻量的**草稿模型**往后猜几个候选 token，再交给**主模型**一次并行核对，把猜对的前缀提交给用户，然后继续下一轮猜测和验证。

[![请求先由主模型处理输入，再由草稿模型提出候选、主模型核对，循环生成](../../assets/sglang-ascend-moe-prefill-target-draft-backends/01-request-path.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/01-request-path.svg)

*图 1　主模型的验证属于生成阶段。草稿模型也有自己的输入准备路径，图里只抽出一轮猜测和验证。*

无论是主模型做 Prefill、主模型做 Decode 验证，还是草稿模型猜候选，数据都要经过各自模型里的 **MoE（混合专家）层**。每个专家都是一小套独立的前馈网络，八张卡各存一部分专家权重。单个 token 位置走到这一层时，路由器先挑出它要去的几位专家；如果选中的专家正好落在第 2 张和第 5 张卡上，这一行数据就要通过跨卡通信发给这两张卡，算完后再传回原卡合并（具体跨卡搬运过程见 [派发与合并的图解](sglang-deepep-dispatch-capacity-96-to-480.md)）。所谓 **MoE 后端**，决定的就是这套“派发 → 专家计算 → 合并”在芯片和卡间怎么组织执行。

## 三项配置各管哪一层

启动脚本里的三项 MoE 参数其实分成两层，第一层选**后端家族**，第二层选家族内部的**阶段执行模式**。

| 启动项 | 生效范围 |
| --- | --- |
| `--moe-a2a-backend` | 主模型的后端家族，例如 `deepep` 或 `ascend_ops`。A2A 是 all-to-all 的缩写，指 MoE 这段多卡互发交换。 |
| `--speculative-moe-a2a-backend` | 草稿模型的后端家族。在本文核对的版本里，省略此项时 DeepEP 和 AscendOps 会按默认规则沿用主模型家族。 |
| `--moe-ascend-ops-config` | AscendOps 专用的阶段 JSON，用 `prefill` 指定读入阶段模式，用 `decode` 指定生成阶段模式。 |

当脚本里同时给主模型和草稿都选了 `ascend_ops`，就意味着两个模型都进入这套后端实现，并在启动与运行时共同读取同一份阶段 JSON，相关解析逻辑可对照基线 `2e4eebbc58` 中的 [阶段 JSON 定义](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/exec_.py#L1085-L1092)、[草稿后端选择](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/spec.py#L209-L226) 和 [运行时读取入口](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L556-L584)。

[![主模型 A2A 参数选家族，阶段 JSON 选前填和解码分支，speculative A2A 参数选草稿家族](../../assets/sglang-ascend-moe-prefill-target-draft-backends/02-argument-map.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/02-argument-map.svg)

*图 2　选中了 `ascend_ops` 家族以后，还要看它在这个模型、这个阶段解析出的实际模式。*

理解后面报错的关键就在这里，**阶段 JSON 里的两个键只按 Prefill 和 Decode 区分，并不按主模型和草稿区分**（见 [`exec_.py` 的阶段 JSON 使用范围](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/exec_.py#L1085-L1092)）。主模型验证候选和草稿提出候选都属于 Decode 阶段，因此两个模型最初拿到的是同一个 `decode` 值，最终各自落到哪条路，还要看构建里是否像 [PR #53715](https://github.com/sgl-project/sglang/pull/53715) 那样给草稿加了兼容分流。

如果你目前还在用 `--moe-a2a-backend deepep --deepep-mode auto`，它走的是另一套独立逻辑，基线 [`utils.py` 中的 DeepEP auto 分支](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L344-L362) 会在处理新输入的 Extend 阶段选 `normal`，其余阶段走 `low_latency`。一旦切到 `ascend_ops`，三条 MoE 路径就必须回过头对照阶段 JSON 和草稿构造分支来核对。

## 先跑通分段配置，再只切主模型 Decode

**配置 A 是分段基线。** 在支持 AscendOps 的容器环境里，把下面三项并入已有的 `python3 -m sglang.launch_server` 启动命令（已有同名项直接替换，注意 `--moe-ascend-ops-config` 整体是一个 JSON 字符串参数），同时锁死模型、并行拓扑、图档、缓存与压测条件。

```bash
    --moe-a2a-backend ascend_ops \
    --speculative-moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}'
```

按 [`ascend_ops.py` 的阶段分支](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L175-L205)，Prefill 阶段的 `alltoallv` 会按每张目标卡实际要收多少行精准发送；它的同级选项 `allgather` 则是先把全组输入广播汇集，再由各卡挑出本地专家要算的那部分。本轮实验只对比 Decode，因此 Prefill 始终固定为 `alltoallv`。

Decode 阶段的 `low_latency` 在这套 AscendOps 实现里走分段 MC2，依次执行派发、专家计算和合并三段；而换成 `fused_op` 后，这三段会交给 MegaMoE 融合算子接管。融合算子依然要把数据送到专家、再把结果收回来，真正能省下多少时间，取决于实际批量大小以及算子前的输入整理成本（详细机制与逐层时间线见 [MegaMoE 实测与时间线](deepseek-v41-flash-megamoe-decode.md)）。

[![分段路径先派发再专家计算再合并，融合路径由一个算子接管这三段](../../assets/sglang-ascend-moe-prefill-target-draft-backends/03-split-vs-fused.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/03-split-vs-fused.svg)

*图 3　图只表示执行路径的分段方式，方块宽度不代表耗时。*

**配置 B 用来测融合。** 相比配置 A，脚本里只改了 JSON 中的 `decode` 字段。动手复制前务必先查清容器里的代码版本，因为本文参考参数定义的上游基线 `2e4eebbc58` 在 [`utils.py` 解析配置](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L127-L150) 时还不认识 `fused_op` 会直接报错；下面这组对照跑在同一套支持 `fused_op` 且支持草稿分流的构建上。

```bash
    --moe-a2a-backend ascend_ops \
    --speculative-moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}'
```

下面列出这套实测构建里三条路径最终生效的模式。配置 B 之所以能只改变主模型 Decode、不连带改坏草稿，靠的就是构建在加载草稿专家层时做的兼容分流。

| 配置 | 主模型 Prefill | 主模型 Decode 验证 | 草稿模型 Decode |
| --- | --- | --- | --- |
| A · 分段基线 | `alltoallv` | `low_latency` | `low_latency` |
| B · 融合候选 | `alltoallv` | `fused_op` | `low_latency` |

## 草稿和主模型的专家形状不同，后端怎样分开

为什么主模型和草稿不能一起跑 `fused_op`？看一眼两边的专家规模就明白了。在这份模型里，主模型每一层有 **384 个路由专家，每个 token 位置选 6 个**；草稿模型每一层只有 **128 个路由专家，每个位置选 3 个**（每个位置挑几个专家，就是日志和代码里的 **Top‑K**）。

八张卡均匀分摊权重时，主模型每卡本地存 `384 ÷ 8 = 48` 个专家，草稿每卡只存 `128 ÷ 8 = 16` 个专家。当两个模型都被配成 `fused_op` 时，这套 MegaMoE 实现会按专家并行组登记一块共享通信缓冲区。主模型先完成捕图，把缓冲区按“每卡 48 个本地专家”登记了下来；轮到草稿模型在同一组上调用融合算子捕图时，算子拿到的实际权重是 16 个本地专家，却从已有缓冲区里读出了 48 个本地专家，于是 `weight1` 形状检查立刻报出 `EZ0024`（完整复现与报错记录见 [PR #53715](https://github.com/sgl-project/sglang/pull/53715)）。

[![主模型每卡四十八个专家，草稿每卡十六个；共享组的融合路径发生形状不匹配，草稿改走 MC2](../../assets/sglang-ascend-moe-prefill-target-draft-backends/04-draft-geometry.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/04-draft-geometry.svg)

*图 4　384/6 和 128/3 是这份模型的专家规模和 Top‑K。失败时算子报告的本地专家数是 48 对 16。*

[PR #53715 的草稿阶段构造改动](https://github.com/sgl-project/sglang/pull/53715/files) 给出了一套干净的分流办法，在**构造草稿专家层之前**，先比对主模型与草稿的专家总数和 Top‑K。只要两边不相等、且草稿某个阶段原本请求了 `fused_op`，就把草稿的 Prefill 切回 `alltoallv`、把草稿的 Decode 切回 `low_latency`（原本已经选了分段模式的阶段保持不变）。草稿专家层用当场解析出的分段模式完成构造，一退出这一小段构造作用域，立刻恢复主模型的原始配置。这样在同一个服务里，主模型 Decode 继续用 MegaMoE 融合，草稿则稳妥地走 MC2 分段。

在 [PR #53715 的八卡实机验证记录](https://github.com/sgl-project/sglang/pull/53715)（提交 `416399706cdc`）里，八个 rank 全部顺利完成了主模型和草稿捕图，随后跑完了 C256 下 1,536 条正式 128K/1K 请求；启动日志里打印出 `DSpark draft uses AscendOps`，明确记下了草稿 `prefill=alltoallv`、`decode=low_latency`。这一组用来证实配置和捕图都能跑通，至于性能上选分段还是融合，要看下面锁死其他变量后的单变量对照。

## 只切主模型 Decode，满载和小批各是什么结果

先看高并发满载组。C304 表示客户端并发 304，每轮发送 1,536 条 131,072 输入 / 1,024 输出的请求，设备侧前缀命中约 99.90%。实验把 Prefill 锁在 `alltoallv`、把草稿锁在 `low_latency`，只把主模型 Decode 从 `low_latency` 切换成 `fused_op`，两边各跑两轮。吞吐按两轮总输出 token 除以两轮总耗时合并计算，延迟则取两个等请求数轮次的均值。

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

切到融合后，全程输出吞吐提升了 **+6.02%**，原生稳态提升了 **+2.03%**；首字之后的生成速度（TPOT）和整条请求总耗时（E2E）都变短了，但平均首字等待（TTFT）反而多了约 160 ms。另外在独立的 304 条诊断波次里，`low_latency` 实际接受 233,673 / 312,300 个草稿（78,075 次验证，严格接受率 74.82%），`fused_op` 接受 234,390 / 309,544 个草稿（77,386 次验证，严格接受率 75.72%）；这两组严格接受率按实际接受数除以实际提议数计算，正式压测则只报告逐轮近似 AL（更多逐轮细节与设备时间线见 [MegaMoE 逐轮结果与时间线](deepseek-v41-flash-megamoe-decode.md)）。

[![同负载只切主模型 Decode，从每秒 12779.35 提到 13548.89，全程吞吐增 6.02%，平均首 token 延迟从 4963.85 增到 5123.62 毫秒](../../assets/sglang-ascend-moe-prefill-target-draft-backends/05-c304-results.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/05-c304-results.svg)

*图 5　同一个改动对吞吐和首 token 等待时间的影响方向不同，选配置时把两项一起看。*

再把并发压到每张卡只跑 1 条请求（C8），按反序启动做干净复测，每个后端各跑两批（细节见 [MegaMoE 低并发反序复测](deepseek-v41-flash-megamoe-decode.md)）。分段配置 A 的平均 TPOT 是 **5.55 和 5.85 ms/token**，融合配置 B 则是 **6.26 和 6.01 ms/token**，两批全都略慢。原因很直白，C304 满批时单卡主模型一轮要算约 `38 × 5 = 190` 行，融合省出的计算通信时间足够盖过算子前的输入整理成本；而 C8 时每卡只有 `1 × 5 = 5` 行，活太少盖不住这笔整理开销。因此不能只看高并发结论就默认全场景切融合，日常低并发业务一定要按真实目标批量实测。

[![C8 反序复测每卡一条时，分段两批 TPOT 为 5.55 与 5.85，融合为 6.26 与 6.01，单位毫秒每 token](../../assets/sglang-ascend-moe-prefill-target-draft-backends/06-c8-results.svg)](../../assets/sglang-ascend-moe-prefill-target-draft-backends/06-c8-results.svg)

*图 6　每个点是一批请求的平均 TPOT。C8 和上图的满载测试使用各自的负载，适合对照调优方向。*

## 换配置之后，怎样确认三条路都跑到了

改完启动参数重启服务后，别凭感觉猜它有没有生效。把下面命令里的 `SERVER_LOG` 换成容器里的实际日志路径，先比对启动参数和草稿实际选到的模式，再确认主模型和草稿两套图都捕完了。打印出的启动参数只能说明 JSON 传进去了，真正能证明草稿走了哪条路的，是 `DSpark draft uses AscendOps` 这类构造日志（日志关键词随构建可能调整，若缺少角色字段，直接核对对应构建源码或抓一份设备 trace）。

```bash
SERVER_LOG=./server.log
rg -n -i -C 2 'moe_a2a_backend|speculative_moe_a2a_backend|moe_ascend_ops_config|DSpark draft uses AscendOps|MegaMoe|EZ0024|capture|Prefill batch|Decode batch' "$SERVER_LOG"
```

拿到日志后，按下面三步收口验证。

1. **先把报错定到具体阶段。** 如果参数解析阶段就拒绝 `fused_op`，先核对本地构建是否包含对应枚举；如果主模型过关、草稿捕图时报 `weight1` 形状错误（`EZ0024`），直接核对报错 rank 上草稿的专家数、Top‑K 以及草稿实际生效的后端。
2. **确认两套图都捕完，再跑真实最长输入。** 对照 [派发容量的算法](sglang-deepep-dispatch-capacity-96-to-480.md) 核对主模型最大验证档、草稿最大档与单卡输入行数，再用和线上相同的输入长度与缓存条件走完 Prefill，确认长请求能完整吐出全部输出。
3. **只切换主模型 Decode，同时对比性能与输出。** 锁死另两条路径、图档、缓存、请求数据、并发与投机配置，用目标高并发测吞吐、用典型低并发测延迟，分开记下全程、稳态、TTFT、TPOT 和失败数。速度之外还要用业务样本核对输出变化；在 [MegaMoE 精度探针与复测](deepseek-v41-flash-megamoe-decode.md) 的 64 道数学小样本里，分段答对 46 道、融合答对 44 道，24 道长文检索两边全通过。这批小样本只提示输出存在个别差异，实际上线前仍要跑过你自己的精度测试集。

第一次在 AscendOps 上配这组参数，建议先用分段配置 A 验证长请求和低并发延迟；如果线上经常跑在稳定大批量上，再切到配置 B 做单变量对照，看实测吞吐增益能否抵消首字等待略增和输出复核的代价。

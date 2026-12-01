# SGLang 动态 EPLB 使用与调参指南：准入条件、I/W 参数与多场景配置

在 Ascend 上部署 DeepSeek MoE，先看两件事：最忙的 EP rank 有没有拖慢整步前向，本次布局带来的节省能不能覆盖统计、规划和搬权重的开销。动态 EPLB（专家并行负载均衡）会用近期路由记录调整专家的物理槽位。如果负载本来就很均匀，或热点在新布局生效前已经换了，频繁检查反而容易拉高尾延迟。

本文的固定间隔配置以 SGLang 已合入的 [#47574](https://github.com/sgl-project/sglang/pull/47574) 和 [#49701](https://github.com/sgl-project/sglang/pull/49701) 为基础，并核对了 2026-12-01 查询到的 [SGLang 主线](https://github.com/sgl-project/sglang/tree/cb4d34b2929d007d6921e073d1e90414ed0b8c12) 和 [Ascend/sglang main](https://github.com/Ascend/sglang/tree/fdb172c40842712a5f235b9f0d18f332cf2737b6) 的 NPU 路径。部署时以实际镜像内的代码为准。间隔自调、异步搬运和 NPU LPLB 的分支能力见第四节。

<div id="5-eplb" class="section-alias" aria-hidden="true"></div>

## 一、先确认 NPU 能搬，再判断值不值得搬

固定拓扑下，NPU 同步搬运要求 **`PP=1`，且 `TP=EP=EPLB 通信组大小=WORLD`**。启动参数检查里的 `EP>1` 只是其中一层门槛。NPU 更新器拿到变化的层后，还会校验拓扑和权重存储。所以能起服、甚至能连续前向，都不足以证明第一次布局变更能成功。模型和 MoE 后端还要能提供可搬运的专家权重。用实际量化权重触发一次更新，并验证图回放与输出。 [NPU 搬运实现](https://github.com/Ascend/sglang/blob/fdb172c40842712a5f235b9f0d18f332cf2737b6/python/sglang/srt/hardware_backend/npu/eplb.py#L64-L125)

```mermaid
flowchart TD
    A["统计有效 Top-K 路由"] --> B["按近期计数规划新布局"]
    B --> C["搬运发生变化的专家权重"]
    C --> D["更新路由映射<br/>下一步前向使用新布局"]
```

图 1　同步 EPLB 在前向之间检查并更新布局。对于 #49701 支持的 NZ 存储，NPU 按经过校验的物理字节视图搬运，写回原有存储，保留图回放使用的权重地址。

- **看关键路径。** 将最忙 rank 的 routed token 数、MoE 计算和通信时间与整步耗时对齐。只有排到关键路径上的偏斜才会拖慢端到端。MoE 占比可以帮助估计上限，`20%` 没有通用准入含义。
- **先算槽位。** 每层 `R` 个额外槽位是整个 EP 组的额度。均分布局要求 `(逻辑专家数 + R) % EP = 0`。例如每层 256 个逻辑专家、EP16，`R=0` 或 `R=16` 可均分，`R=8` 不行。零冗余也能重排专家，适合多个热专家集中在一张卡时。若单个专家的负载就超过均摊水平，才需要考虑拆到副本上。 [物理槽位计算](https://github.com/sgl-project/sglang/blob/6c29aa5954a0dab3c2f8a23835fabda5d759947d/python/sglang/srt/eplb/expert_location.py#L79-L88)
- **比较热点持续时间。** 如果代表性流量下的热点位置长期稳定，可以离线生成布局，用 `--init-expert-location` 加载，并在支持的 A2A 路径上用 `static` 选副本。热点会漂移时，再测动态方案是否来得及生效和回本。

<div id="4" class="section-alias" aria-hidden="true"></div>

## 二、I 控制检查频率，W 控制布局用多少历史

| 参数 | 在 NPU 固定间隔路径中的作用 |
| --- | --- |
| `--enable-eplb` | 启用动态更新。未显式配置 recorder 时会解析为 `stat`。 |
| `--eplb-rebalance-num-iterations` | 检查间隔 `I`，默认 `1000`。按 target ModelRunner 完成前向后推进 manager 的次数计。 |
| `--expert-distribution-recorder-buffer-size` | 路由计数环形缓冲容量 `W`。用正数窗口时，固定路径要求 `I ≥ W`。省略 `W` 会用 `I` 填入。 |
| `--eplb-rebalance-layers-per-chunk` | 每批更新的层数。未设置时整组更新。分批把更新散到几次前向之间，整轮布局生效需要跨多个前向。 |
| `--ep-dispatch-algorithm` | 一次路由在已有物理副本中怎么选。启用 EPLB 或非默认初始布局且未手动指定时，有 A2A 后端通常解析为 `static`，`--moe-a2a-backend none` 解析为 `dynamic`。 |

检查频率以实际 target 前向为准。一次 Prefill 前向可能只处理某个请求的一个 chunk。开 DSpark 时，一次 target verify 可以验证多个位置。固定 manager 的生成器也会先等待 `I` 次推进，再进入检查。下面用检查前的 4,000 条记录说明窗口区别，实际运行用日志量相邻检查的时间。

```mermaid
flowchart TD
    A["检查点<br/>已有 4,000 条记录"]
    A --> B["W = 1000<br/>最近千条"]
    A --> C["W = 4000<br/>四千条全留"]
```

图 2　只写 `I=4000` 时走右边。显式设 `W=1000` 时，旧记录写入后会被覆盖，前面的前向仍会采集。对 NPU DeepEP，`stat` 使用屏蔽 padding 的 Top-K 路由计数。#49701 还补上了 NPU Draft 图预热和捕获的统计隔离。 [参数解析](https://github.com/Ascend/sglang/blob/fdb172c40842712a5f235b9f0d18f332cf2737b6/python/sglang/srt/arg_groups/parallel_hook.py#L877-L950) · [Draft 图捕获](https://github.com/sgl-project/sglang/pull/49701)

还有一组容易和 `W` 混淆的开关：

- `--expert-balancedness-report-mode` 默认为 `off`。在本文核查的版本中，可用 `server_log`、`prometheus` 或 `both` 打开评分路径。它会在前向里增加计数归约。只想保留动态规划需要的计数时，可以保持 `off`。
- `--eplb-min-rebalancing-utilization-threshold` 默认 `1.0`，跳过门槛不起作用。要试 `0.90`，还要开启上述评分路径。代码逐层用「各 rank 平均路由数 ÷ 最忙 rank 路由数」估计均衡度，再平均。跳过条件使用**本轮已有的最近最多 1,000 条评分的均值**，严格大于阈值才跳过。这条历史与规划用的 `W` 分开。检查时已经做了计数导出和归约，门槛省掉的是后续布局求解和迁移。 [评分与导出](https://github.com/Ascend/sglang/blob/fdb172c40842712a5f235b9f0d18f332cf2737b6/python/sglang/srt/eplb/expert_distribution.py#L999-L1095) · [跳过条件](https://github.com/Ascend/sglang/blob/fdb172c40842712a5f235b9f0d18f332cf2737b6/python/sglang/srt/eplb/eplb_manager.py#L412-L424)

<div id="_1" class="section-alias" aria-hidden="true"></div>

## 三、PD 分离怎么选固定间隔

下面两份启动参数来自 DeepSeek-V4-Flash W8A8、Ascend 910C、P 和 D 各 16 个逻辑设备（TP16 / EP16 / attention DP16）的配置。先确认模型、量化和 EP 拓扑相符，再把片段追加到对应节点的现有启动命令。换了拓扑时先重新计算 `R`。模板保持默认评分门槛，方便先测统计和迁移本身的成本。 [同配置配对实验](../performance/dynamic-eplb-decode-benefit-measurement.md)

**Prefill 节点**可以从 `I50 / W50` 开始测。假设实测一次前向约 80 ms，50 步约为 4 秒，另计统计导出、求解和搬运时间。改 Prefill chunk 或批量后，重新量墙钟间隔。

```bash
--enable-eplb \
--ep-num-redundant-experts 16 \
--expert-distribution-recorder-mode stat \
--eplb-rebalance-num-iterations 50 \
--expert-distribution-recorder-buffer-size 50
```

**Decode 节点**可把 `I4000 / W1000` 作为上述实验的复现起点。假设一次 target 前向 35 ms，两个检查点之间的普通前向约 140 秒，保留的 1,000 条记录约覆盖最后 35 秒。压测必须足够长，覆盖真实布局更新和更新后的稳态。判断能否缩短 `I` 时，同时看输出吞吐、每 token 间隔（ITL）和尾部 TPOT。

```bash
--enable-eplb \
--ep-num-redundant-experts 16 \
--expert-distribution-recorder-mode stat \
--eplb-rebalance-num-iterations 4000 \
--expert-distribution-recorder-buffer-size 1000
```

相比同时改 `I`、`W` 和冗余数，先固定 `W` 比两档 `I` 更容易看出收益来自哪里。布局一直赶不上热点，再固定 `I` 比两档 `W`。 [P 与 D 的参数设计](../performance/eplb-prefill-decode-parameter-design.md)

<div id="_2" class="section-alias" aria-hidden="true"></div>

## 四、三项仍在评审的 NPU 能力

截至 2026-12-01，下列三项 PR 均未合入 `sgl-project/sglang`。表里的约束对应各 PR 核查到的版本。已有 `lp` 参数的镜像也要确认 NPU 路由和求解器是否真正接通。

| 能力 | 参数与适用条件 |
| --- | --- |
| 间隔推荐与自调 [#53290](https://github.com/sgl-project/sglang/pull/53290) | `--eplb-interval-policy recommend` 或 `auto`。提交 `663050a65` 要求单节点、非弹性、`TP=EP=WORLD`、`PP=1`、`dp_size=1`、`stat`、`static`、受支持的 A2A 和布局算法。使用整模型更新和默认阈值 `1.0`，运行期不切换 PD 角色。条件不满足时可能回到固定路径，若此时 I 小于 W 会报错。 |
| 后台逐层搬运 [#50784](https://github.com/sgl-project/sglang/pull/50784) | `--eplb-async-rebalance --weight-cache-mode off --eplb-rebalance-layers-per-chunk 1`，配合 `--enable-eplb`。提交 `a4241d4a4` 要求固定 `TP=EP=WORLD`、`PP=1`。后台用独立 HCCL 组把权重搬进暂存区，前向继续用旧布局。全 rank 就绪后仍要在前向侧原位写回并更新路由。 |
| 批内副本分流 [#50517](https://github.com/sgl-project/sglang/pull/50517) | `--ep-dispatch-algorithm lp`。提交 `d396cac23` 的 NPU 路径要求 `ascend_ops`、`TP=EP`、`PP=CP=DCP=1`、固定专家槽位容量和受支持的模型。它按本批路由需求算各副本分流概率，保留逻辑 Top-K 与路由权重。PR 中已完成的长 Decode 配对出现回退，需单独核算每批求解成本。 |

**间隔自调的试用方法。** 已检出 #53290 对应版本且符合表中条件时，可以在固定配置基础上追加 `--eplb-interval-policy recommend`。保持阈值默认，移除分层更新参数，显式设 `--ep-dispatch-algorithm static`。在受支持的控制器路径上，`IntervalWindow` 允许 I 小于 W。`recommend` 保持实际检查间隔、运行影子规划，仍有观测开销。通过 `/server_info` 查看 `internal_states[].eplb_interval`，确认控制器存在，再读 `recommended_interval`、`reason` 和 `shadow_plan_deadlines_missed`。

管理员可向 `/set_internal_state` 单独提交 `{"eplb_interval":{"policy":"auto"}}`。需要锁回固定间隔时提交 `{"eplb_interval":{"policy":"fixed","interval":128}}`。返回 `updated=true` 表示命令已受理。用 `policy`、`effective_interval`、`applied_at_step` 确认应用到哪次前向。控制周期以 target forward 推进，持续有前向时每 `min(W, 32)` 步到达一个控制点。从 `fixed` 启动或启动时已回退到 `fixed` 的进程没有该控制器。 [配置约束](https://github.com/sgl-project/sglang/blob/663050a651e8b03da509c6355747b79c671760f2/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py) · [热切实现与实测](../performance/ascend-dynamic-eplb-interval-tuning-design.md)

**怎样解读收益数字。** 八卡 Ascend 950DT 混部的 DeepSeek-V4.1-Flash 测试中，并发 32、384 条请求，`I64 → I128` 时累计检查墙钟时间从 75.0 s 降到 35.8 s，整机输出吞吐从 569.6 升到 661.7 tok/s。切回 `I64` 后，吞吐回到 547.1 tok/s。另一组八卡 P 加八卡 D 的分离测试在并发 8 下比较固定 `D64` 与 `auto` 保留 `D128`，中位输出吞吐由 217.65 升到 281.66 tok/s（+29.4%），中位批 P95 E2E 同时升了 4.9%。这两组比较都开着 EPLB，回答的是间隔选得是否合适。 [实验条件与结果](../performance/ascend-dynamic-eplb-interval-tuning-design.md)

<div id="5" class="section-alias" aria-hidden="true"></div>

## 五、用四步验收 EPLB 的实际收益

```mermaid
flowchart TD
    A["固定负载，测 EPLB OFF 基线"] --> B["单测路由统计开销"]
    B --> C["迁移后验输出与图回放"]
    C --> D["比较迁移窗口与稳态"]
```

图 3　从基线到实际布局更新。单测统计时保持动态更新关闭。用 `recommend` 观察时，现有固定频率的实际检查仍会执行。

1. 固定模型、输入输出长度、缓存命中、并发、实际 KV 容量和请求数，对齐测试窗口。记录 TTFT、TPOT、E2E、输出吞吐和失败数。开启投机解码时也对齐 draft 配置，记录接受长度。
2. 用路由分布和最慢 rank 的耗时核对偏斜。按实际权重和量化字段算额外槽位，再核对可用 KV Cache 容量。同步路径在非弹性、`PP=1` 且 TP 覆盖 WORLD 时复用已有 TP 设备通信组，仍要看真实显存水位。
3. 等一次确实改变专家槽位的更新。记录检查次数、实际变化的层和槽位、各次迁移耗时，再验证布局更新前后的固定输入输出与图回放。只有 `rebalance start` 的日志，无法判断权重是否搬过。
4. 对比包含迁移的完整窗口和迁移后的稳态。吞吐抬升时也要检查延迟预算和抢占数。若两次检查间的稳态节省覆盖不了更新开销，先拉开检查间隔或考虑静态布局。 [吞吐和 TPOT 并看](../performance/tpot-worse-throughput-better.md) · [迁移正确性验证](../performance/eplb-weight-migration-correctness.md)

<div id="pr" class="section-alias" aria-hidden="true"></div>

## 六、EPLB 延伸阅读

- [什么是 EPLB 和动态 EPLB？](what-is-eplb-and-dynamic-eplb.md) 与 [EPLB 专题导读](eplb-study-guide.md)
- [到了更新间隔，为什么不一定要搬专家？](eplb-skip-unnecessary-migration.md)
- [多放一份专家，还是多留一点 KV Cache？](../performance/eplb-expert-kv-memory-budget.md) 与 [EPLB 的收益上限在哪？](../performance/eplb-speedup-upper-bound.md)


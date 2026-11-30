# Ascend 动态 EPLB 间隔怎么自动调？PR #53290 设计与实现拆解

在 Ascend 910C 上跑 DeepSeek-V4-Flash 的 PD 分离服务时，P 端每 50 次 target forward 检查一次专家布局、窗口留 50 步，D 端则每 4,000 次检查一次、窗口留 1,000 步（见 [P 端和 D 端为什么不能照抄同一套 EPLB 参数](eplb-prefill-decode-parameter-design.md)）。一旦换成合部部署（Prefill 和 Decode 共用同一套专家布局与检查间隔），或者线上请求长度、并发和热点分布漂移，靠人工写死一个 `--eplb-rebalance-num-iterations` 就陷入两难。查得太勤，哪怕布局根本没变，也要消耗跨卡归约、规划和同步时间；查得太慢，热点换了之后整套服务就要顶着失衡的布局多跑很久。

这篇设计文档对应 SGLang [PR #53290](https://github.com/sgl-project/sglang/pull/53290)（代码固定在 `sgl-project/sglang@5d1b2f39a0f49fba19609ae1746848427063537f`），拆解这套面向 Ascend NPU 的动态 EPLB 检查间隔自适应框架。它提供三档运行策略（`fixed`、`recommend`、`auto`）、无副作用的三臂影子回放器、带五道护栏的可逆在线试跑控制器，以及不停服的运行时热切接口。

先划清本文的证据与评审边界。PR #53290 保留 `fixed` 作为默认启动策略；合并提交 `5d1b2f39a0f4` 已通过 35 项本地 CPU 与两卡 Gloo 覆盖，文中的 NPU 探针与服务对照数据分别来自对应组件的独立验证或早期提交的试跑，尚不构成对当前合并提交自动调优端到端服务收益的背书，面向当前版本的同负载服务验收（含 PD 分离成对对照）仍在推进中。

## 一、总体架构与准入边界

这套设计从一开始就守着一条工程原则，**所有自适应逻辑全部收口在 Ascend 后端目录 `python/sglang/srt/hardware_backend/npu/eplb_interval/` 下的六个独立模块里，只给 SGLang 共享主干留最窄的调用钩子**。只要保持默认 `--eplb-interval-policy fixed`，整个自适应子系统甚至不会被导入，对现有 GPU 和 NPU 路径零入侵。

[![共享主干通过 parallel_hook、internal_state、model_runner、eplb_manager 四个窄钩子接入 npu/eplb_interval 六大模块](../../assets/ascend-dynamic-eplb-interval-tuning-design/01-architecture-overview.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/01-architecture-overview.svg)

*图 1　PR #53290 总体分层。左侧主干只负责配置透传、运行时接口、事件打点和生成器循环，六个子模块各自承担单一职责。*

六个核心模块和它们在共享主干上的接入点如下表所示。

| 模块路径 | 核心职责 | 对应的共享主干钩子 |
| --- | --- | --- |
| [`config.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py) | 校验拓扑与配置合法性、推导 910C PD 默认值、不满足条件时安全回退 `fixed` | `parallel_hook.py`、`exec_.py` |
| [`window.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/window.py) | `IntervalWindow` 逻辑专家计数环、8 MiB 分块脏标记缓存求和、路由批量累加 | `expert_distribution.py` |
| [`planner.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/planner.py) | rank 0 后台单线程 CPU 影子规划，不碰设备流，按需 `scatter` 布局包 | `expert_location.py` |
| [`replay.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/replay.py) | `I/2`、`I`、`2I` 三臂两段前向影子回放、精确映射等价追踪与候选初筛 | 由 `controller.py` 驱动 |
| [`timing.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py) | 确定性抖动采样、同 shape 设备计时匹配、整数加权分位数、P95 与路由重叠护栏 | `model_runner.py`、`forward_batch_info.py` |
| [`controller.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/controller.py) | 主调度状态机、跨 rank 一致性投票、在线试跑生命周期与 `/set_internal_state` 热切 | `eplb_manager.py`、`internal_state.py` |

在启动阶段，[`config.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py#L17-L74) 的 `_interval_replay_fallback` 会严格筛掉当前尚未覆盖的拓扑与算法组合，不满足任一项就打印告警并自动回退为 `fixed`，避免误伤线上部署。具体准入条件只有七条，单机（`nnodes == 1`）、Ascend NPU 设备、同步非弹性 `TP = EP = WORLD` 且 `DP = PP = 1`（`ep_size > 1`）、关闭运行时 PD 角色切换、使用精确 `stat` 记录器与 `static` 静态分发、MoE 后端为 `ascend_ops` / `ascend_fuseep` / `deepep`、采用 DeepSeek 系列布局算法且保持全模型更新与默认重平衡阈值 `1.0`。

开启 `--enable-eplb` 后，用户通过 `--eplb-interval-policy` 选择三种渐进式策略。`fixed` 保持传统固定间隔行为；`recommend` 只在后台做影子回放并把建议值写进 `/server_info`，绝不改动线上实际检查间隔，适合先观察再决策；`auto` 则在影子回放筛出候选后，再启动一段有界、可逆的线上设备计时试跑，用真实 NPU 延迟来裁决保留还是立刻回滚。无论检查间隔怎么变，统计窗口 `W`（`--expert-distribution-recorder-buffer-size`）始终按启动时的取值固定不变，两者计量单位都是符合条件的 target forward 次数。

## 二、核心机制一：三臂无副作用影子回放

调优 EPLB 检查间隔最容易踩的误区，是只拿某一个时刻的专家均衡度拍脑袋。实际服务里，改了检查间隔就会改掉“什么时候重算布局”，进而影响后面几十甚至几百步每张卡收到的路由流量。为了不干扰线上服务又能提前筛掉明显不划算的候选，[`IntervalReplay`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/replay.py#L93-L291) 把三个候选间隔（缩短一半 `max(1, I // 2)`、当前间隔 `I`、以及拉长一倍 `min(2 * I, 4 * anchor_interval)`）放在同一条真实流量时间线上做平行推演。

[![三臂影子回放时间线，I/2、I、2I 在两段各长 256 步的观察期里共享样本，先打分再按各自边界拟合布局](../../assets/ascend-dynamic-eplb-interval-tuning-design/02-two-span-replay-timeline.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/02-two-span-replay-timeline.svg)

*图 2　以当前间隔 I=64 为例的三臂影子回放。所有候选从同一份实装布局起步，只在各自的检查边界更新虚拟布局。*

这套影子回放包含四个环环相扣的设计。

**第一，先用本块打分，再在边界拟合（杜绝数据泄露）。** 每次真实 check 刚完成时，三个候选同时从当前线上实装的 `ShadowLayout` 起步，保证相位与初始布局完全对齐。控制器按 `next_block()` 停在最近的候选检查边界（或窗口步长上限），每个块内从设备环形缓冲里按分层抽样最多取 8 步真实路由计数。`observe()` 严格先调用 `_score_block`，用各候选**本块开始前**持有的虚拟布局，把真实 token 计数投射到目标 EP rank 上，统计该块每层最忙 rank 的峰值负载（按每样本代表的步数加权求和得到 `peak`）和最差 rank 负载占比（`worst_share`）。打完分之后，才对刚好踩中检查边界的候选触发新布局拟合。这样每次评分用的都是严格意义上的未来样本（held-out），不会出现“用刚看过的数据给自己打高分”的偏差。

**第二，必须连续两段观察期一致胜出。** 整个回放划分为两段连续且等长的观察期（Span 1 与 Span 2），每段默认长度为 `span = 2 × max(intervals)`（例如 `I = 64` 时 `max = 128`，两段各 256 步，共 512 步；在 `auto` 模式下如果 `I` 很小，还会把 `span` 整数倍拉长以凑够基线计时所需的 `minimum_forwards`）。如果任一段里的有效非空样本不足抽样步数的一半，直接返回“活跃流量不足”不做结论。只有当某个候选在两段观察期里**同时**满足下表条件时，才会给出推荐或送入在线试跑。

| 调整方向 | 观察段 1 与观察段 2 须同时满足的硬条件 | 策略差异说明 |
| --- | --- | --- |
| 缩短到 `I/2` | `peak` 严格下降超过 **2%**（`< 0.98 × current.peak`），且 `worst_share` 不上升 | `recommend` 提示需计时核对额外检查开销；`auto` 进入真实试跑验净收益 |
| 拉长到 `2I` | 检查次数 `checks` 更少，总槽位变动 `changed_slots` 和跨卡迁入 `incoming_slots` 均不增加，`peak` 与 `worst_share` 均不超过 `load_limit × current` | `recommend` 要求 `load_limit = 1.0`（零恶化）；`auto` 放宽到 `1.02`（允许代理负载小幅上升 ≤ 2%，交由真实 NPU 计时裁决） |

**第三，精确追踪布局与副本分发是否完全等价。** 很多时候拉长间隔之所以省时，是因为跳过中间那次检查后，整段期间压根没发生过不同的布局或分发选择。`IntervalReplay` 维护了一个极严格的布尔标志 `identical_layout_and_dispatch`，不仅比较物理槽位表 `physical_to_logical_map`，还比较每个源 rank 的静态副本选择表 `logical_to_rank_dispatch_physical_map`，覆盖整个观察段内的所有步数（不只是被抽样打分的那几步），最后在全卡做 `MIN` 归约。同时，每当线上真实 check 结束，控制器还会校验参考臂（当前间隔 `I`）的虚拟布局和实装布局是否一模一样；如果哪怕因为规划器并列打平出现分歧，全卡直接丢弃这次回放，守住对照可信度。

**第四，零阻塞的 CPU 后台规划与前台时间预算。** 候选臂（如 `I/2`）的检查点不会落在线上真实 check 上，如果直接在调度器主线程跑 `rebalance_experts` 会拖慢前台推理，因此 [`ShadowPlanner`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/planner.py#L51-L122) 只在调度主线程做 `sum_steps().cpu()` 和 `dist.reduce(..., dst=0)`，然后由 rank 0 交给单线程 `ThreadPoolExecutor`（配 `BoundedSemaphore(1)` 防积压）在纯 CPU 上离线算完所有 rank 的静态路由包；等下一个采样边界到来时，主线程检查 `future.done()`，就绪就 `dist.scatter` 给全卡。如果后台规划超时没算完，全卡投票 `ReplayStatus.LATE` 立刻丢弃本轮回放，并递增 `shadow_plan_deadlines_missed` 计数；此外 rank 0 还会盯住前台观察的累计耗时，一旦超过观察期墙钟时间的 **2%**（`over_budget`），立刻中止并多冷却一个周期，绝不让调优本身反客为主。

## 三、核心机制二：`auto` 可逆在线试跑与五道放行护栏

在之前的 [专家收到的 token 一样多，为什么有的卡还是更慢](moe-equal-token-counts-unequal-latency.md) 里我们已经看到，路由计数均匀只是代理指标，分组矩阵乘、尾块 padding 和通信到达顺序都会让真实 NPU 耗时偏离计数估计。因此，PR #53290 在 `auto` 模式下把影子回放严格定位为“初筛”，真正决定要不要保留新间隔的，是一段在真实服务上运行、随时可回滚的设备事件计时试跑。

[![auto 模式从基线准入、切入试跑、五道放行护栏到保留或立即回滚的完整流程](../../assets/ascend-dynamic-eplb-interval-tuning-design/03-auto-trial-state-machine.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/03-auto-trial-state-machine.svg)

*图 3　`auto` 在线试跑状态流转。任何一道护栏不过关，控制器立即把间隔恢复为原值，并将完整证据写入 `last_trial`。*

要在线上变动流量里做一场靠谱的 A/B 试跑，必须同时解决五个棘手的工程问题，[`timing.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py) 给出了非常克制的解法。

**问题一，怎么在不打断流水线的前提下采 NPU 时间？**
[`ForwardSampler`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py#L234-L250) 按步长 `stride = ceil(interval / 32)` 把前向步切块，用块起点 `start` 作为确定性随机数种子在块内挑一个抖动步，所有 rank 不做任何通信就能精准选中同一个采样步。采样时在 `_forward_raw` 前后打一对设备 `Event(enable_timing=True)`，直到回放或试跑结束才调用 `end.query()` 读取已完成的耗时，中途绝不插入 `synchronize()`。更细的一个坑是获取上下文总长度 `seq_lens_sum`，如果它在当前批次不在 CPU 上，`_capture_batch_shape` 会分配 pinned host 缓冲并在 start event **之前**在同一流上发 `non_blocking` 拷贝，绝不在热路径上同步等设备（对应提交 `bdd689365f`）。另外，如果遇到模型图捕获阶段（`_is_model_capture_mode()`），`model_runner.py` 会直接跳过采样和计数器推进，避免捕图假步污染统计。

**问题二，试跑期间请求变短了，怎么防止把“负载变轻”错当成“间隔提速”？**
直接拿试跑前后的平均 forward 时间相减非常危险。`ForwardTimings` 为每个非空闲步构造了一套精细的 **batch shape 匹配键**，包含执行模式（`ForwardMode`）、batch size、token 数、按 128 分桶的平均上下文长度、是否命中图回放 `can_run_graph`；遇到 `EXTEND` 或 `MIXED` 批次时，还会根据每个请求的 `extend_seq_lens_cpu` 和 `extend_prefix_lens_cpu` 计算新查询可见 key 的加权长度并按 128 分桶（`visible_keys = Σ(q·p + q(q+1)/2)`），合部混合批还会加上 `mixed_prefill_reqs`。跨 rank 聚合时把各卡 shape 拼成全局键，耗时取全卡最慢的 `max(ms)`。

对比时，只有**基线和试跑两边各出现至少 8 次**的 shape 才会纳入匹配集合。算均值时按试跑期各 shape 的出现次数 `n` 分别加权；算基线中位数和 P95 时，`_baseline_quantiles` 利用各组样本数的最小公倍数 `lcm` 赋予精确整数权重，等价于把基线分布重采样到和试跑期完全相同的 shape 频率，既精确又不用展开巨量数组。

**问题三，单次 check 耗时和偶尔发生的大迁移怎么算进账？**
每次真实 `rebalance()` 前后已有同步计时，`finish_check` 对全卡做 `all_reduce(MAX)` 得到真实墙钟开销 `last_check_ms`（跳过首次冷检查）。进入试跑时，先丢掉切换后的第一个不完整周期（`periods == 0`），然后累计完整周期的总检查开销，摊到每一步 forward 上得到 `check_tax = trial.check_ms / (periods × interval)`。试跑必须跑满 `max(4, ceil(minimum_forwards / interval))` 个完整周期，保证足够样本覆盖真实检查成本。

**问题四，流量本身的专家热点漂移了怎么办？**
即使 batch shape 一模一样，如果试跑期和基线期访问的专家分布彻底变了，对比依然无效。控制器在基线和试跑期按**同一个基准间隔推导的步频**持续采样逻辑路由分布，最后通过 [`routing_overlap`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py#L394-L415) 计算两段归一化 `(source rank, layer, logical expert)` 分布的重叠度（各分量取 `min` 后求和，完全相同为 1.0）。只要低于 **0.75** 或缺少路由数据，立刻判为流量漂移并回滚原间隔。

**问题五，试跑失败后会不会陷入“反复试跑—反复回滚”的抖动？**
如果某候选因 `P95_REGRESSION` 或 `INSUFFICIENT_GAIN` 被拒，控制器会记录一条 `RejectedTrial`（保存当时的 batch shape 占比和路由计数）。后续回放再次推荐同一对 `(previous, candidate)` 时，只要当前流量与上次失败时的 batch 分布重叠度 ≥ 0.75 **且** 路由重叠度 ≥ 0.75，准入检查 `baseline_hold_reason` 就会直接按住不试；反之如果是因样本覆盖不足（`INSUFFICIENT_COVERAGE`）而流产，则不拉黑，等可比流量凑齐即可重来。

把 `auto` 模式的五道放行护栏收成一张速查表。

| 护栏维度 | 放行阈值 | 触发后的处置 |
| --- | --- | --- |
| 1. 匹配覆盖率 | 总匹配样本 ≥ 32，且基线与试跑两侧匹配覆盖率均 ≥ **75%**（排除全空闲步，单 shape 两侧各 ≥ 8） | 判 `insufficient coverage` 回滚，不拉黑后续重测 |
| 2. 摊销净收益 | 计入单步 `check_tax` 后，摊销均值比与摊销中位数比**均 `< 0.99`**（即同时改善 > 1%） | 判 `insufficient amortized gain` 回滚并记入 `RejectedTrial` |
| 3. 尾延迟保护 | 整体正常前向 P95 恶化 ≤ **2%**（`≤ 1.02`），且所有高频 shape（占比 ≥ 10% 且两侧各 ≥ 20 样本）的 P95 恶化均 ≤ 2% | 判 `forward P95 regression` 回滚并记入 `RejectedTrial` |
| 4. 路由一致性 | 归一化 `(source rank, layer, logical expert)` 分布重叠度 `routing_overlap ≥ 0.75` | 判 `routing mix changed` 或 `insufficient routing data` 回滚，同时在 `timing_outcome` 保留原计时结果 |
| 5. 部署形态专属护栏 | 合部按 `prefill / decode / mixed` 分阶段核查 P95（每阶段 ≥ 20 匹配、覆盖 ≥ 75%）且 `phase_mix_overlap ≥ 0.75`；PD Decode DPA 另核逐物理 rank 负载重叠 ≥ 0.75 与逐 rank P95 | 任一阶段或单 rank 退化一票否决，立即回滚原间隔 |

## 四、底层数据通道优化：`IntervalWindow` 如何在长窗口里控开销

传统的 `_StatAccumulator` 存在三个和自适应间隔直接冲突的限制。第一，每次 `dump_record` 之后就会调用 `_reset()` 清空计数，无法在 `I < W`（比如每 25 步检查一次最近 50 步历史）的场景下维持连续滚动窗口，也没办法和外部文件导出和平共处。第二，它缓存的是物理槽位计数，一旦中途换了专家布局，环形缓冲里新旧两段数据对应的逻辑专家就对不上了。第三，像 D 端 `W = 4,000` 这种长窗口，每次检查都把整个 `[4000, 40, 384]` 缓冲从头加一遍，设备归约开销肉眼可见。

为此，PR #53290 在 [`window.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/window.py) 里用 `IntervalWindow` 替换了非 `fixed` 模式下的底层缓冲。

[![IntervalWindow 两项底层提速，对比 8 MiB 分块脏标记缓存求和与 8 行起批量累加的 Ascend 950DT 实测](../../assets/ascend-dynamic-eplb-interval-tuning-design/04-window-chunk-and-route-batching.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/04-window-chunk-and-route-batching.svg)

*图 4　`IntervalWindow` 的两项设备侧优化。左侧分块缓存避免重复加总未改动的长历史，右侧批量累加把 32 行路由采样从 248.26 µs 压到 62.15 µs。*

它的三个核心实现细节如下。

- **写入即折算逻辑专家，读写彻底解耦。** `append()` 在当前步的布局还有效时，立刻用 `physical_to_logical_map` 通过 `scatter_add_` 把物理槽位计数折算成 `[layer, logical_expert]` 写入 `int32` 环形缓冲，并自增 `samples_written`。之后无论外部导出 `snapshot()`（用 `roll` 还原时间序）还是 manager 触发重平衡，都不清空窗口（`preserve_window_on_dump = True`），只额外维护一个单调递增的 `generation` 供控制器识别外部 reset。同时，在线重平衡直接调用 `counts_for_interval_rebalance()` 在本卡先求和再做一次 `all_reduce`，和 [1000 条热度记录都要跨卡传吗](eplb-count-reduction-before-communication.md) 的思路一脉相承。
- **8 MiB 分块脏标记缓存求和（`sum_steps`）。** 环形缓冲按每块工作空间不超过 8 MiB（`_SUM_CHUNK_BYTES = 8 << 20`）切成若干连续 chunk，并预分配对应的 `int64` 块和张量 `_chunk_sums`。每次调用 `sum_steps()` 时，通过 `samples_written - _summed_at` 精确算出自上次求和以来被新写入覆写的槽位区间（含跨环形尾部回绕的两段 `[first, size)` 与 `[0, end - size)`），只重算被弄脏的 chunk，干净块直接复用缓存，最后把 `_chunk_sums` 沿块维求一次和返回一份独立拷贝（避免被外部 in-place `all_reduce` 污染缓存）。
- **路由采样的双路径批量累加（`accumulate_samples`）。** `auto` 模式下，控制器不立刻把每条抽中的路由行加进总和，而是先在 `pending_route_rows` 里缓存最多 32 个写序号；只要最老的待累加行快要被环形缓冲覆写（`written - pending[0] >= window`），或者攒满 32 行，或者需要生成快照时才触发 flush。单次 flush 不足 8 行时直接逐行原地 `add_`；达到 8 行及以上，先在 CPU pinned memory 构造索引张量并 `non_blocking=True` 拷到 NPU，再用一次 `index_select + sum(dim=0, dtype=torch.int64)` 合并完成，既防止 `int32` 长期累加溢出，又把 32 次 kernel launch 压缩成一次。

## 五、合部与 PD 分离的差异化设计及控制面

合部服务和 PD 分离服务虽然共用同一个 `IntervalController`，但它们在计时护栏和默认起步参数上有几处关键差异。

[![合部服务的分阶段护栏、PD 分离的独立调优与逐物理 rank 护栏，以及每 32 步多卡控制面同步](../../assets/ascend-dynamic-eplb-interval-tuning-design/05-colocated-vs-pd-and-control-plane.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/05-colocated-vs-pd-and-control-plane.svg)

*图 5　合部与 PD 分离的护栏差异以及多卡控制面确定性同步机制。*

在 **合部服务（`--disaggregation-mode null`）** 中，同一套卡同时跑 Prefill、Decode 和 Mixed 批次。如果只看全局均值，一个让 Prefill 省了 3 ms 却把 Decode P95 拖慢 5% 的间隔可能会蒙混过关。为此，合部模式把短试跑下限从 32 步拉高到 `3 × 20 = 60` 步，并且在 `last_trial.by_phase` 里按 `prefill`、`decode`、`mixed` 分别执行同 shape 匹配和 P95 检查，每个观测到的阶段至少需要 20 条匹配样本且覆盖 ≥ 75%，任一阶段 P95 恶化超过 2% 直接一票否决；两段窗口的阶段占比重叠度 `phase_mix_overlap` 低于 0.75 也会回滚。还有一个贴近真实调度的细节，在 Attention DP 下，纯 Decode 请求有时会被调度成单 token `EXTEND` 图执行，PR 在 [`forward_batch_info.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/model_executor/forward_batch_info.py#L1035-L1055) 里为 NPU 补上了 `mixed_prefill_reqs` 的准确计算，当 `EXTEND` 批次的 `mixed_prefill_reqs == 0` 时，把它归类进 `decode` 阶段核算尾延迟，同时在 shape 匹配键里仍保留真实的 `EXTEND` 执行模式，两不耽误。

在 **PD 分离服务（`prefill` / `decode`）** 中，P 和 D 各自跑独立的控制器，互不干扰。当检测到 Ascend 910C 上运行 DeepSeek-V4（256 路由专家、`modelslim` 量化、`ep_size == attn_dp_size == 16`、16 个冗余专家）且用户未显式传间隔时，[`config.py`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py#L80-L101) 会自动为 P 端起步 `50 / 50`、D 端起步 `4000 / 1000`。针对 D 端开启 Attention DP（`attn_dp_size == ep_size`）时，不同 attention replica 在不同时间点可能以不同顺序收到相同的局部 batch 组合，如果直接按 rank 下标拼全局 shape 键，匹配率会掉得很惨，所以 [`_summarize`](https://github.com/sgl-project/sglang/blob/5d1b2f39a0f49fba19609ae1746848427063537f/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py#L370-L377) 对全解码步的全局键做了排序（`tuple(sorted(shapes))`）以恢复匹配率，但同时按物理 rank 保留了一份 `by_rank` 窗口，在试跑通过主检查后再通过 `_compare_decode_ranks` 核查每个物理 rank 的负载重叠度（≥ 0.75）与逐卡 P95，确保不会因为排序掩盖掉特定物理卡的布局退化（对应提交 `332890b57a`）。

在 **多卡一致性与运维控制面** 方面，分布式服务最怕两个问题，一是不同 rank 在不同步数收到 HTTP 运维命令导致卡死在集合通信，二是外部停了 recorder 或某个 rank 还没攒满窗口导致个别卡进入 `rebalance()`。PR #53290 用两套确定性机制把这个问题彻底封死。

1. **固定步频广播控制命令。** 管理员通过 `/set_internal_state` 发送独立的结构化载荷 `EplbIntervalUpdate`（与数值型 `server_args` 彻底隔离，防止误混），只有 rank 0 暂存到 `self.pending`。每当 `step % min(window, 32) == 0` 时，全卡在共享 forward 边界同步调用 `dist.broadcast(control_message, src=0)` 一起生效。如果重复发送当前已生效的策略且不带新间隔，不会误打断正在跑的试跑；如果切策略不带数字，则会安全中止试跑并恢复上次确认的间隔。
2. **全卡 `MIN` 投票把关每道状态切换。** 无论是每次检查前的窗口就绪检查（`_WindowReadiness` 的 `WAIT_FOR_WINDOW=0 / READY_WITH_NEW_BASELINE=1 / READY=2`）、回放每块的状态检查（`ReplayStatus`），还是参考臂与实装布局核对，全卡都会做一次轻量的 CPU Gloo `all_reduce(MIN)`，保证全集群按最严格的那张卡行动，绝不出现半边进检查、半边继续跑前向的死锁。

实际运维中，查询状态与热切固定间隔只需两条命令（修改后通过回读 `effective_interval` 和 `applied_at_step` 确认命令已经落地到共享前向边界）。

```bash
# 查看控制器实时状态、推荐间隔与上次试跑证据
curl -fsS http://localhost:30000/server_info | jq '.internal_states[].eplb_interval'

# 不停服临时锁定间隔为 128（若要恢复自动调优，把 policy 改回 auto 且省略 interval）
curl -fsS -X POST http://localhost:30000/set_internal_state \
  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"eplb_interval":{"policy":"fixed","interval":128}}'
```

## 六、实测验证与当前边界

下面按验证层级整理 PR #53290 已经跑出的全部测试与探针证据，并逐项标出对应的提交版本，方便评审和后续复现。

### 1. 合并提交 `5d1b2f39a0f4` 的正确性覆盖

合入最新上游 `main` 后，全部 **35 项本地 CPU 与两卡 Gloo 测试**通过，覆盖参数解析、位置兼容性、三臂回放、在线试跑与回滚、环形缓冲回绕以及逐 rank 逻辑路由统计。设备侧还完成了三类数值等价探针，单卡 NPU 探针跨布局切换、环形回绕、重置和超 `int32` 计数与 CPU `int64` 参考逐元素一致；八卡滚动窗口探针在 Gloo reduce 与 HCCL all-reduce 后与原实现一致；路由批量累加探针与 CPU 逐元素一致。

### 2. 组件微基准：分块滚动窗口求和

在 Ascend 950DT 上对比分块优化提交 `73a0f2ea0` 与基线 `7b82bdd2b`，使用 DeepSeek-V4.1 形状的合成计数（40 层、384 逻辑专家、392 物理槽位），每项取 8 次成对测量中最慢 rank 的中位数。

| 窗口大小（forwards） | 每次新增行数 | 求和 + 拷主机 + Gloo reduce（ms，前 / 后） | 求和 + HCCL all-reduce（ms，前 / 后） |
| ---: | ---: | ---: | ---: |
| 1,000 | 64 | 1.194 / 0.913 | 0.767 / 0.505 |
| 1,000 | 500 | 1.141 / 0.980 | 0.799 / 0.602 |
| 1,000 | 1,000 | 1.143 / 1.050 | 0.773 / 0.662 |
| 4,000 | 64 | 1.902 / 0.932 | 1.554 / 0.531 |

在 4,000 步长窗口、每次新增 64 行的典型场景下，HCCL 路径耗时从 **1.554 ms 降到 0.531 ms**；代价非常可控，1,000 步窗口每 rank 仅额外占用 **1.76 MiB** 显存。

### 3. 组件微基准：路由样本批量累加

在单张 Ascend 950DT 上对 `a14c06c9a` 的生产累加器（当前合并提交中该模块源码未改动）做 128 行环形缓冲跨边界实测，张量形状 `[40, 384]` `int32`，每项取 9 次成对测量中位数。

| 累加行数 | 逐行原地累加（µs） | Gather + int64 批量求和（µs） | PR 实际选用路径 |
| ---: | ---: | ---: | --- |
| 1 | 8.76 | 10.59 | 逐行 |
| 4 | 31.42 | 34.39 | 逐行 |
| 8 | 62.47 | 48.72 | 批量 |
| 16 | 124.62 | 53.00 | 批量 |
| 32 | 248.26 | 62.15 | 批量 |

交叉点恰好落在 4 行到 8 行之间，这也是 `window.py` 把 `_MIN_SAMPLES_PER_REDUCTION` 设为 **8** 的实测依据。

### 4. 早期提交的真实服务探针与待补边界

下面两组请求级实测均跑在合部服务及早期提交上，用来验证问题真实性与控制器机制链路，**不能直接等同于当前提交 `5d1b2f39a0f4` 的全自动端到端服务收益**。

**第一组（提交 `69bb0281d`）** 是在八卡 Ascend 950DT 合部服务上改固定间隔的 ABA 对照。模型为 DeepSeek-V4.1-Flash，TP=EP=8、Attention DP=8、静态 DeepEP、64 步窗口、DSpark（每轮 4 个草稿槽位）。同一服务在并发 32 下反复跑相同的 384 条预分词零缓存请求（输入 1,024 / 2,048 / 4,096，输出 256 / 384 / 512）。

| 固定间隔 | 输出吞吐（tok/s） | 平均 TTFT（s） | 均值 / P95 TPOT（ms） | 平均 E2E（s） | 检查次数 / 总检查耗时（s） | DSpark AL / 草稿槽接受率 | 正确 / 提议槽位 / 验证步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 569.6 | 8.70 | 28.90 / 45.20 | 19.64 | 47 / 75.0 | 3.263 / 56.74% | 102,560 / 180,764 / 45,191 |
| 128 | 661.7 | 8.08 | 25.30 / 40.42 | 17.66 | 23 / 35.8 | 3.257 / 56.55% | 102,416 / 181,108 / 45,277 |
| 切回 64 | 547.1 | 9.43 | 28.95 / 46.15 | 20.49 | 49 / 77.9 | 3.271 / 56.92% | 102,645 / 180,328 / 45,082 |

这组 ABA 对照直观证明了高频无效检查的真实代价。把间隔从 64 翻倍到 128 后，检查次数从 47 次减半到 23 次，累计检查时间从 75.0 秒降到 35.8 秒，在 DSpark 接受率几乎不变的前提下，整机输出吞吐从 **569.6 涨到 661.7 tok/s**，切回 64 后又回落到 547.1 tok/s。

**第二组（提交 `9c5a0d200` 与 `a4520c102`）** 验证了 `auto` 自动试跑、主动回滚与拒试保护。在单 Attention DP rank 上发 64 输入 / 16 输出（带独立 cache salt）的负载时，较早的 `9c5a0d200` 试跑把 32 改成 64 后，因四个周期里仅采到 12 条 Prefill 样本（低于合部每阶段 20 条门槛），控制器按规则主动回滚；补密采样后的 `a4520c102` 在两边各凑齐 256 条匹配（含 22 条 Prefill），最终保留了 64，均摊检查成本从 **77.42 ms/forward 降到 40.92 ms/forward**，计入检查开销的前向均值耗时下降 **31.1%**，Decode P95 从 23.18 变为 23.12 ms，Prefill P95 从 229.90 变为 228.30 ms，汇总 P95 变化 +1.38% 落在 2% 护栏以内。另一场 160 请求并发 16 的混合负载里，最佳基线仅有 68 / 256 条样本落在可重复 shape 中（低于门槛 192），`auto` 主动保持原间隔没有盲目试跑。

**待补齐的验证项。** 基于合并提交 `5d1b2f39a0f4` 的同负载完整服务对照，以及 PD 分离双端独立调优的端到端实测仍在计划中，上线默认仍建议从 `recommend` 起步观察，再按需切到 `auto`。

## 相关文章

- 想补齐 P 端与 D 端步数、时间尺度和回本账的背景知识，先看 [P 端和 D 端，为什么不能照抄同一套 EPLB 参数？](eplb-prefill-decode-parameter-design.md)。
- 想了解单次检查为什么未必触发权重搬运以及热点过期链条，可对照 [到了更新间隔，为什么不一定要搬专家？](../distributed/eplb-skip-unnecessary-migration.md) 和 [动态负载均衡会不会追着旧热点跑？](dynamic-eplb-stale-hotspots.md)。
- 想深入看统计归约前本卡求和的通信收益分析，可继续读 [1000 条热度记录都要跨卡传吗？先看 EPLB 算法最后用了什么](eplb-count-reduction-before-communication.md)，完整系列索引见 [EPLB 专题](../distributed/eplb-study-guide.md)。

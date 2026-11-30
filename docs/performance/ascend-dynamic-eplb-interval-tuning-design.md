# Ascend 动态 EPLB 间隔怎么自动调？PR #53290 设计与实现拆解

开启动态 EPLB 时，重平衡检查间隔（`--eplb-rebalance-num-iterations`，下文简称 `I`）决定每隔多少次模型前向检查一次专家负载并判断是否迁移权重。这个参数没选好，吞吐会直接掉下来。在八卡 Ascend 950DT 的 PD 混部服务（同一套卡同时跑 Prefill 和 Decode，即 colocated 模式）上测 DeepSeek-V4.1-Flash（并发 32、384 条请求），仅把检查间隔从 64 改到 128，累计检查耗时就从 **75.0 秒降到 35.8 秒**，整机输出吞吐涨了 **16.2%**（569.6 → 661.7 tok/s）；把间隔切回 64，吞吐又落回 **547.1 tok/s**（提交 `69bb0281d` 实测）。

反过来，检查间隔也不能一味拉大。业务热点变化后，间隔太长会让各卡专家负载长时间不均，最忙的那张卡拖慢整层 MoE。SGLang [PR #53290](https://github.com/sgl-project/sglang/pull/53290)（本文对应提交 `sgl-project/sglang@7db92584b827ba8f00c2ccb5076beaa6312c57f5`）在 Ascend 后端加入了一套在线评估和调整机制，支持只给建议、带护栏自动试跑以及不停服热切。

## 一、为什么要做这个特性，能带来什么收益

### 1. 为什么不能靠人工拍一个固定间隔？

每次到达第 `I` 步，服务都要走一遍统计归约、布局规划和跨卡同步。哪怕最后算出来不需要搬权重，这段时间也已经花出去了。在上面那组八卡 950DT 混部实测里，平均每轮检查耗时 **1.56–1.60 秒**，设为 `I=64` 时 47 次检查累计花掉 **75.0 秒**。

间隔设得太大同样会出问题。在专家并行（EP）里，每一层 MoE 前向都要先把 token 分发给对应专家所在的卡，各卡并行算完后再做跨卡汇聚（combine）。一旦请求内容变化，原本较冷的几个专家突然变热，而且刚好落在同一张卡（或少数几张卡）上，这张卡收到的 token 就会明显偏多，算得最慢；其余卡算完只能停在汇聚点等它，整层 MoE 的耗时就被最慢的那张卡卡住。在下一次检查触发并重新分配专家之前，这套旧布局一直不会变，后面几百甚至上千次前向里的每一层 MoE 都要反复承受这段等待。

实际部署中，上线前手调一个静态值很难一直适用，主要因为三个原因。

**PD 混部里，Prefill 和 Decode 共用同一个 `I`，执行节奏却差了将近两个数量级。** 在 Ascend 910C 的 PD 分离部署里，DeepSeek-V4-Flash 给 P 端配 `50/50`、给 D 端配 `4000/1000`（见 [P 端和 D 端，为什么不能照抄同一套 EPLB 参数？](eplb-prefill-decode-parameter-design.md)）。P 的一步处理成千上万个输入 token、热点切换快，D 的一步只推进少量输出 token、单步很轻，两边步数差了 80 倍。进入混部服务后，Prefill、Decode 和混合批共用一套专家布局与同一个 `I`，输入输出长度或 P/D 占比一变，写死的单个数字很难两边兼顾。

**即便在 PD 分离下，步数 `I` 也不对应固定的墙钟时间。** 并发高低、chunked Prefill 大小、上下文长度以及 DSpark 投机解码的接受长度，都会改变一次 forward 的耗时和覆盖的 token 数。按某一档压测调出来的步数，换一波流量或改完调度参数，实际检查频率就变了。

**旧流程改一次 `I` 成本高，现有的均衡度阈值也解决不了问题。** 改造前想换检查间隔只能重启 worker，整机 KV Cache 全部清空重来；未显式设统计窗口 `W` 时还默认 `W = I` 且要求 `I ≥ W`，改 `I` 容易连带改掉历史窗口。已有的 `--eplb-rebalance-threshold`（默认 `1.0` 关闭，细节见 [到了更新间隔，为什么不一定要搬专家？](../distributed/eplb-skip-unnecessary-migration.md)）只在到达第 `I` 步、导出统计后看当前路由计数快照，既判断不了跳过这次检查后未来几十步会不会失衡，也没拿真实 NPU 墙钟耗时算过回本账，每到 `I` 步照样要付导出和检查的开销。

[![固定间隔 I 的两难与 Ascend 950DT 实测展示的吞吐、均摊检查开销和底层归约收益对比](../../assets/ascend-dynamic-eplb-interval-tuning-design/00-why-interval-tuning-and-gains.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/00-why-interval-tuning-and-gains.svg)

*图 1　固定间隔 `I` 的两难，以及 Ascend 950DT 对应提交实测展示的吞吐、均摊检查开销与底层归约收益。*

### 2. 这个特性带来的四块收益

PR #53290 的收益主要落在服务性能、底层统计开销、运维控制和上线安全四块。

| 收益方向 | 解决的问题 | 已有实测与实现依据 | 范围与边界 |
| --- | --- | --- | --- |
| 1. 服务吞吐与延迟 | 减少无效检查带来的停顿，同时避免拉长间隔拖慢尾延迟 | 八卡 950DT 混部 ABA（`69bb0281d`，`I=64→128→64`），检查耗时降 **52.3%**（75.0 → 35.8 s），吞吐 **+16.2%**（569.6 → 661.7 tok/s），均值 / P95 TPOT 降 **12.5% / 10.6%**，平均 E2E 降 **10.1%**；单卡 `auto` 试跑（`a4520c102`，`32→64`）将单步均摊检查开销降 **47.1%**（77.42 → 40.92 ms/step），计入检查后的前向均值耗时降 **31.1%**，P/D 阶段 P95 均未退化 | 来自对应早期提交的混部探针，说明间隔调整空间与自动试跑行为；最新合并提交的同负载完整对照与 PD 成对实测待补 |
| 2. 长窗口与采样设备开销 | 解除 `I ≥ W` 后，长窗口全量求和与逐行采样会拖慢检查路径 | `IntervalWindow` 分块脏标记缓存（`73a0f2ea0` vs `7b82bdd2b`）在 4,000 步窗口新增 64 行时，HCCL 求和从 **1.554 → 0.531 ms（提速 2.93×）**，Gloo 路径 **1.902 → 0.932 ms（提速 2.04×）**，W=1000 每卡仅多占 **1.76 MiB**；路由采样 ≥ 8 行切批量累加（`a14c06c9a`），32 行耗时 **248.26 → 62.15 µs（提速 4.0×）** | 组件微基准源码在当前合并提交未改动，Ascend 950DT 合成计数探针已测 |
| 3. 运维控制与默认配置 | 手动改 `I` 需重启清 KV；不同机型与 PD 双端缺合理起点 | `recommend` 不改动线上配置，通过 `/server_info` 持续输出回放建议；`/set_internal_state` 支持不停服全卡同步热切或锁定间隔；910C 上 DeepSeek-V4 PD 分离未指定间隔时自动以 P 端 `50/50`、D 端 `4000/1000` 起步 | 热切接口需管理员鉴权，改动在共享前向边界（≤ `min(W, 32)` 步）全卡同步生效 |
| 4. 接入与防误调保护 | 自动调参容易受流量抖动误导或给线上引入额外风险 | 启动默认仍为 `fixed`（不导入 `eplb_interval` 子包）；不支持的拓扑启动告警自动退回 `fixed`；`auto` 需连续两段影子回放加五道实测护栏全过才保留，任一不达标立刻回滚；样本不足（如 68/256 或仅 12 条 Prefill 实测）直接不启动试跑或撤回 | 当前限定单机同步 Ascend `TP=EP=WORLD`、`DP=PP=1` 与 `stat/static` 路径 |

关于测试范围需要说明一点。当前合入上游 `476de359188a` 并收口主干钩子后的最新版本（`8f385c62655d` / `7db92584b8`）已通过 **44 项本地 CPU 与两卡 Gloo 测试（含 107 个子测试）**，覆盖控制流、回放、试跑回滚、环形缓冲和跨 rank 同步。上表的组件微基准与混部服务探针来自各自标注的提交，用来验证底层加速、间隔收益空间和护栏行为，不能直接当成当前合并提交上的全自动端到端服务收益；面向 `7db92584b8` 的同负载对照以及 PD 分离成对实测仍在补跑。

## 二、`fixed`、`recommend`、`auto` 三档配置怎么选

PR #53290 通过 `--eplb-interval-policy` 提供三档策略，分别是保持原样的 `fixed`、只观测给建议的 `recommend`，以及允许在线试跑的 `auto`。

[![fixed、recommend、auto 三档策略的能力开关对比与推荐灰度演进路径](../../assets/ascend-dynamic-eplb-interval-tuning-design/07-policy-modes-comparison.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/07-policy-modes-comparison.svg)

*图 2　三档策略的能力开关矩阵与推荐上线演进路径。`recommend` 跳过前向设备计时与路由采样，适合作为灰度首发。*

三档配置在侵入面、底层缓冲、采样开销、回放门槛和控制面能力上的具体区别如下。

| 对比维度 | `fixed`（默认） | `recommend`（影子建议） | `auto`（可逆自调） |
| --- | --- | --- | --- |
| 启动参数 | 默认不传，或显式写 `--eplb-interval-policy fixed` | `--enable-eplb --eplb-interval-policy recommend` | `--enable-eplb --eplb-interval-policy auto` |
| 线上间隔 `I` 会不会自动改 | 永远固定不变 | 永远不变，仅把建议写进 `/server_info` | 试跑通过五道护栏后保留，不达标立刻回滚 |
| 主干侵入与子包加载 | 零侵入，连 `npu/eplb_interval` 子包都不会导入 | 初始化 `IntervalController` 与 `IntervalWindow` | 同 `recommend`，并启用计时与路由采样器 |
| 统计窗口 `W` 与 `I < W` | 沿用旧 `_StatAccumulator`，要求 `I ≥ W`，导出即清空 | 启用 `IntervalWindow`，导出不清空，支持 `I < W` 与 8 MiB 分块求和 | 同 `recommend`，额外启用 32 行批量逻辑路由累加 |
| 三臂影子回放与门槛 | 不运行 | 运行；每段长 `2 × max(intervals)`，拉长到 `2I` 要求代理负载 `≤ 1.0×` | 运行；小 `I` 按 `minimum_forwards` 整数倍拉长观察段，拉长初筛放宽至 `≤ 1.02×` |
| 前向设备计时与路由采样 | 不采样，零额外开销 | **不打前向 Event，不做路由采样**（只做边界 8 步抽样与 CPU 后台规划，受 2% 观察预算保护） | 开启确定性抖动设备 Event 计时与路由批量累加，用于同 shape 实测裁决 |
| 910C PD 默认起点 | 无特殊推导（未设 `I` 退回 1000） | 未显式设 `I` 时自动从 P 端 `50/50`、D 端 `4000/1000` 起步 | 同 `recommend` |
| `/server_info` 与不停服热切 | 不暴露 `eplb_interval`，不支持热切 | 暴露实时状态、`recommended_interval` 与估算开销，支持 `/set_internal_state` 热切 | 同 `recommend`，另暴露 `trial_from` 与 `last_trial` 完整试跑证据 |
| 适用阶段 | 非支持拓扑或不需要自适应的稳态部署 | **首次上线灰度首选**，不改线上间隔即可核对建议值与后台规划耗时 | 确认 `recommend` 稳定且有代表性重复流量后，交由系统自动试跑 |

实际部署时有两点需要注意。

第一，启动期 `fixed` 和运行期热切 `fixed` 行为不同。按默认 `fixed` 启动（或因七条拓扑校验未通过自动回退 `fixed`）时，[`eplb_manager.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/eplb/eplb_manager.py#L60-L66) 不会创建 `IntervalController`，后续向 [`internal_state.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/managers/scheduler_components/internal_state.py#L159-L173) 发 `/set_internal_state` 会返回 `updated=False`。如果希望先跑固定间隔、后续随时不停服切到观测或自动试跑，应该用 `--eplb-interval-policy recommend` 启动，再按需下发 `{"eplb_interval":{"policy":"fixed","interval":<当前值>}}` 锁定；这时控制器与 `IntervalWindow` 仍在，只是暂停回放和试跑，随时能切回 `recommend` 或 `auto`。

第二，上线建议按 `recommend → auto → 必要时锁 fixed` 的顺序推进。先在现有 `--enable-eplb` 命令后加上 `--eplb-interval-policy recommend` 跑过一个业务周期，重点看 `/server_info` 里的 `recommended_interval`、`reason` 和 `shadow_plan_deadlines_missed`，确认 rank 0 的 CPU 后台规划不频繁超期。观察稳定后再通过控制面切到 `auto`；如果高流量或压测期间需要人工固定间隔，发一条热切命令即可在至多 `min(W, 32)` 步内全卡同步生效，不用重启 worker，也不会清空 KV Cache。

## 三、评审速览：改动面与四个设计取舍

整个 PR 涉及 18 个文件（`+2,089 / -72`），其中 **7 个新增文件共 1,838 行全部收在 `python/sglang/srt/hardware_backend/npu/eplb_interval/`**；其余 10 个主干代码文件合计改动 `+215 / -71`（外加 36 行文档），全部守在 `eplb_interval_policy != "fixed"` 条件之后。最新提交 `7db92584b8` 把图捕获判断与前向计时封装成 `controller.track_forward(...)`，把重平衡统计归约移入 `controller.rebalance_counts(recorder)`，并用 `Arg(fallback=1000)` 简化参数解析，使默认 `fixed` 路径连 `eplb_interval` 子包都不会导入。

看各模块实现之前，可以先核对四个容易在评审中被问到的设计选择。

| 常见问题 | 为什么不选更简单的做法 | PR #53290 的设计取舍 |
| --- | --- | --- |
| 为什么不用单次均衡度或简单公式直接算新间隔？ | 改了检查间隔会改变后续重排的时机与布局，看单个时刻的均衡度算不出“跳过中间某次检查后，后面几十步到底会不会失衡”。 | 在真实流量上平行推演 `I/2`、`I`、`2I` 三条时间线（影子回放），且要求连续两段观察期一致胜出。 |
| 影子回放已经算过负载了，为什么 `auto` 还要跑真实试跑？ | 路由计数只是代理指标，[专家收到的 token 一样多，有的卡照样更慢](moe-equal-token-counts-unequal-latency.md)，计数变匀不保证 NPU 墙钟一定变短。 | 回放只做低成本初筛，`auto` 必须拿同 batch shape 匹配的真实设备事件计时做最终裁决，不达标立刻回滚。 |
| 为什么只调检查间隔 `I`，不顺便动态调整统计窗口 `W`？ | `I` 控检查频率，`W` 控历史新鲜度；两者同时变，实验结果分不清是检查变少还是窗口变短带来的。 | 整个服务期间保持 `W` 固定不变，通过 `IntervalWindow` 解耦读写，允许 `I < W`（如每 25 步查最近 50 步）。 |
| 为什么 `/set_internal_state` 热切不能收到 HTTP 就立刻生效？ | Attention DP 下不同 rank 的调度 tick 收到控制消息的时刻可能错开，立刻切换会导致半边进 `rebalance()` 引发集合通信死锁。 | 仅 rank 0 接收 `pending`，每隔 `min(W, 32)` 步在共享前向边界 `broadcast` 给全卡同时生效。 |

## 四、总体架构、单步执行流与准入回退

改动把核心逻辑留在 Ascend 后端目录，共享主干只加了配置解析、运行时状态暴露、前向封装调用（`track_forward`）和管理器自适应循环四处窄钩子。

[![共享主干通过 parallel_hook、internal_state、model_runner、eplb_manager 四个窄钩子接入 npu/eplb_interval 六大模块](../../assets/ascend-dynamic-eplb-interval-tuning-design/01-architecture-overview.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/01-architecture-overview.svg)

*图 3　PR #53290 总体分层。默认 `fixed` 不进入下方子系统，六个模块各自只承担一件事。*

| 模块路径 | 核心职责 | 对应的主干钩子 |
| --- | --- | --- |
| [`config.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py) | 校验拓扑合法性、推导 910C PD 默认值、超范围时自动回退 `fixed` | `parallel_hook.py`、`exec_.py` |
| [`window.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/window.py) | `IntervalWindow` 逻辑计数环、8 MiB 分块脏标记缓存求和、路由批量累加 | `expert_distribution.py` |
| [`planner.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/planner.py) | rank 0 单线程 CPU 后台影子规划，绝不碰设备流，按需 `scatter` 布局包 | `expert_location.py` |
| [`replay.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/replay.py) | `I/2`、`I`、`2I` 三臂两段影子回放、精确映射等价追踪与候选初筛 | 由 `controller.py` 驱动 |
| [`timing.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py) | 确定性抖动采样、同 shape 设备计时匹配、整数加权分位数、P95 与路由重叠护栏 | `forward_batch_info.py`（经 `controller.py` 调用） |
| [`controller.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/controller.py) | 主状态机、`track_forward` / `rebalance_counts` 记账封装、跨 rank `MIN` 投票与热切控制 | `model_runner.py`、`eplb_manager.py`、`internal_state.py` |

按一次 target forward 的执行顺序，六个模块的调用链如下。

[![单步 Target Forward 执行流程图，展示 track_forward、IntervalWindow.append、advance、_observe、rebalance_counts 与 finish_check 的完整调用链](../../assets/ascend-dynamic-eplb-interval-tuning-design/06-per-forward-execution-flow.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/06-per-forward-execution-flow.svg)

*图 4　单步 Target Forward 执行流程图（对应提交 `7db92584b8`）。图捕获判定、前向计时和重平衡计数归约都已收口在 `IntervalController` 内部。*

启动阶段，[`_interval_replay_fallback`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py#L17-L74) 会做七项拓扑检查。必须同时满足单机（`nnodes == 1`）、Ascend NPU、同步非弹性 `TP = EP = WORLD` 且 `DP = PP = 1`（`ep_size > 1`）、关闭运行时 PD 角色切换、`stat` 记录器配 `static` 分发、`ascend_ops / ascend_fuseep / deepep` 之一，以及 DeepSeek 布局算法配合全模型更新和默认阈值 `1.0`。任意一项不满足，启动时打告警并自动退回 `fixed`，不阻断服务拉起。

## 五、第一阶段：三臂无副作用影子回放

[`IntervalReplay`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/replay.py#L93-L291) 在每次真实 check 结束后启动，同时追踪三个候选间隔，即缩短一半 `max(1, I // 2)`、当前间隔 `I` 和拉长一倍 `min(2 * I, 4 * anchor_interval)`。三者从同一份刚实装的 `ShadowLayout` 起步，起点和相位一致。

[![三臂影子回放时间线，I/2、I、2I 在两段各长 256 步的观察期里共享样本，先打分再按各自边界拟合布局](../../assets/ascend-dynamic-eplb-interval-tuning-design/02-two-span-replay-timeline.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/02-two-span-replay-timeline.svg)

*图 5　以当前间隔 I=64 为例的三臂影子回放。2I 候选会跳过 64、192 等检查点，沿用旧布局继续打分。*

为了防止回放失真或拖慢线上，回放过程有四条约束。

1. **先打分、后拟合（严格 held-out）。** 控制器在每个候选边界（不超过窗口步长）停下，从环形缓冲分层抽样最多 8 步真实路由计数。`observe()` 先用各候选**本块开始前**持有的虚拟布局给这批未来样本打分，累加每层最忙 rank 负载（`peak`，按所代表步数加权）和最差 rank 占比（`worst_share`），打完分才对踩中边界的候选拟合新布局，避免用历史数据给自己打高分。
2. **两段连续观察期同时胜出。** 回放分为等长的 Span 1 和 Span 2，每段默认 `span = 2 × max(intervals)`（`I=64` 时两段各 256 步；`auto` 模式下若 `I` 很小则按 `minimum_forwards` 整数倍拉长）。任一段有效活跃样本不足抽样步数一半直接放弃结论；两段都满足下表条件才放行。

| 调整方向 | Span 1 与 Span 2 须同时满足的条件 | `recommend` 与 `auto` 的差别 |
| --- | --- | --- |
| 缩短到 `I/2` | `peak` 严格下降 > **2%**（`< 0.98 × current.peak`），且 `worst_share` 不上升 | `recommend` 提示需实测额外检查耗时；`auto` 送入试跑验证净收益 |
| 拉长到 `2I` | 检查次数 `checks` 更少，`changed_slots` 与 `incoming_slots` 均不增，`peak` 与 `worst_share` ≤ `load_limit × current` | `recommend` 要求 `load_limit = 1.0`；`auto` 放宽至 `1.02`（允许代理负载微升 ≤ 2%，交由真实计时裁决） |

3. **精确布局等价追踪与基线自检。** `identical_layout_and_dispatch` 同时比对物理槽位表 `physical_to_logical_map` 和每个源 rank 的静态副本表 `logical_to_rank_dispatch_physical_map`，覆盖整段期间所有步数（不仅限于抽样步），最后全卡做 `MIN` 归约。同时每次真实 check 后都会校验当前臂（`I`）的虚拟布局是否与实装一致，一旦出现分歧（例如规划器并列打平）立即丢弃本轮回放。
4. **纯 CPU 后台规划与 2% 前台预算。** 候选臂（如 `I/2`）的新布局由 [`ShadowPlanner`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/planner.py#L51-L122) 在 rank 0 起单线程 `ThreadPoolExecutor`（配 `BoundedSemaphore(1)` 防积压）纯 CPU 计算，不触碰设备流。若下一个边界到了还没算完，全卡投票 `LATE` 丢弃并记入 `shadow_plan_deadlines_missed`；若前台观察累计耗时超过墙钟时间的 **2%**，立即触发 `over_budget` 冷却跳过一个周期。

## 六、第二阶段：`auto` 可逆在线试跑与五道放行护栏

影子回放通过后，`auto` 模式不会直接永久改掉线上间隔，而是切过去跑一段可随时回滚的真实设备计时对比，全部五道护栏通过才保留。

[![auto 模式从基线准入、切入试跑、五道放行护栏到保留或立即回滚的完整流程](../../assets/ascend-dynamic-eplb-interval-tuning-design/03-auto-trial-state-machine.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/03-auto-trial-state-machine.svg)

*图 6　`auto` 在线试跑状态流转。任一护栏未通过，间隔立即恢复原值并在 `last_trial` 留下完整证据。*

线上对比最容易误判的情况，是试跑期间业务变轻，导致负载下降被错当成新间隔提速。比如基线期跑了 50 次短批（10 ms）和 50 次长批（30 ms），简单均值是 20 ms；试跑期短请求变多，跑了 80 次短批（10.5 ms）和 20 次长批（31 ms），简单均值降到 14.6 ms，表面看快了 27%，其实两种批次都变慢了。为了避开这种误判，[`compare_trial`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py#L462-L532) 只匹配**基线和试跑两边各出现至少 8 次**的相同 batch shape，按试跑期的频率（80 对 20）重算基线均值 `0.8 × 10 + 0.2 × 30 = 14.0 ms`（低于试跑的 14.6 ms），同时用最小公倍数 `lcm` 赋予精确整数权重算出同配比下的基线中位数和 P95（`_baseline_quantiles`），把这类假提速挡在外面。

[`timing.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py) 还处理了另外四个细节。

- **shape 匹配键与零同步采集。** shape 键包含执行模式、batch size、token 数、按 128 分桶的平均上下文长度以及 `can_run_graph`；`EXTEND / MIXED` 批次额外按每个请求的 `extend_seq_lens_cpu` 与 `extend_prefix_lens_cpu` 计算查询加权可见 key 桶（`visible_keys = Σ(q·p + q(q+1)/2)`），混部混合批另加 `mixed_prefill_reqs`。采样由 `ForwardSampler` 按 `stride = ceil(interval / 32)` 用确定性种子全卡对齐抖动步，前后打设备 `Event`，不在热路径调用 `synchronize()`；若 `seq_lens_sum` 不在 CPU 上，则在 start event 之前用 pinned memory 发 `non_blocking` 拷贝；遇到图捕获直接跳过采样与步数推进。
- **把真实 check 耗时摊进每一步。** 每次真实 `rebalance()` 取全卡 `all_reduce(MAX)` 墙钟耗时（跳过首次冷检查）。进入试跑后先跳过首个不完整周期（`periods == 0`），跑满 `max(4, ceil(minimum_forwards / interval))` 个完整周期，把总检查耗时按 `check_tax = trial.check_ms / (periods × interval)` 摊到每次 forward 上与基线对比。
- **路由分布重叠校验。** 基线和试跑按相同步频持续采样逻辑路由计数，通过 `routing_overlap` 计算归一化 `(source rank, layer, logical expert)` 分布的重叠度，低于 **0.75** 或缺失数据时直接回滚。
- **`RejectedTrial` 冷却防抖。** 候选若因 P95 退化或收益不足被拒，控制器会记住当时的 batch 占比与路由分布；只要后续流量与失败时两项重叠度都还在 0.75 以上，就暂不重复试跑同一候选。因覆盖率不足中止的试跑则不进冷却，等流量稳定可自动再试。

五道放行护栏的阈值如下。

| 护栏维度 | 放行条件 | 未通过时的处置 |
| --- | --- | --- |
| 1. 匹配覆盖率 | 匹配样本 ≥ 32，且基线与试跑匹配覆盖率均 ≥ **75%**（排除全空闲步，单 shape 两边各 ≥ 8） | `insufficient coverage` 回滚，不进冷却 |
| 2. 摊销净收益 | 计入单步 `check_tax` 后，摊销均值比与中位数比**均 `< 0.99`**（同时改善 > 1%） | `insufficient amortized gain` 回滚并记入 `RejectedTrial` |
| 3. 尾延迟保护 | 整体正常前向 P95 恶化 ≤ **2%**，且每个高频 shape（占比 ≥ 10% 且两边各 ≥ 20 样本）P95 恶化 ≤ 2% | `forward P95 regression` 回滚并记入 `RejectedTrial` |
| 4. 路由一致性 | 归一化 `(source rank, layer, logical expert)` 分布重叠度 `routing_overlap ≥ 0.75` | `routing mix changed` 或 `insufficient routing data` 回滚，原计时记入 `timing_outcome` |
| 5. 形态专属护栏 | 混部按 `prefill / decode / mixed` 分阶段核 P95（每阶段 ≥ 20 匹配、覆盖 ≥ 75%）且 `phase_mix_overlap ≥ 0.75`；PD Decode DPA 另核逐物理 rank 负载重叠 ≥ 0.75 与逐卡 P95 | 任一阶段或物理 rank 退化即直接回滚 |

## 七、底层数据通道：`IntervalWindow` 怎么控显存和归约开销

旧版 `_StatAccumulator` 每次 `dump_record` 会清空缓冲，且按物理槽位存储（中途换布局会混用不同布局的槽位计数），长窗口每次求和也要扫全量。非 `fixed` 模式下，[`IntervalWindow`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/window.py) 做了三项改动。

[![IntervalWindow 两项底层提速，对比 8 MiB 分块脏标记缓存求和与 8 行起批量累加的 Ascend 950DT 实测](../../assets/ascend-dynamic-eplb-interval-tuning-design/04-window-chunk-and-route-batching.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/04-window-chunk-and-route-batching.svg)

*图 7　`IntervalWindow` 的两项设备侧优化。上方分块缓存跳过未改动的历史块，下方批量累加把 32 行采样压到 62.15 µs。*

- **写入即折算逻辑专家，读取与导出不清空。** `append()` 在新布局安装前按当前 `physical_to_logical_map` 做 `scatter_add_`，以 `[layer, logical_expert]` 存入 `int32` 环形缓冲并推进 `samples_written`。之后无论外部导出 `snapshot()` 还是 manager 触发重平衡（本卡先求和再 `all_reduce`，见 [1000 条热度记录都要跨卡传吗](eplb-count-reduction-before-communication.md)），都不会清掉滚动历史，只靠 `generation` 标识外部 reset。
- **8 MiB 分块脏标记缓存求和（`sum_steps`）。** 环形缓冲按每块不超过 8 MiB 工作空间切成多个 chunk，维护 `int64` 块和 `_chunk_sums`。每次求和只根据 `samples_written - _summed_at` 重算被新写入覆写的脏块（支持环形回绕），干净块直接复用缓存，最后合并返回独立副本以免被外部 in-place `all_reduce` 改写。
- **路由采样双路径累加（`accumulate_samples`）。** 控制器在 `pending_route_rows` 最多攒 32 个仍存活的写序号，在最老行即将被覆盖、攒满 32 行或需要快照时 flush。不足 8 行直接逐行原地 `add_`；达到 8 行起，用 pinned host indices 非阻塞拷到 NPU，再一次 `index_select + sum(int64)` 完成，既防 `int32` 溢出又减少逐行 launch 开销。

## 八、混部 vs PD 分离护栏与多卡控制面

[![混部服务的分阶段护栏、PD 分离的独立调优与逐物理 rank 护栏，以及每 32 步多卡控制面同步](../../assets/ascend-dynamic-eplb-interval-tuning-design/05-colocated-vs-pd-and-control-plane.svg)](../../assets/ascend-dynamic-eplb-interval-tuning-design/05-colocated-vs-pd-and-control-plane.svg)

*图 8　混部与 PD 分离的差异化护栏，以及多卡控制面的确定性同步边界。*

**混部服务（`--disaggregation-mode null`）** 同时承载 Prefill、Decode 和 Mixed，因此短试跑下限提高到 `3 × 20 = 60` 步，并在 `last_trial.by_phase` 里对每个出现过的阶段独立核查 P95 与 75% 覆盖率，避免“Prefill 变快掩盖 Decode 变慢”。针对 Attention DP 下纯解码批借道单 token `EXTEND` 图执行的情况，[`forward_batch_info.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/model_executor/forward_batch_info.py#L1035-L1055) 为 NPU 补全了 `mixed_prefill_reqs` 字段，当 `EXTEND` 批次的 `mixed_prefill_reqs == 0` 时归类进 `decode` 阶段核算尾延迟，同时在 shape 键里保留真实 `EXTEND` 执行模式。

**PD 分离服务（`prefill / decode`）** 中两端各自独立运行控制器。若检测到 Ascend 910C 上 DeepSeek-V4（256 路由专家、`modelslim`、`ep_size == attn_dp_size == 16`、16 冗余专家）且未显式指定间隔，[`config.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py#L80-L101) 自动从 P 端 `50/50`、D 端 `4000/1000` 起步。D 端开启 Attention DP（`attn_dp_size == ep_size`）时，不同 replica 收到局部 batch 的顺序可能互换，因此 [`_summarize`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py#L370-L377) 对全解码步的全局 shape 排序以提升匹配率，同时保留物理 rank 维度的 `by_rank` 窗口检查逐卡负载重叠度（≥ 0.75）与逐卡 P95，防止排序掩盖单卡退化（提交 `332890b57a`）。

**运行时观测与热切控制面** 通过 `/server_info` 和 `/set_internal_state` 暴露。`SetInternalStateReq` 新增独立的类型字段 `eplb_interval`（`EplbIntervalUpdate`），与数值型 `server_args` 互斥隔离。管理员发完热切命令后，通过回读 `effective_interval` 和 `applied_at_step` 确认已经在共享边界（至多间隔 `min(W, 32)` 步）全卡生效；重复发送当前策略且不带数字不会打断正在运行的试跑，切换策略不带数字则会安全恢复上次确认的间隔。

```bash
# 查看控制器实时状态、推荐值与上次试跑证据
curl -fsS http://localhost:30000/server_info | jq '.internal_states[].eplb_interval'

# 不停服临时锁定间隔为 128（恢复自动调优时把 policy 改回 auto 且省略 interval）
curl -fsS -X POST http://localhost:30000/set_internal_state \
  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"eplb_interval":{"policy":"fixed","interval":128}}'
```

## 九、给评审人的安全护栏核对表

对照 PR 审代码时，可以按下面六类常见线上风险核对各自的处理逻辑。

| 线上风险场景 | 代码里的保护机制 | 源码定位 |
| --- | --- | --- |
| 多卡在不同步数收到热切或窗口未就绪导致死锁 | 仅 rank 0 存 `pending`，每 `min(W, 32)` 步 `broadcast` 同步；就绪度、回放状态、实装一致性全走全卡 CPU `all_reduce(MIN)` | [`controller.py` `_apply_pending` / `_ready_for_live_check`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/controller.py#L264-L297) |
| 捕图期间的假步污染统计或推乱步数 | `track_forward` 内检查 `_is_model_capture_mode()`，为真时直接执行前向并跳过采样、`on_forward_pass_end()` 与 `_StatAccumulator.append()` | [`controller.py` `track_forward`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/controller.py#L197-L204)、[`model_runner.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/model_executor/model_runner.py#L2049-L2104) |
| 采样在热路径插入设备同步气泡 | 前向只打 `Event`，汇总时才 `end.query()`；设备侧 `seq_lens` 在 start event 前用 pinned `non_blocking` 拷贝；路由批量索引同样 pinned `non_blocking` | [`timing.py` `_capture_batch_shape`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py#L290-L307)、[`window.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/window.py#L86-L91) |
| 后台规划超时或前台观察过慢拖垮推理 | `ShadowPlanner` 单线程 CPU 跑并设 `BoundedSemaphore(1)`，超时全卡投 `LATE` 丢弃；前台观察超墙钟 2% 触发 `over_budget` 冷却 | [`planner.py`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/planner.py#L51-L108)、[`controller.py` `_observe`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/controller.py#L356-L363) |
| 流量变轻或热点漂移造成假提速 | 强制同 shape 匹配（两边各 ≥ 8 且覆盖 ≥ 75%）并按试跑频率 `lcm` 加权重算基线分位数；叠加 `routing_overlap ≥ 0.75` | [`timing.py` `compare_trial` / `routing_overlap`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/timing.py#L394-L532) |
| 试跑失败后反复试跑—回滚形成抖动 | `P95_REGRESSION` / `INSUFFICIENT_GAIN` 记入 `RejectedTrial`，相似 batch 与路由分布（双 ≥ 0.75）下暂不重试；支持人工 `/set_internal_state` 锁定 | [`controller.py` `_try_start_trial`](https://github.com/sgl-project/sglang/blob/7db92584b827ba8f00c2ccb5076beaa6312c57f5/python/sglang/srt/hardware_backend/npu/eplb_interval/controller.py#L394-L426) |

## 十、实测数据明细与待补验证边界

### 1. 最新提交 `8f385c62655d` / `7db92584b8` 的正确性覆盖

合入上游 `476de359188a` 并保留 NPU EPLB 与 MLU 混合批 `mixed_prefill_reqs` 元数据后，更新分支通过了 **44 项本地 CPU 与两卡 Gloo 测试（含 107 个子测试）**，覆盖参数解析、三臂回放、在线试跑与回滚、环形缓冲回绕、逐 rank 逻辑路由统计以及 `ForwardBatch` 元数据。设备侧通过了三类数值等价探针，单卡 NPU 探针跨布局切换、回绕、重置和超 `int32` 计数与 CPU `int64` 参考逐元素一致；八卡滚动窗口探针在 Gloo reduce 与 HCCL all-reduce 后与原实现一致；路由批量累加探针与 CPU 逐元素一致。

### 2. 组件微基准：分块滚动窗口求和

在 Ascend 950DT 上对比 `73a0f2ea0` 与 `7b82bdd2b`，使用 DeepSeek-V4.1 形状合成计数（40 层、384 逻辑专家、392 物理槽位），取 8 次成对测量中最慢 rank 的中位数。1,000 步窗口的块缓存每 rank 仅额外占 **1.76 MiB**。

| 窗口大小（forwards） | 每次新增行数 | 求和 + 拷主机 + Gloo reduce（ms，前 / 后） | 求和 + HCCL all-reduce（ms，前 / 后） |
| ---: | ---: | ---: | ---: |
| 1,000 | 64 | 1.194 / 0.913 | 0.767 / 0.505 |
| 1,000 | 500 | 1.141 / 0.980 | 0.799 / 0.602 |
| 1,000 | 1,000 | 1.143 / 1.050 | 0.773 / 0.662 |
| 4,000 | 64 | 1.902 / 0.932 | 1.554 / 0.531 |

### 3. 组件微基准：路由样本批量累加

在单张 Ascend 950DT 上对 `a14c06c9a` 生产累加器（当前合并提交源码未改动）测 128 行环形缓冲跨边界写入，形状 `[40, 384]` `int32`，取 9 次成对测量中位数。4 行到 8 行之间出现明显交叉，因此阈值定在 **8 行**。

| 累加行数 | 逐行原地累加（µs） | Gather + int64 批量求和（µs） | PR 实际选用路径 |
| ---: | ---: | ---: | --- |
| 1 | 8.76 | 10.59 | 逐行 |
| 4 | 31.42 | 34.39 | 逐行 |
| 8 | 62.47 | 48.72 | 批量 |
| 16 | 124.62 | 53.00 | 批量 |
| 32 | 248.26 | 62.15 | 批量 |

### 4. 早期提交的请求级探针与待补验证

**第一组（提交 `69bb0281d`）** 在八卡 Ascend 950DT 混部服务上跑 DeepSeek-V4.1-Flash（TP=EP=8、Attention DP=8、静态 DeepEP、64 步窗口、DSpark 4 草稿槽位），同一服务并发 32 连续跑相同的 384 条零缓存预分词请求（输入 1,024 / 2,048 / 4,096，输出 256 / 384 / 512）。

| 固定间隔 | 输出吞吐（tok/s） | 平均 TTFT（s） | 均值 / P95 TPOT（ms） | 平均 E2E（s） | 检查次数 / 总检查耗时（s） | DSpark AL / 草稿槽接受率 | 正确 / 提议槽位 / 验证步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 569.6 | 8.70 | 28.90 / 45.20 | 19.64 | 47 / 75.0 | 3.263 / 56.74% | 102,560 / 180,764 / 45,191 |
| 128 | 661.7 | 8.08 | 25.30 / 40.42 | 17.66 | 23 / 35.8 | 3.257 / 56.55% | 102,416 / 181,108 / 45,277 |
| 切回 64 | 547.1 | 9.43 | 28.95 / 46.15 | 20.49 | 49 / 77.9 | 3.271 / 56.92% | 102,645 / 180,328 / 45,082 |

**第二组（提交 `9c5a0d200` 与 `a4520c102`）** 验证了 `auto` 自动试跑、回滚与拒试护栏。单 Attention DP rank 上发 64 输入 / 16 输出（每条独立 cache salt）时，`9c5a0d200` 把 32 试改成 64 后，因四个周期只采到 12 条 Prefill（低于混部每阶段 20 条门槛）主动回滚；补密采样后的 `a4520c102` 两侧各匹配 256 条（各含 22 条 Prefill），最终保留 64，均摊检查开销从 **77.42 降到 40.92 ms/forward**，计入检查开销的前向均值耗时下降 **31.1%**，Decode P95 从 23.18 变为 23.12 ms，Prefill P95 从 229.90 变为 228.30 ms，汇总 P95 上升 1.38%（在 2% 护栏内）。另一场 160 请求并发 16 的混合负载里，可重复 shape 样本仅 68 / 256（低于门槛 192），`auto` 没有启动试跑。

**待补齐项。** 当前最新提交 `7db92584b8` 的同负载服务对照，以及 PD 分离双端独立调优的端到端验收仍有待补测；灰度落地建议先用 `--eplb-interval-policy recommend` 观察线上推荐值与 `shadow_plan_deadlines_missed`，确认稳定后再切 `auto`。

## 相关文章

- 想补齐 P 端与 D 端步数、时间尺度和回本账的背景知识，先看 [P 端和 D 端，为什么不能照抄同一套 EPLB 参数？](eplb-prefill-decode-parameter-design.md)。
- 想了解单次检查为什么未必触发权重搬运以及热点过期链条，可对照 [到了更新间隔，为什么不一定要搬专家？](../distributed/eplb-skip-unnecessary-migration.md) 和 [动态负载均衡会不会追着旧热点跑？](dynamic-eplb-stale-hotspots.md)。
- 想深入看统计归约前本卡求和的通信收益分析，可继续读 [1000 条热度记录都要跨卡传吗？先看 EPLB 算法最后用了什么](eplb-count-reduction-before-communication.md)，完整系列索引见 [EPLB 专题](../distributed/eplb-study-guide.md)。

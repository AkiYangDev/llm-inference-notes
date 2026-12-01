# SGLang 动态 EPLB 实战使用与参数配置指南：什么时候该开、每个参数怎么配、不同场景怎么抄作业？

在 MoE 大模型线上部署里，很多人听说开启动态 EPLB（Expert Parallelism Load Balancer）能消灭热点慢卡、拉高吞吐，于是直接在启动脚本里随手加了个 `--enable-eplb`。结果一压测，发现事情完全不像想象中那么简单：有的场景吞吐涨了 **29.4%**，有的场景反而因为检查太勤、光重平衡就白白烧掉 **75 秒**，甚至因为冗余副本吃掉太多显存把 KV Cache 并发打穿。

动态 EPLB 不是一个“开了就稳赚”的魔法开关，而是一套需要**对齐业务热点节奏、硬件拓扑和显存预算**的在线调节系统。

本文结合 `AkiYangDev` 在 `sgl-project/sglang` 上推进的动态 EPLB 系列 PR（已合入主线提交 `sgl-project/sglang@6c29aa5954a0dab3c2f8a23835fabda5d759947d` 及间隔自适应演进提交 `sgl-project/sglang@663050a651e8b03da509c6355747b79c671760f2`），把“什么时候该开、每个参数怎么配、不同场景怎么直接套模板、上线怎么灰度排雷”一次讲透。

在展开配置前，先把这批 PR 的合入状态划清边界：**截至目前，只有 `#47574` 与 `#49701` 两个 PR 已合入 `sgl-project/sglang` 主线（开箱即用）**；其余三个高阶特性 PR（`#53290`、`#50784`、`#50517`）仍处于上游评审演进中、尚未合入主线，需要拉取对应分支或等待合入后使用：

```mermaid
flowchart LR
    P1["PR #47574（已合入）<br/>Ascend 动态 EPLB 端到端打通<br/>Valid-TopK 统计 + 图地址保活"] --> P2["PR #49701（已合入）<br/>物理字节原位迁移（去 NZ->ND 中转）<br/>复用 TP 组省显存 + 隔离 Draft 污染"]
    P2 --> P3["PR #53290（演进中）<br/>检查间隔自调 recommend / auto<br/>解除 I>=W + 不停服热切"]
    P2 --> P4["PR #50784（演进中）<br/>异步后台 HCCL P2P 分层搬运<br/>--eplb-async-rebalance"]
    P2 --> P5["PR #50517（演进中）<br/>NPU LPLB 批内副本分流<br/>--ep-dispatch-algorithm lp"]
```

## 一、先别急着开：5 个问题判断你的业务值不值得开动态 EPLB

开动态 EPLB 之前，先问自己五个问题。只要前三条有一条答“否”，开动态 EPLB 往往赚不回迁移成本。

```mermaid
flowchart TD
    Q1{"1. 是 MoE 模型且开启了 EP > 1 吗？"}
    Q1 -->|"否"| NO1["不需要 EPLB"]
    Q1 -->|"是"| Q2{"2. Profiling 里 MoE 计算+通信占比 > 20%<br/>且存在明显卡间热点倾斜吗？"}
    Q2 -->|"否（例如超长上下文里 Attention 占 80%）"| NO2["收益上限极低，先优化 Attention"]
    Q2 -->|"是"| Q3{"3. 显存还有余量放 8-16 个冗余槽位<br/>且不会挤爆 KV Cache 触发抢占吗？"}
    Q3 -->|"否"| NO3["先控显存或改用 0 冗余纯重排"]
    Q3 -->|"是"| Q4{"4. 业务热点分布长期稳定，<br/>还是随租户/任务/时段漂移？"}
    Q4 -->|"长期稳定（如固定单一场景）"| STATIC["优先静态 EPLB<br/>零运行时迁移停顿"]
    Q4 -->|"热点会漂移 / 多业务混跑"| DYN["开启动态 EPLB<br/>按 P/D 或混部节奏精细配参"]
```

用一句话总结准入门槛：**只有当 MoE 确实是端到端瓶颈、各卡负载倾斜明显、显存兜得住冗余副本，且热点会随时间变化时，动态 EPLB 才能把账算赢。** 如果你的业务是固定 Prompt 模板的单一场景，离线导出一份热度表直接配静态布局（`--init-expert-location` + `--ep-dispatch-algorithm static`）往往比动态迁移更稳、零额外停顿。

## 二、核心参数全景速查：分成 4 组彻底搞懂联动关系

SGLang 里和动态 EPLB 相关的参数有十来个，平铺着背极容易混。按它们在运行时起作用的先后顺序，拆成 **4 组** 就能一眼看清全貌：

```mermaid
flowchart LR
    A["分组 A：总开关与槽位布局<br/>--enable-eplb<br/>--ep-num-redundant-experts<br/>--init-expert-location"] --> B["分组 B：时间节奏双核心<br/>I: --eplb-rebalance-num-iterations<br/>W: --expert-distribution-recorder-buffer-size<br/>--expert-distribution-recorder-mode stat"]
    B --> C["分组 C：跳过门槛与日志<br/>--expert-balancedness-report-mode<br/>--eplb-min-rebalancing-utilization-threshold"]
    C --> D["分组 D：高阶演进开关<br/>#53290 --eplb-interval-policy<br/>#50784 --eplb-async-rebalance<br/>#50517 --ep-dispatch-algorithm lp"]
```

### 2.1 最关键的一组联动：`I`（检查间隔）与 `W`（统计窗口）

90% 的调参翻车都出在 `I` 和 `W` 的单位和联动关系上。

- **`I` 对应 `--eplb-rebalance-num-iterations`**，单位是 **Manager 推进的 target forward 次数**，不是客户端请求数，也不是输出 token 数。它只管一件事：**每隔多少步来检查一次要不要重平衡。**
- **`W` 对应 `--expert-distribution-recorder-buffer-size`**，单位同样是统计环形缓冲的记录条数。它只管一件事：**触发检查的那一刻，规划器回头看最近多少步的路由历史。**

主线代码里有一条新手极容易踩的隐形规则：**默认要求 `I ≥ W`，而且如果你只写了 `I`、没显式写 `W`，参数解析器会自动把 `W` 设成等于 `I`。**

看下面这张时间轴，就能明白 `I4000 / W1000` 和 `I4000 / W4000` 差在哪：

```mermaid
flowchart LR
    subgraph Case1["I=4000, W=1000（显式写清两个参数）"]
        direction LR
        A1["第 1..3000 步<br/>写入后被滚动覆盖"] --> A2["第 3001..4000 步<br/>留在环形缓冲里（新鲜历史）"] --> A3["第 4000 步触发检查<br/>用最近 1000 步规划布局"]
    end
    subgraph Case2["只写 I=4000（忘写 W -> 默认 W=4000）"]
        direction LR
        B1["第 1..4000 步全部堆在一起<br/>旧热点把新热点稀释掉"] --> B2["第 4000 步触发检查<br/>规划出的布局慢半拍"]
    end
```

简而言之，**`I` 决定多频繁付一次迁移检查的开销，`W` 决定历史样本的新鲜度与抗抖动能力**。想少检查但只看近期热点，两个参数必须同时显式写出。而在 [PR #53290](https://github.com/sgl-project/sglang/pull/53290) 的 `recommend / auto` 模式下，底层换用 `IntervalWindow` 解耦读写，进一步打破了 `I ≥ W` 的限制（允许例如每 25 步检查一次最近 50 步的历史）。

### 2.2 全参数实战速查表

| 参数名 | 所属状态 | 典型取值 / 推荐起点 | 核心作用 | 最容易踩的坑 |
| :--- | :--- | :--- | :--- | :--- |
| `--enable-eplb` | 主线可用（`#47574` / `#49701`） | 开关 | 开启动态专家负载均衡 | 仅支持 MoE 且需配合有效 EP 拓扑 |
| `--ep-num-redundant-experts` | 主线可用 | 8 或 16（视每层专家数与显存定） | 全层额外预留的物理冗余专家槽位数 | 堆太大直接挤掉 KV Cache 并发，反而掉吞吐 |
| `--init-expert-location` | 主线可用 | 离线生成的 JSON 布局路径 | 指定启动时的初始专家物理摆放（可静态用，也可作动态起点） | 与实际卡数、冗余数不匹配会启动失败 |
| `--eplb-rebalance-num-iterations` | 主线可用 | P 端 `50` 左右；D 端 `1000–4000`；混部 `64–256` | 检查间隔 `I`（按 forward 步数计） | 设太小把时间烧在搬运上；设太大长期承受偏斜 |
| `--expert-distribution-recorder-mode` | 主线可用 | `stat`（动态 EPLB 常规模式） | 选择专家分布统计记录模式 | 与统计缓冲大小配套使用 |
| `--expert-distribution-recorder-buffer-size` | 主线可用 | P 端 `50`；D 端 `1000` | 滚动统计窗口 `W` | 不显式传时会默认等于 `I` |
| `--expert-balancedness-report-mode` | 主线可用 | `server_log`（默认 `off`） | 开启均衡度评分历史采集并写日志 | 不开此项，下面的跳过阈值拿不到评分会静默失效 |
| `--eplb-min-rebalancing-utilization-threshold` | 主线可用 | `0.85–0.92`（默认 `1.0` 关闭） | 当前均衡度高于该阈值时跳过本轮搬运 | 只改阈值不开 report mode 不生效 |
| `--eplb-interval-policy` | PR `#53290`（演进中） | `fixed`（默认）/ `recommend` / `auto` | 在线三臂影子回放推荐间隔、带护栏自动试跑与不停服热切 | 按 `fixed` 启动不会创建控制器，无法运行期热切 |
| `--eplb-async-rebalance` | PR `#50784`（演进中） | 开关（需配 `--weight-cache-mode off`） | 独立迁移流 + HCCL P2P 后台逐层搬运，前台继续推理 | 必须关闭 weight cache，因原位覆盖本地专家槽位 |
| `--ep-dispatch-algorithm` | 主线 `static/dynamic`；`lp` 在 `#50517` | `static` / `dynamic` / `lp` | 控制多副本时的路由分流策略（`lp` 为 LPLB 线性规划分流） | 长 Decode 场景下启用 `lp` 需实测验证求解开销是否回本 |

## 三、四大真实场景怎么直接“抄作业”？

不同部署形态下，单步 forward 的耗时和热点变化速度天差地别。下面按最常见的四种生产场景，给出可以直接落地的参数起点和调优思路。

```mermaid
flowchart TD
    SC["先确认你的部署形态"]
    SC --> S1["场景 1：PD 分离 · P 节点<br/>起点：I=50, W=50, 冗余 8-16<br/>单步重、热点切换快"]
    SC --> S2["场景 2：PD 分离 · D 节点<br/>起点：I=4000, W=1000, 冗余 16<br/>单步轻、防高频搬运拖垮 TPOT"]
    SC --> S3["场景 3：PD 混部 / 波动流量<br/>配合 #53290：先 recommend 再 auto<br/>必要时 /set_internal_state 热切"]
    SC --> S4["场景 4：极稳单一业务 / 极怕停顿<br/>稳态用静态布局；怕停顿试用 #50784 异步搬运"]
```

### 场景 1：PD 分离 · Prefill 节点（重单步，适合小 `I` / 小 `W`）

Prefill 阶段每一步都要吃进成千上万个输入 token（例如单步耗时 60–100 ms），热点切换节奏快，而且一旦布局拉平，单步就能省下可观的计算时间。

在 Ascend 910C 上跑 DeepSeek-V4-Flash PD 分离的经验起点是 **P 端 `I50 / W50`**（按 80 ms/步估算，大约每 4 秒检查一次最近 4 秒的路由）：

```bash
# 在已有 P 节点启动命令后追加
--enable-eplb \
--ep-num-redundant-experts 16 \
--eplb-rebalance-num-iterations 50 \
--expert-distribution-recorder-mode stat \
--expert-distribution-recorder-buffer-size 50 \
--expert-balancedness-report-mode server_log \
--eplb-min-rebalancing-utilization-threshold 0.90
```

注意一个联动细节：如果你之后调大了 P 端的 `chunked_prefill_size`，单步变重、同样时间内推进的步数会变少，此时 `I=50` 对应的实际墙钟间隔会自动拉长，调完 chunk 后要顺手复查一次实际检查频率。

### 场景 2：PD 分离 · Decode 节点（轻单步，必须大 `I` 配小 `W`）

Decode 阶段每次前向只推进少量输出 token，单步很轻，但一次同步重平衡要走统计归约和跨卡 P2P 搬运（可能花掉几百毫秒到 1.5 秒）。如果照抄 P 端的 `I=50`，D 端每两秒停下来搬一次权重，吞吐和 TPOT 会直接崩盘。

D 端的经典实战起点是 **`I4000 / W1000`**（检查间隔拉长到 4000 步摊薄迁移成本，但检查时只看最近 1000 步新鲜热点，避免被几分钟前的老请求带偏）：

```bash
# 在已有 D 节点启动命令后追加
--enable-eplb \
--ep-num-redundant-experts 16 \
--eplb-rebalance-num-iterations 4000 \
--expert-distribution-recorder-mode stat \
--expert-distribution-recorder-buffer-size 1000 \
--expert-balancedness-report-mode server_log \
--eplb-min-rebalancing-utilization-threshold 0.90
```

如果 D 端同时开启了 DSpark 投机解码，请确认代码已包含已合入的 [PR #49701](https://github.com/sgl-project/sglang/pull/49701)（它隔离了 NPU Draft 图预热与捕获期间的统计回调，防止零记录挤占 `W=1000` 窗口）。

### 场景 3：PD 混部（Colocated）或流量起伏大，用 PR #53290 的 `recommend → auto` 三步法

在 PD 混部机器上，Prefill 和 Decode 共用一套专家布局和同一个 `I`，写死一个数字几乎不可能同时兼顾高低并发。在八卡 Ascend 950DT 混部实测里，仅仅把 `I` 从 64 调到 128，累计检查耗时就从 **75.0 秒降到 35.8 秒（-52.3%）**，吞吐直接涨了 **16.2%**；在八卡 PD 分离 D 端启用 `auto` 自动试跑并保留 `D128` 后，中位输出吞吐更是从 **217.65 升到 281.66 tok/s（+29.4%）**。

如果你所在的分支合入了 [PR #53290](https://github.com/sgl-project/sglang/pull/53290)，强烈建议按 **`recommend → auto → 按需热切 fixed`** 三步稳妥上线：

```bash
# 第一步（灰度首发）：零侵入观测，不改动线上实际间隔，也不引入前向设备 Event 采样开销
--enable-eplb \
--ep-num-redundant-experts 16 \
--eplb-rebalance-num-iterations 128 \
--expert-distribution-recorder-mode stat \
--expert-distribution-recorder-buffer-size 128 \
--eplb-interval-policy recommend
```

跑过一个业务周期后，查询 `/server_info` 里 `internal_states[].eplb_interval` 的 `recommended_interval`、`reason` 和 `shadow_plan_deadlines_missed`（确认 rank 0 后台规划没有频繁超期）。确认平稳后，无需重启服务、不清空 KV Cache，直接通过 `/set_internal_state` 热切到 `auto` 或锁定指定间隔：

```json
{
  "eplb_interval": {
    "policy": "auto"
  }
}
```

大促或压测期间需要人工锁死间隔时，同样一条热切即可在至多 `min(W, 32)` 步内全卡同步生效：

```json
{
  "eplb_interval": {
    "policy": "fixed",
    "interval": 128
  }
}
```

### 场景 4：同步搬运停顿敏感（PR #50784 异步迁移）与极稳业务（静态 EPLB）

如果你的业务对单次同步重平衡造成的 1 秒级尾延迟毛刺极其敏感，可以关注并试用 [PR #50784](https://github.com/sgl-project/sglang/pull/50784) 的异步后台搬运路径：

```bash
# PR #50784 异步后台逐层搬运，必须显式关闭 weight-cache-mode
--enable-eplb \
--eplb-async-rebalance \
--weight-cache-mode off \
--ep-num-redundant-experts 16 \
--eplb-rebalance-num-iterations 1000 \
--expert-distribution-recorder-mode stat \
--expert-distribution-recorder-buffer-size 1000
```

它会用独立迁移流配合 HCCL P2P 在后台逐层把新专家搬进 staging 缓冲，前台推理继续用旧布局服务，等全卡投票确认就绪后再原位切入，同时保持捕获图指针地址不变。

反过来，如果线上流量高度稳定、连着跑几天热点专家几乎不换人，直接把采集到的热点导成 JSON，走静态布局（`--init-expert-location <path.json> --ep-dispatch-algorithm static`）省掉全部动态检查，往往就是最优解。

## 四、上线灰度与验收标准流程：四步稳稳把收益落袋

动态 EPLB 涉及显存、图地址、跨卡通信和路由映射四条敏感路径，千万不要“改完参数看一眼日志没报错就直接全量推生产”。推荐严格走完这四步：

```mermaid
flowchart LR
    S1["1. 基线锁定（OFF）<br/>固定模型/并发/KV 水位<br/>测清基线吞吐与 TPOT"] --> S2["2. 影子观测<br/>开 stat 或 recommend<br/>确认有热点且规划不超时"] --> S3["3. 单步收益 + 精度核验<br/>核对物理字节图回放正常<br/>确认无精度/GSM8K 退化"] --> S4["4. 全流量 OFF vs ON<br/>同口径对比吞吐/P95 TPOT<br/>核对实际更新次数与总耗时"]
```

重点盯住三个验收红线：
1. 确认迁移真的触发且生效了。参数写进启动命令不等于真的搬了权重，日志里要数清实际布局变化次数、单轮 update 墙钟耗时和累计检查占比。
2. 确认显存没有被通信组或冗余槽位悄悄吃干。在 [PR #49701](https://github.com/sgl-project/sglang/pull/49701) 之后，当 TP 覆盖 WORLD 时 EPLB 会复用 TP 设备通信组，避免额外拉起默认 WORLD 吃掉几个 GiB 显存；上线前仍需核对开启前后可用 KV Cache 页数，防止高并发下触发 Preemption。
3. 吞吐和 TPOT 放在同一张表里看。开启 EPLB 后，如果 P 端吞吐变高、灌进 D 端的有效并发变大，可能出现“整机输出吞吐涨了、平均 TPOT 反而略升”的现象（详见 [平均 TPOT 变差了，吞吐却提高了](../performance/tpot-worse-throughput-better.md)），一定要结合实际并发和延迟 SLA 红线一起判胜负。

## 五、实战里最容易踩的 5 个配置大坑

把平时排障和评审里反复撞见的 5 个坑做成速查树，遇到异常直接对号入座：

```mermaid
flowchart TD
    ERR["开启动态 EPLB 后现象异常"]
    ERR --> E1["设了 threshold 但一直还在搬运"] --> F1["忘了开 --expert-balancedness-report-mode server_log<br/>导致评分导出为 None"]
    ERR --> E2["调大了 I，新布局却总像慢半拍"] --> F2["忘写 W（buffer-size）导致默认 W=I<br/>旧热点稀释了近期热点"]
    ERR --> E3["开了 EPLB 吞吐反而掉了一截"] --> F3["I 设太小检查耗时过高，或冗余专家挤爆了 KV 显存<br/>也可能是 MoE 占比本就不高"]
    ERR --> E4["发 /set_internal_state 热切返回 updated=False"] --> F4["启动时用了默认 fixed，未创建 IntervalController<br/>应以 recommend 启动再锁定 fixed"]
    ERR --> E5["开 --eplb-async-rebalance 启动或运行报错"] --> F5["漏配 --weight-cache-mode off<br/>与原位覆写专家槽位冲突"]
```

再补充一条很容易忽略的运维习惯：如果你打算在运行期根据大促或昼夜流量切换间隔，**启动时不要用默认 `fixed`，而是先用 `--eplb-interval-policy recommend` 起服**，再通过 `/set_internal_state` 下发 `fixed` 锁住初始值。这样底层控制器和 `IntervalWindow` 始终在线，随时能零重启、不清 KV 地在 `fixed / recommend / auto` 之间自由切换。

## 六、延伸阅读与相关 PR 直达

如果想顺着这份实战指南继续深挖背后的源码实现、数学手算和实测证据，可以按需查阅：

- 想先建立零基础图解直觉与全局坐标，先看 [什么是 EPLB 和动态 EPLB？MoE 专家负载均衡入门指南](what-is-eplb-and-dynamic-eplb.md)，再随时查阅 [EPLB 专题总导读（35 篇全索引）](eplb-study-guide.md)。
- 想深挖为什么 P 端和 D 端不能照抄同一套 `I / W`，阅读 [P 端和 D 端，为什么不能照抄同一套 EPLB 参数？](../performance/eplb-prefill-decode-parameter-design.md) 与 [到了更新间隔，为什么不一定要搬专家？](eplb-skip-unnecessary-migration.md)。
- 想看 PR #53290 间隔自适应的完整设计、五道护栏与实测数据，直接读 [Ascend 动态 EPLB 间隔怎么自动调？PR #53290 设计与实现拆解](../performance/ascend-dynamic-eplb-interval-tuning-design.md)。
- 核算显存预算、收益上限与正确性验收，参考 [多放一份专家，还是多留一点 KV Cache？](../performance/eplb-expert-kv-memory-budget.md)、[EPLB 的收益上限在哪？](../performance/eplb-speedup-upper-bound.md) 与 [权重搬完没报错，怎样证明模型还在算对的东西？](../performance/eplb-weight-migration-correctness.md)。
- 需要对照上游 PR 源码细节，可以直接查看已合入的 [PR #47574（Ascend 动态 EPLB 打通）](https://github.com/sgl-project/sglang/pull/47574) 与 [PR #49701（物理字节迁移与 TP 组复用）](https://github.com/sgl-project/sglang/pull/49701)，以及演进中的 [PR #53290（检查间隔自适应与热切）](https://github.com/sgl-project/sglang/pull/53290)、[PR #50784（异步 HCCL P2P 迁移）](https://github.com/sgl-project/sglang/pull/50784) 和 [PR #50517（NPU LPLB 协同）](https://github.com/sgl-project/sglang/pull/50517)。

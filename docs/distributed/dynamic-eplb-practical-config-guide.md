# SGLang Ascend NPU 动态 EPLB 使用与全参数指南

在昇腾 NPU 上部署 DeepSeek 这类 MoE 大模型时，如果监控里能看到个别 EP rank 明显比其他卡忙、直接拖慢整步前向，就可以开 **动态 EPLB（Expert Parallelism Load Balancer）**，让引擎按近期路由热度周期性重排专家槽位。下面直接把最常用的几套启动命令放在最前面，紧接着列出 SGLang NPU 当前支持的全部 11 个 EPLB CLI 选项与 5 个排查环境变量，逐个说明含义、默认值和踩坑边界。

<details markdown="1">
<summary>源码与 PR 基线说明</summary>

本文主线参数、默认值与 NPU 校验逻辑核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14`（涵盖已合入的 [#47574](https://github.com/sgl-project/sglang/pull/47574) 与 [#49701](https://github.com/sgl-project/sglang/pull/49701)），并保留了 `Ascend/sglang@fdb172c40842712a5f235b9f0d18f332cf2737b6` 的 NPU 同步路径对照。文末单列的三项进阶特性（`#53290`、`#50784`、`#50517`）仍处于评审分支阶段，默认主线镜像未合入。

</details>

<div id="_1" class="section-alias" aria-hidden="true"></div>

## 直接抄作业，四套 Ascend NPU 启动命令

把下面对应场景的参数片段直接追加到你现有的 `sglang.launch_server` 启动命令里即可。以下示例均以 **DeepSeek-V4 / V4.1 MoE（每层 256 或 384 个逻辑专家）、Ascend 910C 16 卡（TP16 / EP16）** 为例；换了卡数或专家数时，记得先按 `(逻辑专家数 + R) % EP == 0` 重新算 `--ep-num-redundant-experts`。

### 最小可用配置（先跑通一次动态更新）

不确定业务热点变化有多快时，用这组最小参数先跑通一次真实搬运，同时打开搬运日志环境变量观察耗时与变更槽位：

```bash
SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS=1 \
SGLANG_LOG_EXPERT_LOCATION_METADATA=1 \
python3 -m sglang.launch_server \
  ... \
  --enable-eplb \
  --ep-num-redundant-experts 16 \
  --eplb-rebalance-num-iterations 1000 \
  --expert-distribution-recorder-buffer-size 1000
```

未手填 `--expert-distribution-recorder-mode` 时会自动解析为 `stat`；在有 A2A 后端（如 DeepEP / `ascend_ops`）时，`--ep-dispatch-algorithm` 会自动解析为 `static`；`--eplb-algorithm` 默认 `auto`。

### PD 分离 · Prefill 节点（快跟热点，起点 `I50 / W50`）

Prefill 单步耗时较长（假设约 80 ms），步数推进慢但单步吞吐 token 多，检查间隔要设得短一些（50 步约 4 秒查一次，不含导出、求解与搬运时间）：

```bash
--enable-eplb \
--ep-num-redundant-experts 16 \
--expert-distribution-recorder-mode stat \
--eplb-rebalance-num-iterations 50 \
--expert-distribution-recorder-buffer-size 50
```

### PD 分离 · Decode 节点（低频检查配短窗口，起点 `I4000 / W1000`）

Decode 单步快（假设一次 target 前向约 35 ms），检查太密会反复打断稳态尾延迟；用长间隔配短窗口（4,000 步约 140 秒查一次，每次规划只用最后 1,000 步约 35 秒的近期热点）是 [同配置配对实验](../performance/dynamic-eplb-decode-benefit-measurement.md) 验证过的起点：

```bash
--enable-eplb \
--ep-num-redundant-experts 16 \
--expert-distribution-recorder-mode stat \
--eplb-rebalance-num-iterations 4000 \
--expert-distribution-recorder-buffer-size 1000
```

### 热点长期稳定时只采集并加载静态布局

如果线上流量分布长期不变，没必要一直在线搬权重。先不开 `--enable-eplb`，只采路由分布落盘生成布局文件，后续直接用 `--init-expert-location` 静态加载：

```bash
# 第一步：采集路由计数（不搬权重）
SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/eplb_dump \
python3 -m sglang.launch_server \
  ... \
  --expert-distribution-recorder-mode per_pass \
  --expert-distribution-recorder-buffer-size -1

# 第二步：生产加载离线算好的静态布局（支持 .pt 文件路径或 JSON 字符串）
python3 -m sglang.launch_server \
  ... \
  --ep-num-redundant-experts 16 \
  --init-expert-location /path/to/expert_location.pt
```

<div id="5-eplb" class="section-alias" aria-hidden="true"></div>

### 上手前 30 秒必查的三条 NPU 硬门槛

参数传进去能起服、甚至能正常跑完几十步前向，都不代表第一次真正触发搬权重时不会报错。在 Ascend NPU 同步搬运路径上，务必先过这三道红线：

1. **拓扑必须严格对齐**：[`npu/eplb.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/eplb.py#L108-L121) 在真正进入第一次权重迁移时强校验 **`PP = 1`，且 `TP = EP = EPLB 通信组大小 = WORLD`**（启动校验里只拦了 `EP > 1`，其余条件要等到第一次有层发生变化时才触发异常）。
2. **槽位总数必须被 EP 整除**：每层物理专家总数是 `逻辑专家数 + R`，必须满足 `(逻辑专家数 + R) % EP == 0`。比如 256 个逻辑专家、EP16，可以配 `R = 0` 或 `R = 16`，配 `R = 8` 无法均分到每张卡。
3. **核对权重格式与互斥后端**：NPU 更新器支持 `ND / NCHW` 以及 `#49701` 合入的 `FRACTAL_NZ`（含 `C0_2 / 4 / 8 / 16 / 32`）物理字节原位搬运，写回原存储不改变 ACL Graph 录制的权重地址；但 [`npu/moe/config.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/moe/config.py#L220-L226) 明确禁止 Ascend 950 Prefill `deepgemm`（`fused_op_provider=deepgemm`）与 `--enable-eplb` 同时开启，且 `--enable-eplb` 与静态 DWDP 互斥。

## SGLang NPU 动态 EPLB 全部选项清单与逐项拆解

先把 SGLang 主线里与 EPLB 相关的 **11 个 CLI 参数** 和 **5 个环境变量** 全部收进一张总表，标清默认值、可选值与 Ascend NPU 支持现状，方便写脚本时随时查。

| 选项 | 默认值 | 可选值 / 格式 | NPU 支持状态 | 一句话作用 |
| --- | --- | --- | --- | --- |
| `--enable-eplb` | `False` | 布尔开关 | 支持 | 动态 EPLB 总开关，要求 `EP > 1` |
| `--ep-num-redundant-experts` | `0` | 非负整数 `R` | 支持 | 整组每层额外冗余槽位，须满足 `(E + R) % EP == 0` |
| `--init-expert-location` | `"trivial"` | `"trivial"` / `.pt` / JSON | 支持 | 指定初始专家布局或热启动计数 |
| `--eplb-rebalance-num-iterations` | `1000` | 正整数 `I` | 支持 | 每隔多少次 target 前向触发一次检查 |
| `--expert-distribution-recorder-buffer-size` | `None`（随 `I`） | 正整数 `W` 或 `-1` | 支持 | 路由计数环形缓冲窗口，固定路径要求 `I >= W` |
| `--eplb-rebalance-layers-per-chunk` | `None`（全层） | 正整数 | 支持 | 每次前向之间最多搬几层，用于拆散单次停顿 |
| `--eplb-min-rebalancing-utilization-threshold` | `1.0` | `[0.0, 1.0]` | 支持（须开上报） | 均衡度均值严格高于此值时跳过求解与搬运 |
| `--expert-distribution-recorder-mode` | `None` | `stat` / `stat_approx` / `per_pass` / `per_token` | 支持（推荐 `stat`） | 路由统计采集模式；开动态 EPLB 仅允许前两项 |
| `--ep-dispatch-algorithm` | `None`（自动） | `static` / `dynamic` / `fake` / `lp` | `static` 主力；`lp` 看分支 | 同一逻辑专家有多个副本时怎么挑物理槽位 |
| `--eplb-algorithm` | `"auto"` | `auto` + 6 种算法名 | 支持（默认 `auto`） | 根据热度算新布局的规划算法 |
| `--expert-balancedness-report-mode` | `"off"` | `off` / `server_log` / `prometheus` / `both` | 支持 | 均衡度指标上报去向，也是阈值跳过的依赖开关 |

配套还有 5 个实用环境变量（定义在 [`environ.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/environ.py#L1556-L1564)）：

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS` | `0` | 设为 `1` 后打印每次搬运各层的详细耗时 |
| `SGLANG_LOG_EXPERT_LOCATION_METADATA` | `0` | 设为 `1` 后打印重排前后的专家槽位映射与 diff |
| `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR` | `/tmp` | 路由统计落盘目录（用于离线分析或导出静态布局） |
| `SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE` | `32` | P2P 权重搬运每批提交的专家数，防大重排通信队列卡死 |
| `SGLANG_EPLB_HEATMAP_COLLECTION_INTERVAL` | `0`（关） | 按指定步数间隔收集专家热度热力图 |

看下面这张四阶段流水图，能一眼对上这 11 个参数各自插在推理循环的哪个环节：

![SGLang NPU 动态 EPLB 11 个参数与四阶段流水映射图](../../assets/dynamic-eplb-practical-config-guide/01-npu-eplb-options-and-pipeline.svg)

接下来按功能分四组，把这 11 个 CLI 参数逐个讲透。

### 总开关与槽位布局

#### 1. `--enable-eplb`（默认 `False`）

动态专家重排的总开关。打开之后，[`handle_eplb_and_dispatch`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/arg_groups/parallel_hook.py#L872-L924) 会顺手做三件事：如果没手填 `--expert-distribution-recorder-mode`，自动设为 `stat`；如果没手填 `--ep-dispatch-algorithm`，有 A2A 后端时自动设为 `static`，`--moe-a2a-backend none` 时设为 `dynamic`；校验 `ep_size > 1` 且不能与静态 DWDP 同开。

#### 2. `--ep-num-redundant-experts`（简记 `R`，默认 `0`）

给整个 EP 组**每一层**额外分配的冗余物理槽位总数（不是单卡个数）。物理槽位总数 `num_physical = num_logical + R`，平均分给每张 EP 卡，所以必须能被 `EP` 整除。

- `R = 0`（零冗余）并不是不能开动态 EPLB。零冗余下仍然可以把挤在同一张卡上的几个热专家挪到冷卡上，而且完全不吃额外权重显存，适合“多专家同卡扎堆”的场景。
- `R > 0`（通常先试 `R = EP`，即每张卡多 1 个槽位）可以把单个超级热专家拆成多份副本，分摊到不同卡上，代价是每多 1 份槽位都要吃掉一份专家权重显存、压缩可用 KV Cache。

#### 3. `--init-expert-location`（默认 `"trivial"`）

控制服务启动时的初始专家排布，支持三种输入形式（源码见 [`expert_location.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/eplb/expert_location.py#L963-L998)）：

- `"trivial"`：按逻辑编号顺序平铺到各张卡，多余的冗余槽位按默认规则填满。
- `.pt` 文件路径或 JSON 字符串，内含 `physical_to_logical_map`：直接按给定的物理槽位映射表起服（最常见的离线静态布局加载方式）。
- `.pt` 文件路径或 JSON 字符串，内含 `logical_count`：启动时用这份离线热度计数当场跑一遍 EPLB 算法，算出初始布局后再加载权重。

这个参数既可以单独用（不开 `--enable-eplb`，纯静态最优布局），也可以配 `--enable-eplb` 当动态重排的热起点，避免刚起服前几千步顶着冷启动偏斜硬扛。

### 检查间隔、统计窗口与跳过门槛

<div id="4" class="section-alias" aria-hidden="true"></div>

#### 4. `--eplb-rebalance-num-iterations`（简记 `I`，默认 `1000`）

控制每隔多少次 **target `ModelRunner` 完成前向** 触发一次重排检查。注意计的是“前向次数”，不是“请求数”也不是“生成 token 数”：

- Chunked Prefill 下，一条长 prompt 切成 4 个 chunk，就算 4 次前向。
- 开启 DSpark 投机解码时，target 跑一次 verify（即使一次验证了 6 个位置）只算 1 次推进，且 `#49701` 已把 NPU Draft 图预热和捕获隔离在统计之外。
- 固定间隔的 `EPLBManager` 启动后会先静静等满 `I` 次推进，才进入第一次检查。

#### 5. `--expert-distribution-recorder-buffer-size`（简记 `W`，默认 `None`）

路由计数环形缓冲区的容量，决定到达检查点时**往回看最近多少步的路由记录**来算新布局。

- 省略不填时，参数解析会自动把 `W` 设成和 `I` 一样大。
- 在主线固定间隔路径里，[`EPLBManager.__init__`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/eplb/eplb_manager.py#L62-L67) 强校验 **`I >= W`**，防止环形缓冲区里混进上一次已经搬完布局之前的陈旧路由记录。
- 设为 `-1` 表示无限缓冲，适合线下用 `per_pass / per_token` 全量落盘，不要配在线动态重排。

#### 6. `--eplb-rebalance-layers-per-chunk`（默认 `None`）

每次前向间隙最多迁移多少层。默认 `None` 是一次性把所有发生变化的层全搬完，好处是新布局一步到位立刻生效，坏处是单次检查点会插入一次较长的同步停顿。

如果你跑 Decode 发现单次全量搬运把 P99 ITL 拉出明显毛刺，可以把它设小（例如 `4`、`8` 甚至 `1`），把整轮搬运摊到连续几次前向之间。相应地，整套新布局完全生效也会跨过更多步前向。

#### 7. `--eplb-min-rebalancing-utilization-threshold`（默认 `1.0`，范围 `[0.0, 1.0]`）

均衡度跳过门槛。系统逐层按“各 rank 平均路由 token 数 ÷ 最忙 rank 路由 token 数”估算均衡度（越接近 `1.0` 越均匀），再对所有层取均值。如果本轮已有评分里**最近最多 1,000 条的均值严格大于该阈值**，就认为当前已经够均衡，直接跳过后续的布局求解和权重搬运。

有两个特别容易踩的坑：

- 默认值 `1.0` 因为要求“严格大于”，实际上永远不会跳过；想真正启用门槛（比如设 `0.90`），必须同时把 `--expert-balancedness-report-mode` 打开（不能保持 `off`），否则没有评分输入，门槛同样不生效。
- 跳过判定是在计数导出和归约之后才做的，所以它省掉的是**布局求解 + 跨卡搬权重**，省不掉采集和归约本身；且用来判定的“最近最多 1,000 条评分”与规划用的 `W` 是两条独立历史。

### 统计模式、副本派发、规划算法与上报

#### 8. `--expert-distribution-recorder-mode`（默认 `None`）

决定怎么记录每个专家收到了多少 token，源码提供 4 种模式：

- `stat`（**NPU 动态 EPLB 首选**）：按层在设备端做聚合计数，显存与计算开销都很轻。在 NPU DeepEP 路径上会自动屏蔽 padding token，只记真实有效 Top-K 路由。
- `stat_approx`：仅在使用 DeepEP `normal` 模式时走单趟近似采集，减少一次采集成本。
- `per_pass` / `per_token`：保留逐前向或逐 token 的细粒度明细，**只能用于落盘分析**，与 `--enable-eplb` 同开会直接抛 `ValueError` 报错。

#### 9. `--ep-dispatch-algorithm`（默认 `None`，自动解析）

当一个热专家拥有多个物理副本时，决定某条 token 到底发给哪一份副本（源码见 [`expert_location_dispatch.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/eplb/expert_location_dispatch.py#L94-L120)）：

- `static`（**有 A2A 后端时的 NPU 默认主力**）：每张源 rank 持有一张查表映射，固定把某个逻辑专家发往指定的物理副本，查表开销最低，且支持与统计融合。
- `dynamic`：按 token 行号动态轮询分配到不同副本，保证所有 rank 对同一条 token 做出一致选择；使用 `--moe-a2a-backend none` 时必须用 `dynamic`（此时配 `static` 或 `lp` 会直接启动报错）。
- `fake`：直接在路由前把 router logits 原地覆写成 `[5, 10)` 的均匀随机数并清零 bias，**只用于压测“理想完全均匀分布”的性能上限，绝不能在真实推理里开启**（模型会直接胡言乱语）。
- `lp`：批内按线性规划求出的概率动态分流到多个副本。主线参数虽已列出，但在 Ascend NPU 上需要确认你所用镜像是否接通了对应 NPU 路由与求解器（详见文末 `#50517`）。

#### 10. `--eplb-algorithm`（默认 `"auto"`）

拿到统计窗口里的热度矩阵后，用哪种算法规划下一轮槽位布局（源码见 [`eplb_algorithms/__init__.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/eplb/eplb_algorithms/__init__.py#L9-L87)）：

- `auto`（推荐平时直接用默认）：若模型配置了专家分组 `num_groups` 且能被节点数 `num_nodes` 整除，自动走 `deepseek_hierarchical`（先在节点间均衡，再在节点内分配，尽量减少跨机通信）；否则自动走 `deepseek`。
- `deepseek` / `deepseek_hierarchical`：经典 DeepSeek EPLB 贪心装箱与分组分层装箱实现。
- `deepseek_vec` / `deepseek_vec_hierarchical`：向量化版本，在大专家数场景下降低 CPU 侧规划求解耗时。
- `elasticity_aware` / `elasticity_aware_hierarchical`：专用于 Elastic EP 动态扩缩容场景，普通固定拓扑不用手选。

#### 11. `--expert-balancedness-report-mode`（默认 `"off"`）

控制各层均衡度指标往哪输出，支持 `off`、`server_log`、`prometheus`、`both`。打开后会在前向里增加一次额外计数归约；只靠固定间隔跑动态 EPLB、不看均衡度监控也不开跳过门槛时，保持 `off` 最省开销。

### 五个常用的排查与调优环境变量

刚在 NPU 上调通动态 EPLB 时，最怕只看到一句 `rebalance start` 日志，既不知道到底有没有层发生搬运，也不知道单次搬了多久。建议联调阶段顺手打开前两个环境变量：

- `SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS=1`：打印每次搬运各层的详细墙钟耗时，用来核对搬运开销有没有超出稳态节省。
- `SGLANG_LOG_EXPERT_LOCATION_METADATA=1`：打印新旧槽位映射 diff，确认真的搬了哪些层、哪些专家，避免“检查跑了但布局没变”的假象。
- `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR`（默认 `/tmp`）：指定离线采集导出的目录。
- `SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE`（默认 `32`）：控制 P2P 权重搬运每批提交多少个专家，避免大重排时通信队列积压超时；如果想一次全部提交，可设成不小于物理专家总数。
- `SGLANG_EPLB_HEATMAP_COLLECTION_INTERVAL`（默认 `0`）：按指定步数收集热度热力图，做深度离线分析时再开。

## I 与 W 怎么配合，以及四步验收方法

调动态 EPLB 最容易绕糊涂的地方，是把 **检查间隔 `I`** 和 **历史窗口 `W`** 混成一件事。其实拆开看特别直白：

- **`I` 管“多久搬一次”**：间隔越短，跟进热点越快，但统计导出、求解和跨卡搬运的打断也越勤。
- **`W` 管“搬的时候信多近的历史”**：只填 `I = 4000` 不填 `W` 时，系统把 4,000 步（约 140 秒）全揉在一起算平均，前 100 秒早已退烧的旧热点会把最近 35 秒的新热点冲淡；显式写成 `I = 4000`、`W = 1000` 后，环形缓冲会自动覆盖前 3,000 步旧账，做到“低频低打扰检查 + 只看近期新鲜热点”。

![I 与 W 环形窗口对比、PD 起点配置与四步验收流程图](../../assets/dynamic-eplb-practical-config-guide/02-iw-window-and-pd-tuning.svg)

实际调参时别把 `I`、`W` 和 `R` 一起改，按单变量顺序最容易定位收益来源：**先固定 `W` 对比两档 `I`**，看检查频率是否过密吃掉收益；如果发现新布局老是慢半拍追不上热点切换，再**固定 `I` 缩窄 `W`**（更多 P/D 设计细节见 [P 与 D 的参数设计](../performance/eplb-prefill-decode-parameter-design.md)）。

<div id="5" class="section-alias" aria-hidden="true"></div>

上线前按下面四步做完验收，基本就能判断这组配置到底是净赚还是倒贴：

1. **先跑稳 `EPLB OFF` 基线**。锁死模型、输入输出长度、前缀缓存命中、并发、可用 KV 容量和请求数，记录 TTFT、TPOT、ITL、E2E、输出吞吐和失败数；开了投机解码也要对齐 draft 配置和接受长度。
2. **确认热点真的落在关键路径上**。核对最慢 EP rank 的 routed token 数和 MoE 计算/通信时间在整步耗时里的占比（`20%` 并没有通用准入门槛，要看实际偏斜能抠出多少毫秒），同时算清加上 `R` 份冗余专家后剩余的真实 KV Cache 水位。
3. **等到至少一次真实槽位变更再验正确性**。通过 `SGLANG_LOG_EXPERT_LOCATION_METADATA=1` 确认确有层和槽位变化，检查更新前后固定输入的输出与 ACL Graph 回放是否正常，不要只看 `rebalance start` 就以为搬过了。
4. **同时对比“含迁移的完整窗口”和“迁移后的稳态窗口”**。既看吞吐也看尾部 TPOT 和抢占数（参见 [吞吐和 TPOT 并看](../performance/tpot-worse-throughput-better.md) 与 [迁移正确性验证](../performance/eplb-weight-migration-correctness.md)）；如果稳态里攒下的节省还盖不住一次检查加搬运的成本，就先拉大 `I`，或者退回静态布局。

<div id="_2" class="section-alias" aria-hidden="true"></div>

## 仍在评审中的三项 NPU 进阶能力（非主线默认）

下面三项能力截至 2026-12-01 仍在评审分支中，**未合入 `sgl-project/sglang` 主线**；只有在检出对应 PR 分支或定制镜像时才会有这些参数：

| 进阶能力与 PR | 新增参数 | 分支约束与实测要点 |
| --- | --- | --- |
| 间隔推荐与自调 [#53290](https://github.com/sgl-project/sglang/pull/53290) | `--eplb-interval-policy recommend` / `auto` | 提交 `663050a65` 要求单节点、非弹性、`TP=EP=WORLD`、`PP=1`、`dp_size=1`、`stat`、`static`、整模型更新、默认阈值 `1.0` 且不热切 PD 角色；受支持控制器路径允许 `I < W`，条件不满足会回退固定路径（若此时 `I < W` 会报错）。 |
| 后台逐层异步搬运 [#50784](https://github.com/sgl-project/sglang/pull/50784) | `--eplb-async-rebalance --weight-cache-mode off --eplb-rebalance-layers-per-chunk 1` | 提交 `a4241d4a4` 要求固定 `TP=EP=WORLD`、`PP=1`。后台用独立 HCCL 组把权重搬进暂存区，前向继续跑旧布局，全 rank 就绪后再原位写回并切路由。 |
| NPU 批内副本分流 [#50517](https://github.com/sgl-project/sglang/pull/50517) | `--ep-dispatch-algorithm lp` | 提交 `d396cac23` 要求 `ascend_ops`、`TP=EP`、`PP=CP=DCP=1` 和固定槽位容量；按本批需求算分流概率、保留逻辑 Top-K 与路由权重。PR 中长 Decode 配对曾出现回退，需单独核算每批求解成本。 |

如果正在试用 `#53290` 的间隔自调，可先在固定配置上追加 `--eplb-interval-policy recommend`（保持阈值默认、去掉分批层数参数、显式写 `--ep-dispatch-algorithm static`）。`recommend` 会按原间隔执行检查并跑影子规划，通过 `/server_info` 里的 `internal_states[].eplb_interval` 查看 `recommended_interval`、`reason` 和 `shadow_plan_deadlines_missed`；确认无误后，管理员可向 `/set_internal_state` 发送 `{"eplb_interval":{"policy":"auto"}}` 切到自动，或发 `{"eplb_interval":{"policy":"fixed","interval":128}}` 锁回固定间隔（每 `min(W, 32)` 步到达控制点，用 `updated=true` 与 `effective_interval` / `applied_at_step` 核对生效步数）。

在 8 卡 Ascend 950DT 混部 DeepSeek-V4.1-Flash（并发 32、384 请求）中，把间隔从 `I64` 拉到 `I128` 后，累计检查墙钟时间从 `75.0 s` 降到 `35.8 s`，整机输出吞吐从 `569.6` 提到 `661.7 tok/s`（切回 `I64` 回落至 `547.1 tok/s`）；另一组 8P8D 分离测试在并发 8 下比较固定 `D64` 与 `auto` 保持 `D128`，中位输出吞吐从 `217.65` 升到 `281.66 tok/s`（`+29.4%`），中位批 P95 E2E 同步上升 `4.9%`（详见 [配置约束](https://github.com/sgl-project/sglang/blob/663050a651e8b03da509c6355747b79c671760f2/python/sglang/srt/hardware_backend/npu/eplb_interval/config.py) 与 [热切实现与实测](../performance/ascend-dynamic-eplb-interval-tuning-design.md)）。

<div id="pr" class="section-alias" aria-hidden="true"></div>

## 延伸阅读

- 先补动态 EPLB 概念与整套专题导图：[什么是 EPLB 和动态 EPLB？](what-is-eplb-and-dynamic-eplb.md)、[EPLB 专题导读](eplb-study-guide.md)
- 理解跳过迁移门槛、显存账与收益天花板：[到了更新间隔，为什么不一定要搬专家？](eplb-skip-unnecessary-migration.md)、[多放一份专家，还是多留一点 KV Cache？](../performance/eplb-expert-kv-memory-budget.md)、[EPLB 的收益上限在哪？](../performance/eplb-speedup-upper-bound.md)
- 深入 Ascend NPU 物理字节原位迁移实现：[保留物理字节搬运：Ascend EPLB 物理存储迁移](../performance/ascend-eplb-physical-storage-migration.md)

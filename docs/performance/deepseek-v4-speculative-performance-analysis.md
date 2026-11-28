# 投机解码的性能收支：接受长度、Verify 成本与并发

读 Flash NPU CI 配置时，经常会看到一条 `accept_rate >= 0.5` 的门禁。按字面理解，很容易以为它要求草稿预测准确率达到一半以上；点进源码核对分母才发现，它拿的是平均接受长度（AL）除以配置验证窗口 7，换算下来要求的是平均 AL 约不低于 3.5，和不含 bonus 的严格 Draft 接受率压根不是同一个指标。先把“产出究竟怎么算”理顺，才能算明白投机解码多干的活到底赚了还是亏了。

引入 Draft、Target Verify、接受判定和状态整理之后，单轮耗时一定会涨，但同时也有机会砍掉大量 Target 前向轮次。下面从最基础的“有效输出除以周期耗时”出发，一步步把三类接受指标、窗口宽度成本、自适应 Ragged Verify、Graph 档位和并发度收进同一套性能模型。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 5f017ffabb6ab8d214f6a4616ee8bd98a376034a`，核对日期为 2026-09-20。该提交更新 Ascend/NPU 性能测试框架，并开始将 speculative acceptance 纳入 CI，以下指标按这份快照解释。

</details>

## 一、先计算每轮的有效产出

### 一轮成本与输出推进

普通自回归 Decode 每条请求跑一步只产出 1 枚新 Token。记普通单步耗时为

\[
T_{decode}
\]

对应的单请求推进速率近似为

\[
R_{base}\approx\frac{1}{T_{decode}}
\]

换成投机解码后，假设一轮平均推进 `A` 枚有效输出，完整一轮的周期耗时为 `T_spec`，单请求推进速率变为

\[
R_{spec}\approx\frac{A}{T_{spec}}
\]

两相对比，投机解码带来的加速倍率近似为

\[
Speedup\approx\frac{A\cdot T_{decode}}{T_{spec}}
\]

也就是说，投机解码真正跑赢普通 Decode 的充要条件非常简洁。

\[
\boxed{T_{spec}<A\cdot T_{decode}}
\]

分子看一次能往前走几步，分母看走完这一步花了多久。测分母时必须覆盖 Draft、Target Verify、Sampling / Accept、KV 与状态提交以及分布式同步的完整关键路径；由于 Graph、多流、调度和通信之间存在重叠，绝不能拿各个 Kernel 的裸 duration 机械相加来冒充 `T_spec`。

### 固定 batch 与总吞吐

在 [`scripts/playground/bench_speculative.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/scripts/playground/bench_speculative.py) 的参数搜索里，脚本直接按下面这行逻辑计算搜索指标。

```python
step_time = np.percentile(
    server_info["internal_states"][0]["step_time_dict"][str(batch_size)],
    20,
)

speed = 1 / step_time * acc_length
```

写回公式，它盯住的是单步推进速度。

\[
speed=\frac{accept\_length}{step\_time}
\]

借用这个指标选参数时，有三个边界必须放在心上。

<a id="bs1"></a>

#### 固定 bs 的配置比较

脚本会遍历 `batch_size`、`steps`、`topk` 和 `num_draft_tokens`，在同一 `batch_size` 内部横向比高低，所以它同样适用于 `bs > 1` 的工作点，并不局限于单请求。

#### 单请求推进速度与整个 Batch 的吞吐

注意上面的 `speed` 并没有乘 `batch_size`。假设有 `B` 条请求稳定存活，每条每轮平均推进 `A` 枚，整个批次的聚合输出速率才是

\[
R_{aggregate}\approx\frac{B\cdot A}{T_{step}}
\]

而脚本算出来的

\[
\frac{A}{T_{step}}
\]

更贴近当前工作点下的单请求平均推进速度 proxy。只要 `B` 锁死，拿它对比 `1-1-2`、`3-1-4`、`5-1-6` 这类投机结构就很直接；一旦跨不同 `batch_size` 比较服务总吞吐，就必须把 `B` 乘回去并对齐统计窗口。

#### 参数搜索指标与端到端服务指标

脚本里的 `step_time` 取自服务端字典的第 20 百分位，只适合做快速参数筛选。某组配置能不能真正上线，最终仍要看目标并发下的 TTFT、TPOT、P99 ITL、E2E、输出吞吐、失败数和 HBM 占用。[`dspark_sps_profiler.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/benchmark/dspark_sps_profiler.py) 进一步把每 Rank 运行请求数与验证宽度并入观测。

```text
batch_tokens
=
num_running_reqs_per_rank × verify_num_draft_tokens

steps_per_sec
=
1 / median(server-side step_time)
```

只要请求数、Token 行数或历史长度几何变了，哪怕报出一样的 `step_time`，背后对应的也是完全不同的计算工作量。

## 二、读懂三个接受指标

投机解码报告里最容易混淆的，就是三个名字接近的“接受率 / 接受长度”。

在 [`tokenizer_manager.py::_calculate_spec_decoding_metrics()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/tokenizer_manager.py) 中，Runtime 严格接受率的分母扣掉了 1（剔除 bonus），注释明确写着 `strict count, no bonus`，只考核草稿本身猜中了多少。

```python
num_proposed_drafts = spec_verify_ct * (
    speculative_num_draft_tokens - 1
)

spec_accept_rate =
    num_correct_drafts / num_proposed_drafts
```

\[
\boxed{
spec\_accept\_rate=
\frac{CorrectDrafts}{ProposedDrafts}
}
\]

<a id="accept-length"></a>

### AL 统计包括 bonus 的推进长度

同一个函数紧跟着算出 `spec_accept_length`（AL），注释写着 `includes bonus token`，衡量平均每次 Verify 到底往前推进了多少枚有效输出。

```python
spec_accept_length =
    completion_tokens / spec_verify_ct
```

\[
\boxed{
spec\_accept\_length
=
平均每次 Verify 推进的输出 Token 数
}
\]

举个具体例子，一轮提出 D1–D5 共 5 个草稿候选，验证通过了 D1–D3，外加 Target 自己采出的 1 枚 bonus Token `B`。此时严格接受率是 `3 / 5 = 0.60`，而有效输出推进长度 AL 是 `4`。

<a id="ascend-performance-ci-accept_rate"></a>

### NPU CI 的 accept_rate 使用窗口比例

到了 [`test_npu_performance_utils.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/test/ascend/e2e/test_npu_performance_utils.py)，字段名依然叫 `accept_rate`，算法却换成了拿 AL 除以配置验证窗口。

```python
accept_rate =
    float(metrics["accept_length"])
    / spec_num_draft_tokens
```

\[
\boxed{
CIProxy=
\frac{AcceptLength}{ConfiguredVerifyWidth}
}
\]

回头看开头那条 Flash NPU 用例的配置。

```text
--speculative-num-draft-tokens 7
--speculative-dspark-block-size 6
accept_rate baseline = 0.5
```

这里 `gamma = 6`、Verify 窗口宽度为 7，门禁实际检查的是 `accept_length / 7 >= 0.5`，也就是平均 AL 约不低于 3.5，完全不能据此推导出严格 Draft 接受率超过了 50%。日常记录时按下面这张表把名字叫准，如果遥测只吐出了 AL 就保留 AL，缺少实测提出与接受计数时如实标明缺失，窗口 proxy 继续按自身口径汇报。

| 指标 | 分子与分母 |
| --- | --- |
| Strict Accept Rate | `correct_drafts / proposed_drafts`，不含 bonus |
| Accept Length | `outputs / verify step`，含 bonus |
| CI Acceptance Proxy | `accept_length / configured verify width` |

## 三、窗口增大后，哪些成本会变化

### 固定成本与新增 Token 工作

把验证窗口拉宽，同时会带来两股相反的作用力，一边在摊薄固定开销，一边在推高按行计算的开销。

<a id="amortize"></a>

#### Launch 等每轮固定成本

每一轮里的 Kernel / Graph launch、调度与 Runtime 处理、部分 collective 或 barrier 延迟，以及反复读入的模型权重，都可以被更多候选 Token 共同分摊；原本太瘦的 GEMM 变宽之后，算力利用率也有机会跟着抬头。尤其在低 batch、普通 Decode `q_len = 1` 有效工作不足时，Verify 扩宽刚好能利用空闲资源，让一次提交处理更多候选。

<a id="token-proportional-work"></a>

#### 随 Token 行数增加的工作

但另一头，QKV 与 Attention Query 计算、Dense / MoE GEMM、路由开销、dispatch / combine 通信量、KV 写入、C4 / C128 压缩状态更新、LM Head / logits 以及 Draft 自身的前向，全部跟着实际 Token 行数上涨。平摊到每一行的成本也许在降，整轮的总工作量却在增加，Verify 的总耗时由这两块共同决定。

<a id="sglang-sps-cost-model"></a>

#### SPS Additive 模型拆开请求与 Token 成本

在固定版本的 [`dspark_planner.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_planner.py) 里，Planner 就显式把请求数 `B` 和实际 Verify Token 数 `M` 拆成两项来估时。

\[
T(B,M)=bias+\alpha(B)+\theta(M)
\]

即便活跃请求数 `B` 不变，只要拉大 `M`，预估耗时同样会往上走。

#### MoE / DeepEP 随窗口增加容量需求

到了 MoE 通信层，DeepSeek-V4 cookbook 还给出了一条硬容量边界。

```text
max-running-requests
×
MTP_draft_tokens

≤
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK
```

一旦超出这条线，稳态 Dispatch 就会直接撞上容量上限。Block 拉宽之后，MoE 计算量、通信缓冲和单包负载同步上涨；单次消息变大虽然可能改善传输效率，总分发量依然要由硬件扛下来。把固定项与新增项合写成同一个耗时方程，窗口收益的转折来源就很清楚，一边是分摊下降，一边是增量抬头。

\[
T_{step}(B,M)
=
T_{fixed}(B)
+
T_{token}(B,M)
\]

\[
\frac{T_{fixed}}{M}\downarrow
\]

\[
T_{token}(B,M)\uparrow
\]

### 实际宽度与搜索上限

不同执行模式下，`gamma` 的语义也不一样。在 Static 模式下，`gamma` 基本等于每条请求实际展开的草稿长度；到了 Ragged 模式，它只是探索上限，真正跑了多深还要看预测置信度、全局预算和 Graph 档位。因此实验表里不能只记一个 `gamma=6`，还要同时补齐平均及 P50 / P99 `verify_len`、每步 `total_verify_tokens`、`graph_num_tokens`，以及 AL、严格接受率和 Block Accept Length。把配置、逻辑预算、物理执行和有效产出四层对齐，成本涨跌才找得到出处。

## 四、自适应 Verify 怎样改变执行成本

### static、cap-accept 与 compact

在 Runtime 里，`gamma` 是 Draft block size，加上旧 root 占用的额外一行，完整验证宽度为 `verify_num_draft_tokens = gamma + 1`。当 `SGLANG_RAGGED_VERIFY_MODE=static` 时，整批逻辑输入行数就是简单的乘积。

\[
M_{static}=B(\gamma+1)
\]

[`ragged_verify.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/ragged_verify.py) 定义了 `static`、`cap-accept` 和 `compact` 三种模式。非 static 模式会依据逐位置存活概率（per-position survival probability）和全局预算为每条请求挑选前缀长度，具体调度逻辑见 [`dspark_schedule.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/kernels/ops/speculative/dspark/dspark_schedule.py)（其中 `max_len = gamma + 1`）。

```python
verify_lens =
    min_len + selected_extra

verify_lens =
    clamp(
        verify_lens,
        min=max(min_verify_len, 1),
        max=max_len,
    )
```

这样同一个 batch 里，不同请求就能拿到各不相同的验证深度，例如 4 条请求分别取 6、2、1、4。

```text
req0 verify_len = 6
req1 verify_len = 2
req2 verify_len = 1
req3 verify_len = 4
```

不过，`cap-accept` 和 `compact` 对前向计算的影响截然不同。`cap-accept` 依然跑完固定宽度的 Target 前向，只在接受阶段按 `verify_lens` 截断；只有真正走入 `compact` 路径，才可能压缩前向行数。

| 模式 / 执行路径 | Target 的逻辑输入行数 | `verify_lens` 的作用 |
| --- | --- | --- |
| `static` | `B*(gamma+1)` | 全窗口验证与接受 |
| `cap-accept` | `B*(gamma+1)` | 限制每个请求可接受的前缀，不缩减 forward |
| 实际进入 compact 路径 | `sum(verify_lens)` | 压紧输入与元数据；Graph 可能另有 padding |

具体这一轮有没有压紧，最终由 [`dspark_worker_v2.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) 和 [`dspark_verify.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_verify.py) 里的 `should_run_compact(layout)` 裁决。即便 `verify_lens` 变短了，仍有可能回退到 non-compact，到底省没省行数必须从实际 forward 统计。下面关于 Graph tier 的讨论只针对已进入 compact 的 backend，Ascend NPU 的 static 路径仍按定宽执行。

### 逻辑行数与 Graph Tier

进入 compact 后，`RaggedVerifyLayout` 同时记录各请求的 `verify_lens`、逻辑总行数 `total_verify_tokens` 以及向上匹配到的物理图档位 `graph_num_tokens`。

```text
total_verify_tokens = sum(verify_lens)
total_verify_tokens <= graph_num_tokens
```

这会带来一个很现实的阶梯效应。假设逻辑上只需 37 行，但物理 Graph 档位在 48，那么就算调度器把总行数从 40 压到 37，只要还落进同一个 48 档 bucket，硬件耗时就未必能降下来。`--speculative-dspark-align-verify-tokens-to-graph-tier` 正是为了利用这段 tier 内的剩余空档，把原本浪费的 padding 换成高置信度候选，在几乎不增加成本的前提下多换一点有效推进。换言之，行数最少并不必然等于每秒产出最高，预算必须沿着设备的真实阶梯曲线去算边际收益。

### 相同行数也可能有不同耗时

SPS profiler 还点破了另一处建模陷阱。同样跑 128 个 Verify Token，static 下可能是 `16 requests × 8 tokens/request`，compact 下却可能变成 `64 requests × 2 tokens/request`。后者牵扯出四倍的请求历史与 metadata，并行组织方式也可能不同；如果拿 static 测出来的查表曲线直接去预测 compact，往往会高估 `steps_per_sec`。只按总 Token 数写 `T = f(M)` 已经不够准确，完整的成本函数至少需要同时纳入请求数、Verify 行数、KV 历史几何、Graph 档位和并行拓扑。

\[
T=f(M)
\]

\[
\boxed{
T=
f(
RequestCount,
VerifyTokenCount,
KVHistoryGeometry,
GraphTier,
ParallelTopology
)
}
\]

### Planner 的收益成本估计

[`compute_verify_token_budget()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_planner.py) 把上面这套产出与成本的比值直接搬进了运行时预算求解。它读取 `history_survival_probs`，把额外候选按前缀接受概率从高到低排好，累计出预期推进 `tau_star`，再查 SPS / additive 表估算 `step_time`，挑出比值最大的那个预算档位。

```python
step_time = predicted_step_time(...)
theta = tau_star / step_time
idx = argmax(theta)
```

\[
\boxed{
\arg\max_M
\frac{
ExpectedUsefulProgress(M)
}{
PredictedStepTime(B,M)
}
}
\]

这本质上是在线求解每步吞吐最优解，当然模型选出来的预算到底有没有赚到，最终还要由那一轮真实跑出来的有效推进和周期耗时来验收。

## 五、并发变化怎样改变盈亏平衡

并发变化会直接移动投机解码的盈亏平衡点。

低并发时，普通 Decode 的矩阵太小，请求级并行度不足，每轮的 launch 和通信延迟占了大头。投机解码把“小 `B`、单 `Q=1`”拉成“小 `B`、多 `Q>1`”，用同轮候选填补空闲算力；只要 AL 的相对增幅跑赢 Step Time 的相对增幅，`AL / Step Time` 就能明显抬升。

可一旦并发冲高，GEMM、MoE expert batch 和通信 payload 本身已经很饱和，HBM 带宽和算力都在逼近上限。这时额外展开的候选 Token 只能和真实请求抢同一份硬件资源，把窗口拉得越宽，整体系统吞吐反而可能越低。固定版本 cookbook 给出的策略切换，背后就是这道分水岭。

```text
low-latency:
更积极 MTP

balanced:
更短 MTP

high-throughput:
MTP disabled
```

因此低延迟、中高并发与极限总吞吐之间没有通吃解，必须在各自对应的目标负载下分别测出平衡点。

## 六、设计可比较的压测

### 参数与记录字段

想快速摸清一套部署的投机收益曲线，建议先在下面四个维度挑少量稀疏工作点定位转折区，再对有价值的区间加密扫描。

<a id="concurrency"></a>
<a id="gamma-block-size"></a>
<a id="ragged-mode"></a>
<a id="workload-geometry"></a>

| 维度 | 可选对照 |
| --- | --- |
| 并发 | 1、2、4、8、16、32、64、128…… |
| Gamma / Block Size | 1、2、3、4、5、6…… |
| Ragged Mode | static、cap-accept、compact；以设备和后端实际支持范围为准 |
| 负载 | 短输入/长输出、长输入/短输出、长输入/长输出，以及 thinking/non-thinking |

每跑完一个工作点，建议按下面清单把遥测字段收齐。

| 指标 | 含义 |
| --- | --- |
| `spec_accept_length` | 每次 Verify 推进多少输出 |
| strict `spec_accept_rate` | Draft 本身预测质量 |
| accept histogram | 均值背后的分布 |
| avg / P99 `verify_len` | Ragged 实际探索深度 |
| `total_verify_tokens` | Planner 分配的逻辑预算，需与实际 forward 行数、Graph padding 分开记录 |
| `graph_num_tokens` | graph tier / padding |
| step time | speculative critical path proxy |
| TTFT / TPOT / P99 ITL / E2E | 用户侧首 Token、生成间隔与完整请求延迟 |
| 失败数 | 对照成功请求数与总请求数，保留错误原因 |
| output throughput | 服务总吞吐 |
| HBM usage | Speculative 容量代价 |
| DeepEP dispatch pressure | MoE token volume |

对照组务必锁死模型、卡数、输入输出长度、缓存口径、请求数、并发、到达速率和统计窗口，否则无法把变化归因到投机配置本身。记住底线，哪怕 AL 漂亮地涨了一截，只要 Step Time 涨得更猛，最终体验依然是变慢了。

### 将测量字段带回性能模型

把压测收上来的字段代回最初的框架，就能把测量和配置选择接起来。固定工作点先比单步推进率

\[
R\approx\frac{AcceptLength}{StepTime}
\]

跨负载对比时，把分母展开为依赖活跃请求数 `B`、实际 Verify Token 数 `M`、KV 历史几何 `H`、Graph 档位与 padding `G`、以及 TP / DP / EP 通信拓扑 `P` 的完整函数。

\[
\boxed{
R_{request}
\approx
\frac{
E[UsefulTokens]
}{
T(B,M,H,G,P)
}
}
\]

其中 Static 对应

\[
M=B(\gamma+1)
\]

实际进入 compact 的 Ragged 对应

\[
M=\sum_r verify\_len_r
\]

叠加 Graph 档位后受限于

\[
M\le graph\_num\_tokens
\]

最终的预算与窗口选择，归结为在目标负载下最大化“预期有效推进与关键路径耗时之比”。

\[
\boxed{
\max_{\text{verify budget}}
\frac{
Expected Useful Token Progress
}{
Predicted Critical Path Cost
}
}
\]

把同负载下的有效推进、关键路径耗时和用户侧服务指标并排摆好，就能直接决定窗口宽度和并发配置。

### 固定源码入口

| 目标 | 固定版本源码 |
| --- | --- |
| `accept_length / step_time` 调参 proxy | [`scripts/playground/bench_speculative.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/scripts/playground/bench_speculative.py) |
| runtime strict Accept Rate / Accept Length | [`tokenizer_manager.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/tokenizer_manager.py) |
| Scheduler speculative metrics | [`metrics_reporter.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler_components/metrics_reporter.py) |
| Ascend CI acceptance proxy | [`test_npu_performance_utils.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/test/ascend/e2e/test_npu_performance_utils.py) |
| DeepSeek-V4 NPU performance gate | [`test_npu_deepseek_v4_flash_w8a8_8p_in8k_out1k_50ms.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/test/registered/npu/performance/deepseek_v4_flash/test_npu_deepseek_v4_flash_w8a8_8p_in8k_out1k_50ms.py) |
| Ragged Verify 数据结构 | [`ragged_verify.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/ragged_verify.py) |
| Verify Budget / SPS Cost Model | [`dspark_planner.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_planner.py) |
| Per-request Verify Length scheduling | [`dspark_schedule.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/kernels/ops/speculative/dspark/dspark_schedule.py) |
| Static / Compact SPS profiling caveat | [`dspark_sps_profiler.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/benchmark/dspark_sps_profiler.py) |
| DSpark / Ragged 配置字段 | [`fields/spec.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/arg_groups/fields/spec.py) |
| DeepSeek-V4 Speculative / DeepEP tuning | [`DeepSeek-V4.mdx`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx) |

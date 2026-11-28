# 投机解码怎么配档？从一份 DSpark 启动配置讲起

DeepSeek-V4.1-Flash 八卡实测，从一条请求的草稿讲到整批请求的计算图。

普通解码时，主模型每跑一轮，为每条正在解码的请求生成一个 token。投机解码会先让草稿模型（Draft）猜接下来的几个 token，再交给主模型（Target）一块验证。连续猜中的那一段可以一起提交。遇到第一个猜错的位置，主模型在那儿补一个 token，下一轮从新前缀接着生成。

一轮能多生成几个 token，代价是这一轮得跑草稿，还得让主模型多算几个位置。我们在八张 Ascend A5 上压测 DeepSeek-V4.1-Flash 的 128K 输入、1K 输出，最后保留了下面这组参数。这里摘出和配档有关的部分。

```bash
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=480

tier_args=(
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size 4
    --speculative-num-draft-tokens 5
    --speculative-draft-attention-backend ascend
    --speculative-moe-a2a-backend ascend_ops
    --tp-size 8
    --attn-dp-size 8
    --max-running-requests 768
    --cuda-graph-bs-decode
        1 2 4 6 8 10 12 16 20 24 28 32 36 40 44 48 52 56 64 72 80 88 92 96
)
```

先看三个数。`block-size 4` 是一条请求最多猜 **4 个 token**，`num-draft-tokens 5` 在这条路径里是主模型每条请求准备 **5 行**。最后那串 Graph 档位按**请求数**写，`92` 档能装 92 条请求。所以同样是 `5` 行，到了 `92` 档就是 `92 × 5 = 460` 行。`480` 则对应同一配置里的最大档 `96 × 5`，下面会用到。

## 猜四个，为什么主模型要算五行？

拿一条请求来说。假设上一轮最后确定的 token 是 `a`，草稿模型猜它后面会接 `d1`、`d2`、`d3`、`d4`。主模型验证时收到 `[a, d1, d2, d3, d4]`。这里的「行」就是模型输入里的一个 token 位置。`a` 那行预测下一个 token，用来核对 `d1`。`d1` 那行核对 `d2`，以此类推。最后一行读入 `d4`，给出第五个新 token 的预测。开头的 `a` 常叫 anchor，它已经在上一轮提交过，本轮用它接上前缀。

假设用贪心方式验证，`d1`、`d2` 都对，主模型在第三个位置选了另一个 token。服务这一轮就提交 `d1`、`d2` 和主模型选出的第三个 token。第四、第五个预测沿用了错误的草稿前缀，要丢掉。若四个草稿都通过，第五行给出的 token 也可以一起提交，通常叫 bonus token。

就看猜中两个的那轮。**草稿通过了 2/4，输出往前走了 3 个 token。** 普通解码生成这三个 token 要跑三轮主模型。投机解码在这一轮里跑了草稿，再用一次更宽的主模型验证提交三个。后面比较宽度时，先数每轮实际提交多少，再量这整轮花了多久。报告里的 AL 是平均接受长度，比较前要确认这项读数是否包含主模型补出的 token。严格草稿接受率只用实际接受的草稿数除以实际提案数。

所以在这轮实测用的 Ascend 分支里，`--speculative-dspark-block-size 4` 管的是**每条请求的提案上限**，记作 γ4。名字容易读错的 `--speculative-num-draft-tokens 5` 在这里管的是 **Target 验证宽度**，记作 W5。启动校验要求 `W = γ + 1`，多计的一个输入位置是开头的 `a`。这条对应关系来自实验早期的 SGLang 基线 `2e4eebbc58`。 [DSpark 参数校验](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/speculative_hook.py#L832-L865) · [草稿块的输入结构](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L73-L86)

这次服务开了 Spec V2，验证模式设成 `static`，草稿注意力和 MoE 通信后端分别用 `ascend` 和 `ascend_ops`。上面第三个草稿被拒绝时，主模型已经把五行都算完了。接下来把这五行乘到一批请求上，就能算出设备这轮要按多大的图准备。

## 一轮有 90 条请求，设备为什么按 96 条准备？

压测端最多同时发出 768 条尚未完成的请求，整场发 6,144 条，记作 **C768 / N6144**。服务端也恰好设了 768 条运行容量。Attention DP8 会把这份容量分给八个处理请求的 rank，每个 rank 上限 96 条。真正算图档时，要看当前有多少条请求已经进入这一轮的 Decode。客户端在途的请求还可能在排队，或在 Prefill 阶段处理输入。

这组负载的输入是 131,072 token，输出是 1,024 token，设备前缀实测命中 99.90%。Prefill 和 Decode 在同一个服务里跑。高命中让每条请求只补算一小段输入，剩下的时间主要用来生成输出。下面的轮时和吞吐都要放回这个负载看。

服务启动时会把几种固定批量下的计算流程预先录好，运行时直接回放对应的计算图（Graph）。启动命令最后一项就是预先录哪些请求数。在这套实现里，八个 rank 一起选能装下最忙 rank 的最小档，凑不满的槽位用 padding 补齐。比如最忙的 rank 有 90 条，原来 88 后面直接跳 96。实际请求占 450 行，回放的图按 480 行准备。

旧档表下，我们从设备 trace 里抽了 16 条记录。每条记录对应一个 rank 的一轮回放，实际批量在 87 到 92 条之间，却都用了 480 行的图。这给了试 92 档的理由。还是最忙 rank 有 90 条的例子，加档后图变成 460 行，填充从 30 行降到 10 行。另一张卡只有 82 条也要走共同的 92 档，填 50 行。只要有一张卡到 93 条，这轮还是会上 96 档。

[![同样的 90 条请求使用 96 档或 92 档](../../assets/dspark-speculative-decoding-tuning/verify-graph-tier.svg)](../../assets/dspark-speculative-decoding-tuning/verify-graph-tier.svg)

*图 1　验证宽度固定 5，有效位置都是 450 行。图中放大了尾部填充。*

### 拿到每张卡的实际批量以后怎么算

设一轮里第 r 个 rank 实际有 bᵣ 条请求在 Decode，Bₘₐₓ 是其中最大的批量。在本文这条共用档位的固定宽度路径上，从已捕获的档位里挑一个能装下 Bₘₐₓ 的最小档，记作 G。图的每条请求按 W 行准备。

```text
B_max = max(各 rank 实际 Decode 请求数)
G = 已捕获档位中 ≥ B_max 的最小值

每 rank 图形状       = G × W
该 rank 实际 Verify 行 = b_r × W
该 rank 填充行        = (G - b_r) × W

全组填充行 = (rank 数 × G - 各 rank 的实际请求数之和) × W
```

用一组便于手算的数。八张卡这一轮分别有 **90、90、89、88、87、86、84、82 条**，合计 696 条，W 还是 5。最大批量是 90。旧档只有 88 和 96 可选，新档在中间加了 92。

| 这一轮的形状账 | 用 96 档 | 用 92 档 |
|---|---:|---:|
| 每 rank 图形状 | 480 行 | 460 行 |
| 最忙 rank 填充 | (96 − 90) × 5 = 30 行 | (92 − 90) × 5 = 10 行 |
| 82 条请求的 rank 填充 | (96 − 82) × 5 = 70 行 | (92 − 82) × 5 = 50 行 |
| 八卡实际 Verify 行 | 696 × 5 = 3,480 行 | 3,480 行 |
| 八卡总填充 | (8 × 96 − 696) × 5 = 360 行 | (8 × 92 − 696) × 5 = 200 行 |

这一轮少了 **160 个填充位置**，也可以直接算 `8 × (96 − 92) × 5`。这里数的是 Graph 形状里的位置。设备到底少做了多少工作，取决于后端对填充行的处理和这两档的实测轮时。

<link rel="stylesheet" href="/llm-inference-notes/assets/dspark-tuning-calculator.css">

<aside class="calculator graph-calc" aria-labelledby="graph-calc-title">
  <h3 id="graph-calc-title">Graph 档位试算</h3>
  <p>按固定宽度、各 rank 共用一个档位计算。用逗号或空格分隔请求数和档位。</p>
  <div class="graph-fields">
    <label for="graph-batches">各 rank 的实际请求数
      <input id="graph-batches" value="90,90,89,88,87,86,84,82" type="text" inputmode="text">
    </label>
    <label for="graph-width">Verify 宽度 W
      <input id="graph-width" value="5" type="number" min="1" step="1">
    </label>
    <label for="graph-old">旧请求档位
      <input id="graph-old" value="88,96" type="text" inputmode="text">
    </label>
    <label for="graph-new">新请求档位
      <input id="graph-new" value="88,92,96" type="text" inputmode="text">
    </label>
  </div>
  <p id="graph-summary" class="calc-result" role="status" aria-live="polite">最大批量 90，请求档 96 → 92。每 rank 图形状 480 → 460 行。</p>
  <p id="graph-padding">全组有效行 3,480，填充行 360 → 200，少 160 行。</p>
</aside>

### 候选档放在哪里

在相邻的旧档 g₁ 和 g₂ 中间加 g，只影响最大批量落在 g₁ < Bₘₐₓ ≤ g 的轮次。原本这些轮用 g₂，加档后用 g，每次少 `rank 数 × (g₂ − g) × W` 个填充位置。放回这次的数字，在 88 和 96 之间插 92，就只影响 **最忙 rank 有 89～92 条** 的轮次。最大批量是 88 时，原来的图已能装下。达到 93 时，新图还是装不下。看日志时先按同一个 Decode 轮次对齐各 rank，再统计每轮最大批量落在哪个区间。

举个假设例子。100 轮里有 50 轮的最大批量落在 89～92，那么这 50 轮各少 160 行，摊到全部 100 轮就是**平均每轮少填 80 行**。前面抽查的 16 条记录只够提示去看 92 档。要算实战命中多少次，需要对齐完整轮次的八卡日志。

先看批量分布，再决定在哪儿插档。最忙 rank 经常到 91、92 条，90 档就接不住这些轮。多数轮只有 90 条时，90 档可以列入候选。先算新档在整段 trace 里总共能少填多少行，再量相邻档的轮时和正式吞吐。每多一档也要记录捕图时间和 Graph 内存开销。

这里改的是一张图能放多少条请求。如果改的是每条请求的 Verify 宽度，最大图也得跟着变。启动里的通信 dispatch 配额 480 对应当时的最大 Target 图。换到 W6 时，先算出最大图的行数，再核对通信后端的容量和对齐要求。

| 提案上限 / 验证宽度 | 92 档 | 96 档 |
|---|---:|---:|
| γ3 / W4 | 368 行 | 384 行 |
| γ4 / W5 | 460 行 | 480 行 |
| γ5 / W6 | 552 行 | 576 行 |

同一 C768 / N6144 下，原档两轮八卡全程合并 **29,553.51 tok/s**。加 92 档后，带诊断钩子的两轮分别是 29,853.84 和 30,185.16 tok/s，合并 **30,018.59 tok/s**。去掉钩子后复验一轮，得到 **30,345.12 tok/s**。三组的正式 AL 分别是 4.037、4.047、3.989，均为 γ4 / W5，零失败，正式严格接受率未采到。合并值用总输出除以总历时。由于 92 档复验只有一轮，且中间换过诊断构建，这些数支持保留 92 档，单独由少填几行带来的加速还无法从几组差值里拆出来。

## 同样 90 条请求，宽一档能多花多少时间？

还用同一个 rank 有 90 条的例子。假设 γ4 每条请求平均提交 4.0 个 token，一轮 80 ms。γ5 如果能做到平均 4.4 个，那么一轮到 **88 ms** 就和旧档持平。测出来要是 90 ms，产出会从 4,500 降到 4,400 tok/s。仍用 92 档时，主模型的图已经从 460 行长到 552 行，能不能压在 88 ms 内要实测。

```text
R ≈ 1000 × B × A / T_ms
T_new 的持平上限 = T_old × (B_new × A_new) / (B_old × A_old)
```

B 是一轮实际参加生成的请求数，A 是每条请求实际提交的平均 token 数。T 用完整轮时，草稿、验证和进入下一轮前处在关键路径上的等待都算进去，各流重叠只计经过的墙钟时间。算八卡总吞吐时，同步轮次的总输出除以同一段时间，跨多轮时直接汇总输出和历时。

[![同一批 90 条请求，宽档在 88 ms 与基线持平](../../assets/dspark-speculative-decoding-tuning/round-break-even.svg)](../../assets/dspark-speculative-decoding-tuning/round-break-even.svg)

*图 2　80、88、90 ms 是演算用的轮时，曲线表示候选在不同轮时下的产出。*

<aside class="calculator" aria-labelledby="calc-title">
  <h3 id="calc-title">候选轮时试算</h3>
  <p id="calc-hint">填入同一设备范围里的实际批量、平均提交量和完整轮时。</p>
  <div class="calc-columns">
    <fieldset>
      <legend>基线</legend>
      <label for="base-b">活跃请求数 <input id="base-b" type="number" min="1" step="any" value="90"></label>
      <label for="base-a">每请求提交 token <input id="base-a" type="number" min="0.001" step="any" value="4"></label>
      <label for="base-t">完整轮时（ms） <input id="base-t" type="number" min="0.001" step="any" value="80"></label>
    </fieldset>
    <fieldset>
      <legend>候选</legend>
      <label for="next-b">活跃请求数 <input id="next-b" type="number" min="1" step="any" value="90"></label>
      <label for="next-a">每请求提交 token <input id="next-a" type="number" min="0.001" step="any" value="4.4"></label>
      <label for="next-t">完整轮时（ms） <input id="next-t" type="number" min="0.001" step="any" value="90"></label>
    </fieldset>
  </div>
  <p id="calc-result" class="calc-result" role="status" aria-live="polite">候选 4,400.00 tok/s，基线 4,500.00 tok/s（−2.22%）。轮时低于 88.00 ms 才能超过基线。</p>
</aside>

<script type="module" src="/llm-inference-notes/assets/dspark-tuning-calculator.js"></script>

上面的 4.0 和 4.4 可以用实测的逐位置接受计数来估。用一个便于手算的例子，100 个请求级 Verify 事件里，连续通过前 1 至 5 个位置的次数分别是 90、80、70、60、40。前四个位置合计接受 300 个，第五个再多接受 40 个。假设宽窄两档的前四个位置相同，且不考虑 EOS 和输出长度截断，每轮再加由 Target 提交的一个 token，平均就得到 4.0 和 4.4。若每轮都提满，这两档的严格接受率是 300/400（75%）和 340/500（68%）。严格接受率的分母也变了，这时看清每轮实际提交了多少，才知道加宽带来了什么。

记连续接受长度为 L，在这组假设下，每轮平均提交量也可以写作 `1 + P(L ≥ 1) + … + P(L ≥ γ)`。用线上读数时，注意报告的统计窗口和请求结束时的输出截断。 [Leviathan 等人的投机解码论文，§3.1](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf)

### 比较 γ3、γ4、γ5 的持平轮时

沿用上面的 100 个请求级验证事件。窄到 γ3 时，前三位一共接受 `90 + 80 + 70 = 240` 个草稿，平均每次再有一个由 Target 提交的 token，A 就是 **3.4**。用 γ4 的 **A = 4.0、T = 80 ms** 作基线，实际批量都固定为 90 条，窄档和宽档各有一条持平线。

| 候选档 | 严格接受率（例子） | 每条平均提交 A | 92 档的 Target 图 | 与 γ4 持平的轮时 | 假设量到的轮时 | 算出的单 rank 产出 |
|---|---:|---:|---:|---:|---:|---:|
| γ3 / W4 | 240 / 300 = 80% | 3.4 | 368 行 | 68 ms | 73 ms | 4,191.78 tok/s |
| γ4 / W5 | 300 / 400 = 75% | 4.0 | 460 行 | 80 ms | 80 ms | 4,500.00 tok/s |
| γ5 / W6 | 340 / 500 = 68% | 4.4 | 552 行 | 88 ms | 90 ms | 4,400.00 tok/s |

γ3 的轮时从 80 ms 缩到了 73 ms，但每条提交量少了 15%，得压到 **68 ms** 才能追平。γ5 的提交量多 10%，却用了 90 ms，超过了 **88 ms**。在这组演算中 γ4 的每秒产出最高。表里的毫秒数都是假设值，用它们是为了把选档条件算出来。

两档实际批量一旦不同，持平线也跟着变。比如 γ5 仍平均提交 4.4 个，但这一轮只能带 **88 条**，它的持平线就从 88 ms 变成 `80 × (88 × 4.4) / (90 × 4.0) ≈ 86.04 ms`。算这里的 B 时，应取 trace 或服务日志里的实际批量。客户端并发上限和请求图档都不能替代它。

## γ4 留在了启动命令里，下一轮要对比什么？

早期在 C224 / N1536 压测时，我们把服务往正在运行的批次补进新请求的间隔固定在 24，只对照 γ5 / W6 和 γ4 / W5。缩到 γ4 后，AL 从 4.539 降到 4.132，稳态从 9,791.18 升到 11,501.68 tok/s，全程只从 9,486.39 升到 9,618.50 tok/s。两档各跑了一轮，图形状也跟着宽度变。这给了我们继续试 γ4 的依据。

[![C224 从 γ5 缩到 γ4，稳态增加 17.47%，全程增加 1.39%](../../assets/dspark-speculative-decoding-tuning/c224-width-comparison.svg)](../../assets/dspark-speculative-decoding-tuning/c224-width-comparison.svg)

*图 3　同一 C224 / N1536、补批间隔 24。两档各一次，宽度和对应图形状一并变化。*

继续保留 γ4，把补批间隔从 24 调到 32，全程又到了 11,184.13 tok/s。后来一起改了并发和宽度，C288 / γ3 表现更差，那轮淘汰的是整套组合。想知道 γ3 在 C224 能不能赢，应该把它放回 C224 重新对照。

<details markdown="1">
<summary>四轮的原始指标</summary>

原生 `bench_serving`，每轮 1,536 条、零失败。全程包括并发爬升和最后一批请求结束，稳态取工具定义的 90% 并发窗口。延迟报客户端全程均值。TTFT 是等到首个 token 的时间，TPOT 是首 token 之后平均生成一个 token 所花的时间，E2E 是整条请求从发出到结束的时间。AL 用服务报告值。

| 客户端 C / 补批间隔 | γ / W | 全程 / 稳态输出（tok/s） | 平均 TTFT / TPOT / E2E（ms） | 正式 AL | 严格 Draft 接受率 |
|---|---:|---:|---:|---:|---|
| 224 / 24 | 5 / 6 | 9,486.39 / 9,791.18 | 3,996.34 / 18.47 / 22,890.21 | 4.539 | `NOT_OBSERVED` |
| 224 / 24 | 4 / 5 | 9,618.50 / 11,501.68 | 3,776.88 / 17.87 / 22,055.04 | 4.132 | `NOT_OBSERVED` |
| 224 / 32 | 4 / 5 | 11,184.13 / 12,210.65 | 3,704.68 / 15.13 / 19,179.94 | 4.215 | `NOT_OBSERVED` |
| 288 / 32 | 3 / 4 | 10,720.67 / 9,426.86 | 5,332.29 / 19.44 / 25,214.59 | 3.927 | `NOT_OBSERVED` |

</details>

如果要给这台服务选默认档，下一组就用现有 γ4 / W5 作基线，在 C768 逐个试 γ3 / W4 和 γ5 / W6。每档发同样的 6,144 条，固定输入、预热以及补批间隔 40、低批量放行阈值 2。最大 Target 图分别需要 384 和 576 行。沿用同一组请求数档位，按各自宽度准备图和通信容量，再拿真实 128K 请求验过预热。

跑起来以后，在同一个窗口里看实际批量、回放图档、Draft 和 Verify 的耗时，再量整轮的墙钟时间。接受数据留提案数、接受数、Verify 次数和逐位置计数。没有实测分母时记未观测。实际选档还要看全程吞吐、失败数和延迟。投机解码可以一次提交多个 token，所以除了 TPOT，也看客户端相邻流式输出的间隔（ITL）。业务有固定到达率或尾延迟约束，就按业务条件再比一次。两档差距落在轮间波动里，就留已经验证的配置。 [Brendan Gregg 的 Active Benchmarking](https://www.brendangregg.com/activebenchmarking.html)

| 计划中的负载 | 同组固定什么 | 最值得看的读数 |
|---|---|---|
| C48 / N256 | γ4 对 γ3、γ5，输入和预热相同 | TPOT、ITL、Draft 和 Verify 轮时 |
| C224 / N1536 | γ4 对 γ3、γ5，固定补批间隔 | 全程与稳态输出、每轮验证行数 |
| C768 / N6144 | 固定补批、输入和缓存，验完容量后逐个短筛 | 实际批量、回放档、全程输出和尾延迟 |

这台八卡先留 **γ4 / W5 和 92 档**。92 档已有同负载复验，C768 上的相邻 Verify 宽度还没用同一套服务对照过。

## 如果只把前两个草稿送去验证

回到最初那条请求。DSpark 的草稿主干一次算出四个位置的基础分数，再用轻量的 Markov head 从左往右选 token。比如先选出 `d1`，它就能调整挑选 `d2` 时用的分数。这几次小计算有先后顺序，草稿主干一轮仍只跑一次。论文把这种做法叫**半自回归生成**。 [DSpark 论文，§3.1](https://arxiv.org/abs/2607.05147) · [SGLang 的 Markov 草稿循环](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L257-L299)

草稿还可以给每个位置估一个通过概率。比如第一位通过是 90%，第二位在第一位通过的条件下有 80% 会通过，前两位一起通过就是 72%。第三位的条件概率如果只有 50%，前三位连着通过的概率就降到 36%。这些数用于解释算法。调度器拿模型预测的概率，对照设备上测过的轮时，决定整批请求各自值得验到哪里。假如只有 `d1`、`d2` 被送去验证，主模型收到 `[a, d1, d2]` 三行，最后是否通过仍由主模型的验证规则决定。 [DSpark 论文，§3.2](https://arxiv.org/abs/2607.05147)

[![同样猜四个，固定验证和裁短验证分别送入五行、三行](../../assets/dspark-speculative-decoding-tuning/dspark-one-request.svg)](../../assets/dspark-speculative-decoding-tuning/dspark-one-request.svg)

*图 4　上面按整块验，下面在验证前只保留前两个草稿。*

LMSYS 的 `compact` 实现把每条请求留下的前缀打包，再按总行数找能装下它的图档。比如四条请求各留 2、4、1、3 个草稿，加上各自的 anchor，逻辑输入一共 `3 + 5 + 2 + 4 = 14` 行。裁掉的尾部没有实际验证结果。想知道那些位置本来会不会通过，他们用了一个叫 `cap-accept` 的诊断模式，完整验证，提交时再按窗口截断。我们前面的 Ascend 数据全都用 `static`，所以算的是固定的 `G × W`。 [LMSYS 的验证模式与 Graph 回放说明](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/#verify-modes)

换版本后先核对服务解析结果，再看 trace 中 Verify 的形状。SGLang 的 V4.1 Flash GPU 配方从 checkpoint 解析提案数，文档说明那条固定宽度路径上，单改 `block-size` 不会缩短实际轮时。不同负载确实各有合适的档，再考虑按运行批量分段。vLLM 支持按批量区间配置提案数，SGLang EAGLE 的自适应配置也分段记录接受情况。长上下文里，Draft 和 Target 的 KV 访问成本也要随负载重测。 [SGLang 的 DeepSeek-V4.1 Flash GPU 配方](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx#33-speculative-decoding-dspark) · [vLLM 动态配档](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/dynamic_speculative_decoding.md) · [SGLang EAGLE 自适应配置](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) · [MagicDec](https://proceedings.iclr.cc/paper_files/paper/2025/hash/13f972adf12bdf886583d48cd528002f-Abstract-Conference.html)

## 延伸阅读

- 这次压测里，补批、换后端和专家布局怎么选下一组，见 [推理吞吐提升卡住时，下一组实验怎么选？](inference-tuning-next-experiment.md)。
- HE Xin 把草稿主干和 Markov head 分开讲，适合接着读半自回归生成。 [HE Xin 的 DSpark 解读](https://marsggbo.github.io/blog/2026/20260814-dspark/)
- Ben Ebsworth 从草稿质量讲到验证成本，适合读懂为什么系统还要单独决定验多长。 [DSpark turns speculation into a scheduler](https://benebsworth.com/blog/dspark-speculative-decoding/)
- Himanshu Arora 写出了置信度的条件概率和整批的吞吐目标，也解释了实际服务里为什么要提前决定验证容量。 [Speculative Decoding: DSpark](https://himanshu-arora.com/llm/2026/08/30/dspark.html)

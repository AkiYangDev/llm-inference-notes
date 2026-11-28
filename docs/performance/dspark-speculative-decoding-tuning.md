# 投机解码配档指南：以 DSpark 为例，算清验证宽度与 Graph 档位

普通解码时，主模型每跑一次前向计算，只能为每条正在生成的请求吐出 1 个 token。投机解码换了一种思路：先让轻量的草稿模型（Draft）往后连猜几个 token，再交给主模型（Target）一次性并行核对。连续猜中的那一段可以直接整段提交，遇到第一个猜错的位置，主模型当场补出正确 token，下一轮直接从这个新前缀继续往后生成。

单轮能往前多走几步，付出的代价是每轮多了草稿推理，主模型这一轮也要多算几个验证位置。把这套机制放进真实的多卡推理服务，所谓「配档」其实是在调两个互相牵制的维度：

- **单条请求猜几个（验证宽度 W）**：草稿提案上限记作 γ，主模型对应的验证宽度记作 W。猜少了摊不薄草稿开销，猜多了会拉长主模型单轮耗时，两者之间存在一条可以手算的吞吐持平线。
- **整批请求按多大的静态图来跑（Graph 请求档位 G）**：为了减少每轮下发算子的主机开销，服务会在启动时按几个离散批量预先录好静态计算图（Graph）。档位切太粗会引入大量无效填充，切太密又要多付捕图时间与显存。

这两个维度乘在一起（`G × W`），决定了单张卡每轮要送进模型的输入规模，也直接决定了跨卡通信缓冲该留多大。下文基于单机八张 Ascend A5 压测 DeepSeek-V4.1-Flash（128K 输入、1K 输出、99.90% 热前缀、Prefill 与 Decode 共部署）的实测经历，从一条请求的算账讲到整批请求的图档与选型方法。先看最后留下来的一组关键启动参数：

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

如果这是你第一次接触 SGLang 上的 DSpark 参数，可以先对照下表建立全局坐标，后文会逐项展开它们的计算关系：

| 配置项 | 本文取值 | 在这套配置里的含义 |
|---|---|---|
| `--speculative-dspark-block-size` | `4` | 草稿提案上限 **γ = 4**，每条请求每轮最多猜 4 个 token |
| `--speculative-num-draft-tokens` | `5` | 在本分支里实际管主模型验证宽度 **W = 5**（`γ + 1`，多出的 1 行留给衔接前缀的 anchor） |
| `--tp-size` / `--attn-dp-size` | `8` / `8` | 模型权重 8 卡张量并行，注意力按 8 个 rank 各自处理独立请求（1 rank 对应 1 卡） |
| `--max-running-requests` | `768` | 服务端同时运行上限 768 条，均分到 8 个 rank 即单卡上限 **96 条** |
| `--cuda-graph-bs-decode` | `1 ... 88 92 96` | 预录的静态计算图档位，按**单 rank 请求数**列举；92 档对应 `92 × 5 = 460` 行 |
| `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | `480` | 单 rank 专家通信配额，正好卡在最大档 `96 × 5 = 480` 行上 |
| `SGLANG_RAGGED_VERIFY_MODE` | `static` | 静态验证模式：不论草稿信心高低，每条请求一律按固定宽度 W = 5 送进主模型 |

## 一、单条请求账：猜 4 个草稿，为什么主模型要算 5 行

在矩阵计算里，每送进 1 个待算的 token，就会在输入张量里占 1 行；后文反复提到的「行」，指的就是模型输入里的一个 token 位置。

拿单条请求走一遍。假设上一轮最后敲定的 token 是 `a`，草稿模型接着往后猜出 `d1`、`d2`、`d3`、`d4` 四个候选，送到主模型验证的输入序列其实是 5 个 token：`[a, d1, d2, d3, d4]`。排在最前面的 `a` 通常叫 **anchor**，它在上一轮已经提交过，本轮放回开头用来把草稿接回已有前缀。主模型一次前向并行算出 5 个位置的下一个 token 预测：

- `a` 这一行预测的下一个 token，用来核对草稿 `d1` 猜得对不对；
- `d1` 这一行核对 `d2`，`d2` 核对 `d3`，`d3` 核对 `d4`；
- 最后一行读入 `d4`，顺带给出第 5 个新 token 的预测。

在贪心验证下，不同命中情况对应的实际产出可以一目了然地排开：

| 草稿命中情况 | 严格草稿接受率 | 本轮实际提交的 token | 输出往前推进 |
|---|---:|---|---:|
| 4 个全猜错（首位 `d1` 即被拒） | `0 / 4`（0%） | 仅主模型在 `a` 后补出的 1 个 token | **1 个** |
| 猜中前 2 个（`d1`、`d2` 通过，第 3 位被拒） | `2 / 4`（50%） | `d1`、`d2` + 主模型在第 3 位补出的 1 个 token（第 4、5 行丢弃） | **3 个** |
| 4 个全部猜中 | `4 / 4`（100%） | `d1`、`d2`、`d3`、`d4` + 第 5 行给出的 **bonus token** | **5 个** |

盯着「猜中 2 个」那一行就能看懂投机解码的两个核心指标为什么不能混读：**草稿只通过了 2/4，输出却往前走了 3 个 token**（因为遇到首个拒绝位时，主模型本身已经算出了正确 token，无需白跑）。换成普通解码，生成这 3 个 token 得连跑三轮主模型；投机解码用一次草稿外加一次 5 行宽的主模型验证就走完了三步。

因此看压测报表时，要分清两个经常并排出现的数字：

- **AL（平均接受长度）**：描述每轮验证平均向前推进多少个 token；横向对比不同工具或分支前，先确认它是否把主模型补出的那个 token 算了进去。
- **严格草稿接受率**：只统计草稿模型本身猜对了多少，分子是实际通过的草稿数，分母是实际提案数。

落回本次实测使用的 Ascend 分支（基于早期 SGLang 基线 `2e4eebbc58`），就能理解开头那组容易看错的参数命名：`--speculative-dspark-block-size 4` 控制**每条请求的提案上限**（γ4），而字面上像在管草稿数的 `--speculative-num-draft-tokens 5`，在这里实际管的是 **Target 验证宽度**（W5）。启动校验强制要求 `W = γ + 1`，多计的那一行就是开头的 anchor `a`（对应源码见 [DSpark 参数校验](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/speculative_hook.py#L832-L865) 与 [草稿块的输入结构](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L73-L86)）。

在这份启动配置里，服务打开了 Spec V2、验证模式设为 `static`，草稿注意力和 MoE 通信后端分别选用 `ascend` 与 `ascend_ops`。在 `static` 模式下，就算第三个草稿被主模型拒绝，这 5 行也早已经算完了。把单条请求的 5 行乘到整批活跃请求上，就进入了第二个维度：静态计算图档位。

## 二、整批请求账：为什么 90 条请求会被迫按 96 档执行

### 先看八卡拓扑与静态 Graph 的工作方式

把视角从单条请求放大到八卡服务。这组实测的负载记作 **C768 / N6144**：客户端最多同时保持 768 条在途请求，整场累计发完 6,144 条；服务端运行上限也正好配到 768 条。在 TP8 + Attention DP8 拓扑下，模型权重切分到八张卡，注意力阶段把不同请求平摊到八个 rank 上独立处理（每个 rank 对应一张卡，容量上限 96 条）。

算图档时有一个常见误区：直接拿客户端并发 `768 ÷ 8 = 96` 当作每卡批量。实际上，客户端挂着的在途请求里，有些可能还在服务端队列里等调度，有些正在 Prefill 阶段补算输入；真正决定这一轮用哪档 Decode 图的，是**当下已经进入 Decode 批次的活跃请求数**。本组负载统一使用 131,072 token 输入与 1,024 token 输出，Prefill 与 Decode 部署在同一套服务内，设备实测前缀命中率达 99.90%。高命中让每条新请求只需补算极短的尾页输入，设备绝大部分时间都在跑 Decode，后文所有的轮时和吞吐都建立在这个负载前提下。

再看静态计算图（Graph）的约束。为了避开每轮由主机逐个下发算子的调度开销，服务在启动时会按 `--cuda-graph-bs-decode` 里的离散批量提前录好一批固定形状的计算图，运行时直接挑一张图回放。由于八个 rank 需要协同执行，在这套实现里，**全组每轮必须统一选出能装下最忙那个 rank 的最小档位**，各卡凑不满的空槽统一用 padding 补齐。

旧档位表在 88 之后直接跳到了 96。只要八张卡里最忙的那张卡当前有 90 条请求（有效位置 `90 × 5 = 450` 行），88 档装不下，八张卡就得集体回放 96 档对应的 **480 行**计算图。

我们在旧档表下的设备 trace 里抽查了 16 条记录（每条对应一个 rank 的一轮回放），发现本地实际批量全落在 87 到 92 条之间，却清一色回放了 480 行的 96 档图。这就是我们在 88 和 96 之间插入 **92 档**的直接动因。回到最忙 rank 为 90 条的例子：补入 92 档后，图形状从 480 行降到 **460 行**，最忙卡的尾部填充从 30 行缩到 10 行；同轮里另一张只有 82 条请求的卡也跟着改走 92 档，填充随之降到 50 行。当然，只要八张卡中任意一张达到 93 条，这一轮仍会选回 96 档。

[![同样的 90 条请求使用 96 档或 92 档](../../assets/dspark-speculative-decoding-tuning/verify-graph-tier.svg)](../../assets/dspark-speculative-decoding-tuning/verify-graph-tier.svg)

*图 1　验证宽度固定 5，有效位置都是 450 行。图中放大了尾部填充。*

### 手算 96 档 vs 92 档，并试算自己的批量

把上述规则写成通用公式。设某一轮里第 r 个 rank 实际有 bᵣ 条请求在 Decode，八卡中的最大批量为 Bₘₐₓ。在这条固定验证宽度、各 rank 共用档位的路径上，系统从已捕获档位中选出满足 `≥ B_max` 的最小值作为当轮请求档 G，每条请求按 W 行准备：

```text
B_max = max(各 rank 实际 Decode 请求数)
G = 已捕获档位中 ≥ B_max 的最小值

每 rank 图形状         = G × W
该 rank 实际 Verify 行 = b_r × W
该 rank 填充行         = (G - b_r) × W

全组填充行 = (rank 数 × G - 各 rank 的实际请求数之和) × W
```

代入一组便于手算的八卡批量看看：**90、90、89、88、87、86、84、82 条**（合计 696 条，验证宽度 W = 5）。本轮最大批量 Bₘₐₓ = 90，旧表只有 88 和 96 可选，新表在中间补入了 92：

| 这一轮的形状账 | 用 96 档 | 用 92 档 |
|---|---:|---:|
| 每 rank 图形状 | 480 行 | 460 行 |
| 最忙 rank 填充 | (96 − 90) × 5 = 30 行 | (92 − 90) × 5 = 10 行 |
| 82 条请求的 rank 填充 | (96 − 82) × 5 = 70 行 | (92 − 82) × 5 = 50 行 |
| 八卡实际 Verify 行 | 696 × 5 = 3,480 行 | 3,480 行 |
| 八卡总填充 | (8 × 96 − 696) × 5 = 360 行 | (8 × 92 − 696) × 5 = 200 行 |

切到 92 档后，这一轮八张卡合计少了 **160 个填充位置**（也可以直接按 `8 × (96 − 92) × 5` 心算）。注意这里算的是 Graph 形状里的静态位置数，设备实际省下多少耗时，还要看后端如何处理填充行以及两档的实测轮时。你可以在下面的试算器里填入自己的批量分布验证：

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

### 新档位插在哪里，通信配额怎么跟着变

在相邻旧档 g₁ 与 g₂ 之间插入新档 g，只对最大批量落入区间 `g₁ < Bₘₐₓ ≤ g` 的轮次生效：原本走 g₂ 的轮次改走 g，每轮少填 `rank 数 × (g₂ − g) × W` 个位置。放到本次配置里，在 88 和 96 之间插 92，只影响**最忙 rank 在 89～92 条**的轮次；最大批量在 88 以内时旧档本就装得下，达到 93 时新档依然装不下。统计分布时，一定要先把同一轮 Decode 对应的八个 rank 日志对齐，再数每轮最大批量落在哪个区间。

用一组假设数字看均摊效果：如果 100 轮里有 50 轮的最大批量落在 89～92，每轮少填 160 行，摊到全部 100 轮上就是**平均每轮少填 80 行**。前文抽查的 16 条 trace 记录只够提示我们去试 92 档，真要算实战命中次数，还得拿完整轮次的八卡日志对齐统计。

因此插档一定要先看批量分布再落子：如果最忙 rank 经常摸到 91、92 条，插 90 档就接不住这些轮次；如果大多数轮次只到 90 条，90 档才适合放进候选。实际动手时，先估算新档在整段 trace 里总共能省多少填充行，再实测相邻档的轮时与正式吞吐，同时记下每多加一档带来的启动捕图时间与 Graph 显存开销。

前面调的是单图能装多少条请求（G）；如果要动的是每条请求的 Verify 宽度（W），最大图的行数和跨卡通信配额必须联动修改。启动配置里 `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=480` 正好对应 γ4 / W5 下的 96 档最大 Target 图。准备换到 W6 时，先按表算清新的最大行数，再核对通信后端的容量上限与对齐要求：

| 提案上限 / 验证宽度 | 92 档 | 96 档 |
|---|---:|---:|
| γ3 / W4 | 368 行 | 384 行 |
| γ4 / W5 | 460 行 | 480 行 |
| γ5 / W6 | 552 行 | 576 行 |

最后看 C768 / N6144 同负载下的实测读数（均为 γ4 / W5、零失败，正式严格接受率未采到，合并值用总输出除以总历时计算）：原档位两轮八卡全程合并 **29,553.51 tok/s**（AL 4.037）；加入 92 档并保留诊断钩子的两轮分别跑出 29,853.84 和 30,185.16 tok/s，合并 **30,018.59 tok/s**（AL 4.047）；去掉诊断钩子单独复验一轮，得到 **30,345.12 tok/s**（AL 3.989）。由于干净复验只有一轮，且中间换过诊断构建，这组数据支持保留 92 档，但单独由少填填充行带来的加速还无法从这几组差值里拆出来。

## 三、宽度盈亏账：多猜一个草稿，轮时最多能多花多久

图档解决的是「批次装得紧不紧」，接下来要算另一笔账：**提案从 γ4 放宽到 γ5，每条平均能多提交一点 token，但 92 档下主模型图也从 460 行长到了 552 行，单轮变慢多少以内才算赚？**

继续沿用单 rank 有 90 条请求的例子。假设 γ4 下每条平均提交 4.0 个 token、完整一轮用时 80 ms，单 rank 输出速率是 4,500 tok/s。如果拉宽到 γ5 能把每条平均提交量推到 4.4 个，那么只要整轮压到 **88 ms** 就刚好和旧档打平；可一旦实测拉长到 90 ms，输出速率就会从 4,500 掉到 4,400 tok/s。主模型图涨了近百行后究竟能不能压进 88 ms，必须靠实测确认。

把这笔收支写成两个手算公式：

```text
R ≈ 1000 × B × A / T_ms
T_new 的持平上限 = T_old × (B_new × A_new) / (B_old × A_old)
```

三个变量的口径要对齐：B 是一轮实际参加生成的请求数，A 是每条请求实际提交的平均 token 数，T 取完整轮时，把草稿、验证以及进入下一轮前处在关键路径上的等待全部算进去（多流重叠部分只计实际经过的墙钟时间）。算八卡总吞吐时，同步轮次用全组总输出除以同一段时间，跨多轮则直接汇总总输出与总历时。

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

### 从逐位置接受计数反推平均提交量 A

上面演算用的 4.0 和 4.4，实际可以从线上的逐位置接受计数估出来。拿一组便于手算的样本来说：在 100 个请求级 Verify 事件里，连续通过前 1 至第 5 个草稿位置的次数分别是 90、80、70、60、40。前四个位置累计接受 300 个草稿，第五个位置再多接受 40 个。如果假设宽窄两档在前四个位置表现一致，且暂不计入 EOS 与输出长度截断，每轮再加上由 Target 补出的 1 个 token，平均提交量正好就是 **4.0** 和 **4.4**。

如果每轮都提满上限，这两档对应的严格草稿接受率分别是 `300 / 400`（75%）和 `340 / 500`（68%）。这里藏着一个很常见的阅读陷阱：拉宽后严格接受率从 75% 掉到 68%，是因为分母跟着从 400 扩到了 500，草稿在前四个位置的表现本身并未变化；判断加宽有没有收益，要直接看每轮实际多提交了多少 token。

把单次验证连续通过的草稿长度记为 L，在这组假设下，每轮平均提交量可以写成期望求和 `1 + P(L ≥ 1) + … + P(L ≥ γ)`（推导见 [Leviathan 等人的投机解码论文，§3.1](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf)）。拿线上读数套用公式时，要留意统计窗口口径和请求结束时的输出截断。

### 横向对比 γ3、γ4、γ5，以及批量变化对持平线的影响

沿用上面 100 个请求级验证事件。把提案收窄到 γ3 时，前三位累计通过 `90 + 80 + 70 = 240` 个草稿，加上每轮 Target 提交的 1 个 token，平均提交量 A 降为 **3.4**。固定实际批量 90 条，以 γ4（**A = 4.0、T = 80 ms**）作基线，窄档和宽档各自的持平门槛就能一眼算清：

| 候选档 | 严格接受率（例子） | 每条平均提交 A | 92 档的 Target 图 | 与 γ4 持平的轮时 | 假设量到的轮时 | 算出的单 rank 产出 |
|---|---:|---:|---:|---:|---:|---:|
| γ3 / W4 | 240 / 300 = 80% | 3.4 | 368 行 | 68 ms | 73 ms | 4,191.78 tok/s |
| γ4 / W5 | 300 / 400 = 75% | 4.0 | 460 行 | 80 ms | 80 ms | 4,500.00 tok/s |
| γ5 / W6 | 340 / 500 = 68% | 4.4 | 552 行 | 88 ms | 90 ms | 4,400.00 tok/s |

在这组演示里，γ3 把轮时从 80 ms 缩到 73 ms，可每条提交量少了 15%，必须压进 **68 ms** 才追得平；γ5 虽然多交了 10%，轮时却拉长到 90 ms，超过了 **88 ms** 持平线，因此 γ4 的每秒产出最高。表里的假设轮时用来演示选档条件，实际决策时替换成设备实测轮时即可。

此外，**只要两档实际跑出来的活跃批量不一样，持平线也会跟着挪动。** 比如 γ5 依然平均提交 4.4 个 token，但这一轮只能带起 **88 条**请求，它的持平轮时就会从 88 ms 缩到 `80 × (88 × 4.4) / (90 × 4.0) ≈ 86.04 ms`。代入公式的 B 务必取自 trace 或服务日志里的真实解码批量，客户端并发上限和请求图档都不能代替它。

## 四、八卡实测取舍：为什么先留 γ4，下一轮怎么对照

### C224 早期对照：从 γ5 收窄到 γ4 的依据

早期在 C224 / N1536 压测阶段，我们把服务端往运行批次补进新请求的间隔固定在 24，单变量对比了 γ5 / W6 和 γ4 / W5。收窄到 γ4 后，AL 从 4.539 降到 4.132，但稳态吞吐从 9,791.18 跳到 **11,501.68 tok/s**（+17.47%），全程吞吐也从 9,486.39 升到 **9,618.50 tok/s**（+1.39%）。两档各跑了一轮，验证图形状随宽度一并变化，这组结果给了我们继续沿 γ4 往下调优的依据。

[![C224 从 γ5 缩到 γ4，稳态增加 17.47%，全程增加 1.39%](../../assets/dspark-speculative-decoding-tuning/c224-width-comparison.svg)](../../assets/dspark-speculative-decoding-tuning/c224-width-comparison.svg)

*图 3　同一 C224 / N1536、补批间隔 24。两档各一次，宽度和对应图形状一并变化。*

保持 γ4 不动、把补批间隔从 24 调到 32 后，全程吞吐进一步涨到 **11,184.13 tok/s**。随后我们尝试过把并发和宽度一起动的 C288 / γ3，结果明显变差；那一轮淘汰的是整套组合，真要判断 γ3 在 C224 能不能赢，还须放回 C224 重新对照。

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

### 面向 C768 的下一轮验证清单

如果要为这台八卡服务正式选定默认宽度，下一组对照应当以现有的 γ4 / W5 作基线，在 C768 上逐个验证 γ3 / W4 和 γ5 / W6：每档发同样的 6,144 条请求，固定输入、预热、补批间隔 40 和低批量放行阈值 2；沿用同一组请求数档位表，按各自宽度分别准备最大 Target 图（384 行和 576 行）及对应通信容量，并在正式计时前用真实 128K 请求跑通预热。

压测跑起来之后，把观测项拆成两层对齐（先确认测量对象与瓶颈，思路参考 [Brendan Gregg 的 Active Benchmarking](https://www.brendangregg.com/activebenchmarking.html)）：

- **服务端执行与投机计数**：在同一统计窗口里记录真实解码批量、回放图档、Draft 与 Verify 各自耗时，以及完整轮次的墙钟时间；接受统计保留总提案数、接受数、Verify 次数和逐位置计数，没有实测分母时直接记为未观测。
- **客户端吞吐与延迟体验**：综合核对全程输出吞吐、失败数与延迟。由于投机解码一次会返回多个 token，除了 TPOT，还要同时看客户端相邻流式输出的间隔（ITL）。如果业务有固定到达率或尾延迟约束，再按业务条件单独比一轮；两档差距落在轮间波动里，就留用已经验证过的配置。

| 计划中的负载 | 同组固定什么 | 最值得看的读数 |
|---|---|---|
| C48 / N256 | γ4 对 γ3、γ5，输入和预热相同 | TPOT、ITL、Draft 和 Verify 轮时 |
| C224 / N1536 | γ4 对 γ3、γ5，固定补批间隔 | 全程与稳态输出、每轮验证行数 |
| C768 / N6144 | 固定补批、输入和缓存，验完容量后逐个短筛 | 实际批量、回放档、全程输出和尾延迟 |

现阶段这台八卡服务先留 **γ4 / W5 和 92 档**：92 档已有同负载复验，C768 上相邻的 Verify 宽度尚待在同一套服务上补齐单变量对照。

## 五、静态配档的边界：DSpark 如何动态裁剪草稿长度

前面四节全都站在 `static` 固定宽度上：无论草稿对后面几位有多没把握，主模型每轮都得把 5 行全部算完。如果能在送主模型之前，把把握低的那几个尾部草稿直接裁掉，就能进一步省下无效验证。

### 半自回归生成与逐位置置信度估算

要理解为什么可以按把握裁草稿，先看 DSpark 生成草稿的方式。草稿主干跑一次前向就能算出四个位置的基础分数，随后交给轻量的 Markov head 从左到右依次挑 token，例如先定下 `d1`，再借助它微调挑选 `d2` 时的分数。这几步小计算按先后顺序串着走，但草稿主干每轮只跑一次，论文把这种结构称为**半自回归生成**（算法见 [DSpark 论文，§3.1](https://arxiv.org/abs/2607.05147)，对应代码见 [SGLang 的 Markov 草稿循环](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L257-L299)）。

草稿阶段还能顺带给每个位置估一个条件通过概率。拿一组示意数字说明：假设第 1 位通过概率是 90%，在第 1 位通过的前提下第 2 位有 80% 会通过，那么前两位连续通过的概率就是 72%；如果第 3 位的条件概率掉到 50%，前三位连中的概率就降到 36%。调度器拿这些预测概率对照设备上测好的轮时模型，就能为整批请求各自决定值得验到第几位（详见 [DSpark 论文，§3.2](https://arxiv.org/abs/2607.05147)）。假如某条请求只把 `d1`、`d2` 送去验证，主模型收到的就是 `[a, d1, d2]` 三行，最终能否通过依然由主模型的验证规则决定。

[![同样猜四个，固定验证和裁短验证分别送入五行、三行](../../assets/dspark-speculative-decoding-tuning/dspark-one-request.svg)](../../assets/dspark-speculative-decoding-tuning/dspark-one-request.svg)

*图 4　上面按整块验，下面在验证前只保留前两个草稿。*

### static 与 compact 模式的差异，以及跨框架配档参考

落到具体工程实现，[LMSYS 的验证模式与 Graph 回放说明](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/#verify-modes) 介绍了 `compact` 模式：把各条请求截留后的有效前缀紧密打包，再按整批总行数去挑能装下的图档。比如四条请求分别留下 2、4、1、3 个草稿，各自加上 anchor 后，逻辑输入一共只要 `3 + 5 + 2 + 4 = 14` 行。被裁掉的尾部既然没送去验证，自然看不到它们本来会不会通过；为了排查裁剪策略有没有误杀，他们额外提供了 `cap-accept` 诊断模式，完整跑完验证，只在提交阶段按窗口截断。本文前面所有的 Ascend 实测都跑在 `static` 模式下，所以算的是固定的 `G × W`。

升级版本或跨平台迁移时，改参数前先核对服务实际解析出的配置，再抓 trace 看 Verify 的真实输入形状。例如 [SGLang 的 DeepSeek-V4.1 Flash GPU 配方](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx#33-speculative-decoding-dspark) 会从 checkpoint 自动解析提案数，文档明确说明在那条固定宽度路径上单改 `block-size` 并不会缩短实际轮时。如果不同并发区间的最优档位分化明显，还可以考虑按运行批量分段配档：比如 [vLLM 动态配档](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/dynamic_speculative_decoding.md) 支持按批量区间配置提案数，[SGLang EAGLE 自适应配置](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) 也按批量分段记录接受情况。到了长上下文场景，Draft 和 Target 的 KV 访问成本都要随负载重新实测（长上下文投机代价分析可参考 [MagicDec](https://proceedings.iclr.cc/paper_files/paper/2025/hash/13f972adf12bdf886583d48cd528002f-Abstract-Conference.html)）。

## 延伸阅读

- 这次压测里补批节奏、通信后端和静态专家布局怎么选下一组，见 [推理吞吐提升卡住时，下一组实验怎么选？](inference-tuning-next-experiment.md)。
- [HE Xin 的 DSpark 解读](https://marsggbo.github.io/blog/2026/20260814-dspark/) 把草稿主干与 Markov head 拆开讲得很清楚，适合接着读半自回归生成。
- Ben Ebsworth 的 [DSpark turns speculation into a scheduler](https://benebsworth.com/blog/dspark-speculative-decoding/) 从草稿质量一路讲到验证成本，能帮着理解为什么系统要单独决策「验多长」。
- Himanshu Arora 的 [Speculative Decoding: DSpark](https://himanshu-arora.com/llm/2026/08/30/dspark.html) 给出了置信度的条件概率推导与整批吞吐目标，也解释了实际服务为何需要提前锁定验证容量。

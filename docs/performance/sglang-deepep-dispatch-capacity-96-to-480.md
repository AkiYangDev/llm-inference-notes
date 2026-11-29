# 每卡 96 条请求，DeepEP 派发容量为什么要配到 480？

把 768 条运行请求分到八张卡，每张卡最多 96 条。可翻开这次的启动脚本，派发容量填的是 480。要算出这个数，得先看进专家层之前，一条请求在主模型验证时占几行。**这套 DSpark 配置每条核对 5 个位置，所以 96 条要准备 `96 × 5 = 480` 行。**

下面这行放在启动 SGLang 的命令前，取自 DeepSeek-V4.1-Flash 在八张 Ascend 950DT 上的 C768 实跑配置。Attention DP8 把请求分到 8 个注意力 rank，本例每个 rank 对应一张卡。运行构建以 SGLang `2e4eebbc58` 为基础，还带了 Ascend 后端补丁。 [完整的 128K 启动配置](deepseek-v41-flash-128k-launch-config.md)

```bash
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=480
```

## 派发发生在专家算之前

先跟着一行输入走过一个 MoE 层。路由器从一组专家里挑出几个来处理这一行，专家可能在本卡，也可能在别的卡。**Dispatch（派发）**把输入送到专家所在的 rank。专家算完，**Combine（合并）**再把结果送回来，按权重合成这一行的输出。

[![一行输入经过路由器，派发给两个 rank 上的专家，结果返回后合成一行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/01-row-dispatch.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/01-row-dispatch.svg)

*图 1　用两个专家示意一行输入的来回。DeepSeek-V4.1 主模型每个位置选 6 个路由专家。*

如果这轮正好准备了 480 个输入位置，送进派发器的状态张量有 480 行，每行是一段模型状态。只看主模型的 6 个路由专家，编号表就有 480 行、每行 6 列。`480` 数的是送入的行。专家收到的工作量则要按路由统计，还会叠加其它 rank 发来的输入。 [DeepEP 的派发调用](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L856-L881) · [接收计数与有效路由](deepep-received-vs-valid-routes.md)

## 一条请求变成 5 行，96 条变成 480 行

普通 Decode 每条请求每轮推进一个位置。开 DSpark 后，草稿模型先猜 4 个 token，主模型带上上一轮确认的起点一起核对。图上就是 **1 个起点 + 4 个草稿位置**。即使最后只接受前两个草稿，进入主模型的一批位置已经按 5 行准备好了。

[![DSpark 主模型每条请求核对起点和四个草稿位置，共五行；九十六条对应四百八十行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/02-verify-width.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/02-verify-width.svg)

*图 2　图档按请求数写，派发输入按展开后的行数算。*

对应到实际命令，这轮写的是 `--speculative-dspark-block-size 4` 和 `--speculative-num-draft-tokens 5`。后一个参数名带 `draft`，但在这条 DSpark 路径里要填完整的验证宽度。核对脚本时，把最后生效的宽度写在图档旁边，避免把 4 和 5 用反。 [DSpark 参数约束](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/speculative_hook.py#L845-L879)

先按并行分组算出每 rank 的运行上限。C768 用 Attention DP8，`768 ÷ 8 = 96`。再看实际捕获的最大图档，这组也确实有 96 档，所以主模型最大档按 480 行准备。下表是同类八卡拓扑的手算。换并行方式时，直接检查进入派发器的本地输入形状。服务同时接走图和不走图的 Decode 时，两条路径的最大输入都要核对。 [解码图档怎么核对](deepseek-v41-flash-decode-graph-buckets.md)

| 八卡场景 | 每 rank 配置上限 | 主模型验证宽度 | 最大档覆盖相同请求数时的行数 |
| --- | ---: | ---: | ---: |
| 服务上限 256 | 32 | 5 | 160 |
| 服务上限 768 | 96 | 5 | 480 |
| 服务上限 896 | 112 | 5 | 560 |

`480` 还要和**本轮的图输入**分开看。比如一轮在用组内最大批量选档，最忙的 rank 有 90 条。它有 `90 × 5 = 450` 个有效位置。旧表只有相邻的 88、96 档时，会用 96 档，按 480 行准备，含 30 行填充。加 92 档之后，这一轮变成 460 行，填充减到 10 行。只要服务仍保留 96 档，而且后续请求量有机会用上，按最大档设计的 480 行预算仍然有用。 [固定版本的选档与图输入形状](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1715-L1729)

[![真实 90 条对应 450 个有效位置，96 档准备 480 行，92 档准备 460 行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/03-real-graph-and-capacity.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/03-real-graph-and-capacity.svg)

*图 3　用最忙 rank 的同一轮演算。图形状和派发器自己的 padding 可以在两处发生，实际进入算子的尺寸按后端核对。*

## 同一个环境变量，DeepEP 和 MC2 会怎么用

先看原生 **DeepEP low latency**。SGLang 读入这个值，拿它与隐藏维度、通信组大小和专家数一起估通信缓冲，运行时再把它传给 `low_latency_dispatch`。把上限加大，可能首先增加的是预留空间。相同输入形状能不能跑得更快，要用压测看。固定版本的 DeepEP dispatcher 构造时还有 `<= 1024` 的检查，换后端或运行时库要核对该路径自己的上限。 [DeepEP 缓冲估算](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L221-L251) · [环境变量与构造校验](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L395-L409)

在 **AscendOps 的 MC2 low latency** 路径，这个固定版本把同名变量当作补齐尺寸 `pad_bs`。输入超过它就报错，小于它则补行，并通过掩码标记真实数据。例如回放图送进来 460 行，MC2 仍配置了 480，它可以在图之后再补到 480。要看减少的填充有没有传到通信算子，就读这个算子的实际输入形状。 [AscendOps 的输入检查与填充](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L207-L245)

[![DeepEP low latency 把上限用于缓冲估算和派发入口，AscendOps MC2 low latency 用它限制并补齐输入形状](../../assets/sglang-deepep-dispatch-capacity-96-to-480/04-backend-boundaries.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/04-backend-boundaries.svg)

*图 4　两条都读这个环境变量，代码如何使用它要看实际后端。*

C768 的实跑脚本用了带补丁的 `ascend_ops`，主模型 Decode 配 `fused_op`。上文固定的上游基线解析 `fused_op` 会直接报错。想复现 C768，先对齐支持该模式的构建，再确认主模型和草稿的实际后端。即使在同一个 worker 进程里，主模型和草稿模型也可能走不同的后端。 [基线对 fused_op 的解析](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L127-L150) · [带补丁的 MegaMoE 对照](deepseek-v41-flash-megamoe-decode.md)

Prefill 处理的是输入，可能一次交给专家层一个很长的分块。用 `--deepep-mode auto` 时，这版遇到处理新输入的 Extend 会选 Normal，解码则走 Low Latency。排查 128K Prefill 的通信分轮，先看生效的 Prefill chunk 和 Ascend 的 `DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS`。解码的 480 行按最大验证档另算。 [DeepEP auto 的模式选择](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L344-L362) · [Ascend 长序列环境变量](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/environment_variables.mdx)

## C896 为什么主模型 560，草稿却要单独核对

服务上限设成 896 后，每 rank 112 条，主模型按验证宽度 5 要准备 560 行。首次捕图时，草稿侧用的 MC2 也拿到了 560 这个补齐值。该次实际调用的算子校验上限是 512 行，日志报 `xDim0=560` 超范围。这是草稿侧的输入形状错，调大通用上限会让它继续超范围。

那次修改让主模型保留 560，草稿 MC2 使用该构建实际需要的 **448**。分开后捕图与短请求通过，之后真实 128K 预热又遇到了设备 OOM，所以这轮没有正式吞吐。这里的 448 对应当时草稿图在每 rank 112 条、每条铺 4 行的实现。别的草稿算法、模型或后端，要重新看草稿自己的输入张量和补齐规则。 [草稿模型后端选择的代码讨论](https://github.com/sgl-project/sglang/pull/53715) · [C896 两次失败的时间线](sglang-serving-capacity-128k-warmup-oom.md)

[![C896 主模型要 560 行，草稿 MC2 初次补齐到 560 超过了该算子的 512 行上限，分开后草稿用 448 行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/05-target-and-draft.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/05-target-and-draft.svg)

*图 5　上、下两条路径是同一套候选配置的主模型和草稿侧。512 是本轮碰到的实际算子约束。*

## 容量从 192 收到 160，实测快了多少

用原生 DeepEP 的 C256 做单变量对照。八张 Ascend 950DT、Attention DP8、服务上限 256，每 rank 32 条，主模型验证宽度 5，最大档 32。把环境变量从 192 收到 160，两者都覆盖 160 行主模型验证图。正式每轮发 1,536 条，128K 输入、1K 输出，同一热前缀，设备缓存命中约 99.90%。原配置跑两轮，改动跑一轮。

| 同负载正式结果 | 192，第 1 轮 | 192，第 2 轮 | 160，单次 |
| --- | ---: | ---: | ---: |
| 全程输出吞吐（tok/s） | 11,881.09 | 12,096.37 | 12,030.40 |
| 原生稳态输出吞吐（tok/s） | 13,447.41 | 13,467.53 | 12,951.01 |
| 全程平均 TTFT（ms，发出到首 token） | 4,472.11 | 4,208.56 | 3,960.02 |
| 全程平均 TPOT（ms/token，首 token 后平均单 token 时间） | 15.82 | 16.01 | 16.20 |
| 全程平均 E2E（ms，发出到收到完整应答） | 20,658.09 | 20,584.12 | 20,529.42 |
| 完成 / 失败 | 1,536 / 0 | 1,536 / 0 | 1,536 / 0 |
| 草稿数 / 验证宽度 | 4 / 5 | 4 / 5 | 4 / 5 |
| 正式平均接受长度 AL（输出 token/次验证，近似） | 4.183 | 4.310 | 4.154 |
| 正式严格草稿接受率 | 未采到 | 未采到 | 未采到 |

独立的 256 条诊断里，192 的严格接受率为 **200,153 / 249,452 = 80.24%**，做了 62,363 次验证。160 的严格接受率为 **200,751 / 247,080 = 81.25%**，做了 61,770 次验证。这是另外采的两轮，和上表分别解读。

[![容量从 192 调到 160 后，全程输出落在两轮旧结果区间内，稳态低于旧配置两次](../../assets/sglang-deepep-dispatch-capacity-96-to-480/06-capacity-benchmark.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/06-capacity-benchmark.svg)

*图 6　同一工具读两个窗口。短横线是两轮 192 的范围，蓝点是 160 的单次结果。*

160 能跑通，全程输出落在 192 的两轮之间。原生稳态三轮分别取了 84.14、64.86、48.96 秒，160 的稳态吞吐低于旧配置两次。候选只跑了一轮，归档也没有单列改动前后的通信缓冲占用。**160 满足这套形状，全程未见明确提速。** 想判断它值不值得留，再对同一负载复跑，补上实际缓冲占用。

如果还在选启动项，先确认 A2A 后端家族和每个模型实际走的阶段模式，再按这里的办法算容量。 [主模型、草稿与两份 AscendOps 配置](sglang-ascend-moe-prefill-target-draft-backends.md)

## 改脚本前，把三个值抄下来

第一处是 **每 rank 的最大请求档位**，来自实际捕图列表。第二处是**每条请求的验证宽度或实际输入展开规则**，主模型与草稿分开看。第三处是**当前后端支持的输入上限和 padding 规则**。先把前两项算成各自的最大输入形状，再和第三项核对，最后才填环境变量。

在服务所在的容器里，把 `SERVER_PID` 改成实际处理请求的 worker PID，回读这个进程的环境变量。再把 `SERVER_LOG` 改成它的日志路径，找捕图档位和输入形状。若日志只有请求数，用已有的图采样或 trace 核对派发器收到的行数，顺便记下这一轮属于主模型还是草稿模型。

```bash
SERVER_PID=12345  # 换成服务 worker 的 PID
SERVER_LOG=./server.log
tr '\0' '\n' < "/proc/$SERVER_PID/environ" |
  rg '^SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK='
rg -n -i -C 2 'capture|cuda_graph_bs|xDim0|padded batch|num_max_dispatch_tokens_per_rank|ascend_ops decode got|Prefill batch|Decode batch' "$SERVER_LOG"
```

改完先验证主模型和草稿的最大捕图形状，再拿真实长度预热，最后在同并发、同提示词和同缓存命中下比全程与稳态。看到 `xDim0` 的上界报错，就查报错的那个后端和输入形状。最终留下能覆盖实际最大输入、跑过真实长度预热的容量，再用同负载数据判断是否值得保留更大的余量。

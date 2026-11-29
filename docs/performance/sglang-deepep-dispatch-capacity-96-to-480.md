# 每卡 96 条请求，DeepEP 派发容量为什么要配到 480？

把 768 条运行请求平摊到八张卡，每张卡最多只跑 96 条。可翻开启动脚本，每卡派发容量填的却是 **480**。要算清这个 5 倍的来历，关键是看数据进专家层之前，一条请求在主模型验证时到底展开成了几行。**这套 DSpark 投机解码配置每条请求要并行核对 5 个位置，所以每卡 96 条请求必须按 `96 × 5 = 480` 行准备。**

下面这行环境变量放在启动 SGLang 的命令之前，取自 DeepSeek-V4.1-Flash 在八张 Ascend 950DT 上的 [C768 完整 128K 启动配置](deepseek-v41-flash-128k-launch-config.md)。服务采用 Attention DP8，请求分摊到 8 个注意力 rank，在本例中每个 rank 正好对应一张卡；实跑构建以 SGLang `2e4eebbc58` 为基础，叠加了 Ascend 后端补丁。

```bash
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=480
```

## 派发发生在专家算之前

先跟着一行数据走完一个 MoE（混合专家）层。数据进来后，路由器从众多专家里挑出几位来处理这一行，被选中的专家可能就在本卡，也可能放在其他卡上。**Dispatch（派发）**负责把这一行输入通过跨卡通信送到对应专家所在的 rank；各专家算完之后，**Combine（合并）**再把多份结果传回原卡，按路由权重加权合成这一行的最终输出。

[![一行输入经过路由器，派发给两个 rank 上的专家，结果返回后合成一行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/01-row-dispatch.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/01-row-dispatch.svg)

*图 1　用两个专家示意一行输入的来回。DeepSeek-V4.1 主模型每个位置选 6 个路由专家。*

对照 [`deepep.py` 的派发调用](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L856-L881)，如果这一轮单卡正好准备了 480 个输入位置，送进派发器的状态张量就有 480 行，每行对应一个位置的隐状态；只看主模型每个位置挑 6 个路由专家，路由编号表就是 480 行、每行 6 列。这里容易混掉两个数，`480` 数的是**本卡送出去多少行**，至于每张卡上的专家实际收到多少份活，要看全组八张卡的路由分布叠加，详见 [接收计数与有效路由](deepep-received-vs-valid-routes.md)。

## 一条请求变成 5 行，96 条变成 480 行

普通 Decode 下，每条请求每轮只推进 1 个新位置，96 条请求就是 96 行。开启 DSpark 投机解码后，草稿模型先往后猜 4 个候选 token，主模型核对时必须带上上一轮已经确认的最后 1 个位置作为起点，因此在计算图里每条请求固定展开成 **1 个起点 + 4 个草稿位置 = 5 行**。哪怕最终只猜中了前两个草稿，进入主模型前这一批位置已经按 5 行准备好了。

[![DSpark 主模型每条请求核对起点和四个草稿位置，共五行；九十六条对应四百八十行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/02-verify-width.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/02-verify-width.svg)

*图 2　图档按请求数写，派发输入按展开后的行数算。*

落到启动命令里，这轮配置写的是 `--speculative-dspark-block-size 4` 和 `--speculative-num-draft-tokens 5`。后一个参数名字虽然带着 `draft`，但在 [`speculative_hook.py` 的 DSpark 参数约束](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/speculative_hook.py#L845-L879) 里，它实际填的是包含起点在内的完整验证宽度。平时核对脚本时，最好把最终生效的验证宽度记在图档旁边，免得把 4 和 5 填反。

算派发容量时，先按并行分组算出每 rank 的运行上限。C768 采用 Attention DP8，`768 ÷ 8 = 96`；再对照 [解码图档核对方法](deepseek-v41-flash-decode-graph-buckets.md) 确认实际捕获的最大图档也确实包含 96 档，由此得出主模型最大档需要准备 480 行。下表列出了同类八卡拓扑下的手算对照；如果换了其他并行方式，直接看进入派发器的本地输入形状，若服务同时存在走图和不走图的 Decode，两条路径的最大输入都要分别核对。

| 八卡场景 | 每 rank 配置上限 | 主模型验证宽度 | 最大档覆盖相同请求数时的行数 |
| --- | ---: | ---: | ---: |
| 服务上限 256 | 32 | 5 | 160 |
| 服务上限 768 | 96 | 5 | 480 |
| 服务上限 896 | 112 | 5 | 560 |

还要把环境变量里的 `480` 和**某一轮真实的图输入行数**区分开。拿组内最大批量选档（见 [`decode_cuda_graph_runner.py` 的选档与图输入形状](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1715-L1729)）举个例子，假设这一轮最忙的 rank 上有 90 条请求，对应 `90 × 5 = 450` 个有效位置。旧档位表在 `88` 后面直接跳到 `96`，这一轮只能选 96 档，按 480 行准备（包含 30 行填充）；补上 `92` 档后，这一轮改用 92 档，图输入降到 460 行（填充降到 10 行）。但只要服务依然保留着 96 档、且后续高峰期仍可能跑到 93–96 条，按最大档留出的 480 行派发容量就依然必要。

[![真实 90 条对应 450 个有效位置，96 档准备 480 行，92 档准备 460 行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/03-real-graph-and-capacity.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/03-real-graph-and-capacity.svg)

*图 3　用最忙 rank 的同一轮演算。图形状和派发器自己的 padding 可以在两处发生，实际进入算子的尺寸按后端核对。*

## 同一个环境变量，DeepEP 和 MC2 会怎么用

名字里虽然写着 `DEEPEP`，但不同 MoE 后端读取这个环境变量后的用法完全不同，这是实际调参时最容易看走眼的地方。

在原生 **DeepEP low latency** 路径里，它是**缓冲预算上限**。SGLang 在 [`deepep.py` 的缓冲估算](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L221-L251) 里用它结合隐藏维度、通信组大小和专家数来估算通信缓冲区，运行时再传给 `low_latency_dispatch`；把上限调大，最先增加的是预留通信缓冲，同样输入形状下能不能更快只能靠压测验证。此外，固定版本的 [DeepEP dispatcher 构造校验](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L395-L409) 带有 `<= 1024` 的硬性检查，换后端或运行时库前要核对各自上限。

而在 **AscendOps 的 MC2 low latency** 路径里，这个固定版本把同名变量当成了**强制补齐尺寸 `pad_bs`**（见 [`ascend_ops.py` 的输入检查与填充](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L207-L245)）。输入行数超过它就直接报错；输入行数小于它，则会用掩码标记真实数据，并把输入**补齐到 `pad_bs`**。哪怕回放图靠 92 档把输入从 480 行缩成了 460 行，只要 MC2 侧仍配着 480，它依然会在图之后把 460 行重新补回 480 行。想确认减少的填充究竟有没有传进通信算子，必须直接读算子的实际输入形状。

[![DeepEP low latency 把上限用于缓冲估算和派发入口，AscendOps MC2 low latency 用它限制并补齐输入形状](../../assets/sglang-deepep-dispatch-capacity-96-to-480/04-backend-boundaries.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/04-backend-boundaries.svg)

*图 4　两条都读这个环境变量，代码如何使用它要看实际后端。*

具体到 C768 的实跑脚本，它用的是带补丁的 `ascend_ops`，主模型 Decode 配成了 `fused_op`（上游基线 `2e4eebbc58` 在 [`utils.py` 解析配置](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L127-L150) 时会直接拒绝 `fused_op`）。复现 C768 前要先对齐支持融合的构建（详见 [带补丁的 MegaMoE 对照](deepseek-v41-flash-megamoe-decode.md)），并确认主模型和草稿各自生效的后端，因为同一个 worker 进程里主模型和草稿也可能走不同的实现。

至于 Prefill 阶段，它一次交给专家层的往往是很长的输入分块。开启 `--deepep-mode auto` 时，[`utils.py` 的模式选择](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/layers/moe/utils.py#L344-L362) 会在处理新输入的 Extend 阶段选 Normal 模式，解码阶段才走 Low Latency。排查 128K Prefill 的通信分轮时，要查生效的 Prefill chunk 和 [Ascend 长序列环境变量文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/environment_variables.mdx) 里的 `DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS`，和解码侧按最大验证档算出的 480 行是两笔分开的账。

## C896 为什么主模型 560，草稿却要单独核对

把服务上限拉到 896 后，每 rank 上限变成 112 条，主模型按验证宽度 5 需要准备 `112 × 5 = 560` 行。首次捕图时，因为主模型和草稿共用同一个派发上限，草稿侧走的 MC2 也拿到了 `560` 作为补齐值；可草稿实际调用的那个算子校验上限只有 **512 行**，日志立刻报 `xDim0=560` 越界。这种报错出在草稿侧的输入形状上界，如果盲目继续调大通用环境变量，只会让它继续超范围。

随后我们把主模型和草稿分开配置，主模型保留 560，草稿 MC2 改为该构建实际需要的 **448**（对应当时草稿图每 rank 112 条、每条铺 4 行的实现，背景见 [PR #53715 的草稿后端讨论](https://github.com/sgl-project/sglang/pull/53715)）。拆开之后捕图与短请求全部通过，不过后续真实 128K 预热又撞上了设备 OOM，因此这一档没有正式吞吐样本（完整过程见 [C896 两次失败的时间线](sglang-serving-capacity-128k-warmup-oom.md)）。如果换了其他草稿算法、模型或后端，需要按草稿自己的输入张量和补齐规则重新核算。

[![C896 主模型要 560 行，草稿 MC2 初次补齐到 560 超过了该算子的 512 行上限，分开后草稿用 448 行](../../assets/sglang-deepep-dispatch-capacity-96-to-480/05-target-and-draft.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/05-target-and-draft.svg)

*图 5　上、下两条路径是同一套候选配置的主模型和草稿侧。512 是本轮碰到的实际算子约束。*

## 容量从 192 收到 160，实测快了多少

既然派发容量只要盖住最大验证行数就够，那把多余的余量收紧，会不会让服务跑得更快？我们在原生 DeepEP 的 C256 上做了一次单变量对照。八张 Ascend 950DT、Attention DP8、服务上限 256（每 rank 32 条）、主模型验证宽度 5、最大图档 32，主模型最大验证图正好是 `32 × 5 = 160` 行。把环境变量从 192 收到 160（两者都能盖住 160 行），每轮发送 1,536 条 128K/1K 热前缀请求（设备缓存命中约 99.90%），原配置 192 跑两轮，改动后的 160 跑一轮。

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

另外在独立采样的 256 条诊断波次里，192 的严格接受率为 **200,153 / 249,452 = 80.24%**（62,363 次验证），160 的严格接受率为 **200,751 / 247,080 = 81.25%**（61,770 次验证）；这两轮属于独立诊断窗口，与上表分开解读。

[![容量从 192 调到 160 后，全程输出落在两轮旧结果区间内，稳态低于旧配置两次](../../assets/sglang-deepep-dispatch-capacity-96-to-480/06-capacity-benchmark.svg)](../../assets/sglang-deepep-dispatch-capacity-96-to-480/06-capacity-benchmark.svg)

*图 6　同一工具读两个窗口。短横线是两轮 192 的范围，蓝点是 160 的单次结果。*

结果很平实。160 可以顺利跑通，全程输出（12,030.40）正好落在两轮 192（11,881.09 与 12,096.37）的区间之内；三轮原生稳态窗口分别持续 84.14、64.86 和 48.96 秒，160 的稳态吞吐略低于旧配置两次。由于候选只跑了一轮、且归档没有单独记录改动前后的通信缓冲显存占用，目前的判断只能给到**“160 满足这套形状，但全程未见明确提速”**；如果想确认缩容是否值得保留，还需要同负载复跑并补采实际缓冲占用。如果还在选后端启动项，可以先对照 [主模型、草稿与两份 AscendOps 配置](sglang-ascend-moe-prefill-target-draft-backends.md) 锁定 A2A 后端家族和每个模型的阶段模式，再回到这里算容量。

## 改脚本前，把三个值抄下来

动这个环境变量之前，先把三个数抄在纸上核对。第一是**每 rank 的最大请求档位**，直接看实际捕图列表；第二是**每条请求的验证宽度或展开规则**，主模型和草稿分开算；第三是**当前后端支持的输入上限与 padding 规则**。先把前两项相乘算出各自的最大输入行数，再和第三项对上，最后才落笔填环境变量。

在服务容器里，把下面命令中的 `SERVER_PID` 换成实际处理请求的 worker PID，就能直接回读进程生效的环境变量；再把 `SERVER_LOG` 换成对应日志路径，检索捕图档位和输入形状。如果日志里只打印了请求数，可以结合图采样或设备 trace 核对派发器实际收到的行数，同时记清楚这一轮属于主模型还是草稿模型。

```bash
SERVER_PID=12345  # 换成服务 worker 的 PID
SERVER_LOG=./server.log
tr '\0' '\n' < "/proc/$SERVER_PID/environ" |
  rg '^SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK='
rg -n -i -C 2 'capture|cuda_graph_bs|xDim0|padded batch|num_max_dispatch_tokens_per_rank|ascend_ops decode got|Prefill batch|Decode batch' "$SERVER_LOG"
```

改完配置后按固定顺序验收，先确认主模型和草稿的最大捕图形状都过关，再用真实长度做预热，最后在同并发、同提示词和同缓存命中下比较全程与稳态表现。只要日志里出现 `xDim0` 越界，就立刻定位报错的是哪个后端、输入形状是多少；最终留下的容量值，以“能覆盖实际最大输入、跑过真实长度预热、同负载数据无回退”为准。

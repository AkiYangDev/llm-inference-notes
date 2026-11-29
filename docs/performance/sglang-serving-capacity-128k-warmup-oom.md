# 服务能启动，128K 预热为什么会 OOM？SGLang 的三个容量参数怎么配

服务启动了，短请求也能返回。换成一条真正的 128K 输入做预热，设备却报了显存不足，也就是 OOM。这是在八张 Ascend 950DT 上跑 DeepSeek-V4.1-Flash、尝试把服务运行上限设到 896 时碰到的情况。后面几张卡还报了通信超时，正式压测没能开始。

先看跑完正式测试的 C768。客户端最多挂着 768 条尚未完成的请求，服务运行上限也配成 768。八卡采用 TP8 和 Attention DP8，处理输入和生成输出都在同一个服务。下文按实测所用的 SGLang 基线 `2e4eebbc58` 讲解。下面是已有 `python3 -m sglang.launch_server` 命令里的三行参数，放在命令末尾时，上一行也需要用反斜杠续上。 [完整的 128K 启动配置](deepseek-v41-flash-128k-launch-config.md)

```bash
    --mem-fraction-static 0.84 \
    --max-total-tokens 524288 \
    --max-running-requests 768
```

**`0.84` 管启动时静态内存预算，`524288` 是 KV 池的逻辑 token 容量上限，`768` 是服务配置的运行请求上限。** 前一个数按显存算，中间按 token 槽位算，最后一个按请求条数算。下面沿着启动、接入长请求、进入解码这条路径，把三个数放回各自起作用的位置。 [固定版本参数定义](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/schedule.py#L28-L56)

## 服务起来以后，显存还会怎么用

模型启动时先加载权重，再准备 KV 池。KV 是前面 token 已经算好的注意力键和值，后续生成可以复用。可以把池想成一排先分配好的存储位置。请求进来后才占用其中几格，结束后能够释放，常用前缀也可以留下来给下一条请求复用。本例启动时还会捕获 Decode 的执行图，把固定形状的设备操作提前录下来。

真正的 128K 请求进来，先由 Prefill 处理输入。输入很长时通常按块执行。每个块还会用到前向中间张量、算子临时区，以及通信所需的缓冲。接上 Decode 后，生成的 token 又会陆续占用 KV 槽位。所以看到“可用”两个字时，要先问它指什么。启动后还有多少 GiB 空闲，是设备显存的账。已有 KV 池还能塞多少 token，是池内的账。真正跑到长输入时，还要量一下中间张量和其它运行时分配抬起了多高的峰值。

[![服务依次经过准备模型和缓存、捕获解码图、短请求验证和真实长前缀预热，发生的分配各不相同](../../assets/sglang-serving-capacity-128k-warmup-oom/01-startup-vs-warmup.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/01-startup-vs-warmup.svg)

*图 1　短请求通过后，还有真实长度的 Prefill 要验证。捕获 Decode 图只覆盖了启动所用的图形状。*

热前缀压测尤其容易在这一步判断错。正式流量能命中长前缀，前提是设备上已经把那段缓存建出来。清缓存后，第一批真实长度的预热会经历尚未建立长前缀缓存的阶段。验证时先读 `#new-token` 和 `#cached-token`，确认它确实算过长输入。只用几个 token 的短请求检查接口，观察不到这次长 Prefill 的峰值。

## `--mem-fraction-static 0.84`，先算能给 KV 池多少显存

名字里的 `static` 指模型权重、KV 池等启动时要常驻的分配。这个版本算池时，先测加载模型前的可用显存，再从当前可用显存扣掉留给运行时的余量。普通路径里，这笔余量按 `加载前可用显存 × (1 − mem_fraction_static)` 计。已有其他占用时，按实测的加载前可用显存算。多卡运行还会用到跨 rank 的可用显存统计。 [加载前测量](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/distributed/bootstrap.py#L209-L232) · [KV 池显存预算](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3302-L3353)

举个方便手算的例子。某个 worker 加载前可用 **64 GiB**，权重等常驻之后还剩 **28 GiB**。假设这一例没有其它额外保留项，配 `0.84` 时，运行时余量为 `64 × 0.16 = 10.24 GiB`，留给 KV 池配置器的预算约是 `28 − 10.24 = 17.76 GiB`。把比例收至 `0.80`，重新计算后，配置器的 KV 预算少约 **2.56 GiB**。如果池原先按显存预算分到最大，缩池可以为运行留出更多余量。如果两个比例算出的池都高于 `--max-total-tokens`，最后可能仍分出同样大小的池。想验证这次有没有真正腾出显存，先回读生效的池容量，再看最紧张 rank 的空闲显存。

[![示意算例以加载前 64 GiB 为基数，常驻占去 36 GiB，0.84 时 KV 池预算 17.76 GiB、运行时余量 10.24 GiB](../../assets/sglang-serving-capacity-128k-warmup-oom/02-static-memory-budget.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/02-static-memory-budget.svg)

*图 2　这是演算，64、28 都是示例值。实测服务还要看图、缓存和其它常驻分配后的剩余显存。*

因此遇到真正在长 Prefill 分配中间张量时报 OOM，可以试着多留运行空间，再核对缩过的 KV 池是否还装得下最长请求。遇到的是加载模型后按当前比例算不出正的 KV 预算，方向就可能相反，源码会报静态比例过低。先读第一条失败发生在哪一步，再决定往哪边改。 [静态预算不足的错误分支](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3350-L3373)

## `--max-total-tokens 524288`，再算池最终能放多少槽位

`--max-total-tokens` 给 KV 池加一个 token 数上限。框架先用可用内存、模型和缓存布局算出能分配多少，然后取与用户上限的较小值，配置器再按实际布局处理页对齐。例如命令写的是 524,288，某个简化配置按显存算出的容量是 400,050，按 128 向下对齐后是 400,000。此时把命令里的 524,288 往上加，启动日志中的 `max_total_num_tokens` 仍可能是 400,000。反过来，如果池已经比工作负载需要的大，降低显式上限可以让配置器少分一些槽位。 [池容量取较小值](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3414-L3441) · [按字节算池再套上限](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3529-L3566)

用这次的 128-token 页做个简化算例。若某个 worker 的逻辑 KV 池报 **524,288**，可按 **4,096 个 128-token 逻辑页**读。只算输入时，一条 131,072 token 的独立冷请求对应 1,024 页，四条的输入刚好吃完这笔账，输出继续增长还要留位置。实际还要检查 SWA、压缩缓存和其它分配约束，服务未必会接满四条。

热前缀换一种算法。同一 rank 的两条请求如果能复用前 130,944 token，对应 **1,023 个共享逻辑页**。每条各补最后 128 token，再各加一页，两条输入在这个简化账本里一共 **1,025 页**，而两条冷输入要 2,048 页。输出增长接着单算。前缀跑到了不同 rank，也要到各自的池里看缓存。这里的页数用来理解占位，DeepSeek 的压缩和滑窗布局决定实际物理字节。 [上下文长度与 SWA 池](sglang-swa-prefix-tails-and-context-length.md)

[![相同两条 128K 输入，独立冷输入要 2,048 个逻辑页，同 rank 共用 1,023 页前缀后要 1,025 页](../../assets/sglang-serving-capacity-128k-warmup-oom/03-pool-pages-and-sharing.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/03-pool-pages-and-sharing.svg)

*图 3　只算两条请求的输入结束时刻。图里的共享条件是命中同一 rank 上现有的缓存。*

池子压得过小会减少可并行保留的 KV，长请求可能进不了批，或者已经在跑的请求被调度器撤回等待。把池放得过大，又可能少留运行时显存。看见问题时，先区分是设备申请显存报错，还是调度器的 KV 页和请求槽位不够。两者有不同的日志信号。 [解码阶段的回收与撤回](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler.py#L5263-L5304)

## `--max-running-requests 768`，最后算每个 rank 能跑几条

客户端并发 768，表示压测工具最多同时挂着 768 条尚未结束的请求，其中有人还在等首 token。服务端的 `--max-running-requests 768` 则给运行中的请求设上限。本文这条 Attention DP8 路径把它分给 8 个注意力 rank，所以命令里的 768 对应每 rank **96 条**。这是请求槽位上限。遇到池或后端资源的限制，启动时还可能下调有效上限。运行中实际进入 Prefill 或 Decode 的数，要从本地批和队列看。 [每 worker 上限的解析](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3443-L3498)

[![客户端并发、八卡服务运行上限、每个注意力 rank 请求槽位和实际解码批量分属不同位置](../../assets/sglang-serving-capacity-128k-warmup-oom/04-request-limits.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/04-request-limits.svg)

*图 4　768 除以 8 得 96 是配置上的每 rank 上限。真实批量要读运行日志。*

再看为什么这项会和显存一起变化。更高的并发上限需要更多请求行，滑窗池的基础预算也可能随之增加。如果希望满载 Decode 走图，还要检查最大图档是否覆盖请求批量。这里开了 DSpark，草稿模型每条请求先猜 4 个 token，主模型连同已确认的起点位置一次核对 5 个位置。于是每 rank 96 条时，主模型验证图对应 **96 × 5 = 480 行**。把运行上限设到 896，按同样的算法就是 112 条、**560 行**。有了行数，才能去查图档和后端缓冲能否接住。 [请求行分配](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv/requests.py#L122-L138) · [滑窗池基础预算](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1095-L1139) · [解码图档怎么算](deepseek-v41-flash-decode-graph-buckets.md)

## 两次到不了正式压测，发生在两个地方

C896 第一次在**捕图**时就报错。草稿后端收到 560 行，报出的形状上限是 512。随后把主模型和草稿侧分别按 560 行、448 行配置，服务通过了捕图和短请求检查。

随后真正的 **128K 预热** 又停住了。各卡的日志合起来看，先是一侧设备显存分配失败，其他卡随后才报通信等待超时。排障从设备 OOM 那一刻往前查，才找得到当时正在跑的输入和分块。现有记录能把这次长预热 OOM 和第一次捕图形状错误分开，具体哪块常驻分配挤掉了余量，仍需当时的分配记录才能确定。

[![C896 首轮捕图遇草稿形状上限，修正后通过捕图及短请求；真实 128K 预热先报设备 OOM，再出现通信超时](../../assets/sglang-serving-capacity-128k-warmup-oom/05-c896-failure-timeline.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/05-c896-failure-timeline.svg)

*图 5　按实际先后重绘。C896 这次没有正式吞吐样本。*

之后让 C1024 跑起来时，KV 上限从 524,288 收到 327,680，Prefill 分块参数从 32,768 收到 16,384，还换了更稀疏的捕图档和对应后端配置。正式每轮仍是 3,072 条、131,072 输入、1,024 输出、约 99.90% 前缀命中。C1024 配置上限折算是每 rank 128 条，默认阈值的一次独立诊断里，各 rank 采到的解码峰值却只有 **95–96 条**。正式压测中，等首 token 的请求也多了，平均 TTFT 超过 11 秒。下表每格给的是各次正式全程里该指标的最低和最高值。本地批量峰值则来自前面的独立诊断。 [完整调优实录](deepseek-v41-flash-128k-hot-decode-tuning.md)

| 正式全程，同为每次 3,072 条 | C768，三轮 | C1024，两轮 |
| --- | ---: | ---: |
| 输出吞吐（tok/s） | 23,849.67–25,866.87 | 19,462.25–23,920.46 |
| 平均 TTFT（ms，从发出到首 token） | 4,911–5,499 | 11,469–12,474 |
| 平均 TPOT（ms/token，首 token 后平均每 token） | 22.50–25.23 | 26.73–33.96 |
| 平均 E2E（ms，从发出到完整应答） | 28,131–30,724 | 38,814–47,213 |
| 每轮成功 / 失败 | 3,072 / 0 | 3,072 / 0 |
| 草稿数 / 验证宽度 | 4 / 5 | 4 / 5 |
| 平均接受长度 AL（输出 token/次验证，近似） | 4.054–4.122 | 3.930–4.087 |
| 正式严格草稿接受率 | 未采到 | 未采到 |

用独立波次采到的实际计数看，C768 接受 595,109／769,760 个草稿，192,440 次验证，严格接受率 77.31%。C1024 接受 790,117／1,040,336 个草稿，260,084 次验证，严格接受率 75.95%。这两组分别有 768 和 1,024 条成功请求，计数属于各自的诊断窗口。配置变化多，表里的吞吐差无法拆成单个参数的收益。

## 手上有一份启动脚本，先怎样查

从启动日志抄下 `max_total_num_tokens`、`max_running_requests` 和 `available_gpu_mem`。前两项对应当前 worker 的池容量和运行上限，后者是启动阶段读到的可用显存。然后用同一份最长输入和目标输出预热，沿时间观察最早报错的 rank。看到后面的通信超时时，把时间往前翻，找同一轮中每张卡最早的一条异常。 [启动日志的字段](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler.py#L1345-L1356)

把你自己的服务日志路径填到下面。`rg` 会保留命中行前后两行。用时间和 rank 把第一条错误对到正在执行的阶段，再看同一批次的 `#new-token` 和 `#cached-token`，就知道这次是在真正算长输入，还是主要复用缓存。

```bash
SERVER_LOG=./server.log
rg -n -i -C 2 'max_total_num_tokens=|max_running_requests=|available_(gpu|cpu)_mem=|Prefill batch|Decode batch|out of memory|OutOfMemoryError|device oom|allocation failed|xDim0|HCCL.*(timeout|timed out)|retract' "$SERVER_LOG"
```

[![按现象找诊断路径：设备分配失败查最紧 rank 余量，KV 页不足查池占用，运行批不上涨查排队和实际批量](../../assets/sglang-serving-capacity-128k-warmup-oom/06-what-to-change.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/06-what-to-change.svg)

*图 6　同样是 128K 跑不起来，第一条证据不同，下一组该改的数也不同。*

- **模型加载或捕图就失败。** 看报错是显存分配还是形状校验。前者核对该阶段的常驻预算和每 rank 剩余显存；后者按实际图档、验证宽度和后端容量重新核对。
- **短请求成功，长 Prefill 报设备 OOM。** 固定长度、路由和预热方式，先查运行余量与单个 Prefill 分块。可以小幅降低静态比例，或在池容量有余时下调 `max-total-tokens`。也可以固定这两个值单测更小分块，再检查实际 128K 是否通过。
- **设备还能跑，长请求排队或反复撤回。** 按 rank 看 KV 池占用、前缀命中和运行批量。池被填满时再评估提高容量；若请求上限已经拉大而本地批仍走不上去，先定位是哪道准入条件挡住。

比如只把静态比例从 0.84 降到 0.82，启动后如果池大小和空闲显存都差不多，先查有没有碰到显式 `max-total-tokens`，再决定要不要直接压池。这一轮先记下生效池容量、预热时最紧 rank 的余量、实际运行批量，以及同负载下的首 token 延迟。服务上限要等真实请求能多跑进批，再继续往上加。

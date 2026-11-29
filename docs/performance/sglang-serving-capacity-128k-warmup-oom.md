# 服务能启动，128K 预热为什么会 OOM？SGLang 的三个容量参数怎么配

服务正常启动了，发几条短请求也能马上返回。可一旦换成一条真正的 128K 长输入做预热，设备立刻报出显存不足（OOM），随后另外几张卡纷纷报出通信超时，正式压测还没开始就停住了。这是我们在八张 Ascend 950DT 上跑 DeepSeek-V4.1-Flash、尝试把服务运行上限拉到 896 时遇到的真实故障。

为什么“能启动、能回短请求”不等于“能跑通 128K”？因为启动阶段占掉的是常驻显存，短请求几乎不吃临时算子显存；等到第一条 128K 冷输入进来做长 Prefill，中间张量和通信缓冲一下子抬高了峰值，把剩下的运行余量顶穿。只要有一张卡先 OOM 卡住，其他等它同步的卡就会在几秒后跟着报通信超时。

在展开排障前，先看已经跑完正式压测的 C768 起步基线（客户端最多同时挂 768 条未完成请求，服务端运行上限同样设为 768）。八卡采用 TP8 和 Attention DP8，Prefill 与 Decode 共置在同一个服务中。下文所有源码行为均对照实测所用的 SGLang 基线 `2e4eebbc58` 核对，对应 [完整的 128K 启动配置](deepseek-v41-flash-128k-launch-config.md) 里最核心的三行容量参数如下（追加在已有 `python3 -m sglang.launch_server` 命令末尾时，上一行记得加反斜杠 `\` 续行）。

```bash
    --mem-fraction-static 0.84 \
    --max-total-tokens 524288 \
    --max-running-requests 768
```

这三个参数看着都像在管“容量”，其实单位完全不同，具体定义见 [`schedule.py` 中的参数说明](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/schedule.py#L28-L56)。**`0.84` 按显存比例划出启动时的静态内存预算，`524288` 按 token 槽位给 KV 池封顶，`768` 按请求条数给并发运行上限封顶。** 下面顺着“启动 → 接入长请求 → 进入解码”的顺序，把三个数字放回各自真正起作用的位置。

## 服务起来以后，显存还会怎么用

服务启动时，会先把模型权重加载进显存，再划出一整块 KV 池。KV 是前面 token 已经算好的注意力键和值，后续生成新词时直接复用，不用重算。可以把 KV 池想象成一排提前租好的固定格子，请求进来才占用几格，结束后释放，热点前缀也可以留在格子里给下一条请求接着用。此外，这套配置在启动时还会捕获 Decode 的执行图，把固定形状的算子序列提前录好，这一步同样会占一部分常驻显存。

等到真正的 128K 请求进来，先由 Prefill 处理长输入。输入很长时通常会切块分步执行，但每一块在计算时都需要额外的前向中间张量、算子临时工作区以及跨卡通信缓冲；随后切入 Decode，新生成的 token 又会陆续占掉 KV 格子。因此，看到“还剩多少可用空间”时，必须分清这是三笔不同的账。启动后卡上还空着多少 GiB，是**设备显存**的账；已分配好的 KV 池里还能塞多少 token，是**池内槽位**的账；长输入真正跑起来后临时张量能把显存顶多高，则是**运行时峰值**的账。

[![服务依次经过准备模型和缓存、捕获解码图、短请求验证和真实长前缀预热，发生的分配各不相同](../../assets/sglang-serving-capacity-128k-warmup-oom/01-startup-vs-warmup.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/01-startup-vs-warmup.svg)

*图 1　短请求通过后，还有真实长度的 Prefill 要验证。捕获 Decode 图只覆盖了启动所用的图形状。*

热前缀压测最容易在这一步误判。正式流量之所以能命中长前缀，前提是设备上已经把那段前缀缓存建出来了；清完缓存后的第一批真实预热，走的是还没有缓存的冷 Prefill 路径。验证时要回读日志里的 `#new-token` 和 `#cached-token`，确认这批请求确实把长输入完整算了一遍。只发几个 token 的短请求探活，根本测不到长 Prefill 的显存峰值。

## `--mem-fraction-static 0.84`，先算能给 KV 池多少显存

参数名里的 `static` 指的是模型权重、KV 池等启动后长期常驻的显存。这个版本在给 KV 池算预算时，会先经由 [`bootstrap.py` 测量加载模型前的可用显存](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/distributed/bootstrap.py#L209-L232)，加载完权重后，再按 [`kv_cache_configurator.py` 的 KV 池显存预算公式](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3302-L3353) 从剩余显存里扣掉留给运行时的余量。普通路径里，运行时余量按 `加载前可用显存 × (1 − mem_fraction_static)` 计算；如果卡上原本就有别的进程占用，则按实测的加载前可用显存起算，多卡场景还会结合跨 rank 的可用显存统计。

拿一组方便手算的示例数走一遍。假设某个 worker 加载前可用显存是 **64 GiB**，加载完模型权重等常驻项后还剩 **28 GiB**（暂不计其他额外保留项）。把比例设为 `0.84` 时，留给运行时的余量是 `64 × 0.16 = 10.24 GiB`，那么真正分给 KV 池配置器的预算大约是 `28 − 10.24 = 17.76 GiB`。如果把比例往下收到 `0.80`，运行时余量扩大，KV 池预算就会相应减少约 **2.56 GiB**。

这里藏着一个很容易踩空的细节。如果原本 KV 池是按显存预算分满的，调低比例确实能把池缩小、给运行时腾出更多显存；但如果 `0.84` 和 `0.80` 算出来的显存预算都足够装下你在命令行里写死的 `--max-total-tokens`，配置器取较小值后，最终分出来的 KV 池大小可能完全不变（实际一分显存都没多腾出来）。所以改完比例重启后，一定要先回读生效的池容量，再核对最紧张那个 rank 的空闲显存。

[![示意算例以加载前 64 GiB 为基数，常驻占去 36 GiB，0.84 时 KV 池预算 17.76 GiB、运行时余量 10.24 GiB](../../assets/sglang-serving-capacity-128k-warmup-oom/02-static-memory-budget.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/02-static-memory-budget.svg)

*图 2　这是演算，64、28 都是示例值。实测服务还要看图、缓存和其它常驻分配后的剩余显存。*

遇到 OOM 时，往大调还是往小调取决于报错发生在哪一步。如果是长 Prefill 分配中间张量时设备 OOM，需要多留运行时余量，可以尝试把静态比例调低，同时确认缩完后的 KV 池还装得下最长请求；但如果模型刚加载完、连正的 KV 预算都算不出来，源码会直接命中 [静态预算不足的错误分支](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3350-L3373) 提示静态比例过低，这时反而要往上调。

## `--max-total-tokens 524288`，再算池最终能放多少槽位

`--max-total-tokens` 给 KV 池设的是 token 槽位数的显式上限。启动时，框架先按可用显存、模型结构和缓存布局算出“显存够分多少个槽位”，再按 [按字节算池并套用上限的逻辑](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3529-L3566) 与用户传入的上限 [取较小值](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3414-L3441)，最后按页大小向下对齐。举个例子，命令行写了 `524,288`，但如果显存本身只够分出 `400,050` 个槽位，按 128 向下对齐后生效值就是 `400,000`。这时光把命令行里的 `524,288` 往上改大，启动日志里的 `max_total_num_tokens` 依然不会涨；反过来，如果显存算出的池原本远大于业务需要，把 `--max-total-tokens` 往下压，就能让配置器少分一些槽位、省下显存。

用这次的 128-token 页做一笔简化页账，就能直观看出冷输入和热前缀占池有多大差别。如果某个 worker 的逻辑 KV 池报 **524,288**，除以 128 就是 **4,096 个逻辑页**。面对独立冷输入，一条 131,072 token 的提示词刚好占 1,024 页，4 条冷输入的提示词就已经把 4,096 页吃满，还没算后续生成的输出页（实际还要满足 SWA、压缩缓存等约束，服务未必能同时接满 4 条）。

换成共享热前缀，账就完全不一样了。落在同一个 rank 上的两条请求如果都能复用前 130,944 token，这 **1,023 个逻辑页**在池里只存一份；两条请求各自补算末尾 128 token，各多占 1 页，两条输入合计只占 **1,025 页**，比两条独立冷输入（2,048 页）省了将近一半。后续生成的输出页再各自单独算；如果两条请求被路由到了不同的 rank，则要到各自 rank 的池里分别看缓存。这里的逻辑页账用来建立占位直觉，真实物理字节数由 DeepSeek 的压缩与滑窗布局决定，具体算池细节见 [上下文长度与 SWA 池](sglang-swa-prefix-tails-and-context-length.md)。

[![相同两条 128K 输入，独立冷输入要 2,048 个逻辑页，同 rank 共用 1,023 页前缀后要 1,025 页](../../assets/sglang-serving-capacity-128k-warmup-oom/03-pool-pages-and-sharing.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/03-pool-pages-and-sharing.svg)

*图 3　只算两条请求的输入结束时刻。图里的共享条件是命中同一 rank 上现有的缓存。*

KV 池太小，能并行留住的前缀和在跑请求变少，长请求会排不进批，或者正在生成的请求被调度器按 [解码阶段的回收与撤回逻辑](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler.py#L5263-L5304) 撤回等待；池放太大，又会挤掉运行时显存。排障时第一步就要分清，眼前是“设备申请显存失败”，还是“调度器里的 KV 页或请求槽位不够”，两者在日志里的信号完全不同。

## `--max-running-requests 768`，最后算每个 rank 能跑几条

先把客户端和服务端的两个 768 拆开。客户端并发 768，意思是压测工具最多同时挂着 768 条未结束的请求，包括还在排队等首 token 的请求；服务端的 `--max-running-requests 768` 则是给正在跑的请求设总上限。在 Attention DP8 下，[`kv_cache_configurator.py` 的每 worker 上限解析](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3443-L3498) 会把 768 分摊到 8 个注意力 rank，每 rank 上限 **96 条**。如果受限于 KV 池或后端资源，启动时还可能自动下调这个有效上限；至于运行中每轮实际进了多少条，只能看本地的 Prefill 和 Decode 批次日志。

[![客户端并发、八卡服务运行上限、每个注意力 rank 请求槽位和实际解码批量分属不同位置](../../assets/sglang-serving-capacity-128k-warmup-oom/04-request-limits.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/04-request-limits.svg)

*图 4　768 除以 8 得 96 是配置上的每 rank 上限。真实批量要读运行日志。*

为什么调高 `--max-running-requests` 也会连带推高显存？因为它会直接牵动三块资源，包括 [`requests.py` 里的请求映射行分配](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv/requests.py#L122-L138)、[`pool_configurator.py` 里的滑窗池基础预算](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1095-L1139)，以及满载 Decode 所需的捕图档位和后端缓冲。这套配置开了 DSpark（每条猜 4 个草稿、连同起点共验证 5 个位置），所以每 rank 96 条对应主模型验证图 **96 × 5 = 480 行**；一旦把服务上限拉到 896，单卡就变成 112 条、**560 行**。先算出这个行数，再去核对 [解码图档](deepseek-v41-flash-decode-graph-buckets.md) 和后端缓冲能否接住。

## 两次到不了正式压测，发生在两个地方

把服务上限拉到 C896 时，前后两次失败正好演示了两种完全不同的卡点。

第一次直接倒在**捕图阶段**。单卡 112 条 × 5 个验证位算出 560 行，草稿后端收到 560 行时立刻触发了自身的形状上限报错（上限 512）。把主模型和草稿侧分别按 560 行、448 行重新对齐后，服务顺利通过了捕图和短请求探活。

可一进真正的 **128K 预热**，服务还是停住了。把八张卡的日志按时间拼在一起才看清先后顺序，先是其中一侧报出设备显存分配失败（OOM），其他卡因为等不到跨卡同步，随后才陆续刷出通信等待超时。排障时千万别被满屏的通信超时带偏，必须从第一条设备 OOM 往前翻，才能对上当时正在执行的输入和分块。现有日志能明确把这次长预热 OOM 和前一次捕图形状错开，但具体是哪一项常驻分配挤干了最后一点余量，还需要当时的显存分配明细才能定论。

[![C896 首轮捕图遇草稿形状上限，修正后通过捕图及短请求；真实 128K 预热先报设备 OOM，再出现通信超时](../../assets/sglang-serving-capacity-128k-warmup-oom/05-c896-failure-timeline.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/05-c896-failure-timeline.svg)

*图 5　按实际先后重绘。C896 这次没有正式吞吐样本。*

随后为了把更高的 **C1024** 塞进显存跑起来，我们把 KV 上限从 524,288 压缩到 327,680、把 Prefill 分块从 32,768 压缩到 16,384，同时换了更稀疏的捕图档与对应后端配置。正式压测依旧保持每轮 3,072 条、131,072 输入、1,024 输出、约 99.90% 前缀命中。虽然 C1024 折合每 rank 上限高达 128 条，但在默认阈值的一次独立诊断里，各 rank 实际采到的解码峰值仍然卡在 **95–96 条**，根本没跑上去；而在正式压测里，客户端多挂着几百条请求排队等首 token，平均 TTFT 反而超过 11 秒，整体吞吐不如 C768（详见 [完整调优实录](deepseek-v41-flash-128k-hot-decode-tuning.md)）。下表每格给的是各次正式全程中该指标的最低和最高值。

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

按独立波次采到的实际计数核对，C768 接受 595,109／769,760 个草稿（192,440 次验证），严格接受率 77.31%；C1024 接受 790,117／1,040,336 个草稿（260,084 次验证），严格接受率 75.95%。这两组计数分别来自 768 条和 1,024 条成功请求的独立诊断窗口；同时由于 C1024 改动了多项配置，表里的吞吐落差属于组合结果，不能单独拆归给某一个参数。

## 手上有一份启动脚本，先怎样查

遇到启动或预热问题，先从 [`scheduler.py` 打印的启动日志字段](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler.py#L1345-L1356) 里抄下三个数，`max_total_num_tokens`（生效池容量）、`max_running_requests`（生效运行上限）和 `available_gpu_mem`（启动阶段读到的可用显存）。接着用真实的“最长输入 + 目标输出”做预热，按时间戳盯住最早报错的那张卡；一旦看到通信超时，立刻往前翻，找出同一轮里最早触发异常的 rank。

把你的服务日志路径填进下面这条命令，`rg` 会保留命中行前后两行上下文。用时间戳和 rank 号把第一条错误对回正在执行的阶段，再看同一批次的 `#new-token` 和 `#cached-token`，就能马上确认当时是在真正算长输入，还是主要复用已有缓存。

```bash
SERVER_LOG=./server.log
rg -n -i -C 2 'max_total_num_tokens=|max_running_requests=|available_(gpu|cpu)_mem=|Prefill batch|Decode batch|out of memory|OutOfMemoryError|device oom|allocation failed|xDim0|HCCL.*(timeout|timed out)|retract' "$SERVER_LOG"
```

[![按现象找诊断路径，设备分配失败查最紧 rank 余量，KV 页不足查池占用，运行批不上涨查排队和实际批量](../../assets/sglang-serving-capacity-128k-warmup-oom/06-what-to-change.svg)](../../assets/sglang-serving-capacity-128k-warmup-oom/06-what-to-change.svg)

*图 6　同样是 128K 跑不起来，第一条证据不同，下一组该改的数也不同。*

拿到第一条异常后，按下面三种现象分别动手。

- **模型加载或捕图阶段就失败。** 先分清报错是显存分配失败还是形状校验失败。前者核对该阶段的常驻预算和每 rank 剩余显存；后者按实际图档、验证宽度和后端容量上限重新核对。
- **短请求能通，真实长 Prefill 报设备 OOM。** 固定输入长度、路由和预热方式，优先查运行时显存余量与单个 Prefill 分块。可以小幅调低 `--mem-fraction-static`，或者在 KV 池明显有余量时下调 `--max-total-tokens`；也可以固定这两项，单独测更小的 Prefill 分块，再验证真实 128K 是否通过。
- **设备不报错，但长请求一直排队或反复被撤回。** 按 rank 查 KV 池占用、前缀命中率和实际运行批量。如果池子已经被填满，再评估放宽池容量；如果服务运行上限已经拉大但本地批量始终上不去，先定位究竟是哪一道准入条件挡住了请求。

最后记一条防踩空检查。如果只把 `--mem-fraction-static` 从 0.84 降到 0.82，重启后发现池大小和空闲显存几乎没变，先检查是不是碰到了显式 `--max-total-tokens` 封顶，再决定要不要直接压池。每调一轮，都把生效池容量、预热时最紧 rank 的显存余量、实际运行批量以及同负载下的首 token 延迟一起记下来；确认真实请求确实能多跑进批里，再继续往上加服务上限。

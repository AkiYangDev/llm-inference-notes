# 128K 输入、1K 输出，SGLang 的上下文上限和 SWA 尾部预算怎么配？

把一条 128K 的提示词发给推理服务，再让模型接着写 1K 个 token，整条请求最多会走到 **129K**（这里 1K 按 1,024 个 token 算）。如果 `--context-length` 也只填了 128K，光读完提示词就已经把长度额度用光了，输出根本写不下去。而 `--swa-prefix-tails` 管的则是另一块显存预算，它决定设备上要为滑动窗口注意力（SWA）的近期缓存多留多少槽位，既影响共享前缀能不能接着复用，也影响冷输入长文本会不会被切碎。

在 DeepSeek-V4.1-Flash 的八卡 128K/1K 热前缀压测里，启动命令用的是下面这两项参数（追加在已有 `python3 -m sglang.launch_server` 命令末尾，前一行记得加反斜杠 `\` 续行）。

```bash
    --swa-prefix-tails 16 \
    --context-length 135168
```

先记住这两项最直接的作用。**`135,168` 给单条请求留出了 132K 的总长度空间；`16` 给每个注意力分组的 SWA 缓存池额外增加了 4,096 个槽位。** 后一个换算对应本文这条按请求上限算池的路径，且滑窗与 KV 页大小均为 128 token。八卡部署采用 Attention DP8，请求会分摊到八个注意力 rank，每个 rank 各自独立计算本地缓存池。下文涉及的参数行为均以实跑所基于的 SGLang `2e4eebbc58` 为准，参数定义分别见 [`model.py` 中的上下文参数](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/model.py#L109-L116) 和 [`schedule.py` 中的 SWA 尾部参数](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/schedule.py#L204-L217)。

## 先算一条请求要走多长

一条推理请求分两步走，**Prefill** 先一次性读完输入，**Decode** 再一轮轮生成输出。算上下文上限时，要从服务端真正拿到的输入 token 数起算。如果走聊天接口，框架会把系统提示、历史对话和角色标记拼进模板后再分词，长度会比原始文本略长；如果压测脚本已经直接传入了 token ID，数这些 ID 的个数就行。哪怕前面大部分前缀命中了缓存、省掉了 Prefill 计算，这些命中前缀依然占着这条请求的总长度，不能扣掉。

| 128K/1K 这条请求 | token 数 |
| --- | ---: |
| 已经分词的完整输入（128 × 1,024） | 131,072 |
| 最多生成（1 × 1,024） | 1,024 |
| 输入和输出合计 | 132,096 |
| 实跑设置的服务上限 | 135,168 |
| 配置上限与输入输出合计之差 | 3,072 |

[![一条 128K 输入加 1K 输出，距离 132K 服务配置上限还有 3,072 个 token](../../assets/sglang-swa-prefix-tails-and-context-length/01-context-budget.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/01-context-budget.svg)

*图 1　右边放大了输入末尾。图里的 3,072 是按这条已分词请求算出来的配置余量。*

把业务里实际最长的输入加上最大输出预算，就是定 `--context-length` 的底线；至于再多留多少余量，要看聊天模板是否会变动，以及所用 SGLang 版本的内部长度保留规则。比如输入一字未变，只是把最大输出从 1,024 调大到 8,192，合计长度就会变成 **139,264**，立刻超过原来的 135,168。因此上线前一定要把“最长输入 + 最大输出”真实跑通一遍再锁值。

还要避免一个常见误解，不能只盯着日志里的 `context_len` 一行数字。在这个版本里，一条请求能否放行，要同时通过 [模型长度和覆盖规则](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/configs/model_config.py#L1477-L1522)、[Tokenizer 端的请求长度检查](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/tokenizer_manager.py#L1513-L1562) 以及 [工作进程的池容量上限](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/tp_worker.py#L552-L588)（部分检查还会计入内部保留位置）。在后文的冷输入对照里，服务没有显式传 `--context-length`，日志读出的模型原生上下文长度高达 1,048,576，但整池的逻辑 token 容量只有 262,144，只看 `context_len` 很容易高估服务实际能接的长度。

把 `--context-length` 从百万级收窄到实际需要的 135,168，还能同时省下一笔固定显存。在 [`requests.py` 的请求映射表](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv/requests.py#L122-L138) 里，服务维护了一张二维表，用来记录“每条请求的第几个 token 存在哪个 KV 槽位里”，每个格子占一个 4 字节的 `int32`。假设请求行数和其他参数不变，表宽从 1,048,576 收到 135,168，单行就少了 `(1,048,576 − 135,168) × 4` 字节，折合每行约 **3.48 MiB**。至于整个服务最终省下多少显存，仍要以启动后的实际内存和 KV 池日志为准。

## 滑动窗口为什么还需要留一截 KV

模型每生成一个新 token，都要回头读取前面所有历史 token 算出来的键（Key）和值（Value），合起来称为 **KV**。普通注意力要保留整段历史的原始 KV；而**滑动窗口注意力（SWA）**像一扇只盯着最近一小段的移动窗口，只从最近固定长度的历史里读原始 KV。随着生成不断推进，窗口一路往右滑，滑出窗口左边的旧位置就可以逐步从 SWA 池里腾出去复用。DeepSeek-V4.1 另有一条处理更早历史的压缩注意力支路，所以下图只聚焦在 SWA 这一条支路上。

[![同一个请求继续生成，新 token 推进后 SWA 保留的最近窗口向右滑动](../../assets/sglang-swa-prefix-tails-and-context-length/02-swa-window.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/02-swa-window.svg)

*图 2　用 4 个位置讲窗口怎么移动。实跑配置里用来算池的窗口为 128 token。*

那为什么窗口明明可以随滑随删，还需要专门给共享前缀留一截“尾部”？看两条开头相同的请求就明白了。第一条请求走完一段长前缀后，Radix Cache（前缀树缓存）会把这段公共前缀留下来给后续请求复用。当第二条请求带着相同前缀、在末尾接上不同问题继续算时，刚接上的那个位置回头看最近一窗，正好跨在公共前缀的**最右端（也就是尾部）**。如果公共前缀末端这截 SWA KV 早就因为窗口滑走而被回收，仅有前面更长部分的缓存并不足以直接从边界接续，究竟能从哪里接上要看当时的缓存状态和当前实现。

[![两条请求共享长前缀，第二条接上独有后缀时用到公共前缀右侧的 SWA 尾部](../../assets/sglang-swa-prefix-tails-and-context-length/03-shared-prefix-tail.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/03-shared-prefix-tail.svg)

*图 3　“尾部”跟着前缀的命中边界走。蓝色表示续算所需的那截 SWA KV。*

回到我们的八卡热前缀压测，这里有三个碰巧都等于 **128** 的数，刚上手时最容易混成一件事。一条输入长 **131,072** token，压测中实际复用了约 **130,944** 个，剩下 **128** 个要重新做 Prefill，这是压测缓存命中后的结果；SWA 滑窗长度是 **128**，来自 [`deepseek_v4.py` 中的滑窗配置](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/configs/deepseek_v4.py#L95-L110)；KV 分配的页大小也是 **128**，来自启动参数。三个 128 各管各的事，换个模型或页大小就会拆开，具体到缓存复用与尾部预留的对应关系可对照 [`pool_configurator.py`](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1518-L1560)。

## 每份尾部预留怎么算

在启动日志打印 `DSV4 SWA sizing: mode=cap` 的这条分页池路径上，SWA 池的总槽位数分成两块。调度器先算出正在运行的请求和在途 Prefill 所需的基础预算，再按 `swa-prefix-tails × (滑窗长度 + 页大小)` 加上前缀尾部空间，最后按页向上取整。

为什么一份尾部预留要算 `滑窗长度 + 页大小`，而不是只算一个滑窗长度？可以把“页”理解成 KV 分配器每次整体分配的一小块连续槽位。就像用每页 128 格的本子记 128 个连续位置，只要起点没有正好卡在页首，就会跨占两页，所以公式额外多加了一页作为分页边界余量。

- 滑窗 128 加上 KV 页大小 128，每份尾部预留就是 **256 槽位**。
- 设置 `--swa-prefix-tails 16`，会增加 **16 × 256 = 4,096 槽位**，按 128 槽位一页折合 32 页。在 Attention DP8 下，每个 rank 各自独立拿到这 4,096 槽位。
- 显式设 `--swa-prefix-tails 0` 时，尾部这一项加零，但运行中的请求依然保有基础预算。还要注意，`16` 只是启动时用来算池总容量的数字；运行时活动请求和缓存共用同一个池子，最终能保住多少个前缀边界，取决于各 rank 的流量分布、实时占用与淘汰策略。

[![SWA 池等于活动请求和在途 Prefill 基础预算加尾部空间，16 份乘 256 槽位等于 4,096](../../assets/sglang-swa-prefix-tails-and-context-length/04-swa-pool-math.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/04-swa-pool-math.svg)

*图 4　4,096 是每个 rank 的增量。要知道完整池大小，找该 rank 的启动日志。*

前面提到的“基础预算”并不是固定常数，它会通过 [`pool_configurator.py` 的基础预算公式](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1095-L1139) 先把服务并发折算成每 rank 请求数，再综合滑窗、回收间隔内尚未回收的条目、分页余量、下一轮 Decode 分配以及允许同时在途的 Prefill 分块，投机解码和重叠调度也会影响其中的项。因此光知道“窗口 128、尾部 16”还推不出整个池的总槽位。排查时先在日志里确认是不是 [cap 模式](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1537-L1560)；如果显式传了 `--swa-full-tokens-ratio`，程序会改按比例算池，部分 ring 或 bounded replay 路径也有各自算法，遇到这些分支直接从实际启动池日志重算。

## 16 为什么能少留，64 为什么还要多给

同样一个 `--swa-prefix-tails` 参数，为什么在热前缀高并发场景里我们要把它往下收到 **16**，到了纯冷 Prefill 场景反倒要把它往上加到 **64**？把两组实测并排摆开，背后的逻辑非常清楚。

### 热前缀压测，16 是把过大的默认尾部预算收窄

C768 的八卡配置把服务运行上限设到 768，Attention DP8 下每个 rank 上限 96，所有正式请求主要围绕**同一个**共享长前缀打进来。按本版普通 cap 路径里的 [默认尾部预留公式](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1518-L1535) 推算，只要开着 Radix Cache、没有手动填 `--swa-prefix-tails`、也没走 encoder bounded replay 放大默认值，框架默认会按每 rank 运行上限的 4 倍去留，也就是 `4 × 96 = 384` 份。按每份 256 槽位算，默认光这一项就要占掉 **98,304 槽位**；手动改成 `16` 后降到了 **4,096 槽位**，仅尾部预留这一项每个 rank 就少划走了 **94,208 槽位**。

[![在运行上限 96 条的假设下，默认 384 份折合 98,304 槽位，显式 16 份折合 4,096 槽位](../../assets/sglang-swa-prefix-tails-and-context-length/05-default-vs16.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/05-default-vs16.svg)

*图 5　按照固定版本的默认值推算。柱子表示预留槽位，启动池和实际消耗要看日志。*

在整套 [128K 压测启动配置](deepseek-v41-flash-128k-launch-config.md) 里，16 从 C640 起开始启用，C768 再补上了 135,168 的上下文上限。归档的 C768 三轮压测每轮发 3,072 条，全部零失败跑完，每轮设备前缀命中率都稳在 99.90%（每条复用 130,944 token）。需要说明边界，那几轮同时调整了并发和执行配置，没有同一负载下只改 tails 或 context 的单独对照，所以这里能证实这组参数在该负载下可以跑通且不掉命中，但不能把整机吞吐涨幅单独拆给它们。

放到真实的多会话线上服务里，选值思路也一样。先挑出一批需要反复回访的前缀，按路由看落到单个 rank 上有多少处不同前缀。比如某个 rank 需要保住 12 处不同的前缀边界，可以先试 16，把这批前缀交错送进去再回访最早的几条，核对实际命中长度；如果前面的会话掉了命中，先看同一 rank 的占用和淘汰情况，再小幅增加预留。反过来，如果上百条在线请求其实都在共享同一个系统前缀，看到 100 条在线就留 100 份，就会闲置大量显存预算。

### 纯 Prefill 压测，64 是给长输入分块多腾周转空间

另一组八卡对照则完全相反，它只测冷 Prefill，每条输入 **128K**、输出 **1 token**、前缀命中 **0%**。测试关闭了 Radix Cache 和投机解码，把请求固定路由到同一个 Attention DP rank，预热后每组以并发 1 正式跑 4 条请求，两份启动脚本的唯一差别就是是否加上 `--swa-prefix-tails 64`。

关掉 Radix Cache 后，框架默认把尾部预留设为 0，SWA 池里只剩基础预算的 **17,024** 槽位。手动填上 `64` 后，算池时会优先采用显式值，多加了 `64 × 256 = 16,384` 槽位，每 rank SWA 池直接扩到了 **33,408** 槽位。因为活动请求和在途 Prefill 共用同一个池，多出来的这批槽位正好能给长输入分块周转。

| 正式压测与服务日志 | 默认 0 份 | 显式 64 份 |
| --- | ---: | ---: |
| 每 rank SWA 池槽位 | 17,024 | 33,408 |
| 日志中的单条输入分块次数 | 15 | 8 |
| 平均首 token 时间 TTFT（ms） | 15,550.39 | 14,618.61 |
| P95 TTFT（ms） | 15,573.11 | 14,639.57 |
| 平均端到端时间（ms） | 15,550.41 | 14,618.63 |
| 全程输入吞吐（tok/s） | 8,422.87 | 8,959.23 |
| 正式成功 / 失败 | 4 / 0 | 4 / 0 |

[![冷输入对照中 SWA 池从 17,024 增到 33,408 槽位，逐条分块从 15 次减到 8 次](../../assets/sglang-swa-prefix-tails-and-context-length/06-cold-prefill.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/06-cold-prefill.svg)

*图 6　两组输入和配置分块相同。基线中夹了 7 个 512 token 小块，增加 SWA 池后，8 块都是 16,384 token。*

为什么多了槽位，分块次数就从 15 次掉到了 8 次？配置里的 `--chunked-prefill-size 131072` 经 Attention DP8 分摊后，每 rank 的有效分块上限都是 16,384，按理说 128K 输入正好切 8 块（`8 × 16,384 = 131,072`）。但这个值只是配置上限，调度器每次下发前还会在 [`prefill_budget.py` 的 SWA 预算检查](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/prefill_budget.py#L372-L451) 里核对当前 SWA 池能不能装下。如果池本身装不下整块，调度器就会把一条请求切得更碎再跑（如果只是被其他在跑请求暂时占满，调度器也可以选择继续等）。

基线里 17,024 的池子太紧，导致一条 128K 输入里夹进了 7 个只有 512 token 的小碎块；把 SWA 池扩到 33,408 后，8 块全部连续跑满 16,384，平均首 token 时间直接少了约 **932 ms**。同样要守住样本边界，这组冷测每边只有 4 条请求，换了并发或打开 Radix Cache 后需要重新测；而且每条只输出 1 个 token，没有首 token 之后的平均单 token 生成时间可比。

## 改完启动参数，怎样判断该留哪个值

动手验证时按顺序检查三件事。先用真实 tokenizer 算出最长输入，把“最长输入 + 最大输出”完整跑一遍，核对响应里的实际输入长度、生成长度和结束原因，确认没有触发截断；热前缀业务再补一次多前缀交错回访；冷前缀业务则对照配置分块和日志里实际切出来的分块是否一致。

把服务日志保存成文件后，可以用下面这条命令快速捞出关键线索（把 `./server.log` 换成你的实际路径，统计分块时只保留正式压测窗口内的行）。

```bash
SERVER_LOG=./server.log
rg -n 'DSV4 SWA sizing|swa_size=|context_len=|max_total_num_tokens=|Prefill batch' "$SERVER_LOG"
```

先看启动行里的 `mode`、`swa_tokens`、`prefix_tails`，再看运行中的 `Prefill batch`。把同一条长输入各个分块的 `#new-token` 加起来，就能看出它是不是被切碎了。随后按实际症状对症调整。

1. **长请求被拒绝，或回答写到一半提前停了。** 先核对完整输入加上输出预算、截断标记与结束原因，再查 `context_len`、实际请求上限和 KV 池总容量。改 `--swa-prefix-tails` 主要动的是 SWA 池，解不了总长度截断。
2. **热前缀回访经常掉命中。** 固定并发、路由、上下文长度、缓存策略和预热流程，只调 `--swa-prefix-tails`，看同一组前缀的命中长度、TTFT 和显存占用是否一起改善。预留越大，留给其他部分的显存就越少。
3. **冷输入的实际分块比每卡有效配置碎得多。** 先确认日志里是否存在 SWA 容量紧张，再用完全相同的数据和路由试大一档尾部预算。把 SWA 池槽位数、每条分块次数和 TTFT 并排记下来，不要看到本文的 64 就直接照抄。

面对 128K/1K 场景，先把单条上下文长度算到能完整跑完输入加输出，再拿自己的热前缀回访结果或冷 Prefill 分块日志，决定 SWA 池究竟该收窄还是放宽。

想继续看多条长请求如何分摊在设备上，可以接着读[静态显存、KV 池和运行请求上限怎么配](sglang-serving-capacity-128k-warmup-oom.md)。

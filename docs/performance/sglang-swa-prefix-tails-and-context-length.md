# 128K 输入、1K 输出，SGLang 的上下文上限和 SWA 尾部预算怎么配？

把 128K 的提示词发给服务，再让它写 1K token，整条请求最多会走到 129K。这里 1K 按 1,024 token 算。如果 `--context-length` 也只填 128K，光读提示词就已经用完了长度预算。`--swa-prefix-tails` 则管另一段内存。先让这一条长请求能走完，再看设备上要给近期 token 的缓存留多少地方。

在 DeepSeek-V4.1-Flash 的一组八卡 128K/1K 热前缀测试里，启动命令用的是下面两项。代码块是已有 `python3 -m sglang.launch_server` 命令末尾的参数片段，追加时把前一行也用反斜杠续上。

```bash
    --swa-prefix-tails 16 \
    --context-length 135168
```

**135,168 给单条请求留出 132K 长度。16 给每个注意力分组的 SWA 池增加 4,096 个槽位。** 后一个换算依赖本文这条按请求上限算池的路径，滑窗和 KV 页均为 128 token。八卡测试用 Attention DP8，请求分给八个注意力 rank，各 rank 单独算本地的池。参数行为以实跑所基于的 SGLang `2e4eebbc58` 为准。 [上下文参数](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/model.py#L109-L116) · [SWA 尾部参数](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/arg_groups/fields/schedule.py#L204-L217)

## 先算一条请求要走多长

一次请求分两步。**Prefill** 先处理输入，**Decode** 接着生成输出。算长度时，从服务端真正拿到的输入 token 数开始。聊天接口会把系统提示、历史消息和角色标记排进模板，再做分词。如果压测已经准备好了输入 token ID，直接数这些 ID。命中缓存的前缀可以省掉一部分 Prefill，长度仍要算进这条请求。

| 128K/1K 这条请求 | token 数 |
| --- | ---: |
| 已经分词的完整输入（128 × 1,024） | 131,072 |
| 最多生成（1 × 1,024） | 1,024 |
| 输入和输出合计 | 132,096 |
| 实跑设置的服务上限 | 135,168 |
| 配置上限与输入输出合计之差 | 3,072 |

[![一条 128K 输入加 1K 输出，距离 132K 服务配置上限还有 3,072 个 token](../../assets/sglang-swa-prefix-tails-and-context-length/01-context-budget.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/01-context-budget.svg)

*图 1　右边放大了输入末尾。图里的 3,072 是按这条已分词请求算出来的配置余量。*

把实际最长输入和最大生成预算相加，就是选配置的起点。再留多少，要看模板是否会变化，以及所用版本的长度保留规则。如果把输出预算从 1,024 改成 8,192，输入一字未变，合计也会变成 **139,264**，已经超过原来设的 135,168。把最长输入和输出都测过一遍，再锁定上线值。

这个版本会检查模型的原生上下文范围，并用实际 KV 池容量约束请求上限。下面的冷输入对照里，服务没设这个参数，日志读到上下文长度 1,048,576，而整池的逻辑 token 容量是 262,144。一条请求要同时满足模型长度、服务长度和调度端的池容量检查，部分检查还会计入内部保留位置。只看 `context_len` 一行，会高估这台服务实际能接的长度。 [模型长度和覆盖规则](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/configs/model_config.py#L1477-L1522) · [请求长度检查](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/tokenizer_manager.py#L1513-L1562) · [工作进程的请求上限](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/tp_worker.py#L552-L588)

缩短上限还可能省掉一部分固定显存。服务用一张表记每条请求的第几个 token 对应哪个 KV 槽位。这个实现用 `int32`，每格 4 字节。假设请求行数和其它参数相同，表宽从 1,048,576 收到 135,168，每行少约 **3.48 MiB**。如果想量整个服务究竟省了多少，另看启动后的实际内存和 KV 池大小。 [请求映射表](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/kv/requests.py#L122-L138)

## 滑动窗口为什么还需要留一截 KV

模型生成下一个 token 时，会用到前面 token 已经算出的键和值，合起来叫 KV。滑动窗口注意力（SWA）只从最近的一小段读这份原始 KV。窗口往右滑，旧位置就可以逐步从 SWA 池腾出去。DeepSeek-V4.1 还有处理更早信息的压缩注意力路径，所以下图只画 SWA 这条支路。

[![同一个请求继续生成，新 token 推进后 SWA 保留的最近窗口向右滑动](../../assets/sglang-swa-prefix-tails-and-context-length/02-swa-window.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/02-swa-window.svg)

*图 2　用 4 个位置讲窗口怎么移动。实跑配置里用来算池的窗口为 128 token。*

再看两条提示词开头相同的请求。第一条走完一段长前缀，Radix Cache 把已经算过的前缀留给第二条。第二条接上不同的问题时，续算位置前面的最近一窗里仍有属于公共前缀的 KV。如果这截 SWA KV 已经被回收，仅有前面较长部分的缓存还不足以直接从原来的边界继续算。能从哪里接续，要看当时的缓存状态和当前实现。

[![两条请求共享长前缀，第二条接上独有后缀时用到公共前缀右侧的 SWA 尾部](../../assets/sglang-swa-prefix-tails-and-context-length/03-shared-prefix-tail.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/03-shared-prefix-tail.svg)

*图 3　“尾部”跟着前缀的命中边界走。蓝色表示续算所需的那截 SWA KV。*

回到八卡热前缀压测。一条输入长 **131,072** token，实际复用约 **130,944**，只剩 **128** 要重新做 Prefill。这个 128 来自压测的缓存结果。滑窗 128 来自注意力配置，页大小 128 来自启动参数。三个数碰巧相同，分别用在三个地方。 [该版本的滑窗配置](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/configs/deepseek_v4.py#L95-L110) · [缓存复用与尾部预留](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1518-L1560)

## 每份尾部预留怎么算

在这条分页池路径上，启动日志写 `DSV4 SWA sizing: mode=cap`。调度器先估正在运行的请求和在途 Prefill 要占多少槽位，再用 `swa-prefix-tails × (滑窗长度 + 页大小)` 给池子加空间，最后按页向上取整。页可以理解成 KV 分配器一次管理的一块连续位置。公式里的额外一页是预算里对分页边界的余量。

- 滑窗 128、KV 页面 128，每份预算是 **256 槽位**。
- `--swa-prefix-tails 16` 增加 **16 × 256 = 4,096 槽位**，也就是按 128 槽位一页折合 32 页。Attention DP8 下，各 rank 独立有这一份预留。
- 显式设 `--swa-prefix-tails 0` 时，这一项加零，运行中的请求仍有基础预算。`16` 用来算池的总容量。运行时，活动请求和缓存共同使用这个池，最终能保住多少前缀边界取决于各 rank 的到访分布、活动占用和淘汰。

[![SWA 池等于活动请求和在途 Prefill 基础预算加尾部空间，16 份乘 256 槽位等于 4,096](../../assets/sglang-swa-prefix-tails-and-context-length/04-swa-pool-math.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/04-swa-pool-math.svg)

*图 4　4,096 是每个 rank 的增量。要知道完整池大小，找该 rank 的启动日志。*

基础预算也会变。代码会用服务并发折成每 rank 请求数，算上滑窗、回收间隔内尚未回收的条目、分页余量、下一次 Decode 需要的分配，以及允许同时在途的 Prefill 分块。投机解码和重叠调度可能改变这些项。这就是为什么只知道窗口 128 和尾部 16，还算不出整个池。排查时先找 `mode=cap`。显式传 `--swa-full-tokens-ratio` 时，程序会按比例算池。部分 ring 或 bounded replay 路径也有自己的算法，换到这些路径就从实际池日志重新算。 [基础预算公式](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1095-L1139) · [cap 模式条件](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1537-L1560)

## 16 为什么能少留，64 为什么还要多给

### 热前缀压测，16 是收窄尾部预算

C768 的八卡配置把服务运行上限设为 768，每个 Attention DP rank 上限 96，正式请求主要围绕同一个共享长前缀。按本版普通 cap 路径推算，Radix Cache 开着、没有手动指定尾部预算、也没有走 encoder bounded replay 放大默认值时，默认是每 rank 运行上限的 4 倍，也就是 `4 × 96 = 384` 份。按一份 256 槽位算，默认这一项是 **98,304**，改成 16 后变为 **4,096**。两者相差 **94,208 槽位/rank**，只涉及尾部预留这一项。

[![在运行上限 96 条的假设下，默认 384 份折合 98,304 槽位，显式 16 份折合 4,096 槽位](../../assets/sglang-swa-prefix-tails-and-context-length/05-default-vs16.svg)](../../assets/sglang-swa-prefix-tails-and-context-length/05-default-vs16.svg)

*图 5　按照固定版本的默认值推算。柱子表示预留槽位，启动池和实际消耗要看日志。*

16 这个数在 C640 开始使用，C768 再加上 135,168 的上下文上限。归档的 C768 三轮各发 3,072 条，均完成且没有失败，每轮的设备前缀命中率均为 99.90%，折合每条复用 130,944 token。那几轮还涉及并发和执行配置的变化，没有同一负载下仅改 tails 或 context 的对照。这里能确认这两个值在该负载下跑通，无法据此把吞吐涨幅拆给它们。 [128K 压测启动配置](deepseek-v41-flash-128k-launch-config.md) · [默认尾部预留公式](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/model_executor/pool_configurator.py#L1518-L1535)

调多会话服务时，先找一批需要反复回访的前缀，按路由落到各 rank。举个试跑办法，如果某个 rank 要保住 12 处不同的前缀边界，可以先试 16。先把这些前缀交错送进去，再回访最早的几条，读实际命中长度。如果前面的会话掉命中，先看同一 rank 的占用和淘汰，再小幅加预留。大量请求共享同一个前缀时，看到 100 条在线请求就留 100 份，会浪费预算。

### 纯 Prefill 压测，64 是给长分块加空间

另一次八卡对照只看 Prefill，输入 **128K**，输出 **1 token**，前缀命中 **0%**。关闭 Radix Cache 和投机解码，请求固定到同一 Attention DP rank。预热后每组正式跑 4 条，并发 1，两份启动脚本只差 `--swa-prefix-tails 64`。

关 Radix Cache 后，默认尾部预留为 0，池里只有基础预算。显式填 64，算池时优先使用这个值，增加 `64 × 256 = 16,384` 个槽位。于是原来的 17,024 变成 33,408。增加的槽位也能供在途 Prefill 使用。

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

配置里的 `--chunked-prefill-size 131072` 经 Attention DP8 分摊后，这两组每 rank 的有效值都是 16,384。这个值是配置给的分块上限。调度器还会检查当前 SWA 能容纳多少。如果池本身装不下，一条请求可以切得更小再跑；如果只是正在运行的请求暂时占满了空间，调度器可以继续等。 [Prefill 的 SWA 预算检查](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/mem_cache/prefill_budget.py#L372-L451)

基线日志里切出来的块更碎，放宽 SWA 预算后连续跑满 16,384，平均首 token 时间少了约 **932 ms**。每组只有 4 条，换并发或打开 Radix Cache 后要重新量。只输出一个 token，因此没有首 token 之后的平均单 token 时间可比。

## 改完启动参数，怎样判断该留哪个值

先用实际 tokenizer 算最长输入，测试最长输入加最大输出能否走完，注意响应里实际的输入、生成长度和是否触发截断。热前缀任务再做一次不同前缀交错回访。冷前缀任务看看配置的 Prefill 分块和日志实际分块能否对上。

服务日志保存成文件后，可以用下面这段先定位证据。把 `./server.log` 换成自己保存的日志。正式比较分块时，只算正式窗口内的记录。

```bash
SERVER_LOG=./server.log
rg -n 'DSV4 SWA sizing|swa_size=|context_len=|max_total_num_tokens=|Prefill batch' "$SERVER_LOG"
```

先看启动行的 `mode`、`swa_tokens`、`prefix_tails`，再对照运行中的 `Prefill batch`。同一条长输入有没有被切碎，可以从每个分块的 `#new-token` 加回完整输入。接下来根据实际症状决定改哪一项。

1. **长请求被拒绝或输出提前停了。** 先查完整输入和输出预算、截断与结束原因，再看 `context_len`、实际请求上限和 KV 池容量。改 tails 主要动 SWA 池。
2. **热前缀回访经常掉命中。** 固定并发、路由、上下文长度、缓存策略和预热，只改 tails，看同一组前缀的命中长度、首 token 时间和显存是否一起好转。越大的预留会挤占更多内存预算。
3. **冷输入实际分块比有效配置碎。** 先核对是否有 SWA 容量压力，再用同数据、同路由试一档尾部预算。把 SWA 池数、每条分块和 TTFT 一起记下来，避免看到 64 就照搬。

对 128K/1K 来说，先把单条长度这笔账算到能跑完整输出，再用自己的热前缀回访或冷 Prefill 日志，决定 SWA 池究竟要留多少空间。

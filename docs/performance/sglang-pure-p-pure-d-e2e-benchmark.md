# 纯 P、纯 D、端到端压测，一条请求到底在测什么？

**想知道长输入多久能处理完，测纯 P；想知道首 token 出来后生成能有多快，测纯 D；想知道用户一共要等多久、服务能接住多少真实流量，测端到端。**

平时看压测报告，最容易踩的坑就是把这三种成绩混在一起比。拿同一份长手册请 DeepSeek 写总结，三种压测发出去的请求长得几乎一样，跑出来的数字却在回答三个完全不同的问题。下文统一把“手册加问题”凑成 **128K 输入**、总结上限设为 **1K 输出**。这里的 token 是模型分词后的计数单位，128K 对应 131,072 个 token，1K 对应 1,024 个。分辨三种压测只需要盯住两件事，输入里有多少要现场重算，以及首 token 吐出来之后还要继续生成多少。

## 先沿着一条请求走一遍

服务接到请求后，先把整段输入读完，并把算出来的中间状态存进显存，留给后面反复读取，这份中间状态就是 **KV 缓存**。读输入、建缓存的阶段叫 **Prefill**，简称 P。等第一个输出 token 出现后，模型不用再把输入重读一遍，直接复用前面的 KV 状态一个接一个往外生成，这个阶段叫 **Decode**，简称 D。如果前面的请求刚读过同一份手册，新请求甚至可以直接复用现成的 KV，只算没见过的那部分输入。

<figure style="margin-inline: 0">
  <a href="../../assets/sglang-pure-p-pure-d-e2e-benchmark/request-paths.png"><img src="../../assets/sglang-pure-p-pure-d-e2e-benchmark/request-paths.png" width="480" height="591" alt="三种压测从首 token 分开看。纯 P 现场处理冷输入，只生成一个 token。热前缀纯 D 复用缓存后持续生成。端到端经过业务入口，直到完整响应结束。"></a>
</figure>

压测报告里最常见的三个时间指标，都能在这条时间线上直接对上位置，详细口径可对照 [SGLang 压测工具和指标说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx)。

- **TTFT（首 token 延迟）** 量的是客户端发出请求到收到第一个有效输出的时间。除了模型算输入，它还会把网络传输、排队等待和分词耗时一起算进去；想单独剥离模型算输入花了多久，得看服务端的阶段计时。
- **TPOT（首 token 后每个输出 token 的平均用时）** 拿首尾两个输出之间的耗时，除以后续生成的 token 数。单条请求总共输出 1,024 个 token 时，第 1 个已经算在 TTFT 里，分母是 **1,023**。流式接口一次推送多个 token 时，TPOT 和前端相邻消息之间的真实间隔可能不一致。
- **E2E（端到端延迟）** 是客户端从发请求到收到完整响应的总时间。如果末 token 到手请求就立刻结束，单条请求满足 `E2E ≈ TTFT + (实际输出数 − 1) × TPOT`；如果响应尾巴还带着结束事件，中间的时间也会并入 E2E。

拿一组好算的数字感受一下。假设等首 token 花了 5,000 ms，后面每个 token 平均 20 ms，一共输出 1,024 个 token，那么 `5,000 + 1,023 × 20 = 25,460 ms`，整条请求大约要 **25,460 ms，也就是 25.46 秒**。所以看到别人报“20 ms”时，先确认这个数指的是每个 token、首 token，还是整条请求。

## 纯 P｜输入很长，只等第一个输出

想回答“一份从没见过的长文档，最快多久能开始给答案”，做法很直接，把输入锁在 **128K token**，每条请求只生成 **1 个 token**，同时把前缀命中率压到 0。这样模型必须在首字之前把整份输入实打实算完，而首字一出来计时就结束，后面的逐 token 生成完全不占时间。

**这里的“冷”专门指前缀缓存是冷的。** 实测时关闭了前缀缓存，但仍先发了 1 条等长请求预热执行路径（避免把首次编译或建图耗时混进来），随后检查正式样本是否全部为 0 命中。如果业务真正关心的是“九成前缀可复用时，剩下那一成算得多快”，就单独跑约定命中率的纯 P，并在报告里写明实测命中率。

**实测**在八卡 Ascend 服务上跑 DeepSeek-V4.1-Flash，把请求固定路由到同一个 Attention DP rank（接请求的工作单元）。串行发 4 条 `131,072/1` 请求，全部成功、零失败，每条缓存命中都是 0 token，整轮 **平均 TTFT 为 14,618.61 ms，输入吞吐为 8,959.23 tok/s**。如果要摸清 P 端的饱和吞吐，需要再提高发压强度，同时盯住排队时间和首字延迟的变化。

<details markdown="1">
<summary>查看纯 P 的原始终端截图</summary>

![纯 P 原始终端。4 条请求共输出 4 个 token，平均 TTFT 为 14,618.61 ms，缓存命中为 0。](../../assets/sglang-pure-p-pure-d-e2e-benchmark/pure-p-128k-1-terminal.png)

</details>

截图里终端打出的 `Mean TPOT` 是 `0.00`，千万别误以为服务出故障了。每条请求只生成了 1 个 token，首 token 之后没有任何后续 token 可以计时，**这一轮的 TPOT 应记为无样本**。同样，整轮总共只吐出 4 个 token，输出吞吐显示约 `0.07 tok/s`，纯粹是负载设计使然。读纯 P 报告时，只盯 **TTFT、输入吞吐、实测命中和失败数** 这四项就够了。

## 纯 D｜让前缀热起来，再测持续生成

如果目标变成“拿到开头之后，模型持续吐字能有多快、多稳”，就要把长输入的计算尽量挪到正式计时之前。先用真实请求把公共前缀算进设备缓存，确认各个接请求的 rank 都能复用，再发同一份前缀并让模型跑满 **1,024 个输出 token**。这样既保住了长上下文的显存与注意力特征，又让持续生成占到整轮的绝对大头。

**实测**采用 8 张 Ascend 910C 跑 DeepSeek-V4.1-Flash（完整配置与调优过程见 [Ascend 910C 热前缀完整实测](deepseek-v41-flash-ascend-910c-hot-prefix-tuning.md)），并发上限 256、目标发压速率 15 请求/秒。正式 1,024 条请求零失败跑完，每条输出 1,024 token。虽然每次发出的 131,072 个输入 token 完全相同，但设备实际命中 **130,944** 个（**99.90%**），末尾还剩 **128** 个要现算，这点残留的输入耗时依然会算进客户端的 TTFT 和 E2E。

跑完后如果看到终端里打印了两行 `Output token throughput`，先看清楚各自属于哪张表。把发压爬坡和结尾排空都算进去的**整轮吞吐是 9,274.75 tok/s**；按 [SGLang 稳态窗口参数](https://github.com/sgl-project/sglang/blob/3088804ea6add3c4838645a5325bc803e5cb0256/python/sglang/benchmark/steady_state_serving.py) 从并发曲线截取不低于峰值 80% 的最长连续区间，这段持续 **83.49 秒**的稳态里，**输出吞吐是 10,507.58 tok/s**，按 8 张物理卡均摊为 **1,313.45 tok/s/卡**。落在这个稳态窗口内、首尾 token 都在窗内的完整解码请求共有 661 条，据此算出的**稳态平均 TPOT 为 19.568 ms**。复测对比时，窗口规则和样本筛选条件必须保持一致。

拿纯 D 验证某项优化有没有效，先锁死输入输出长度、实测缓存命中和发压条件，重点看 **稳态输出吞吐、TPOT 和失败数**。如果业务对出字卡顿敏感，还要补看 TPOT 的高分位以及流式消息的真实到达间隔，平均 TPOT 只能说明整体快慢，掩盖不掉偶尔冒出来的长停顿。

## 端到端｜从用户实际使用的入口开始计时

最后把文档问答按真实线上方式打到服务入口。用户发来的文档和问题长短不一，缓存有时命中、有时重算；请求一波波涌进来，排队、路由转发和资源竞争都会一起出现。端到端压测把这些因素按待验收的比例保留下来，从客户端发请求一直量到完整答案收完。

**实测**跑在 Ascend 950DT 的单机 PD 分离服务上（完整实验与原始口径见 [Ascend 950DT 端到端实测及原始口径](ascend-950dt-single-node-pd-optimization.md#token)），P 和 D 是同一台机器里的两个服务实例，流量经由路由入口分发。192 条请求零失败完成，并发上限 48、目标速率 2 请求/秒。每条平均输入约 130,063 token、实际输出 1,024 token，整轮设备缓存命中率约 91.3%，整轮输出吞吐为 **1,782.61 tok/s**。

<figure style="margin-inline: 0">
  <a href="../../assets/sglang-pure-p-pure-d-e2e-benchmark/e2e-latency-budget.png"><img src="../../assets/sglang-pure-p-pure-d-e2e-benchmark/e2e-latency-budget.png" width="530" height="220" alt="端到端实测的平均请求时长为 15,669.95 ms。首 token 之前 12,037.73 ms，之后到响应结束 3,632.22 ms，由 E2E 减 TTFT 得到。"></a>
</figure>

看这张时间拆解图就能明白端到端的价值。这轮的平均 TPOT 只有 **3.55 ms**，出字已经非常快了，但用户仍然要等约 **15.67 秒**才拿到完整答案，其中约 **77%** 的时间耗在首 token 出现之前。遇到这类现象，可以按请求 ID 把路由入口、P 端排队与计算、P/D 状态交接和客户端首包这几个时间点对齐，一眼就能找出大头卡在哪一段。

准备端到端压测数据时，优先对齐**访问入口、输入输出长度分布、实际缓存命中和请求到达方式**。比如线上回答经常吐几百个 token 就自然结束，验收样本也要保留这种长度分布；想摸最坏情况的底，再单独起一轮定长输出 1K 的压测并注明负载口径。上面三组实测跑在不同设备和负载上，各自用来示范怎么读对应场景的报告，不要把三组数字直接横着比大小。

## “纯 D”描述测试重心，“PD 分离”描述部署方式

刚接触推理压测的同事，最容易把“纯 D”和“PD 分离”混成一回事。**合部**部署指同一套服务既算 Prefill 又算 Decode；**PD 分离**则是让 P 实例专心处理输入，算完后把 KV 状态交给 D 实例继续生成，客户端通常走前面的路由入口，P 和 D 既可以同机部署，也可以拆到不同机器，机制细节可参考 [SGLang PD 分离文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)。

也就是说，测试重心和部署形态是两个独立维度。前面的 Ascend 910C 纯 D 跑在**合部**服务上，因为长前缀已经提前算热，正式计时阶段绝大部分工作都是持续生成，所以它是一场可复现的热前缀纯 D 压测。而 Ascend 950DT 的**端到端**恰恰用了 PD 分离，排队、前缀计算和跨实例交接全都落在同一条请求路径里。

如果考题变成“PD 分离系统里，D 实例自己能跑多快”，就必须先问清楚计时从哪一步起、KV 从哪里来。让真实 P 实例持续给 D 供货时，测出来的 D 吞吐很可能被上游供给卡住脖子。要确认是不是上游供不上，同时看 D 端等待队列、实际在解码的批量，以及 D 是否经常空等 P 端送状态。

## 开跑前，把“这轮要回答什么”写成一行

日常排障或汇报时，可以按下面这张对照表快速选定压测方式。

| 遇到的问题 | 先跑哪一种 | 重点盯哪几个指标 |
| --- | --- | --- |
| “首字等太久，长文档处理是不是太慢了？” | 先查端到端 TTFT，再用**纯 P** 剥离冷输入本身耗时 | TTFT、输入吞吐、实测命中（确认 0 命中）、失败数 |
| “首字出来了，后面出字一卡一卡的” | 先在原入口复现，再用**纯 D** 对照持续生成能力 | 稳态输出吞吐、稳态平均 TPOT、TPOT 高分位、失败数 |
| “这套服务上线后到底能扛多少流量？” | 回到**端到端**，在统一延迟门槛下测真实入口 | E2E、TTFT、TPOT、整轮输出吞吐、完成数、实测命中 |

每次开跑前，建议把这轮的**目的、入口与部署、实际输入输出、缓存条件、发压与计时口径**写成一行记进实验记录。例如，测冷长输入延迟，直连合部服务，实际输入 131,072 token、输出 1 token，逐请求命中 0，并发 1，统计全轮 TTFT。别人拿到成绩单，先扫这一行就知道数字怎么来的、该怎么复测。

## 附录｜用 SGLang 实际发三轮请求

下面三条命令都直接向已经拉起的服务发压，完整参数说明可查阅 [SGLang bench_serving 使用说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx)。在能连通服务的 Bash 终端装好 SGLang 压测客户端，把 `MODEL_PATH` 指向本机可读的模型或 tokenizer 目录，`BASE_URL` 和 `GATEWAY_URL` 分别换成直连和网关地址。动手前先跑一遍 `python3 -m sglang.benchmark.serving --help` 核对当前版本参数。长输入命令要求服务能装下输入加输出的总长度，大并发示例需按显存容量调小起步并发，每轮记得换新的输出文件名。

### 纯 P `128K/1`，串行冷输入

准备一个关闭前缀缓存的测试服务（例如起服时传 `--disable-radix-cache` 且不启用其他前缀复用层）。命令按原实测把请求固定发往 rank 0，`routed_dp_rank` 需要服务端支持；没有显式 rank 路由的单 worker 服务可以直接去掉这一项。跑完核对 4 条正式请求是否均为 131,072 输入、1 输出、0 缓存命中。

<details markdown="1">
<summary>展开纯 P 命令</summary>

```bash
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash}"
BASE_URL="${BASE_URL:-http://127.0.0.1:30000}"

python3 -m sglang.benchmark.serving \
  --backend sglang --base-url "$BASE_URL" --model "$MODEL_PATH" \
  --dataset-name generated-shared-prefix --gsp-num-groups 1 \
  --gsp-prompts-per-group 4 --gsp-system-prompt-len 131072 \
  --gsp-question-len 0 --gsp-output-len 1 --gsp-range-ratio 1 \
  --num-prompts 4 --max-concurrency 1 --request-rate inf \
  --warmup-requests 1 --seed 502 --tokenize-prompt --cache-report \
  --extra-request-body '{"routed_dp_rank":0}' \
  --output-details --output-file pure-p-whole.jsonl
```

</details>

### 纯 D `128K/1K`，真实热前缀

切到开启设备前缀缓存、且能承接该并发的测试服务。下面用 16 条内置预热复现热前缀负载；如果服务走负载路由而不保证轮询覆盖全部 rank，可以先用同一份输入逐 rank 预热并核对命中，再把命令里的 `--warmup-requests` 改成 `0`，正式请求仍走原路由。跑完核对实际命中分布、失败数和稳态窗口，稳态 TPOT 按同一窗口内的完整解码样本核算。

<details markdown="1">
<summary>展开纯 D 命令</summary>

```bash
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash}"
BASE_URL="${BASE_URL:-http://127.0.0.1:30000}"

python3 -m sglang.benchmark.steady_state_serving \
  --backend sglang --base-url "$BASE_URL" --model "$MODEL_PATH" \
  --dataset-name generated-shared-prefix --gsp-num-groups 1 \
  --gsp-prompts-per-group 1024 --gsp-system-prompt-len 131072 \
  --gsp-question-len 0 --gsp-output-len 1024 --gsp-range-ratio 1 \
  --num-prompts 1024 --max-concurrency 256 --request-rate 15 \
  --warmup-requests 16 --seed 42 --tokenize-prompt --cache-report \
  --steady-state-concurrency-ratio 0.8 --output-details \
  --output-file pure-d-whole.jsonl --steady-state-output-file pure-d-steady.jsonl
```

</details>

### 端到端，向网关发压

把请求地址指向用户实际访问的网关入口。这里用支持原生 `/generate` 的 SGLang 路由加一组可重复的共享前缀数据，同时保留较长的变化后缀，用来检验热前缀之外的新输入处理。命令里的合成样本适合做链路对照；正式业务验收时要换成有代表性的真实请求并保留自然停止条件（例如加 `--disable-ignore-eos` 让模型遇到结束 token 正常停下），一并记录整轮 TTFT、TPOT、E2E、吞吐、失败数和实测缓存命中。

<details markdown="1">
<summary>展开端到端命令</summary>

```bash
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash}"
GATEWAY_URL="${GATEWAY_URL:-http://127.0.0.1:8000}"

python3 -m sglang.benchmark.serving \
  --backend sglang --base-url "$GATEWAY_URL" --model "$MODEL_PATH" \
  --dataset-name generated-shared-prefix --gsp-num-groups 1 \
  --gsp-prompts-per-group 192 --gsp-system-prompt-len 117965 \
  --gsp-question-len 9216 --gsp-output-len 1024 --gsp-range-ratio 1 \
  --num-prompts 192 --max-concurrency 48 --request-rate 2 \
  --warmup-requests 16 --seed 100 --cache-report \
  --output-details --output-file end-to-end-whole.jsonl
```

</details>

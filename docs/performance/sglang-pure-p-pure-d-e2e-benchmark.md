# 纯 P、纯 D、端到端压测，一条请求到底在测什么？

**想知道长输入多久能处理完，测纯 P。想知道首 token 出来后能生成多快，测纯 D。想知道用户等多久、服务能接住多少流量，测端到端。**

用同一份手册请 DeepSeek 写总结，三种压测发的请求可以很像，数出来的成绩却回答不同的问题。我们把手册加问题凑成 **128K 输入**，总结上限设为 **1K 输出**。这里的 token 是模型分词后的计数单位，128K 是 131,072 个，1K 是 1,024 个。接下来只看两件事，输入有多少要现场算，首 token 之后还要生成多少。

## 先沿着一条请求走一遍

服务收到请求后，先处理输入，在计算时留下供后续反复读取的中间结果，叫 **KV 缓存**。处理输入的阶段叫 **Prefill**，简称 P。首个输出 token 出现后，模型利用前面的状态继续生成，进入 **Decode**，简称 D。如果前面的请求已经处理过这份手册，下一条请求有机会复用对应的 KV，只计算剩余输入。

<figure style="margin-inline: 0">
  <a href="../../assets/sglang-pure-p-pure-d-e2e-benchmark/request-paths.png"><img src="../../assets/sglang-pure-p-pure-d-e2e-benchmark/request-paths.png" width="480" height="591" alt="三种压测从首 token 分开看。纯 P 现场处理冷输入，只生成一个 token。热前缀纯 D 复用缓存后持续生成。端到端经过业务入口，直到完整响应结束。"></a>
</figure>

压测报告里的几个时间，都能在这条线上找到位置。

- **TTFT（首 token 延迟）** 是从发出请求到客户端收到第一个有效输出的时间。它可能包含网络、排队、分词和模型计算。想单独量模型算输入花了多久，要看服务端的阶段计时。
- **TPOT（首 token 后每个输出 token 的平均用时）** 是首个到最后一个输出之间的耗时，除以后续输出 token 数。单条请求输出 1,024 个 token，分母是 **1,023**。流式接口一次返回多个 token 时，TPOT 和相邻消息之间的间隔可能不同。
- **E2E（端到端延迟）** 是从客户端发请求到完整响应结束的时间。对同一条请求，如果末 token 到手就结束，`E2E ≈ TTFT + (实际输出数 − 1) × TPOT`。如果响应还有结束事件，其间的时间也可能算进 E2E。 [SGLang 压测工具和指标说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx)

举个便于心算的例子。等首个 token 花了 5,000 ms，后续每个 token 平均 20 ms，输出 1,024 个 token。这条请求大约要 **25,460 ms，也就是 25.46 秒**。看到报告写“20 ms”时，先看它量的是每个 token、首个 token，还是整条请求。

## 纯 P｜输入很长，只等第一个输出

如果要回答「一份没见过的长文档，多久能开始给出答案」，可以把输入固定在 **128K token**，每条请求只生成 **1 个 token**。把实际前缀命中控制在 0，模型就得在首个输出前处理整份输入。计时结束时，后续逐 token 生成的工作也还没有展开。

**这里的“冷”指前缀缓存。** 实测关闭了前缀缓存，先用一条相同长度的请求预热执行路径，再检查正式样本是否均为 0 命中。如果任务要测「九成前缀可复用时，剩下部分处理得多快」，就单独跑约定命中率的纯 P，并把实际命中写进报告。

**实测**用 DeepSeek-V4.1-Flash，在八卡 Ascend 服务里把请求固定送到同一个 Attention DP rank（接请求的工作单元）。串行发 4 条 `131,072/1`，全部成功、零失败。每条命中 0 token，整轮 **平均 TTFT 14,618.61 ms，输入吞吐 8,959.23 tok/s**。要测 P 端的饱和吞吐，需要再提高发压强度，同时关注排队和首 token 延迟。

<details markdown="1">
<summary>查看纯 P 的原始终端截图</summary>

![纯 P 原始终端。4 条请求共输出 4 个 token，平均 TTFT 为 14,618.61 ms，缓存命中为 0。](../../assets/sglang-pure-p-pure-d-e2e-benchmark/pure-p-128k-1-terminal.png)

</details>

终端的 `Mean TPOT` 打印了 `0.00`。每条请求只有一个输出，首 token 后没有任何 token 可以计时，**这轮的 TPOT 应记为无样本**。同理，整轮只有 4 个输出，输出吞吐约 `0.07 tok/s`，这是负载设计的结果。这一档主要读 **TTFT、输入吞吐、实测命中和失败数**。

## 纯 D｜让前缀热起来，再测持续生成

如果目的是比较「已经拿到第一段内容后，输出能不能更快、更稳」，就把长输入的大部分工作移到计时前。先用真实请求把公共前缀算进设备缓存，确认各个接请求的 rank 都能复用。正式测试再发同一前缀，允许生成完整的 **1,024 个 token**。这样既保留了长上下文，又让持续生成成为这轮的主要工作。

**实测**用 8 张 Ascend 910C 跑 DeepSeek-V4.1-Flash，并发上限 256、目标发压速率 15 请求/秒。正式 1,024 条请求全部完成、零失败，每条输出 1,024 token。每次发出的 131,072 个输入 token 都相同，设备实际命中 **130,944** 个（**99.90%**），剩下末尾 **128** 个要处理。这点输入工作仍会进入客户端的 TTFT 和 E2E。 [Ascend 910C 热前缀完整实测](deepseek-v41-flash-ascend-910c-hot-prefix-tuning.md)

如果终端上有两行 `Output token throughput`，先看它们属于哪张表。包含发压爬升和收尾的**整轮吞吐是 9,274.75 tok/s**。从并发曲线取不低于峰值 80% 的最长连续区间，这段稳态持续 **83.49 秒**，**输出吞吐是 10,507.58 tok/s**，按 8 张物理卡均摊是 **1,313.45 tok/s/卡**。661 条请求的首、尾 token 都在稳态内，用这些完整解码样本算得**稳态平均 TPOT 19.568 ms**。复测时应沿用相同的窗口规则和样本条件。 [SGLang 稳态窗口参数](https://github.com/sgl-project/sglang/blob/3088804ea6add3c4838645a5325bc803e5cb0256/python/sglang/benchmark/steady_state_serving.py)

想用这类压测判断改动是否有效，先固定输入输出长度、实测缓存命中和发压条件，再看 **稳态输出吞吐、TPOT、失败数**。如果用户对输出卡顿也有要求，可以再看 TPOT 的高分位和流式消息间隔。平均 TPOT 能说明整体快慢，遇到个别很长的停顿还需要检查尾部指标。

## 端到端｜从用户实际使用的入口开始计时

现在把文档问答按实际使用方式发到服务入口。用户会发来长短不同的文档和问题，缓存有时能复用、有时得重算。服务还要经受请求一批批到达时的排队、路由和资源竞争。端到端压测让这些因素按要验收的比例出现，记录从客户端发请求到答案全部收到的过程。

**实测**用 Ascend 950DT 的单机 PD 分离服务。P 和 D 是同一台机器里的两个服务实例，压测流量经过路由入口。192 条请求全部成功、零失败，并发上限 48、目标速率 2 请求/秒。每条平均输入约 130,063 token，实际输出 1,024 token，整轮输入 token 的设备缓存命中率约 91.3%。整轮输出吞吐为 **1,782.61 tok/s**。 [Ascend 950DT 端到端实测及原始口径](ascend-950dt-single-node-pd-optimization.md#token)

<figure style="margin-inline: 0">
  <a href="../../assets/sglang-pure-p-pure-d-e2e-benchmark/e2e-latency-budget.png"><img src="../../assets/sglang-pure-p-pure-d-e2e-benchmark/e2e-latency-budget.png" width="530" height="220" alt="端到端实测的平均请求时长为 15,669.95 ms。首 token 之前 12,037.73 ms，之后到响应结束 3,632.22 ms，由 E2E 减 TTFT 得到。"></a>
</figure>

这轮平均 TPOT 是 **3.55 ms**，用户仍然要等约 **15.67 秒**才能拿到完整结果。大约 **77%** 的时间花在客户端收到首个 token 之前。排查时可以按请求 ID 对齐路由入口、P 端排队与执行、P/D 完成交接、客户端首包这几个时间点，看看时间具体花在了哪里。

准备端到端数据时，优先对齐**入口、输入输出长度分布、实际缓存命中、请求到达方式**。例如，线上回答有时几百个 token 就自然结束，验收样本也要保留这种长度分布。想检查最坏情况，可以另起一轮固定输出 1K，并写清这是定长负载。三组实测来自不同设备和负载，分别用来教怎么读各自的结果。

## “纯 D”描述测试重心，“PD 分离”描述部署方式

**合部**部署由同一套服务处理 Prefill 和 Decode。**PD 分离**让 P 实例处理输入，把后续生成所需的 KV 等状态交给 D 实例，D 继续输出，客户端通常访问前面的路由入口。P 和 D 可以放在同一台机器，也可以分到不同机器。 [SGLang PD 分离文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)

上面的 Ascend 910C 纯 D 用的是**合部**服务。把长前缀提前算好，正式轮次主要跑持续生成，因此它是一种可复现的热前缀 D 压测。上面的 Ascend 950DT **端到端**使用了 PD 分离，排队、前缀处理和状态交接都处在整条请求路径上。

如果考题改成「PD 系统里的 D 服务自己能跑多快」，还要确认计时从哪里起、KV 从哪里来。让真实 P 持续给 D 供请求时，观察到的 D 输出可能受上游供给限制。要判断是否如此，可同时看 D 队列、实际在解码的批量，以及是否经常在等 P 端送来状态。

## 开跑前，把“这轮要回答什么”写成一行

记录**目的、入口与部署、实际输入输出、缓存条件、发压与计时口径**。例如这轮要测冷长输入延迟，直连合部服务，实际输入 131,072 token、输出 1 token，逐请求命中 0，并发 1，统计全轮 TTFT。别人拿到结果，先读这一行就知道该怎么复测。

如果同事说「首字等太久」，先查端到端的 TTFT，并用纯 P 判断冷输入本身多重。如果说「首字出来了，后来一直卡」，先在原入口确认复现，再用纯 D 对照生成能力。如果要对外报服务能接住多少流量，最后回到端到端场景，在同一组延迟门槛下看实际完成的请求数和输出吞吐。

## 附录｜用 SGLang 实际发三轮请求

以下命令从已经起好的服务发压。在能访问服务的 Bash 终端安装 SGLang 压测客户端，`MODEL_PATH` 指向该机器可读的模型或 tokenizer 目录，`BASE_URL` 和 `GATEWAY_URL` 分别换成直连和网关地址。先用 `python3 -m sglang.benchmark.serving --help` 核对当前版本。长输入示例要求服务能容纳输入与实际生成的总长度，并发较大的例子还需按设备容量调小起步并发。每轮使用新的输出文件。 [SGLang bench_serving 使用说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx)

### 纯 P `128K/1`，串行冷输入

准备一个关闭前缀缓存的测试服务，例如启动时传 `--disable-radix-cache` 且不开其他前缀复用层。这里按原实测向 rank 0 发送，`routed_dp_rank` 需要服务支持；没有显式 rank 路由的单 worker 服务可以省去这一参数。正式 4 条请求都应实际收到 131,072 输入、1 输出和 0 缓存命中。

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

换成打开设备前缀缓存、能运行该并发的测试服务。下面用 16 条内置预热复现这一类负载。轮询在预热时也需要核对覆盖；如果用负载路由，可以先拿同一份输入逐 rank 预热并复查实际命中，再把命令里的 `--warmup-requests` 改成 `0`。正式请求走原路由。跑完看实际命中分布、失败数和稳态窗口，稳态 TPOT 需要按同窗口的完整解码样本核算。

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

把 URL 指到用户实际访问的入口。这里用支持原生 `/generate` 的 SGLang 路由和一组可重复的共享前缀数据，保留较长的变化后缀，便于检查热前缀之外的输入工作。命令中的合成样本适合作为链路对照。做业务验收时，替换成代表性的请求并保留业务停止条件，例如加 `--disable-ignore-eos` 让模型遇到结束 token 时可以停下来。记录整轮 TTFT、TPOT、E2E、吞吐、失败和实测缓存命中。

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

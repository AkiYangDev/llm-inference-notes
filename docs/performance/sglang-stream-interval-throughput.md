# 每攒 8 个 token 再发，吞吐会更高吗？

把 SGLang 的 `stream_interval` 从 1 改到 8，聊天窗口还是很快收到开头，后面却会等一会儿，再一下收到一小段。我们用同一个 DeepSeek-V4.1-Flash 服务做了四条探针，每条都生成 128 个 token。间隔为 1 时，两条分别收到 39 次和 29 次新增更新。改成 8，两条都只收到 17 次。

正式压测里，间隔 8 让客户端 CPU 用时少了 **12.34%**，八卡全程吞吐却几乎没动，从 **11,122.24** 到 **11,052.23 tok/s**。这个参数值不值得改，取决于你想省客户端资源、提升整场吞吐，还是让聊天窗口出字更连续。

## 一轮生成、一次发包、一次刷新

聊天窗口里的文字一段段出现，是因为客户端打开了流式响应。在 SGLang 的原生 `/generate` 接口里，服务用 **SSE（Server-Sent Events）** 发送更新。客户端在同一个 HTTP 响应里不断收到 `data:` 事件，就可以边收边展示。

在服务器内部，模型先处理提示词，再一轮轮生成。token 是模型处理的文本单位，中文里一个 token 可能对应一个字，也可能对应字的一部分或多个字。开了 DSpark 时，**草稿模型先猜，主模型再验**，一轮可以提交多枚 token。提交之后，服务决定要不要把已有结果交给流式输出。`stream_interval` 作用在提交之后的发送判断。网络、代理和客户端仍会影响这些结果何时真的出现在屏幕上。 [从四个草稿看懂 DSpark](dspark-speculative-decoding-tuning.md) · [SGLang 原生 HTTP 流式入口](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/entrypoints/http_server.py#L977-L1039)

[![模型提交 token、服务决定发出更新、客户端通过 SSE 收到并展示的三步流程](../../assets/sglang-stream-interval-throughput/01-model-to-client.svg)](../../assets/sglang-stream-interval-throughput/01-model-to-client.svg)

*图 1　本文按客户端收到的、有新增 token 的 SSE 事件计数。浏览器最终的刷新以及底层网络的包数各有自己的计量方式。*

## 这里的 8，是还没发出的 token 数

从实验所用的 SGLang 版本里，可以把流式输出的判断读成三件事。生成有首批结果时先尝试发送，后续看攒了多少**已提交、尚未发出**的 token，到结束时则把剩余结果送出。配置为 1 时，每轮有输出就可以发送。配置为 8 时，普通的后续更新要等未发送数达到 8。这个版本还有停止词前缀检查，实际收首个事件的时间也要算上后续传输。 [固定版本的输出判断与发送游标](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler_components/output_streamer.py#L580-L632)

拿一条一共生成 17 个 token 的请求练一遍。第一轮出了 1 个，先发给客户端。后两轮分别出了 4 个和 5 个，待发数从 4 跳到 9，于是发送 **9 个**。再往后出了 4 个、3 个，这时请求已完成，最后 **7 个**一起发出去。两个档位最终都交付 17 个 token。

[![五轮提交 1、4、5、4、3 个 token；间隔 1 逐轮发，间隔 8 时发 1、9、7 个](../../assets/sglang-stream-interval-throughput/02-threshold-worked-example.svg)](../../assets/sglang-stream-interval-throughput/02-threshold-worked-example.svg)

*图 2　教学例子。每列是一轮，格子的间距不代表实际耗时。最后一轮触发结束，所以待发的 7 个也会送出。*

所以，把 8 理解成后续发送的门槛就好。DSpark 一轮能加好几个 token，可能从 4 直接跨到 9 或 10。服务在检查时把手头可发的结果送出。首个更新也可能带多个 token，取决于先提交了多少。这次四条探针都先收到了 1 个。想核对自己的服务，可以顺着客户端的累计计数算一遍。

## 启动脚本怎么写，单条请求怎么改？

`--stream-interval 1` 是服务端的默认值。本文所用的构建还支持在原生 `/generate` 请求的 `sampling_params` 里传 `stream_interval`。已有服务保持默认 1，压测请求显式填 8，就能只测请求级的变化。请求还需要传 `"stream": true`，客户端才会接到流式事件。其他 API 或版本能否接收同名字段，要看目标接口的参数转换。 [SGLang 启动参数](https://docs.sglang.io/docs/advanced_features/server_arguments) · [固定版本的请求参数与服务端回退逻辑](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler_components/output_streamer.py#L590-L605)

[![启动参数 stream-interval 设默认值，原生 generate 请求可在 sampling_params 指定 8](../../assets/sglang-stream-interval-throughput/03-config-scope.svg)](../../assets/sglang-stream-interval-throughput/03-config-scope.svg)

*图 3　正式 A/B 让两轮请求都显式传值，服务端保持同一个进程、同一份启动配置。*

可以先用下面这条请求确认接口返回流式数据。把地址换成已有服务的原生 `/generate` 接口。试另一档时，只改请求里的 `stream_interval`。

```bash
curl --noproxy '*' -fsSN http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "用三句话解释为什么推理服务要分批处理请求。",
    "stream": true,
    "sampling_params": {
      "temperature": 0,
      "max_new_tokens": 32,
      "ignore_eos": true,
      "stream_interval": 8
    }
  }'
```

用 `bench_serving` 时，可以通过 `--extra-request-body` 传入同一份 `sampling_params`。本文的固定版本会用这项覆盖整个采样子对象，所以采样温度、输出长度和 `ignore_eos` 也一并填回去。做 1 对 8 时，其他字段保持相同。 [固定版本的压测请求构造](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/benchmark/serving.py#L687-L717)

## 首个 token 按时到了，第二次刷新为什么还是慢？

先看四条顺序探针。发送顺序是 **1 → 8 → 8 → 1**，同一服务每次只处理一条。每条都输入 131,072 个 token，实测复用 130,944 个，最终生成 128 个。探针从客户端计时。每条事件读累计的 `completion_tokens`，只在数变大时记一次。比如前三次累计是 `1 → 9 → 19`，对应每次新增 `1、8、10`。没带新增 token 的统计事件和结尾的 `[DONE]` 跳过。

| 探针顺序 | 首个更新（ms / token 数） | 有新增 token 的更新次数 | 更新间隔中位数（ms） | 第一次到第二次的间隔（ms） |
| --- | ---: | ---: | ---: | ---: |
| 1 · 间隔 1 | 293.83 / 1 | 39 | 23.07 | 16.27 |
| 2 · 间隔 8 | 299.27 / 1 | 17 | 46.70 | 179.64 |
| 3 · 间隔 8 | 295.15 / 1 | 17 | 46.43 | 156.34 |
| 4 · 间隔 1 | 293.96 / 1 | 29 | 23.06 | 16.35 |

[![四条探针中间隔 1 的更新有 39 或 29 次、典型间隔约 23 毫秒，间隔 8 都更新 17 次、典型间隔约 46 毫秒](../../assets/sglang-stream-interval-throughput/04-probe-cadence.svg)](../../assets/sglang-stream-interval-throughput/04-probe-cadence.svg)

*图 4　只读这四条请求的原始 SSE 计数。每个间隔中位数都在它对应的那条请求内计算。*

四条请求的首个更新都在 294–299 ms 左右。区别出现在**首个更新到下一次更新**。间隔 1 时两次都只等约 16 ms，间隔 8 时，两条分别等了约 180 和 156 ms，随后各自的更新间隔中位数约 46 ms。首个更新可以先发，第二个则要等够新 token。后续每轮提交越多，达到门槛需要的轮数就越少。

## 报告里每 token 只要 15 毫秒，为什么一段字要等得更久？

**TTFT** 量请求发出到客户端收到首个输出的时间。**TPOT** 把首个输出之后的耗时摊到后续 token 上。端到端延迟 **E2E** 量一条请求从发出到完整响应返回的时间。系统输出吞吐按整轮输出的 token 总数除以用时。要看人盯着屏幕时多久更新一段，还得直接数有新增输出的 SSE 事件、量相邻事件的时间差。

假设客户端收到首个 token 后，等 80 ms 才收到下一条事件，里面一下多了 8 个 token。这段的摊销值是 `80 ÷ 8 = 10 ms/token`，两次更新之间的实际等待仍是 **80 ms**。这两个数字可以出现在同一条请求上。

[![两个 SSE 更新相隔 80 毫秒，后一更新带 8 个 token，摊到每 token 是 10 毫秒](../../assets/sglang-stream-interval-throughput/05-gap-and-per-token.svg)](../../assets/sglang-stream-interval-throughput/05-gap-and-per-token.svg)

*图 5　教学算例。事件之间的 80 ms 表示多久刷新一次，10 ms/token 表示按新增 token 摊开的这段时间。*

本次 `bench_serving` 的 SGLang `/generate` 后端正好会做这一步。收到一个带多个新 token 的事件，就把事件间隔除以这次新增的 token 数，再把这个摊销值记入 ITL 序列。因此，正式表里 ITL 和 TPOT 都在 15 ms/token 左右，短探针仍然能测到 46 ms 左右的更新间隔。在这段压测实现里，一次等待被摊给了同一次到达的多个 token。若要检查聊天的刷新体验，直接看相邻有新增输出的事件时间差。换成 AISBench 或其他接口时，先核对应的 ITL 定义。 [`bench_serving` 的时间记点与 ITL 计算](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/benchmark/serving.py#L770-L800) · [AISBench 指标口径](aisbench-whole-native-tpot-itl.md)

## 同一套服务，改成 8 能多跑多少吞吐？

正式对照用单机八张 Ascend 950DT，DeepSeek-V4.1-Flash、TP8、Attention DP8、Prefill 和 Decode 共用服务，MoE 走 DeepEP。每轮都是 **C224 / N1536**，最多 224 条同时在途，整轮 1,536 条。每条输入 131,072、输出 1,024 token，实测设备前缀命中 **99.9023%**。两轮分别预热 16 条，压测用不设固定到达速率的方式。先测 8，再在同一驻留服务上测 1。两轮正式请求均成功，输出都是 1,572,864 token。间隔 1 和 8 分别用时 141.42 秒和 142.31 秒，全程吞吐用相同的总输出量分别除以各自用时。

| C224 / N1536 | 请求级间隔 1 | 请求级间隔 8 |
| --- | ---: | ---: |
| 八卡全程输出吞吐（tok/s） | 11,122.24 | 11,052.23 |
| 八卡均摊全程输出（tok/s/卡） | 1,390.28 | 1,381.53 |
| 八卡稳态输出吞吐（tok/s） | 12,129.39 | 11,917.69 |
| 稳态窗口长度（s） | 84.00 | 102.46 |
| 全程平均 TTFT（ms） | 3,531.36 | 3,534.99 |
| 全程平均 TPOT（ms/token） | 15.41 | 15.71 |
| 全程平均归一化 ITL（ms/token） | 15.41 | 15.71 |
| 全程平均 E2E（ms） | 19,295.58 | 19,609.25 |
| 压测客户端 CPU 时间（user + sys，s） | 58.263 | 51.075 |
| 正式完成 / 失败 | 1,536 / 0 | 1,536 / 0 |
| 草稿数 / 主模型验证宽度 | 4 / 5 | 4 / 5 |
| 正式平均接受长度 AL（tok/次验证） | 4.266 | 4.160 |
| 正式严格草稿接受率 | 未采到 | 未采到 |

[![C224 同服务时，全程吞吐 11122.24 变为 11052.23，客户端 CPU 用时 58.263 变为 51.075 秒](../../assets/sglang-stream-interval-throughput/06-formal-results.svg)](../../assets/sglang-stream-interval-throughput/06-formal-results.svg)

*图 6　上图的 CPU 指压测客户端进程，含该进程正式命令的准备、接收和汇总等工作。吞吐按基准报告的正式计时窗口统计。*

这轮改成 8 后，**全程吞吐少了 0.63%，原生稳态少了 1.75%**。现场继续用 1。两档正式各只跑了一轮，平均接受长度也有差异。0.63% 是这一对的观测差值，如果要测参数本身带来的稳定增减，需要换顺序做重复对照。从稳态服务日志的采样估算，两档每 rank 实际 Decode 批量都约 24.7 条，一轮都约 69 ms。这和客户端省 CPU、设备每轮没有明显提速的观察一致。服务端序列化、网络和 CPU 各省了多少，本轮没有逐项计时。

后来在 C768 的另一套构建上也把间隔 16 试了一轮，全程 **26,922.21 tok/s**，间隔 1 的两轮记录为 **26,969.21 和 27,360.60 tok/s**。这次用的是另一组服务配置和正式负载，现场也留下了 1。 [128K 调优中其他阶段的实测](deepseek-v41-flash-128k-hot-decode-tuning.md)

## 实际选择之前，先记一次刷新，再跑整场

如果是交互式聊天，我会先用低并发测两项。**首个和第二个更新差多久**，以及**后面最常见和最慢的更新间隔**。一条短到很快结束的请求可能还没攒够，就直接走到结束发送。诊断时给足输出长度，用同一个提示词，对照同一个客户端。如果正式使用时经过网关或前端，还要在实际入口复查一次。

[![第一步在单请求看首 token、第二次更新和事件间隔，第二步在同负载看系统吞吐、延迟和客户端 CPU](../../assets/sglang-stream-interval-throughput/07-how-to-measure.svg)](../../assets/sglang-stream-interval-throughput/07-how-to-measure.svg)

*图 7　短探针用来量更新节奏，整轮对照用来量服务容量。两个测试回答的问题不同。*

下面这个小探针只用 Python 标准库。它会按 1、8、8、1 顺序发四条流式请求，打印收到第一段的时间、第二段等多久，以及有新增 token 的事件数。默认连本机原生接口。把提示词换成业务里的输入，就能看一条典型请求。

```bash
python3 - <<'PY'
import json
import os
import statistics
import time
import urllib.request

url = os.environ.get("SGLANG_GENERATE_URL", "http://127.0.0.1:30000/generate")
prompt = "写一段面向初学者的说明，解释为什么服务会分批处理请求。"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for interval in (1, 8, 8, 1):
    payload = {
        "text": prompt, "stream": True,
        "sampling_params": {
            "temperature": 0, "max_new_tokens": 128, "ignore_eos": True,
            "stream_interval": interval,
        },
    }
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    updates = []
    previous = 0
    finished = False
    with client.open(request, timeout=60) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                finished = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            total = (event.get("meta_info") or {}).get("completion_tokens", 0)
            if total > previous:
                updates.append((time.perf_counter(), total - previous))
                previous = total
    if not finished or previous != 128 or len(updates) < 2:
        raise RuntimeError(f"输出或事件计数不完整，收到 {previous} 个 token")
    gaps_ms = [(b[0] - a[0]) * 1000 for a, b in zip(updates, updates[1:])]
    first_ms = (updates[0][0] - started) * 1000
    print(f"interval={interval} updates={len(updates)} output={previous} "
          f"first_ms={first_ms:.2f} first_tokens={updates[0][1]} "
          f"first_gap_ms={gaps_ms[0]:.2f} median_gap_ms={statistics.median(gaps_ms):.2f} "
          f"max_gap_ms={max(gaps_ms):.2f}")
PY
```

要是客户端、服务输出线程或网关已经忙到拖慢请求，减少流式事件才有机会把整场时间缩短。正式测试时固定模型、输入和输出长度、请求数、并发、前缀命中和预热，再显式做 1 对更大间隔的 A/B。一起看全程与稳态输出、TTFT、TPOT、端到端延迟、失败数和客户端 CPU。若只是想省客户端资源，先定 CPU 目标，再给用户能接受的第二次刷新等待和更新间隔留出上限。这两组 128K 压测最后都保留了 **1**。C224 的探针也量到了更密的更新，交互体验有依据。

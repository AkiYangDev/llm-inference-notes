# SGLang `stream_interval` 实测：每攒 8 个 token 再发 SSE，吞吐会更高吗？

做推理性能调优时，很多人都会动过一个念头，既然流式输出每生成一点就往外发包，那把 SGLang 的 `stream_interval` 从 1 调大到 8，每攒够一批再发，是不是既能省通信开销，又能把吞吐拉高。实际试过之后会发现，体感和预期并不太一样。聊天窗口开头还是出得很快，但紧接着会停顿一下，后面变成隔一小会儿吐出一小段。我们在同一个 DeepSeek-V4.1-Flash 服务上发了四条生成 128 个 token 的探针请求，间隔为 1 时两条分别收到 39 次和 29 次有效更新，改成 8 后两条都降到了 17 次。

到了八卡正式压测里，结果更直接。把间隔调到 8 确实让压测客户端的 CPU 用时少了 **12.34%**，但八卡全程输出吞吐几乎没涨，反而从 **11,122.24** 略微落到 **11,052.23 tok/s**。这个参数到底值不值得改，不能靠直觉拍板，要看你的真实目标究竟是省客户端资源、抬高整场吞吐，还是保住聊天窗口顺滑连续的出字手感。

## 一轮生成、一次发包、一次刷新

平时在聊天窗口里看到文字一点点往外蹦，靠的是流式响应。在 SGLang 的原生 `/generate` 接口里，服务端通过 **SSE（Server-Sent Events）** 持续推送结果，客户端只要守着同一个 HTTP 响应连接，就能不断收到 `data:` 事件，边收边把字画到屏幕上，具体流式响应封装可以参考 [SGLang 原生 HTTP 流式入口](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/entrypoints/http_server.py#L977-L1039)。

把这条链路拆开看，从模型算完到用户看见其实隔着三步。服务器内部先算完提示词，再一轮一轮做解码生成。这里说的 token 是模型处理文本的基本单位，中文里一个 token 可能是一个汉字，也可能是半个字或一个词。如果服务开了 DSpark 投机解码（机制见 [从四个草稿看懂 DSpark](dspark-speculative-decoding-tuning.md)），**草稿模型先猜，主模型再验**，模型一轮就能一次提交多枚 token。提交完之后，服务端才会判断要不要把新结果发出去，`stream_interval` 卡的正是这一道“发不发”的闸门。至于发出去之后多久真正出现在屏幕上，中间还要经过网络传输、代理转发和前端渲染，每一层都有自己的节奏。

[![模型提交 token、服务决定发出更新、客户端通过 SSE 收到并展示的三步流程](../../assets/sglang-stream-interval-throughput/01-model-to-client.svg)](../../assets/sglang-stream-interval-throughput/01-model-to-client.svg)

*图 1　本文按客户端收到的、有新增 token 的 SSE 事件计数。浏览器最终的刷新以及底层网络的包数各有自己的计量方式。*

## 这里的 8，是还没发出的 token 数

刚接触这个参数时，最容易踩的两个误区，一是把它当成“每跑 8 轮发一次”，二是以为“每次固定切成 8 个 token 发”。对照实验所用 SGLang 版本的 [固定版本的输出判断与发送游标](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler_components/output_streamer.py#L580-L632)，其实可以把发送逻辑拆成三条非常直白的规则。第一，请求刚产出首批结果时先尝试发出去，尽量不卡首字。第二，后面的常规更新看手里攒了多少**已提交、尚未发出**的 token，配置为 1 时每轮有新产出就能发，配置为 8 时必须等未发送数量攒够 8 个才触发。第三，一旦请求结束，不管手里还剩几个没凑够门槛，全都一把送出。此外这个版本还带有停止词前缀检查，客户端实际看到首个事件的时间也要算上后续传输耗时。

拿一条总共生成 17 个 token 的请求跟着走一遍，门槛的运作方式就一目了然了。假设五轮解码分别提交了 1、4、5、4、3 个 token。如果 `stream_interval = 1`，每轮有产出就立刻发。换成 `stream_interval = 8` 时，第一轮出了 1 个，命中“首批先发”直接送给客户端；第二轮新出 4 个，手里未发数只有 4，不够 8 就先攒着；第三轮又出 5 个，待发数从 4 一下跨到 9，超过门槛，于是把攒着的 **9 个**一起发走；第四轮出 4 个继续攒，第五轮再出 3 个时请求正好结束，剩下的 **7 个**跟着收尾一起发出。不管选 1 还是选 8，最终交付的总数都是 17 个 token，区别只在于分几趟送完。

[![五轮提交 1、4、5、4、3 个 token；间隔 1 逐轮发，间隔 8 时发 1、9、7 个](../../assets/sglang-stream-interval-throughput/02-threshold-worked-example.svg)](../../assets/sglang-stream-interval-throughput/02-threshold-worked-example.svg)

*图 2　教学例子。每列是一轮，格子的间距不代表实际耗时。最后一轮触发结束，所以待发的 7 个也会送出。*

理解成“后续发送的积压门槛”之后，很多现象都能对上号。因为开了 DSpark 之后一轮能同时提交好几个 token，未发数完全可能从 4 直接跳到 9 或 10，服务端在检查时不会硬切出 8 个留 1 个，而是把手头可发的结果一并送出。同样，首批更新也不一定只有 1 个 token，取决于第一轮先提交了多少，只是我们这四条探针里恰好都先收到了 1 个。想核对自己线上服务的实际行为，直接顺着客户端收到的累计 token 数算一遍增量就能看清。

## 启动脚本怎么写，单条请求怎么改？

服务端启动时默认带 `--stream-interval 1`，完整的启动项说明可查阅 [SGLang 启动参数](https://docs.sglang.io/docs/advanced_features/server_arguments)。不过做对比测试时，没必要为了改一个参数反复重启八卡服务。本文所用的版本在 [固定版本的请求参数与服务端回退逻辑](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/srt/managers/scheduler_components/output_streamer.py#L590-L605) 中支持在原生 `/generate` 请求的 `sampling_params` 里单独传 `stream_interval`。这样服务端保持默认 1 不动，测试请求里显式指定 1 或 8，就能在同一套常驻进程上干净地测出请求级差异，避免重启带来的状态波动。记得请求体里还要带上 `"stream": true`，服务端才会按流式推送。如果换成 OpenAI 兼容接口或其他版本，能不能认同名字段要以目标接口的参数转换实现为准。

[![启动参数 stream-interval 设默认值，原生 generate 请求可在 sampling_params 指定 8](../../assets/sglang-stream-interval-throughput/03-config-scope.svg)](../../assets/sglang-stream-interval-throughput/03-config-scope.svg)

*图 3　正式 A/B 让两轮请求都显式传值，服务端保持同一个进程、同一份启动配置。*

上手验证时，可以先用下面这条 `curl` 命令把地址换成自己的原生 `/generate` 入口，确认接口确实按流式返回。想看另一档的节奏，只改 `stream_interval` 的数字就行。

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

如果要上 `bench_serving` 跑整场压测，可以通过 `--extra-request-body` 把这份 `sampling_params` 传进去。但这里有个容易忽略的细节，查看 [固定版本的压测请求构造](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/benchmark/serving.py#L687-L717) 可以看到，`--extra-request-body` 会把整个采样子对象直接覆盖掉。因此除了 `stream_interval`，采样温度、输出长度和 `ignore_eos` 也必须一并写全，做 1 对 8 对照时保证其他字段完全一致。

## 首个 token 按时到了，第二次刷新为什么还是慢？

跑大并发之前，先看四条单请求探针的微观节奏。我们按 **1 → 8 → 8 → 1** 的对称顺序串行发送，同一时刻服务里只有这一条请求在跑，用来排除偶发抖动或顺序偏差。每条请求输入 131,072 个 token，实测前缀复用 130,944 个，固定生成 128 个 token。客户端收到每条 SSE 事件时读取累计 `completion_tokens`，只有数值变大才记一次有效更新，比如前三次累计为 `1 → 9 → 19`，就记作三次增量 `1、8、10`，不带新 token 的纯统计事件和结尾 `[DONE]` 全部跳过。

| 探针顺序 | 首个更新（ms / token 数） | 有新增 token 的更新次数 | 更新间隔中位数（ms） | 第一次到第二次的间隔（ms） |
| --- | ---: | ---: | ---: | ---: |
| 1 · 间隔 1 | 293.83 / 1 | 39 | 23.07 | 16.27 |
| 2 · 间隔 8 | 299.27 / 1 | 17 | 46.70 | 179.64 |
| 3 · 间隔 8 | 295.15 / 1 | 17 | 46.43 | 156.34 |
| 4 · 间隔 1 | 293.96 / 1 | 29 | 23.06 | 16.35 |

[![四条探针中间隔 1 的更新有 39 或 29 次、典型间隔约 23 毫秒，间隔 8 都更新 17 次、典型间隔约 46 毫秒](../../assets/sglang-stream-interval-throughput/04-probe-cadence.svg)](../../assets/sglang-stream-interval-throughput/04-probe-cadence.svg)

*图 4　只读这四条请求的原始 SSE 计数。每个间隔中位数都在它对应的那条请求内计算。*

看第一列，四条探针收到首个更新的时间几乎没有差别，都在 294–299 ms 左右，因为首字走的是“首批先发”逻辑，不受 8 的门槛限制。真正的落差出现在**首个更新到第二次更新之间**。间隔 1 时，两条请求分别只等了 16.27 ms 和 16.35 ms 就吐出第二批字；间隔 8 时，两条请求却分别等了 179.64 ms 和 156.34 ms，体感上就像刚蹦出第一个字就突然卡了一下，过了约 156–180 ms 才接上第二段。往后稳定下来，间隔 8 的常规更新中位数约 46 ms，大概是间隔 1（约 23 ms）的两倍。原因也顺理成章，首字可以先发，第二段必须实打实攒够新 token 才能过门槛，而后面单轮提交的 token 越多，跨过 8 所需的轮数就越少。

## 报告里每 token 只要 15 毫秒，为什么一段字要等得更久？

很多同事看压测报告时容易被指标迷惑，明明表里写着每 token 只要十几毫秒，为什么自己在窗口里看却觉得字是一顿一顿蹦出来的。先把几个常见指标的口径对齐。**TTFT** 量的是请求发出到收到首个输出的时间，**TPOT** 把首个输出之后的耗时平摊到后续每个 token 上，端到端延迟 **E2E** 量一条请求从发出到全部收完的总时间，系统输出吞吐则是整轮生成的总 token 数除以总用时。但这几个指标描述的都不是“用户盯着屏幕时每隔多久看到画面动一次”，要看刷新节奏，还是得直接数带新增输出的 SSE 事件、量相邻两次到达的时间差。

用一个直观的小例子就能看清两者的差别。好比等公交车，假设收到首个 token 后，客户端干等了 80 ms 才迎来下一条事件，这一条里一口气带来了 8 个 token。按 token 平摊下来，平均每个 token 只占 `80 ÷ 8 = 10 ms/token`，可对盯着屏幕的人来说，这两次画面更新之间实打实卡了 **80 ms**。两个数字完全不矛盾，而且就同时发生在同一条请求里。

[![两个 SSE 更新相隔 80 毫秒，后一更新带 8 个 token，摊到每 token 是 10 毫秒](../../assets/sglang-stream-interval-throughput/05-gap-and-per-token.svg)](../../assets/sglang-stream-interval-throughput/05-gap-and-per-token.svg)

*图 5　教学算例。事件之间的 80 ms 表示多久刷新一次，10 ms/token 表示按新增 token 摊开的这段时间。*

本次压测使用的 `bench_serving` SGLang `/generate` 后端，恰恰就是按“逐 token 摊销”来算 ITL 的。翻开 [`bench_serving` 的时间记点与 ITL 计算](https://github.com/sgl-project/sglang/blob/2e4eebbc580228a41622b35b9e73b92d574b2714/python/sglang/benchmark/serving.py#L770-L800) 就能看到，每次收到带多个新 token 的事件，它会拿事件间隔除以这批新增的 token 数，再把摊销后的数值记进 ITL 序列。正因如此，后面正式压测表里 ITL 和 TPOT 看起来都在 15 ms/token 左右，可单请求探针却实实在在量出了 46 ms 左右的更新间隔。所以如果关心聊天的刷新手感，别只看归一化后的 ITL，要直接测相邻有效事件的真实间隔；换用 AISBench 或其他压测工具时，也记得先核对对应的 ITL 口径，具体差异可对照 [AISBench 指标口径](aisbench-whole-native-tpot-itl.md)。

## 同一套服务，改成 8 能多跑多少吞吐？

理清了单请求节奏和指标口径，再来看最核心的问题，攒包到底能不能换来更高的系统吞吐。正式对照跑在单机八张 Ascend 950DT 上，模型是 DeepSeek-V4.1-Flash，采用 TP8、Attention DP8，Prefill 和 Decode 共用服务，MoE 路由走 DeepEP。压测规格固定为 **C224 / N1536**，即最多 224 条请求同时在途、整轮共发 1,536 条。每条输入 131,072 token、输出 1,024 token，实测设备前缀命中率为 **99.9023%**。两轮各预热 16 条，压测不限到达速率，先在常驻服务上跑完间隔 8，再紧接着在同一进程上跑间隔 1。两轮全部 1,536 条请求均零失败完成，总输出完全一致，都是 1,572,864 token。间隔 1 用时 141.42 秒，间隔 8 用时 142.31 秒，全程吞吐就是拿这份相同的总输出量分别除以各自用时。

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

这组数据把投入产出比摆得很清楚。把间隔从 1 改成 8，客户端进程少花了 12.34% 的 CPU 时间（从 58.263 s 降到 51.075 s），但服务端的吞吐并没有被拉起来，**全程吞吐反而低了 0.63%，原生稳态低了 1.75%**，所以现场最终继续保留了 1。从稳态服务日志采样来看，两档下每个 rank 的实际 Decode 批量都在 24.7 条左右，每一轮解码都耗时约 69 ms。这就能解释为什么客户端省了 CPU、整场却没提速，因为当前瓶颈在设备侧的每一轮计算，客户端收发 SSE 并没有拖住服务节奏。当然也要守住实验边界，这一对正式对照每档各只跑了一轮，而且两轮的实测平均接受长度 AL 本身就有细微差异（4.266 对 4.160），因此 0.63% 只是单次观测差值，若真想分辨参数本身带来的微小增减，需要调换顺序做多轮重复对照；另外服务端内部的序列化、网络和 CPU 各自省了多少，本轮也没有做分项计时。

后来我们在另一套构建的 C768 压测上也顺带试了一轮更大的间隔 16，全程输出是 **26,922.21 tok/s**，而同配置下间隔 1 的两轮结果分别是 **26,969.21 和 27,360.60 tok/s**，完整的多阶段记录可看 [128K 调优中其他阶段的实测](deepseek-v41-flash-128k-hot-decode-tuning.md)。尽管这套服务配置和负载与前面 C224 不同，结论方向是一致的，现场同样留下了 1。

## 实际选择之前，先记一次刷新，再跑整场

如果你正在纠结自己的业务要不要调大 `stream_interval`，建议分两步验证，不要一上来就只盯吞吐表。第一步面向交互体验，先在低并发下量清两件事，**首个更新和第二次更新之间差多久**，以及**后面最常见和最慢的更新间隔**。测试时记得给足输出长度，否则回复太短还没攒够门槛就触发结束发送了，看不出真实的攒包停顿。对照时用同一个提示词、同一个客户端；如果线上流量经过网关或前端，还要在真实入口复查一遍。

[![第一步在单请求看首 token、第二次更新和事件间隔，第二步在同负载看系统吞吐、延迟和客户端 CPU](../../assets/sglang-stream-interval-throughput/07-how-to-measure.svg)](../../assets/sglang-stream-interval-throughput/07-how-to-measure.svg)

*图 7　短探针用来量更新节奏，整轮对照用来量服务容量。两个测试回答的问题不同。*

下面这段探针脚本只依赖 Python 标准库，可以直接拿去跑。它会按 1、8、8、1 的顺序发四条流式请求，打印首段耗时、第一段到第二段的等待时间、中位间隔、最大间隔以及有效更新次数。默认请求本机原生接口，把 `prompt` 换成你自己的业务输入，就能很快摸清一条典型请求的刷新节奏。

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

第二步再看整场容量。只有当压测客户端、网关或者服务端输出线程已经忙到拖慢请求时，减少流式事件数才有机会把整场时间缩下来。正式 A/B 时务必固定模型、输入和输出长度、请求数、并发、前缀命中率与预热条数，再显式对比间隔 1 和更大档位，同时把全程与稳态吞吐、TTFT、TPOT、E2E、失败数和客户端 CPU 放在一张表里看。如果目标是省客户端或网关 CPU，先定好资源目标，再给用户能接受的第二次刷新等待和常规更新间隔划出上限。回到我们这两组 128K 压测，C224 和 C768 最终都保留了 **1**，吞吐没有吃亏，C224 的单请求探针也给出了更密、更顺滑的更新节奏。

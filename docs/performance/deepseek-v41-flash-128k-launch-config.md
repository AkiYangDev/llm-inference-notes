# DeepSeek-V4.1-Flash 128K 热前缀压测，从并发 48 起步怎么改启动配置？

第一次压测，客户端最多同时等 **48 条请求**完成，整场一共发 **128 条**。用下面的起步配置，八张卡在 AISBench 的稳态窗口每秒合计输出 **3,326.84 个 token**。下文把这轮写作 **C48/N128**，C 是客户端并发，N 是一轮发出的总请求数。

第一次上手，先跑 C48。想看启动参数有没有带来收益，再跟着 C112 的补批小节做一组前后对照。后面的 MegaMoE 和 C768 用到了特定构建，按各节开头核对版本。

## 先跑出 C48 基线

[![C48 启动和测试参数的位置，客户端并发 48、服务运行上限 64、正式数据集 128 条](../../assets/deepseek-v41-flash-128k-launch-config/01-c48-controls.svg)](../../assets/deepseek-v41-flash-128k-launch-config/01-c48-controls.svg)

*图 1　C48 里的 48 只在压测端设置。服务端可以按上限 64 启动。*

这次用单机八张 Ascend 950DT。TP8 把模型计算分到八张卡，Attention DP8 让不同卡处理不同请求的注意力。处理输入（Prefill）和生成输出（Decode）在同一个服务里，HiCache 关闭。

已有能启动的脚本，就在 `python3 -m sglang.launch_server` 后对照替换下面的参数。也可以下载完整脚本，在 Ascend 容器里设置并导出 `MODEL_PATH`、`SGLANG_PATH`（SGLang 的 `python` 目录）和 `SGLANG_ADMIN_API_KEY`，再运行 `bash launch-c48-reference.sh`。 [C48 起步启动脚本](../../examples/deepseek-v41-flash-128k-launch-config/launch-c48-reference.sh)

```bash
    --max-running-requests 64 \
    --max-total-tokens 524288 \
    --mem-fraction-static 0.84 \
    --max-prefill-tokens 131072 --chunked-prefill-size 32768 \
    --moe-a2a-backend deepep --deepep-mode auto \
    --speculative-algorithm DSPARK \
    --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5 \
    --cuda-graph-bs-decode 1 2 4 6 8 12
```

启动脚本的 **64** 是服务端同时运行的请求上限。客户端限制在 48 时，最先到的是客户端上限。`--cuda-graph-bs-decode` 那串数字是单卡预先录好的解码批量，运行时选能装下当前批次的档。

**再改压测端。** 在这版 AISBench 配置里用 `batch_size=48`，正式数据集放 128 条。每条输入 131,072 token，输出 1,024 token。先清缓存，再分两波各预热 8 条，把同一个前缀放进八张卡的缓存。等预热结束再发正式请求，实测每条能复用前 130,944 个输入 token，命中率 99.90%。

128 条全部成功。AISBench 挑了其中 76 条来算**稳态**，也就是服务比较忙的那一段。**全程**则从发第一条算到最后一条完成，包含起跑和收尾。首 token 等待时间（TTFT）平均 **911.8 ms**，首 token 之后每生成一个 token 的平均用时（TPOT）为 **13.3 ms/token**。这两个延迟也取自稳态。

DSpark 用草稿模型先猜、主模型一起检查。起步配置每条请求每轮最多猜 5 个草稿，验证图按 6 个位置准备。平均接受长度（AL）看一条请求每轮推进多少 token，严格草稿接受率看猜出的 token 有多少通过。首轮的稳态 AL 按输出估算为 **4.329**，严格率 **66.71%**（59,961 / 89,885，17,977 次验证）。

这版启动参数来自 SGLang `2e4eebbc58`。其他版本先在运行环境里核对 `python3 -m sglang.launch_server --help`。对 128K 请求，等真实长输入预热完成再开始计时。 [128K 压测与缓存口径](deepseek-v41-flash-128k-hot-decode-tuning.md#128k-prefill)

## 先改并发，长测掉速再调补批

### C48 到 C112，比较时都发 256 条

先把正式数据集换成 256 条，用 C48 重跑一轮。接着只把客户端并发改到 64，服务原本就能接 64 条，可以直接复用。再往上试才需要改服务端。比如 C96 升到 C112，先把 `--max-running-requests` 改到 112。Attention DP8 下每卡最多处理 14 条，所以把 14 补到图列表末尾。

| 客户端并发 | `--max-running-requests` | `--cuda-graph-bs-decode` | AISBench 稳态输出（tok/s） | 平均 TPOT（ms/token） | AL / 严格草稿接受率 |
| ---: | ---: | --- | ---: | ---: | --- |
| 48 | 64 | `1 2 4 6 8 12` | 3,658.31 | 12.5 | 4.435 / 68.83% |
| 64 | 64 | `1 2 4 6 8 12` | 4,077.39 | 13.4 | 4.215 / 64.45% |
| 80 | 80 | `1 2 4 6 8 10` | 4,757.20 | 13.5 | 4.480 / 69.73% |
| 96 | 96 | `1 2 4 6 8 10 12` | 5,931.30 | 14.5 | 4.339 / 66.90% |
| 112 | 112 | `1 2 4 6 8 10 12 14` | 6,928.69 | 13.6 | 4.412 / 68.36% |

这五档都跑完 256 条，DSpark 均为 5 草稿 / 6 验证，AL 按稳态输出估算。

<details markdown="1">
<summary>查看投机解码原始计数</summary>

按表格顺序，严格接受率的接受数 / 提案数是 `164485 / 238990`、`150287 / 233200`、`138671 / 198865`、`121565 / 181710`、`114248 / 167125`，对应 47,798、46,640、39,773、36,342、33,425 次验证。

</details>

### C112 拉长到 768 条，试加两行补批参数

C112/N256 稳态只覆盖约 21 秒。保持原服务上限 112、图档到 14，改发 768 条，稳态降到 **5,630.72 tok/s**。在同一套 C112/N768 配置上加下面两行，八卡全程从 **5,564.83 涨到 6,464.30 tok/s（+16.2%）**。

```bash
    --prefill-decode-interval 8 \
    --prefill-decode-interval-min-bs 2 \
```

两行加到启动参数中，已有同名项就替换原值。每条热请求还要补算最后 128 个 token。设置间隔后，已有请求可以多跑几轮，新请求有机会攒成一批再进来。本地生成批少于两条时，可以提前接新请求。

[![逐条补位和集中补批的调度顺序示意](../../assets/deepseek-v41-flash-128k-launch-config/02-refill-order.svg)](../../assets/deepseek-v41-flash-128k-launch-config/02-refill-order.svg)

*图 2　同样接进 E 和 F。集中补批把两次处理输入合成一次，方格宽度仅用于表示顺序。*

实测一次只接一条的 Prefill 批次从 **217 降到 97**，稳态吞吐提高 **18.6%**，平均 TPOT 从 **17.3 降到 14.5 ms/token**。 [补批对照](decode-batch-prefill-refill.md)

### 保留补批参数，再从 C112 升到 C128

已经用了 `8/2`，想继续加吞吐，可以试这一步。把服务启动脚本里的两项替换成下面的值。客户端也把并发从 112 改成 128，仍发 768 条。

```bash
    --max-running-requests 128 \
    --cuda-graph-bs-decode 1 2 4 6 8 10 12 14 16
```

服务每卡的请求容量从 14 变为 16，所以在原图列表末尾补 16。**全程吞吐再涨 8.2%，稳态再涨 9.4%**，代价是稳态平均 TPOT 从 **14.5 增到 15.3 ms/token**。下面每列跑一轮，768 条都成功。P95 TTFT 可以读成大约 100 条里有 95 条能在这个时间内收到首 token。

| 指标 | 原 C112 | C112 加 8/2 | C128 保持 8/2 |
| --- | ---: | ---: | ---: |
| 八卡全程输出（tok/s） | 5,564.83 | 6,464.30 | 6,994.23 |
| 八卡 AISBench 稳态输出（tok/s） | 5,630.72 | 6,678.63 | 7,305.07 |
| 稳态平均 TTFT（ms） | 2,611.5 | 2,107.9 | 2,035.5 |
| 稳态 P95 TTFT（ms） | 6,569.3 | 5,242.8 | 5,119.4 |
| 稳态平均 TPOT（ms/token） | 17.3 | 14.5 | 15.3 |
| DSpark 草稿上限 / 验证宽度 | 5 / 6 | 5 / 6 | 5 / 6 |
| 稳态平均接受长度 AL（按输出估算） | 4.422 | 4.402 | 4.387 |
| 稳态严格草稿接受率 | 68.57% | 68.16% | 67.88% |

<details markdown="1">
<summary>查看投机解码原始计数</summary>

按表格顺序，接受数 / 提案数是 `518437 / 756090`、`520113 / 763040`、`506992 / 746890`，对应 151,218、152,608、149,378 次验证。

</details>

## 到 C224 时，先把验证图做小

在 C160/N768，继续用 5 个草稿，`--prefill-decode-interval` 从 8 试到 16、24，AISBench 稳态依次是 **7,509、9,011、9,759 tok/s**。扩大到 C224 后换用 `bench_serving`。从这里开始优先看**全程**输出，每个涨幅都用同一工具和同一窗口口径算。

把起步时的 DSpark 配置从 `6/5` 改成下面的 `5/4`。这版参数名里虽然有 `draft`，但 `--speculative-num-draft-tokens 5` 填的是主模型准备的验证位置数。每条请求现在最多猜 4 个草稿，主模型按 5 个位置准备。C224/N1536、间隔 24 下，全程从 **9,486 到 9,619 tok/s**。一张卡装满 28 条时，验证图从 28 × 6 = 168 行降到 28 × 5 = 140 行。

```bash
    --speculative-num-draft-tokens 5 \
    --speculative-dspark-block-size 4 \
```

### 验证宽度定下来，再试补批间隔 32

维持 C224、DeepEP auto 和刚改好的 DSpark，只把间隔 24 改成 32，阈值仍为 2。

```bash
    --prefill-decode-interval 32 \
```

两次 `bench_serving` 各发 1,536 条，同样的热前缀，全部成功。全程吞吐提高 **16.3%**，工具选出的稳态吞吐提高 **6.2%**。

| 指标 | 间隔 24 | 间隔 32 |
| --- | ---: | ---: |
| 八卡全程输出（tok/s） | 9,618.50 | 11,184.13 |
| 八卡原生稳态输出（tok/s） | 11,501.68 | 12,210.65 |
| 全程 P95 TTFT（ms） | 10,569.90 | 9,567.01 |
| 全程平均 TPOT（ms/token） | 17.87 | 15.13 |
| DSpark 草稿上限 / 验证宽度 | 4 / 5 | 4 / 5 |
| 服务报告 AL（原生稳态） | 4.132 | 4.215 |
| 严格草稿接受率 | 未采到 | 未采到 |

在 C224 再往上试到间隔 40，两轮全程合并 **11,418 tok/s**，但相对可比的 32 热轮，P95 TTFT 从 9,226 ms 升到 9,796–10,124 ms。吞吐优先时保留 40，首 token 有硬约束时先对照 32。随后把服务上限和客户端并发都升到 256，图档补 30、32，两轮全程合并 **11,988 tok/s**。

## 换 MoE 后端，再把服务扩到 C768

### C304 到 C448，先试主模型 Decode 走 MegaMoE

想试这一档，先确认所用构建支持给主模型和草稿模型分开选后端。用下面四项替换原来的 DeepEP 配置。JSON 里的 `prefill` 管主模型处理输入，`decode` 管主模型生成阶段。草稿模型在这个实测构建里走 MC2 `low_latency`。重启后确认主模型和草稿模型各自完成图捕获，再开始压测。 [SGLang MegaMoE 后端 PR](https://github.com/sgl-project/sglang/pull/50691)

```bash
    --moe-a2a-backend ascend_ops \
    --deepep-mode auto \
    --speculative-moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
```

[![主模型输入走 AllToAllV，生成走 MegaMoE fused_op，草稿走 MC2 low_latency](../../assets/deepseek-v41-flash-128k-launch-config/03-megamoe-paths.svg)](../../assets/deepseek-v41-flash-128k-launch-config/03-megamoe-paths.svg)

*图 3　JSON 里的 prefill、decode 对应主模型的两条路径。草稿模型由实测构建选到 MC2。*

固定 C304/N1536、间隔 40、图到 38，两边都已有图回放准备融合。两轮全程合并从 **12,623.33 到 13,301.92 tok/s（+5.4%）**。这次收益对应主模型和草稿后端的整组切换。

扩到 C448 时，服务上限和客户端并发一起加，原图表在 38 后补 `40 44 48 52 56`。同时把每卡派发容量从 192 提到 288，给 56 条 × 5 个验证位置留出空间。

```bash
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
```

N3072 两轮合并到 **16,513.29 tok/s**。

后续仍用 C448，换成静态专家布局后，两轮合并到 **19,767.84 tok/s**。布局文件指定模型的专家分别放在哪张卡。这两项要配合实际模型的八卡布局文件使用。

```bash
    --init-expert-location "$EXPERT_LAYOUT_FILE" \
    --ep-dispatch-algorithm static \
```

这时的脚本还保留 `--tokenizer-worker-num 2`，在对应补丁构建中开启 `SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1` 和 `SGLANG_NPU_DIRECT_DSPARK_SPARSE=1`。这三个设置已包含在上述阶段结果中。

### C640 到 C768，三项容量一起对

扩容时一起核对服务上限（`--max-running-requests`）、图档（`--cuda-graph-bs-decode`）和上一节的每卡派发容量。每档都用支持该容量的构建和匹配的八卡布局。

[![C768 的双重换算，768 除以八卡得单卡 96 条，96 乘五得 480 行验证](../../assets/deepseek-v41-flash-128k-launch-config/04-c768-capacity.svg)](../../assets/deepseek-v41-flash-128k-launch-config/04-c768-capacity.svg)

*图 4　服务上限按请求数填，图档按单卡请求数填，派发容量要覆盖单卡验证行数。*

| 并发档 | 服务上限 | 最大图档 | 每卡派发容量 | 全程输出（tok/s） | 正式 AL（逐轮） |
| --- | ---: | ---: | ---: | ---: | --- |
| C448，带静态布局 | 448 | 56 | 288 | 19,767.84 | 4.000 / 4.127 |
| C640 | 640 | 80 | 400 | 20,537.38 | 4.057 / 4.150 |
| C768 | 768 | 96 | 480 | 25,088.36 | 4.106 / 4.122 / 4.054 |

每轮发 3,072 条，保持 4 个草稿、5 个验证位置，正式严格接受率未采到。C640 起设置 `--swa-prefix-tails 16`，C768 增加 `--context-length 135168`。这几轮沿用静态显存比例 0.84、KV 池上限 524288 token、Prefill 分块 32768。C896 在长前缀预热时显存不足，C1024 跑完却只有 **19,462–23,920 tok/s**，所以最终回到 C768。

## 最后补 92 图档，八卡单轮过 30,000

到这里，服务器也换了构建。全程跑过 30,000 的版本用上了设备侧序列长度、尾页专家折叠和 Engram 转换改动，客户端也换成共享输入列表的版本。准备试最终参数时，先对齐构建、客户端和静态专家布局。 [30,000 实测与完整过程](deepseek-v41-flash-128k-hot-decode-tuning.md#10-engram-92)

启动脚本最后把图档末尾的 `88 96` 改成 `88 92 96`。最忙的一张卡有 90 条时，旧列表会选 96，新列表能选 92。

[![实际 90 条请求时，96 档填充 30 行，92 档填充 10 行，两种都要做 450 行有效验证](../../assets/deepseek-v41-flash-128k-launch-config/05-verify-92.svg)](../../assets/deepseek-v41-flash-128k-launch-config/05-verify-92.svg)

*图 5　每条按 5 个位置验证。插入 92 档后，90 条请求对应的有效行数仍是 450，少填 20 行。*

```bash
    --max-running-requests 768 \
    --swa-prefix-tails 16 --context-length 135168 --max-total-tokens 524288 \
    --mem-fraction-static 0.84 \
    --max-prefill-tokens 131072 --chunked-prefill-size 32768 \
    --prefill-decode-interval 40 --prefill-decode-interval-min-bs 2 \
    --speculative-num-draft-tokens 5 --speculative-dspark-block-size 4 \
    --cuda-graph-bs-decode 1 2 4 6 8 10 12 16 20 24 28 32 36 40 44 48 52 56 64 72 80 88 92 96
```

[![C768/N6144 的四组八卡全程与原生稳态输出对比，竖线为 30,000 tok/s](../../assets/deepseek-v41-flash-128k-hot-decode-tuning/18-road-to-30k.svg)](../../assets/deepseek-v41-flash-128k-hot-decode-tuning/18-road-to-30k.svg)

*图 6　圆点是全程，方块是原生稳态，竖线标出 30,000 tok/s。前三组各合并两轮，最后一组是单轮。*

| 同为 C768/N6144，4 草稿 / 5 验证 | 正式轮数 | 全程输出（tok/s） | 正式 AL | 正式严格接受率 |
| --- | ---: | ---: | ---: | --- |
| 尾页折叠 | 2 | 28,500.16 | 4.113 | 未采到 |
| 再加 Engram 改动，图档 88/96 | 2 | 29,553.51 | 4.037 | 未采到 |
| 补 92 图档，带诊断钩子 | 2 | 30,018.59 | 4.047 | 未采到 |
| 补 92 图档，移除诊断钩子 | 1 | **30,345.12** | 3.989 | 未采到 |

最后一轮 **6,144 条成功、0 失败**，八卡稳态 **31,026.95 tok/s**，全程均摊 **3,793.14 tok/s/卡**。平均 TTFT **3,220.79 ms**、TPOT **21.24 ms/token**，请求从发出到完成的平均时间（E2E）为 **24,944.60 ms**。29,553 到 30,345 涉及图档和诊断构建两处变化，92 档的独立收益还要在同一构建上对照。

完整启动命令和环境变量见脚本。跑最终配置时，服务上限用 768，`bench_serving` 的客户端参数用 `--max-concurrency 768 --num-prompts 6144`，并沿用相同的 128K/1K 数据与预热。 [30,345 tok/s 启动参考脚本](../../examples/deepseek-v41-flash-128k-launch-config/launch-30k-reference.sh)

<details markdown="1">
<summary>Q/KV 合并投影实测</summary>

在已改设备侧序列长度的构建上，单独启用 `SGLANG_OPT_FUSE_WQA_WKV=1`，同一客户端和同一负载的两轮合并从 27,950.54 到 28,053.63 tok/s，差 0.37%，低于轮间波动。

</details>

## 拿自己的负载复测

以 C112 加补批参数为例，可以先做一组 A/B 对照。

1. 用原配置预热并跑完 768 条，记下全程输出吞吐和失败数。
2. 加两行补批参数，重启后照原方式预热，再发相同的 768 条。
3. 对照全程吞吐，检查 P95 TTFT、平均 TPOT 和失败数。吞吐涨了、延迟仍达标，再保留新配置。

如果业务请求经常换前缀，或者输入和生成分开部署，先用自己的流量跑出基线。

<details markdown="1">
<summary>三个实测掉速的配法</summary>

- C256 把 `--chunked-prefill-size` 从 32768 改到 16384，全程降到 10,986 tok/s。
- C448 把 `--prefill-decode-interval-min-bs` 从 2 拉到 48，补批太频繁，全程只有 9,389 tok/s。
- C768 把间隔从 40 缩回 32，同负载全程降到 27,278 tok/s。

</details>

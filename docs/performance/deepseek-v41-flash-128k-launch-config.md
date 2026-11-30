# DeepSeek-V4.1-Flash 128K 热前缀压测，从并发 48 起步怎么改启动配置？

在单机八张 Ascend 950DT 上跑 DeepSeek-V4.1-Flash 的 128K 热前缀压测，我们从 **C48/N128** 起步（C 表示客户端并发上限，N 表示单轮总请求数，AISBench 稳态 **3,326.84 tok/s**），沿启动参数、调度策略和后端配置一路调到 **C768/N6144** 全程 **30,345.12 tok/s**（稳态 **31,026.95 tok/s**，6,144 条 0 失败）。

## 核心结论与参数速查

如果你手头也是单机八卡 Ascend 950DT（TP8 加 Attention DP8、Prefill/Decode 共置、HiCache 关闭、128K 高命中热前缀），可以直接拿 [C48 起步启动脚本](../../examples/deepseek-v41-flash-128k-launch-config/launch-c48-reference.sh) 跑通基线，或者在对齐对应补丁构建与静态专家布局后直接套用 [30,345 tok/s 启动参考脚本](../../examples/deepseek-v41-flash-128k-launch-config/launch-30k-reference.sh)。下表汇总了从起步到封顶最关键的几组参数改动与对应实测变化。

| 调优动作 | 关键参数 / 环境变量 | 起步基线（C48） | 最终推荐（C768） | 对应阶段实测效果 |
| --- | --- | --- | --- | --- |
| 显存与分块基线 | `--mem-fraction-static` / `--max-total-tokens` / `--chunked-prefill-size` | `0.84` / `524288` / `32768` | 保持不变，补 `--swa-prefix-tails 16 --context-length 135168` | C768 按这组配置完成三轮。C256 单独缩小 Prefill 分块的对照掉速 |
| 补批防打断 | `--prefill-decode-interval` / `--prefill-decode-interval-min-bs` | 未开启 | `40` / `2`（高并发）；首字敏感可先试 `32` / `2` | C112 加 `8/2` 全程 **+16.2%**、稳态 **+18.6%**；C224 从 `24` 拉到 `32` 全程 **+16.3%** |
| 收窄验证图 | `--speculative-num-draft-tokens` / `--speculative-dspark-block-size` | `6` / `5`（5 草稿 6 验证） | `5` / `4`（4 草稿 5 验证） | C224 单卡验证图从 168 行压到 140 行，全程 9,486 → 9,619 tok/s |
| 拆分 MoE 后端 | `--moe-a2a-backend` / `--moe-ascend-ops-config` | `deepep` + `auto` | `ascend_ops` + `'{"prefill":"alltoallv","decode":"fused_op"}'` | C304 主模型 Decode 切 MegaMoE（草稿走 MC2），两轮全程 **+5.4%**（需对应构建） |
| 静态专家布局 | `--init-expert-location` / `--ep-dispatch-algorithm` | 无 | 传入八卡布局文件 + `static` | C448 两轮全程从 16,513 提到 **19,767.84 tok/s** |
| 并发与三项容量联动 | `--max-running-requests` / `--cuda-graph-bs-decode` / `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | `64` / 最大 `12` / 默认 | `768` / 末尾 `88 92 96` / `480` | 扩到 C768 全程 25,088 tok/s，叠加新构建与 92 档单轮过 **30,345.12 tok/s** |

落地时牢记四条能直接省掉返工的规则。

1. **每次扩并发，三项容量必须按公式一起改**。Attention DP8 且 DSpark 为 4 草稿 / 5 验证时，`--max-running-requests` 填八卡总请求数，`--cuda-graph-bs-decode` 最大档填单卡上限（总请求数除以 8），环境变量 `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` 至少盖住单卡验证总行数（单卡上限乘以 5）。例如 C768 对应 `768`、单卡 `96` 档和派发容量 `480`；高并发常见批量落在 90 上下，在 `88` 和 `96` 之间补进 `92` 档能直接减少无效填充。
2. **先看补批日志，再决定是否加间隔。** 前缀命中 99.90% 时，每条 128K 请求仍有 128 个 token 要做 Prefill。C112 基线频繁单条补批，试 `8 / 2` 后有收益。后续多个并发分别测了 `24`、`32`、`40`，每次用相同负载对照 TTFT 和吞吐，再决定是否留档。 [补批参数怎么配](sglang-prefill-decode-interval-tuning.md)
3. **避开四个已验证会掉速或 OOM 的配法**。不要把 `--chunked-prefill-size` 缩到 `16384`（C256 全程降到 10,986 tok/s）；不要把 `--prefill-decode-interval-min-bs` 拉大（C448 设成 `48` 全程掉到 9,389 tok/s）；不要在 C768 把间隔缩回 `32`（同负载降到 27,278 tok/s）；也不要盲目继续拉高并发（C896 预热显存不足，C1024 反跌回 19,462–23,920 tok/s）。
4. **先对齐前提再套用**。正式计时前务必清缓存并完成两波 128K 长前缀真实预热；MegaMoE 后端、静态专家布局以及 30,345 tok/s 终态依赖特定补丁构建与布局文件。如果你的业务经常切换前缀，或者采用了 Prefill/Decode 分离部署，先照下文第一节跑通 C48 基线，再按真实流量逐档验证。

下面按真实调参的先后顺序，把每一步的具体改法、原因和前后实测完整展开。

## 先跑出 C48 基线

[![C48 启动和测试参数的位置，客户端并发 48、服务运行上限 64、正式数据集 128 条](../../assets/deepseek-v41-flash-128k-launch-config/01-c48-controls.svg)](../../assets/deepseek-v41-flash-128k-launch-config/01-c48-controls.svg)

*图 1　C48 里的 48 只在压测端设置。服务端可以按上限 64 启动。*

并发、服务上限与每轮实际 Decode 批量有各自的观测入口。 [从 C48 到 C1024，怎样核对这三个数](sglang-concurrency-vs-decode-batch.md)

硬件环境是单机八张 Ascend 950DT。并行策略采用 TP8 加 Attention DP8，模型计算切到八张卡，同时每张卡各自负责不同请求的注意力计算；Prefill（处理输入）与 Decode（生成输出）共置在同一个服务里，HiCache 关闭。

如果手头已经有能跑起来的启动脚本，直接在 `python3 -m sglang.launch_server` 后面核对替换下面这组核心参数就行；也可以直接拿这份 [C48 起步启动脚本](../../examples/deepseek-v41-flash-128k-launch-config/launch-c48-reference.sh)，在 Ascend 容器里导出 `MODEL_PATH`、`SGLANG_PATH`（指向 SGLang 的 `python` 目录）和 `SGLANG_ADMIN_API_KEY`，然后运行 `bash launch-c48-reference.sh`：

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

这里有两组数字刚上手时容易看混：启动脚本里的 `--max-running-requests 64` 管的是服务端能同时容纳的请求上限，压测端如果只发 48 并发，先撞到的是客户端上限，服务端留着 64 的余量刚好够后续直接升到 C64 而不用重启；`--cuda-graph-bs-decode` 后面那一串数字则是单卡提前捕获好的解码图档，运行时系统会挑一个刚好能装下当前本地批次的档位来回放。

服务端就绪后再配压测端。这版 AISBench 配置里设 `batch_size=48`，正式数据集放 128 条请求，每条输入 131,072 token、输出 1,024 token。开打前先清一次缓存，再分两波各预热 8 条请求，把公共前缀铺进全部八张卡的缓存里；预热结束再发正式请求，实测每条都能复用前 130,944 个输入 token，前缀命中率 **99.90%**。

首轮 128 条请求全部成功。看报告时要注意区分两个窗口口径：**全程**从发出第一条算到最后一条结束，包着头尾的起跑和排空；**稳态**则是 AISBench 截出的服务满载段（这一轮挑中了 76 条）。除了开头提到的稳态输出 3,326.84 tok/s，稳态下的平均首 token 等待（TTFT）为 **911.8 ms**，首 token 之后每生成一个 token 的平均耗时（TPOT）为 **13.3 ms/token**。

因为开了 DSpark 投机解码，记录吞吐和延迟时最好顺手把接受情况一并记下来。起步配置每条请求每轮最多让草稿模型猜 5 个 token，主模型按 6 个位置准备验证图。评估投机效率看两个数：平均接受长度（AL）衡量每条请求单轮实际推进了几个 token，严格草稿接受率衡量猜出来的草稿有多少通过了主模型验证。这轮稳态 AL 按输出估算为 **4.329**，严格接受率 **66.71%**（59,961 / 89,885，共 17,977 次验证）。

以上起步参数对应 SGLang `2e4eebbc58`，换其他版本前记得先在容器里跑一遍 `python3 -m sglang.launch_server --help` 核对参数名。另外对 128K 长输入，务必等真实长前缀预热全部落地再开始计时，完整缓存与压测口径见 [128K 压测与缓存口径](deepseek-v41-flash-128k-hot-decode-tuning.md#128k-prefill)。

## 先改并发，长测掉速再调补批

### C48 到 C112，比较时都发 256 条

把基线跑稳后，先把正式数据集加到 256 条，用 C48 重新测一遍，好让后面的并发档位都在同一份 N256 负载下对齐。升到 C64 时，因为服务端原本就开着 `--max-running-requests 64`，压测端直接把并发改成 64 就能复用；再往上推才需要动服务端。比如从 C96 升到 C112，先把 `--max-running-requests` 提到 112，同时算一下单卡上限：Attention DP8 下 `112 ÷ 8 = 14`，所以把 `14` 补进 `--cuda-graph-bs-decode` 末尾。

| 客户端并发 | `--max-running-requests` | `--cuda-graph-bs-decode` | AISBench 稳态输出（tok/s） | 平均 TPOT（ms/token） | AL / 严格草稿接受率 |
| ---: | ---: | --- | ---: | ---: | --- |
| 48 | 64 | `1 2 4 6 8 12` | 3,658.31 | 12.5 | 4.435 / 68.83% |
| 64 | 64 | `1 2 4 6 8 12` | 4,077.39 | 13.4 | 4.215 / 64.45% |
| 80 | 80 | `1 2 4 6 8 10` | 4,757.20 | 13.5 | 4.480 / 69.73% |
| 96 | 96 | `1 2 4 6 8 10 12` | 5,931.30 | 14.5 | 4.339 / 66.90% |
| 112 | 112 | `1 2 4 6 8 10 12 14` | 6,928.69 | 13.6 | 4.412 / 68.36% |

这五档全都完整跑完了 256 条，DSpark 保持 5 草稿 / 6 验证，AL 同样按稳态输出估算。

<details markdown="1">
<summary>查看投机解码原始计数</summary>

按表格顺序，严格接受率的接受数 / 提案数是 `164485 / 238990`、`150287 / 233200`、`138671 / 198865`、`121565 / 181710`、`114248 / 167125`，对应 47,798、46,640、39,773、36,342、33,425 次验证。

</details>

### C112 拉长到 768 条，试加两行补批参数

C112/N256 虽然跑出了 6,928.69 tok/s，但它的稳态窗口其实只盖了约 21 秒。一旦保持服务端上限 112 和图档 14 不动、把正式请求拉长到 768 条，稳态吞吐立刻掉到了 **5,630.72 tok/s**。

掉速的原因出在补批太碎。哪怕前缀命中率高达 99.90%，每条新进来的 128K 热请求依然有末尾 128 个未命中 token 要走一次 Prefill。长测里老请求陆陆续续结束，新请求零零散散补进来，每次只插进 1 条 Prefill 就会打断一次全批 Decode。往启动参数里加上下面两行（已有同名参数直接替换）就能把零散补位攒起来：

```bash
    --prefill-decode-interval 8 \
    --prefill-decode-interval-min-bs 2 \
```

加上之后，调度器会让正在生成的请求先多跑几轮，等新来的请求攒成一小批再一起接进来做 Prefill；只有当本地正在解码的批次跌破 2 条时，才破例提前接新请求，免得卡空转。

[![逐条补位和集中补批的调度顺序示意](../../assets/deepseek-v41-flash-128k-launch-config/02-refill-order.svg)](../../assets/deepseek-v41-flash-128k-launch-config/02-refill-order.svg)

*图 2　同样接进 E 和 F。集中补批把两次处理输入合成一次，方格宽度仅用于表示顺序。*

效果非常直接：在完全相同的 C112/N768 负载下，一次只接 1 条请求的零碎 Prefill 从 **217 次掉到了 97 次**，八卡全程吞吐从 **5,564.83 涨到 6,464.30 tok/s（+16.2%）**，稳态吞吐涨了 **18.6%**，稳态平均 TPOT 也从 **17.3 降到 14.5 ms/token**。 [补批对照图解](decode-batch-prefill-refill.md) · [如何估算间隔和设置阈值](sglang-prefill-decode-interval-tuning.md)

### 保留补批参数，再从 C112 升到 C128

确认 `8/2` 这组补批参数见效后，想继续抬吞吐可以顺势把并发提到 C128。服务端把下面两项换掉，客户端把并发从 112 改成 128，依然发 768 条：

```bash
    --max-running-requests 128 \
    --cuda-graph-bs-decode 1 2 4 6 8 10 12 14 16
```

单卡请求容量从 14 升到了 16，所以在原图档列表末尾补上 `16`。实测结果里，**全程吞吐再涨 8.2%，稳态再涨 9.4%**，换来的代价是稳态平均 TPOT 从 **14.5 升到 15.3 ms/token**。下面三列各跑一轮，768 条全部成功（P95 TTFT 表示大约 100 条里有 95 条能在这个时间内看到首 token）：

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

继续往上推并发时，补批间隔还可以放得更宽。在 C160/N768、仍用 5 草稿配置下，把 `--prefill-decode-interval` 从 8 依次拉到 16 和 24，AISBench 稳态吞吐分别走到 **7,509、9,011、9,759 tok/s**。扩到 C224 后压测工具换成了 `bench_serving`，从这里往后正文优先比较**全程**输出，每组涨幅都严格守在同一工具、同一窗口口径内。

并发一高，单卡验证行数也跟着膨胀，这时把 DSpark 从起步的 `6/5` 收成 `5/4` 反而更划算：

```bash
    --speculative-num-draft-tokens 5 \
    --speculative-dspark-block-size 4 \
```

这版参数命名有点绕，虽然带着 `draft`，但 `--speculative-num-draft-tokens 5` 实际填的是主模型准备的验证位置数，`--speculative-dspark-block-size 4` 才是每轮最多猜的草稿数。在 C224 下每卡装满 28 条请求，改小一格后单卡验证图从 `28 × 6 = 168` 行压到了 `28 × 5 = 140` 行；在 C224/N1536、间隔 24 条件下，全程吞吐从 **9,486 提到了 9,619 tok/s**。

### 验证宽度定下来，再试补批间隔 32

验证图定在 `5/4` 后，维持 C224、DeepEP auto 和最小补批阈值 2 不动，单把补批间隔从 24 拉到 32：

```bash
    --prefill-decode-interval 32 \
```

两轮 `bench_serving` 各发 1,536 条相同热前缀请求，全部成功。全程输出直接涨了 **16.3%**，工具截出的原生稳态吞吐也涨了 **6.2%**，连 P95 TTFT 和平均 TPOT 都顺带降了一截：

| 指标 | 间隔 24 | 间隔 32 |
| --- | ---: | ---: |
| 八卡全程输出（tok/s） | 9,618.50 | 11,184.13 |
| 八卡原生稳态输出（tok/s） | 11,501.68 | 12,210.65 |
| 全程 P95 TTFT（ms） | 10,569.90 | 9,567.01 |
| 全程平均 TPOT（ms/token） | 17.87 | 15.13 |
| DSpark 草稿上限 / 验证宽度 | 4 / 5 | 4 / 5 |
| 服务报告 AL（原生稳态） | 4.132 | 4.215 |
| 严格草稿接受率 | 未采到 | 未采到 |

我们在 C224 下还继续试到了间隔 40：两轮全程合并能走到 **11,418 tok/s**，但对照可比的间隔 32 热轮，P95 TTFT 从 9,226 ms 抬到了 9,796–10,124 ms。怎么选很简单：吞吐优先就留 40，首字延迟卡得紧就先比 32。随后把服务端上限和客户端并发同步提到 256、图档补上 `30 32`，两轮全程合并继续推到 **11,988 tok/s**。

## 换 MoE 后端，再把服务扩到 C768

### C304 到 C448，先试主模型 Decode 走 MegaMoE

走到三百并发以上，光调调度和验证宽度已经不够，需要动 MoE 通信与算子后端。想试这一档，先确认你的构建支持给主模型和草稿模型分开指定后端（背景见 [SGLang MegaMoE 后端 PR](https://github.com/sgl-project/sglang/pull/50691)），然后用下面四行替换原来的 DeepEP 配置：

```bash
    --moe-a2a-backend ascend_ops \
    --deepep-mode auto \
    --speculative-moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
```

主模型和草稿都选了 `ascend_ops`，两边会读这份阶段 JSON。实测构建在构造草稿专家层时会根据专家形状选择 MC2 `low_latency`，主模型 Decode 继续走融合。重启后，查启动日志确认两套图都捕完，再放流量。 [三项 MoE 启动参数怎么分别配](sglang-ascend-moe-prefill-target-draft-backends.md)

[![主模型输入走 AllToAllV，生成走 MegaMoE fused_op，草稿走 MC2 low_latency](../../assets/deepseek-v41-flash-128k-launch-config/03-megamoe-paths.svg)](../../assets/deepseek-v41-flash-128k-launch-config/03-megamoe-paths.svg)

*图 3　实测构建下的三条执行路径。主模型按阶段 JSON 选择，草稿由构造逻辑选到 MC2。*

在 C304/N1536、间隔 40、图档到 38、两边都开着图回放准备融合的条件下，切完这组主/草稿后端，两轮全程合并从 **12,623.33 涨到 13,301.92 tok/s（+5.4%）**。

接着往 C448 扩时，服务端上限与客户端并发一起拉高，图档在 `38` 后补上 `40 44 48 52 56`。同时不能漏掉环境变量里的每卡派发容量：单卡 56 条请求乘以 5 个验证位置就是 280 行，原来的 192 装不下，必须调到 288：

```bash
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
```

这一档跑完 N3072，两轮合并提高到 **16,513.29 tok/s**。紧接着保持 C448 不变，把专家分布换成针对当前模型和负载生成的静态八卡布局文件，两轮合并进一步升到 **19,767.84 tok/s**：

```bash
    --init-expert-location "$EXPERT_LAYOUT_FILE" \
    --ep-dispatch-algorithm static \
```

补充说明一下，这个阶段的启动脚本里同时留着 `--tokenizer-worker-num 2`，并在对应补丁构建中开启了 `SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1` 和 `SGLANG_NPU_DIRECT_DSPARK_SPARSE=1`，上面的阶段成绩已经包含这三项。

### C640 到 C768，三项容量一起对

再往上拉到 C640 和 C768，最容易踩的坑是只改了并发、忘了同步改另外两项容量。每次扩容都要把三个数字一起算清：服务上限（`--max-running-requests`）按八卡总请求数填，最大图档（`--cuda-graph-bs-decode`）按单卡请求数填，每卡派发容量（`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK`）则要盖住单卡验证总行数（单卡请求数 × 5），同时配齐支持该容量的构建与八卡布局文件。 [派发容量怎么按后端核对](sglang-deepep-dispatch-capacity-96-to-480.md)

[![C768 的双重换算，768 除以八卡得单卡 96 条，96 乘五得 480 行验证](../../assets/deepseek-v41-flash-128k-launch-config/04-c768-capacity.svg)](../../assets/deepseek-v41-flash-128k-launch-config/04-c768-capacity.svg)

*图 4　服务上限按请求数填，图档按单卡请求数填，派发容量要覆盖单卡验证行数。*

| 并发档 | 服务上限 | 最大图档 | 每卡派发容量 | 全程输出（tok/s） | 正式 AL（逐轮） |
| --- | ---: | ---: | ---: | ---: | --- |
| C448，带静态布局 | 448 | 56 | 288 | 19,767.84 | 4.000 / 4.127 |
| C640 | 640 | 80 | 400 | 20,537.38 | 4.057 / 4.150 |
| C768 | 768 | 96 | 480 | 25,088.36 | 4.106 / 4.122 / 4.054 |

这几档每轮都发 3,072 条，维持 4 草稿 / 5 验证（正式严格接受率未采到），静态显存比例 0.84、KV 池上限 524,288 token 和 Prefill 分块 32,768 都沿用原值；另外从 C640 起加上了 `--swa-prefix-tails 16`，C768 补了 `--context-length 135168`。这两个参数怎样算、冷输入为什么有时还要扩大 SWA 池，见 [上下文上限与 SWA 尾部预算](sglang-swa-prefix-tails-and-context-length.md)。我们也试过更高的并发，C896 在长前缀预热时显存不足，C1024 虽然跑通了，全程却掉回 **19,462–23,920 tok/s**，所以最终回到 C768。 捕图报错、真实预热 OOM 和运行批量不涨时各查什么，见[三个容量参数的排查实录](sglang-serving-capacity-128k-warmup-oom.md)。

## 最后补 92 图档，八卡单轮过 30,000

跨过 30,000 tok/s 这一档，不只是改了启动参数，服务端构建也换成了合入设备侧序列长度、尾页专家折叠和 Engram 转换改动的新版本，客户端同步换成了共享输入列表版本。如果想复现下面这组最终参数，记得先把构建、客户端和静态专家布局一起对齐（完整演进见 [30,000 实测与完整过程](deepseek-v41-flash-128k-hot-decode-tuning.md#10-engram-92)）。

启动参数上的最后一笔改动很小，只是把 `--cuda-graph-bs-decode` 末尾的 `88 96` 改成 `88 92 96`。高并发运行时，最忙的一张卡常常落在 90 条请求上下，没有 92 档时只能往上凑到 96，多填 6 条请求（30 行验证）；插上 92 档后只多填 2 条（10 行），每步少算 20 行无效验证。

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

最后一轮 **6,144 条请求全部成功、0 失败**，八卡稳态达到 **31,026.95 tok/s**，全程折合单卡 **3,793.14 tok/s**；同时平均 TTFT 为 **3,220.79 ms**、TPOT 为 **21.24 ms/token**，单条请求的平均端到端耗时（E2E）为 **24,944.60 ms**。不过从 29,553 到 30,345 同时动了 92 图档和移除诊断钩子两件事，如果想单独评估 92 档的净收益，还应在同一个构建上做一组干净对照。

完整启动命令和环境变量已整理进 [30,345 tok/s 启动参考脚本](../../examples/deepseek-v41-flash-128k-launch-config/launch-30k-reference.sh)。跑这档最终配置时，服务端上限设 768，压测端 `bench_serving` 传 `--max-concurrency 768 --num-prompts 6144`，沿用前面相同的 128K/1K 热前缀数据与预热步骤即可。

<details markdown="1">
<summary>Q/KV 合并投影实测</summary>

在已改设备侧序列长度的构建上，单独启用 `SGLANG_OPT_FUSE_WQA_WKV=1`，同一客户端和同一负载的两轮合并从 27,950.54 到 28,053.63 tok/s，差 0.37%，低于轮间波动。

</details>

想给自己的服务补一档，可以先按实际批量分布算一遍。 [SGLang 解码图档怎么配？](deepseek-v41-flash-decode-graph-buckets.md)

## 拿自己的负载复测

上面的每一步都适合拿自己的流量做一次小成本 A/B 验证。以最容易复现的“C112 加补批参数”为例，按这三步就能验出来：

1. 先用原配置按常规方式预热并跑完 768 条，记下全程输出吞吐、P95 TTFT、平均 TPOT 和失败数。
2. 在启动脚本里补上 `--prefill-decode-interval 8` 和 `--prefill-decode-interval-min-bs 2`，重启并用完全相同的方式预热，再重发同一批 768 条请求。
3. 并排对比两轮结果：只有当全程吞吐明显抬升、延迟和零失败依然守住红线，才把这组新参数留进配置。

如果你的线上请求经常切换前缀，或者 Prefill 和 Decode 分离部署，不要直接照抄上面的极限并发和补批间隔，先拿真实业务流量跑出自己的基线再逐档试。

<details markdown="1">
<summary>三个实测掉速的配法</summary>

- C256 把 `--chunked-prefill-size` 从 32768 改到 16384，全程降到 10,986 tok/s。
- C448 把 `--prefill-decode-interval-min-bs` 从 2 拉到 48，补批太频繁，全程只有 9,389 tok/s。
- C768 把间隔从 40 缩回 32，同负载全程降到 27,278 tok/s。

</details>

如果手头是 Ascend 910C，可以按单机八卡的六档数据选起步配置。 [Ascend 910C 热前缀启动与调优](deepseek-v41-flash-ascend-910c-hot-prefix-tuning.md)

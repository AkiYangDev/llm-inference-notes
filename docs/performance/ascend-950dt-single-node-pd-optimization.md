# Ascend 950DT 单机 PD 调优：128K/1K、90% Cache 场景下的配置与实测

在 Ascend 950DT 单机 PD 分离环境上，这轮针对 128K 输入、1K 输出、九成左右前缀缓存命中的调优，把代表记录的平均输出吞吐从约 750 tok/s 推到了 1626 tok/s。变动分布在两端，Prefill（P）端关掉了 HiCache、多流与 WAR barrier，Decode（D）端启用了 DSPARK 投机解码，并补齐了通信容量和中间 Graph 档位。不过，客户端并发上限与实际缓存命中率在两组记录里也跟着变了，所以这个结果只能连同整组条件一起看，不能粗暴拆成单个开关的独立贡献。

下面先把两端调整前后的配置逻辑讲透，再拆解一轮单独归档的完整压测（N192 / C48 / rate2）。那一轮的吞吐进一步走到了 1782.61 tok/s，但把单条请求的时长剖开之后，真正占掉大头的并不是 Decode，而是首 Token 之前的等待与计算。

## 一、负载条件与结果口径

这次部署把 P 和 D 放在同一台物理机上，各自运行独立的服务实例。Router 负责协调请求，P 端处理输入并准备好前缀缓存，D 端接手 KV 状态后持续生成，两端的调度节奏与状态交接都会直接算进端到端时延。模型是 DeepSeek 系列 MoE，运行在本次 SGLang Ascend 适配环境中，下文保留了实际调优参数写法，内部版本号与部署地址已脱敏省略。

先把两条代表记录放到同一张表里对照。

| 指标 | 早期记录 | 调优后记录 |
| --- | ---: | ---: |
| 客户端并发上限 | 160 | 48 |
| 实际缓存命中率 | 88.6% | 92.1% |
| 平均 TTFT | 50.8 s | 7.5 s |
| 平均 TPOT | 17.3 ms | 4.45 ms |
| 平均输出吞吐 | 约 750 tok/s | 1626 tok/s |

读这组数字时要盯紧各自的时间范围。TTFT 截止到首 Token 返回，TPOT 衡量后续每枚输出 Token 的平均间隔，平均输出吞吐则拿整轮完成的总输出除以测试总时长。更关键的是负载条件的变化，客户端并发从 160 降到 48，实际缓存命中率从 88.6% 升到 92.1%。换算成真正需要 Prefill 重算的非命中比例，是从 11.4% 降到了 7.9%，降幅大约 30.7%。正因为输入负载本身变轻了，吞吐翻倍是“配置调整 + 并发与命中变化”共同作用的结果，无法反推出每个开关各自贡献了多少。

两端落地的核心配置改动可以汇总为三块，`--quantization fp8`、`--kv-cache-dtype fp8_e4m3` 与 `expandable_segments:True` 在前后均保持沿用。

| 调整位置 | 主要变化 | 调整目的 |
| --- | --- | --- |
| P 端 | 关闭 HiCache、多流和 WAR barrier | 调整缓存层级与执行方式 |
| D 端算法 | 启用 DSPARK，draft tokens 设为 7，block size 设为 6 | 让一次验证推进多个有效输出 token |
| D 端运行配置 | 扩大 dispatch 容量、增加图档位、调整通信缓冲 | 容纳更大的验证 batch，减少填充工作 |

## 二、P 端：关闭 HiCache，保留设备前缀复用

P 端最直接的一刀是拿掉主机侧分层缓存（HiCache），观测到整体表现改善后决定保留这一调整，同时让设备端的前缀缓存照常工作。被移除的原始参数如下。

```bash
# 原始 P 配置；本次删除了这些 HiCache 参数
--enable-hierarchical-cache \
--hicache-io-backend kernel_ascend \
--hicache-ratio 1.5 \
--hicache-write-policy write_through
```

HiCache 本身的设计目标是突破设备显存上限。当旧前缀被逐出设备后，如果主机内存里还留着一份备份，下次命中就能直接回搬，省掉一次重算；但这种扩容同样会引入主机内存管理、同步写入和来回搬运的开销（具体容量与写入策略可参考 [HiCache 官方文档](https://docs.sglang.ai/advanced_features/hicache_best_practices.html)）。

回到眼下这套压测负载，所有请求反复复用同一段共享前缀，设备显存本来就装得下。此时开着主机缓存，不仅派不上恢复用场，反而可能多做了一层维护与写入搬运（现有记录未对这部分做逐项拆表计时）。换到多前缀、总历史超出设备容量的业务场景时，就需要重新实测主机恢复收益与维护成本之间的差额。

[![单机 PD 缓存路径：设备前缀复用和 P 到 D 的状态传输保留，主机缓存支路关闭](../../assets/ascend-950dt-single-node-pd-optimization/pd-cache-paths.svg)](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/ascend-950dt-single-node-pd-optimization/pd-cache-paths.svg)

对照示意图可以看出，我们关掉的只是向上走主机内存的那条支路，设备内前缀复用和 P→D 状态传输依然正常运转，`--enable-cache-report` 和两端原有的 PD 环境变量也全部保留。后面那轮完整测试的统计直接印证了这一点，91.3% 的缓存命中全部来自 Device，Host 命中为 0。不过即便命中九成，128K 输入里依然剩下约 13K 未命中部分需要现场计算，且计算时仍要访问整段历史状态。

同一时间，P 端还成组关掉了多流和 WAR barrier 开关，原有的 `chunked-prefill-size=65536` 与 DeepEP 长序列配置则原封不动。

| 配置 | 原始状态 | 调整后 |
| --- | --- | --- |
| `SGLANG_NPU_USE_MULTI_STREAM` | 开启 | 关闭 |
| `SGLANG_ENABLE_WAR_BARRIER` | 开启 | 关闭 |
| `SGLANG_FORCE_COARSE_WAR_BARRIER` | 开启 | 关闭 |

多流虽然提供并发机会，但也引入了跨流同步依赖；WAR（write-after-read）barrier 则保证写入前等待读取完成。因为这几项是打包一起关掉的，没有逐一做消融，现有记录支持的只是整组关闭后的综合选择。

## 三、D 端：用 DSPARK 增加每轮有效输出

D 端在保留原有 SpecV2 和 overlap 环境配置的基础上，正式补入了 DSPARK 投机解码参数。

```bash
--speculative-algorithm DSPARK \
--speculative-draft-attention-backend ascend \
--speculative-num-draft-tokens 7 \
--speculative-dspark-block-size 6
```

普通自回归 Decode 每跑完一整轮前向，单条请求只能向前迈出 1 个位置。开启 DSPARK 之后，先由草稿侧一次性提出多个候选，再交由 Target 模型一次并行验证，单轮就能提交多个有效 Token。

[![投机解码概念示意：六个候选进入验证，前四个通过并提交，后面的候选不提交](../../assets/ascend-950dt-single-node-pd-optimization/speculative-cycle.svg)](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/ascend-950dt-single-node-pd-optimization/speculative-cycle.svg)

图里展示的是最核心的收支逻辑，前四个候选通过验证并写入确认历史，后面的候选则丢弃不提交。单请求每输出一枚 Token 的平均成本，可以用它经历一次 Draft/Verify 周期的总时间除以有效提交数来估。举个直观的例子，20 ms 提交 5 枚是 4 ms/Token，如果换成 30 ms 提交 6 枚，平均成本反而升到了 5 ms/Token；放到多请求并发里，还要把整个 batch 的总工作量拉进同一个周期里核算。

参数里的 `draft tokens=7` 和 `block size=6` 只是框定了单轮执行宽度，真正每轮能通过几枚要看运行期统计，而合不合算最终要回到 TPOT 和整轮吞吐上裁决（更细的收支模型见[投机解码性能分析](deepseek-v4-speculative-performance-analysis.md)）。同时别忘了配套改容量，Verify 阶段每条请求会展开成多行输入，后面的通信与图捕获绝不能再按客户端请求数来估算。

## 四、通信容量与图捕获配置

### Dispatch 容量按实际输入行检查

刚把 DSPARK 跑起来时，系统直接撞上了 `num_max_dispatch_tokens_per_rank >= x.size(0)` 断言。这条检查盯的是当前 Rank 实际吃进去的输入行数，而这里的行数已经包含了投机解码展开出来的多行以及 Graph padding。拿个教学算例说明单位，8 条请求每条展开 7 行，实际送进来的就是 `8 × 7 = 56` 行。

原本 `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` 只设了 35，放不下展开后的验证批次。调优过程中，P 端调整到 128，D 端先从 35 提到 128，最终放到 512 才满足本轮固定捕获图的最大行要求。D 端一揽子运行参数的变化整理如下。

| 配置 | 原始 D | 调整后 D |
| --- | --- | --- |
| Dispatch token 上限 | 35 | 512 |
| `DEEPEP_HCCL_BUFFSIZE` | 400 | 2600 |
| 图捕获 batch 档位 | 1、2、4、16 | 1、2、3、4、6、8、10、12、14、16 |
| `max-running-requests` | 64 | 196 |
| `chunked-prefill-size` | 16384 | -1 |

### 中间图档位减少请求槽位填充

D 端原本就启用了 Graph，这次同时把参数入口从 `--cuda-graph-bs` 换成了 `--cuda-graph-bs-decode`（参数名里保留了 CUDA 字样，底层实际运行在 NPU 上）。更实质的改动在于把稀疏的捕获档位填密了，原先从 4 直接跳到 16，这次把 3、6、8、10、12、14 全部补齐，让中间尺寸的 batch 能落进更贴身的图档位。

[![图填充示例：实际 batch 为五条请求，原档位补齐到十六，新档位补齐到六](../../assets/ascend-950dt-single-node-pd-optimization/graph-padding.svg)](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/ascend-950dt-single-node-pd-optimization/graph-padding.svg)

拿 5 条活跃请求举例，旧档位只能补齐到 16，多填了 11 个空请求槽；补齐档位后只需向上凑到 6，填充槽位降到了 1 个。放到投机 Verify 阶段，每多填 1 条空请求，浪费的还是展开后的多行 Token。减少填充行数确实为省算力创造了空间，不过真实耗时还要看不同尺寸下的算子效率，而且增加档位也会推高启动时的图捕获时间和静态显存占用。另外要分清两层上限，C48 限制的是客户端在途并发，Worker 捕获档位仍要按本地实际拿到的 batch 尺寸来配。

### 其余容量与通信配置

配合扩大的 dispatch 上限，通信缓冲 `DEEPEP_HCCL_BUFFSIZE` 从 400 提到了 2600，同时为 D 端补齐了长序列相关环境变量。

```bash
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=8192
export DEEPEP_NORMAL_LONG_SEQ_ROUND=8
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
```

这些参数是否实际生效取决于运行命中的通信分支，同时也要分清口径，128K 是历史上下文长度，MoE 每步处理的输入仍按本轮新行数计算。另外两项改动里，`chunked-prefill-size=-1` 在 D 端直接关掉了分块 Prefill；`max-running-requests` 虽然从 64 抬到了 196，但后面完整测试的报告峰值并发只有 39，连旧上限 64 都没摸到，因此不能把收益归到这项上。工程记录层面也一并补齐了短板，原来只有 P 端用 `tee` 留日志，调整后两端都保留完整初始化输出，且切换代码或权重目录时同步归档真实版本身份，避免事后只剩一个看不出内容的目录名。

## 五、完整压测的吞吐和时延

改完配置后，我们单独跑了一轮完整归档压测，负载设定为总请求数 `N192`、最大在途并发 `C48`、到达速率 `2 req/s`（与开头 TTFT 7.5 s 的代表记录分别归档）。这三个旋钮各管一段，`N` 管总样本量，`C` 管同时压在服务端的最大在途数，`rate` 管客户端往外吐请求的节奏；哪怕 `C` 设得够大，如果到达速率跟不上，服务端依然可能出现供给不足。

这轮压测使用共享前缀、目标输出 1,024、预热 16 条、固定 seed 100，完整压测参数收在下面折叠段里。

<details markdown="1">
<summary>本轮压测参数摘录</summary>

```bash
--gsp-num-groups 1 \
--gsp-prompts-per-group 192 \
--gsp-system-prompt-len 117965 \
--gsp-question-len 9216 \
--gsp-output-len 1024 \
--gsp-range-ratio 1 \
--max-concurrency 48 \
--request-rate 2 \
--warmup-requests 16 \
--seed 100
```

记录中的 `flush_cache=False` 表示没开客户端清理选项；比较缓存状态还要核外部准备。

</details>

最终 192 条请求全部成功，平均 TTFT 为 12.04 s，平均输出吞吐达到 1782.61 tok/s，核心指标汇总如下。

| 指标 | N192 / C48 / rate2 |
| --- | ---: |
| 成功请求 | 192 / 192 |
| 测试时长 | 110.29 s |
| 实际缓存命中率 | 91.3% |
| 平均输出吞吐 | 1782.61 tok/s |
| 平均 TTFT | 12,037.73 ms |
| P95 TTFT | 14,698.48 ms |
| 平均 TPOT | 3.55 ms |
| 平均 E2E | 15,669.95 ms |
| 平均在途并发 / 报告峰值并发 | 27.28 / 39 |

### 输入究竟还有多少新工作

整轮累计输入 24,972,134 Token，其中 22,788,096 Token 命中缓存，且全部落在 Device 端，Host 命中为 0。平摊到 192 条请求上，单条的输入构成如下。

| 平均每请求 | token 数 |
| --- | ---: |
| 输入 | 约 130,063 |
| 缓存命中 | 118,688 |
| 未命中 | 约 11,375 |

每条请求依然带着约 11.4K 的未命中新输入要现场算完。在 128K 这类高缓存场景里，命中率哪怕只从 90% 漂到 95%，未命中工作量就会直接减半，因此实际命中量本身必须当成硬性负载条件来对齐。另外需要注意，相同 seed 重复发请求时，原本独立的问题后缀也可能意外命中前几轮残留缓存，`.pkl` 文件只能还原输入文本，还原不了相同的显存缓存状态，做严格对照时必须把清缓存和预热步骤一起固定。

<a id="token"></a>

### TTFT 占据主要请求时间

把平均端到端时长 15.67 s 拆成前后两段，占比很悬殊。首 Token 之前的 TTFT 占了 12.04 s（77%），而整整 1,024 枚输出 Token 的后续生成只花了约 3.63 s（23%）。

[![平均请求时长分布：首 token 前十二点零四秒，后续生成三点六三秒](../../assets/ascend-950dt-single-node-pd-optimization/latency-budget.svg)](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/ascend-950dt-single-node-pd-optimization/latency-budget.svg)

这张图按均值划出了主次，但还没有把 12.04 s 的 TTFT 内部再切开。往下定位时，需要把 P、D 两端的日志或时间线对齐，拆清这 12 秒里有多少花在排队、多少花在 P 端计算、多少花在 KV 交接与结果返回，同时核对当前分支首 Token 的实际返回时机。

### 到达速率如何影响平均吞吐

这一轮一共输出了 196,608 Token，整轮均值为 1782.61 tok/s，报告里看到的 5191 峰值只来自某个局部短窗口。更值得算的一笔账在客户端供给侧，每秒到达 2 条请求、每条固定输出 1,024 Token，持续发压的理论供给上限本来就只有 `2 × 1024 = 2048 tok/s`。

实测均值大约占了这条供给线的 87%，绝不能把它当成硬件利用率。反过来查并发也能佐证，整轮平均在途只有 27.28、报告峰值 39（峰值本身还受客户端时间桶统计方式影响），自始至终都没有触及 C48 的并发上限。到达速率很可能已经提前框住了这轮测试的吞吐产出，只有把发压速率往上抬、观察队列有没有持续积压，才能摸清这套配置真正还剩多少余量。

## 六、配置选择与后续对照

回到单机 PD、共享前缀这套具体负载上，本轮最终留下的组合是 P 端关掉 HiCache、保住九成左右的设备缓存命中，D 端启用 DSPARK 并配齐 dispatch 容量、通信缓冲和密集图档位。

下一步已经规划好但尚未执行的对照非常明确，保持 `N192` 和 `C48` 不变，把请求到达速率从 2 提到 4，重点对比平均与尾部 TTFT、P/D 两侧队列长度以及状态交接耗时。

评估后续方案时，把完整请求耗时公式 `E2E ≈ TTFT + (输出长度 - 1) × TPOT` 摆在手边会很清醒。以 1,024 输出为例，TTFT 12 s 配合 TPOT 3.55 ms，总时长约 15.63 s；但如果能把 TTFT 压到 7 s，哪怕 TPOT 放宽到 5 ms，整条请求也只要约 12.12 s 就结束了，单 Token 稍慢的那组反而先完成。既然首 Token 之后已经压到了约 3.63 s，接下来与其继续在 D 端抠零点几毫秒的 TPOT，不如先补足到达供给、把 12 秒的 TTFT 彻底拆清楚，再决定该动 P 端、D 端还是调度策略。

延伸阅读可以参考 [SGLang PD 分离](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)、[HiCache 配置](https://docs.sglang.ai/advanced_features/hicache_best_practices.html) 与 [PD 交接源码解析](../sglang/deepseek-v4-pd-disaggregation-source-analysis.md)。

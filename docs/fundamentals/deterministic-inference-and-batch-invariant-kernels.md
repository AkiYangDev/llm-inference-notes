# 大模型推理里的“确定性”与 Batch-Invariant Kernel 入门：温度设 0 为什么输出还会变

调大模型 API 或自建 SGLang / vLLM 服务时，几乎每个人都会撞上同一个让人困惑的现象：明明把 `temperature` 设成了 `0`（贪心解码，每步只选概率最大的词），把完全一样的 Prompt 连发 10 次，前几次一字不差，第 4 次却在写到第几十个字时突然拐进了另一条思路，甚至在代码题或数学题里从答对变成了答错。

碰到这事，大部分工程师脑子里蹦出的第一个解释是：“GPU 上几万个线程并发跑，肯定有 `atomicAdd` 竞态，谁先算完谁先加，所以结果带点随机性。”

这个直觉听着很顺耳，但抓错了真凶。Thinking Machines Lab（Horace He 等人）在 *Defeating Nondeterminism in LLM Inference*（2025）里的排查和实测把这层窗户纸彻底捅破了：**绝大多数主流大模型前向算子在完全相同的输入和 Batch 下是逐比特确定的；真正让 `temperature = 0` 漂移的，是“浮点加法不满足结合律”撞上了“算子缺乏批次不变性（Batch Invariance）”**。

下面从这层误会出发，顺着三个具体算子（RMSNorm、GEMM、Attention）和 SGLang 在 GPU 与昇腾 NPU 上的真实源码，把为什么会变、怎么用 **Batch-Invariant Kernel** 把它锁死、以及这笔吞吐代价到底值不值一次讲清楚。

<details markdown="1">
<summary>源码基线说明</summary>

文中涉及的 SGLang GPU 与昇腾 NPU 确定性推理源码核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14`（主要文件包括 `batch_invariant_ops.py`、`npu_batch_invariant_ops.py`、`flashattention_backend.py`、`flashinfer_backend.py` 与 `model_runner.py`）。

</details>

## 先破除一个流传最广的误会，GPU 并没有在随机竞态

先在单机上做一个五秒钟的小实验：起一个固定 `Batch = 1` 的前向脚本，用 `torch.mm` 算一万次矩阵乘，或者对单条 Prompt 连续跑 100 次 `temperature = 0` 生成。你会发现，只要输入形状和权重不变，**100 次输出的每一个 Logit 比特都严丝合缝地完全相等**。

原因很简单。现代推理引擎里占大头的 RMSNorm、矩阵乘法（GEMM）和 FlashAttention，前向路径基本不会用顺序不可控的无锁 `atomicAdd` 去汇总结果；它们都在固定的块内或固定的归约树上做累加，天然具备**同输入多次运行确定性（Run-to-Run Determinism）**。

那为什么放到线上服务里，同一条 Prompt 偏偏会给出不同答案？

因为线上推理引擎开着 **Continuous Batching（连续批处理）**。从用户视角看，你只发了同一条请求；但从 GPU / NPU 视角看，第一次请求赶上流量低谷，服务器把你和另外 3 个用户拼成了 `Batch = 4`；一分钟后你再发一次，正好赶上高峰，服务器把你和另外 31 个用户拼成了 `Batch = 32`。哪怕在同一条请求的生成过程中，每生成一个新 Token，别的请求不断进来和退出，你所在的当前 Batch 大小每一步都在跳动。

![同输入确定性与线上连续批处理打破批次不变性的对比图](../../assets/deterministic-inference-and-batch-invariant-kernels/01-run-to-run-vs-batch-invariance.svg)

如果一个算子满足**批次不变性（Batch Invariance）**，无论这条请求独自跑 `Batch = 1`，还是混在 `Batch = 32` 的大包里，算出来的那一行输出张量必须**逐比特完全一致**。可现实里为了把 GPU 和 NPU 的算力榨干，几乎所有高性能算子库都会看着当前 Batch 大小动态切换切块和并行策略，一旦策略切了，加法括号的顺序就变了。

## 浮点加法为什么不满足结合律，1 个 ULP 怎么滚成两篇回答

在实数数学里，`(a + b) + c` 和 `a + (b + c)` 永远相等。但在计算机的有限精度浮点数里，这条结合律不成立。只要精度有限，每做一次加法就要把超出的小数尾数四舍五入，先加哪两个数、后加哪两个数，舍入掉的零头完全不同。

在 BF16（7 位尾数）下拿三个普通小数算一笔手算账：`a = 1.0`，`b = 0.003`，`c = 0.003`。前一篇 [浮点数与 UE8M0 入门](floating-point-formats-and-ue8m0-primer.md) 算过，BF16 在 `[1.0, 2.0)` 区间的相邻刻度间距（ULP）是 `2^-7 = 0.0078125`，半个步长是 `0.00390625`：

\[
\begin{aligned}
\text{顺序 A：}\ (1.0 + 0.003) + 0.003 &\rightarrow 1.0 + 0.003 \rightarrow \mathbf{1.0000000}\ (\texttt{0x3F80}) \\
\text{顺序 B：}\ 1.0 + (0.003 + 0.003) &\rightarrow 1.0 + 0.006 \rightarrow \mathbf{1.0078125}\ (\texttt{0x3F81})
\end{aligned}
\]

按顺序 A，第一次加 `0.003` 得到 `1.003`，没过半步长 `1.0039`，直接舍入回 `1.0`；第二次再加 `0.003`，还是舍入回 `1.0`。按顺序 B，两个小数先合并成 `0.006`，再加到 `1.0` 上变成 `1.006`，跨过了半步长，进位成了 `1.0078125`。**同样三个数，仅仅换了一对括号，结果直接差出 1 个 ULP**。

你可能会觉得：“0.0078 这么小的误差，放到整个模型里能有多大事？”

如果只跑一层，确实几乎看不出区别。可大模型是 **60 到 80 层串行叠上去的**，每层里还有 Attention、RMSNorm、MLP 和残差相加，微小差异会顺着层数往下传；更要命的是最后一步的 **自回归 `argmax`** 是一个没有缓冲区的阶跃函数。生成前 13 个字时，第一名候选词的分值可能大幅领先第二名，那点漂移掀不起风浪；可只要到第 14 个字，第一名 `"因为"` 和第二名 `"由于"` 势均力敌（比如只差 `0.002`），一次跨 Batch 的归约顺序切换就足以让两人名次互换。一旦第 14 个字选了 `"由于"` 并写进 KV Cache，后面几百个字全以这个不同的上文为条件继续生成，两份回答就此彻底分道扬镳。

![BF16 浮点非结合律手算与自回归分叉放大过程图](../../assets/deterministic-inference-and-batch-invariant-kernels/02-float-non-associativity-butterfly.svg)

## 换个 Batch 大小，底层算子究竟偷偷改了什么

大模型前向计算里绝大多数算力集中在三类归约（Reduction）算子上：**RMSNorm**、**矩阵乘法（GEMM）** 和 **Attention**。逐元素算子（如 ReLU、SiLU、残差相加）只看单个元素自己，不涉及跨元素累加，天然就是批次不变的；真正出问题的，永远是**需要把一长串数字加成一个结果的归约维度**。

### RMSNorm 为什么会在小 Batch 触发 Split-Reduction

RMSNorm 要对每个 Token 的隐藏维度（比如 `D = 7,168`）算平方和，再开方归一化。它的归约维度是单行内部的 `D`，不同 Token（不同行）之间本来井水不犯河水。

正常大 Batch 下（比如 `M = 256`），每个 GPU Block / SM 分到一整行，自己在片上按固定顺序把 `7,168` 个数的平方加完。这种 **1 行 = 1 Block** 的数据并行写法天然满足批次不变性：不管批里有多少行，你这一行永远由 1 个核心按同一棵加法树算完。

问题出在 **Batch 很小**的时候。假设 H100 上有 132 个 SM，当前 Decode 只有 `M = 4` 个请求，如果还按“1 行 = 1 Block”派活，128 个 SM 全在旁边干坐着。为了抢回利用率，高性能算子库会自动切到 **Split-Reduction** 模式，把同一行的 `7,168` 维硬拆成 4 段分给 4 个 SM 各自算局部平方和，最后再做二次归约。只要 `M` 跨过这个切换阈值，同一行的加法括号就变了。

**Batch-Invariant 解法**很干脆：无论 `M` 多小，RMSNorm 都死锁“1 行 = 1 Block”和固定的块内归约顺序，绝不在 `D` 维度上随 `M` 动刀。即便在 `M = 1` 时浪费了其余 SM，RMSNorm 本身在整步耗时里占比极小，这笔开销几乎无感。顺带一提，在昇腾 NPU 上还有一个真实的库约束：SGLang 的 [`npu_add_rms_norm_batch_invariant`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L59-L72) 明确注释了 `AclnnAddRmsNorm` 融合算子无法保证批次不变，因此在确定性模式下显式把它拆回两步：先算 `x + residual`，再调 `npu_rms_norm`。

### GEMM 换 Tile 大小与 Split-K 怎么打乱 K 维累加

矩阵乘法 `[M, K] × [K, N]` 的归约维度是内积维 `K`。常规状态下，输出矩阵 `(M, N)` 被切成一片片 `BLOCK_M × BLOCK_N` 的小块分给不同 SM，每个 SM 在内部按 `BLOCK_K` 的步长从 `0` 一路累加到 `K`。

默认情况下，cuBLAS 和 Triton Autotune 会从两处打破批次不变性：

1. **按 `M` 切换分块配置**。Prefill 时 `M = 256`，cuBLAS 选大块配 `BLOCK_K = 64`；Decode 时 `M = 1`，为了贴合细长矩阵，cuBLAS 换了另一套内核，可能改成 `BLOCK_K = 32` 或改变 Tensor Core MMA 的累加编排。`BLOCK_K` 一换，沿 `K` 维的局部和分组就变了。
2. **小 `M` 开启 Split-K 或 Stream-K**。当 `M = 1` 且 `N` 不够宽时，输出块数量填不满 132 个 SM，库就会把归约维 `K` 切成好几段交给多个 SM 并行算，最后再把几段部分和加起来。大 `M` 时不切 `K`，小 `M` 时切 `K`，两边算同一条 Token 的线性投影结果立刻出现 ULP 差异。

**Batch-Invariant 解法**在 SGLang 的 [`_matmul_persistent_configs`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py#L170-L210) 里写得清清楚楚：无论 `M` 是 `1` 还是 `4,096`，BF16 矩阵乘统一锁定同一套 Persistent Triton 内核配置（`BLOCK_SIZE_M = 128`，`BLOCK_SIZE_N = 128`，`BLOCK_SIZE_K = 64`，不启用动态 Split-K），让每个输出元素沿 `K` 维度走完全一样的 `64` 步长累加顺序。如果某些超大 `K` 场景实在需要分段并行提速，也只能采用固定段长的分段归约（源码里的 `_segmented_matmul_kernel`），保证每一段 `K` 的切分边界只跟 `K` 有关、绝对不跟 `M` 挂钩。

![RMSNorm 与 GEMM 随 Batch 变归约顺序及 Batch-Invariant 固定解法图](../../assets/deterministic-inference-and-batch-invariant-kernels/03-rmsnorm-and-gemm-batch-invariance.svg)

## Attention 里为什么必须固定块长，不能固定段数

把 RMSNorm 和 GEMM 都锁死之后，最难啃的骨头是 **Attention**。它的归约维度不是模型静态隐藏维，而是随请求动态增长的 **KV 序列长度 `L_kv`**，而且里面跑的还是带 `max` 重缩放的 **Online Softmax**（非线性归约，对切分边界比普通加法还敏感）。

在现代推理引擎里，Attention 会从两个完全不同的入口打破批次不变性。

第一个入口是 **Chunked Prefill 和前缀缓存交界**。假设一条请求已经有 `1,000` 个 Token 躺在 KV Cache 里，这一步新来 `256` 个 Token。如果 Attention 内核把“历史 KV Cache 里的 1,000 个”和“当前新算的 256 个”分成两趟独立循环去扫，且没有对齐页面块边界，它的 Online Softmax 切分位置就会和“一次性从头 Prefill 1,256 个 Token”对不上。解决办法是在进入 Attention 之前，**先把当前块的新 K/V 统一写进 KV Cache 页表**，然后只从统一页表里按固定页大小做 Attention，消除历史块与新块的边界差异。

第二个入口更隐蔽，藏在 **FlashDecoding（Split-KV）** 里。Decode 阶段每个请求只有 1 个 Query，如果此时 `Batch = 1` 而上下文长达 `L_kv = 1,000`，为了填满 GPU 的 SM，FlashDecoding 会把 `1,000` 个 KV Token 切分成多段并行算，最后把每段的局部输出和 LogSumExp（LSE）合并。

常规实现用的是**动态段数（Dynamic Split-Count）**：

- `Batch = 1` 时，SM 很空，运行时决定切 `4` 段（`num_splits = 4`），每段 `250` 个 Token：`[0..249]`、`[250..499]`、`[500..749]`、`[750..999]`。
- `Batch = 16` 时，SM 已经够忙，运行时干脆不切（`num_splits = 1`），一口气扫完 `[0..999]`。

一边是 4 段各自做 Online Softmax 再汇总，一边是单段从头滚到尾，两边的归约树风马牛不相及，Logits 立刻漂移。

Horace He 给出的解法非常漂亮：**把“固定/动态段数”改成“固定块长（Fixed Split-Size）”**。比如约定无论 Batch 是 1 还是 64，只要启用 Split-KV，就永远按 **每段 256 个 Token** 去切。对 `L_kv = 1,000` 这条请求，`Batch = 1` 切出来是 `[0..255]`、`[256..511]`、`[512..767]`、`[768..999]` 四段；`Batch = 16` 切出来**一模一样**还是这四段。段数只取决于这条请求自己的长度 `L_kv`，和同批次里其他请求的多少彻底解耦，归约树自然逐比特相等。如果追求最简单实现，也可以像 SGLang 默认 FlashAttention 路径那样，在确定性模式下直接把 `num_splits` 钉死为 `1`。

![Attention 动态段数破坏不变性与固定块长 256 保不变性对比图](../../assets/deterministic-inference-and-batch-invariant-kernels/04-attention-fixed-split-count-vs-size.svg)

## SGLang 怎么在 GPU 和昇腾 NPU 上落地 Batch-Invariant 推理

理论听着绕，放到真实引擎里其实脉络非常利落。在 `sgl-project/sglang@0386fe33` 中，只要启动服务时加上 `--enable-deterministic-inference`，[`ModelRunner.maybe_enable_batch_invariant_mode()`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/model_executor/model_runner.py#L961-L965) 会在模型加载后立刻触发 [`enable_batch_invariant_mode()`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py#L1379-L1436)，利用 PyTorch 的 `torch.library.Library("aten", "IMPL")` 分发拦截机制，把底层算子无缝切换成批次不变实现，同时按硬件自动分流：

在 **GPU 侧（NVIDIA / AMD）**，代码会拦截 `aten::mm`、`aten::mm.out`、`aten::addmm`、`aten::bmm`、`aten::_log_softmax`、`aten::mean.dim` 与 `aten::rms_norm`，全部路由到 `batch_invariant_ops.py` 里的固定配置 Triton Persistent GEMM 与单行归约核。Attention 后端同步响应：[`flashattention_backend.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/attention/flashattention_backend.py#L97-L104) 与第 380–384 行会打开 FA4 的 `set_batch_invariant(True)` 并将默认 FA 的 `num_splits` 钉死为 `1`；[`flashinfer_backend.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/attention/flashinfer_backend.py#L482-L486) 则强制 Decode 走 Tensor Core 并读取固定的 `prefill_split_tile_size` / `decode_split_tile_size`，对应前面的固定块长思路。

在 **昇腾 NPU 侧**，分发会转交 [`npu_batch_invariant_ops.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L1-L114)，调用 `sgl_kernel_npu.operators.batch_invariant` 里的不变版 `mm`、`matmul`、`log_softmax` 与 `reduce_mean`，把 `npu_fused_infer_attention_score` 换成批次不变版 FIA（并注册 `NativeFIAGraphHandler` 保证能录进 ACL Graph 静态图），再把不保不变性的 `AclnnAddRmsNorm` 拆回加残差与 `npu_rms_norm` 两步。

![SGLang GPU 与昇腾 NPU 确定性推理拦截架构与整机漂移源图](../../assets/deterministic-inference-and-batch-invariant-kernels/05-sglang-deterministic-stack-gpu-npu.svg)

## 算子锁死了还不够，整机里另外三处会破坏确定性的地方

不少团队把 GEMM、RMSNorm 和 Attention 换完后，一跑多卡 MoE 或开着 `temperature = 0.7` 一测，发现结果怎么还是飘。通常是因为漏掉了这三处同样依赖 Batch 大小的系统环节：

1. **MoE 路由与 GroupedMatmul**。在 MoE 模型里，每个专家单步收到的 Token 数 `M_e` 直接取决于当前批里有多少请求正好路由到它。如果某个专家在 `Batch = 4` 时 `M_e = 2`，在 `Batch = 32` 时 `M_e = 18`，GroupedMatmul 也会按 `M_e` 切换分块或 Split-K，甚至在按槽位收集 Token 时改变顺序。想在 MoE 上保持确定性，GroupedMatmul 同样必须锁死 `BLOCK_K` 与归约方式，并且不能让专家间的 Token 聚合依赖非确定性原子写。
2. **多卡集合通信（AllReduce）**。NCCL 和 HCCL 底层自带协议选择器：当通信包体积 `Batch × Hidden × 2B` 很小时走低延迟的 Tree 算法，包变大后自动切到高带宽的 Ring 算法。Tree 的加法顺序是 `(R0 + R1) + (R2 + R3)`，Ring 则是沿着环一路累加，两种算法在浮点加法上不相等。开启多卡确定性时，必须固定集合通信算法与归约顺序，不能让通信库按消息字节数临场切换。
3. **非零温度采样（`temperature > 0`）的随机数生成器**。即便前面的 Logits 已经逐比特一致，如果采样阶段所有请求共用同一个批次级 CUDA RNG 状态，同一条请求排在 Batch 第 0 位和排在第 7 位抽到的随机数偏移量完全不同，结果照样变。彻底的解法是弃用有状态的全局 RNG，改用**无状态计数器型伪随机数（Stateless PRNG）**：只根据 `(request_seed, step_index)` 或请求唯一标识做确定性哈希（比如 Philox 或双级无状态哈希），每条请求在每一步永远拿到只属于自己的那个随机数，完全不受同批次其他请求影响（站内分析 DeepInfer 950DT 算子库时，它的 [无状态批不变采样](../performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis.md) 走的就是这条路）。

## 丢掉 20% 到 50% 吞吐值不值，什么时候该打开确定性模式

既然 Batch-Invariant Kernel 能彻底消灭漂移，为什么 SGLang 和 vLLM 不把它设成默认开启？

账非常现实。禁用小 `M` 的 Split-K、禁用动态 FlashDecoding 段数、放弃 cuBLAS 按形状精调的数十套汇编内核而统一走一套固定 Triton Tile，**通常会吃掉约 20% 到 50% 的吞吐**（具体幅度取决于模型大小、上下文长度和 Batch 分布；越是长上下文小 Batch 解码，锁死 Split-KV 带来的折扣越大）。

对普通在线聊天业务来说，用户根本不在意第 14 个字写成 `"因为"` 还是 `"由于"`，白白多付三成显卡账单划不来。但在下面三个硬场景里，这笔开销不仅值，甚至能救命：

1. **真正意义上的 On-Policy 强化学习（GRPO / PPO）**。在大模型 RL 后训练里，Rollout 侧用推理引擎以小 Batch Decode 生成回答并记录 `log P_rollout`，Trainer 侧再拿整条轨迹以大 Batch Prefill 重算 `log P_train` 并计算重要性比率。如果推理侧和训练侧缺乏批次不变性，哪怕权重一模一样，两边算出的概率也不一致（`KL > 0`），名义上的“同策略（On-Policy）”其实悄悄退化成了带偏置的“异策略（Off-Policy）”，严重时会直接把 RL 训练带崩。打开 Batch-Invariant 后，Rollout 和 Trainer 对齐到 **`KL = 0.0000`**，训练曲线稳得多。
2. **推理引擎 CI 的 Prefill-vs-Decode KL 回归验收**。想让同一段文本在 Prefill 和 Decode 两条截然不同的代码路径上算出的 Logprob 严格相等（`KL = 0`），同时依赖两个独立条件：一是所有算子满足批次不变性，二是两条路径在逻辑上算的是同一个函数（比如 RadixCache 恢复的前缀、SWA 滑窗、Mamba 状态完全正确）。未开批次不变时，浮点漂移噪声往往比缓存轻度错乱的信号还大，会把真 Bug 盖得严严实实；把算子锁死后，**只要 `KL` 一冒头大于 `0`，就能 100% 断定是前缀缓存或状态管理写出了逻辑 Bug**，排障效率直接拉满。
3. **高合规审计与疑难幻觉样本复现**。在金融、医疗审计，或者线上偶发“模型胡言乱语”却怎么也复现不出来时，开启确定性推理能让你把任意高并发下截获的故障请求，拉回单卡一字不差地重放出来。

![On-Policy RL 与 CI 排障对 KL 归零的需求及吞吐权衡决策图](../../assets/deterministic-inference-and-batch-invariant-kernels/06-on-policy-rl-and-perf-tradeoff.svg)

把这两条经验放在一起看，选型边界就很清楚了：**平时高并发在线生产服务默认关闭确定性，吃满 Split-K、动态 FlashDecoding 和 cuBLAS 最优内核；做 RL Rollout、跑 CI 的 Prefill-vs-Decode KL 回归、或者线上抓疑难精度 Bug 时，果断打开 `--enable-deterministic-inference`**，把算术噪声清零，只盯真正的问题。

## 延伸阅读

顺着这篇底层原理，可以继续看站内几篇把采样、浮点、实测定位和真实引擎核连成一条线的文章：

- 补齐底层浮点精度与 ULP 直觉：[FP16、BF16、FP8、MXFP4 与 UE8M0 缩放因子入门：浮点数里的每 1 个 bit 怎么决定精度与速度](floating-point-formats-and-ue8m0-primer.md)。
- 回到采样流水线全貌与结构化输出：[大模型采样与解码入门：从 Logits、Temperature、Top-K/P 到 Greedy 漂移与结构化输出](llm-sampling-and-structured-output-primer.md)。
- 看真实线上换 Batch 触发数值漂移与 GSM8K 排障复盘：[换 Batch，为什么答案会变](../performance/same-prompt-different-batch-numerics.md)、[GSM8K 精度排查：从 200 题失败到全量与逐题对照](../sglang/gsm8k-accuracy-debugging-from-200-to-full-evaluation.md) 和 [大模型精度评测与“变傻”排障入门](llm-accuracy-eval-and-debugging-primer.md)。
- 深入了解 GEMM Split-K / Stream-K、FlashDecoding 与昇腾 950DT 无状态批不变采样实现：[矩阵乘法 GEMM 完全入门](gemm-mnk-ai-inference-primer.md)、[FlashAttention 与长上下文瓶颈](what-is-flashattention-and-long-context.md) 以及 [DeepInfer 在 Ascend 950DT 上的 33 个 TileLang 算子模块](../performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)。

# DeepSeek-V4 MTP：NextN 怎样逐步生成候选

看 SGLang 的 EAGLE 源码时，有一个很容易数错的细节：配置 `topk=1`、让草稿模型一轮吐出 3 个候选，`draft_forward()` 里的循环却只调用了 2 次 NextN forward。少掉的那一次并没有凭空消失，它其实已经落在上一轮末尾的 Draft Extend 里，提前产出了第一枚候选，本轮 rollout 只需要顺着它继续往后推第二、第三枚。

NextN 的核心思路是用一层很轻的 Draft 模型连续往后猜，再交给完整的 Target 模型一次性并行验证整个窗口。下面沿着这三枚候选的交接顺序往下追，看边界 Token、Target 多路 hidden 和 NextN 递推特征怎样一步步接进下一次前向（至于一次算完候选块的 DSpark，Draft 成本要按另一条执行路径核算）。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37`，核对日期为 2026-09-20。主线为 DeepSeek-V4 bundled MTP / NextN，由 EAGLE-family worker 驱动；固定 V4 EAGLE 配置限定 `topk=1`，通用多分支另见 Draft Tree 专题。

</details>

## 一、MTP、NextN 与 EAGLE 的职责

MTP、NextN 和 EAGLE 常常并排出现在同一份启动配置里，但它们描述的其实是三个不同层次的东西：MTP 是模型训练和权重层面具备的未来预测能力，NextN 是 SGLang 装载这组权重的 Draft 模型结构，EAGLE 则是调度 Draft Extend、多步 rollout、Target Verify 和状态推进的运行时算法。

| 名字 | 在本文中的层次 | 当前 DeepSeek-V4 路径里的含义 |
| --- | --- | --- |
| MTP | checkpoint / model capability | DeepSeek-V4 checkpoint 中携带的未来 Token 预测权重，源码可见 `mtp.*` 权重命名 |
| NextN | SGLang draft architecture | SGLang 把这组权重装进 `DeepseekV4ForCausalLMNextN`，当前只物化 1 个 NextN decoder layer |
| EAGLE | speculative runtime algorithm | SGLang 用 `EAGLEWorkerV2 / EagleDraftWorker` 驱动 Draft Extend、多步 Draft、Target Verify 与状态推进 |

三者在运行时串成的调用层次非常清晰。

~~~text
DeepSeek-V4 MTP weights
        ↓
DeepseekV4ForCausalLMNextN
        ↓
EAGLE runtime
        ↓
Draft candidate chain
        ↓
Target Verify
~~~

<a id="cli-nextn-eagle"></a>

### NEXTN 参数别名与 EAGLE 运行算法

在常规参数解析的 [`_resolve_speculative_algorithm_alias()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/arg_groups/speculative_hook.py#L74-L111) 中，代码会把 `NEXTN` 直接归一到 `EAGLE`（下文摘录代码均省略上下文，仅展示分支和数据关系）。

~~~python
if speculative_algorithm == "NEXTN"         or speculative_algorithm == "EAGLE":
    ...
    return "EAGLE"
~~~

所以命令行传了 `--speculative-algorithm NEXTN`，运行日志里看到的却是 `SpeculativeAlgorithm.EAGLE`，这只是别名归一，Draft 权重并没有被换掉。不过这套别名有适用范围，像 Gemma4 assistant draft 还会继续解析到 `FROZEN_KV_MTP`，不能把 NEXTN 和 EAGLE 当成全局无条件同义词。

<a id="deepseek-v4-draft-architecture-nextn"></a>

### ModelConfig 选择 NextN Draft architecture

同一个 DeepSeek-V4 checkpoint 里可能打包了不同的投机 head，最终加载哪一套 Draft 类，由 [`model_config.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/configs/model_config.py#L878-L888) 根据运行算法决定：DSpark 选用 `DeepseekV4ForCausalLMDSpark`，而 EAGLE / NextN 会固定指向下面这个类和单层预测配置。

~~~python
self.hf_config.architectures[0] = "DeepseekV4ForCausalLMNextN"
self.hf_config.num_nextn_predict_layers = 1
~~~

加载权重时，[`DeepseekV4ForCausalLM.load_weights()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L5363-L5377) 把 `mtp.*` 映射到 NextN 并直接断言层数等于 1。

~~~python
assert num_nextn_layers == 1, "Only 1 nextn layer is supported"
~~~

只有 1 个 NextN decoder layer 并不限制候选深度。运行期靠反复调用这一层来递推，每步吃进上一步的 Token 和特征，由步数控制猜多远，无需为每一步额外加载一层权重。

## 二、NextN 怎样组合 Token 与 Target hidden

Draft 模型的具体实现位于 [`deepseek_v4_nextn.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4_nextn.py)，核心类是 `DeepseekV4ModelNextN` 和 `DeepseekV4ForCausalLMNextN`。

NextN 每次前向都同时吃进两路信号，一路是当前候选 Token 的 Embedding，另一路是前一步保留下来的多路隐藏特征 `spec_info.hidden_states`。刚做 Draft Extend 时，这份隐藏特征来自 Target 模型；进入多步 rollout 之后，就换成 NextN 自己上一步算出的隐藏状态继续递推，Target 不用陪着逐候选重跑。

Token 一侧先查表再经归一化与 `e_proj` 投影。

~~~python
hidden_states = self.embed_tokens(input_ids)

e_proj_hidden_states, _ = self.e_proj(
    self.enorm(hidden_states)
)
~~~

特征一侧把多路 `spec_info.hidden_states` 暂展平后做 `hnorm` 与 `h_proj`，再与 Token 特征广播相加完成融合。

~~~python
hc_flat = forward_batch.spec_info.hidden_states.view(
    n_tokens * self.hc_mult,
    d,
)

h_proj_out, _ = self.h_proj(
    self.hnorm(hc_flat)
)
~~~

~~~python
hidden_states = (
    e_proj_hidden_states[:, None, :]
    + h_proj_hidden_states
)
~~~

从 Draft Extend 起步画出整条数据流如下。

~~~mermaid
flowchart TD
    T[Current candidate token]
    H[Target confirmed hidden]

    T --> E[Embedding]
    E --> EP[e_proj]

    H --> HP[h_proj]

    EP --> F[Feature fusion]
    HP --> F

    F --> D[1-layer DeepSeek-V4 NextN decoder]
    D --> HC[hc_head + norm]
    HC --> LM[LM Head]
    LM --> L[Next candidate logits]
~~~

要注意图中标出的 `Target confirmed hidden` 只代表 Extend 起点；进到 `draft_forward()` 后，每跑完一步都会用本步的 `logits_output.hidden_states` 刷新 `spec_info`，后面的候选依赖的是 Draft 自己的递推特征。

### Target 到 Draft 的多路 Hidden Feature

DeepSeek-V4 的 Target 模型带有多路 mHC（Multi-Hyper-Connection）状态，传给 Draft 时不能把多路信息先压扁丢掉。在 [`DeepseekV4Model.forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L4808-L4839) 跑完最后一层后，代码把原形状 `[T, hc_mult, H]` 沿多路维展平保存为 `pre_hc_head = hidden_states.flatten(1)`，形状变为 `[T, hc_mult × H]`。

接着在 [`LogitsProcessor._get_hidden_states_to_store()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/logits_processor.py#L785-L836) 里，只要存在 `hidden_states_to_store_before_norm`（即 `pre_hc_head`），就优先存下这份归一化前的多路特征。

~~~python
if hidden_states_to_store_before_norm is not None:
    hidden_states_to_store = hidden_states_to_store_before_norm
~~~

因此交到 Draft 手里的特征张量宽度是 `hc_mult × hidden_size`，完整形状为 `[selected_token_rows, hc_mult × hidden_size]`，排查显存或形状时别漏算多路倍率。NextN 收到后再通过 `spec_info.hidden_states.view(n_tokens * hc_mult, hidden_size)` 暂排成二维做归一化和 `h_proj`，随后恢复多路维度；Token Embedding 经 `e_proj` 得到 `[n_tokens, hidden_size]` 后扩为 `[n_tokens, 1, hidden_size]` 广播加到各路上，多路特征全程没有被提前平均。

用一组缩小维度（`n_tokens = 2`、`hidden_size = 8`、`hc_mult = M`）对照两路张量的融合关系如下（实际投影前会暂排为 `[2×M, 8]`；NextN 输出同样保留 `pre_hc_head` 供下一步捕获，而 LM Head 消费的是聚合归一化后的表示）。

~~~text
Target captured hidden
[2, M*8]

        ↓ view

[2, M, 8]


Token embedding
[2, 8]

        ↓ e_proj + unsqueeze

[2, 1, 8]


广播相加

[2, M, 8]
~~~

## 三、Draft Extend 产生第一枚候选

每一轮投机周期都起于 Target Prefill 或上一轮 Target Verify 刚确认的那一枚输出，EAGLE 管它叫 `bonus_tokens`。按照 [`EagleDraftInput`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_info.py#L143-L180) 里的定义，它就是每条接受链末端的 `"+1" target prediction`。此时它的整数 ID 已经确认，但它自己的 Target KV 还要等下一轮作为输入进入 Verify 才会算出来。`bonus` 踩在已确认历史的边界上，`candidate1` 则是紧跟其后的第一枚提议，后面算候选数和验证窗口时必须把这个边界位置单独留出来。

### Target 状态先进入 Draft Extend

Prefill 之后由 `_draft_extend_for_prefill()` 初始化 Draft 状态，稳态 Verify 之后则由 [`EagleDraftWorker._draft_extend_for_decode()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L1127-L1276) 接续。这里聚焦后者。

Draft Extend 从 `batch_result.logits_output.hidden_states` 拿到刚才 Target Verify 捕获的多路 mHC hidden。这里要盯紧“输出 Token 与产生它的输入 hidden 相差一位”的对齐关系：如果 Verify 输入是 `R、A、C`、逐行预测出 `A、C、X`，那么输入特征和输出 Token 的配对是 `(h(R), A)`、`(h(A), C)`、`(h(C), X)`，最后正是拿 `X` 的 Embedding 搭配 `h(C)` 作为继续往下猜的起点。由于实际 buffer 尾部可能混着未接受行，Worker 按每请求的 block 起点加上 `accept_lens - 1` 算出 `select_index`，精准挑出最后有效位置。

接着 `_draft_extend_for_decode()` 调用一次 NextN 前向，把算出的 `ret_topk_p`、`ret_topk_index` 和 `ret_hidden_states` 写进下一轮的 `next_draft_input`。

~~~python
draft_logits_output = self.draft_runner.forward(
    forward_batch
).logits_output
~~~

~~~python
next_draft_input.topk_p = ret_topk_p
next_draft_input.topk_index = ret_topk_index
next_draft_input.hidden_states = ret_hidden_states
~~~

此时 `topk_index` 里已经装好了 `candidate1`，`ret_hidden_states` 则是同一次 NextN 产出的 rollout 种子特征。整段接力顺序如下。

~~~mermaid
flowchart TD
    T[Target Verify]
    T --> B[Target bonus / confirmed token]
    T --> H[Target mHC hidden]

    B --> E[Draft Extend]
    H --> E

    E --> C1[Draft candidate 1]
    E --> DH[Draft hidden seed]

    C1 --> F[draft_forward]
    DH --> F
~~~

<a id="verify-window-bonus"></a>

### Target Verify 窗口包含旧 bonus

等到后面组装 Target Verify 批次时，[`build_tree_kernel_efficient()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py) 会把这枚旧 bonus 拼到候选序列最前面。

~~~python
draft_tokens = torch.cat(
    (bonus_tokens.unsqueeze(1), draft_tokens),
    dim=1,
)
~~~

在拼出来的窗口 `[X, d1, d2, d3]` 里，Target 必须先算 `X` 的 KV，再沿因果链依次检验 `d1、d2、d3`，所以 `X` 实实在在占掉一行，而真正提出的新候选仍是三枚。

## 四、算清候选数与 NextN Forward 次数

下面按 Eager 控制流把各种次数一次性对齐（Graph replay 会改变提交组织，统计 replay 次数与 Python forward 次数时需分开记账）。

设配置为 `speculative_num_steps = 3`、`speculative_eagle_topk = 1`。在固定 `topk=1` 下，如果窗口宽度没配齐，[`_handle_eagle_family()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/arg_groups/speculative_hook.py#L1067-L1078) 会发告警并自动对齐为 `speculative_num_draft_tokens = speculative_num_steps + 1`，也就是 `num_steps = 3` 对应 `num_draft_tokens = 4`（1 位旧 bonus 加 3 位 Draft 候选）。

<a id="draft_forward-3-draft-candidate"></a>

### draft_forward 复用 Extend 的首候选

进入 [`EagleDraftWorker.draft_forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L778-L951) 时，Extend 已经把 `candidate1` 填进了 `topk_index`。`for i in range(self.speculative_num_steps)` 这层循环每次先把当前候选存进列表，再判断是否已经到最后一步。

~~~text
Draft Extend：产生 candidate1 和 hidden seed
i=0：保存 candidate1 → NextN forward #1 → candidate2
i=1：保存 candidate2 → NextN forward #2 → candidate3
i=2：保存 candidate3 → 命中最后一步，break
~~~

因为 `i == self.speculative_num_steps - 1` 时直接 `break`，整个 `draft_forward()` 吐出了 3 枚候选，内部却只调用了 2 次 `draft_runner.forward()`。如果从上一轮 Target 刚确认状态的时刻算总账，加上产生 `candidate1` 的那 1 次 Draft Extend，一共正好是 3 次 NextN forward。不过要注意，Extend 往往处理的是多行接受窗口，而单步 rollout 只吃当前候选，两类 forward 的单次开销并不相同；模型调用次数也不能直接换算成底层算子数或设备耗时。

<a id="target-verify-4-token"></a>

### Target Verify 的四行输入

3 枚候选前面拼上旧 bonus，形成 4 行 Verify 窗口 `[bonus, draft1, draft2, draft3]`，即 `speculative_num_draft_tokens = 4`。把容易混用的五种计数放在一张表里核对如下。

| 概念 | `num_steps=3, topk=1` | 含义 |
| --- | ---: | --- |
| Target bonus token | 1 | 上一轮 Target 已确认的边界 Token |
| Draft candidates | 3 | NextN 提出的未来候选 |
| `draft_forward()` 内 NextN forward | 2 | candidate1 已由 Draft Extend 提前产生 |
| 从上一轮 Target 状态算起的 NextN forward 总数 | 3 | 1 次 Draft Extend + 2 次 Draft Decode |
| Target Verify window | 4 | `[bonus, d1, d2, d3]` |

可见 `num_draft_tokens` 里是包含 bonus 的。3 枚候选全部命中时，这一轮最多输出 3 枚 Draft 加 1 枚新 bonus；第一枚就分歧时，也至少会产出 1 枚 Target Token。配置窗口框定的只是验证上限，实际推进多远取决于接受结果。

## 五、NextN 的 SWA 缓存

Target 模型的不同层会按配置混用 `SWA`、`C4` 和 `C128` 三类缓存，但 NextN 这单层 Draft 模型刻意做了简化。在 [`deepseek_v4_nextn.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4_nextn.py) 里，代码把 `COMPRESS_RATIO_NEXTN_LAYER` 固定为 0 并显式传给 Decoder Layer。

~~~python
COMPRESS_RATIO_NEXTN_LAYER = 0

DeepseekV4DecoderLayer(
    ...,
    is_nextn=True,
    compress_ratio_override=0,
)
~~~

`compress_ratio = 0` 表示该层纯走滑窗（SWA），不增加 C4 / C128 压缩缓存，同时继续 rollout 所需的 Attention 和 SWA KV 保持完整。

<a id="memory-pool-ratio-0-compressed-pool-swa-pool"></a>

### Memory Pool 保留 SWA storage

在 [`DeepSeekV4TokenToKVPool._init_compressed_layer_mapping()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1637-L1656) 中，缓存池总是会建立该 stage 的 SWA storage，只有实际存在 ratio 4 或 128 的层才会创建 compressed pool。所以 ratio 0 查压缩池时看到 `compress_kv_pool=None` 完全正常，SWA pool 依然在背后正常工作。

<a id="ascend-backend-ratio-0-_forward_swa"></a>

### Ascend ratio 0 进入 _forward_swa

落到 Ascend 后端 [`DeepseekV4AscendAttnBackend.forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2047-L2116)，`compress_ratio == 0` 直接命中 `_forward_swa()`，通过 `ori_kv = pool.get_swa_buffer(layer.layer_id)` 读写本层滑窗。

~~~python
if compress_ratio == 0:
    return self._forward_swa(
        q, layer, forward_batch, attn_sink
    )
~~~

与此同时，Draft backend 在初始化时会主动清空 Target 的压缩比例表，避免 Draft metadata 误沿用 Target 的压缩层配置。

~~~python
if model_runner.is_draft_worker:
    self._dsv4_compress_ratios = type(
        hf.compress_ratios
    )()
~~~

### NextN 缓存配置的适用范围

这套 SWA-only 安排仅限于当前的 NextN 层，Target 模型仍按原有层表访问 `SWA / C4 / C128`。分析端到端访存成本时，要把 Draft 侧的纯 SWA 开销与 Target Verify 的混合缓存开销分开核算。

## 六、Ascend 上的模型、Worker 与 Backend

在 Ascend 910C 上把这套链路真正跑起来，可以参考固定版本 [DeepSeek-V4-Flash Ascend Tutorial](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx) 中的投机参数节选（权重示例为 `DeepSeek-V4-Flash-w8a8-mtp`，实际启动还需补齐模型路径等基础参数）。

~~~bash
--device npu
--attention-backend dsv4
--speculative-algorithm EAGLE
--speculative-num-steps 2
--speculative-eagle-topk 1
--speculative-num-draft-tokens 3
~~~

这组参数走的是 `MTP checkpoint → EAGLE algorithm → DeepseekV4ForCausalLMNextN`，哪怕权重目录里同时带了其他投机 head，也不会顺带触发 DSpark。

往下拆开，三个软件层各管一段。在 Draft Model 层，EAGLE 模式实例化一个 `DeepseekV4ForCausalLMNextN` 及其单层 `DeepseekV4DecoderLayer`，ModelSlim 把权重前缀对到 `mtp.0` 完成加载。在 Draft Decode Attention 层，当 `attention backend = dsv4` 且 `device = npu` 时，[`DraftBackendFactory._create_dsv4_decode_backend()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/draft_utils.py#L426-L453) 返回 [`DeepseekV4AscendMultiStepDraftBackend`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2354-L2512)，为每个 rollout step 分别维护 Attention backend、KV locations 和 metadata 视图，同时共享同一个 NextN decoder layer。至于 Draft Extend Attention 层，[`DraftBackendFactory._create_dsv4_prefill_backend()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/draft_utils.py#L574-L601) 直接查询 [`attention_registry.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/attention/attention_registry.py#L166-L192) 中的 `ATTENTION_BACKENDS["dsv4"](draft_model_runner)`，落到单步的 `DeepseekV4AscendAttnBackend`。

各层组件之间的组装关系如下（如果开启 NPU Graph，还会经由专门的 Draft / Draft-Extend runner 捕获和回放这几个阶段）。

~~~mermaid
flowchart TD
    CKPT[DeepSeek-V4 MTP checkpoint]

    CKPT --> N[DeepseekV4ForCausalLMNextN]
    N --> E[EAGLEWorkerV2 / EagleDraftWorker]

    E --> X[Draft Extend]
    X --> DB1[DeepseekV4AscendAttnBackend]

    E --> M[Multi-step Draft Decode]
    M --> DB2[DeepseekV4AscendMultiStepDraftBackend]
    DB2 --> S0[Step 0: DeepseekV4AscendAttnBackend]
    DB2 --> S1[Step 1: DeepseekV4AscendAttnBackend]

    E --> V[Full Target Verify]
~~~

读日志时把三层职责分开看就不容易乱：NextN 是计算模型，Worker 统筹 Extend 和多步 rollout，Backend 负责准备 Attention metadata 与缓存读写。

## 七、少跑 Target 的收益与 Draft 成本

评估这套 MTP / NextN 到底划不划算，必须把省下来的 Target 轮次和串行执行的 NextN 成本放到同一张账本里。假设同一批次和硬件资源下本轮实际推进 `A` 枚输出，普通路径大致花费 `A × C_target`；投机周期则要支付下面四项全部成本，而有效产出只认最终被接受提交的那部分。

| 一轮中的工作 | 作用 |
| --- | --- |
| Draft Extend | 消费已确认状态，准备首个候选与后续 Draft 输入 |
| NextN rollout | 逐步产生剩余候选 |
| Target Verify | 为候选窗口计算预测与 hidden states |
| Accept 与提交 | 确定有效输出，整理已计算的输入状态，并保留下一轮 bonus |

一旦草稿接受率偏低，靠后几步的 rollout 基本白算；把窗口拉得过宽，Verify 和状态整理的开销也会跟着抬头。在严格对齐上下文长度、缓存、批次和硬件资源之后，可以结合 TPOT、E2E、吞吐与 Draft / Verify 分段耗时衡量真实收支，并注意注明 AL 是否含 bonus、严格 Draft 接受率采用同窗口实际提出与接受数。更完整的收支建模见[投机解码性能分析](../performance/deepseek-v4-speculative-performance-analysis.md)。

### 源码阅读入口

| 目标 | 固定版本入口 |
| --- | --- |
| NEXTN / EAGLE alias | [`_resolve_speculative_algorithm_alias()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/arg_groups/speculative_hook.py#L74-L111) |
| DeepSeek-V4 Draft architecture 选择 | [`model_config.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/configs/model_config.py#L878-L888) |
| DeepSeek-V4 NextN Model | [`deepseek_v4_nextn.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4_nextn.py) |
| MTP 权重映射 / NextN load | [`DeepseekV4ForCausalLM.load_weights()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L5363-L5524) |
| Target mHC flatten | [`DeepseekV4Model.forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L4808-L4839) |
| before-norm hidden 捕获规则 | [`LogitsProcessor._get_hidden_states_to_store()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/logits_processor.py#L785-L836) |
| EAGLE Draft State | [`EagleDraftInput`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_info.py#L143-L180) |
| Multi-step Draft Loop | [`EagleDraftWorker.draft_forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L778-L951) |
| Prefill → Draft Extend | [`_draft_extend_for_prefill()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L988-L1113) |
| Verify → Draft Extend | [`_draft_extend_for_decode()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L1127-L1276) |
| bonus + draft → verify tree | [`build_tree_kernel_efficient()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L154-L289) |
| Target Verify | [`run_eagle_verify()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L462-L675) |
| NextN ratio 0 / SWA path | [`DeepseekV4AscendAttnBackend.forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2047-L2116) |
| Ascend DSV4 Multi-Step Draft | [`DeepseekV4AscendMultiStepDraftBackend`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2354-L2512) |
| Draft Backend Factory | [`draft_utils.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/draft_utils.py#L84-L170) |
| Ascend DSV4 backend registry | [`attention_registry.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/attention/attention_registry.py#L166-L192) |
| DeepSeek-V4 Ascend MTP 配置 | [`deepseek_v4_flash.mdx`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx) |

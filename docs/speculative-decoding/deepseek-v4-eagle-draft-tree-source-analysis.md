# EAGLE 候选树：从候选池到 Verify 与接受路径

链式投机解码最大的脆弱点在于“一处猜错，后面全废”。如果 Draft 把整轮预算都押在 `A → B → C` 这一条单链上，Target 在接受 `A` 之后却预测了 `X`，那么花在 `B` 和 `C` 上的草稿推理与验证算力瞬间归零。通用 EAGLE 通过 `topk > 1` 在同一上下文里同时保留多条分支，让 Target 在一次前向里就能挑出能继续往下走的那一路。

但多条互斥的未来被塞进同一个 Verify batch 后，立刻会冒出三个工程问题：预算有限时怎么决定展开哪些分支、并排计算时怎样防止不同分支在 Attention 里互相串味、选中一条非连续路径后又如何把散落的 KV 压回平坦的链式缓存。下面借一棵手工小树，从候选池、父节点索引、Verify Mask 一路追到接受后的缓存整理。需要提前说明的是，多分支属于通用 Runtime 的能力，本文固定版本的 DeepSeek-V4 配置要求 EAGLE `topk=1`，最后一节会拆解这道限制究竟卡在模型 hook 还是 paged-tree 后端。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37`，核对日期为 2026-09-20。正文分析通用 EAGLE `topk>1`。官方 Ascend DSV4 配置使用 `--attention-backend dsv4`、`page_size=128`、`speculative_eagle_topk=1`；V4 模型 hook 与 paged-tree backend guard 的具体条件见末节。

</details>

## 一、在有限预算内保留候选路径

链式候选只要在第一步发生分歧就只能停下。`A` 后面如果应该出 `X`，`B` 和 `C` 哪怕后续碰巧撞上正确词，所依赖的前文也早已不同。开启 `topk > 1` 后，Draft 可以在同一个位置留下多个备选。以 `topk=2` 为例，首步 Extend 先给出两个分支：`A`（概率 `0.60`）与 `B`（概率 `0.40`）。

在 [`_select_top_k_tokens_first()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L312-L330) 中，`select_top_k_tokens()` 把 `A`、`B` 展平为下一次 NextN 的输入，并把父节点的 `hidden_states` 按 `topk` 复制给两路：

~~~python
input_ids = topk_index.flatten()

hidden_states = hidden_states.repeat_interleave(
    topk,
    dim=0,
)
~~~

这里的复制只完成了特征输入准备，各分支的 KV 分配和写入仍由单独路径处理。下一步模型分别在 `A` 和 `B` 之后继续预测，假设给出四条续写：`A` 后接 `C`（`0.70`）、`D`（`0.30`），`B` 后接 `E`（`0.80`）、`F`（`0.20`）。[`_select_top_k_tokens_later()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L332-L366) 会把新候选概率乘上父路径累计分，得到每条子路径的联合分数：

~~~python
expand_scores = (
    scores.unsqueeze(2)
    * topk_p.view(-1, topk, topk)
)
~~~

代入父分数 `scores=[0.60, 0.40]`，四条路径的累计分数为：

~~~text
A → C : 0.60 × 0.70 = 0.42
A → D : 0.60 × 0.30 = 0.18
B → E : 0.40 × 0.80 = 0.32
B → F : 0.40 × 0.20 = 0.08
~~~

为了避免指数级爆炸，下一步 rollout 只从这 `topk × topk` 条子路径里再挑出最高的 `topk` 条作为新 frontier 继续往下展开：

~~~python
topk_cs_p, topk_cs_index = fast_topk(
    expand_scores.flatten(start_dim=1),
    topk,
    dim=-1,
)
~~~

新 frontier 落在 `A → C`（`0.42`）和 `B → E`（`0.32`），下一轮 Draft 只围绕这两个节点继续生成。不过一个容易忽略的细节是：本轮算出的全部 4 个 child 的分数和 Token 都已经写进了候选池，即便 `A → D` 或 `B → F` 没有继续往下长，只要总分够高，最终全局裁剪时依然有机会被送进 Verify。

这里遵循的打分规则很直观：`score(child) = score(parent) × draft_probability(child | parent)`。即便 `B → E` 最后一跳的条件概率 `0.80` 高于 `A → C` 的 `0.70`，乘上父路径概率后 `0.32` 仍然低于 `0.42`。当然，这套累计分数只用来分配搜索与 Verify 预算，候选最终能不能被接受，决定权完全在 Target 手里。

rollout 每一步都会把当层的分数、Token 和父指针存下来：

~~~python
score_list.append(tree_info[0])
token_list.append(tree_info[1])
parents_list.append(tree_info[2])
~~~

全部步数跑完后，`organize_draft_results()` 再从整个候选池里统一裁剪出最终送审的节点：

~~~python
top_scores = torch.topk(
    score_list,
    num_draft_token - 1,
    dim=-1,
)
~~~

之所以只取 `num_draft_token - 1` 个，是因为 Verify 总窗口必须先留出 1 行给上一轮产出的旧 bonus（也就是本轮的 root）。它虽然早就输出给了用户，但必须在本轮作为输入再跑一次，才能在 Target 侧形成自己的 KV。到这里两层剪枝的分工就清楚了：层内 `topk` 控制下一步继续展开的 frontier 宽度，全局 `top_scores` 控制最终送去 Verify 的节点总数，搜索既没有展开完整 k 叉树，两个超参也各司其职。

## 二、候选池索引怎样还原父节点关系

rollout 期间不断展平、筛选、裁剪，一个节点在最终 Verify batch 里的行号，早就和它在原始候选池里的位置对不上了。整理阶段返回的 `parent_list`、`top_scores_index` 与 `draft_tokens` 三组信息，就是为了把这棵树重新拼回来。

进入 Tree Builder 后，`top_scores_index` 改称 `selected_index`。它记录的是每个入选节点在**原始展平候选池**里的位置，用来取出对应 Token、回溯原池父候选；真正放进 Verify 树后的压缩 node ID，还需要再经过一次映射。

<a id="_3"></a>

### rollout 候选池的展平顺序

按我们的 `topk=2` 小树展开，第一层的 `A`、`B` 落在原池 index `0`、`1`；第二层每个 frontier 生出两个孩子，`AC`、`AD`、`BE`、`BF` 依次排在 index `2`、`3`、`4`、`5`（这里 `AC` 代表末端 Token `C`，前缀 `A` 由父节点元数据表达）。

[`organize_draft_results()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L110-L139) 展平 `score_list` 挑出高分节点后，还会顺手把索引按原池先后排一次序，再用同一组索引 gather 出 `draft_tokens`：

~~~python
top_scores_index = torch.topk(...).indices
top_scores_index = torch.sort(
    top_scores_index
).values
~~~

~~~python
draft_tokens = torch.gather(
    ss_token_list,
    index=top_scores_index,
    dim=1,
)
~~~

假设 Verify 总窗口是 4 行，扣掉 root 只剩 3 个名额。按累计分最高入选的是 `A=0.60`、`AC=0.42`、`B=0.40`，按原池索引重排后得到 `selected_index=[0, 1, 2]`，对应的 Token 排成 `[A, B, C]`。这次排序不改变任何评分，只是把入选节点恢复成自顶向下的原池次序。

### parent_list 保存原池父候选

光知道一个节点来自原池 index 17，并不能直接推导出它在 Verify 树里的父 node ID。为此，第一层先构造 `[-1, 0, 1, ..., topk-1]`，后续每一层则记录被选中继续展开的 frontier 在原池里的位置 `topk_cs_index + (topk_sq * (i - 1) + topk)`，全部拼在一起形成 `parent_list`。它扮演的是一张两步查表：先把候选组映射回原池父候选，再借助 `selected_index` 把原池父候选翻译成压缩后的最终 node ID。

在 CPU 参考实现 [`build_tree_kernel_efficient_cpu()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/aot/csrc/cpu/spec.cpp) 里，这段反查过程写得非常透明。对每个选中节点，先算出它属于哪一组候选：

~~~python
parent_tb_idx = (
    selected_index[...] / topk
)
~~~

如果 `parent_tb_idx == 0`，说明该节点就在第一层，父节点直接是 `root / bonus`；对于更深层节点，则用组号去查原池父位置 `parent_token_idx = parent_list[parent_tb_idx]`，再调用 `find_parent_node(selected_index, parent_token_idx)` 在入选节点列表里定位它对应的最终 node ID。

回到我们那棵 4 行小树，原池位置与最终 Verify 节点的映射一览无余：

| Verify 节点 | 原候选池位置 | 最终 node ID | 最终父节点 |
| --- | ---: | ---: | --- |
| root / previous bonus | 不来自候选池 | 0 | 无 |
| A | 0 | 1 | root，node 0 |
| B | 1 | 2 | root，node 0 |
| C（原池中的 AC） | 2 | 3 | A，node 1 |

`selected_index=[0, 1, 2]` 敲定了留下 `A`、`B`、`C`，`parent_list` 把 `C` 追回到原池的 `A`，Tree Builder 就还原出了最终的 Verify 树：

~~~mermaid
flowchart TD
    R["node 0：root / bonus"] --> A["node 1：A；原池 index 0"]
    R --> B["node 2：B；原池 index 1"]
    A --> C["node 3：C；原池 index 2"]
~~~

单元测试 [`test_build_tree_topk2_hand_case()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/test/registered/cpu/test_spec_kernels.py#L524-L562) 用的正是这棵手工小树（`topk = 2`、`steps = 2`、`draft_token_num = 4`），输入 `parent_list = [[-1, 0, 1]]` 与 `selected_index = [[0, 1, 2]]`，断言 `node 1`、`node 2` 是 root 的孩子、`node 3` 是 `node 1` 的孩子。拿 `C` 手算一遍就能验证：它在原池的 index 是 `2`，整数除法 `2 // topk = 1`（对应 C++ 里的 `/ topk`），查得 `parent_list[1] = 0` 即 `A`；`A` 在 `selected_index` 中排第 0，加上前置的 root 偏移就是 `node 1`；`C` 排第 2，加偏移后是 `node 3`，因此 `C` 挂在 `node 1` 下方。

三组索引的分工非常清晰：`selected_index` 定位原池入选节点，`parent_list` 找回原池父候选，而接下来生成的 `retrieve_*` 数组则把这棵树编成 Verify 之后可直接遍历的数据结构。

## 三、把树关系转成 Verify Mask

树结构拼出来之后，还必须翻译成 Target Attention 能直接消费的输入布局。[`build_tree_kernel_efficient()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L154-L289) 会一次性产出 `tree_mask`、`positions` 以及 `retrieve_index`、`retrieve_next_token`、`retrieve_next_sibling`：前两者送进 Target Verify 前向，后三者留给 Accept 阶段顺树查找接受路径。

继续看刚才那棵小树，假设请求已有 5 个已提交历史位置（`seq_len = 5`）：

~~~text
seq_len = 5

       root / bonus
        /       \
       A         B
       |
       C
~~~

四个节点分配到的 `positions` 分别是 `root → 5`、`A → 6`、`B → 6`、`C → 7`。这里体现了树验证里最核心的一组区分：`A` 和 `B` 代表位置 6 上的两种互斥未来，因此共享同一个 `position = 6`，但在张量里各自占独立一行；`C` 接在 `A` 后面，逻辑位置推进到 `7`。行号管物理存储，`position` 管路径深度。

如果此时直接套用普通的下三角因果 Mask 去算 `[root, A, B, C]`，就会立刻串味：`B` 会看到排在前面的 `A`，`C` 也会看到旁枝的 `B`，两条互斥未来的上下文混进了同一个 Attention 输出里，哪怕最后只挑一条路径，算出来的 logits 也早就脏了。这棵树真正要求的树内可见性是：`root` 只看自己、`A` 看 `root + A`、`B` 看 `root + B`、`C` 看 `root + A + C`。在 [`test_build_tree_topk2_hand_case()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/test/registered/cpu/test_spec_kernels.py#L524-L562) 的 QLEN-only 断言里，它正好对应这张 4×4 掩码矩阵：

~~~text
          root A B C

root       1   0 0 0
A          1   1 0 0
B          1   0 1 0
C          1   1 0 1
~~~

### QLEN_ONLY：只显式保存 speculative query block

`QLEN_ONLY` 模式只分配 `[bs × draft_token_num × draft_token_num]` 的 buffer，显式存下的就是上面那块 4×4 的树内祖先掩码。虽然矩阵里没有画出历史列，节点依然会通过 Attention 后端去读已提交的 Prefix，只是这部分可见性由后端隐式处理。

### FULL_MASK：把 Prefix 可见性和 Tree ancestor block 放在同一个布局里

`FULL_MASK` 模式则把完整视野直接铺成 `draft_token_num × (seq_len + draft_token_num)` 的二维布局：左侧 `seq_len` 列全部放行（所有树节点都能看到已提交历史），右侧放树内祖先块。以本例 5 个历史位置加 4 个树节点来算，`FULL_MASK` 占 `4 × (5 + 4) = 36` 个元素，而 `QLEN_ONLY` 只存右侧 `4 × 4 = 16` 个：

~~~text
Committed Prefix      | Verify Tree
──────────────────────┼────────────────
t0 t1 t2 t3 t4        | root A B C

root  ✓ ✓ ✓ ✓ ✓       | 1 0 0 0
A     ✓ ✓ ✓ ✓ ✓       | 1 1 0 0
B     ✓ ✓ ✓ ✓ ✓       | 1 0 1 0
C     ✓ ✓ ✓ ✓ ✓       | 1 1 0 1
~~~

在 [`spec.cpp / build_tree_kernel_efficient_cpu()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/aot/csrc/cpu/spec.cpp) 里，也能看到这两种布局的并列实现：前者只填 `qlen × qlen`，后者同时铺满 `seq_len` 前缀与 `draft_token_num × draft_token_num` 树块。

<a id="cpu-qlengpunpu-full"></a>

### VerifyMask 覆盖平台默认模式

运行时并不死板地只看硬件类型。平台确实有一套默认规则（CPU 默认走 `QLEN_ONLY`，非 CPU 默认走 `FULL_MASK`），但 [`build_eagle_verify_input()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L317-L404) 会进一步查询 `target_attn_backend.verify_mask`。只要后端提供了 [`verify_mask.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/attention/verify_mask.py) 定义的 `VerifyMask` 契约，就以它的 `mode` 覆盖平台默认值；如果 `is_read=False`，还可以切回 `QLEN_ONLY`，让 Tree Builder 写固定大小 buffer，省去后端读取冗长 Prefix mask 的负担。两种模式表达的数学可见性完全等价，差异只在历史列由谁表达，排障时要以实际生效的 `VerifyMask.mode` 与 `is_read` 为准。

## 四、Target 预测怎样确定接受路径

组装 Verify 输入时，旧 bonus 会被拼到所有草稿节点的最前面：

~~~python
draft_tokens = torch.cat(
    (
        bonus_tokens.unsqueeze(1),
        draft_tokens,
    ),
    dim=1,
)
~~~

Target 在 `TARGET_VERIFY` 模式下一次性并行算完 `[root/previous bonus, draft nodes...]`，各行虽然物理上挤在同一个连续数组里，但靠前面的 Mask 和 `positions` 各自看到准确的前文，分别输出下一个位置的预测：

~~~text
Target(root | committed prefix)

Target(A | prefix + root)

Target(B | prefix + root)

Target(C | prefix + root + A)
...
~~~

比如 `A` 这一行读完 `prefix + root + A`，预测的就是 `A` 后面应该接什么词。Greedy 路径随后调用 `verify_tree_greedy_func(...)`。到这里，Draft 累计分数的使命彻底结束，接受阶段只按节点逐层比对 Target 的真实预测，高分叶子没有任何额外特权。

### Tree 被转换成 first-child / next-sibling

为了让 GPU/NPU kernel 能够无递归、零指针跳转地快速遍历这棵树，Tree Builder 把树编成了经典的左孩子右兄弟（first-child / next-sibling）数组。对我们的 4 节点小树，[`test_build_tree_topk2_hand_case()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/test/registered/cpu/test_spec_kernels.py#L524-L562) 给出的三个数组非常紧凑：

~~~python
retrieve_index
=
[0, 1, 2, 3]

retrieve_next_token
=
[1, 3, -1, -1]

retrieve_next_sibling
=
[-1, 2, -1, -1]
~~~

对照树形读一遍就通了：`retrieve_next_token[0] = 1` 表示 `root` 的第一个孩子是 `A`；`retrieve_next_sibling[1] = 2` 表示 `A` 的下一个兄弟是 `B`；`retrieve_next_token[1] = 3` 表示 `A` 的第一个孩子是 `C`，其余 `-1` 表示没有更多后继或兄弟。

### Greedy kernel 从 root 开始，用 Target prediction 匹配 child

在 Triton 实现 [`verify_tree_greedy_kernel_triton()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/ops/speculative/spec_tree.py) 和 CPU 实现 [`verify_tree_greedy_cpu()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/aot/csrc/cpu/spec.cpp) 里，遍历从 `last_accept = root` 起步：先用 `cur = retrieve_next_token[last_accept]` 取出第一个孩子，再拿父行的预测 `target_tok = target_predict[last_accept]` 去跟 `cur` 对应的草稿 Token 比对。

如果当前孩子没猜中，就顺着 `retrieve_next_sibling[cur]` 横向试它的兄弟；一旦某个孩子匹配成功，就把 `last_accept` 推进到这个孩子，跳进下一层继续比对；如果当前层所有兄弟都落空（或者已经走到叶子），遍历终止，末尾再补上当前 `last_accept` 这一行的 Target 预测作为新 bonus。两阶段的分工非常干脆：

~~~text
Draft cumulative score
        ↓
决定哪些 branches 值得进入 Verify Tree


Target prediction
        ↓
决定最终接受哪一个 child
        ↓
形成唯一 accepted path
~~~

## 五、旧 root 与新 bonus 的位置

树验证里最容易绕晕的一处细节，是“本轮作为输入算过 KV 的 Token”和“本轮新产出给用户的 Token”恰好错开一位。拿具体符号走一遍就能彻底看清。设 `root = R`，候选树仍是 `R → {A → C, B}`，Target 算出的逐行预测为 `at R → A`、`at A → C`、`at C → X`。

顺着 [`verify_tree_greedy_kernel_triton()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/ops/speculative/spec_tree.py#L176-L281) 的写入逻辑：在 `R` 行命中孩子 `A`，写下 `predict[row(R)] = A`；走到 `A` 行命中孩子 `C`，写下 `predict[row(A)] = C`；到了叶子 `C` 没有可匹配的孩子，直接把当前行的 Target 预测落盘：

~~~python
predicts[last_accept_index]
=
target_predict[last_accept_index]
~~~

也就是 `predict[row(C)] = X`。于是本轮返回的新输出序列是 `[A, C, X]`，其中 `A`、`C` 是猜中的 Draft，`X` 是最后一个有效输入行 `C` 给出的新 bonus，而旧 root `R` 早已在上一轮输出过，本轮只充当输入。把这四枚 Token 的双重身份摆进一张表，边界立现：

| Token | 是否属于本轮新输出 | 本轮是否已形成自身输入 KV |
| --- | --- | --- |
| 旧 root R | 否，上一轮已输出 | 是，本轮作为 root 执行 |
| A、C | 是，接受的 Draft | 是，Verify 已执行这些输入行 |
| 新 bonus X | 是，Target 给出的末尾输出 | 否，尚未作为模型输入执行 |

对照 [`eagle_sample()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L731-L1029) 的返回值就更好懂了：`num_correct_drafts` 只数猜中的草稿 `A`、`C`（等于 `2`），返回前特意加上 `1`，把末尾的 Target bonus `X` 算进本轮推进总长 `accept_lens`：

~~~python
return (
    predict,
    num_correct_drafts + 1,
    accept_index,
)
~~~

所以 2 枚猜中的草稿会让本轮前进 `3` 个位置；即便整棵树所有草稿全军覆没，`root` 行本身也能保底产出 1 枚 Target Token。记住这个等式：`accept_lens = accepted Draft token count + 1 trailing Target token`，下一节看 KV 搬移时就不会被 `-1` 和 `+1` 绕迷糊。

## 六、接受路径对应哪些输入 KV

Target Verify 执行时，是按整棵树把四个节点的临时 KV 依次写进槽位的：`slot0 → root R`、`slot1 → A`、`slot2 → B`、`slot3 → C`。现在接受链落在了 `R → A → C`，对应物理槽位 `0`、`1`、`3`，被放弃的旁枝 `B` 偏偏夹在 `slot2` 中间。为了让下游所有算子都能像普通链式解码一样按连续前缀读取，`run_eagle_verify()` 在 `topk > 1` 路径下会调用 [`_finalize_accept_tree_path()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L407-L459) 做一次原地压紧（compaction）。

第一步是搬运 KV，调用 [`move_accept_tokens_to_target_kvcache()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L728-L790)：

~~~python
move_accept_tokens_to_target_kvcache(
    batch,
    accept_index,
    accept_lens - 1,
    token_to_kv_pool_allocator,
)
~~~

这里藏着一个极其精妙的“减一再加一”：传进去的 `accept_lens - 1` 扣掉了新 bonus `X`，还原出纯粹被接受的草稿数 `num_correct_drafts`；mover 内部在搬运时，又会把自己算过的旧 root `R` 补上。总行数恰好都是 3，但 Token 身份已经换成了真正拥有 KV 的那批输入：

~~~text
accept_lens = accepted_drafts + 1 个新 trailing bonus
传给 mover：num_correct_drafts = accept_lens - 1
实际提交 KV 行数：num_correct_drafts + 1 个旧 root
~~~

原因再清楚不过：新 bonus `X` 本轮还没当过模型输入，根本没有自己的 KV；真正要留存的 KV 来源，是输入数组 `[R, A, B, C]` 里对应 `accept_index = [0, 1, 3]` 的 `R`、`A`、`C` 共 `2 + 1 = 3` 行。你拿同一组 `accept_index = [0, 1, 3]` 去索引输入侧拿到的是 `[R, A, C]`，去索引输出侧 `predict` 拿到的则是 `[A, C, X]`，同一套行索引把每一行输入状态和它催生的下一步预测严密对应了起来。

### Compaction 不只整理 KV

`_finalize_accept_tree_path()` 顺着同一套 `accept_index` 整理的远不止 KV Cache，它还会把 `predict` 和 Target 的 `hidden_states` 一并挪到请求块的最前面。下游组件默认按连续有效前缀读取状态，如果 KV 和输出 Token 已经压紧，但 `hidden_states` 还是原来的树形散落布局，下一轮 Draft 读到错位分支的特征，预测质量就会直接崩掉。整套从树到链的转换可以浓缩成下面三步：

~~~text
候选阶段
────────────────
Tree layout

R
├─ A
│  └─ C
└─ B


Target 接受
────────────────
R → A → C


提交阶段
────────────────
把 R/A/C 对应的
KV / predict / hidden
整理成 chain-compatible layout
~~~

落选分支 `B` 的 KV 可以暂时留在 overshoot 槽位里，留待后续释放或复用；固定形状 gather 时槽位尾部可能夹杂无效填充值，因此有效读取范围始终由 `accept_lens` 框住。跨进下一轮解码时，正式历史里就只剩下干净的选中链。

## 七、DeepSeek-V4 的模型与后端限制

讲完通用 EAGLE 的多分支机制，最后把镜头拉回 DeepSeek-V4。在本文固定版本的 [`deepseek_v4_hook.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/arg_groups/deepseek_v4_hook.py) 里，模型参数 hook 直接要求 `speculative_eagle_topk == 1`，因此当前 DeepSeek-V4 配置只开放单链投机，并不启用树形分支。在 [DeepSeek-V4-Flash Ascend Tutorial](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx) 给出的官方配置节选中也能看到同样的组合（完整启动还需补齐模型路径与地址等参数）：

~~~bash
--device npu
--attention-backend dsv4
--page-size 128

--speculative-algorithm EAGLE
--speculative-num-steps 2
--speculative-eagle-topk 1
--speculative-num-draft-tokens 3
~~~

除了模型 hook 这第一道锁，[`_handle_eagle_family()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/arg_groups/speculative_hook.py#L1067-L1095) 里还立着第二道锁，也就是 paged-tree backend guard：

~~~python
_PAGE_TREE_SPEC_BACKENDS = (
    "flashinfer",
    "fa3",
    "triton",
)

if (
    speculative_eagle_topk > 1
    and page_size > 1
    and attention_backend
        not in _PAGE_TREE_SPEC_BACKENDS
):
    raise ValueError(...)
~~~

只要同时命中 `dsv4`、`page_size = 128` 和 `topk > 1`，启动校验就会直接报错拒绝。

<a id="guard-npu-tree"></a>

### NPU 组件与 paged-tree 分配路径

有人会疑惑：NPU 上明明已经有了 `torch.ops.npu.build_tree_kernel_efficient`（Tree Builder）、`sgl_kernel_npu.sample.verify_tree_greedy`（Greedy Tree Verify），V4 Ascend 也有 multi-step Draft backend，为什么还是跑不了 paged-tree？

因为建树和验收只是整条链路中的两个算子，真正麻烦的是 **paged KV 下的分支页管理**。源码把这套方案叫做 `two-pass cascade draft-decode`，需要串联起 shared prefix pass、per-branch expand pass 和 prefix-tail duplication 三段逻辑。拿一个未填满的 Prefix 尾页就能直观看出为什么缺它不可（下文用 8 格示意，V4 实际 `page_size=128`）：

~~~text
Prefix tail page:

[P P P _ _ _ _ _]
~~~

现在 `A`、`B` 两条分支都要接着这条未满的尾页继续往下写。如果两路共用这一页，未来的写入会直接互相踩踏；如果给两路分全新的空页，又会丢掉页头那三个已提交历史 `P`。当 `page_size > 1` 时，唯一安全的做法是先替每个分支申请各自的首个分支页，把原 Prefix 的 partial-tail 复制过去，再分别接着写各自的未来：

~~~text
branch A page:
[P P P A1 A2 ...]

branch B page:
[P P P B1 B2 ...]
~~~

这正是 [`duplicate_prefix_tail_to_draft_branches()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L59-L104) 在 `page_size > 1` 且 `topk > 1` 路径下干的活。固定版本里的 paged-tree draft-decode allowlist 只包含 `flashinfer`、`fa3`、`triton`，`dsv4` 尚未接入这条路径，所以启动时必须拦住。

<a id="_4"></a>

### paged-tree 的模型约束与页布局

顺带提醒一个容易试错的方向：就算强行把 `page_size` 改回 `1`，也只能绕过上面的 backend guard，V4 模型 hook 里的 `topk == 1` 约束依然会把启动拦下来。要想真正在 DeepSeek-V4 上放开多分支树投机，需要把模型 hook 约束、分支 KV 分配、Prefix Tail 复制、Attention 元数据与树路径 Compact 整条链全部打通，而不是只放开某一个开关。

<a id="_5"></a>

### EAGLE 源码阅读入口

| 目标 | 固定版本入口 |
| --- | --- |
| EAGLE Draft 主循环 | [`EagleDraftWorker.draft_forward()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_v2.py#L778-L951) |
| 第一层 / 后续 Top-K frontier | [`select_top_k_tokens()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L312-L381) |
| 累计路径 score | [`_select_top_k_tokens_later()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L332-L366) |
| 全局 Verify Budget 裁剪 | [`organize_draft_results()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L110-L139) |
| Tree Builder | [`build_tree_kernel_efficient()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L154-L289) |
| parent / selected index reference | [`build_tree_kernel_efficient_cpu()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/aot/csrc/cpu/spec.cpp) |
| TopK=2 手工 Tree/Mask 测试 | [`test_build_tree_topk2_hand_case()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/test/registered/cpu/test_spec_kernels.py#L524-L562) |
| FULL_MASK / QLEN_ONLY buffer contract | [`verify_mask.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/attention/verify_mask.py) |
| Verify Input 组装 | [`build_eagle_verify_input()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L317-L404) |
| Target Verify | [`run_eagle_verify()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L462-L675) |
| Greedy / Sampling dispatch | [`eagle_sample()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L731-L1029) |
| Greedy Tree traversal | [`verify_tree_greedy_kernel_triton()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/ops/speculative/spec_tree.py#L176-L281) |
| CPU Greedy / Tree reference | [`spec.cpp`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/kernels/aot/csrc/cpu/spec.cpp) |
| Accepted path compaction | [`_finalize_accept_tree_path()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L407-L459) |
| Target KV mover | [`move_accept_tokens_to_target_kvcache()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L728-L790) |
| Page-tree Prefix Tail Duplication | [`duplicate_prefix_tail_to_draft_branches()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L59-L104) |
| `topk>1 + page_size>1` guard | [`_handle_eagle_family()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/arg_groups/speculative_hook.py#L1067-L1095) |
| Ascend DSV4 Multi-Step Draft | [`DeepseekV4AscendMultiStepDraftBackend`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2354-L2512) |
| Ascend 官方 DeepSeek-V4 Spec 配置 | [`deepseek_v4_flash.mdx`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4_flash.mdx) |

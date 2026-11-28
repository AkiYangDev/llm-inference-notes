# 投机解码 Accept：从 Verify 行到最终输出路径

Verify 阶段往模型里送了 `R、A、C` 三行输入，Target 模型逐行预测出 `A、C、X`。接受判定结束之后，发给用户的输出是 `A、C、X`，但写进正式 KV Cache 留给下一轮用的却是 `R、A、C`。这两组差了一位的结果，其实都来自同一组 Verify 行索引，差别只在于拿这个索引去读输出预测数组，还是去读输入缓存数组。

Accept 要做的事情，就是把草稿展开出的多条可能分支，干净地收束成一条唯一有效历史。Greedy 沿着 Target 的最大预测匹配候选，Sampling 则按对应的概率规则接受或回退采样；随后用户输出、KV 缓存和下一轮 Draft 都要以这次判定为准。下面先用一棵五节点小树走通 Greedy 索引，再把两类 Sampling 规则和 DSpark 链式接受逐一拆开。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 791c7850d0960fd768102f71e7d999b036bb75ba`，核对日期为 2026-09-20。EAGLE 部分跟踪通用 tree accept，DSpark 部分跟踪 V4 chain accept。GPU JIT 内部可从仓库核对；NPU 使用外部 `sgl_kernel_npu`，本文分析 SGLang 的输入、输出和分流，未逐行核验外部算子。

</details>

## 一、Target 怎样确认候选前缀

上一轮 Target 已经确认的旧 bonus `R`，在这一轮被放到候选树的根节点。

~~~text
                 R
              /     \
             A       B
           /   \
          C     D
~~~

假设 Greedy 模式下，Target 对这条路径的预测如下：

~~~text
Target(R) = A
Target(A) = C
Target(C) = X
~~~

暂不考虑停止词和长度截断，这一轮发给用户的输出就是 `A → C → X`，其中 `A` 和 `C` 是通过验证的草稿候选，`X` 是 `C` 行顺势产出的 terminal bonus，而 `R` 在上一轮已经发给过用户，这一轮只充当输入。

这里容易把两类打分混在一起。Draft path score 的工作止步于 Verify 之前，用来决定哪些候选值得占用验证预算；一旦走进 Accept，Greedy 只认 Target 预测和树的父子连接。只要 `R` 这一行预测出了 `A`，遍历就会沿 `A` 走下去，哪怕当初 `B` 的 Draft 分数比 `A` 更高。

| 阶段 | 决定什么 | 主要依据 |
| --- | --- | --- |
| Draft search | 哪些未来值得花 Verify budget | Draft score / candidate pruning |
| Accept decision | 哪些未来真的成为历史 | Target result + topology + sampling rule |

草稿分数负责分配验证机会，Target 判定负责把这些机会兑现成正式历史。

## 二、接受前先把父节点关系变成可遍历结构

草稿生成阶段留下的原始拓扑是 `parent_list + selected_index`（每个节点只记录自己的父亲是谁）。为了在 Accept 阶段能从 root 逐层往下找子节点，Tree Builder 会先把这份父指针转译成三组“孩子-兄弟”遍历元数据：

| metadata | 定位什么 |
| --- | --- |
| `retrieve_index[node]` | 当前 node 对应哪一条 flattened Verify row |
| `retrieve_next_token[parent]` | parent 的 first child |
| `retrieve_next_sibling[child]` | 当前 child 的 next sibling |

整段从拓扑构建到输出 `accept_index` 的交接链路如下（对应源码见 [`build_tree_kernel_efficient()`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/eagle_utils.py)、[`sgl_build_tree_kernel_efficient_triton()`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/spec_tree.py) 与 [`build_tree_efficient` / `VerifyTreeGreedy`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/jit/include/sgl_kernel/speculative/eagle.cuh)）。

~~~mermaid
flowchart TD
    A["parent_list + selected_index"] --> B["Tree Builder"]
    B --> C["retrieve_index"]
    B --> D["retrieve_next_token"]
    B --> E["retrieve_next_sibling"]
    C --> F["Target Verify / Accept"]
    D --> F
    E --> F
    F --> G["accept_index"]
~~~

有了 `first-child / next-sibling` 链接，验证核就可以直接从 `root` 一路往前查，不用先挑叶子再倒推路径：`R` 先查第一个孩子 `A`，不匹配就顺着兄弟指针查 `B`；匹配上 `A` 就进入下一层查 `C` 和 `D`。数据形态也随阶段演进，最开始是重建树用的 `parent_list` 和 `selected_index`，接着变成供遍历的 `retrieve_*`，最后落定为指向有效 Verify 行的 `accept_index`。

## 三、Greedy Accept 的行索引与输出

进入 [`eagle_sample()`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/eagle_utils.py) 的 Greedy 分支后，代码先对 Target logits 取 argmax，再调 [`VerifyTreeGreedy`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/jit/include/sgl_kernel/speculative/eagle.cuh) 对应的 `verify_tree_greedy_func()`。省去 batch 维、容量和无效填充，用 `row(...)` 代表物理 Verify 行，整个遍历骨架如下。

~~~python
current = root
accept_index[0] = row(root)

while depth remains:
    child = first_child(current)

    while child exists:
        if candidate(child) == target_predict(current):
            predict[row(current)] = candidate(child)
            accept_index.append(row(child))
            current = child
            break
        child = next_sibling(child)

    if no child matched:
        break

predict[row(current)] = target_predict(current)  # terminal Target token
~~~

把前面那棵小树的 5 个节点排进物理行 `row 0 → R`、`row 1 → A`、`row 2 → B`、`row 3 → C`、`row 4 → D`（多请求场景还会带各自的 flattened 偏移）。循环一开始把 root 行 `0` 记进 `accept_index[0]`；`R` 预测出 `A`，追加行 `1`；`A` 预测出 `C`，追加行 `3`；到 `C` 处没有匹配孩子，写出 `X` 并退出。最终得到的 `accept_index` 是 `[0, 1, 3]`，包含 root 本身，读取这三行的预测正好得到 `[A, C, X]`。

~~~python
predict[accept_index] == [A, C, X]
~~~

计数口径上要留意一处 `+1`。内核里的 `VerifyTreeGreedy.accept_token_num` 只数匹配成功的 Draft（本例 `num_correct_drafts = 2`，即 `A, C`），而 [`eagle_utils.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/eagle_utils.py) 的 `eagle_sample()` 返回前会执行 `accept_lens = num_correct_drafts + 1`（本例为 `3`，即 `A, C, X`），把末尾那枚 Target 输出算进去。哪怕所有孩子全被拒绝，root 行的预测仍会给出长度为 1 的输出；哪怕候选全中，最后一行也会多吐一枚 terminal Token，这枚 `+1` 始终存在。

<a id="a-c-x-kv-r-a-c"></a>

### accept_index 同时连接输入 KV 与输出预测

把选中三行的输入、输出和已生成 KV 并排摆在一起，开头那个“差一位”的现象就完全透明了。

| Verify 输入 | 该行预测 / 新输出 | 本轮已形成的自身 KV |
| --- | --- | --- |
| R | A | R 的 KV |
| A | C | A 的 KV |
| C | X | C 的 KV |

同一个 `accept_index = [row(R), row(A), row(C)]`，拿去索引不同数组会得到两份天然错位 1 步的结果：

~~~text
用于 output gather：
predict[accept_index] → [A, C, X]

用于 Verify-row / KV gather：
rows[accept_index]    → [R, A, C]
~~~

新产生的 `X` 这一轮只有整数 ID，还没有自己的 KV，要留到下一轮当 root 输入去算；而被拒绝的 `B` 和 `D` 就算刚才在临时槽位里写过 KV，也不会进入这条正式历史。因此后续的 KV relocation 搬移的是 `R、A、C`，如果误按新输出列表 `[A, C, X]` 去搬缓存，既会漏掉 `R`，还会撞上根本不存在的 `row(X)`。

随后 `run_eagle_verify()` 用 `accept_tokens = predict[accept_index]` 收集输出（buffer 里可能带填充值，只认前 `accept_lens` 个有效项），再由 [`fill_bonus_tokens()`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/eagle.py) 从每条请求的 `accept_len - 1` 位置抽出下一轮的 bonus。整套 Greedy 交接流程如下。

~~~mermaid
flowchart TD
    A["Target prediction at root"] --> B["scan first child / siblings"]
    B --> C["match child"]
    C --> D["append child row to accept_index"]
    D --> E["Target prediction at accepted child"]
    E --> B
    B -->|no matching child| F["write terminal Target prediction"]
    F --> G["predict[accept_index]"]
    G --> H["accepted drafts + bonus"]
~~~

## 四、区分两类 Sampling 接受规则

非贪心 Sampling 使用的是已经过 temperature softmax、top-k、top-p 和归一化处理后的 Target 分布 `p`。在这个固定版本里，代码同时存在两类概率接受规则，实际走哪一条取决于平台和策略配置，排查时必须先确认命中的是哪个 sampler。

### Classic Rejection Sampling 的 Draft 概率 `q`

经典拒绝采样在 [`reject_sampling.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/reject_sampling.py) 的 chain Kernel 中实现。草稿分布 `q(x)` 提出候选 `x`，Target 分布为 `p(x)`，接受概率为：

$$
\alpha(x)=\min\left(1,\frac{p(x)}{q(x)}\right)
$$

代码里抽一个均匀随机数 `u ~ U(0,1)`，直接比较：

$$
u\,q(x)<p(x)
$$

一旦发生拒绝，就在当前位置从正残差分布重新采样，把草稿过量提议出来的概率质量扣除掉：

$$
r(y) \propto \max(p(y)-q(y),0)
$$

这套校正能严格保持输出分布等于 Target 分布 `p`，前提是 `q` 必须是实际生成候选的真实分布，且与 `p` 对应同一上下文和词表。用一组三词教学分布验证一下最清楚：

| Token | Draft q | Target p | 接受分支质量 `min(p,q)` | 正残差 `max(p-q,0)` |
| --- | ---: | ---: | ---: | ---: |
| A | 0.6 | 0.3 | 0.3 | 0 |
| B | 0.3 | 0.4 | 0.3 | 0.1 |
| C | 0.1 | 0.3 | 0.1 | 0.2 |

草稿提出 `A` 时，接受概率是 `0.3 / 0.6 = 0.5`；如果 `A` 被拒，从归一化后的残差分布补采样（`B` 占 `1/3`、`C` 占 `2/3`，`A` 概率为 `0`）。把首位置接受分支贡献的 `0.3、0.3、0.1` 加上拒绝分支补回给 `B、C` 的 `0.1、0.2`，总概率正好严密还原为 Target 的 `0.3、0.4、0.3`。如果整条候选链全部通过，末尾 bonus 直接从最后的 Target 分布 `p` 采样，因为后面已经没有草稿提议，不需要再扣 `q`。

<a id="target-only-tree-sampling-sibling-target-mass-classic-pq-rejection"></a>

### Target-only Tree Sampling 累加 Target mass

Tree sampler 的另一条路径 [`TreeSpeculativeSamplingTargetOnly`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/jit/include/sgl_kernel/speculative/sampling.cuh) 走的是另一套逻辑。它同样沿 `first child / sibling` 遍历，但没有用 classic 的 `p/q`，而是直接累加本层已检查兄弟节点的 Target 概率质量并对照阈值做判定：

~~~text
prob_acc += target_prob(candidate)

accept if target_prob(candidate) > 0 AND (
    coin < prob_acc / threshold_acc
    OR target_prob(candidate) >= threshold_single
)
~~~

其中 `target_prob(candidate) > 0` 排除了零概率候选；一旦接受某个 child，就切到该节点的 Target 分布，重置累计量和随机数进入下一层。

读这段源码时有一个极易误读的变量名：非 classic 分支也会用 `torch.zeros_like(target_probs)` 建一个叫 `draft_probs` 的张量。但它装的并不是草稿的真实提议分布 `q`，而是工作状态缓冲——每拒绝一个 sibling，内核就把该 sibling 的 Target probability 写进去，停下来后再用 `relu(target_probs - draft_probs)` 扣掉已经拒绝掉的质量（源码里专门留着 `FIXME: leverage draft probs` 的注释）。

把四条 Accept 通路放到一张表里对照，就能一眼分清谁用了 `q`、谁只看 Target。

| Accept path | Topology | 核心判定 | 是否使用 Draft `q` |
| --- | --- | --- | --- |
| EAGLE Greedy | Tree | candidate == Target argmax | 否 |
| Target-only Tree Sampling | Tree | Target mass + threshold | 否，当前不是 classic `p/q` |
| Classic Rejection Sampling | Chain | `u × q(x) < p(x)` | 是 |
| DSpark Greedy | Chain | 最长 Target-match prefix | 否 |

至于 NPU 侧，非贪心路径从 `sgl_kernel_npu.sample` 导入对应的 Tree / Chain 算子，本文确认的是 SGLang 上层如何分流和消费返回值，算子内部实现位于外部包中。

## 五、DSpark 链式接受的 correct_len

在多分支树里，两条不同路径可能长度完全一样，只报一个“接受了几个”根本不知道选了哪一条，所以必须带 `accept_index`。但固定版本的 V4 DSpark 用的是线性链，只凭一个 `correct_len` 就能唯一确定接受前缀，[`dspark_worker_v2.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) 里的 state commit 注释就写明了这条区别。

~~~text
Chain layout only:
step index = commit_lens - 1

A tree (topk > 1) layout
would need the accept-index mapping
~~~

代入一条具体候选链：草稿提出 `A → B → C`，Target 给出 `A → B → X`，在 `C` 处分歧，结果返回 `correct_len = 2`、`bonus = X`。发给用户的输出是 `A, B, X`，而正式保留的输入状态是 `root → A → B`，同样相差一位。

在 [`dspark_accept.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/dspark/dspark_accept.py) 中，Greedy 调 `compute_dflash_correct_drafts_and_bonus()`，Sampling 则复用 chain rejection。随后在 [`dspark_verify.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/dspark_components/dspark_verify.py) 里，Eager 路径的 `accept_and_finalize()` 会把 `correct_len`、`bonus` 和 `cap_trim_lens` 交给 `_tp_sync`（是否真正发起跨卡通信取决于同步策略，长度整理本身不等于新增 collective），folded 路径直接读取结果，最终按同样的 `+1` 契约推进序列长度：

~~~python
commit_lens = correct_len + 1
new_seq_lens = prefix_lens + commit_lens
~~~

比如原来 Prefix 长度是 10、`correct_len = 2`，提交 3 个输入位置后 `new_seq_lens` 推进到 13，同时吐出 3 枚输出，末尾 `X` 的 KV 留待下一轮计算。最终打包输出时，[`dspark_verify_window.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py) 的 `BuildOutTokens` 先复制草稿候选，再把 `bonus` 写到索引 `correct_len` 位置（把本例索引 2 的 `C` 覆写成 `X`），只保留前 `commit_lens = 3` 个有效输出（Verify 范围受限时另做裁剪）。

对比两种拓扑的收缩路径，树靠“长度 + 行索引”确定历史，链直接靠前缀长度就能还原。

~~~text
EAGLE Tree
Tree topology
   ↓
Target-guided traversal
   ↓
accept_index
   ↓
accept_lens = correct drafts + 1


DSpark Chain
Linear topology
   ↓
prefix verification
   ↓
correct_len
   ↓
commit_lens = correct_len + 1
~~~

## 六、接受结果怎样交给输出与缓存

Verify 刚跑完时，设备里还同时躺着多个候选、多条 Verify 行和多份分支局部的 KV 与隐藏状态。Accept 做出判定后，输出从有效行读取预测，缓存从相同行提取输入状态，下一轮则接住末尾的 bonus 往前推。

~~~mermaid
flowchart TD
    A["Draft future"] --> B["Target Verify"]
    B --> C["Accept Decision"]
    C --> D["accept_index / correct_len"]
    D --> E["Output: accepted drafts + bonus"]
    D --> F["Committed seq length"]
    D --> G["KV / hidden / recurrent state selection"]
    E --> H["Next iteration"]
    F --> H
    G --> H
~~~

| 布局 | 有效长度 | 怎样定位有效预测 |
| --- | --- | --- |
| EAGLE Tree | `accept_lens=num_correct_drafts+1` | 有效 `accept_index` 项数为 `accept_lens`，按这些 Verify 行读取 `predict[accept_index]` |
| DSpark Chain | `commit_lens=correct_len+1` | 由前缀长度确定有效输出，`new_seq_lens=prefix_lens+commit_lens` |

排障时，Accept 是一道非常清爽的分界线。如果用户侧输出 `A / C / X` 完全正确，正式缓存里却错误留下了 `B`，问题一定出在 Accept 之后的搬移与整理；反过来，如果 `accept_index` 本身就选错了孩子，就得往前去查树拓扑构造和判定内核。

### 源码阅读顺序

| 目标 | 固定版本源码 |
| --- | --- |
| EAGLE Accept 总入口 | [`eagle_sample()`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/eagle_utils.py) |
| Tree topology 构造 | [`spec_tree.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/spec_tree.py) |
| Greedy Tree traversal | [`eagle.cuh`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/jit/include/sgl_kernel/speculative/eagle.cuh) |
| Target-only Tree Sampling | [`sampling.cuh`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/jit/include/sgl_kernel/speculative/sampling.cuh) |
| Classic Rejection Sampling | [`reject_sampling.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/reject_sampling.py) |
| `accept_index → accept_tokens → bonus` | [`eagle_worker_common.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/eagle_worker_common.py) |
| Bonus extraction | [`eagle.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/eagle.py) |
| DSpark Greedy / Sampling Accept | [`dspark_accept.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/dspark/dspark_accept.py) |
| DSpark Accept finalize | [`dspark_verify.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/srt/speculative/dspark_components/dspark_verify.py) |
| DSpark output window | [`dspark_verify_window.py`](https://github.com/sgl-project/sglang/blob/791c7850d0960fd768102f71e7d999b036bb75ba/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py) |

下一篇沿 [KV Commit](deepseek-v4-speculative-kv-commit-compact-rollback-source-analysis.md) 继续追踪这些被选中的状态如何搬移、整理与回收。

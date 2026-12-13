# PyTorch Tensor 内存布局入门：Shape、Stride、View、Reshape 与 Contiguous

写推理代码时，几乎每个人都撞过同一条报错：`RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.`

很多人看到报错提示，顺手把 `.view()` 改成了 `.reshape()`，或者在前面补了一个 `.contiguous()`，程序立刻跑通，以为万事大吉。但在千亿模型的高并发 Decode 里，这一行随手改出来的代码往往藏着两颗雷。一是 `.reshape()` 在非连续张量上悄悄触发了一次整块 HBM 拷贝，单步白烧几百微秒显存带宽；二是 `.contiguous()` 切断了和原张量的内存共享，后续对着新张量做的原地写入（比如往 KV Cache 缓冲池写新 token）全写进了临时副本里，原缓存纹丝不动，模型直接吐出一堆乱码。

要把这些坑一次彻底看透，得先抛开“二维矩阵、四维张量”的纸面幻觉。在 GPU 和 NPU 的 HBM 显存里，根本不存在二维表格，只存在一根从低地址排到高地址的**一维扁平字节数组**。PyTorch Tensor 做的全部魔法，全靠 `Storage`、`storage_offset`、`Shape` 和 `Stride` 四个元数据撑起来。

## 显存里只有一维字节数组，Tensor 只是套在外面的视图壳

在 PyTorch 底层实现里，一个 Tensor 被拆成两层彻底解耦的对象，**物理数据层（`UntypedStorage`）** 和 **逻辑视图层（`TensorImpl`）**。

物理数据层就是 HBM（或主机 DRAM）里一整块连续分配的原始字节数组。比如申请一个 6 个 `float32` 元素的张量，显存里就只是一条长 `6 × 4 = 24` 字节的直线，按顺序放着 `[0, 1, 2, 3, 4, 5]`，没有任何“行”和“列”的物理分隔符。

逻辑视图层是挂在 Python 变量上的轻量外壳，只占几十个字节的 CPU 元数据，里面记着五件关键信息：

1. `storage` 与 `data_ptr()`，指向底层那块一维物理显存的起始字节地址。
2. `storage_offset`，当前视图的第一个元素距离 `Storage` 开头偏了几个元素（注意单位是**元素个数**，不是字节数）。
3. `dtype`，每个元素占几个字节（例如 FP32 占 4 字节，BF16 占 2 字节，FP8 占 1 字节）。
4. `shape`（即 `size`），逻辑上长成几行几列，比如 `(2, 3)`。
5. `stride`（步长），在逻辑维度上每往前走 1 步，在底层一维数组里要跳过几个元素。

因为“数据实体”和“解释外壳”彻底分开，PyTorch 可以让十个形状完全不同的 Tensor 指向**同一块物理 `Storage`**，彼此零拷贝共享显存。

```mermaid
flowchart LR
    subgraph META["CPU 侧：多个轻量 Tensor 视图壳"]
        T1["Tensor x<br/>shape=(2, 3), stride=(3, 1)<br/>offset=0, dtype=fp32"]
        T2["Tensor y = x.T<br/>shape=(3, 2), stride=(1, 3)<br/>offset=0, dtype=fp32"]
        T3["Tensor z = x[:, 1:]<br/>shape=(2, 2), stride=(3, 1)<br/>offset=1, dtype=fp32"]
    end

    subgraph HBM["GPU / NPU HBM：唯一一份一维物理 Storage（24 字节）"]
        S["[ 0 | 1 | 2 | 3 | 4 | 5 ]<br/>物理内存从未复制，也从未重排"]
    end

    T1 --> S
    T2 --> S
    T3 --> S
```

*图 1　PyTorch Tensor 的双层结构。`x`、`x.T` 与切片 `x[:, 1:]` 只是三个不同的元数据外壳，底层共享同一根一维物理显存数组。*

## 一条公式算清 Stride 怎么把多维下标翻译成物理地址

只要记住下面这条地址换算公式，任何多维索引、转置、切片和广播都能在脑子里直接心算出来。

给定一个 \(d\) 维张量，访问逻辑位置 \((i_0, i_1, \dots, i_{d-1})\) 时，它对应底层 `Storage` 里的元素下标和物理字节地址分别是：

\[
\text{elem\_index}(i_0, i_1, \dots, i_{d-1}) = \text{storage\_offset} + \sum_{k=0}^{d-1} i_k \cdot \text{stride}_k
\]

\[
\text{byte\_addr} = \text{base\_ptr} + \text{elem\_index} \times \text{sizeof}(\text{dtype})
\]

拿 `x = torch.arange(6, dtype=torch.float32).reshape(2, 3)` 代进去手算一遍。此时 `Storage = [0, 1, 2, 3, 4, 5]`，`shape = (2, 3)`，`stride = (3, 1)`，`storage_offset = 0`：

- `stride[0] = 3`，表示行号 `i_0` 每加 1（往下移一行），底层一维数组要跳过 3 个元素。
- `stride[1] = 1`，表示列号 `i_1` 每加 1（往右移一列），底层一维数组只跳过 1 个元素。
- 要找 `x[1, 2]`，代入公式得 `0 + 1 × 3 + 2 × 1 = 5`，正好取出数字 `5`。

有了这条公式，马上就能明白为什么 PyTorch 里有四类高频变形操作耗时几乎为零，**一个字节的显存都没搬**，全是在纳秒级改写 CPU 里的元数据壳：

1. **转置与维置换（`transpose` / `permute`）**。执行 `y = x.transpose(0, 1)` 时，PyTorch 只把 `shape` 从 `(2, 3)` 换成 `(3, 2)`，把 `stride` 从 `(3, 1)` 换成 `(1, 3)`。验证一下 `y[2, 1]`：`0 + 2 × 1 + 1 × 3 = 5`，依然准确取出 `x[1, 2]` 的值 `5`，物理数组 `[0, 1, 2, 3, 4, 5]` 纹丝不动。
2. **切片（Slicing）**。执行 `z = x[:, 1:]` 时，PyTorch 把 `storage_offset` 改成 `1`，`shape` 改成 `(2, 2)`，`stride` 保持 `(3, 1)`。访问 `z[1, 0]` 得 `1 + 1 × 3 + 0 × 1 = 4`，精准跳过每行第 0 列。如果带步长切片如 `x[:, ::2]`，则把列 `stride` 乘 2 变成 `(3, 2)`。
3. **零拷贝广播（`expand`）**。假设有一个形状为 `(1, 3)` 的行向量 `v = [10, 20, 30]`，它的 `stride = (3, 1)`。调用 `e = v.expand(2, 3)` 把它扩成 2 行 3 列时，PyTorch **把第 0 维的步长设成了 `0`**，得到 `shape = (2, 3), stride = (0, 1)`！无论行号 `i_0` 是 `0` 还是 `1`，算出来都是 `i_0 × 0 + i_1 × 1 = i_1`，两行都指向完全相同的物理元素，**显存增量严格为 0**。但也正因如此，绝对不能对 `expand()` 出来的 `stride = 0` 张量做原地写入（如 `e += 1`），否则多个逻辑位置会同时踩写同一个物理地址，引发数据竞争和数值错乱。
4. **切分视图（`narrow`、`unbind`、`chunk`、`split`）**。全部只调整 `storage_offset` 和 `shape`，零拷贝切出子视图。

```mermaid
flowchart TD
    BASE["底层一维 Storage：[ 0, 1, 2, 3, 4, 5 ]"]

    V1["原张量 x：shape=(2,3), stride=(3,1), offset=0<br/>逻辑第 0 行=[0,1,2]，第 1 行=[3,4,5]"]
    V2["转置 y = x.T：shape=(3,2), stride=(1,3), offset=0<br/>y[2,1] = 0 + 2*1 + 1*3 = 5（零拷贝）"]
    V3["切片 z = x[:, 1:]：shape=(2,2), stride=(3,1), offset=1<br/>z[1,0] = 1 + 1*3 + 0*1 = 4（零拷贝）"]
    V4["广播 e = v.expand(2,3)：stride=(0,1)<br/>行号乘 0 反复读同一行，零显存增量，严禁原地写"]

    BASE --> V1
    BASE --> V2
    BASE --> V3
    BASE --> V4
```

*图 2　转置、切片与 `expand` 广播全部通过改写 `stride` 和 `storage_offset` 完成，底层物理字节保持零搬运。*

## 什么是真正的 Contiguous，为什么转置后的张量会破坏连续性

搞懂了 `stride`，`contiguous`（内存连续）就不再是一个玄学概念，而是一条冷冰冰的算术判据。

PyTorch 默认采用的连续标准是 **C 风格行主序（Row-Major）**。按逻辑顺序从左到右、从上到下遍历张量里的每一个元素时，它在底层一维数组里的物理地址必须**严格逐个加 1 连续前进，既不跳跃，也不折返**。

写成 `stride` 规则，对一个 \(d\) 维张量，从最内层（最右边）维度往外算，每个尺寸大于 1 的维度必须满足：

\[
\text{stride}_{d-1} = 1, \qquad \text{stride}_k = \prod_{m=k+1}^{d-1} \text{shape}_m \quad (\text{当 } \text{shape}_k > 1)
\]

拿刚才的两个张量一验就明白：

- 原张量 `x`（`shape=(2, 3), stride=(3, 1)`）：最右维步长是 `1`，第 0 维步长 `3` 刚好等于右边维度大小 `3`。按逻辑顺序 `(0,0) → (0,1) → (0,2) → (1,0) → (1,1) → (1,2)` 读下去，物理下标依次是 **`0, 1, 2, 3, 4, 5`**，完全连续，所以 `x.is_contiguous() == True`。
- 转置张量 `y = x.T`（`shape=(3, 2), stride=(1, 3)`）：按逻辑顺序 `(0,0) → (0,1) → (1,0) → (1,1) → (2,0) → (2,1)` 读下去，物理下标变成了 **`0, 3, 1, 4, 2, 5`**，来回跳跃，最右维步长是 `3` 而不是 `1`，所以 `y.is_contiguous() == False`。
- 切片张量 `z = x[:, 1:]`（`shape=(2, 2), stride=(3, 1)`）：虽然最右维步长是 `1`，但第 0 维步长是 `3` 而不是 `2`，读完第一行的 `1, 2` 要跳过物理位置 `3` 才到第二行的 `4, 5`，物理序列 `1, 2, 4, 5` 中间有空洞，所以 `z.is_contiguous() == False`。

这里有两个写框架代码时常会碰到的边界细节。第一，**长度为 1 的维度不影响连续性判断**。因为维度长度是 1 时下标永远只能取 `0`，`0 × stride` 恒为 0，所以 PyTorch 检查 `is_contiguous()` 时会直接忽略 `shape_k == 1` 的步长。第二，PyTorch 也支持 **Channels-Last（`NHWC`）** 等非行主序内存格式，这类张量用默认行主序问 `is_contiguous()` 会返回 `False`，但传参 `is_contiguous(memory_format=torch.channels_last)` 会返回 `True`。

再看调用 **`.contiguous()`** 时底层到底发生了什么：

- 如果张量已经连续，`.contiguous()` 什么都不做，直接返回原张量自己（零拷贝，同一个 `data_ptr()`）。
- 如果张量不连续（比如 `y = x.T`），`.contiguous()` 会**在 HBM 里新申请一块物理 `Storage`**，发射一个设备端重排拷贝 Kernel，按逻辑顺序把元素重新抄成 `[0, 3, 1, 4, 2, 5]`，返回一个与旧显存彻底断开的新张量（`stride = (2, 1)`）。

```mermaid
flowchart LR
    subgraph C1["连续张量 x：stride=(3,1)"]
        A1["逻辑遍历 -> 物理下标<br/>0 -> 1 -> 2 -> 3 -> 4 -> 5<br/>顺序贴合缓存行，合并访存满速"]
    end

    subgraph C2["非连续张量 y = x.T：stride=(1,3)"]
        A2["逻辑遍历 -> 物理下标<br/>0 -> 3 -> 1 -> 4 -> 2 -> 5<br/>跨步跳跃，is_contiguous()=False"]
    end

    subgraph C3["执行 y2 = y.contiguous()"]
        A3["在 HBM 新分配 24 字节 Storage<br/>启动拷贝核重排为 [0,3,1,4,2,5]<br/>stride=(2,1)，与原 x 彻底断联"]
    end

    C1 -. "transpose(0,1) 零拷贝" .-> C2
    C2 -->|"分配新显存 + HBM 读写拷贝"| C3
```

*图 3　连续张量、转置非连续张量与 `.contiguous()` 触发新显存重排拷贝的物理区别。*

## View 和 Reshape 到底差在哪，什么时候会悄悄触发 HBM 拷贝

理解了连续性之后，终于可以彻底纠偏网上流传最广的一条错误说法。

很多入门教程写着：“`.view()` 只能用在 `is_contiguous() == True` 的张量上，不连续就必须先 `.contiguous()`”。**这句话是不准确的。**

先给一个两行代码就能当场验证的反例：

```python
z = torch.arange(8).reshape(2, 4).transpose(0, 1)  # shape=(4, 2), stride=(1, 4)
print(z.is_contiguous())   # False
print(z.view(2, 2, 2))     # 成功！零拷贝，stride=(2, 1, 4)
print(z.view(8))           # 报错！RuntimeError
```

为什么同一个非连续张量 `z`，`.view(2, 2, 2)` 零拷贝直接成功，`.view(8)` 却当场崩溃？

答案就藏在开篇那条报错的括号里：`at least one dimension spans across two contiguous subspaces`（至少有一个目标维度横跨了两个不连续的子空间）。

判断 `.view()` 能不能成功的真正规则只有一条，**只有当被合并的几个旧维度彼此满足相邻连续关系（`stride[i] == shape[i+1] * stride[i+1]`），可以折叠成同一个恒定步长时，`.view()` 才能成立**。拆开单维（比如把 `shape=4, stride=1` 拆成 `(2, 2)` 配 `stride=(2, 1)`）从来不需要整张表连续，只要这一维内部步长均匀就能零拷贝切分；但执行 `z.view(8)` 时，它强行把第 0 维（`stride=1`）和第 1 维（`stride=4`）合并成一根 1D 轴，按逻辑展开的物理下标是 `0, 4, 1, 5, 2, 6, 3, 7`，相邻间隔在 `+4` 和 `-3` 之间反复横跳，根本找不到任何一个单一整数 `stride` 能表达这个序列，于是 `.view()` 拒绝执行。

对比之下，`.view()` 和 `.reshape()` 的真实差别非常干脆：

- `.view()` 守着零拷贝铁律，要么纯靠重算 `stride` 零拷贝成功并返回共享底层 `Storage` 的视图，要么直接抛 `RuntimeError` 报警，**绝不偷偷拷贝显存**。
- `.reshape()` 则是兜底黑盒，先尝试走 `.view()` 零拷贝返回视图，一旦跨了不连续子空间走不通，就**默默在后台执行一次 `.contiguous().view()`**，分配新显存、启动拷贝核，返回一个与原内存断联的副本。

```mermaid
flowchart TD
    IN["对张量调用变形操作"]
    CHK{"目标形状是否满足<br/>每个合并维度都在连续子空间内？"}

    IN --> CHK
    CHK -->|"是"| VIEW_OK["纯改写 shape 与 stride<br/>零拷贝，返回共享 Storage 的视图<br/>（view 与 reshape 行为一致）"]

    CHK -->|"否"| SPLIT{"调用的是 view 还是 reshape？"}
    SPLIT -->|"view()"| ERR["立即抛出 RuntimeError<br/>阻止静默性能退化与写入断联"]
    SPLIT -->|"reshape()"| COPY["静默触发 .contiguous() 分配新 HBM<br/>发射拷贝核重排数据，返回独立副本<br/>原张量共享关系被悄悄切断"]
```

*图 4　`.view()` 与 `.reshape()` 的底层执行分叉。`.reshape()` 最危险的地方不在于慢，而在于你无法从代码字面看出它到底返回了视图还是副本。*

在推理引擎源码里，`.reshape()` 的“有时是视图、有时是副本”非常危险。如果你以为自己拿到了 KV Cache 的视图并在上面做了原地写入（比如 `k_view.copy_(new_k)`），上游某天顺手加了一个 `transpose`，`.reshape()` 悄悄切成了拷贝分支，你的 `copy_` 就会全写进用完即扔的临时显存里，程序既不报错也不崩溃，只是推理精度突然雪崩。

## 为什么大模型推理引擎对 Stride 和连续性如此敏感

离开玩具矩阵，看四处真实的大模型推理热路径，你就会明白为什么顶级推理引擎（SGLang、vLLM、FlashAttention、DeepInfer）的源码里到处都在精打细算 `stride`。

### Attention 的 QKV 拆头、转置与免拷贝输出

标准多头注意力里，线性投影吐出的 Q 张量形状是 `[B, S, H]`（连续）。接着拆成多头 `.view(B, S, n_heads, head_dim)`，这是纯维度拆分，零拷贝。传统 PyTorch 写法紧接着调用 `.transpose(1, 2)` 变成 `[B, n_heads, S, head_dim]`，此时 Q 变成了非连续张量。

如果下游算子写得粗糙、强制要求输入必须连续，这里一记 `.contiguous()` 就会把整个 128K 序列的 Q、K、V 全部在 HBM 里翻抄一遍，吞吐直接掉一大截。现代融合核（FlashAttention、FlashMLA）的解法是**直接把 `q_stride_b, q_stride_s, q_stride_h` 作为标量参数传进 Kernel**，在片上读取时自己按步长寻址，全程免拷贝；更妙的是，FlashAttention 直接按 `[B, S, n_heads, head_dim]` 的布局把计算结果写回 HBM，这样最后合并多头调用 `.view(B, S, H)` 时，`n_heads` 和 `head_dim` 已经紧挨在最内层连续子空间里，又省掉了一趟昂贵的输出转置拷贝。

```mermaid
flowchart LR
    Q0["线性投影输出 Q<br/>[B, S, H]（连续）"]
    Q1["view(B, S, n_h, d)<br/>零拷贝拆分多头"]
    Q2["FlashAttention / MLA Kernel<br/>显式接收 stride 参数直接读取<br/>不调用 .contiguous() 拷贝 QKV"]
    Q3["Kernel 原生输出 [B, S, n_h, d]<br/>n_h 与 d 在最内层天然连续"]
    Q4["view(B, S, H)<br/>零拷贝合并多头送入 O_proj"]

    Q0 --> Q1 --> Q2 --> Q3 --> Q4
```

*图 5　现代注意力推理路径如何靠显式 `stride` 传参与原生 `[B, S, n_h, d]` 输出布局，把整条链路压成零额外拷贝。*

### 切片视图引发的几十 GB 显存“假泄漏”

因为切片视图共享整个父张量的 `UntypedStorage`，哪怕你只切下了一个 1 KB 的小尾巴，只要这个小切片变量还被 Python 字典、队列或闭包抓着不放，PyTorch 显存分配器就**绝对无法回收底层那块几十 GB 的完整 `Storage`**。在多轮对话状态缓存、投机解码草稿树保存或者日志采样钩子里，漏写一个 `.clone()` 切断对大缓冲区的引用，往往就是线上跑几个小时后莫名其妙 OOM 的真凶。

### 最内维 `stride == 1`、硬件合并访存与 mHC 零拷贝切片

GPU 上一个 Warp 的 32 条线程同时读显存时，只有当相邻线程访问的物理地址紧挨在一起（即最内维 **`stride == 1`**），硬件才能把 32 次读取合并成 1 次 128 字节缓存行事务（Coalesced Access）；一旦最内维步长变成大跨度跳跃，单次 Warp 读就会裂变成 32 次独立事务，有效带宽暴跌。

这也解释了我们在站内拆解 DeepInfer mHC 源码时看到的一处精妙细节。mHC 的四路残差干线形状是 `[n, 4, H]`（连续步长 `(4H, H, 1)`）。第 0 层启动时，代码直接切片取出第 0 路视图 `next_residual[:, 0, :]`，得到形状 `[n, H]`、步长 **`(4H, 1)`**。这个张量的 `is_contiguous()` 明明是 `False`（每行之间隔了 `3H` 的跨度），但它的**最内维步长依然严格等于 `1`**！所以 RMSNorm 核在每一行内部依然是 100% 连续的向量化合并读写，只需把行步长 `4H` 传进核里，完全不需要先做 `.contiguous()` 拷贝就能满速消费。

```mermaid
flowchart LR
    subgraph LEAK["陷阱 1：切片锁死整块大 Storage"]
        direction TB
        BIG["40 GB 临时大缓冲<br/>UntypedStorage"]
        SLICE["small = big[:1, :128]<br/>仅 256 字节视图，却死死拽住 40 GB 无法释放"]
        FIX["正确做法：small = big[:1, :128].clone()<br/>切出独立 256 B 显存，释放 40 GB"]
        BIG --> SLICE
        SLICE -. "加 clone() 断联" .-> FIX
    end

    subgraph STRIDE1["陷阱 2：非连续未必慢，关键看最内维 stride"]
        direction TB
        MHC["mHC 切片 next_residual[:, 0, :]<br/>shape=[n, H], stride=(4H, 1)<br/>is_contiguous()=False，但最内维 stride=1"]
        OK["行内仍是 128B 连续合并访存<br/>RMSNorm 直接传行步长 4H 零拷贝满速跑"]
        MHC --> OK
    end
```

*图 6　推理工程里的两个布局真相。小切片如果不 `.clone()` 会锁死几十 GB 显存；而像 mHC 那样只要最内维 `stride == 1`，非连续视图也能免拷贝跑满向量核。*

### CUDA Graph / ACL Graph 静态地址铁律与昇腾 `FRACTAL_NZ`

开启 CUDA Graph 或昇腾 ACL Graph 捕图重放时，整张计算图把每个 Kernel 的入参指针 `data_ptr()` 和 `stride` 全部焊死在静态图里。如果在图前准备阶段因为输入布局波动触发了 `.reshape()` 的隐式拷贝，就会产出不可预测的临时地址，直接违背静态图内存地址铁律。

到了昇腾 NPU 上，除了逻辑 `stride`，还得认识两道硬件物理布局约束。一是 Cube 矩阵核往往把权重存成 **16×16 分形块排布（`FRACTAL_NZ`）** 而非行主序 `ND`，这正是芯片内部的硬件级连续布局；二是 Vector Core 片上 UB 搬运要求严格 **32 字节行对齐**，比如 DeepInfer 在 950DT 上设计 SWA `StateBlock` 时，单 token 占 528 字节，特意取 `align_to = lcm(32, 528) = 1,056` 字节，确保外层 `stride(0)` 落在每个槽位上都天然满足 32 字节硬件对齐。

## 常用变形算子速查，哪些零拷贝、哪些会分配新显存

平时写算子或查源码，直接查下面这张表就能分清每个常用操作到底动没动显存：

| PyTorch 操作 | 是否分配新显存 / 拷贝数据 | 是否共享原 Storage | 输出是否保证行主序连续 | 工程使用要点 |
| :--- | :--- | :--- | :--- | :--- |
| `.view(...)` | 绝不拷贝（不兼容直接报错） | 是 | 视原张量而定 | 依赖原地修改或严禁隐式拷贝时的首选 |
| `.reshape(...)` | 兼容时零拷贝，不兼容时静默拷贝 | 不确定（可能共享也可能独立） | 拷贝后连续，视图时视原布局而定 | 严禁用于需要保证原地写回原缓存的路径 |
| `.transpose()` / `.permute()` | 绝不拷贝 | 是 | 通常变为非连续 | 配合支持 `stride` 的融合核直接消费 |
| 切片 `x[:, 1:]` / `narrow` | 绝不拷贝 | 是 | 多半变为非连续 | 长期保留小切片前务必 `.clone()` 防显存锁死 |
| `.expand(...)` | 绝不拷贝（对应维 `stride=0`） | 是 | 否（含 0 步长） | 仅限只读广播，绝对禁止原地修改 |
| `.repeat(...)` | 总是分配新显存并真实复制 | 否 | 是 | 内存开销按倍数增长，热路径慎用 |
| `.contiguous()` | 已连续时零拷贝，否则新分配拷贝 | 已连续时共享，否则断联 | 总是 `True` | 调用前先想清楚下游核是不是真的不能吃步长 |
| `.clone()` | 总是分配新显存并复制 | 否 | 保留原张量内存格式 | 切断切片引用或保护原缓冲区不被原地覆写 |
| `.squeeze()` / `.unsqueeze()` | 绝不拷贝 | 是 | 保持原连续性 | 增删长度为 1 的维度，不影响连续判定 |
| `.cat()` / `.stack()` | 总是分配新显存并拼接复制 | 否 | 是 | 循环里反复 `cat` 是经典显存碎片与带宽杀手 |

遇到形状和布局转换拿不准该调哪一个时，按下面这棵决策树走最稳：

```mermaid
flowchart TD
    Q1{"你是否要修改新张量并同步反映到原张量<br/>（如写 KV Cache / Graph 静态缓冲）？"}
    Q1 -->|"是"| A1["只用 .view() / 切片 / transpose<br/>严禁 .reshape()，不兼容立刻报错暴露问题"]
    Q1 -->|"否"| Q2{"只是为了把小切片长期保存下来<br/>以免拖住几十 GB 旧 Storage 吗？"}
    Q2 -->|"是"| A2["立刻调用 .clone() 切断旧引用"]
    Q2 -->|"否"| Q3{"下游算子（如 FlashAttention / Triton / TileLang）<br/>支持显式 stride 且最内维 stride == 1 吗？"}
    Q3 -->|"是"| A3["直接传非连续视图，省掉整块 HBM 拷贝"]
    Q3 -->|"否"| A4["显式调用 .contiguous() 后再 .view()<br/>让拷贝成本在代码里清晰可见"]
```

*图 7　推理代码里选择 `view`、`reshape`、`contiguous` 与 `clone` 的工程决策树。*

## 写推理代码时，守住这五条布局习惯

第一，**只要涉及原地写入（KV Cache 写入、Graph 静态输入填充、mHC 原地门控），一律写 `.view()` 而不用 `.reshape()`**。`.view()` 失败会当场抛异常帮你抓出布局 Bug，而 `.reshape()` 会默默把写操作吞进临时副本里，把低级错误拖成线上精度悬案。

第二，**怀疑两块张量有没有偷偷发生拷贝，直接比底层 `Storage` 指针**。在调试脚本里打印 `a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()`，再配合 `t.shape`、`t.stride()` 和 `t.storage_offset()`，一秒钟就能看清是不是零拷贝共享。

第三，**大张量切出来要长期留存的小切片，顺手补一个 `.clone()`**。特别是从大权重块、大 Prefill 激活或者大 KV 缓冲池里截出的一小段状态，切断对父 `Storage` 的引用才能让显存及时回到空闲池。

第四，**对 `expand()` 生成的广播张量保持只读敬畏**。只要 `0 in t.stride()`，多个逻辑元素就在共用同一块物理字节，任何原地算子（`add_`、`mul_`、`copy_`）都会引发未定义行为或静默算错；真要修改，改用 `.repeat()` 或显式先 `.clone()`。

第五，**写自定义 Triton / TileLang / Ascend 核之前，先确认最内维 `stride == 1` 和硬件行对齐**。很多时候算子跑不出理论带宽，不是算法不够巧，而是上游一个无心的 `transpose` 把最内维步长打碎了，或者行步长没对齐到 32 字节（昇腾 UB）与 128 字节（GPU 缓存行），让硬件合并访存彻底失效。

## 站内延伸阅读

- 想看 `Storage`、`allocated` 与 `reserved` 碎片怎么吃满 64 GB 单卡显存，看 [大模型推理显存手算指南：权重、KV Cache、激活值、Graph 池与 OOM 排查](llm-inference-memory-budget-guide.md)。
- 想深入理解最内维 `stride == 1` 为什么决定 GPU 的 128 字节合并访存和 32-Bank 冲突，看 [NVIDIA GPU 架构完全入门：SM、Warp、Tensor Core、HBM/SRAM 与 NVLink 到底怎么协同工作？](nvidia-gpu-architecture-primer.md)。
- 想看清为什么减少一次 `.contiguous()` 拷贝就能省下成百上千微秒 HBM 往返，看 [算子融合与手写 Kernel 入门：从 PyTorch Eager 到 torch.compile、Triton 与 Ascend C](operator-fusion-and-custom-kernel-primer.md)。
- 想看懂 CUDA Graph / ACL Graph 为什么死磕静态显存地址，看 [什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？](what-is-cuda-graph-and-acl-graph.md)。
- 想看昇腾 NPU 上的 `FRACTAL_NZ` 分形格式与 UB 32 字节对齐实战，看 [TileLang 入门：为什么新一代算子 DSL 能在 NVIDIA GPU 和昇腾 NPU 上一套写法通吃？](tilelang-gpu-npu-dsl-primer.md)。
- 想沿着一次真实 Decode 追踪 Tensor、KV Cache 与元数据视图怎么流过整个推理引擎，看 [从一次 Decode 读懂 SGLang：Tensor、缓存与下一枚 Token](sglang-decode-source-reading-primer.md)。

# 多模态大模型（VLM）推理入门：一张图怎么变成 Token、ViT 为什么拖慢首字，以及 E/P/D 分离架构

很多团队把纯文本大模型集群调顺之后，第一次上线带图业务（文档 OCR、商品审核、桌面截图 CUA）都会遇到一个反直觉的现象：明明模型总参数几乎没变，视觉编码器只占不到 5% 的权重，可一旦请求里混进几张高清截图，整台机器不仅首字延迟（TTFT）突然飙升，连同批正在吐字的纯文本用户也会跟着卡出明显的延迟毛刺。

背后的原因并不复杂。纯文本模型只管处理一维整数序列，而多模态大模型（Vision-Language Model，简称 VLM）在语言模型前面硬接了一条完全不同性格的流水线：像素解码、动态切图、双向视觉编码、空间压缩和占位符融合。把这条链路的账算清楚，后面再看 AnyRes、原生动态分辨率、多模态缓存和 E/P/D 分离，每一项设计都能对上号。

下面拿一张最常见的 `1920 × 1080` 桌面截图贯穿全文，沿着一次图文请求在 SGLang 等现代推理引擎里的真实执行路径，把多模态推理从像素到三层解耦一次拆透。

<details markdown="1">
<summary>源码基线与核对范围</summary>

本文涉及的多模态占位符替换、BLAKE3 内容指纹、AnyRes 动态分块、DeepSeek-V4.1 原生动态分辨率缩放与 E/P/D 分离启动参数，均核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14` 的 `python/sglang/srt/managers/mm_utils.py`、`python/sglang/srt/multimodal/internvl_utils.py`、`python/sglang/srt/multimodal/deepseek_v41_image_processing.py`、`python/sglang/srt/multimodal/cache/digest.py`、`python/sglang/srt/mem_cache/embedding_cache_controller.py` 以及 `docs/docs/advanced_features/epd_disaggregation.mdx`。

</details>

## 一张图片怎么变成大模型能读的 Token

大语言模型本身并不认识 JPEG 字节流，它的第 0 层 Transformer 只接受一个二维浮点矩阵 `inputs_embeds`，形状是 `[序列长度, hidden_size]`。纯文本请求里，每个整数 Token ID 去词表里查一行，拼出这个矩阵；带图请求里，引擎要先把图片变成一串同维度的视觉向量，再按原位置嵌进文本序列。

整个转换分五步走完。

第一步是在 CPU（或专用 GPU 预处理器）上把网络下载或 Base64 传来的 PNG/JPEG 解码成 RGB 像素张量 `[H, W, 3]`，缩放到目标分辨率并做均值方差归一化。第二步叫 **Patchify**，用一个步长等于卷积核大小的二维卷积（最常见 `14 × 14` 或 `16 × 16` 像素为一格），把整张图切成若干小方格，每个小方格直接投影成一根 `D_v` 维的向量。

第三步是把这些 Patch 向量送进 **视觉编码器（Vision Transformer，简称 ViT）**。和语言模型逐字往后看不同，图像没有“从左到右的因果顺序”，ViT 内部跑的是**双向注意力**，所有 Patch 在每一层互相看。也因为它是双向的、一次整图算完就结束，ViT 根本没有 KV Cache，也不存在 Decode 阶段。

第四步是 **空间压缩与对齐（Projector / Spatial Merger）**。直接把原始 Patch 喂给语言模型太长了：一张 `1920 × 1080` 截图按 `14 × 14` 切块，大约会切出 `138 × 78 = 10,764` 个 Patch。如果原样塞进 LLM，发 5 张截图就吃掉 5 万上下文。所以主流 VLM 都会在 ViT 出口加一层空间合并器，把相邻 `2 × 2`（4 个压 1 个）或 `3 × 3`（9 个压 1 个）Patch 拼在一起过两层 MLP，一边把视觉 Token 数砍到 1/4 或 1/9，一边把通道维度从 `D_v`（如 1024 或 1152）对齐到语言模型的 `hidden_size`（如 3584 或 5120）。

第五步是 **占位符原地替换（Scatter）**。在分词阶段，Chat Template 会按这张图算出的视觉 Token 数量 `N_img`，在 `input_ids` 里先塞进连续 `N_img` 个相同的图像占位符 ID（比如 Qwen 的 `<|image_pad|>` 或 DeepSeek-V4.1 的 `129264`）。语言模型拿到文本查表后的 `inputs_embeds` 后，在 `embed_mm_inputs`（`mm_utils.py` L386–470）里根据占位符掩码，把这 `N_img` 个槽位原地替换成刚算出来的视觉向量。从这一刻起，图片和文字在后面的几十层 Transformer 里就完全等价了，一起进 Prefill、一起写 KV Cache、一起参与后续 Decode 注意力。

![一张图片变成大模型输入向量的五步管线](../../assets/vlm-multimodal-inference-primer/01-image-to-token-pipeline.svg)

## 任意分辨率怎么切，AnyRes 和原生动态分辨率差在哪

理解了“Patch 切块 + 空间压缩”之后，紧接着就会撞上一个现实问题：用户发来的图五花八门，有 `1920 × 1080` 的横屏截图，有 `800 × 4000` 的手机长账单，也有 `300 × 300` 的小图标。如果像早年多模态模型那样全部硬缩成 `336 × 336` 或 `448 × 448` 的正方形，1080p 屏幕里的代码小字会被压成一团马赛克，OCR 和桌面点击根本没法用。

为了让模型既看得清高分辨率小字、又不至于把 Token 数吹爆，业界演化出了两代主流动态分辨率路线。我们拿同一张 `1920 × 1080` 桌面截图把三代方案各手算一遍，差异一目了然。

### 动态分块 AnyRes（InternVL3 / LLaVA-NeXT）

AnyRes 的思路很像拼瓷砖：既然现有的 ViT 权重最擅长吃固定大小的正方形（比如 `448 × 448`），那就别硬缩整张图，而是把原图按最接近的长宽比切成几块 `448 × 448` 的小图，全部独立送进 ViT，最后再补一张整图缩成的 `448 × 448` 缩略图提供全局视野。

看 SGLang 里 InternVL3 的真实实现 `dynamic_preprocess`（`internvl_utils.py` L46–94）：它先在允许的块数范围 `[min_num, max_num]`（常见最多 12 块）里枚举所有 `(i, j)` 网格比例，挑出和原图长宽比 `1920 / 1080 = 1.78` 最贴近的方案（比如 `4 × 2` 共 8 块，拼成 `1792 × 896`），裁剪成 8 张 `448 × 448` 子图，再加 1 张全局缩略图，一共 **9 块**。

每块 `448 × 448` 按 `14 × 14` 切出 `32 × 32 = 1,024` 个 Patch，经过 `2 × 2` Pixel Shuffle 压成 **256 个视觉 Token**。9 块加起来，这张 1080p 截图一共消耗：

\[
(4 \times 2 + 1) \times 256 = \mathbf{2,304\text{ 个视觉 Token}}
\]

AnyRes 对推理引擎有一个天然好处：不管原图多奇怪，进 ViT 的每一块都是规整的 `[B_tiles, 3, 448, 448]`，非常容易把多张图的所有分块拼成一个规则大 Batch，甚至可以像 SGLang 的 `internvl_vit_cuda_graph_runner.py` 那样按块数分桶录进 CUDA Graph。它的短板同样明显：一刀切开的边界容易把跨块文字或图标割裂，外加多算一张全局缩略图，在超宽或超长图上会白白多出一截填充像素。

### 原生动态分辨率 NaViT（Qwen2.5-VL / Qwen3-VL / DeepSeek-V4.1-Flash）

2025 到 2026 年的新一代 VLM 普遍转向了 **原生动态分辨率（Native Dynamic Resolution）**：不再把图硬切成方砖，而是直接按原图比例缩放到有效步长的整数倍，原封不动送进支持任意长宽的 ViT，同时用 **2D RoPE / M-RoPE（多模态旋转位置编码）** 给每个 Patch 标出精确的 `(行, 列)` 甚至视频时间戳 `(t, h, w)` 坐标。为了防止超大图把 ViT 双向注意力的 \(O(N^2)\) 计算量撑爆，像 Qwen2.5-VL 还在 ViT 绝大多数层里改用了局部窗口注意力（Window Attention），只在少数全注意力层做全图交互。

同样是这张 `1920 × 1080` 截图，不同原生动态分辨率模型的 Token 账单差别很大。

Qwen2.5-VL 和 Qwen3-VL 采用 `14 × 14` Patch 配 `2 × 2` 空间合并，有效像素步长是 `28 × 28`。把 `1920 × 1080` 对齐到 28 的整数倍得到 `1904 × 1092`，网格是 `68 × 39`，只要没触及 `max_pixels` 上限，就会直接产出 `68 × 39 =` **2,652 个视觉 Token**。

DeepSeek-V4.1-Flash 的做法更激进。对照 `deepseek_v41_image_processing.py`（L25–67），它采用 `14 × 14` Patch 配 `3 × 3` 下采样，有效步长扩大到 `42 × 42`，且硬性设了单图上限 `max_image_tokens = 1024`。`solve_resize_ratio` 会自动按原图比例缩小到不超上限的最大尺寸，再按 `[IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END]` 逐行加换行标记拼进序列（总 Token 数为 `n_h × (n_w + 1) + 2`）。按 `16:9` 算下来落在 `41 × 23` 网格，总计 **968 个视觉 Token**，不到 Qwen 默认档的一半。

![同一张 1920x1080 屏幕截图在三代分辨率方案下的切分与 Token 数量对比](../../assets/vlm-multimodal-inference-primer/02-fixed-vs-anyres-vs-navit.svg)

这也解释了一个线上常见坑：同样叫“发一张 1080p 截图”，不同模型、不同 `max_pixels` 配置下，消耗的视觉 Token 可以从几百个直接跳到三四千个。如果客户端传了 10 张未压缩的 4K 手机长图，又没在服务端配像素上限，单条请求轻轻松松就能吃掉几万上下文。

## 为什么塞几张图进来，整个推理服务都会抖动

理解了一张图背后藏着上千个 Token 和一整趟 ViT 前向，再回头看开头那个现象：为什么混部集群一进高清图，整台机器的延迟就会剧烈抖动？拆开看，一共有四处瓶颈叠加在一起。

### CPU 图片下载、解码与缩放卡在 GPU 之前

纯文本请求在 CPU 上只要做一次轻量的 BPE 分词，耗时通常在亚毫秒级。多模态请求不一样：如果业务传的是 URL 或 Base64 大图，Tokenizer 进程要先拉图、JPEG/PNG 软解码、PIL 双三次插值缩放、再转浮点做归一化，高分辨率多图动辄花掉几十到上百毫秒 CPU 时间。高并发下如果全部挤在同一个 Python 异步事件循环里，GPU 还没拿到张量，网关和调度前段就已经堵死。这也是为什么生产引擎都在把图像预处理从主进程剥离，要么用 Rust 多线程加速（如 SGLang 里的 `image_processing_rust.py`），要么直接把 Resize 和 Normalize 搬到 GPU 上算（SGLang 提供 `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1`）。

### ViT 占满 SM 却无法像文本那样细粒度 Chunk

在纯文本服务里，我们靠 Chunked Prefill 把长输入切成 512 或 2048 Token 的小块，插在每步 Decode 之间平滑消化，保证在线用户的吐字间隔（ITL）稳如直线。可 ViT 跑的是全图双向注意力，单张图必须一次性跑完几十层编码器，很难像因果注意力那样任意切半插队。混部在同一张卡上时，只要突然进来一个带 4 张高清图的请求，几十毫秒的 ViT 计算加上紧随其后的几千个视觉 Token Prefill 会直接把 SM 吃满，同批正在平稳吐字的纯文本请求只能干等，ITL 曲线立刻拉出一根刺眼的尖刺。

![多模态请求在混部 GPU 上造成的 CPU 预处理阻塞与 ViT 干扰时间线](../../assets/vlm-multimodal-inference-primer/03-vit-monolithic-bottleneck-timeline.svg)

### 原生动态分辨率让 ViT 变长合批和入图变难

纯文本靠 PagedAttention 和 varlen FlashAttention 早已把变长批处理玩熟了，但原生动态分辨率 VLM 把“变长”也带进了视觉编码器。同一批 4 个请求，第一张图 256 Token，第二张图 968 Token，第三张图 2,652 Token，空间窗口和二维 RoPE 坐标各不相同。ViT 必须走 `cu_seqlens` 变长 Attention 才能避免大面积 Padding 浪费，而一旦输入形状随图而变，传统静态形状的 CUDA Graph 很难直接覆盖所有组合，小批量发射开销就更容易冒头。

### 小 ViT 和大 LLM 的并行切分完全错配

语言模型主干动辄 70B 到 763B，线上必须开 TP8 或 EP8 才能装进显存；可视觉编码器通常只有 0.4B 到 6B（比如 DeepSeek-V4.1-Flash 的 32 层 ViT 只有 0.41B）。把一个几百兆参数的 ViT 硬跟着大语言模型一起切 TP8，每层算完微小的矩阵乘都要跨 8 张卡跑一轮 AllReduce，通信等待比计算本身还慢；可如果只把 ViT 放单卡算，剩下 7 张昂贵的大卡就在旁边白白空等。这种“头小身大”的结构错配，在混部模式下几乎无解。

## 多模态前缀缓存怎么避开占位符撞车，以及视觉 Embedding 缓存

多模态请求这么贵，最直接的省钱省时办法当然是缓存。但多模态缓存藏着一个新手极易踩中的大坑，而且需要分清**两层完全不同的缓存**。

### LLM 侧 KV 前缀缓存如何靠内容指纹避开撞车

回顾第一节：分词之后，图片在 `input_ids` 里只是一串重复的占位符 ID。假设请求 A 发了一张猫的照片（占 1,024 个 `<|image_pad|>`），请求 B 发了一张报销发票（也占 1,024 个 `<|image_pad|>`），文字提示都是“请描述这张图”。如果把原始 `input_ids` 直接丢进 RadixCache 做前缀树匹配，树节点看到的整数序列一模一样，请求 B 就会错误命中猫的 KV Cache，对着发票胡说八道。

SGLang 的解法非常干净，分两步配合（`digest.py` 与 `mm_utils.py` L199–232）：

1. 先用 **BLAKE3-256** 对每张图片的内容算一个强指纹 `mm_hash`（同时纳入像素字节、宽高、色彩模式、dtype 和 shape，但刻意忽略内存 stride 和所在设备，保证跨 CPU/GPU 传输后指纹不变），再映射成一个唯一的 64 位整数 `pad_value`。
2. 在送进 RadixCache 匹配之前，`pad_mm_tokens` 会把 `input_ids` 里那一段通用占位符，按偏移替换成这张图专属的 `pad_value` 序列。

这样一来，猫图和发票的 `pad_value` 截然不同，绝不会误命中；而在多轮看图追问，或者 CUA 桌面操作“把前面 10 轮历史截图一并带入第 11 轮”的场景里，前文文本加上历史图片的 `pad_value` 完全一致，RadixCache 直接命中整段 LLM KV Cache，**既跳过 ViT 编码，又跳过 LLM Prefill**，收益最大。

### Encoder 侧视觉 Embedding 缓存怎么在文字变化时省掉 ViT

不过 KV 前缀缓存有一个硬前提：图片**前面的文字前缀必须完全一致**。在很多真实业务里这个条件不成立。比如电商平台先用系统提示 A 对商品图 X 做违禁审核，1 分钟后又用系统提示 B 对同一张商品图 X 抽价格标签；或者几十个用户拿着不同的问题去问知识库里同一张架构图。前缀文本变了，LLM 侧的 KV Cache 必然没法复用。

这时候就需要第二层缓存，也就是 **Encoder 级视觉 Embedding 缓存**。因为 ViT 编码只取决于图片本身、完全不看后面的文本，只要把算好的 `[N_img, D_llm]` 视觉特征按 `mm_hash` 存进共享缓存池（比如 SGLang 通过 `--enable-mm-global-cache` 接入 Mooncake 全局存储，详见 `embedding_cache_controller.py`），后续任何请求只要发了同一张图，不管配什么文字提示，Encoder 直接按指纹把算好的视觉向量取出来，整趟 ViT 前向直接跳过。

![多模态推理双层缓存机制对比图](../../assets/vlm-multimodal-inference-primer/04-multimodal-two-level-cache.svg)

把两层缓存摆在一起对照，职责非常清晰：

| 对比维度 | 第一层：LLM KV 前缀缓存（RadixCache） | 第二层：视觉 Embedding 缓存（如 Mooncake） |
| --- | --- | --- |
| 命中条件 | 前文文本 Token + 图片内容完全一致 | 只要图片内容 `mm_hash` 一致，与文字提示无关 |
| 存的是什么 | LLM 全部层的历史 KV Cache | ViT + Projector 产出的 `[N_img, D_llm]` 特征向量 |
| 省掉哪段算力 | **跳过 ViT + 跳过 LLM Prefill** | **跳过 ViT 编码**（LLM Prefill 仍需按新文本重算） |
| 典型适用场景 | 同图多轮追问、CUA 连续截图对话 | 电商商品图库、固定文档/UI 模板多任务分析 |

## E/P/D 分离架构是怎么把视觉编码拆出去的

缓存解决的是“重复图不算第二遍”，可面对源源不断的新图片、多图文档和视频抽帧，怎么根治前面说的“ViT 卡死 Decode”和“小 ViT 绑在大 TP8 节点上”这两个结构性矛盾？答案就是从两层 **P/D 分离** 再往前走一步，拆成 **E/P/D 三层分离（Encode - Prefill - Decode Disaggregation）**。

只做 P/D 分离时，Decode 节点的 ITL 确实被保护起来了，但 ViT 依然绑在 Prefill 节点上。一旦图文比例上升，Prefill 节点既要背着几百 GB 的大语言模型权重，又要扛暴涨的图像编码，想加视觉算力只能整机扩容昂贵的 8 卡 P 节点。

E/P/D 分离把最轻巧、最异构的视觉编码（E）从语言模型（P/D）里彻底剥离出来。

E 节点（Encode Pool）只加载 0.4B–6B 的视觉编码器和预处理器，完全不背几百 GB 的 LLM 权重。它可以跑在性价比高得多的中小卡甚至异构卡上，不切大 TP，直接按图片 QPS 独立水平扩缩容，并挂载全局视觉 Embedding 缓存。

P 节点（Prefill Pool）以纯语言模式运行，接收文本 Token 和 E 节点发来的视觉 Embedding，原地替换进 `inputs_embeds`，专心把长上下文 Prefill 算力打满。D 节点（Decode Pool）从 P 节点接过 KV Cache，专注高并发大 Batch 稳态吐字，彻底和图片编码绝缘。

![多模态推理全混部、仅 P/D 分离与 E/P/D 三层解耦架构对比图](../../assets/vlm-multimodal-inference-primer/05-colocated-vs-pd-vs-epd-architecture.svg)

很多新手看到这里会立刻冒出一个很实际的问题：把 E 和 P 拆到不同机器上，跨机传视觉特征向量，网络带宽扛得住吗？直接拿数字手算一笔账就知道为什么 E/P/D 在工程上非常划算。

以一张占 `1,024` 个视觉 Token 的高清图为例，假设语言模型隐藏维度 `hidden_size = 5,120`，精度 BF16（每元素 2 字节），需要从 E 传给 P 的视觉 Embedding 体积只有：

\[
1,024 \times 5,120 \times 2\text{ B} = 10,485,760\text{ B} = \mathbf{10.0\text{ MiB}}
\]

注意它只有**一层**特征向量，不像 P→D 传 KV Cache 那样要乘以 40 到 80 层。拿 `10 MiB` 除一下真实网络带宽就很清楚：走 **100 Gbps RDMA（有效吞吐约 12 GB/s）** 传输耗时只有 **`~0.8 ms`**，和动辄 20–80 ms 的 ViT 编码相比几乎可以忽略；走 **普通 10 Gbps TCP / ZMQ（有效吞吐约 1 GB/s）** 单图约 **`10 ms`**，轻度单图场景尚可接受，但一次传 10 张高清图就会多出 100 ms 网络开销。

对照 SGLang 官方 E/P/D 文档（`epd_disaggregation.mdx`），这套机制已经非常直接：E 节点加 `--encoder-only` 启动，P/D 侧加 `--language-only --encoder-urls ...` 挂载多个 E 节点做负载均衡，传输后端通过 `--encoder-transfer-backend` 在 `zmq_to_scheduler`（默认）、`zmq_to_tokenizer` 和 `mooncake`（RDMA / 跨卡直拷）之间切换，跨实例 Embedding 复用再叠加 `--enable-mm-global-cache` 即可。

```mermaid
sequenceDiagram
    participant U as 客户端请求（文本 + 图片）
    participant E as E 节点 (--encoder-only)
    participant C as Mooncake 全局缓存
    participant P as P 节点 (--language-only)
    participant D as D 节点 (Decode)
    U->>E: 发送图片数据，计算 BLAKE3 mm_hash
    E->>C: 查询视觉 Embedding 缓存
    alt 缓存命中
        C-->>E: 直接返回 [N_img, D_llm] 向量（跳过 ViT）
    else 缓存未命中
        E->>E: CPU/GPU 预处理 + ViT 双向编码 + Projector
        E-->>C: 后台异步写入全局 Embedding 缓存
    end
    E->>P: ZMQ 或 Mooncake RDMA 发送 10 MiB 视觉 Embedding
    P->>P: Scatter 融合文本与视觉向量，完成 LLM Prefill
    P->>D: 传输 KV Cache
    D-->>U: 流式稳态 Decode 输出
```

不过架构没有免费的午餐。如果你的业务 90% 以上都是纯文本、偶尔夹带一张小图，拆成 E/P/D 反而会因为多了一跳跨节点调度和传输，把单请求首字延迟拉高一点。只有在多图文档、视频抽帧、高频 CUA 截图等视觉算力明显吃紧、或者需要把便宜卡拿来扛图片编码时，E/P/D 带来的 6×–8× 高并发 TTFT 改善和独立扩缩容红利才会真正跑出来。

## 线上部署多模态模型的五条实用建议

把多模态服务真正搬到生产机房，按下面五条抓重点，能避开绝大多数线上事故：

1. 一定给服务端配好 `max_pixels` 或 `max_image_tokens` 护栏。客户端随时可能传进来一张未压缩的 4K 竖屏长图，没有像素封顶，单条请求就会瞬间膨胀出上万视觉 Token，把整台机器的 KV Pool 和显存激活一起顶爆。
2. 压测时先单独看 CPU 预处理占了多少毫秒。如果图片拉取、JPEG 解码和 Resize 已经超过 15–20 ms，先把预处理迁到独立异步进程池或开启 GPU 预处理（如 `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1`），别急着给 GPU 加卡。
3. 按业务的图片复用特征选缓存，不要两手空空裸跑。同图多轮追问或 CUA 历史截图循环，确保 RadixCache 正常命中且不要在请求间随意改动系统提示词；如果是电商图库、固定表单这类“同一张图配不同提示词”的流量，直接上 Encoder 级全局 Embedding 缓存（`--enable-mm-global-cache`）。
4. 监控大盘把 TTFT 拆成四段独立打点：`preprocess_ms`（下载解码缩放）、`vit_ms`（视觉编码）、`transfer_ms`（E→P 特征传输）和 `llm_prefill_ms`（语言模型 Prefill）。四段分别对应 CPU、E 节点、网络和 P 节点，拆开看一眼就知道该扩容哪一层。
5. 架构按负载演进，不要一步到位堆复杂度。低图文占比先全混部配好像素护栏；需要稳住纯文本 ITL 再上 P/D 分离；等 P 节点监控里 `vit_ms` 占比持续冲高、或者图片 QPS 波动剧烈时，再拆独立 E 节点并把 E→P 传输从 ZMQ 切到 Mooncake RDMA。

![多模态推理 TTFT 四段拆解与部署架构选型指南](../../assets/vlm-multimodal-inference-primer/06-vlm-ttft-breakdown-and-decision-map.svg)

## 延伸阅读

想把本文涉及的周边机制继续往下读，可以接着看站内这几篇：

- 文本侧怎么从句子变成 `input_ids` 以及前缀缓存为何敏感：[Tokenization、Chat Template 与词表入门：一句话是怎么变成 Tensor 的，为什么错一个换行符就能废掉前缀缓存？](tokenization-chat-template-and-vocab-primer.md)。
- 深入理解 LLM 侧 KV Cache、RadixCache 与 P/D 分离：[什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md) 和 [什么是 PD 分离（Prefill-Decode Disaggregation）？为什么大模型推理要把首字和生成拆开部署](../sglang/what-is-pd-disaggregation.md)。
- 深入 E→P 与 P→D 背后的高速网络传输原理：[大模型跨机高速网络入门：RDMA、RoCEv2、UDMA 与单边 GET 怎么让 KV 和专家权重绕过 CPU 直飞对端显存](../distributed/rdma-roce-udma-high-speed-network-primer.md)。
- 看一个真实 2026 多模态旗舰模型的原生 ViT + 1024 上限 + E/P/D 实战案例：[读懂 DeepSeek-V4.1-Flash-1214：比上一版 1017 强在哪、处在什么梯队，以及 V4.1 架构原理解析](deepseek-v41-flash-1214-architecture-deep-dive.md) 和 [DeepSeek-V4.1-Flash 线上部署 Q&A 拆解：E/P/D 架构、3FS 缓存与集群调度](../performance/deepseek-production-inference-deployment-qa-explained.md)。

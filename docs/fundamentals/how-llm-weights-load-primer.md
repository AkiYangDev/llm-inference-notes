# 大模型是怎么加载起来的？从 config.json、Safetensors 到多卡权重分片

`ls` 一眼一个 671B 参数的开源大模型目录，里面躺着 1 个 `config.json`、1 个 `model.safetensors.index.json`、几个分词器文件，还有 160 多个、每个四五 GB、加起来近 700 GB（FP8）甚至 1.3 TB（BF16）的 `.safetensors` 文件。敲下启动命令后，8 张甚至 16 张单卡显存只有 64 GB 或 80 GB 的 GPU / NPU，居然能在几十秒到几分钟内把这头庞然大物稳稳装进显存，还自动切好了张量并行与专家并行分片。

很多人以为“加载模型”就是 `torch.load()` 一股脑读进内存再 `.to("cuda")`。真这么干，671B 模型第一步就会把主机内存直接撑爆，更别提塞进单张 80 GB 显存卡里。现代推理引擎（SGLang、vLLM）启动模型时走的是一条完全不同的流水线，先读几 KB 的 `config.json` 在各张卡上直接搭出“已经切好片”的空权重骨架，再靠 Safetensors 的二进制头按需只读本卡要的那一小片，边读边把分离的 Q/K/V 权重拼进融合矩阵，最后做完硬件专属布局重排，才把剩下的 HBM 划给 KV Cache。

## 打开一个权重目录，每个文件各自管什么

拿到一个标准的 Hugging Face 或 ModelScope 模型仓库目录，核心文件其实就四类，各管一摊事：

- `config.json` 是整座模型的建筑蓝图。它只有几 KB，记录着 `architectures`（例如 `DeepseekV3ForCausalLM` 或 `Qwen3MoeForCausalLM`）、隐藏维度 `hidden_size`、层数 `num_hidden_layers`、注意力头数、路由专家数、默认精度 `torch_dtype`、RoPE 缩放参数以及量化配置 `quantization_config`。引擎启动第一步就是读它，靠 `architectures` 字段去内部注册表（ModelRegistry）里找到对应的 Python 模型类。
- `tokenizer.json` 与 `tokenizer_config.json` 管词表和对话模板。它们只交给宿主机上的 `TokenizerManager` 进程消费，全程不碰 GPU / NPU 显存。
- `model.safetensors.index.json` 是跨分片的查表目录。671B 权重不会塞进一个 700 GB 的巨型文件（单文件过大既不利于断点续传，也无法并发读写），而是切成 160 多个、每个 4 到 5 GB 的分片。这个 JSON 索引清清楚楚写着每一条权重名字（比如 `model.layers.12.self_attn.q_a_proj.weight`）究竟住在第几个 `.safetensors` 文件里，以及整套权重的总字节数 `total_size`。
- `model-00001-of-00163.safetensors` 到 `model-00163-of-00163.safetensors` 才是真正的权重二进制实体。

从敲下 `launch_server` 到服务打印出 `Ready to serve`，整条启动流水线一共走过六道关卡：

```mermaid
flowchart LR
    S1["1 读 config.json<br/>匹配 ModelRegistry 模型类<br/>解析并行与量化配置"]
    S2["2 建多卡空壳骨架<br/>按 TP / PP / EP 直接申请<br/>本卡 1/N 尺寸的未初始化参数"]
    S3["3 流式扫 Safetensors<br/>按偏移只读所需切片<br/>边读边拼 QKV 与筛选专家"]
    S4["4 权重后处理重排<br/>在线量化 / Marlin 交错<br/>昇腾 ND 转 FRACTAL_NZ"]
    S5["5 显存摸底与切池<br/>Dummy Forward 测峰值激活<br/>剩余 HBM 全部划给 KV Cache"]
    S6["6 捕图与冷编译<br/>CUDA / ACL Graph 捕获各档<br/>Triton / TileLang 编译就绪"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

*图 1　现代推理引擎加载千亿模型的六阶段全链路。真正读磁盘只占其中第三步，后面还有重排、建池、捕图与编译三道耗时大关。*

## 为什么业界抛弃了 .bin（Pickle），全面转向 Safetensors

早年的 PyTorch 模型权重大多存成 `pytorch_model.bin`，底层用的是 Python 自带的 **`pickle` 序列化加 ZIP 打包**。大模型参数量冲上百亿、千亿后，`.bin` 格式暴露出三个致命硬伤：

第一是安全漏洞。`pickle` 反序列化本质是在跑一台小型栈虚拟机，恶意权重文件里可以夹带任意系统命令，`torch.load()` 一执行就直接中招。

第二是无法按需零拷贝读取。因为张量对象被打包序列化在文件里，哪怕 Rank 3 只需要第 12 层的 1/8 权重，`torch.load()` 也必须把整个分片完整反序列化进 CPU 内存（内存峰值冲到分片体积的 2 倍以上），再挑出需要的张量拷到显存。

第三是单线程反序列化极慢，加载几百 GB 权重光 CPU 解包就要耗掉几分钟。

Hugging Face 推出的 **Safetensors** 格式把文件结构砍到极致简单，整个 `.safetensors` 文件从头到尾只有三段：

1. **最开头 8 字节**。一个 64 位无符号小端整数（`uint64`），只记一个数字 `N`，代表紧随其后的 JSON 头有多少字节。
2. **接下来的 `N` 字节**。一段标准 UTF-8 编码的 JSON 元数据头，列出这个分片里所有张量的名字、`dtype`、`shape`，以及最核心的 **`data_offsets: [begin, end]`**（该张量原始字节相对数据区起点的精确起止偏移）。
3. **文件剩余全部字节**。所有张量的原始二进制字节按行主序紧挨着平铺，**零压缩、零序列化壳、零可执行代码**。

```mermaid
flowchart LR
    subgraph FILE["单个 .safetensors 文件的物理字节排布"]
        direction LR
        H1["前 8 字节 (uint64)<br/>记录 JSON 头长度 N"]
        H2["接下来 N 字节 (UTF-8 JSON)<br/>记录每个张量的 dtype / shape<br/>与精确字节区间 [begin, end]"]
        DATA["原始二进制数据区（Raw Bytes）<br/>所有张量平铺紧挨，零压缩零序列化"]
        H1 --- H2 --- DATA
    end

    READER["Rank 2 权重加载器<br/>先读开头几 KB JSON 头查表<br/>通过 mmap / pread 直接定位 [begin, end]<br/>跳过无关张量，零反序列化开销"]

    H2 -. "O(1) 查出精确偏移" .-> READER
    DATA -->|"精准切片读取"| READER
```

*图 2　Safetensors 的三段式极简二进制布局。只读开头几 KB 元数据就能精准算出任意张量的物理字节位置，实现安全且零反序列化的按需读取。*

这个三段式设计直接带来两个立竿见影的工程收益。一是完全杜绝任意代码执行，解析器只读 JSON 和纯字节；二是支持操作系统级 **`mmap` 内存映射与局部切片读取**（`safe_open(..., framework="pt").get_slice(name)`），打开文件时几乎不占物理内存，真正切哪一块才把对应几 MB 磁盘页拉进来，彻底告别“先把整份 700 GB 模型塞进 CPU 内存再分片”的噩梦。

## 怎么在不撑爆显存的前提下，先建空壳再分片装填

新手读到这儿通常会冒出一个最核心的问题，如果模型总权重有 700 GB、单卡只有 80 GB，初始化 `nn.Module` 的时候难道不会先在卡上建出一个 700 GB 的完整模型直接 OOM 吗？

答案藏在 SGLang 和 vLLM 共同采用的**先建分布式空壳、再流式切片装填**机制里（对应 SGLang `loader.py` 中 `DefaultModelLoader.load_model` 的核心路径）。

### 直接按本卡分片尺寸建未初始化空壳

在加载任何权重之前，推理引擎已经完成了分布式进程组初始化，每个 Worker 进程都清楚自己的全局角色（`tp_rank`、`pp_rank`、`ep_rank`）。

而且，推理引擎里的模型类早已把普通的 `nn.Linear` 替换成了分布式并行层，包括 **`ColumnParallelLinear`**（按输出维列切）、**`RowParallelLinear`**（按输入维行切）、**`VocabParallelEmbedding`**（按词表切）以及 **`FusedMoE`**（按专家并行切）。

在 `with set_default_torch_dtype(dtype): with target_device:` 上下文里构造模型时，如果 `TP = 8`，Rank 0 到 Rank 7 每张卡在自己 HBM 里申请的线性层参数形状天生就只有完整矩阵的 **`1/8`**（比如把 `[16384, 5120]` 直接建成了 `[2048, 5120]`）。同时，框架通过跳过初始化或 `meta` 机制**直接申请未初始化的空显存**，既不把 700 GB 全量建在单卡上，也不浪费几十秒去给 671B 参数跑毫无意义的 Kaiming 随机初始化（反正下一秒就要被磁盘权重覆盖）。

### 流式打开分片，靠 `weight_loader` 边切边拼

空壳搭好后，加载器逐个打开 `.safetensors` 分片文件，流式吐出 `(weight_name, loaded_weight)` 交给 `model.load_weights()`。每个分布式参数身上都绑着一个专属回调函数 **`weight_loader`**，在把字节拷进本卡 HBM 的那一刻同时干完三件事：

1. **TP 列切与行切**。遇到 `ColumnParallelLinear`（如注意力 QKV、MLP 的 Gate/Up 投影），`weight_loader` 只沿输出维（dim 0）切出 `[tp_rank * shard_size : (tp_rank + 1) * shard_size, :]` 这一段拷进本卡显存；遇到 `RowParallelLinear`（如 `o_proj`、`down_proj`），则沿输入维（dim 1）切出 `[:, tp_rank * shard_size : (tp_rank + 1) * shard_size]` 拷进本卡。其余 `7/8` 直接丢弃。
2. **在线融合拼装（`packed_modules_mapping`）**。为了兼容训练脚本，Hugging Face 权重文件里往往把 `q_proj`、`k_proj`、`v_proj` 存成三个独立张量，把 `gate_proj` 和 `up_proj` 存成两个独立张量。但推理引擎为了把三次小矩阵乘合并成一次大矩阵乘（省 Launch 开销、提算术强度），在空壳里只建了一个合并参数 `qkv_proj` 和一个 `gate_up_proj`。`load_weights()` 查 `packed_modules_mapping` 映射表，读到 `q_proj` 时带 `shard_id="q"` 塞进 `qkv_proj` 的前段槽位，读到 `k_proj` 塞进中段，读到 `v_proj` 塞进后段。163 个分片扫完，融合大权重就地无缝拼好。
3. **PP 按层过滤与 EP 按专家筛选**。开启流水线并行（`PP > 1`）时，不属于本 Stage 负责层号的张量直接跳过；开启专家并行（例如 256 个路由专家分给 `EP = 64` 张卡）时，每张卡的 `FusedMoE` 只认领分给自己的那 4 个物理专家槽位（如果启用了静态 EPLB 初始热点映射，还会顺手把热点专家多拷一份冗余副本到指定槽位），其余 252 个专家连显存拷贝都不触发。

```mermaid
flowchart LR
    subgraph DISK["磁盘 Safetensors 分片（完整未切权重）"]
        W1["q_proj / k_proj / v_proj<br/>三个独立文件张量"]
        W2["o_proj [H, H]"]
        W3["experts.0 .. experts.255"]
    end

    WL["各卡独立运行 weight_loader<br/>查 packed_modules_mapping<br/>按 tp_rank / pp_rank / ep_rank 筛选切片"]

    subgraph GPU0["Rank 0 HBM（空壳已按 1/N 预建）"]
        G0_QKV["融合 qkv_proj [Q/8 + K/8 + V/8, H]<br/>列切 dim 0 + 原地拼装"]
        G0_O["o_proj [H, H/8]<br/>行切 dim 1"]
        G0_E["仅保留本卡负责的专家子集<br/>（含 EPLB 初始冗余槽位）"]
    end

    subgraph GPU7["Rank 7 HBM"]
        G7_QKV["融合 qkv_proj 的第 7 份切片"]
        G7_O["o_proj 的第 7 份切片"]
        G7_E["仅保留 Rank 7 负责的专家子集"]
    end

    W1 --> WL
    W2 --> WL
    W3 --> WL
    WL --> GPU0
    WL --> GPU7
```

*图 3　从磁盘原始权重到多卡 HBM 分片的装填过程。TP 切片、QKV 融合拼装与 EP 专家过滤全部在 `weight_loader` 拷入 HBM 的瞬间一次完成。*

## 权重读进显存后还没完，后处理重排与显存摸底

看到日志里进度条跑到 `Loading safetensors checkpoint shards: 100%`，新手常以为服务马上就能接请求了。其实此时才刚走到半程，后面紧跟着两个非常关键、也最容易引发“100% 之后突然 OOM”的步骤。

第一步是 **`postprocess_weights`（权重后处理重排）**。磁盘里存的是通用行主序（ND）格式，但芯片矩阵计算单元真正跑满吞吐往往要求硬件专属的物理排布：

- 在 **NVIDIA GPU** 上，W4A16 量化权重需要重排成 Marlin 交错格式，FP8 权重可能需要按硬件要求做列主序转置或在线量化成 MXFP8 / NVFP4，某些量化方案还要把缩放因子按块打包对齐。
- 在 **昇腾 NPU** 上，大量 Linear 与 MoE 权重需要从行主序 `ND` 转换成 Cube 矩阵核原生的 **`FRACTAL_NZ`（16×16 分形块）** 布局，UE8M0 缩放因子也要按 `torch.int16` 每两个一包重新整理。

这一步藏着一个经典显存陷阱。把旧格式的权重矩阵转换成新格式时，新张量必须先申请出来，等重排核拷完才能释放旧张量。在转换一整个大权重层的瞬间，HBM 会短暂出现**新旧两份权重共存的峰值凸起**。如果机器本身显存余量极小，就会正好死在加载进度 100% 之后的这一秒。

第二步是 **Dummy Forward 摸底与 KV Cache 池切分**。所有权重重排完毕并调用 `empty_cache()` 后，引擎会用一批假 token 跑一次最大长度的前向试算（Profile Run），量出激活值与临时通信缓冲的峰值水位，然后用 `总显存 × mem_fraction_static - 权重占用的稳定显存 - Graph 预留池` 算出确切剩余空间，一次性切成 Paged KV Cache 显存池，紧接着再逐档捕获 CUDA Graph / ACL Graph。

```mermaid
flowchart LR
    P1["阶段 1：建空壳<br/>已占权重目标显存<br/>（未初始化空内存）"]
    P2["阶段 2：流式装填<br/>按片拷入 HBM<br/>显存水位保持平稳"]
    P3["阶段 3：后处理重排<br/>新旧布局短暂共存<br/>出现局部显存尖峰"]
    P4["阶段 4：摸底与切池<br/>Dummy Forward 测激活峰值<br/>剩余空间全划给 KV Cache"]
    P5["阶段 5：图捕获<br/>CUDA / ACL Graph<br/>绑定静态地址池并就绪"]

    P1 --> P2 --> P3 --> P4 --> P5
```

*图 4　启动全过程单卡 HBM 显存水位演变。后处理重排瞬间的局部尖峰与后续 KV 池切分，是线上启动期 OOM 的两大高发点。*

## 为什么 671B 模型加载有时只要 30 秒，有时却卡 15 分钟

同一套 671B 权重、同一份启动命令，换个集群存储或换个容器配置，冷启动时间能差出二十倍。拆开底层 I/O 和操作系统账本，慢通常卡在三处地方。

### 多卡同时 `mmap` 网络存储引发的 `N` 倍读放大

这是分布式推理集群里最隐蔽的启动性能杀手。假设 8 张卡在 1 台机器上跑 8 个 Worker 进程，权重挂在共享的 NFS 或 Lustre 网络文件系统上。如果 8 个进程各自独立用 `mmap` 打开同一批 163 个 `.safetensors` 文件，在页面还没进本地缓存时，8 个进程会同时对远端存储发起重复读请求，把原本 **700 GB** 的网络读流量硬生生放大成 **`8 × 700 GB = 5.6 TB`**，直接把存储网关打挂。

SGLang 在 `weight_utils.py`（`_prefetch_all_checkpoints`）里用了一招非常聪明的节点内协同。它利用“**同一台物理机上所有进程共享同一份 Linux OS Page Cache**”的操作系统特性，把 163 个分片按节点内序号 `sorted_files[local_rank::local_world_size]` 轮询切分给 8 个本地进程，每个进程在后台线程里只预读自己分到的那 **`1/8`** 文件进本机 Page Cache。这样一来，整台机器对远端 NFS/Lustre 的总网络读取量立刻从 `8×` 压回 **`1×`**，随后 8 个进程各自 `mmap` 切片时几乎全部命中本地内存缓存，速度直接起飞。

```mermaid
flowchart TD
    subgraph SLOW["未协同：8 个 Rank 各自独立 mmap 网络存储"]
        direction LR
        NFS1["NFS / Lustre 存储<br/>700 GB 权重"] -->|"8 路重复拉取 = 5.6 TB 读放大"| R_BAD["Rank 0..7 互相踩踏<br/>存储带宽打满，耗时 10 分钟以上"]
    end

    subgraph FAST["节点内条带预取：SGLang _prefetch_all_checkpoints"]
        direction LR
        NFS2["NFS / Lustre 存储<br/>700 GB 权重"] -->|"各 Rank 后台仅预读 1/8 分片<br/>总网络读量降至 1x（700 GB）"| PC["宿主机共享 Linux OS Page Cache"]
        PC -->|"8 个 Rank 本地 mmap 全部命中内存缓存"| R_OK["各卡 weight_loader 高速切片入 HBM"]
    end
```

*图 5　多进程独立 `mmap` 导致的网络存储读放大，对比节点内按 `local_rank::local_world_size` 分工预热共享 Page Cache 的解法。*

### 容器内存限额下的 `mmap` 颠簸与 `disable_mmap` 两难

`mmap` 很省事，但它拉进来的文件页全部算在容器 cgroup 的 `memory.current`（Page Cache 账本）里。如果宿主机物理内存紧张，或者 K8s 给推理容器配的 `memory.max` 比模型体积还小，后半段分片往里读时，内核会疯狂驱逐刚读进来的页缓存，引发严重的缺页抖动（Thrashing）。

有人会想到加上 `disable_mmap` 改用普通文件流读入。但 SGLang 源码里记录了实测代价，关闭 `mmap` 后，单个分片文件先以原始字节读进堆内存，再转成 Tensor，内存峰值会放大到分片大小的 **2 到 3 倍**。正确做法不是盲目关 `mmap`，而是给推理容器留足主机内存余量，并在读完单个分片后及时解除引用。

### 真正吃掉冷启动时间的，常常不止“读盘”

给一台 8 卡节点加载 671B 模型算一份完整的冷启动耗时账：

| 启动阶段 | 高速环境 / 已预热缓存 | 普通环境 / 全冷启动 | 主要耗时决定因素 |
| :--- | :--- | :--- | :--- |
| 纯权重磁盘 I/O（700 GB FP8） | 约 35 秒（NVMe RAID / 3FS，20 GB/s） | 约 12 分钟（1 GB/s 共享盘或未协同时 8× 读放大） | 存储读带宽与节点内预取策略 |
| 切片拷入与后处理重排 | 约 10 到 20 秒（或预分片接近 0 秒） | 约 30 到 40 秒 | PCIe 带宽与 Marlin / `FRACTAL_NZ` 转换 |
| CUDA / ACL Graph 多档捕获 | 约 20 到 40 秒 | 约 60 到 90 秒 | 图档数量与最大 batch 上限 |
| 算子 JIT 冷编译 | 0 秒（镜像内持久化缓存命中） | 数分钟至 20 分钟以上（昇腾 TileLang 全套冷编译） | `TRITON_CACHE_DIR` / `~/.tilelang/cache` 是否固化 |

很多团队花大力气把磁盘换成了 NVMe，结果冷启动只快了 20 秒，最后打开日志一看，80% 的时间全花在了每次重启都重新跑的 Graph 捕获和未持久化的 JIT 冷编译上。

## 生产集群怎么把千亿模型冷启动压到秒级

当线上需要应对突发流量弹性扩容，或者在强化学习（RL）训推集群里频繁拉起推理实例时，等 10 分钟冷启动是不可接受的。以 SGLang `model_loader/loader.py` 里已经落地的生产加载器为例，业界把冷启动压到几十秒甚至几秒主要靠四板斧：

1. **离线预分片（`ShardedStateLoader` / `PreshardedModelLoader`）**。既然线上集群的 `TP/PP/EP` 并行配置是固定的，干脆提前跑一次离线脚本，把 QKV 拼好、把 TP/EP 切片切完、甚至把量化重排做好，直接按 Rank 存成每卡一份专属分片。上线启动时，Rank `i` 眼里只有自己那一份 80 GB 以内的专属文件，直接整块流进 HBM，零跨文件扫描、零 CPU 切片、零后处理重排峰值。
2. **多线程流式直推显存（`fastsafetensors` / `RunaiModelStreamerLoader`）**。绕开单线程 Python 循环，底层用 C++ / Rust 多线程并发从本地 NVMe、3FS 或 S3 对象存储拉取字节流，配合预分配 Pinned Memory 或 GPUDirect Storage（GDS）把“读存储 → 拷进锁页缓冲 → DMA 进 HBM”三条流水线完全重叠起来，把磁盘和 PCIe 带宽同时打满。
3. **跨节点 RDMA / NCCL 热克隆（`RemoteInstanceModelLoader`）**。弹性扩容新拉起一台推理机时，集群里早就有一堆跑着同款模型的健康节点。新节点不再去碰慢吞吞的对象存储，而是直接通过 `load_model_from_remote_instance_by_nccl` 或 TransferEngine，走 400G RDMA 网络直接从健康节点的显存里把已经切好片、重排好的现成权重克隆过来，几秒钟完成全量加载。
4. **JIT 缓存与编图预热固化进镜像**。把 `TRITON_CACHE_DIR`、`~/.tilelang/cache` 以及稳定的编译产物在 CI 构建镜像阶段提前预热打包，彻底把十几分钟的编译成本移出线上冷启动路径。

```mermaid
flowchart LR
    M1["默认 HF Safetensors<br/>在线扫 163 分片 + 切片 + 融合 + 重排<br/>通用性强，冷启动约 2 到 15 分钟"]
    M2["条带预取 + fastsafetensors / Streamer<br/>节点 1x 读共享缓存 + 多线程流式直推 HBM<br/>冷启动压至 30 到 90 秒"]
    M3["离线预分片 sharded_state<br/>每卡只读专属已重排分片<br/>零切片零重排峰值，约 15 到 40 秒"]
    M4["跨节点 RDMA / NCCL 热克隆<br/>直接从在服节点 HBM 走 400G 网络拉权<br/>弹性扩容压至秒级"]

    M1 --> M2 --> M3 --> M4
```

*图 6　从默认离线加载到秒级弹性扩容的四代生产权重加载方案演进。*

线上遇到服务启动极慢或者卡死在加载阶段时，直接按下面这棵排查树对照日志卡住的位置，一分钟就能定位瓶颈阶段：

```mermaid
flowchart TD
    START{"服务启动卡在哪里？"}

    START -->|"Loading shards 进度条龟速爬行"| A1["先看 iostat / 网络存储读带宽<br/>是否 8 卡重复 mmap 打爆 NFS"]
    A1 --> A2["再查容器 memory.current 是否逼近 memory.max<br/>引发 Page Cache 颠簸；换条带预取或流式加载"]

    START -->|"进度条刚到 100% 立刻 OOM"| B1["常见死在 postprocess_weights<br/>（Marlin / FRACTAL_NZ 重排新旧共存峰值）"]
    B1 --> B2["改用离线预分片 sharded_state<br/>或先调低 mem_fraction_static 留出重排余量"]

    START -->|"权重加载完后卡住几分钟到二十分钟"| C1["先看日志是否停在 Capturing CUDA/ACL Graph<br/>检查图档数量与最大 batch 上限"]
    C1 --> C2["若停在算子编译，核查 Triton / TileLang 缓存<br/>是否已挂载持久化目录并预热进镜像"]
```

*图 7　大模型服务启动慢与加载期 OOM 的三路快速排查树。*

## 站内延伸阅读

- 想算清权重加载完之后，剩下的显存怎么分给 KV Cache、激活值与 Graph 池，看 [大模型推理显存手算指南：权重、KV Cache、激活值、Graph 池与 OOM 排查](llm-inference-memory-budget-guide.md)。
- 想深入看懂 TP、DP Attention 与 EP 各自切分哪块权重与激活，看 [模型怎样跨多卡运行：从显存容量到 TP、DP Attention 与 EP](../distributed/why-large-models-need-multi-card-tp-dp-ep.md)。
- 想弄清权重重排时的行主序、`stride` 与昇腾 `FRACTAL_NZ` 物理布局细节，看 [PyTorch Tensor 内存布局入门：Shape、Stride、View、Reshape 与 Contiguous](pytorch-tensor-memory-layout-primer.md)。
- 想看清加载期 Pinned Memory、NUMA 和容器内存限制怎么拖慢数据搬运，看 [AI 推理的宿主机瓶颈入门：CPU 绑核、NUMA、PCIe 拓扑、Pinned Memory 与大页内存为什么能卡死千亿模型](host-cpu-numa-pcie-bottleneck-primer.md)。
- 想看懂权重加载完之后紧接着的 CUDA Graph / ACL Graph 捕图耗时和图档手算，看 [什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？](what-is-cuda-graph-and-acl-graph.md)。
- 想看昇腾端 TileLang 超过 20 分钟首次 JIT 冷编译的真实案例与预编译应对策略，看 [TileLang 入门：为什么新一代算子 DSL 能在 NVIDIA GPU 和昇腾 NPU 上一套写法通吃？](tilelang-gpu-npu-dsl-primer.md)。

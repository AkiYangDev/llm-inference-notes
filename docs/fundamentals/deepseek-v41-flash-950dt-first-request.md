# 第一次用 SGLang 部署 DeepSeek-V4.1-Flash，从下载权重到第一条请求

`docker ps` 里，容器已经显示 `Up`。切到另一个终端发请求，`curl` 却报 `Connection refused`。这时候先别急着改端口。

下面的 `docker run` 把容器入口设成了 `/bin/bash`，所以 `Up` 只说明 Bash 还在运行。还要在容器里启动 SGLang，等它把权重加载到 8 张 Ascend 950DT 上，准备好缓存和计算图，跑完预热，才能接到第一条请求。

等服务端打印出这行日志，再发请求。

```text
The server is fired up and ready to roll!
```

![同一台 950DT 服务器上，终端 A 负责下载和启动，终端 B 从本机请求容器中的 SGLang，八张卡共同运行一个模型](../../assets/deepseek-v41-flash-950dt-first-request/01-host.svg)

开两个 SSH 终端，登录**同一台服务器**。终端 A 下载权重、启动 SGLang，留在前台看日志。终端 B 用 `curl` 发请求。两边都在宿主机上敲命令，需要容器执行的部分由 `docker exec` 送进去。

## 下载前，先看两处磁盘空间

先看磁盘。[DeepSeek-V4.1-Flash-1017](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) 整个仓库约 510.31 GB，换成 Linux 上 `df -h` 常用的二进制单位，约是 475.26 GiB。Docker 镜像通常还要占另一处空间。

**终端 A** 先查这两个目录。下面假设数据盘挂在 `/data`，如果你的盘挂在别处，后面所有的 `/data` 都换成实际路径。

```bash
df -h /data
docker_root=$(docker info --format '{{.DockerRootDir}}')
df -h "$docker_root"
```

看 `Avail` 和 `Mounted on` 两列。比如第一条命令的挂载点显示 `/`，说明这台机器上的 `/data` 仍在根文件系统里。即使另有一块空闲的 2 TB 硬盘，直接往 `/data` 下载也用不上它。

模型盘建议留 **600 GiB**，给下载中的临时文件留点余地。Docker 数据目录建议另留 **50 GiB**，用于拉取和解压镜像。两个目录落在同一个文件系统上，就按 650 GiB 看可用空间。

再看设备和端口。这里用的是已装好驱动、固件和 Docker 的 Linux 服务器，处理器架构为 `aarch64`。下载工具装在宿主机的 Python 虚拟环境里，推理用的 Python 和 CANN 都由容器提供。

```bash
uname -m
python3 --version
npu-smi info
docker info --format 'runtime={{json .Runtimes}}'
free -h
ss -ltn 'sport = :30000 or sport = :5567'
```

| 检查项 | 继续之前确认什么 |
| --- | --- |
| `npu-smi info` | 0 到 7 号设备都是分配给你的 950DT，健康状态正常，进程列表里没有占卡的其他作业 |
| `docker info` | 当前用户能访问 Docker，运行时列表里有 `ascend`。它负责让容器访问 NPU，缺少时先装 [Ascend Docker Runtime](https://github.com/sgl-project/sglang/blob/f78d9ce1234db4a5f7bc89f7f51125443408697a/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx#install-ascend-docker-runtime) |
| `ss` | 只打印表头。`30000` 留给 HTTP 请求，`5567` 供 8 个模型进程启动时建立分布式连接 |
| `python3` | 下载示例可用 Python 3.11 或 3.12，需能创建 `venv`。终端 B 还会用到 `curl` |

`free -h` 显示宿主机内存，`npu-smi info` 显示卡上显存。等模型开始加载，可以在终端 B 再执行这两条命令，看看是哪一边的空闲量在变。

## 下载 1017 权重，核对 48 个分片

这里沿用 [SGLang 的 950PR/DT 单机示例](https://github.com/sgl-project/sglang/blob/f78d9ce1234db4a5f7bc89f7f51125443408697a/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx)，把 **1017 原版权重**和 **`cann9.2.0-950-B061` 镜像**配在一起。搜索模型名还会看到 1214 版和其他量化版本。下面用到的文件名、字节数和加载参数都对应 1017。

在终端 A 建工作目录。后面的 `weights`、`launch.sh` 和 `server.log` 都放在这里。下载要花些时间，远程操作可以先用 `tmux new -s flash` 开一个会话，断线重连后用 `tmux attach -t flash` 回来。

```bash
mkdir -p /data/dsv41
cd /data/dsv41
python3 -m venv .venv
.venv/bin/python -m pip install 'modelscope==1.40.3'
```

用 ModelScope 把整个仓库下载到 `weights`。`--revision` 后面是这次核对过的仓库提交。虚拟环境里的命令直接写全路径，重新登录也不用激活环境。

```bash
.venv/bin/modelscope download \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 888b859d15cc1ad368caf0e4899573d330212e30 \
  --local_dir "$PWD/weights"
```

### 已经下完 46 个文件，还要等多久？

如果只剩编号 47 和 48 的两片，按 100 MB/s 的总下载速度，还得等约 **34 分钟**。前面大多数分片只有 7.4 GB，这两片却各有 101 GB。它们分别存放了第 1 层和第 14 层的 Engram 查找表。

![48 个分片按实际字节数作图。第 3 到 42 片各约 7.4 GB，第 47 和 48 片各约 101.54 GB](../../assets/deepseek-v41-flash-950dt-first-request/02-shards.svg)

分片可以并行下载，编号靠后的也可能先完成。估时间要看还剩多少字节。下载中断后，保留 `weights` 里的文件和隐藏目录，回到 `/data/dsv41` 重跑同一条下载命令。

### 从索引里找出第 47 片

下载结束后，先在终端 A 读一遍索引。模型里每块有名字的数据叫作张量。索引中的 `weight_map` 记录了每个张量存在哪个文件里。下面这段只查文件名和大小，不用重新读一遍 510 GB 的权重。

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path("weights")
for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
             "chat_template.jinja", "model.safetensors.index.json"):
    if not (root / name).is_file():
        raise SystemExit(f"缺少 {name}")
index = json.loads((root / "model.safetensors.index.json").read_text())
parts = sorted(set(index["weight_map"].values()))
missing = [name for name in parts if not (root / name).is_file()]
if missing:
    raise SystemExit("缺少分片\n" + "\n".join(missing))
size = sum((root / name).stat().st_size for name in parts)
print(f"{len(parts)} shards, {size:,} bytes")
if len(parts) != 48 or size != 510_296_708_312:
    raise SystemExit("请检查下载进度和模型版本")
PY
```

预期输出为 `48 shards, 510,296,708,312 bytes`。这个数字包含文件头，比索引中记录的张量总大小多约 10.7 MB。检查总大小能发现常见的文件截断，同样大小的内容损坏要靠文件哈希校验。

再查一下刚才提到的 Engram 表。

```bash
python3 - <<'PY'
import json
with open("weights/model.safetensors.index.json") as f:
    names = json.load(f)["weight_map"]
print(names["layers.1.engram.embed.weight"])
PY
```

输出是 `model-00047-of-00048.safetensors`。这条记录给了文件名，里面没有卡号。磁盘上的 48 个分片也就不用手工分成 8 份。SGLang 加载模型时，各进程会按并行方式读取自己需要的数据。[多卡权重加载](how-llm-weights-load-primer.md)一文里有矩阵切分的例子。

## 把权重挂到容器的 /models/flash 目录

接下来把刚下载的文件挂进容器。`/data/dsv41/weights` 和 `/models/flash` 指向同一个目录，挂载不会再复制 510 GB 数据。

![模型仓库名、宿主机目录、容器目录和 API 模型名的对应关系，启动参数 model-path 指向容器目录，客户端填写 dsv41](../../assets/deepseek-v41-flash-950dt-first-request/03-paths.svg)

**终端 A** 保持在 `/data/dsv41`。先拉取镜像。`digest` 固定了 B061 的镜像清单，下一条 `docker run` 也使用这个值。

```bash
repo=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang
digest=sha256:3b05b52c8888fac9a42169f95dfab03c376472090a13396b5173be381bfbffff
IMAGE="$repo@$digest"
docker pull "$IMAGE"
```

创建一个叫 `flash950` 的容器。`--net host` 让容器和宿主机共用网络，`readonly` 让容器只读访问权重。这里沿用官方示例的 `--privileged`，容器拥有很高的宿主机权限，适用于自己管理的独占节点和可信镜像。

```bash
docker run -itd --name flash950 \
  --runtime ascend --privileged --net host --shm-size 16g \
  -e ASCEND_VISIBLE_DEVICES=0-7 \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  --mount "type=bind,src=$PWD/weights,dst=/models/flash,readonly" \
  --entrypoint /bin/bash \
  "$IMAGE"
```

现在 `docker ps` 里应该能看到 `flash950` 了。趁模型还没开始加载，从容器里面检查一下设备、文件和源码版本。

```bash
docker exec flash950 npu-smi info
docker exec flash950 ls -lh \
  /models/flash/config.json /models/flash/model.safetensors.index.json
docker exec flash950 git -C /sgl-workspace/sglang rev-parse HEAD
```

容器里也应能看到 8 张卡。`ls` 应列出配置文件和索引，`git` 打印的提交应以 [348531cb](https://github.com/Ascend/sglang/tree/348531cb2377d0fec660fe33a2c974b3ff0d8be0) 开头。这是这份 aarch64 镜像实际打包的 SGLang 提交。

如果宿主机上明明有 `config.json`，容器里却报找不到，先看挂载命令里的 `src=$PWD/weights`。`$PWD` 由敲命令时的宿主机 Shell 展开。比如你已经进了 `weights` 目录，再执行这条命令，找的就成了 `weights/weights`。

## 在终端 A 启动 SGLang

这次只做文本对话，读入提示词和生成回答都由这台机器完成。先把下面整段复制到终端 A，连同最后一行单独的 `BASH` 一起粘贴。执行完会在宿主机上生成 `launch.sh`。

脚本前半段加载容器里的 CANN、ATB 环境，设置卡间通信和算子选项。后半段从 `exec python3` 开始，是 SGLang 的启动命令。这里沿用官方单机配置的批次和显存设置，不开投机解码，也不改宿主机的系统参数。`--trust-remote-code` 允许执行模型仓库提供的代码，这里用的是前面固定版本的官方仓库。

```bash
cat > launch.sh <<'BASH'
#!/usr/bin/env bash
# 在 B061 容器内执行。以下环境只对本次启动生效。
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh || exit 1
source /usr/local/Ascend/nnal/atb/set_env.sh || exit 1
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
  source /usr/local/memfabric_hybrid/set_env.sh || exit 1
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING
export GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32 SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1

export DEEPEP_HCCL_BUFFSIZE=1800
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=150

export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

exec python3 -m sglang.launch_server \
  --model-path /models/flash \
  --served-model-name dsv41 \
  --host 127.0.0.1 --port 30000 \
  --nnodes 1 --node-rank 0 --dist-init-addr 127.0.0.1:5567 \
  --device npu --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head \
  --attention-backend dsv4 --page-size 128 --kv-cache-dtype auto \
  --trust-remote-code --language-model-only \
  --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
  --reasoning-parser deepseek-v4 \
  --moe-a2a-backend deepep --deepep-mode auto \
  --mem-fraction-static 0.83 --max-running-requests 200 \
  --max-prefill-tokens 131072 --chunked-prefill-size 131072 \
  --cuda-graph-bs-decode 1 2 4 8 16 25 \
  --watchdog-timeout 9000 --enable-metrics
BASH
```

现在把脚本送进容器执行。重定向符号 `<` 让宿主机读取 `launch.sh`，容器里的 `bash -s` 从标准输入接收脚本。`tee` 把屏幕上的输出同时写入当前目录的 `server.log`。

```bash
set -o pipefail
docker exec -i flash950 bash -s < launch.sh 2>&1 | tee server.log
```

**终端 A 留在这里。** 等待期间可以从日志里找 `Load weight begin`。8 个进程的输出交错在一起，同一行出现多次很常见。即使已经有一个进程打印了 `Load weight end`，其他进程也可能还在读文件。

### 两个 8 用的是同一组卡

`--tp-size 8` 让 8 个进程共同运行模型，每个进程对应一张卡。`--attn-dp-size 8` 把这组进程里的注意力计算分成 8 组，每组正好一张卡。

假设稍后那道加法题分给了 2 号卡。计算注意力时，2 号卡在本地读取这条请求的上下文。到了混合专家层（MoE），模型会为每个 token 选出 6 个路由专家。专家分布在多张卡上，DeepEP 负责把数据送到对应的卡，再把计算结果收回来。

![示例请求在一张卡上计算注意力，随后经 DeepEP 派发到不同卡上的专家并收回结果，两个 8 使用同一组设备](../../assets/deepseek-v41-flash-950dt-first-request/04-ranks.svg)

这也解释了启动时可能看到的一行调整提示。脚本写的 `--chunked-prefill-size` 是 131072，启用这种并行方式后，SGLang 会把它[除以注意力分组数](https://github.com/Ascend/sglang/blob/348531cb2377d0fec660fe33a2c974b3ff0d8be0/python/sglang/srt/arg_groups/parallel_hook.py#L378-L400)，每组一次处理长输入的分块大小就成了 **131072 ÷ 8 = 16384**。一条更长的输入可以分几轮处理。

再看 `--max-running-requests 200`。分到 8 组，每组先按 200 ÷ 8 = 25 条请求[计算运行上限](https://github.com/Ascend/sglang/blob/348531cb2377d0fec660fe33a2c974b3ff0d8be0/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3500-L3519)。解码图的批次列表也正好写到了 25。实际能同时接下多少条请求，还要看每条请求有多长、剩余缓存够不够。

### 配置文件写 V41，启动命令写 V4

原始 `config.json` 的 `architectures` 是 `DeepseekV41ForCausalLM`。B061 这份 SGLang 在[纯文本模式支持列表](https://github.com/Ascend/sglang/blob/348531cb2377d0fec660fe33a2c974b3ff0d8be0/python/sglang/srt/server_args.py#L357-L364)中注册的类名却是 `DeepseekV4ForCausalLM`。

所以脚本用 `--json-model-override-args` 在加载时指定后一个类名。权重目录里的文件保持原样，模型类型仍是 `deepseek_v41`。`--language-model-only` 让服务跳过视觉编码器，这个实例只接收文本请求。

## 从加载完成到可以提问

权重读完以后，SGLang 还要给后续生成分配缓存，预先录制不同批次的计算图，再做服务预热。此时能看到显存占用，客户端还得再等一会儿。

![从加载权重到分配缓存、录图和服务预热，最后出现 ready to roll，之后才发送聊天请求](../../assets/deepseek-v41-flash-950dt-first-request/05-ready.svg)

图里有一行 `Capture target decode NPU graph begin`，对应脚本中的 `--cuda-graph-bs-decode 1 2 4 8 16 25`。虽然参数名带 `cuda`，这版 SGLang 在 [NPU 的录图代码](https://github.com/Ascend/sglang/blob/348531cb2377d0fec660fe33a2c974b3ff0d8be0/python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py#L827-L875)里会打印 `NPU graph`。后面那串数字是准备录制的解码批次大小。

等终端 A 打出开头那句 [ready to roll](https://github.com/Ascend/sglang/blob/348531cb2377d0fec660fe33a2c974b3ff0d8be0/python/sglang/srt/entrypoints/http_server.py#L2637-L2649)，切到**终端 B**。

两边都在同一台服务器上，所以 `127.0.0.1` 就能访问服务。如果在自己笔记本的本地终端执行，`127.0.0.1` 指向的就是笔记本。

```bash
cd /data/dsv41
base=http://127.0.0.1:30000
curl --noproxy '*' -sS -o /dev/null -w 'health %{http_code}\n' "$base/health"
curl --noproxy '*' -sS "$base/v1/models" | python3 -m json.tool
```

第一条 `curl` 应打印 `health 200`。第二条向服务查询模型列表，在 `data` 里找 `"id": "dsv41"`。这个名字来自 `--served-model-name dsv41`。接下来请求里的 `model` 就填它，模型仓库名和磁盘路径都用不上了。

## 同一道加法题，先收完整回答，再看流式输出

在终端 B 给 `/v1/chat/completions` 发一条消息。先用 `stream: false`，让服务把回答生成完再返回。`chat_template_kwargs` 里的 `thinking: false` 关闭这一轮的思考模式，`max_tokens` 把生成长度限制在 64 个 token 以内。

```bash
curl --noproxy '*' -sS -w '\nHTTP %{http_code}\n' \
  "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -o reply.json --data-binary @- <<'JSON' && python3 -m json.tool --no-ensure-ascii reply.json
{
  "model": "dsv41",
  "messages": [{"role": "user", "content": "17 加 25 等于多少？只写一行完整的加法算式。"}],
  "chat_template_kwargs": {"thinking": false},
  "max_tokens": 64,
  "stream": false
}
JSON
```

最后一行单独的 `JSON` 是 Bash 读取请求正文的结束标记。两段请求都要复制到这行。如果粘贴后终端一直显示 `>`，把 `JSON` 顶格写在新的一行再回车。

`curl` 在屏幕上打印 HTTP 状态码，把返回正文存进 `reply.json`，后面的 Python 命令负责把它排版打印出来。下面是保留关键字段的响应示例。

```json
{
  "model": "dsv41",
  "choices": [
    {
      "message": {"role": "assistant", "content": "17 + 25 = 42"},
      "finish_reason": "stop"
    }
  ]
}
```

先看 **`HTTP 200`**，再看 `choices` 中第一项的 `message.content`。能读到完整算式，`finish_reason` 为 `stop`，这次对话就走通了。如果是 `length`，说明生成碰到了长度上限，回答可能停在半句话上。

完整响应里还有 `usage`。其中 `prompt_tokens` 统计模型实际读到的输入，连同对话模板里的角色和边界符一起算。`completion_tokens` 统计生成的 token 数。两者都按模型分词后的结果计数，和肉眼看到的字数会有出入。

### 只改返回方式

再发一次相同的问题。请求体只把 `stream` 改成 `true`。这次直接在屏幕上读回答，给 `curl` 加 `-N` 关闭输出缓冲。

```bash
curl --noproxy '*' -sS -N "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "model": "dsv41",
  "messages": [{"role": "user", "content": "17 加 25 等于多少？只写一行完整的加法算式。"}],
  "chat_template_kwargs": {"thinking": false},
  "max_tokens": 64,
  "stream": true
}
JSON
```

![一次性响应从 message.content 取答案，流式响应依次拼接 delta.content，遇到 DONE 结束](../../assets/deepseek-v41-flash-950dt-first-request/06-stream.svg)

服务端通过 SSE（Server-Sent Events）逐段推送回答。第一条 `data:` 里可能只有助手角色。后面凡是有 `choices[0].delta.content` 的，就把其中的文字按原样接在一起。

留意图里第二段 `" 25 ="` 开头的空格。写客户端时，如果每收到一段就做一次 `strip()`，拼出来会变成 `17 +25 =42`。等 `data: [DONE]` 到了再处理整段文字，就能保留原来的间距。每个片段可以带多个 token，数 `data:` 的行数也就算不出生成速度。

## 请求没有返回，先看停在哪一步

如果服务一直没起来，保留终端 A 的现场，在终端 B 看日志。第一条命令找最近完成的步骤，第二条找最早的报错。某个进程先退出，其他进程等不到它，也会陆续报通信错误，最后刷屏的超时信息容易把最初的异常盖过去。

```bash
cd /data/dsv41
grep -nE 'Load weight|Capture target decode|ready to roll' server.log | tail -n 12
grep -inE -m 5 'traceback|error|out of memory|failed' server.log
```

| 看到的现象 | 下一步 |
| --- | --- |
| 宿主机能看到 8 张卡，容器里看不到 | 核对 Docker 是否注册了 `ascend`，再检查创建容器时有没有传入 `--runtime ascend` 和 `ASCEND_VISIBLE_DEVICES=0-7` |
| 找不到 `config.json` | 执行 `docker inspect flash950 --format '{{json .Mounts}}'`。找到目标为 `/models/flash` 的挂载，检查对应的宿主机源目录下是否直接放着 `config.json` |
| `unrecognized arguments` | 在容器里核对 SGLang 提交，再用 `docker exec flash950 python3 -m sglang.launch_server --help` 查报错的参数名 |
| 显存不足 | 先看 `npu-smi info` 有没有其他进程。再分清出错时正在加载权重、分配缓存还是录图，三处占用可以对照[显存分配与 OOM 排查](llm-inference-memory-budget-guide.md)分别核算 |
| `Connection refused` | 回到终端 A 看服务是否仍在运行。在同一台服务器执行 `ss -ltn 'sport = :30000'`，确认 `127.0.0.1:30000` 正在监听 |
| 第一条聊天请求返回 4xx | 打开 `reply.json` 看具体报错。先把 `model` 和 `/v1/models` 里的 `id` 对一遍，再核对 `messages` 的角色和内容 |

## 停服和下次启动

试完以后，在终端 B 停掉这次创建的容器。等 `npu-smi info` 里的模型进程退出，卡就可以交给下一个任务了。

```bash
docker stop -t 60 flash950
npu-smi info
```

`docker stop` 会保留容器及其挂载关系。权重、启动脚本和日志都在宿主机的 `/data/dsv41` 里。下次再用这台机器，终端 A 先留一份旧日志，再把容器和模型服务依次启动起来。

```bash
cd /data/dsv41
mv server.log "server-$(date +%Y%m%d-%H%M%S).log"
docker start flash950
set -o pipefail
docker exec -i flash950 bash -s < launch.sh 2>&1 | tee server.log
```

如果只执行了 `docker start flash950` 就去请求模型，又会回到开头的情形。容器显示 `Up`，里面仍然只有 Bash。最后那条 `docker exec` 才让 8 张卡重新开始加载模型。

等到 `ready to roll`，终端 B 从设置 `base` 的那一段接着做。想跟着这道加法题看服务里的进程如何配合，可以继续读 [SGLang 请求生命周期](../sglang/sglang-ascend-request-lifecycle.md)。想试试同时发四条请求，可以接着跑 [AISBench 的四请求示例](../performance/aisbench-sglang-first-request-to-report.md)。

---

**核对记录**　下载了 1017 的配置和权重索引，按 [ModelScope 仓库清单](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/files) 统计分片大小，并对照 B061 镜像里的 [SGLang 源码](https://github.com/Ascend/sglang/tree/348531cb2377d0fec660fe33a2c974b3ff0d8be0/python/sglang/srt) 核对了启动参数和日志。两条聊天请求已在本地模拟接口检查，尚未在 950DT 上完整加载模型。文中的日志和回答均为示例。

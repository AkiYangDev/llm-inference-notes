#!/usr/bin/env bash
# 128K/1K 热前缀，八卡 C768 的实测启动配置参考。
# 使用与实验相符的 SGLang Python 构建及静态专家布局文件。
: "${MODEL_PATH:?设置为 DeepSeek-V4.1-Flash 权重目录}"
: "${SGLANG_PATH:?设置为包含对应补丁的 SGLang python 目录}"
: "${EXPERT_LAYOUT_FILE:?设置为八卡静态专家布局文件}"
: "${SGLANG_ADMIN_API_KEY:?设置服务的管理密钥}"

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING || true

# ===== Ascend Environment =====
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=68
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error

export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"

export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1

export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max

export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1800

# ===== Ascend Toolkit =====
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
if [[ -f /usr/local/memfabric_hybrid/set_env.sh ]]; then
  source /usr/local/memfabric_hybrid/set_env.sh
fi

# ===== Model / SGLang Environment =====
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

# ===== DSPARK =====
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0

export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=480

export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=1
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_DSV4_DBG_ATTN=1
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0

export SGLANG_DSV4_GRAPH_MAX_SEQ=131072

export SGLANG_ADMIN_API_KEY

export CANNBOTDSL_CACHE_DIR=$HOME/.cache/cannbot_cache

export PYTHONPATH="$SGLANG_PATH${PYTHONPATH:+:$PYTHONPATH}"

# ===== Launch =====

export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1
export SGLANG_NPU_DIRECT_DSPARK_SPARSE=1
exec python3 -m sglang.launch_server --init-expert-location "$EXPERT_LAYOUT_FILE" --ep-dispatch-algorithm static \
    --model-path "$MODEL_PATH" \
    --tokenizer-worker-num 2 --served-model-name dsv4 \
    --host 127.0.0.1 --port 30000 \
    --tp-size 8 \
    --page-size 128 \
    --trust-remote-code \
    --device npu \
    --attention-backend dsv4 \
    --attn-dp-size 8 \
    --enable-dp-lm-head \
    --watchdog-timeout 9000 \
    --max-running-requests 768 \
    --swa-prefix-tails 16 --context-length 135168 --max-total-tokens 524288 \
    --mem-fraction-static 0.84 \
    --max-prefill-tokens 131072 \
    --chunked-prefill-size 32768 \
    --kv-cache-dtype auto \
    --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"]}' \
    --reasoning-parser deepseek-v4 \
    --language-model-only \
    --moe-a2a-backend ascend_ops --deepep-mode auto --speculative-moe-a2a-backend ascend_ops --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op"}' \
    --prefill-decode-interval 40 \
    --prefill-decode-interval-min-bs 2 \
    --enable-metrics \
    --speculative-algorithm DSPARK \
    --speculative-draft-attention-backend ascend \
    --speculative-num-draft-tokens 5 \
    --speculative-dspark-block-size 4 \
    --cuda-graph-bs-decode 1 2 4 6 8 10 12 16 20 24 28 32 36 40 44 48 52 56 64 72 80 88 92 96

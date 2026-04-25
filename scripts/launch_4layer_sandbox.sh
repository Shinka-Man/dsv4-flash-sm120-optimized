#!/usr/bin/env bash
# Lna-Lab sandbox launcher for DSv4-Flash-FP8-4layer (27GB, 4-layer truncation).
# Used for fast iteration on patches/configs before applying to full 43-layer model.
#
# Customize via env vars:
#   NUM_STEPS, NUM_DRAFT_TOKENS, MAX_RUN_REQS, EXTRA_ARGS, GPUS, PORT
#
set -euo pipefail
NUM_STEPS=${NUM_STEPS:-1}
NUM_DRAFT_TOKENS=${NUM_DRAFT_TOKENS:-2}
MAX_RUN_REQS=${MAX_RUN_REQS:-16}
EXTRA_ARGS=${EXTRA_ARGS:-}
PORT=${PORT:-9001}
GPUS=${GPUS:-0,1,2,3}
NAME=${NAME:-sglang-dsv4-4layer-sandbox}
MODEL_DIR=${MODEL_DIR:-/data/sn8100/Models/Pinaster/DeepSeek-V4-Flash-FP8-4layer}
DSV4_BUILD_DIR=${DSV4_BUILD_DIR:-/data/sn8100/repos/deepseek-v4-flash-sm120/build-docker}

if [ ! -d "$MODEL_DIR" ]; then
  echo "ERROR: model not found at $MODEL_DIR" >&2
  exit 1
fi
docker rm -f "$NAME" 2>/dev/null || true
echo "[4layer-sandbox] launching $NAME GPUs=$GPUS PORT=$PORT NUM_STEPS=$NUM_STEPS"

exec docker run --name "$NAME" \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  --shm-size=32g --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --network host \
  -v "$MODEL_DIR:/workspace/model:ro" \
  -v "$DSV4_BUILD_DIR:/dsv4:ro" \
  -e PYTHONPATH=/dsv4 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e TORCH_CUDA_ARCH_LIST=12.0 \
  -e SAFETENSORS_FAST_GPU=1 \
  -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
  -e NCCL_P2P_DISABLE=0 \
  -e NCCL_IB_DISABLE=1 \
  -e NCCL_SOCKET_IFNAME=lo \
  -e GLOO_SOCKET_IFNAME=lo \
  -e NCCL_DEBUG=WARN \
  -e NCCL_CUMEM_HOST_ENABLE=0 \
  -e SGLANG_ENABLE_JIT_DEEPGEMM=0 \
  -e SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 \
  -e SGLANG_DSV4_FP4_EXPERTS=0 \
  -e SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 \
  -e SGLANG_OPT_USE_TILELANG_INDEXER=1 \
  -e SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=1 \
  -e SGLANG_OPT_USE_TILELANG_SWA_PREPARE=1 \
  -e SGLANG_OPT_USE_TILELANG_MHC_PRE=1 \
  -e SGLANG_OPT_USE_TILELANG_MHC_POST=1 \
  -e SGLANG_ENABLE_SPEC_V2=True \
  -e SGLANG_SET_CPU_AFFINITY=1 \
  -d \
  lmsysorg/sglang:deepseek-v4-blackwell \
  python3 -m sglang.launch_server \
    --model-path /workspace/model \
    --host 0.0.0.0 --port "$PORT" \
    --served-model-name deepseek-v4-flash-4layer \
    --trust-remote-code \
    --tensor-parallel-size 4 \
    --context-length 32768 \
    --mem-fraction-static 0.85 \
    --max-running-requests "$MAX_RUN_REQS" \
    --kv-cache-dtype fp8_e4m3 \
    --chat-template /sgl-workspace/sglang/examples/chat_template/tool_chat_template_deepseekv32.jinja \
    --fp8-gemm-backend triton \
    --moe-runner-backend triton \
    --attention-backend compressed \
    --chunked-prefill-size 8192 \
    --watchdog-timeout 3600 \
    --page-size 256 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps "$NUM_STEPS" \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens "$NUM_DRAFT_TOKENS" \
    --disable-cuda-graph \
    $EXTRA_ARGS

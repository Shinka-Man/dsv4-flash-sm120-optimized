#!/usr/bin/env bash
# Launcher with autotuned MoE config bind-mounted in.
# Expects config JSON at $TUNED_CONFIG_DIR (default /tmp/dsv4_parallel_tune_out).
set -euo pipefail
NUM_STEPS=${NUM_STEPS:-1}
NUM_DRAFT_TOKENS=${NUM_DRAFT_TOKENS:-2}
MAX_RUN_REQS=${MAX_RUN_REQS:-16}
EXTRA_ARGS=${EXTRA_ARGS:-}
PORT=${PORT:-9000}
GPUS=${GPUS:-0,1,2,3}
NAME=${NAME:-sglang-dsv4-flash-sm120}
MODEL_DIR=${MODEL_DIR:-/data/sn8100/Models/sgl-project/DeepSeek-V4-Flash-FP8}
DSV4_BUILD_DIR=${DSV4_BUILD_DIR:-/data/sn8100/repos/deepseek-v4-flash-sm120/build-docker}
TUNED_CONFIG_DIR=${TUNED_CONFIG_DIR:-/tmp/dsv4_parallel_tune_out}

# Verify config json exists
shopt -s nullglob
TUNED_JSONS=("$TUNED_CONFIG_DIR"/E=256,N=512*.json)
shopt -u nullglob
if [ ${#TUNED_JSONS[@]} -eq 0 ]; then
  echo "WARN: no autotuned configs found in $TUNED_CONFIG_DIR (autotune may not be done)" >&2
fi

docker rm -f "$NAME" 2>/dev/null || true
echo "[lna-tuned] launching $NAME with autotuned MoE configs from $TUNED_CONFIG_DIR"
echo "[lna-tuned] tuned files: ${TUNED_JSONS[*]:-<none>}"

exec docker run --name "$NAME" \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  --shm-size=64g --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --network host \
  -v "$MODEL_DIR:/workspace/model:ro" \
  -v "$DSV4_BUILD_DIR:/dsv4:ro" \
  -v "$TUNED_CONFIG_DIR:/tuned_configs:ro" \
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
  -e NUM_STEPS="$NUM_STEPS" \
  -e NUM_DRAFT_TOKENS="$NUM_DRAFT_TOKENS" \
  -e MAX_RUN_REQS="$MAX_RUN_REQS" \
  -e PORT_INNER="$PORT" \
  -e EXTRA_ARGS_INNER="$EXTRA_ARGS" \
  -d \
  lmsysorg/sglang:deepseek-v4-blackwell \
  bash -c '
    set -e
    DST=/workspace/sglang/python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_5_1
    if compgen -G "/tuned_configs/E=256,N=512*.json" > /dev/null; then
      echo "[tuned] copying autotuned JSON into $DST"
      cp -v /tuned_configs/E=256,N=512*.json "$DST/"
    else
      echo "[tuned] WARNING: no tuned configs found, running with defaults"
    fi
    exec python3 -m sglang.launch_server \
      --model-path /workspace/model \
      --host 0.0.0.0 --port "$PORT_INNER" \
      --served-model-name deepseek-v4-flash \
      --trust-remote-code \
      --tensor-parallel-size 4 \
      --context-length 393216 \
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
      $EXTRA_ARGS_INNER
  '

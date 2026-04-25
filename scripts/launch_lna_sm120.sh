#!/usr/bin/env bash
# Lna-Lab verified launcher for DeepSeek-V4-Flash on SM120 (RTX PRO 6000 Blackwell)
# See RECIPE_LnaLab_SM120.md (next to this file) for full recipe and rationale.
#
# Customize via env vars:
#   MODEL_DIR        absolute path to SGL FP8 checkpoint (default: this file's directory)
#   DSV4_BUILD_DIR   absolute path to 0xSero kernel build output
#   PORT             host port (default 9000)
#   GPUS             comma-separated GPU indices (default 0,1,2,3)
#   CONTAINER_NAME   docker container name (default sglang-dsv4-flash-sm120)
#
# Verified working: 2026-04-25
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR=${MODEL_DIR:-${SCRIPT_DIR}}
DSV4_BUILD_DIR=${DSV4_BUILD_DIR:-/data/sn8100/repos/deepseek-v4-flash-sm120/build-docker}
PORT=${PORT:-9000}
GPUS=${GPUS:-0,1,2,3}
CONTAINER_NAME=${CONTAINER_NAME:-sglang-dsv4-flash-sm120}

# Validate prerequisites
if [[ ! -d "${MODEL_DIR}" ]]; then
    echo "ERROR: MODEL_DIR not found: ${MODEL_DIR}" >&2
    echo "  Download with: hf download sgl-project/DeepSeek-V4-Flash-FP8 --local-dir ${MODEL_DIR}" >&2
    exit 1
fi
if [[ ! -f "${DSV4_BUILD_DIR}/deepseek_v4_kernel/cuda.cpython-312-x86_64-linux-gnu.so" ]]; then
    echo "ERROR: 0xSero kernel not built at ${DSV4_BUILD_DIR}" >&2
    echo "  Build with: cd /path/to/deepseek-v4-flash-sm120 && bash scripts/build_in_sglang_docker.sh" >&2
    exit 1
fi

# Stop existing container with the same name
docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

echo "[lna-lab] Launching ${CONTAINER_NAME} on GPUs ${GPUS}, port ${PORT}"
echo "[lna-lab] Model:  ${MODEL_DIR}"
echo "[lna-lab] Kernel: ${DSV4_BUILD_DIR}"

exec docker run --name "${CONTAINER_NAME}" \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="${GPUS}" \
  --shm-size=64g --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --network host \
  -v "${MODEL_DIR}:/workspace/model:ro" \
  -v "${DSV4_BUILD_DIR}:/dsv4:ro" \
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
    --host 0.0.0.0 --port "${PORT}" \
    --served-model-name deepseek-v4-flash \
    --trust-remote-code \
    --tensor-parallel-size 4 \
    --context-length 393216 \
    --mem-fraction-static 0.85 \
    --max-running-requests 8 \
    --kv-cache-dtype fp8_e4m3 \
    --chat-template /sgl-workspace/sglang/examples/chat_template/tool_chat_template_deepseekv32.jinja \
    --fp8-gemm-backend triton \
    --moe-runner-backend triton \
    --attention-backend compressed \
    --chunked-prefill-size 8192 \
    --watchdog-timeout 3600 \
    --page-size 256 \
    --disable-cuda-graph

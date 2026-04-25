#!/usr/bin/env bash
# Patched launcher: applies multi-step EAGLE draft fix to compressed backend
# before launching SGLang.
set -euo pipefail
NUM_STEPS=${NUM_STEPS:-2}
NUM_DRAFT_TOKENS=${NUM_DRAFT_TOKENS:-3}
MAX_RUN_REQS=${MAX_RUN_REQS:-16}
EXTRA_ARGS=${EXTRA_ARGS:-}
PORT=${PORT:-9000}
GPUS=${GPUS:-0,1,2,3}
NAME=${NAME:-sglang-dsv4-flash-sm120}
MODEL_DIR=${MODEL_DIR:-/data/sn8100/Models/sgl-project/DeepSeek-V4-Flash-FP8}
DSV4_BUILD_DIR=${DSV4_BUILD_DIR:-/data/sn8100/repos/deepseek-v4-flash-sm120/build-docker}

docker rm -f "$NAME" 2>/dev/null || true
echo "[lna-patched] launching $NAME GPUs=$GPUS PORT=$PORT NUM_STEPS=$NUM_STEPS NUM_DRAFT=$NUM_DRAFT_TOKENS MAX_RUN=$MAX_RUN_REQS"

exec docker run --name "$NAME" \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  --shm-size=64g --ipc=host \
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
  -e NUM_STEPS="$NUM_STEPS" \
  -e NUM_DRAFT_TOKENS="$NUM_DRAFT_TOKENS" \
  -e MAX_RUN_REQS="$MAX_RUN_REQS" \
  -e PORT_INNER="$PORT" \
  -e EXTRA_ARGS_INNER="$EXTRA_ARGS" \
  -d \
  lmsysorg/sglang:deepseek-v4-blackwell \
  bash -c '
    set -e
    echo "[patch] applying DSv4 multi-step EAGLE patch to compressed backend..."
    python3 <<PYEOF
target = "/workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_radix.py"
src = open(target).read()

# Patch 1: init_forward_metadata_decode — expand metadata for multi-step EAGLE draft
old1 = (
    "    ) -> Union[DSV4MetadataRadix, DSV4MetadataRawDecode]:\n"
    "        assert (\n"
    "            req_pool_indices.shape[0] == seq_lens.shape[0] == out_cache_loc.shape[0]\n"
    "        ), f\"{req_pool_indices.shape=} {seq_lens.shape=} {out_cache_loc.shape=}\"\n"
)
new1 = (
    "    ) -> Union[DSV4MetadataRadix, DSV4MetadataRawDecode]:\n"
    "        # PATCH(lna-lab) #1: support multi-step EAGLE draft\n"
    "        _bs = req_pool_indices.shape[0]\n"
    "        _n_out = out_cache_loc.shape[0]\n"
    "        if _n_out != _bs:\n"
    "            assert _n_out % _bs == 0, f\"{_n_out=} not divisible by {_bs=}\"\n"
    "            _qo_len = _n_out // _bs\n"
    "            _offsets = torch.arange(_qo_len, dtype=seq_lens.dtype, device=seq_lens.device)\n"
    "            seq_lens = (seq_lens[:, None] + _offsets[None, :]).flatten().contiguous()\n"
    "            req_pool_indices = req_pool_indices.repeat_interleave(_qo_len).contiguous()\n"
    "            max_seq_len = int(seq_lens.max().item())\n"
    "        assert (\n"
    "            req_pool_indices.shape[0] == seq_lens.shape[0] == out_cache_loc.shape[0]\n"
    "        ), f\"{req_pool_indices.shape=} {seq_lens.shape=} {out_cache_loc.shape=}\"\n"
)
if old1 not in src:
    raise SystemExit("ERROR: patch1 anchor not found")
src = src.replace(old1, new1, 1)

# Patch 2: forward() SWA padding — only pad when smaller; metadata may already be expanded
old2 = (
    "            if self.mtp_enabled:\n"
    "                if swa_page_indices.shape[0] != q.shape[0]:\n"
    "                    swa_page_indices = _pad_tensor_to_size(\n"
    "                        swa_page_indices, q.shape[0], value=0\n"
    "                    )\n"
    "\n"
    "                if swa_topk_lengths.shape[0] != q.shape[0]:\n"
    "                    swa_topk_lengths = _pad_tensor_to_size(\n"
    "                        swa_topk_lengths, q.shape[0], value=1\n"
    "                    )\n"
)
new2 = (
    "            if self.mtp_enabled:\n"
    "                # PATCH(lna-lab) #2: for multi-step EAGLE draft, metadata may already be expanded; only pad up\n"
    "                if swa_page_indices.shape[0] < q.shape[0]:\n"
    "                    swa_page_indices = _pad_tensor_to_size(\n"
    "                        swa_page_indices, q.shape[0], value=0\n"
    "                    )\n"
    "                elif swa_page_indices.shape[0] > q.shape[0]:\n"
    "                    swa_page_indices = swa_page_indices[: q.shape[0]]\n"
    "\n"
    "                if swa_topk_lengths.shape[0] < q.shape[0]:\n"
    "                    swa_topk_lengths = _pad_tensor_to_size(\n"
    "                        swa_topk_lengths, q.shape[0], value=1\n"
    "                    )\n"
    "                elif swa_topk_lengths.shape[0] > q.shape[0]:\n"
    "                    swa_topk_lengths = swa_topk_lengths[: q.shape[0]]\n"
)
if old2 not in src:
    raise SystemExit("ERROR: patch2 anchor not found")
src = src.replace(old2, new2, 1)

open(target, "w").write(src)
print("[patch] applied OK (2 patches)")
PYEOF
    echo "[patch] starting sglang..."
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

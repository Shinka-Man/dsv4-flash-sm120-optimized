#!/usr/bin/env bash
# Phase 3 (tomorrow): autotune batches [256, 512, 1024, 1536, 2048] in parallel.
# Uses REDUCED config search space to fit in 8h compute window.
# Output: /tmp/dsv4_phase3_tune_out/
set -euo pipefail
PHASE3_OUT=${PHASE3_OUT:-/tmp/dsv4_phase3_tune_out}
mkdir -p "$PHASE3_OUT"
rm -f "$PHASE3_OUT/STATUS" "$PHASE3_OUT/autotune.log"

NAME=${NAME:-sglang-phase3-tune}
docker rm -f "$NAME" 2>/dev/null || true

echo "[phase3] launching reduced-config autotune for [256, 512, 1024, 1536, 2048] on GPU 0-5"
docker run -d --name "$NAME" \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  --shm-size=64g --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /data/sn8100/Models/sgl-project/DeepSeek-V4-Flash-FP8:/workspace/model:ro \
  -v "$PHASE3_OUT:/output" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e TORCH_CUDA_ARCH_LIST=12.0 \
  -e SGLANG_ENABLE_JIT_DEEPGEMM=0 \
  -e SGLANG_DSV4_FP4_EXPERTS=0 \
  -e SGLANG_DSV4_2604_SUBMODE= \
  -e SAFETENSORS_FAST_GPU=1 \
  -e PYTHONUNBUFFERED=1 \
  lmsysorg/sglang:deepseek-v4-blackwell \
  bash -c '
    set -e
    pip install --quiet --no-cache-dir ray 2>&1 | tail -3
    python3 - <<PY
import re
# 1. patch common_utils.py
p1 = "/workspace/sglang/benchmark/kernels/fused_moe_triton/common_utils.py"
s = open(p1).read()
s = s.replace(
    "\"DeepseekV2ForCausalLM\",\n        \"DeepseekV3ForCausalLM\",",
    "\"DeepseekV2ForCausalLM\",\n        \"DeepseekV3ForCausalLM\",\n        \"DeepseekV4ForCausalLM\",",
    1,
)
s = re.sub(
    r"def get_default_batch_sizes\(\) -> List\[int\]:\n    return \[\n([^\]]+)\]",
    "def get_default_batch_sizes() -> List[int]:\n    return [256, 512, 1024, 1536, 2048]",
    s,
)
# 2. reduce search space (1280 → ~50 configs):
#    num_stages [2,3,4,5] → [3,4]
#    block_m [16,32,64,128,256] → [64,128,256]
#    block_k [64,128,256] → [128,256]
#    block_n [32,64,128,256] → [128,256]
#    num_warps [4,8] → [4,8]
#    group_size [1,16,32,64] → [16,32]
s = re.sub(
    r"for num_stages in \[2, 3, 4, 5\]:",
    "for num_stages in [3, 4]:",
    s,
)
s = re.sub(
    r"for block_m in \[16, 32, 64, 128, 256\]:",
    "for block_m in [64, 128, 256]:",
    s,
)
s = re.sub(
    r"for block_k in \[64, 128, 256\]:",
    "for block_k in [128, 256]:",
    s,
)
s = re.sub(
    r"for block_n in \[32, 64, 128, 256\]:",
    "for block_n in [128, 256]:",
    s,
)
s = re.sub(
    r"for group_size in \[1, 16, 32, 64\]:",
    "for group_size in [16, 32]:",
    s,
)
open(p1, "w").write(s)
print("[phase3-patch] DSv4 + batch [256..2048] + reduced search space (~48 configs)")
PY
    cd /workspace/sglang/benchmark/kernels/fused_moe_triton
    set +e
    python3 -u tuning_fused_moe_triton.py \
      --model /workspace/model --tp-size 4 --ep-size 1 --dtype fp8_w8a8 --tune \
      2>&1 | tee /output/autotune.log
    rc=${PIPESTATUS[0]}
    echo "[phase3] exit=$rc at $(date)" | tee -a /output/autotune.log
    if [ $rc -eq 0 ]; then
      find / -name "E=256,N=512*.json" -size +0c -newer /tmp 2>/dev/null | tee -a /output/autotune.log
      find / -name "E=256,N=512*.json" -size +0c -newer /tmp 2>/dev/null | xargs -I{} cp -v {} /output/ 2>&1 | tee -a /output/autotune.log
      echo DONE > /output/STATUS
    else
      echo "FAIL rc=$rc" > /output/STATUS
    fi
  '
echo "[phase3] launched, monitor /tmp/dsv4_phase3_tune_out/"

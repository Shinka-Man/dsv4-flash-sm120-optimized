#!/usr/bin/env bash
# Phase 2: autotune batches [96, 128] in parallel on 6 GPUs.
# Output JSON saved at /tmp/dsv4_phase2_tune_out/.
# Run AFTER Phase 1 (parallel autotune for [1..64]) completes.
set -euo pipefail
PHASE2_OUT=${PHASE2_OUT:-/tmp/dsv4_phase2_tune_out}
GPUS=${GPUS:-0,1,2,3,4,5}
mkdir -p "$PHASE2_OUT"
rm -f "$PHASE2_OUT/STATUS" "$PHASE2_OUT/autotune.log"

NAME=${NAME:-sglang-phase2-tune}
docker rm -f "$NAME" 2>/dev/null || true

echo "[phase2] launching autotune for batches [96, 128] on GPU $GPUS"
docker run -d --name "$NAME" \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  --shm-size=64g --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /data/sn8100/Models/sgl-project/DeepSeek-V4-Flash-FP8:/workspace/model:ro \
  -v "$PHASE2_OUT:/output" \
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
p = "/workspace/sglang/benchmark/kernels/fused_moe_triton/common_utils.py"
s = open(p).read()
s = s.replace(
    "\"DeepseekV2ForCausalLM\",\n        \"DeepseekV3ForCausalLM\",",
    "\"DeepseekV2ForCausalLM\",\n        \"DeepseekV3ForCausalLM\",\n        \"DeepseekV4ForCausalLM\",",
    1,
)
s = re.sub(
    r"def get_default_batch_sizes\(\) -> List\[int\]:\n    return \[\n([^\]]+)\]",
    "def get_default_batch_sizes() -> List[int]:\n    return [96, 128]",
    s,
)
open(p, "w").write(s)
print("[phase2-patch] DSv4 + batch [96, 128]")
PY
    cd /workspace/sglang/benchmark/kernels/fused_moe_triton
    set +e
    python3 -u tuning_fused_moe_triton.py \
      --model /workspace/model --tp-size 4 --ep-size 1 --dtype fp8_w8a8 --tune \
      2>&1 | tee /output/autotune.log
    rc=${PIPESTATUS[0]}
    echo "[phase2] exit=$rc at $(date)" | tee -a /output/autotune.log
    if [ $rc -eq 0 ]; then
      echo "[phase2] searching for JSON output..."
      find / -name "E=256,N=512*.json" -size +0c -newer /tmp 2>/dev/null | tee -a /output/autotune.log
      find / -name "E=256,N=512*.json" -size +0c -newer /tmp 2>/dev/null | xargs -I{} cp -v {} /output/ 2>&1 | tee -a /output/autotune.log
      echo DONE > /output/STATUS
    else
      echo "FAIL rc=$rc" > /output/STATUS
    fi
  '
echo "[phase2] launched, monitor /tmp/dsv4_phase2_tune_out/"

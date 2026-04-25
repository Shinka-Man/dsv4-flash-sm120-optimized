#!/usr/bin/env bash
# W8A8 Block FP8 GEMM autotune for DSv4-Flash dense layers (the actual bottleneck).
# Tunes 6 (N, K) shapes in parallel across 6 GPUs.
#
# Output JSONs at $W8A8_OUT/N=*,K=*,...,fp8_w8a8,block_shape=[128, 128].json
#
set -euo pipefail
W8A8_OUT=${W8A8_OUT:-/tmp/dsv4_w8a8_tune_out}
mkdir -p "$W8A8_OUT"
rm -f "$W8A8_OUT/STATUS" "$W8A8_OUT"/*.log

NAME=${NAME:-sglang-w8a8-tune}
BATCH_LIST=${BATCH_LIST:-1, 16, 32, 64}
docker rm -f "$NAME" 2>/dev/null || true

echo "[w8a8] launching W8A8 Block FP8 autotune (6 shapes × 6 GPUs in parallel)"
docker run -d --name "$NAME" \
  --gpus all \
  --shm-size=64g --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /data/sn8100/Models/sgl-project/DeepSeek-V4-Flash-FP8:/workspace/model:ro \
  -v "$W8A8_OUT:/output" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e TORCH_CUDA_ARCH_LIST=12.0 \
  -e SGLANG_ENABLE_JIT_DEEPGEMM=0 \
  -e SGLANG_DSV4_FP4_EXPERTS=0 \
  -e SGLANG_DSV4_2604_SUBMODE= \
  -e SAFETENSORS_FAST_GPU=1 \
  -e PYTHONUNBUFFERED=1 \
  -e "BATCH_LIST=$BATCH_LIST" \
  lmsysorg/sglang:deepseek-v4-blackwell \
  bash -c '
    set -e
    # PATCH: restrict batch_sizes (override via BATCH_LIST env)
    BATCH_LIST_INNER="${BATCH_LIST:-1, 16, 32, 64}"
    export BATCH_LIST_INNER
    python3 - <<PY
import os, re
batch_str = os.environ.get("BATCH_LIST_INNER", "1, 16, 32, 64")
p = "/workspace/sglang/benchmark/kernels/quantization/tuning_block_wise_kernel.py"
s = open(p).read()
new_s = re.sub(
    r"if args\.batch_size is None:\n        batch_sizes = \[[\s\S]+?\]",
    f"if args.batch_size is None:\n        batch_sizes = [{batch_str}]",
    s, count=1,
)
assert new_s != s, "patch did not apply"
open(p, "w").write(new_s)
print(f"[w8a8-patch] batch_sizes restricted to [{batch_str}]")
PY
    cd /workspace/sglang/benchmark/kernels/quantization

    # 6 shapes from server warnings: (N, K)
    declare -a SHAPES=(
      "1024 4096"
      "1536 4096"
      "4096 2048"
      "4096 4096"
      "4096 512"
      "8192 1024"
    )

    SAVE_DIR=/workspace/sglang/python/sglang/srt/layers/quantization/configs
    mkdir -p "$SAVE_DIR"

    echo "[w8a8] launching 6 parallel tune jobs..."
    pids=()
    for i in "${!SHAPES[@]}"; do
      read -r N K <<< "${SHAPES[$i]}"
      gpu=$i
      logf=/output/tune_N${N}_K${K}.log
      echo "[w8a8] GPU $gpu tuning N=$N K=$K (log: $logf)"
      CUDA_VISIBLE_DEVICES=$gpu python3 -u tuning_block_wise_kernel.py \
        --N $N --K $K --input-type fp8 --out-dtype bfloat16 \
        --save-path "$SAVE_DIR" \
        > "$logf" 2>&1 &
      pids+=($!)
    done

    echo "[w8a8] waiting for all 6 jobs to finish..."
    rc=0
    for pid in "${pids[@]}"; do
      if ! wait $pid; then
        rc=1
        echo "[w8a8] worker pid=$pid failed with rc=$?"
      fi
    done

    echo "[w8a8] all jobs done, copying configs..."
    find "$SAVE_DIR" -maxdepth 1 -name "N=*,K=*,*Workstation_Edition*.json" -exec cp -v {} /output/ \; 2>&1 | tee /output/copy.log

    if [ $rc -eq 0 ]; then
      echo DONE > /output/STATUS
    else
      echo "FAIL rc=$rc" > /output/STATUS
    fi
    echo "[w8a8] finished at $(date)"
  '
echo "[w8a8] launched, monitor /tmp/dsv4_w8a8_tune_out/"

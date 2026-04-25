# RECIPE — DSv4-Flash on RTX PRO 6000 Blackwell (SM120) Lna-Lab default

> One-shot reproducible launch + benchmark. **Tested 2026-04-25** on 4× RTX PRO 6000 Blackwell Workstation Edition.

---

## Prerequisites (one-time, ~2 hours total wall time)

### 1. Pull SGLang DSv4-Blackwell image
```bash
docker pull lmsysorg/sglang:deepseek-v4-blackwell
# 90 GB. Verified SHA: 9d870b685b593e75b57f3886a10acf57cfa44225b2f1ed4b0bf099a55fd98d9f
```

### 2. Build 0xSero SM120 kernel
```bash
git clone https://github.com/0xSero/deepseek-v4-flash-sm120.git \
  /data/your-path/repos/deepseek-v4-flash-sm120
cd /data/your-path/repos/deepseek-v4-flash-sm120
bash scripts/build_in_sglang_docker.sh
# Output: ./build-docker/deepseek_v4_kernel/cuda.cpython-312-x86_64-linux-gnu.so
```

### 3. Download SGL FP8 weights (274 GB)
```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download sgl-project/DeepSeek-V4-Flash-FP8 \
  --local-dir /data/your-path/Models/DeepSeek-V4-Flash-FP8 \
  --max-workers 16
```

⚠ **Critical**: must use `sgl-project/DeepSeek-V4-Flash-FP8`, not the official `deepseek-ai/DeepSeek-V4-Flash`. The official weights have split `w1`/`w3` MoE projections that don't load in SGLang's expectation of fused `w13`.

### 4. Drop autotuned configs into model dir
```bash
cp configs/*.json /data/your-path/Models/DeepSeek-V4-Flash-FP8/
# These get bind-mounted by launch_eagle_tuned.sh into the SGLang container's
# /workspace/sglang/python/sglang/srt/layers/{quantization,moe/fused_moe_triton}/configs/
```

---

## Launch

### Default (recommended)
```bash
NUM_STEPS=1 NUM_DRAFT_TOKENS=2 \
  bash scripts/launch_eagle.sh
```

### With autotuned configs (best decoder for your future DSv4.x)
```bash
NUM_STEPS=1 NUM_DRAFT_TOKENS=2 \
  bash scripts/launch_eagle_tuned.sh
```

Server listens on `http://localhost:9000` (OpenAI-compatible).

### Variant launchers

| Script | When to use |
|---|---|
| `launch_lna_sm120.sh` | Match the original RECIPE numbers (max-running 8, no spec) |
| `launch_eagle.sh` | **Lna-Lab default**: max-running 16 + EAGLE num-steps=1 |
| `launch_eagle_patched.sh` | Multi-step EAGLE on patched compressed backend (works; no gain on DSv4-Flash, but ready for DSv4.2) |
| `launch_eagle_tuned.sh` | Above + autotuned MoE & W8A8 configs |
| `launch_4layer_sandbox.sh` | Pinaster 4-layer model on port 9001 for fast patch iteration |

---

## Verify it's working

```bash
curl -sS http://localhost:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Write one haiku about Blackwell GPUs."}],"max_tokens":256,"temperature":0.7}'
```

Expected: a haiku about ~3-5 lines, response in 5-30 s.

---

## Benchmark

```bash
# Quick burst at 1 / 8 / 16 concurrent
python3 bench/bench_dsv4.py --mode burst --concurrency 1 8 16

# Steady-state continuous load
python3 bench/bench_dsv4.py --mode steady --workers 8 --total-s 60
```

Server-side (decode-only, fairest cross-impl comparison):
```bash
docker logs sglang-dsv4-flash-sm120 --tail 200 | grep "gen throughput"
```

---

## Hardware notes

- **TP=4 minimum** at FP8 — model is 274 GB. Each GPU holds ~87 GiB after load.
- **GPU 6** (or whichever runs your display) **must not be touched** by SGLang. Set `CUDA_VISIBLE_DEVICES` accordingly. The launchers default to `GPUS=0,1,2,3`.
- **NCCL P2P** works on RTX PRO 6000 with recent drivers. Keep `NCCL_P2P_DISABLE=0` (the launchers do this).

---

## Why all the env vars

The launchers set ~15 env vars; the critical ones:

| Env var | Why |
|---|---|
| `SGLANG_ENABLE_JIT_DEEPGEMM=0` | DeepGEMM has SM90/100 kernels only; no SM120 path |
| `SGLANG_DSV4_FP4_EXPERTS=0` | FP4 experts need SM100 TMEM |
| `SGLANG_OPT_USE_TILELANG_*=1` | Force TileLang implementations of indexer, SWA prepare, mHC pre/post — these are the only SM120-correct paths |
| `SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=1` | Use the torch reference for paged MQA logits (the CUDA path is SM100-only) |
| `SGLANG_ENABLE_SPEC_V2=True` | EAGLE spec v2 (auto-enabled but explicit) |
| `NCCL_P2P_DISABLE=0` | RTX PRO 6000 does P2P over PCIe |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Chat template ... not a valid file path` | Use `tool_chat_template_deepseekv32.jinja` from the SGLang image (the launchers do this); v4 template is not yet officially shipped |
| `tensor a (4096) must match tensor b (2048)` | You loaded `deepseek-ai/DeepSeek-V4-Flash` instead of `sgl-project/DeepSeek-V4-Flash-FP8` |
| `Assertion error hyperconnection.hpp:56` | DeepGEMM SM120 kernel missing — this recipe avoids it; check `SGLANG_ENABLE_JIT_DEEPGEMM=0` is set |
| OOM at TP=2 | Required, not optional, at FP8 |
| `_patched_inspect_getfile` torch.compile crash | TileLang vs Inductor collision — keep `--disable-cuda-graph` (the launchers do this) |
| `Only EAGLE with topk == 1 supported` | Hard SGLang assertion. Don't pass `--speculative-eagle-topk > 1` |
| `req_pool_indices.shape ... out_cache_loc.shape` mismatch | Multi-step EAGLE on unpatched compressed backend. Use `launch_eagle_patched.sh` |

---

— Lna-Lab, 2026-04-25

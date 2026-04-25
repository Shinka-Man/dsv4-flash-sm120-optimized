# Benchmarks — DSv4-Flash on RTX PRO 6000 Blackwell (SM120)

All numbers from Lna-Lab production hardware, 4× RTX PRO 6000 Blackwell Workstation Edition (96 GiB each), TP=4, SGLang `lmsysorg/sglang:deepseek-v4-blackwell` image SHA `9d870b685b...`.

## Methodology

Two complementary measurement approaches are used:

### 1. Server-internal "gen throughput" (decode-only)

SGLang logs the kernel-level decode rate per scheduler tick:
```
[2026-04-25 03:52:14 TP0] Decode batch, #running-req: 15, ...,
                          gen throughput (token/s): 244.10
```

This **excludes prefill / TTFT / token enqueue**. Equivalent to 0xSero's
`(completion_tokens - 1) / (total_time - TTFT)` formula (decode-only via streaming).
This is the **fairest cross-implementation comparison** and what we report as "internal sustained".

### 2. Wall-time aggregate via `bench_dsv4.py`

Realistic end-to-end throughput as seen by the client. Includes TTFT and ramp-up/drain effects.
- **burst mode**: N requests fired simultaneously, aggregate over wall clock.
- **steady mode**: N continuous workers for `--total-s` seconds after a `--warmup-s` warmup.

Steady-state aggregate converges to the true sustained server throughput minus client overhead.

## Hardware-only baseline (no Lna-Lab optimizations)

Per [0xSero's documented numbers](https://github.com/0xSero/deepseek-v4-flash-sm120/blob/main/DEEPSEEK-V4-FLASH.md):

> "single-request decode ≈ 5 tok/s on this setup"

X-published "38.6 tok/s decode (batch 1)" appears to be 8-session aggregate
mislabeled as batch=1; matches `0xSero per-req × 8 ≈ 38.6 tok/s` arithmetic.

## Recipe baseline (this repo `launch_lna_sm120.sh`, max-running 8, no spec)

| Metric | Value |
|---|---|
| Single decode (internal) | **8.7 tok/s** |
| 8-conc aggregate (burst) | 34 tok/s |

## Step 1: `--max-running-requests 16`

| Metric | Value | vs baseline |
|---|---|---|
| Single decode | 8.5 tok/s | 1.0× |
| 8-conc aggregate (burst) | 65 tok/s | 1.9× |
| 8-conc internal sustained | **128 tok/s** | **3.8×** |

Server log:
```
Decode batch, #running-req: 15, ..., gen throughput (token/s): 127.43, 127.63, 122.79, 125.93, ...
```

## Step 2: `+ EAGLE num-steps=1` (Lna-Lab default — `launch_eagle.sh`)

| Metric | Value | vs baseline |
|---|---|---|
| Single decode | **15.5 tok/s** | **1.8×** |
| 8-conc aggregate (burst) | **121 tok/s** | **3.6×** |
| 8-conc steady-state aggregate | **128.56 tok/s** | **3.8×** |
| 8-conc internal sustained | 130–135 tok/s | 3.8× |
| 16-conc internal sustained | **245 tok/s** | **7.2×** |
| EAGLE accept_rate | **1.00** (perfect) | — |
| EAGLE accept_len | 2.00 | — |

```bash
NUM_STEPS=1 NUM_DRAFT_TOKENS=2 bash scripts/launch_eagle.sh
python3 bench/bench_dsv4.py --mode steady --workers 8 --total-s 60
```

## Multi-step EAGLE sweep (this repo `launch_eagle_patched.sh`)

DSv4-Flash MTP head is single-layer, so iterating it loses signal:

| `--speculative-num-steps` | accept_rate | accept_len | Single decode (tok/s) |
|---|---|---|---|
| 1 | **1.00** | 2.00 | 15.5 |
| 2 | 0.67 | 2.04 | 15.0 (worse) |
| 3 | 0.51 | 2.05 | 15.3 (worse) |

**Verdict**: The patch enables the path correctly (otherwise accept_rate would be 0 or crash). The ceiling is the model, not the framework. **Should pay off immediately on DSv4.2 Flash** when MTP layer count grows.

## Step 3: `+ MoE Triton autotune` (`launch_eagle_tuned.sh` Phase 1)

Autotune for `E=256, N=512, fp8_w8a8, block_shape=[128, 128]`:

| Metric | Value | vs Step 2 |
|---|---|---|
| Single decode | 15.48 tok/s | ±0% |
| 8-conc burst | 118.33 tok/s | ~ same |
| 16-conc internal sustained | **246 tok/s** | **+0.4%** |

**~0% effect**. Investigation (see PATH_FORWARD.md) revealed that
`Using default W8A8 Block FP8 kernel config` warnings remain in the server log →
the **dense W8A8 GEMM is the actual hot path**, not the MoE GEMM.

## Step 4: `+ W8A8 dense GEMM autotune` (configs cover decode-relevant batch range)

Tuned shapes (DSv4-Flash dense projections):
- `N=1024, K=4096`
- `N=1536, K=4096`
- `N=4096, K=2048`
- `N=4096, K=4096`
- `N=4096, K=512`
- `N=8192, K=1024`

(All `dtype=fp8_w8a8, block_shape=[128, 128]`.)

Tuned batch sizes (decode-relevant): **`[1, 16, 32, 64, 128, 256]`** — full decode range coverage. Larger batches (512+) reserved for prefill — autotune of those takes 4-8 h/shape and yields negligible decode benefit per Lna-Lab investigation.

| Metric | EAGLE only | + W8A8 [1..256] + MoE [1..64] both tuned | Δ |
|---|---|---|---|
| Single decode (bench wall) | 15.5 tok/s | 15.15 tok/s | ~0% |
| 8-conc burst aggregate | 121 tok/s | 108.55 tok/s | -10% |
| **8-conc steady-state aggregate** | **128.56 tok/s** | **127.87 tok/s** | ~0% |
| **8-conc internal sustained** | 130–135 tok/s | **131–132 tok/s** | ±0% |
| 16-conc internal sustained | 245 tok/s | **245–250 tok/s** | +1–2% |
| **`Using default W8A8` warnings** | many | **zero** ✅ | configs adopted |
| EAGLE accept_rate | 1.00 | 1.00 | — |

**Honest interpretation**: The W8A8 configs *are loaded and used* (warnings vanished, kernels dispatch through tuned config), but the wall-time decode rate barely moves. The dense W8A8 GEMM is **not the binding constraint** on this stack.

What is? Likely candidates:
- **TileLang kernels** (`mhc_pre`, `mhc_post`, `swa_prepare`, `indexer`, `paged_mqa_logits`) which sit outside Triton autotune
- **Memory bandwidth** for KV cache and weight reads (no Triton config can fix this)
- **NCCL collectives** (TP=4 allreduce overhead per layer)

The configs are still worth shipping: they give **out-of-the-box completeness** for any other lab running DSv4-Flash on SM120, and they will plausibly start mattering on **DSv4.2 Flash** when MTP makes the dense path more decode-loaded.

## Failed paths (negative results worth recording)

| Path | Result | Reason |
|---|---|---|
| `--enable-piecewise-cuda-graph` | Crashes at `warmup_torch_compile` | TileLang `_patched_inspect_getfile` not traceable by `torch._dynamo` |
| Full CUDA graph | Same crash | Same root cause; cannot disable TileLang opts without breaking SM120 kernels |
| `--num-continuous-decode-steps 4` | No improvement | Scheduler overhead is not the bottleneck |
| `--enable-single-batch-overlap` | Crashes in `_draft_extend_for_prefill` | Incompatible with EAGLE on DSv4 |
| `eagle-topk > 1` (tree decoding) | SGLang asserts hard limit | "Only EAGLE with topk == 1 supported for DeepseekV4" |
| `--speculative-draft-attention-backend triton` | Crashes at `v_head_dim` access | Triton attn backend incompatible with DSv4's MLA shape |

## Reproduction

```bash
# Baseline
bash scripts/launch_lna_sm120.sh
python3 bench/bench_dsv4.py --mode burst --concurrency 1 8 16

# Lna-Lab default (EAGLE + max-running 16)
NUM_STEPS=1 NUM_DRAFT_TOKENS=2 bash scripts/launch_eagle.sh
python3 bench/bench_dsv4.py --mode steady --workers 8 --total-s 60

# With autotuned configs
cp configs/*.json /path/to/DeepSeek-V4-Flash-FP8/
bash scripts/launch_eagle_tuned.sh
python3 bench/bench_dsv4.py --mode burst --concurrency 1 8 16
```

— Lna-Lab, 2026-04-25

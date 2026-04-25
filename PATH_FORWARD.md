# Path Forward — DSv4-Flash + SM120 in 6 months

> Why the assets in this repo retain value through the DSv4.2 / vLLM maturation cycle.

## What blocks 100/600 today (DSv4-Flash + SGLang on SM120)

Three architectural ceilings, none of which are framework bugs:

1. **MTP head is single-layer** in DSv4-Flash → spec decoding capped at `accept_len ≈ 2.0` (≤ 2× speedup).
2. **TileLang JIT vs `torch._dynamo`** → CUDA graph (full or piecewise) cannot be enabled. Disabling TileLang opts breaks SM120 kernels.
3. **No FP8 block-scaled CUTLASS for SM120** in vLLM → vLLM cannot run DSv4 on this hardware at all yet (issue [#26211](https://github.com/vllm-project/vllm/issues/26211)).

Lna-Lab's measured ceiling on this stack: ~15 tok/s single, ~250 tok/s 16-conc internal.

## What changes by 2026-10 (≈ 6 months out)

The likely path of upstream evolution:

| Wall | Likely fix | Expected gain |
|---|---|---|
| MTP single-layer | DSv4.2 Flash with **2–4 MTP layers** | spec accept_len → 4–6, **3–5× per-req decode** |
| TileLang vs Inductor | DeepSeek pushes a **native CUDA path in vLLM**, drops TileLang dependency | CUDA graph re-enabled, **+30–50%** decode |
| No SM120 native CUTLASS FP8 | vLLM lands SM120 kernels (already fixing for NVFP4 MoE per [#31085](https://github.com/vllm-project/vllm/issues/31085)) | dense GEMM **2–3×** vs default Triton |
| TP=4 hard floor | Better KV/activation packing once SM120 kernels mature | **TP=2** viable, frees 2 GPUs for parallel models |

Stack all four → **single 50–100 tok/s, 8-conc 600 tok/s naturally within reach** by Q4 2026.

## What in this repo retains value

| Asset | Why it survives the cycle |
|---|---|
| `launch_eagle_patched.sh` (multi-step EAGLE patch) | DSv4.2's deeper MTP head will make this **immediately useful** (no code change) |
| `run_w8a8_autotune.sh` + `run_autotune_phase{2,3}.sh` | New (N, K) shapes appear in DSv4.2 — same harness re-runs in 1 hour |
| `merge_autotune_jsons.py` | Same workflow regardless of which kernel/quant scheme |
| `bench_dsv4.py` (burst + steady modes) | Decoupled from model internals, valid against vLLM too |
| 6-GPU parallel autotune pattern | Generalizes to any future SM120 model |
| `PATCH_multistep_eagle_dsv4.md` writeup | Upstream-PR-ready — should land in SGLang DSv4 backend regardless |

## What to watch (vLLM SM120 issue tracker)

Suggest checking monthly via `gh issue view <num>`:

| Issue | Topic |
|---|---|
| [vllm#26211](https://github.com/vllm-project/vllm/issues/26211) | DeepSeek series on SM120 (general; Lna-Lab is on the thread) |
| [vllm#40821](https://github.com/vllm-project/vllm/issues/40821) | DSv4-Flash load fail on RTX PRO 6000 (NEW 2026-04-24) |
| [vllm#40778](https://github.com/vllm-project/vllm/issues/40778) | "deepseek v4 support" feature request |
| [vllm#37113](https://github.com/vllm-project/vllm/issues/37113) | MLA attention for SM 120 |
| [vllm#31085](https://github.com/vllm-project/vllm/issues/31085) | NVFP4 MoE kernels for SM120 |
| [vllm#38971](https://github.com/vllm-project/vllm/issues/38971) | NVFP4 MoE backend selection on SM120 |

## Migration trigger

When **any** of the following lands, re-bench Lna-Lab's stack against vLLM same day:

- vLLM upstream merges DSv4 SM120 support
- DSv4.2 Flash is released with `num_nextn_predict_layers > 1`
- SGLang DSv4 compressed backend gets multi-step EAGLE merged (our patch is the candidate)

## Strategic position

Lna-Lab is, as of 2026-04-25, one of <10 individual labs/teams worldwide running DSv4-Flash on SM120 in production. This is **frontier investment**: the cost is high now (this entire repo's worth of debugging), but everything assembled here will survive and compound through the maturation cycle.

— Lna-Lab, 2026-04-25

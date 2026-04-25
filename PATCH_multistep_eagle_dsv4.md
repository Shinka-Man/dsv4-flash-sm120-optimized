# Multi-step EAGLE Support for DSv4 Compressed Backend

**Status**: Verified working on RTX PRO 6000 Blackwell SM120 with SGLang `lmsysorg/sglang:deepseek-v4-blackwell`.

## Problem

`--speculative-num-steps > 1` with EAGLE on DeepSeek V4 (`compressed` attention backend) crashes with:

```
File "/workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend_radix.py", line 424
AssertionError: req_pool_indices.shape=torch.Size([2]) seq_lens.shape=torch.Size([2]) out_cache_loc.shape=torch.Size([4])
```

Root cause: `init_forward_metadata_decode()` is called from the EAGLE draft worker for multi-step drafting, where `out_cache_loc` is sized `bs * num_draft_steps`, but the function asserts `req_pool_indices.shape[0] == out_cache_loc.shape[0]`. The `compressed` backend's prefill path already has a similar expansion via `expend_extend_with_same_length`, but decode path lacks it.

A second crash follows in `forward()` at the SWA padding site, because `_pad_tensor_to_size(swa_page_indices, q.shape[0])` assumes the metadata is smaller than (or equal to) `q.shape[0]`, but with the expanded metadata it can be equal — and the existing code uses `!=` rather than `<`, leading to a negative-dim cat when shapes happen to differ in the other direction.

## Patch

Two minimal edits in `sglang/srt/layers/attention/deepseek_v4_backend_radix.py`:

### Patch 1: expand decode metadata for multi-step EAGLE draft

Insert the expansion logic just inside `init_forward_metadata_decode`:

```python
def init_forward_metadata_decode(
    self,
    max_seq_len: int,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
) -> Union[DSV4MetadataRadix, DSV4MetadataRawDecode]:
    # PATCH: support multi-step EAGLE draft where out_cache_loc has bs*num_steps entries
    _bs = req_pool_indices.shape[0]
    _n_out = out_cache_loc.shape[0]
    if _n_out != _bs:
        assert _n_out % _bs == 0, f"{_n_out=} not divisible by {_bs=}"
        _qo_len = _n_out // _bs
        _offsets = torch.arange(_qo_len, dtype=seq_lens.dtype, device=seq_lens.device)
        seq_lens = (seq_lens[:, None] + _offsets[None, :]).flatten().contiguous()
        req_pool_indices = req_pool_indices.repeat_interleave(_qo_len).contiguous()
        max_seq_len = int(seq_lens.max().item())
    assert (
        req_pool_indices.shape[0] == seq_lens.shape[0] == out_cache_loc.shape[0]
    ), f"{req_pool_indices.shape=} {seq_lens.shape=} {out_cache_loc.shape=}"
    # ... rest of method unchanged
```

### Patch 2: SWA padding tolerates over-sized metadata

In `forward()` (line ~1058-1071), change `!=` to `<` and add a truncate fallback:

```python
if self.mtp_enabled:
    # PATCH: metadata may be pre-expanded for multi-step EAGLE draft; only pad when smaller
    if swa_page_indices.shape[0] < q.shape[0]:
        swa_page_indices = _pad_tensor_to_size(swa_page_indices, q.shape[0], value=0)
    elif swa_page_indices.shape[0] > q.shape[0]:
        swa_page_indices = swa_page_indices[: q.shape[0]]

    if swa_topk_lengths.shape[0] < q.shape[0]:
        swa_topk_lengths = _pad_tensor_to_size(swa_topk_lengths, q.shape[0], value=1)
    elif swa_topk_lengths.shape[0] > q.shape[0]:
        swa_topk_lengths = swa_topk_lengths[: q.shape[0]]
```

## Verification

Tested with `--speculative-num-steps {2,3}` on DSv4-Flash. Server boots, accepts requests, generates valid output.

**Caveat**: For `DeepSeek-V4-Flash-FP8` specifically, the MTP head is single-layer, so accept_rate drops sharply with more steps (1.00 → 0.67 → 0.51 for steps 1 → 2 → 3) and accept_len stays at ~2.0 — i.e., the spec speedup is capped by the model architecture, not the framework. The patch enables the path; whether it helps depends on the model's MTP capacity.

## Reproducer launcher

`launch_eagle_patched.sh` in this directory (Lna-Lab repo).

— Lna-Lab (2026-04-25)

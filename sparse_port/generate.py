"""Block-diffusion decode driver with column-sparsity plumbing.

APPROACH: *reproduce the official loop*. This is a faithful re-implementation of
`NemotronLabsDiffusion.generate` (modeling_nemotron_labs_diffusion.py, ~L379-529):
the same causal prefill, per-block mask append, `_get_num_transfer_tokens` schedule,
confidence-threshold unmasking via `_get_transfer_index`, and post-block causal KV
refresh. We chose reproduce-over-inject because the official `generate` calls
`self(...)` directly for three distinct purposes (prefill / inner denoise step /
post-block refresh); only the inner denoise step must carry sparsity, and there is
no clean seam to inject `ctx.cache_state` around *just* that call without owning the
loop. The module-level helpers (`_get_num_transfer_tokens`, `_get_transfer_index`)
are pulled from the model's own dynamically-loaded module so the unmasking math is
bit-identical to the official decoder.

Sparsity schedule (per denoise step i within a block):
  - cfg.enabled is False                -> cache_state 0 (dense passthrough)
  - filter step (rebuild sparse cache)  -> cache_state 1
  - otherwise                           -> cache_state 2 (sparse attend)
A step is a FILTER step when `(cfg.fixed_update == 0 and i == 0)` or
`(cfg.fixed_update and i % cfg.fixed_update == 0)`. All non-denoise forwards
(prefill, post-block causal refresh) run dense (cache_state 0).

With keep_ratio=1.0 + fixed_update=1 every denoise step is a FILTER step, whose
output is produced by `_orig_forward` (dense) while keeping all columns, so the
generated tokens are identical to the `enabled=False` dense run -- the parity gate.
"""
import sys

import torch

from sparse_port.patch import apply_sparse_patch, remove_sparse_patch


def _is_filter_step(cfg, i):
    if cfg.fixed_update == 0:
        return i == 0
    return i % cfg.fixed_update == 0


@torch.no_grad()
def sparse_generate(
    model,
    prompt_ids,
    cfg,
    max_new_tokens=512,
    block_length=8,
    threshold=0.9,
    eos_token_id=None,
    max_thinking_tokens=6000,  # signature-compat with the official generate; NOT consumed by the sparse driver
    causal_context=True,
    temperature=0.0,
    attention_mask=None,
):
    """Faithful block-diffusion decode + column sparsity. Returns (output_ids, nfe).

    `output_ids` includes the prompt (matching the official `generate`).

    `attention_mask` (Task 11): optional 2D bool/int mask [B, prompt_len] (1=real,
    0=pad) for LEFT-PADDED batched prompts. When given, real prompt tokens are
    right-aligned; we thread per-row `position_ids` (real positions, pads clamped to
    0) and a committed-prefix pad mask (`ctx.key_pad_mask`) through every forward so
    pad positions never influence a real token's attention or RoPE. None => the exact
    single/uniform-prompt path (batch=1), unchanged."""
    ns = sys.modules[type(model).__module__]
    _get_num_transfer_tokens = ns._get_num_transfer_tokens
    _get_transfer_index = ns._get_transfer_index

    ctx = apply_sparse_patch(model, cfg)
    try:
        if eos_token_id is None:
            eos_token_id = getattr(model.config, "eos_token_id", None)
        mask_id = model.mask_token_id

        x_accum = prompt_ids.clone()
        B = prompt_ids.shape[0]
        prompt_len = prompt_ids.size(1)

        # ---- Task 11: left-padded batched prompt support -----------------------
        padded = attention_mask is not None
        prompt_pos = None
        if padded:
            am = attention_mask.to(prompt_ids.device).bool()
            real_len = am.sum(dim=1)                                  # [B] real tokens/row
            # per-row prompt positions: 0..real_len-1 for real tokens; pads clamp to 0.
            prompt_pos = (am.long().cumsum(dim=1) - 1).clamp(min=0)   # [B, prompt_len]
            # committed-prefix pad mask seen by the attention forward; grows per block.
            ctx.key_pad_mask = am.clone()

        def _block_pos(start, length):
            """Per-row absolute RoPE positions for x_accum[:, start:start+length].
            Generated tokens are all real and follow the real prompt contiguously, so
            row b's position = real_len[b] + (start - prompt_len) + arange(length)."""
            offs = torch.arange(length, device=prompt_ids.device)
            return (real_len + (start - prompt_len)).unsqueeze(1) + offs.unsqueeze(0)

        assert max_new_tokens % block_length == 0
        num_blocks = max_new_tokens // block_length
        steps_per_block = block_length

        nfe = 0

        def _set_diffusion_lm(val):
            for layer in model.encoder.layers:
                if hasattr(layer.self_attn, "diffusion_lm"):
                    layer.self_attn.diffusion_lm = val

        # Initial causal prefill -> KV cache + next-block seed. Always dense.
        ctx.cache_state = 0
        if causal_context:
            _set_diffusion_lm(False)
        if padded:
            # Native causal+pad masking + per-row RoPE positions for the prefill.
            output = model(prompt_ids, attention_mask=am.long(), position_ids=prompt_pos,
                           use_cache=True, use_causal_mask=causal_context)
        else:
            output = model(prompt_ids, use_cache=True, use_causal_mask=causal_context)
        past_key_values = output.past_key_values
        if causal_context:
            _set_diffusion_lm(True)

        next_token = None
        if causal_context:
            last_logit = output.logits[:, -1, :]
            next_token = torch.argmax(last_logit, dim=-1, keepdim=True)

        for num_block in range(num_blocks):
            # New block: fresh sparse prefix cache + drift refs.
            ctx.block_idx += 1
            ctx.reset_block()

            mask_block = torch.full(
                (B, block_length), mask_id, dtype=prompt_ids.dtype, device=prompt_ids.device,
            )
            if causal_context:
                mask_block[:, 0] = next_token[:, 0]

            x_accum = torch.cat([x_accum, mask_block], dim=1)
            block_start = prompt_ids.size(1) + num_block * block_length
            block_slice = slice(block_start, block_start + block_length)

            mask_block_idx0 = x_accum[:, block_slice] == mask_id
            num_transfer_tokens = _get_num_transfer_tokens(mask_block_idx0, steps_per_block)

            # Task 6: when the previous step's drift gating flagged a dense refresh,
            # the next denoise step is forced to be a FILTER (rebuild the sparse cache).
            force_next_filter = False
            for i in range(steps_per_block):
                mask_block_idx = x_accum[:, block_slice] == mask_id
                if mask_block_idx.sum() == 0:
                    break

                # --- sparsity schedule for this denoise step ---
                if not cfg.enabled:
                    ctx.cache_state = 0
                else:
                    is_filter = _is_filter_step(cfg, i) or force_next_filter
                    ctx.cache_state = 1 if is_filter else 2
                force_next_filter = False
                ctx.step = i

                # An NFE counts every model forward that consumes a denoise/refresh
                # budget: each inner denoise step (here) plus the one post-block causal
                # refresh below. The initial causal prefill is excluded.
                nfe += 1
                if padded:
                    # Bidirectional diffusion step: pad masking is applied inside the
                    # sparse attention forward via ctx.key_pad_mask; here we only need
                    # the correct per-row RoPE positions for the current block.
                    logits_block = model(
                        x_accum[:, block_slice],
                        past_key_values=past_key_values,
                        use_cache=False,
                        position_ids=_block_pos(block_start, block_length),
                    ).logits
                else:
                    logits_block = model(
                        x_accum[:, block_slice],
                        past_key_values=past_key_values,
                        use_cache=False,
                    ).logits

                x0, transfer_idx = _get_transfer_index(
                    logits_block, temperature, mask_block_idx, x_accum[:, block_slice],
                    num_transfer_tokens=num_transfer_tokens[:, i], threshold=threshold,
                )
                cur = x_accum[:, block_slice].clone()
                cur[transfer_idx] = x0[transfer_idx]
                x_accum[:, block_slice] = cur

                # Task 6 DEFERRED drift-triggered dense refresh. The SPARSE attention
                # branch sets ctx.force_dense when this step's drift fell below tau;
                # honour it by making the NEXT step a FILTER, then clear the flag. This
                # is the deferred mechanism only -- in reactive mode the attention forward
                # handles the dense refresh SAME-step, so skip the next-step promotion.
                if cfg.dynamic and not cfg.reactive_drift and ctx.force_dense:
                    force_next_filter = True
                    ctx.force_dense = False

                if eos_token_id is not None:
                    block_tokens = x_accum[:, block_slice]
                    eos_mask = block_tokens == eos_token_id
                    if eos_mask.any(dim=1).any():
                        after_eos = eos_mask.cumsum(dim=1).bool()
                        mask_before = (block_tokens == mask_id) & ~after_eos
                        # Per-row "done" = has an EOS with no mask token before it.
                        # BATCH-SAFE early stop: only break when EVERY row is done.
                        # (The official loop breaks on `.any()`, which is fine at
                        # batch=1 but for batch>1 would abandon the still-masked blocks
                        # of unfinished rows, committing mask-token garbage. `.all()`
                        # is identical to `.any()` when B==1, preserving batch=1 parity.)
                        row_done = eos_mask.any(dim=1) & ~mask_before.any(dim=1)
                        if bool(row_done.all()):
                            break

            # Post-block causal forward: refresh KV + seed next block. Always dense.
            ctx.cache_state = 0
            if causal_context:
                _set_diffusion_lm(False)
            if padded:
                # Full-length 2D mask over committed prefix + this block (block all
                # real), plus per-row block positions, so the native causal mask masks
                # pad KV and RoPE stays correct. Then extend the committed pad mask.
                block_real = torch.ones(B, block_length, dtype=torch.bool,
                                        device=prompt_ids.device)
                post_am = torch.cat([ctx.key_pad_mask, block_real], dim=1)
                output = model(
                    x_accum[:, block_slice],
                    attention_mask=post_am.long(),
                    position_ids=_block_pos(block_start, block_length),
                    past_key_values=past_key_values,
                    use_cache=True,
                    use_causal_mask=causal_context,
                )
                ctx.key_pad_mask = post_am
            else:
                output = model(
                    x_accum[:, block_slice],
                    past_key_values=past_key_values,
                    use_cache=True,
                    use_causal_mask=causal_context,
                )
            past_key_values = output.past_key_values
            nfe += 1

            if causal_context:
                _set_diffusion_lm(True)
                last_logit = output.logits[:, -1, :]
                next_token = torch.argmax(last_logit, dim=-1, keepdim=True)

            if eos_token_id is not None:
                gen_so_far = x_accum[:, prompt_ids.size(1):]
                is_eos = gen_so_far == eos_token_id
                finished = is_eos.any(dim=1)            # [B] which rows hit EOS

                # ---- Task 10 integration seam: per-sequence compaction ----------
                # This is the genuine finish-detection point. `finished` is the
                # per-row EOS mask; `keep_mask = ~finished` is exactly the boolean
                # mask a batched driver would use to drop finished rows from
                # x_accum / past_key_values. If those rows are dropped, the sparse
                # state (sparse_cache + dynamic_ref) MUST be dropped in lockstep:
                #     ctx.compact(keep_mask)
                # THIS driver, however, does NOT drop rows mid-batch -- it keeps the
                # batch rectangular and only returns once ALL rows are finished
                # (block-diffusion requires every row to advance in step). It also
                # rebuilds the sparse cache from scratch each block via
                # reset_block(), so within-driver there is nothing to compact.
                # Calling ctx.compact here while NOT also shrinking x_accum /
                # past_key_values would DESYNC the sparse state, so it is deliberately
                # left as a no-op hook. Task 11's batched eval path, which physically
                # pads/groups prompts and may drop finished rows from the running
                # batch, must call `ctx.compact(keep_mask)` at this same seam using
                # the SAME mask it applies to input_ids and the KV cache.
                keep_mask = ~finished  # noqa: F841  (consumed by the Task-11 driver)

                if finished.all():
                    first_eos = is_eos.to(torch.int64).argmax(dim=1)
                    max_eos = first_eos.max().item()
                    return x_accum[:, : prompt_ids.size(1) + max_eos + 1], nfe

        return x_accum, nfe
    finally:
        remove_sparse_patch(model)

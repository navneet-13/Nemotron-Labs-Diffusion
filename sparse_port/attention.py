"""Bound replacement for `Ministral3Attention.forward` adding column-sparsity.

Dense paths (cache_state 0 = passthrough, 1 = filter) delegate the *output* to the
saved `self._orig_forward`, so numerics are bit-identical to the official model. The
FILTER state additionally rebuilds the per-layer sparse prefix cache as a side effect.
Only the SPARSE state (2) uses our own attention path: current queries attend to
`cat(sparse_prefix, current_block)`.

The pruned tensor is the COMMITTED-BLOCK KV PREFIX held in `past_key_values`
(`past_key_values.layers[layer_idx].keys/.values`, official read path L160-162) -- the
growing context that the inner denoise step re-attends every step. FILTER scores the
current block's query against that prefix and stores keep_ratio of the prefix columns;
SPARSE concatenates that sparse prefix with the current block's freshly-projected KV.
The current block itself is always attended in full.

To stay faithful to the official forward we pull `apply_rotary_pos_emb`,
`_get_llama_4_attn_scale`, `eager_attention_forward` and `ALL_ATTENTION_FUNCTIONS`
straight out of the dynamically-loaded modeling module the attention class came from.
"""
import sys

import torch

from sparse_port import adaptive
from sparse_port.selection import sparse_topk_filtering, sparse_topk_filtering_batched


def _model_ns(self):
    """The dynamically-loaded modeling_ministral module that defines this attention class."""
    return sys.modules[type(self).__module__]


def _drift_metric(cfg, hidden_states, value_states):
    """The per-layer drift metric (Task 6). FILTER stores this (detached) as the
    reference; SPARSE recomputes it for the current step. Both sites MUST call this
    so ref and current always use the identical scheme."""
    if cfg.dynamic_scheme == "v_verify":
        return value_states[:, :, -1, :].reshape(value_states.shape[0], -1)
    return hidden_states[:, -1, :]  # h_verify


def _read_prefix(past_key_values, layer_idx):
    """Read the committed-block KV prefix for this layer (official read path L160-162).

    Returns (old_k, old_v), each [B, Hkv, S, D], already rope-applied by the official
    cache. Returns (None, None) when there is no prefix to prune. Callers MUST NOT
    re-apply rotary to `old_k` before concatenating with the current block's keys."""
    if past_key_values is None:
        return None, None
    try:
        layer = past_key_values.layers[layer_idx]
    except (AttributeError, IndexError, TypeError):
        return None, None
    old_k = getattr(layer, "keys", None)
    old_v = getattr(layer, "values", None)
    if old_k is None or old_v is None or old_k.shape[-2] == 0:
        return None, None
    return old_k, old_v


def _project_qkv(self, hidden_states, position_embeddings, cache_position):
    """Replicate the official q/k/v projection + rotary + Llama-4 q scaling (forward L142-152).

    Returns (q_scaled, key_states, value_states), each [B, H, S, D]; `q_scaled` already
    carries the Llama-4 attention scale so importance scoring uses the same query the
    dense path attends with."""
    ns = _model_ns(self)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = ns.apply_rotary_pos_emb(query_states, key_states, cos, sin)
    query_states = query_states * ns._get_llama_4_attn_scale(
        cache_position,
        self.config.rope_parameters.get("llama_4_scaling_beta"),
        self.config.rope_parameters.get("original_max_position_embeddings"),
    ).to(query_states.dtype)
    return query_states, key_states, value_states


def _additive_bias(real_mask, dtype):
    """Turn a bool real-mask (True=attend, False=pad) into an additive attention bias
    (0 where real, finfo.min where pad), matching HF's masking convention so softmax
    zeroes the pad columns. `real_mask` shape [..., K] -> bias same shape."""
    bias = torch.zeros(real_mask.shape, dtype=dtype, device=real_mask.device)
    return bias.masked_fill(~real_mask, torch.finfo(dtype).min)


def _attend(self, ns, q_scaled, key_states, value_states, attn_mask, input_shape, **kwargs):
    """Shared bidirectional (diffusion) attention tail: GQA repeat + attention
    interface + o_proj. `attn_mask` is an additive bias broadcastable to
    [B, Hq, Q, K] or None. Mirrors the official forward's interface call."""
    attention_interface = ns.eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = ns.ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
    attn_output, attn_weights = attention_interface(
        self,
        q_scaled,
        key_states,
        value_states,
        attn_mask,
        dropout=0.0,
        scaling=self.scaling,
        is_causal=False,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _reactive_drift_step(self, ctx, cfg, hidden_states, position_embeddings, cache_position):
    """Sparse-dLLM same-step reactive drift (sparse_modeling.py:929-1021).

    Runs at the TOP of the forward (reactive mode only). Projects q/k/v once, computes
    THIS step's drift metric, derives `current_keep_ratio` and whether the step must go
    dense, and folds in any scheduled FILTER from the generate loop. Returns
    `(eff_cs, q_scaled, key_states, value_states)` where `eff_cs` is 1 (FILTER) or
    2 (SPARSE); the projections are reused by the FILTER/SPARSE bodies (no re-projection).

    Side effects (per-layer L): stash `last_keep_ratio[L]` (the kr THIS step's selection
    and the same-layer MLP use), `layer_cache_state[L] = eff_cs`, and on a dense step
    refresh `dynamic_ref[L]` to the current metric (mirrors L1015-1016)."""
    L = self.layer_idx
    q_scaled, key_states, value_states = _project_qkv(
        self, hidden_states, position_embeddings, cache_position
    )
    current = _drift_metric(cfg, hidden_states, value_states)
    if ctx.dynamic_ref[L] is None:
        # First step for this layer/block: init the ref and force a dense filter.
        ctx.dynamic_ref[L] = current.detach()
        should_force_dense = True
        kr = cfg.base_ratio
    elif cfg.batched:
        # Batched (B>1) reactive: per-row sims; ANY row below tau forces a whole-batch
        # dense refresh (shared cache_state), kr quantized to kr.max() so no row is
        # under-served -- mirrors the deferred SPARSE-branch batched policy.
        sims = adaptive.cosine_drift_batched(ctx.dynamic_ref[L], current)          # [B]
        kr_t, force = adaptive.adaptive_keep_ratio_batched(sims, cfg.tau, cfg.base_ratio)
        should_force_dense = bool(force.any())
        kr = float(kr_t.max())
        ctx.last_kr_vec[L] = kr_t.detach()
        ctx.last_force_vec[L] = force.detach()
    else:
        sim = adaptive.cosine_drift(ctx.dynamic_ref[L], current)
        kr, should_force_dense = adaptive.adaptive_keep_ratio(sim, cfg.tau, cfg.base_ratio)
    # Scheduled filters from the loop are still honored; drift only ADDS more.
    eff_cs = 1 if (should_force_dense or ctx.cache_state == 1) else 2
    ctx.last_keep_ratio[L] = kr
    ctx.layer_cache_state[L] = eff_cs
    if eff_cs == 1:
        # Refresh the ref on every dense step (Sparse-dLLM L1015-1016).
        ctx.dynamic_ref[L] = current.detach()
    return eff_cs, q_scaled, key_states, value_states


def sparse_attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    cache_position=None,
    use_cache=False,
    **kwargs,
):
    ctx = getattr(self, "_sparse_ctx", None)

    # --- DENSE PASSTHROUGH (parity guarantee) ---------------------------------
    if ctx is None or not ctx.cfg.enabled or ctx.cache_state == 0:
        return self._orig_forward(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=use_cache,
            **kwargs,
        )

    cfg = ctx.cfg
    n_kv_heads = self.config.num_key_value_heads
    ns = _model_ns(self)
    # Padded batched mode (Task 11): committed-prefix pad mask is present. The
    # bidirectional denoise step (mask=None) would otherwise attend pad KV columns,
    # corrupting every real token, so we attend through our own path with an additive
    # pad bias instead of delegating to `_orig_forward`. None => exact original path.
    pad_mask = ctx.key_pad_mask  # bool [B, committed_len] or None

    # --- REACTIVE vs DEFERRED drift dispatch ----------------------------------
    # DEFERRED (reactive_drift=False, default): `cache_state` is the loop-scheduled
    # ctx.cache_state; drift is measured in the SPARSE branch and applied next step.
    # REACTIVE (reactive_drift=True): measure drift + pick keep_ratio THIS step at the
    # top, derive an effective per-layer cache_state, and reuse the projected q/k/v in
    # the body below (no double projection). The FILTER/SPARSE bodies are driven by the
    # local `cache_state`; the deferred path is byte-identical (reactive==False -> every
    # `if reactive` falls through to the original code).
    reactive = cfg.dynamic and cfg.reactive_drift
    pre_q = pre_k = pre_v = None
    if reactive:
        cache_state, pre_q, pre_k, pre_v = _reactive_drift_step(
            self, ctx, cfg, hidden_states, position_embeddings, cache_position
        )
    else:
        cache_state = ctx.cache_state

    # --- FILTER (state 1): dense output + rebuild sparse prefix cache ----------
    if cache_state == 1:
        old_k, old_v = _read_prefix(past_key_values, self.layer_idx)

        # Project once when we either need to prune a prefix, must capture the
        # dynamic drift reference (needs value_states for v_verify), OR need the
        # block's K/V to attend a pad-masked dense prefix ourselves. In reactive mode
        # the projections were already computed at the top -- reuse them.
        if reactive:
            q_scaled, key_states, value_states = pre_q, pre_k, pre_v
        else:
            q_scaled = key_states = value_states = None
            need_proj = old_k is not None or cfg.dynamic
            if need_proj:
                q_scaled, key_states, value_states = _project_qkv(
                    self, hidden_states, position_embeddings, cache_position
                )

        # Dense OUTPUT. When a prefix with potential pad columns exists in padded
        # mode we cannot use `_orig_forward` (it ignores the pad mask in diffusion
        # mode); attend the FULL prefix + current block with an additive pad bias.
        if pad_mask is not None and old_k is not None:
            input_shape = hidden_states.shape[:-1]
            B, Hkv = old_k.shape[0], old_k.shape[1]
            blk = key_states.shape[2]
            full_k = torch.cat([old_k, key_states], dim=2)
            full_v = torch.cat([old_v, value_states], dim=2)
            block_real = torch.ones(B, blk, dtype=torch.bool, device=pad_mask.device)
            real = torch.cat([pad_mask, block_real], dim=1)          # [B, K]
            bias = _additive_bias(real, q_scaled.dtype)[:, None, None, :]  # [B,1,1,K]
            out = _attend(self, ns, q_scaled, full_k, full_v, bias, input_shape, **kwargs)
        else:
            out = self._orig_forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                use_cache=use_cache,
                **kwargs,
            )

        if old_k is None:
            # No committed prefix yet -> nothing to prune; SPARSE will be a no-op cat.
            ctx.sparse_cache.set(self.layer_idx, None, None)
        else:
            if cfg.adaptive:
                # Use the keep_ratio the previous SPARSE step's drift gating chose
                # (stashed per-layer); fall back to base_ratio on the first filter.
                kr_stash = ctx.last_keep_ratio[self.layer_idx]
                keep_ratio = kr_stash if kr_stash is not None else cfg.base_ratio
            else:
                keep_ratio = cfg.keep_ratio if cfg.keep_ratio > 0 else cfg.base_ratio
            # Score the current block's query against the PREFIX keys and keep
            # keep_ratio of the prefix columns (the growing, re-attended context).
            # cfg.batched (Phase 2) selects per-sequence columns (no batch consensus);
            # the gathered prefix stays rectangular [B, Hkv, keep_num, D] either way.
            select_fn = sparse_topk_filtering_batched if cfg.batched else sparse_topk_filtering
            sparse_k, sparse_v, keep_idx = select_fn(
                q_scaled, old_k, old_v, keep_ratio, n_kv_heads,
                per_head=cfg.per_head, pool_kernel_size=cfg.pool_kernel_size,
            )
            ctx.sparse_cache.set(self.layer_idx, sparse_k, sparse_v)
            # Padded mode: record the pad-status of the columns we kept so the SPARSE
            # step can mask any pad position that survived top-k. keep_idx is
            # [B, Hkv, keep_num]; gather the per-row prefix pad mask along it.
            if pad_mask is not None:
                Hkv = old_k.shape[1]
                pm = pad_mask[:, None, :].expand(-1, Hkv, -1)        # [B, Hkv, committed]
                ctx.sparse_pad[self.layer_idx] = torch.gather(pm, 2, keep_idx)  # [B,Hkv,keep_num]

        # --- TASK 6 DRIFT REFERENCE CAPTURE (deferred only) -------------------
        # Stash this layer's drift reference; the next SPARSE step compares the
        # current metric against it (see SPARSE branch below). reset_block() clears
        # these per block. In reactive mode the ref was already captured/refreshed at
        # the top of the forward, so skip it here.
        if cfg.dynamic and not reactive:
            ref = _drift_metric(cfg, hidden_states, value_states)
            ctx.dynamic_ref[self.layer_idx] = ref.detach()
        return out

    # --- SPARSE (state 2): attend current block to cat(sparse_prefix, current) -
    input_shape = hidden_states.shape[:-1]
    if reactive:
        # Reuse the top-of-forward projections; drift was already measured there.
        q_scaled, key_states, value_states = pre_q, pre_k, pre_v
    else:
        q_scaled, key_states, value_states = _project_qkv(
            self, hidden_states, position_embeddings, cache_position
        )

    # --- TASK 6 DRIFT GATING (deferred only) -----------------------------------
    # Compare this step's metric against the FILTER-time reference. Low similarity
    # (< tau) flags a dense refresh; the resulting keep_ratio is stashed for the
    # NEXT filter step. Uses the current block's value_states (pre-cat). In reactive
    # mode this was already done at the top of the forward, so skip it.
    if reactive:
        pass
    elif cfg.batched and cfg.dynamic and ctx.dynamic_ref[self.layer_idx] is not None:
        # --- PHASE 2 PER-SEQUENCE DRIFT -------------------------------------
        # No scalar batch-collapse: each row gets its own cosine sim, keep_ratio
        # and force-dense flag. ref/current are both [B, F].
        current = _drift_metric(cfg, hidden_states, value_states)
        sims = adaptive.cosine_drift_batched(ctx.dynamic_ref[self.layer_idx], current)  # [B]
        kr, force = adaptive.adaptive_keep_ratio_batched(sims, cfg.tau, cfg.base_ratio)  # [B],[B]
        # DESIGN: ANY row drifting below tau triggers a whole-batch dense refresh.
        # We share one cache_state across the batch, so we cannot refresh a single
        # row; refreshing on `force.any()` keeps every drifting row served (at the
        # cost of refreshing some non-drifting rows too).
        ctx.force_dense = ctx.force_dense or bool(force.any())
        # DESIGN: the batched selector gathers a RECTANGULAR [B, Hkv, keep_num, D]
        # tensor, so it needs ONE keep_num for the whole batch. We quantize the
        # per-row kr to `kr.max()` -- keep the MOST columns any row asks for -- so
        # no row is under-served (the alternative, ragged per-row keep_num, would
        # need padding). This is a deliberate, documented determinism choice.
        ctx.last_keep_ratio[self.layer_idx] = float(kr.max())
        ctx.last_kr_vec[self.layer_idx] = kr.detach()
        ctx.last_force_vec[self.layer_idx] = force.detach()
    elif cfg.dynamic and ctx.dynamic_ref[self.layer_idx] is not None:
        current = _drift_metric(cfg, hidden_states, value_states)
        sim = adaptive.cosine_drift(ctx.dynamic_ref[self.layer_idx], current)
        kr, force = adaptive.adaptive_keep_ratio(sim, cfg.tau, cfg.base_ratio)
        ctx.force_dense = ctx.force_dense or force
        ctx.last_keep_ratio[self.layer_idx] = kr

    sk, sv = ctx.sparse_cache.get(self.layer_idx)
    blk = key_states.shape[2]
    prefix_pad = None  # bool real-mask [B, Hkv, prefix_len] for the prefix columns
    if sk is not None:
        # Sparse PREFIX (keep_ratio of committed context) + full current block.
        key_states = torch.cat([sk, key_states], dim=2)
        value_states = torch.cat([sv, value_states], dim=2)
        if pad_mask is not None:
            prefix_pad = ctx.sparse_pad[self.layer_idx]
    else:
        # No sparse prefix stored (filter never ran this block, or prefix empty):
        # fall back to the real committed prefix so the output stays correct.
        old_k, old_v = _read_prefix(past_key_values, self.layer_idx)
        if old_k is not None:
            key_states = torch.cat([old_k, key_states], dim=2)
            value_states = torch.cat([old_v, value_states], dim=2)
            if pad_mask is not None:
                prefix_pad = pad_mask[:, None, :].expand(-1, old_k.shape[1], -1)

    # Padded mode: build a per-head additive bias masking pad columns in the prefix.
    # The current block is always real. Bias [B,Hkv,1,K] is repeat-interleaved up to
    # [B,Hq,1,K] to match the post-repeat_kv attn weights. None => no masking.
    attn_mask = None
    if prefix_pad is not None:
        B, Hkv = prefix_pad.shape[0], prefix_pad.shape[1]
        block_real = torch.ones(B, Hkv, blk, dtype=torch.bool, device=prefix_pad.device)
        real = torch.cat([prefix_pad, block_real], dim=2)            # [B, Hkv, K]
        bias = _additive_bias(real, q_scaled.dtype)[:, :, None, :]   # [B,Hkv,1,K]
        groups = q_scaled.shape[1] // Hkv
        attn_mask = bias.repeat_interleave(groups, dim=1)            # [B,Hq,1,K]

    return _attend(self, ns, q_scaled, key_states, value_states, attn_mask, input_shape, **kwargs)

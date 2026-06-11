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

    # --- FILTER (state 1): dense output + rebuild sparse prefix cache ----------
    if ctx.cache_state == 1:
        out = self._orig_forward(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=use_cache,
            **kwargs,
        )
        old_k, old_v = _read_prefix(past_key_values, self.layer_idx)

        # Project once when we either need to prune a prefix or must capture the
        # dynamic drift reference (which needs value_states for v_verify).
        q_scaled = value_states = None
        if old_k is not None or cfg.dynamic:
            q_scaled, _, value_states = _project_qkv(
                self, hidden_states, position_embeddings, cache_position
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
            sparse_k, sparse_v, _ = select_fn(
                q_scaled, old_k, old_v, keep_ratio, n_kv_heads,
                per_head=cfg.per_head, pool_kernel_size=cfg.pool_kernel_size,
            )
            ctx.sparse_cache.set(self.layer_idx, sparse_k, sparse_v)

        # --- TASK 6 DRIFT REFERENCE CAPTURE -----------------------------------
        # Stash this layer's drift reference; the next SPARSE step compares the
        # current metric against it (see SPARSE branch below). reset_block() clears
        # these per block.
        if cfg.dynamic:
            ref = _drift_metric(cfg, hidden_states, value_states)
            ctx.dynamic_ref[self.layer_idx] = ref.detach()
        return out

    # --- SPARSE (state 2): attend current block to cat(sparse_prefix, current) -
    ns = _model_ns(self)
    input_shape = hidden_states.shape[:-1]
    q_scaled, key_states, value_states = _project_qkv(
        self, hidden_states, position_embeddings, cache_position
    )

    # --- TASK 6 DRIFT GATING ----------------------------------------------------
    # Compare this step's metric against the FILTER-time reference. Low similarity
    # (< tau) flags a dense refresh; the resulting keep_ratio is stashed for the
    # NEXT filter step. Uses the current block's value_states (pre-cat).
    if cfg.batched and cfg.dynamic and ctx.dynamic_ref[self.layer_idx] is not None:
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
    elif cfg.dynamic and ctx.dynamic_ref[self.layer_idx] is not None:
        current = _drift_metric(cfg, hidden_states, value_states)
        sim = adaptive.cosine_drift(ctx.dynamic_ref[self.layer_idx], current)
        kr, force = adaptive.adaptive_keep_ratio(sim, cfg.tau, cfg.base_ratio)
        ctx.force_dense = ctx.force_dense or force
        ctx.last_keep_ratio[self.layer_idx] = kr

    sk, sv = ctx.sparse_cache.get(self.layer_idx)
    if sk is not None:
        # Sparse PREFIX (keep_ratio of committed context) + full current block.
        key_states = torch.cat([sk, key_states], dim=2)
        value_states = torch.cat([sv, value_states], dim=2)
    else:
        # No sparse prefix stored (filter never ran this block, or prefix empty):
        # fall back to the real committed prefix so the output stays correct.
        old_k, old_v = _read_prefix(past_key_values, self.layer_idx)
        if old_k is not None:
            key_states = torch.cat([old_k, key_states], dim=2)
            value_states = torch.cat([old_v, value_states], dim=2)

    attention_interface = ns.eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = ns.ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    # Bidirectional diffusion: no causal mask over the sparse-prefix + current block.
    # `attention_interface` applies repeat_kv (GQA) internally, mirroring the official call.
    attn_output, attn_weights = attention_interface(
        self,
        q_scaled,
        key_states,
        value_states,
        None,
        dropout=0.0,
        scaling=self.scaling,
        is_causal=False,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights

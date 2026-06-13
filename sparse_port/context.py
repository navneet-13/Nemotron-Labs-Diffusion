"""Mutable per-run / per-layer state, stashed on each attention module as `._sparse_ctx`."""
from sparse_port.cache import SparseKVCache, compact_rows


class SparseContext:
    def __init__(self, cfg, num_layers):
        self.cfg = cfg
        self.cache_state = 0                 # 0 dense | 1 filter | 2 sparse
        self.sparse_cache = SparseKVCache(num_layers)
        # Task 6 (now live): per-layer drift state for adaptive-ratio gating.
        # dynamic_ref[idx]      -> FILTER-time reference metric (h_verify/v_verify).
        # last_keep_ratio[idx]  -> keep_ratio the last SPARSE-step drift chose; the
        #                          next FILTER step prunes the prefix with it.
        # force_dense           -> set by a SPARSE step whose drift fell below tau;
        #                          the generate loop turns the next step into a FILTER.
        self.dynamic_ref = [None] * num_layers
        self.last_keep_ratio = [None] * num_layers
        # Batched drift divergence (measurement): per-layer per-row keep ratio [B]
        # and force-dense vote [B] from the batched drift branch, BEFORE the
        # kr.max()/force.any() collapse. Pure instrumentation; never read by the
        # sparse forward. None outside batched-dynamic mode.
        self.last_kr_vec = [None] * num_layers
        self.last_force_vec = [None] * num_layers
        self.force_dense = False
        # Reactive drift (cfg.reactive_drift): the per-layer EFFECTIVE cache_state that
        # attention computes same-step (1 filter | 2 sparse), read by the same-layer MLP
        # so it follows the identical dense/sparse decision attention just made. Overwritten
        # every denoise step, so no reset is needed; None only before the first forward.
        self.layer_cache_state = [None] * num_layers
        self.step = 0
        self.block_idx = 0
        # Task 11 (batched padded eval): when batch>1 prompts are LEFT-padded to a
        # common length, pad key positions must NOT be attended in the bidirectional
        # denoise step. `key_pad_mask` is the bool real-mask [B, committed_len]
        # (True=real token, False=pad) of the COMMITTED prefix held in
        # past_key_values; it grows by block_length real tokens after each block.
        # `sparse_pad[layer]` mirrors it for the per-layer stored sparse prefix
        # columns ([B, Hkv, keep_num] bool) so the SPARSE step can mask any pad
        # column that survived top-k selection. None => non-padded (batch=1) mode,
        # in which the attention forward keeps its exact original behavior.
        self.key_pad_mask = None
        self.sparse_pad = [None] * num_layers
        # MLP delta-cache (M2): per-layer kept-neuron indices, stale activations at
        # the kept neurons (filter-time), and the full dense MLP output cached at
        # filter-time. SPARSE steps return out_cache + delta over kept neurons only.
        self.mlp_idx = [None] * num_layers
        self.mlp_stale_act = [None] * num_layers
        self.mlp_out_cache = [None] * num_layers

    def reset_block(self):
        self.sparse_cache.reset()
        self.dynamic_ref = [None] * len(self.dynamic_ref)
        # Clear the per-layer chosen keep_ratio too, so each new block's FIRST filter
        # genuinely falls back to base_ratio (Sparse-dLLM per-block-fresh intent; matches
        # the "fall back to base_ratio on the first filter" comment in attention.py).
        self.last_keep_ratio = [None] * len(self.last_keep_ratio)
        self.last_kr_vec = [None] * len(self.last_kr_vec)
        self.last_force_vec = [None] * len(self.last_force_vec)
        self.sparse_pad = [None] * len(self.sparse_pad)
        # MLP caches are block-local (out/stale_act shapes assume constant block_len);
        # clear so the next block's first FILTER re-establishes them.
        self.mlp_idx = [None] * len(self.mlp_idx)
        self.mlp_stale_act = [None] * len(self.mlp_stale_act)
        self.mlp_out_cache = [None] * len(self.mlp_out_cache)

    def compact(self, keep_mask):
        """Drop finished batch rows from all per-sequence sparse state, in lockstep.

        Phase 2 (batch>1): when the generate driver removes finished sequences from
        the batch, it must call this with the SAME boolean keep-mask it uses to drop
        rows from input_ids / past_key_values, or the sparse state misaligns with the
        surviving rows (the real Sparse-dLLM bug).

        Compacts BOTH:
          - sparse_cache (per-layer [B, Hkv, keep_num, D] sparse prefix), and
          - dynamic_ref  (per-layer [B, F] drift reference; None entries stay None).

        last_keep_ratio is left UNTOUCHED on purpose: in this repo it holds one float
        PER LAYER (the keep_ratio the last SPARSE-step drift chose), not one value per
        batch row, so it has no row dimension to compact. force_dense is likewise a
        scalar flag, not per-row, so it is left as-is.
        """
        self.sparse_cache.compact(keep_mask)
        self.dynamic_ref = [compact_rows(r, keep_mask) for r in self.dynamic_ref]
        self.sparse_pad = [compact_rows(r, keep_mask) for r in self.sparse_pad]
        self.last_kr_vec = [compact_rows(r, keep_mask) for r in self.last_kr_vec]
        self.last_force_vec = [compact_rows(r, keep_mask) for r in self.last_force_vec]
        self.key_pad_mask = compact_rows(self.key_pad_mask, keep_mask)
        # MLP stale_act [B,T,k] and out_cache [B,T,H] are per-row; mlp_idx [k] has no
        # row dim (shared across the batch) so it is left untouched.
        self.mlp_stale_act = [compact_rows(r, keep_mask) for r in self.mlp_stale_act]
        self.mlp_out_cache = [compact_rows(r, keep_mask) for r in self.mlp_out_cache]

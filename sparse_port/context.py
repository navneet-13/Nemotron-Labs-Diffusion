"""Mutable per-run / per-layer state, stashed on each attention module as `._sparse_ctx`."""
from sparse_port.cache import SparseKVCache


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
        self.force_dense = False
        self.step = 0
        self.block_idx = 0

    def reset_block(self):
        self.sparse_cache.reset()
        self.dynamic_ref = [None] * len(self.dynamic_ref)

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
        self.dynamic_ref = [
            r[keep_mask] if r is not None else None for r in self.dynamic_ref
        ]

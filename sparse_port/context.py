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

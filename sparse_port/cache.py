"""Per-layer sparse prefix KV store with REPLACE (not append) semantics."""
import torch


class SparseKVCache:
    def __init__(self, num_layers):
        self.k = [None] * num_layers
        self.v = [None] * num_layers

    def set(self, layer_idx, k, v):
        self.k[layer_idx] = k
        self.v[layer_idx] = v

    def get(self, layer_idx):
        return self.k[layer_idx], self.v[layer_idx]

    def is_set(self, layer_idx):
        return self.k[layer_idx] is not None

    def reset(self):
        n = len(self.k)
        self.k = [None] * n
        self.v = [None] * n

    def compact(self, keep_mask):
        """Drop finished batch rows from every populated layer, in lockstep.

        keep_mask: bool[B] over the CURRENT batch dim (dim 0). Layers whose k/v
        are still None (never filtered) are left untouched. Index-select keeps the
        surviving rows in their original order so they stay aligned with the
        compacted input_ids / past_key_values held by the caller.
        """
        for i in range(len(self.k)):
            if self.k[i] is not None:
                self.k[i] = self.k[i][keep_mask]
                self.v[i] = self.v[i][keep_mask]


def compact_rows(tensor, keep_mask):
    """Drop finished batch rows. tensor:[B,...], keep_mask: bool[B]. Phase 2 helper."""
    if tensor is None:
        return None
    return tensor[keep_mask]

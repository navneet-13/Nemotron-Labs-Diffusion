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


def compact_rows(tensor, keep_mask):
    """Drop finished batch rows. tensor:[B,...], keep_mask: bool[B]. Phase 2 helper."""
    if tensor is None:
        return None
    return tensor[keep_mask]

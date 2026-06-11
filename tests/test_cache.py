import torch
from sparse_port.cache import SparseKVCache


def test_replace_not_append():
    c = SparseKVCache(num_layers=2)
    k1 = torch.randn(1, 2, 5, 8); v1 = torch.randn(1, 2, 5, 8)
    c.set(0, k1, v1)
    k2 = torch.randn(1, 2, 3, 8); v2 = torch.randn(1, 2, 3, 8)
    c.set(0, k2, v2)                       # replace, not concat
    gk, gv = c.get(0)
    assert gk.shape[2] == 3 and torch.equal(gk, k2)


def test_layers_independent():
    c = SparseKVCache(num_layers=2)
    c.set(0, torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 4, 8))
    c.set(1, torch.ones(1, 2, 6, 8), torch.ones(1, 2, 6, 8))
    assert c.get(0)[0].shape[2] == 4 and c.get(1)[0].shape[2] == 6


def test_get_unset_returns_none():
    c = SparseKVCache(num_layers=1)
    assert c.get(0) == (None, None)

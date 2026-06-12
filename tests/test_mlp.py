import torch
from sparse_port.mlp import mlp_neuron_importance, mlp_topk_indices


def test_importance_weights_by_down_norm():
    # act [B,T,I]; neuron 2 has small act but huge down-norm -> should rank high
    act = torch.tensor([[[1.0, 1.0, 0.1, 1.0]]])           # [1,1,4]
    down_norms = torch.tensor([1.0, 1.0, 100.0, 1.0])
    imp = mlp_neuron_importance(act, down_norms)            # [I]
    assert imp.shape == (4,)
    assert int(imp.argmax()) == 2


def test_topk_indices_count_and_sorted():
    act = torch.randn(2, 8, 16).abs()
    down_norms = torch.ones(16)
    idx = mlp_topk_indices(act, down_norms, keep_ratio=0.5)
    assert idx.shape == (8,) and torch.equal(idx, idx.sort().values)


def test_topk_keep_all():
    act = torch.randn(1, 4, 10).abs(); dn = torch.ones(10)
    idx = mlp_topk_indices(act, dn, keep_ratio=1.0)
    assert idx.numel() == 10

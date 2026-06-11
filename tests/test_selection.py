import torch
from sparse_port.selection import head_importance, sparse_topk_filtering


def _kv(B, Hkv, S, D):
    torch.manual_seed(1)
    return torch.randn(B, Hkv, S, D)


def test_keep_ratio_one_keeps_all_columns():
    q = torch.randn(1, 4, 8, 16)          # [B, Hq, q_len, D]
    k = _kv(1, 2, 32, 16)
    v = _kv(1, 2, 32, 16)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=1.0, n_kv_heads=2,
                                        per_head=True, pool_kernel_size=1)
    assert sk.shape[2] == 32 and sv.shape[2] == 32
    # sorted index covering all positions
    assert torch.equal(idx.sort(dim=-1).values[0, 0], torch.arange(32))


def test_keep_ratio_half_selects_half():
    q = torch.randn(1, 4, 8, 16)
    k = _kv(1, 2, 40, 16)
    v = _kv(1, 2, 40, 16)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=0.5, n_kv_heads=2,
                                        per_head=True, pool_kernel_size=1)
    assert sk.shape[2] == 20 and idx.shape == (1, 2, 20)


def test_selected_columns_have_higher_importance():
    # Construct K so that a known position dominates the q·k score, assert it's kept.
    q = torch.zeros(1, 2, 4, 8); q[..., 0] = 1.0
    k = torch.zeros(1, 1, 10, 8); k[0, 0, 7, 0] = 5.0     # position 7 dominates
    v = torch.randn(1, 1, 10, 8)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=0.2, n_kv_heads=1,
                                        per_head=True, pool_kernel_size=1)
    assert 7 in idx[0, 0].tolist()


def test_gather_matches_index():
    q = torch.randn(1, 4, 8, 16); k = _kv(1, 2, 32, 16); v = _kv(1, 2, 32, 16)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=0.5, n_kv_heads=2,
                                        per_head=True, pool_kernel_size=1)
    exp = torch.gather(k, 2, idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1]))
    assert torch.equal(sk, exp)

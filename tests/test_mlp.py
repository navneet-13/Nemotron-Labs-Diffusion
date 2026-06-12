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


def test_mlp_delta_keep_all_exact_dense(tiny):
    """keep=1.0 delta path == dense MLP output, exactly (fp32)."""
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    mlp = model.encoder.layers[0].mlp
    x = torch.randn(1, 8, cfg.hidden_size)
    with torch.no_grad():
        ref = mlp(x)
    ctx = apply_sparse_patch(model, SparseConfig(enabled=True, mlp_sparse=True, mlp_keep_ratio=1.0))
    try:
        ctx.cache_state = 1
        with torch.no_grad():
            out_filter = mlp(x)              # FILTER: full dense + cache
        ctx.cache_state = 2
        with torch.no_grad():
            out_sparse = mlp(x)              # SPARSE: delta, keep=1.0 -> exact
        assert torch.allclose(ref, out_filter, atol=1e-5)
        assert torch.allclose(ref, out_sparse, atol=1e-5)
    finally:
        remove_sparse_patch(model)


def test_mlp_disabled_is_passthrough(tiny):
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    mlp = model.encoder.layers[0].mlp
    x = torch.randn(1, 8, cfg.hidden_size)
    with torch.no_grad():
        ref = mlp(x)
    ctx = apply_sparse_patch(model, SparseConfig(mlp_sparse=False))   # mlp not patched
    try:
        assert not hasattr(mlp, "_orig_forward")   # MLP forward untouched
        with torch.no_grad():
            got = mlp(x)
        assert torch.equal(ref, got)
    finally:
        remove_sparse_patch(model)


def test_mlp_delta_half_keeps_shape_and_runs(tiny):
    """keep=0.5: FILTER caches idx of size I/2; SPARSE matches dense shape but
    is an approximation (differs from dense for a freshly drifted input)."""
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    mlp = model.encoder.layers[0].mlp
    I = cfg.intermediate_size
    x0 = torch.randn(1, 8, cfg.hidden_size)
    x1 = torch.randn(1, 8, cfg.hidden_size)          # drifted input for the sparse step
    with torch.no_grad():
        dense = mlp(x1)
    ctx = apply_sparse_patch(model, SparseConfig(enabled=True, mlp_sparse=True, mlp_keep_ratio=0.5))
    try:
        ctx.cache_state = 1
        with torch.no_grad():
            mlp(x0)                                   # FILTER on x0
        assert ctx.mlp_idx[0].numel() == I // 2
        ctx.cache_state = 2
        with torch.no_grad():
            out_sparse = mlp(x1)                      # SPARSE delta on drifted x1
        assert out_sparse.shape == dense.shape
        assert not torch.allclose(out_sparse, dense, atol=1e-4)
    finally:
        remove_sparse_patch(model)

import torch
from sparse_port.mlp import mlp_neuron_importance, mlp_topk_indices
from sparse_port.context import SparseContext
from sparse_port.config import SparseConfig


def test_mlp_compact_drops_rows():
    """B>1: compact() drops masked rows from the per-row MLP caches but leaves the
    batch-shared neuron index (mlp_idx, no batch dim) untouched."""
    ctx = SparseContext(SparseConfig(mlp_sparse=True), num_layers=1)
    ctx.mlp_idx[0] = torch.arange(4)
    ctx.mlp_stale_act[0] = torch.randn(3, 2, 4)        # [B=3, T=2, k=4]
    ctx.mlp_out_cache[0] = torch.randn(3, 2, 8)        # [B=3, T=2, H=8]
    ctx.compact(torch.tensor([True, False, True]))
    assert ctx.mlp_stale_act[0].shape[0] == 2          # row 1 dropped
    assert ctx.mlp_out_cache[0].shape[0] == 2
    assert torch.equal(ctx.mlp_idx[0], torch.arange(4))  # shared neuron set unchanged


def test_mlp_reset_block_clears_caches():
    """reset_block() clears all three MLP delta caches back to [None]."""
    ctx = SparseContext(SparseConfig(mlp_sparse=True), num_layers=1)
    ctx.mlp_idx[0] = torch.arange(4)
    ctx.mlp_stale_act[0] = torch.randn(3, 2, 4)
    ctx.mlp_out_cache[0] = torch.randn(3, 2, 8)
    ctx.reset_block()
    assert ctx.mlp_idx == [None]
    assert ctx.mlp_stale_act == [None]
    assert ctx.mlp_out_cache == [None]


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


def test_sparse_generate_with_mlp(tiny):
    """M3: MLP delta-cache rides the SAME ctx.cache_state the attention path sets each
    denoise step, so sparse_generate needs NO change to drive it.

    1) attention-adaptive + mlp_sparse keep=0.5 generates without error (shape ok, nfe>0).
    2) In STATIC attention mode, mlp_sparse keep=1.0 is TOKEN-FOR-TOKEN identical to the
       same static config with mlp_sparse=False. MLP keep=1.0 is exact dense, so adding
       it must not perturb the attention path at all. (Static mode is where mlp_keep_ratio
       is honored as a fixed value, so keep=1.0 genuinely holds; in adaptive mode the MLP
       follows attention's per-step ratio instead and would prune.)
    """
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    # 1) adaptive + mlp runs + shape + nfe
    out, nfe = sparse_generate(
        model, prompt,
        SparseConfig(enabled=True, keep_ratio=-1, dynamic=True, tau=0.9,
                     mlp_sparse=True, mlp_keep_ratio=0.5),
        max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and nfe > 0

    # 2) STATIC mode: mlp keep=1.0 exact == attention-only (no mlp)
    base = SparseConfig(enabled=True, keep_ratio=0.5, fixed_update=2)
    out_attn_only, _ = sparse_generate(model, prompt, base,
                                       max_new_tokens=16, block_length=8)
    out_mlp_keepall, _ = sparse_generate(
        model, prompt,
        SparseConfig(enabled=True, keep_ratio=0.5, fixed_update=2,
                     mlp_sparse=True, mlp_keep_ratio=1.0),
        max_new_tokens=16, block_length=8)
    assert torch.equal(out_attn_only, out_mlp_keepall)


def test_adaptive_mlp_follows_attention_ratio(tiny, monkeypatch):
    """In adaptive mode the MLP must NOT use the fixed cfg.mlp_keep_ratio; it follows
    attention's per-step ratio (stashed in ctx.last_keep_ratio) / base_ratio. Record the
    keep_ratio passed to mlp_topk_indices and assert none equal the fixed 0.123."""
    import sparse_port.mlp as mlp_mod
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    seen = []
    orig = mlp_mod.mlp_topk_indices

    def recording(act, down_norms, keep_ratio):
        seen.append(float(keep_ratio))
        return orig(act, down_norms, keep_ratio)

    monkeypatch.setattr(mlp_mod, "mlp_topk_indices", recording)

    sparse_generate(
        model, prompt,
        SparseConfig(enabled=True, keep_ratio=-1, dynamic=True, tau=0.9,
                     mlp_sparse=True, mlp_keep_ratio=0.123),
        max_new_tokens=16, block_length=8)

    assert seen, "MLP FILTER step never ran"
    assert all(abs(r - 0.123) > 1e-9 for r in seen), \
        f"adaptive MLP used the fixed cfg.mlp_keep_ratio: {seen}"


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

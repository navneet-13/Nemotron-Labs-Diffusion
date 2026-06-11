import torch


def _logits(model, ids):
    # Real forward returns NemotronLabsDiffusionOutputWithPast (has `.logits`, no
    # `last_hidden_state`); keep the fallbacks for robustness across model variants.
    out = model(ids)
    if hasattr(out, "logits"):
        return out.logits
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return out[0]


def test_sparse_forward_matches_dense_when_disabled(tiny):
    """With sparsity disabled (cache_state stays 0), bound forward == original output."""
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        ref = _logits(model, ids)
    apply_sparse_patch(model, SparseConfig(enabled=False))
    try:
        with torch.no_grad():
            got = _logits(model, ids)
    finally:
        remove_sparse_patch(model)
    assert torch.allclose(ref, got, atol=1e-4, rtol=1e-4)


def test_filter_step_then_sparse_step_runs(tiny):
    """A manual filter step populates the sparse cache; a sparse step consumes it."""
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    ctx = apply_sparse_patch(model, SparseConfig(keep_ratio=0.5, pool_kernel_size=1))
    try:
        ids = torch.randint(0, cfg.vocab_size, (1, 32))
        ctx.cache_state = 1
        with torch.no_grad():
            model(ids)                       # filter: builds sparse cache
        assert ctx.sparse_cache.is_set(0)
        ctx.cache_state = 2
        with torch.no_grad():
            out = model(ids[:, -4:])         # sparse step over a few new tokens
        assert out is not None
    finally:
        remove_sparse_patch(model)

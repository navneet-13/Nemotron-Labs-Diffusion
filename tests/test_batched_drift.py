import torch

from sparse_port.adaptive import cosine_drift_batched, adaptive_keep_ratio_batched


def test_cosine_drift_batched_per_row():
    ref = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    cur = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    sims = cosine_drift_batched(ref, cur)            # [2]
    assert sims.shape == (2,)
    assert abs(sims[0].item() - 1.0) < 1e-6 and abs(sims[1].item()) < 1e-6


def test_adaptive_keep_ratio_batched_shapes():
    sims = torch.tensor([0.9, 1.0, 0.0])
    kr, force = adaptive_keep_ratio_batched(sims, tau=0.9, base_ratio=0.5)
    assert kr.shape == (3,) and force.shape == (3,)
    assert abs(kr[0].item() - 0.75) < 1e-5 and bool(force[2]) is True


def test_batched_dynamic_filter_then_sparse_runs(tiny, monkeypatch):
    """Tiny-model CPU end-to-end: cfg.batched + cfg.dynamic, B=2, a FILTER step then a
    SPARSE step run without error, and the batched per-row drift fn is invoked with
    [B, F] ref/current returning a [B] sims tensor."""
    from sparse_port.patch import apply_sparse_patch
    from sparse_port.config import SparseConfig
    from sparse_port import adaptive

    model, cfg = tiny
    sp_cfg = SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.9,
                          batched=True, pool_kernel_size=1)
    ctx = apply_sparse_patch(model, sp_cfg)

    calls = {"n": 0}
    real = adaptive.cosine_drift_batched

    def spy(ref, current):
        # per-row drift: ref/current must be [B, F] with B == 2 (no scalar collapse).
        assert ref.dim() == 2 and current.dim() == 2
        assert ref.shape[0] == 2 and current.shape[0] == 2
        out = real(ref, current)
        assert out.shape == (2,)
        calls["n"] += 1
        return out

    monkeypatch.setattr(adaptive, "cosine_drift_batched", spy)

    ids = torch.randint(0, cfg.vocab_size, (2, 32))
    # FILTER: build a committed prefix first via a dense pass, then a filter pass.
    ctx.cache_state = 0
    with torch.no_grad():
        dense_out = model(ids, use_cache=True)
    past = dense_out.past_key_values if hasattr(dense_out, "past_key_values") else None

    ctx.cache_state = 1
    new = torch.randint(0, cfg.vocab_size, (2, 4))
    with torch.no_grad():
        model(new, past_key_values=past, use_cache=True)

    ctx.cache_state = 2
    with torch.no_grad():
        out = model(new, past_key_values=past, use_cache=True)
    assert out is not None
    # The batched drift fn was called at least once on a SPARSE step.
    assert calls["n"] >= 1

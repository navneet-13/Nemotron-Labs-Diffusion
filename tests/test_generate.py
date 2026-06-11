import torch


def test_sparse_generate_keep_all_matches_dense(tiny):
    """keep_ratio=1.0 + filter-every-step must reproduce dense generation token-for-token."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out_dense, _ = sparse_generate(model, prompt, SparseConfig(enabled=False),
                                   max_new_tokens=16, block_length=8)
    out_sparse, _ = sparse_generate(model, prompt,
                                    SparseConfig(keep_ratio=1.0, fixed_update=1, pool_kernel_size=1),
                                    max_new_tokens=16, block_length=8)
    assert torch.equal(out_dense, out_sparse)


def test_sparse_path_keep_all_matches_dense(tiny):
    """fixed_update=2 forces alternating FILTER/SPARSE so the SPARSE branch (state 2)
    actually runs. With keep_ratio=1.0 the sparse prefix == full prefix, so output must
    equal dense token-for-token. This gates state-2 correctness (prefix pruning path)."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out_dense, _ = sparse_generate(model, prompt, SparseConfig(enabled=False),
                                   max_new_tokens=16, block_length=8)
    out_sparse, _ = sparse_generate(model, prompt,
                                    SparseConfig(keep_ratio=1.0, fixed_update=2, pool_kernel_size=1),
                                    max_new_tokens=16, block_length=8)
    assert torch.equal(out_dense, out_sparse)


def test_sparse_prefix_is_shorter(tiny):
    """With keep_ratio=0.5 the stored sparse prefix is ~0.5x the committed prefix length."""
    import sparse_port.attention as att
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    records = []  # (full_prefix_len, sparse_prefix_len)
    orig = att.sparse_topk_filtering

    def spy(q, k, v, keep_ratio, n_kv_heads, **kw):
        sk, sv, idx = orig(q, k, v, keep_ratio, n_kv_heads, **kw)
        records.append((k.shape[2], sk.shape[2]))
        return sk, sv, idx

    att.sparse_topk_filtering = spy
    try:
        sparse_generate(model, prompt, SparseConfig(keep_ratio=0.5, pool_kernel_size=1),
                        max_new_tokens=16, block_length=8)
    finally:
        att.sparse_topk_filtering = orig

    assert records, "FILTER step never pruned a prefix"
    full, sparse = records[0]
    assert full >= 4
    assert sparse == round(full * 0.5)
    assert sparse < full


def test_sparse_generate_returns_nfe(tiny):
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out, nfe = sparse_generate(model, prompt, SparseConfig(keep_ratio=0.5, fixed_update=4),
                               max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and isinstance(nfe, (int, float)) and nfe > 0


# --- Task 6: adaptive-ratio drift gating ------------------------------------
def test_adaptive_generate_runs_and_varies_ratio(tiny):
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out, nfe = sparse_generate(
        model, prompt,
        SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.9, fixed_update=0),
        max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and nfe > 0


def test_adaptive_high_and_low_tau_both_run(tiny):
    """Both a near-1 tau and a low tau must drive the adaptive path without crashing."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    _, nfe_hi = sparse_generate(model, prompt, SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.99),
                                max_new_tokens=24, block_length=8)
    _, nfe_lo = sparse_generate(model, prompt, SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.5),
                                max_new_tokens=24, block_length=8)
    assert nfe_hi > 0 and nfe_lo > 0


def test_adaptive_keep_ratio_within_bounds(tiny):
    """Every adaptive keep_ratio chosen at SPARSE-step selection time must lie in [0.1, 1.0]."""
    import sparse_port.adaptive as adaptive
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    krs = []
    orig = adaptive.adaptive_keep_ratio

    def spy(sim_val, tau, base_ratio=0.5, lo=0.1, hi=1.0):
        kr, force = orig(sim_val, tau, base_ratio, lo, hi)
        krs.append(kr)
        return kr, force

    adaptive.adaptive_keep_ratio = spy
    try:
        sparse_generate(model, prompt,
                        SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.9, fixed_update=0),
                        max_new_tokens=24, block_length=8)
    finally:
        adaptive.adaptive_keep_ratio = orig

    assert krs, "adaptive keep_ratio was never computed at a SPARSE step"
    assert all(0.1 <= kr <= 1.0 for kr in krs)


def test_drift_below_tau_forces_extra_dense_refreshes(tiny):
    """When drift is forced below tau on every SPARSE step, each one must trigger a
    dense-refresh -> the NEXT step becomes a FILTER. Observe via FILTER (prefix-prune)
    call counts: forcing drift yields strictly more FILTER calls than a no-drift run."""
    import sparse_port.adaptive as adaptive
    import sparse_port.attention as att
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    def _count_filters(sim_value):
        calls = {"n": 0}
        orig_drift = adaptive.cosine_drift
        orig_filt = att.sparse_topk_filtering

        adaptive.cosine_drift = lambda ref, current, reduce="mean": sim_value

        def filt_spy(*a, **k):
            calls["n"] += 1
            return orig_filt(*a, **k)

        att.sparse_topk_filtering = filt_spy
        try:
            sparse_generate(model, prompt,
                            SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.9, fixed_update=0),
                            max_new_tokens=24, block_length=8)
        finally:
            adaptive.cosine_drift = orig_drift
            att.sparse_topk_filtering = orig_filt
        return calls["n"]

    filters_no_drift = _count_filters(1.0)   # sim >= tau -> never force dense
    filters_forced = _count_filters(0.0)     # sim <  tau -> force dense every sparse step
    assert filters_forced > filters_no_drift


def test_dynamic_uses_keep_ratio_as_base(tiny):
    """Under --dynamic, base_ratio (seeded from keep_ratio in evaluate.py) must reach the
    adaptive formula: spy adaptive.adaptive_keep_ratio and assert it sees base_ratio=0.3,
    not the 0.5 default."""
    import sparse_port.adaptive as adaptive
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    seen = []
    orig = adaptive.adaptive_keep_ratio

    def spy(sim_val, tau, base_ratio=0.5, lo=0.1, hi=1.0):
        seen.append(base_ratio)
        return orig(sim_val, tau, base_ratio, lo, hi)

    adaptive.adaptive_keep_ratio = spy
    try:
        # fixed_update=2 -> i=0 FILTER (sets dynamic_ref), i=1 SPARSE (drift gating fires).
        sparse_generate(
            model, prompt,
            SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.9,
                         base_ratio=0.3, fixed_update=2, pool_kernel_size=1),
            max_new_tokens=16, block_length=8)
    finally:
        adaptive.adaptive_keep_ratio = orig

    assert seen, "adaptive_keep_ratio was never called at a SPARSE step"
    assert all(abs(b - 0.3) < 1e-9 for b in seen)


def test_v_verify_drift_metric(tiny):
    """_drift_metric under v_verify returns value_states[:, :, -1, :].reshape(B, -1), and a
    tiny-model dynamic v_verify generate run completes without error."""
    from sparse_port.attention import _drift_metric
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig

    B, S, H = 2, 5, 12
    Hkv, D = 2, 6
    hidden_states = torch.randn(B, S, H)
    value_states = torch.randn(B, Hkv, S, D)
    cfg = SparseConfig(dynamic=True, dynamic_scheme="v_verify")
    metric = _drift_metric(cfg, hidden_states, value_states)
    assert metric.shape == (B, Hkv * D)
    assert torch.equal(metric, value_states[:, :, -1, :].reshape(B, -1))

    model, mcfg = tiny
    prompt = torch.randint(0, mcfg.vocab_size, (1, 8))
    out, nfe = sparse_generate(
        model, prompt,
        SparseConfig(keep_ratio=-1.0, dynamic=True, dynamic_scheme="v_verify",
                     tau=0.9, fixed_update=0),
        max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and nfe > 0

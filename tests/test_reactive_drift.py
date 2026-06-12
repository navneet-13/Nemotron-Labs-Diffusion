"""Sparse-dLLM same-step reactive drift gating (cfg.reactive_drift=True).

Reactive measures drift + refreshes the cache the SAME step the drift is detected;
the default deferred path defers the refresh to the NEXT step. These tests pin that
same-step behavior and the attention->MLP per-layer cache_state coordination, and
confirm reactive_drift=False leaves the deferred path unchanged.
"""
import torch


def _filter_steps(model, prompt, cfg, sim_value, mlp=False, block_length=8, max_new_tokens=24):
    """Run sparse_generate forcing cosine_drift to `sim_value` and record the set of
    denoise step indices (ctx.step) at which a cache REBUILD happened -- attention's
    sparse_topk_filtering (mlp=False) or the MLP's mlp_topk_indices (mlp=True). A rebuild
    on a given step == that step ran as a FILTER."""
    import sparse_port.adaptive as adaptive
    import sparse_port.attention as att
    import sparse_port.mlp as mlpmod
    from sparse_port.generate import sparse_generate

    steps = set()
    orig_drift = adaptive.cosine_drift
    adaptive.cosine_drift = lambda ref, current, reduce="mean": sim_value

    # Spy ONLY the component under test (attention rebuild vs MLP rebuild) so the
    # recorded steps isolate that component's same-step FILTER decision.
    if mlp:
        orig_target = mlpmod.mlp_topk_indices
    else:
        orig_target = att.sparse_topk_filtering

    def spy(*a, **k):
        steps.add(model._sparse_ctx.step)
        return orig_target(*a, **k)

    if mlp:
        mlpmod.mlp_topk_indices = spy
    else:
        att.sparse_topk_filtering = spy
    try:
        sparse_generate(model, prompt, cfg, max_new_tokens=max_new_tokens,
                        block_length=block_length)
    finally:
        adaptive.cosine_drift = orig_drift
        if mlp:
            mlpmod.mlp_topk_indices = orig_target
        else:
            att.sparse_topk_filtering = orig_target
    return steps


def test_reactive_drift_forces_dense_same_step(tiny):
    """fixed_update=0 -> only step i=0 is a scheduled FILTER; i>=1 are SPARSE. Forcing
    drift below tau on every step: REACTIVE rebuilds the prefix on the SAME drifted step
    (so a FILTER lands on step 1), whereas DEFERRED promotes the NEXT step (its first
    drift-driven FILTER lands on step 2, never step 1)."""
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    base = dict(keep_ratio=-1, dynamic=True, tau=0.9, fixed_update=0, pool_kernel_size=1)
    reactive_steps = _filter_steps(
        model, prompt, SparseConfig(reactive_drift=True, **base), sim_value=0.0)
    deferred_steps = _filter_steps(
        model, prompt, SparseConfig(reactive_drift=False, **base), sim_value=0.0)

    # Reactive filters the SAME step the drift is seen (step 1 is SPARSE-scheduled but
    # goes dense reactively); deferred never filters step 1 (it defers to step 2).
    assert 1 in reactive_steps, f"reactive did not filter same-step; steps={reactive_steps}"
    assert 1 not in deferred_steps, f"deferred filtered same-step unexpectedly; {deferred_steps}"


def test_reactive_mlp_follows_layer_cache_state(tiny):
    """With mlp_sparse + reactive, when attention forces a layer dense same-step the
    same-layer MLP must also FILTER same-step (mlp_topk_indices called). Deferred MLP
    follows the shared scheduled cache_state, so it does NOT filter the drifted SPARSE
    step. Observe via the step indices at which mlp_topk_indices is called."""
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    base = dict(keep_ratio=-1, dynamic=True, tau=0.9, fixed_update=0,
                pool_kernel_size=1, mlp_sparse=True)
    reactive_steps = _filter_steps(
        model, prompt, SparseConfig(reactive_drift=True, **base), sim_value=0.0, mlp=True)
    deferred_steps = _filter_steps(
        model, prompt, SparseConfig(reactive_drift=False, **base), sim_value=0.0, mlp=True)

    assert 1 in reactive_steps, f"reactive MLP did not filter same-step; {reactive_steps}"
    assert 1 not in deferred_steps, f"deferred MLP filtered same-step; {deferred_steps}"


def test_reactive_disabled_equals_deferred(tiny):
    """reactive_drift defaults to False; constructing it explicitly False (or omitting it)
    must produce byte-identical generation across a few configs -- i.e. adding the flag did
    not perturb the deferred path."""
    from sparse_port.config import SparseConfig
    from sparse_port.generate import sparse_generate
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    configs = [
        dict(keep_ratio=-1, dynamic=True, tau=0.9, fixed_update=0),
        dict(keep_ratio=-1, dynamic=True, tau=0.9, fixed_update=2,
             mlp_sparse=True, pool_kernel_size=1),
        dict(keep_ratio=0.5, fixed_update=4, pool_kernel_size=1),
    ]
    for kw in configs:
        out_default, nfe_d = sparse_generate(
            model, prompt, SparseConfig(**kw), max_new_tokens=16, block_length=8)
        out_explicit, nfe_e = sparse_generate(
            model, prompt, SparseConfig(reactive_drift=False, **kw),
            max_new_tokens=16, block_length=8)
        assert torch.equal(out_default, out_explicit) and nfe_d == nfe_e, f"config {kw}"


def test_reactive_mlp_dense_step_is_dense(tiny):
    """Regression: on the post-block causal refresh the generate loop sets
    ctx.cache_state=0, but attention returns via the dense passthrough BEFORE
    _reactive_drift_step runs, so ctx.layer_cache_state[L] is STALE (the last denoise
    step's value, usually 2=sparse). The MLP must NOT use that stale state on a dense
    (cache_state==0) forward -- it must run dense (_orig_forward), or it corrupts the
    refreshed KV cache / next-block seed. Mirrors the exact loop sequence."""
    from sparse_port.config import SparseConfig
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    model, _ = tiny
    sp = SparseConfig(keep_ratio=-1, dynamic=True, tau=0.9, reactive_drift=True,
                      mlp_sparse=True, mlp_keep_ratio=0.5)
    ctx = apply_sparse_patch(model, sp)
    try:
        mlp = next(m for m in model.modules()
                   if hasattr(m, "gate_proj") and hasattr(m, "down_proj")
                   and hasattr(m, "_orig_forward"))
        L = mlp.layer_idx
        H = mlp.gate_proj.weight.shape[1]

        # 1) A FILTER denoise step populates the delta caches (mlp_idx/stale_act/out_cache)
        #    from a DIFFERENT input, so a wrongly-taken delta path would be detectably stale.
        x_filter = torch.randn(1, 4, H)
        ctx.cache_state = 1
        ctx.layer_cache_state[L] = 1
        mlp.forward(x_filter)
        assert ctx.mlp_idx[L] is not None, "FILTER step did not populate the MLP delta cache"

        # 2) Post-block dense refresh: loop sets ctx.cache_state=0, but layer_cache_state[L]
        #    still holds the stale 2 (sparse) from the prior denoise step.
        ctx.layer_cache_state[L] = 2
        ctx.cache_state = 0
        x_refresh = torch.randn(1, 4, H)
        out = mlp.forward(x_refresh)
        dense = mlp._orig_forward(x_refresh)
        assert torch.allclose(out, dense, atol=1e-5), \
            "reactive MLP used stale layer_cache_state on a dense (cache_state==0) refresh"
    finally:
        remove_sparse_patch(model)

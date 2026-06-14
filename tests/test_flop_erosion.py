import importlib.util, pathlib
import pytest
import torch

# Load scripts/flop_analysis.py as a module (it's a script, not a package member).
_spec = importlib.util.spec_from_file_location(
    "flop_analysis",
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "flop_analysis.py",
)
flop_analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flop_analysis)


def test_accum_divergence_records_votes_and_spread():
    acc = flop_analysis.Accum()
    # 2 steps: step A 1-of-3 rows force dense, kr [0.5,0.5,1.0]; step B 0-of-3, kr [0.5,0.5,0.5]
    acc.record_divergence(torch.tensor([False, False, True]), torch.tensor([0.5, 0.5, 1.0]))
    acc.record_divergence(torch.tensor([False, False, False]), torch.tensor([0.5, 0.5, 0.5]))
    assert acc.div_steps == 2
    assert acc.force_vote_hist == {0: 1, 1: 1}          # one step with 0 votes, one with 1
    # mean spread = ((1.0-0.6667) + (0.5-0.5)) / 2 ~= 0.1667
    assert abs(acc.avg_kr_spread() - ((1.0 - (2.0/3.0)) / 2.0)) < 1e-6
    assert abs(acc.avg_attn_keep() - 0.0) < 1e-9        # no keep_num recorded yet


def test_accum_attn_keep_average():
    acc = flop_analysis.Accum()
    acc.attn_keep_sum = 30
    acc.attn_keep_calls = 3
    assert abs(acc.avg_attn_keep() - 10.0) < 1e-9


def test_accum_avg_kr_spread_empty_is_zero():
    acc = flop_analysis.Accum()
    assert acc.avg_kr_spread() == 0.0


def test_force_dense_share_over_div_steps_not_pct_sparse():
    """force_dense_share is a fraction of div_steps (drift-measured steps), independent
    of the sparse/filter/dense step counts -- the two denominators must not be conflated."""
    acc = flop_analysis.Accum()
    # 3 of 4 drift-measured steps had >=1 row voting dense.
    for fv, kv in [([True, False], [1.0, 0.5]), ([True, True], [1.0, 1.0]),
                   ([False, True], [0.5, 1.0]), ([False, False], [0.5, 0.5])]:
        acc.record_divergence(torch.tensor(fv), torch.tensor(kv))
    assert acc.div_steps == 4
    assert abs(acc.force_dense_share() - 75.0) < 1e-9       # 3/4 over div_steps
    # %SPARSE uses a DIFFERENT denominator (step counters), here untouched -> 0 sparse steps.
    acc.filter_steps = 10
    assert acc.pct_sparse() == 0.0                          # unaffected by force votes
    assert acc.force_dense_share() == 75.0                  # still over div_steps, not steps


def test_force_dense_share_empty_is_zero():
    assert flop_analysis.Accum().force_dense_share() == 0.0


@pytest.mark.gpu
def test_run_config_batched_populates_divergence():
    """B=2 erosion run on the real model populates the divergence accumulators sanely:
    force-vote histogram sums to div_steps, kr spread >= 0, keep_num counted."""
    import torch
    from sparse_port.loader import load_model
    from sparse_port.config import SparseConfig

    model, tok = load_model(device="cuda", dtype=torch.bfloat16)
    try:
        set_accum = flop_analysis.install_instrumentation()
        cfg = SparseConfig(enabled=True, keep_ratio=-1.0, dynamic=True, tau=0.9,
                           base_ratio=0.5, fixed_update=8, per_head=True, pool_kernel_size=3,
                           batched=True, mlp_sparse=True, reactive_drift=True)

        class _Args:
            block_length = 8
            max_new_tokens = 64
            threshold = 0.9
            batch_size = 2
        qs = flop_analysis.load_gsm8k(4)
        acc = flop_analysis.run_config_batched(model, tok, qs, cfg, set_accum, _Args())

        assert acc.div_steps > 0
        assert sum(acc.force_vote_hist.values()) == acc.div_steps
        assert acc.avg_kr_spread() >= 0.0
        assert acc.attn_keep_calls > 0
    finally:
        del model
        torch.cuda.empty_cache()


def test_build_erosion_config_is_adaptive_reactive_mlp():
    cfg = flop_analysis.build_erosion_config()
    assert cfg.enabled and cfg.dynamic and cfg.batched
    assert cfg.keep_ratio == -1.0 and cfg.tau == 0.9 and cfg.base_ratio == 0.5
    assert cfg.mlp_sparse and cfg.reactive_drift
    assert cfg.fixed_update == 8 and cfg.per_head and cfg.pool_kernel_size == 3


def test_render_erosion_table_has_one_row_per_batch():
    rows = [
        {"batch": 1, "pct_sparse": 60.0, "attn_ratio": 0.77, "mlp_ratio": 0.74,
         "total_reduction": 21.0, "avg_attn_keep": 90.0, "avg_mlp_keep": 0.55,
         "avg_kr_spread": 0.0, "force_vote_hist": {0: 100}, "div_steps": 100,
         "force_dense_share": 0.0},
        {"batch": 2, "pct_sparse": 50.0, "attn_ratio": 0.80, "mlp_ratio": 0.78,
         "total_reduction": 17.0, "avg_attn_keep": 95.0, "avg_mlp_keep": 0.58,
         "avg_kr_spread": 0.05, "force_vote_hist": {0: 60, 1: 40}, "div_steps": 100,
         "force_dense_share": 40.0},
    ]
    md = flop_analysis.render_erosion_table(rows)
    assert "| 1 |" in md and "| 2 |" in md
    assert "%SPARSE" in md
    # caption must name both drivers and warn the vote share is not 1 - %SPARSE
    assert "Driver A" in md and "Driver B" in md
    assert "1 - %SPARSE" in md
    assert "force-dense share" in md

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

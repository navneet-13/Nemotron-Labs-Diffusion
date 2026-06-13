import importlib.util, pathlib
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

import math
import torch
from sparse_port.adaptive import cosine_drift, adaptive_keep_ratio


def test_cosine_drift_identical_is_one():
    x = torch.randn(1, 32)
    assert abs(cosine_drift(x, x.clone()) - 1.0) < 1e-5


def test_cosine_drift_orthogonal_is_zero():
    a = torch.tensor([[1.0, 0.0]]); b = torch.tensor([[0.0, 1.0]])
    assert abs(cosine_drift(a, b)) < 1e-6


def test_adaptive_ratio_at_sim_equals_tau():
    # progress=0, factor=1.5 -> 0.5*1.5 = 0.75
    kr, force = adaptive_keep_ratio(sim_val=0.9, tau=0.9, base_ratio=0.5)
    assert abs(kr - 0.75) < 1e-6 and force is False


def test_adaptive_ratio_at_sim_one_is_low():
    # progress=1, factor=0.5 -> 0.25
    kr, _ = adaptive_keep_ratio(sim_val=1.0, tau=0.9, base_ratio=0.5)
    assert abs(kr - 0.25) < 1e-6


def test_adaptive_ratio_below_tau_forces_dense_and_clamps_high():
    kr, force = adaptive_keep_ratio(sim_val=0.0, tau=0.9, base_ratio=0.5)
    assert force is True and kr <= 1.0 and kr >= 0.1


def test_adaptive_ratio_clamped_to_bounds():
    kr, _ = adaptive_keep_ratio(sim_val=5.0, tau=0.9, base_ratio=0.5)
    assert kr == 0.1

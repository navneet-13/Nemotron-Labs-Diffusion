"""Cosine-drift metric and the adaptive keep-ratio formula (from sparse_dynamic_ratio_forward)."""
import torch


def cosine_drift(ref, current, reduce="mean"):
    """Cosine similarity between reference and current metric tensors.
    ref/current: [B, F]. Reduces over batch to a python float (Phase-1 scalar)."""
    sim = torch.nn.functional.cosine_similarity(ref.float(), current.float(), dim=-1)  # [B]
    if reduce == "max":
        return float(sim.max())
    return float(sim.mean())


def adaptive_keep_ratio(sim_val, tau, base_ratio=0.5, lo=0.1, hi=1.0):
    """Returns (keep_ratio, force_dense). High sim -> fewer columns; sim<tau -> rebuild dense."""
    progress = (sim_val - tau) / (1.0 - tau + 1e-9)
    factor = 1.5 - progress
    kr = max(lo, min(hi, base_ratio * factor))
    force_dense = sim_val < tau
    return kr, force_dense

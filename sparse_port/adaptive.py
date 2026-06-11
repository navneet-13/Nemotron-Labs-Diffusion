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


def cosine_drift_batched(ref, current):
    """Per-row (per-sequence) cosine similarity -- NO scalar reduction (Phase 2).

    ref/current: [B, F] -> returns a [B] tensor of per-row cosine sims, so each
    sequence in the batch gets its own drift measurement (vs the scalar
    batch-mean `cosine_drift`)."""
    return torch.nn.functional.cosine_similarity(ref.float(), current.float(), dim=-1)  # [B]


def adaptive_keep_ratio_batched(sims, tau, base_ratio=0.5, lo=0.1, hi=1.0):
    """Vectorized per-row adaptive keep-ratio + force-dense gate (Phase 2).

    sims: [B] per-sequence cosine sims -> returns (kr [B] float, force [B] bool).
    Uses eps 1e-9 to match the scalar `adaptive_keep_ratio` convention in this repo."""
    progress = (sims - tau) / (1.0 - tau + 1e-9)
    kr = (base_ratio * (1.5 - progress)).clamp(lo, hi)        # [B]
    force = sims < tau                                        # [B] bool
    return kr, force

# Nemotron-Labs-Diffusion-8B — MLP SwiGLU captured-mass / skew probe

**Model:** nvidia/Nemotron-Labs-Diffusion-8B (34 layers, hidden=4096, intermediate=14336, SwiGLU)

**Probe:** 16 GSM8K problems, captured over denoising-step forward passes during block-diffusion `generate` (block_length=8, threshold=0.9, max_new_tokens=256). ~17,718 token-activations/layer.

**Importance (dense-aware):** per neuron j, `importance_j = mean_t |h_j| * ||down_proj[:,j]||_2` — the mass each intermediate neuron contributes to the MLP **output**. `h = silu(gate_proj(x)) * up_proj(x)`. Table values = **fraction of the 14336 neurons (sorted by importance) needed to capture X% of total mass** (lower = more skewed = more prunable).

## Captured-mass table (neurons-fraction needed), dense-aware

| segment | 70% | 80% | 90% | 95% |
|---|---|---|---|---|
| early | 58.7% | 70.9% | 84.4% | 91.7% |
| mid | 59.9% | 71.8% | 84.7% | 91.9% |
| late | 55.4% | 68.2% | 82.7% | 90.8% |
| **median layer** | 59.6% | 71.6% | 84.7% | 91.8% |

Sparse-dLLM SwiGLU reference (Qwen): **~69% of neurons for 80% mass** (`|h|`-only metric). The dense-aware metric used above is stricter (weights neurons by their output-row norm).

### Comparison: plain `|h_j|`-only metric (no down_proj weighting)

| stat | 80% | 90% |
|---|---|---|
| median layer | 72.1% | 85.0% |

## Feasibility verdict

**NO-GO-ish (flat).** 90% mass needs 85% of neurons — keep_ratio must stay near 1.0 to avoid damaging the output; column sparsity buys little.

- 80% mass: median layer needs **72%** of neurons.
- 90% mass: median layer needs **85%** of neurons.

## Recommended starting keep_ratio

- **Uniform:** keep_ratio ≈ **0.85** captures ~90% output mass in the median layer. For an accuracy-preserving first port, round up (e.g. 0.95) to give margin.

- **Per-layer scheduling (marginal):** 90%-mass keep_ratio differs by third — early≈0.84, mid≈0.85, late≈0.83 (spread 0.02). Mid layers are typically densest (least prunable); give them a higher keep_ratio and prune early/late harder.

Per-layer 90%-mass keep_ratios (layer 0..33): 0.82, 0.83, 0.83, 0.85, 0.85, 0.85, 0.86, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.84, 0.85, 0.85, 0.84, 0.85, 0.84, 0.85, 0.85, 0.86, 0.86, 0.86, 0.85, 0.86, 0.86, 0.85, 0.84, 0.84, 0.84, 0.82, 0.78, 0.68

## Caveat

Captured-mass ≥90% is a **necessary precondition, not a guarantee** of accuracy. Zeroing the tail still perturbs every downstream layer and errors compound across denoising steps. The real test is a GSM8K accuracy run with column sparsity actually applied at the recommended keep_ratio.

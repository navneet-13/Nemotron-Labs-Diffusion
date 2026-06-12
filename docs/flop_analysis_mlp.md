# Delta-cache MLP sparsity: measured FLOP-reduction analysis

_Model: Nemotron-Labs-Diffusion-8B (hidden=4096, layers=34, n_q_heads=32, n_kv_heads=8, head_dim=128, intermediate=14336). GQA, SwiGLU MLP._

_Measured on 6 GSM8K problems, block_length=8, max_new_tokens=128, threshold=0.9. Attention is adaptive column-sparsity throughout; the MLP variants add delta-cache SwiGLU sparsity at the stated keep_ratio._

This extends `flop_analysis.md` to the delta-cache MLP. FLOP counts are **matmul-only** (2x multiply-add convention).

## How the delta-cache MLP spends FLOPs

Per MLP forward call (per token), by `cache_state`:

```
FILTER (cs=1): full SwiGLU = 2 * hidden * intermediate * 3   (gate+up+down, ALL neurons)
               + pick top-k kept neurons; cache idx / stale_act[idx] / full out
SPARSE (cs=2): gate/up/down over ONLY k = keep_ratio*intermediate kept neurons
               ~ keep_ratio * (2 * hidden * intermediate * 3)  + a cheap cached-output add
dense  (cs=0): full (prefill / post-block refresh / dense config) -- excluded from ratio
```
`realized_mlp_ratio = sum(realized matmul) / sum(dense-equivalent matmul)` over denoise steps (cache_state 1/2). The realized kept-neuron count is read directly from `ctx.mlp_idx[layer]` at each SPARSE step.

**Why realized reduction < (1 - keep_ratio):** FILTER steps run the FULL dense 3-projection MLP to rebuild the kept-neuron cache. Only SPARSE steps actually skip neurons. So the realized reduction is diluted by the FILTER fraction -- exactly the same FILTER-dilution effect as in the attention analysis.

## Per-layer FLOP shares at the measured avg kv_len

At avg kv_len **162** (GSM8K, measured over denoise calls):

| component | share of per-layer FLOPs |
|---|---:|
| attn kv-dependent term (QK^T + Attn.V) | 0.60% |
| QKV proj + out proj | 19.11% |
| **MLP (SwiGLU gate+up+down)** | **80.28%** |

The MLP dominates, so MLP sparsity is where total-model FLOP savings actually come from at these lengths.

## Measured realized MLP reduction

| config | keep_ratio | realized MLP ratio | realized MLP reduction | %SPARSE MLP steps | S/F/D steps |
|---|---:|---:|---:|---:|---:|
| adaptive+mlp0.5 | 0.5 | 0.7366 | 26.34% | 52.7% | 226/203/0 |
| adaptive+mlp0.7 | 0.7 | 0.8396 | 16.04% | 53.5% | 209/182/0 |

- **adaptive+mlp0.5**: ideal per-SPARSE-step reduction would be `1 - keep_ratio = 50.00%`, but only **52.7%** of denoise MLP steps are SPARSE (the rest are FILTER = full dense), so the realized MLP reduction is **26.34%**.
- **adaptive+mlp0.7**: ideal per-SPARSE-step reduction would be `1 - keep_ratio = 30.00%`, but only **53.5%** of denoise MLP steps are SPARSE (the rest are FILTER = full dense), so the realized MLP reduction is **16.04%**.

## Combined total-model FLOP reduction

`total = attn_share*(1 - attn_realized) + mlp_share*(1 - mlp_realized)` at the measured avg kv_len. Attention is adaptive column-sparsity (realized ratio 0.7653, attn-term reduction 23.47%).

| approach | total-model FLOP reduction |
|---|---:|
| attention-adaptive alone | 0.14% |
| MLP-0.5 alone | 21.15% |
| MLP-0.7 alone | 12.87% |
| **attention-adaptive + MLP-0.5 (combined)** | **21.29%** |
| attention-adaptive + MLP-0.7 (combined) | 13.02% |

## Honest bottom line

At GSM8K lengths (avg kv_len ~162), delta-cache MLP at keep_ratio 0.5 delivers a realized MLP-matmul reduction of only **26.34%** (not the nominal 50.00%), because only **52.7%** of denoise MLP steps are SPARSE and FILTER steps run full dense -- which, against the MLP's 80.28% share of per-layer FLOPs, is **21.15%** of total-model FLOPs, vs 0.14% from attention column-sparsity alone, for a combined **21.29%**.

## Caveats

- **Matmul-only:** counts gate/up/down (and attention) matmuls only. The delta path also does a cached-output add (cheap, uncounted) and the FILTER step's top-k selection + caching (uncounted).

- **No weight-memory savings:** delta-cache still loads ALL MLP weights (gate/up/down over the full intermediate); it only skips *computing* dropped neurons on SPARSE steps. There is no reduction in parameter memory or weight I/O.

- **FILTER refreshes dilute savings:** the realized reduction scales with the SPARSE fraction; tuning `fixed_update` / drift thresholds to raise %SPARSE raises the realized MLP reduction (at the usual accuracy trade-off).

- **Denoise-phase only:** prefill and post-block KV refresh (cache_state 0) run the full dense MLP and are excluded from the ratio (one-time / shared across configs), matching the attention analysis.

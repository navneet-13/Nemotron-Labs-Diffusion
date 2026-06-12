# Adaptive-MLP (follows attention's per-step ratio): measured FLOP reduction

_Model: Nemotron-Labs-Diffusion-8B (hidden=4096, layers=34, n_q_heads=32, n_kv_heads=8, head_dim=128, intermediate=14336). GQA, SwiGLU MLP._

_Measured on 6 GSM8K problems, block_length=8, max_new_tokens=128, threshold=0.9, tau=0.9. Attention is adaptive column-sparsity (keep_ratio=-1, dynamic, base_ratio=0.5); the MLP delta-cache FOLLOWS attention's per-step adaptive keep_ratio (no fixed mlp_keep_ratio)._

FLOP counts are **matmul-only** (2x multiply-add convention). The realized kept-neuron count `k` is read directly from `ctx.mlp_idx[layer]` at each SPARSE step, so it reflects the ACTUAL per-step adaptive ratio the MLP used.

## Configs

- **deferred-adaptive** (`reactive_drift=False`) — matches the 91.0% accuracy run.

- **reactive-adaptive** (`reactive_drift=True`) — matches the 91.5% accuracy run.

## Per-layer FLOP shares at the measured avg kv_len

At avg kv_len **162** (GSM8K, over denoise calls):

| component | share of per-layer FLOPs |
|---|---:|
| attn kv-dependent term (QK^T + Attn.V) | 0.60% |
| QKV proj + out proj | 19.11% |
| **MLP (SwiGLU gate+up+down)** | **80.28%** |

## Realized reduction (deferred vs reactive adaptive-MLP)

| config | avg MLP keep frac | %SPARSE (MLP) | realized MLP reduction | realized attn reduction | total-model FLOP reduction |
|---|---:|---:|---:|---:|---:|
| deferred-adaptive | 0.5523 | 58.4% | 26.13% | 25.18% | **21.13%** |
| reactive-adaptive | 0.6073 | 50.3% | 19.75% | 27.80% | **16.02%** |

`total-model = attn_share*(1 - attn_realized) + mlp_share*(1 - mlp_realized)` at the measured avg kv_len. `%SPARSE` and `avg MLP keep frac` are over ALL denoise MLP layer calls (every layer, not just layer 0) — important because in reactive mode layers make independent FILTER/SPARSE decisions. `avg MLP keep frac` is the mean kept-neuron fraction `k/I` over SPARSE delta-path calls (the effective MLP keep ratio).

## Per-config detail

| config | realized MLP ratio | MLP total-model | realized attn ratio | attn total-model | S/F/D MLP calls |
|---|---:|---:|---:|---:|---:|
| deferred-adaptive | 0.7387 | 20.98% | 0.7482 | 0.15% | 8772/6256/0 |
| reactive-adaptive | 0.8025 | 15.85% | 0.7220 | 0.17% | 7232/7150/0 |

## Caveats

- **Matmul-only:** counts gate/up/down (and attention QK^T/Attn.V/QKV/out) matmuls only. The delta path's cached-output add and the FILTER step's top-k selection are uncounted; no weight-memory / weight-I/O savings (all MLP weights still loaded).

- **FILTER dilution:** only SPARSE steps skip neurons; FILTER steps run the full dense MLP, so realized MLP reduction < (1 - avg_keep_frac).

- **Denoise-phase only:** prefill and post-block KV/MLP refresh (cache_state 0) run dense and are excluded from the ratio (one-time / shared).

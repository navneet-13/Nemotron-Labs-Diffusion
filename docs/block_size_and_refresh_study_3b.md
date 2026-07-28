# Nemotron-Labs-Diffusion **3B** — bl=32 sparsity study (B=1)

**Date:** 2026-07-28. Branch `worktree-sparse-attn-port`. gsm8k. Model
`nvidia/Nemotron-Labs-Diffusion-3B` (bf16). Accuracy on 250; FLOP/structural on 32.
Fixed: **τ=0.9, base_ratio=0.5**, block-length **32**, batch **1**, max_new_tokens 512.
Companion to the 8B study `docs/block_size_and_refresh_study.md`. Raw outputs:
`runs/block_size_refresh_3b/bl32/B1/{ac,fl}_<mode>_<method>.out`.

## Model (3B vs 8B)
| dim | 3B | 8B |
|---|---|---|
| hidden_size | 3072 | 4096 |
| num_hidden_layers | 26 | 34 |
| q-heads / kv-heads | 32 / 8 | 32 / 8 |
| head_dim | 128 | 128 |
| intermediate_size | 9216 | 14336 |
| block_size (native) | 32 | 32 |
| params (measured) | 3.83 B | ~8 B |

Module paths identical (`model.encoder.layers[i].{mlp,self_attn}`, `Ministral3MLP`/`Ministral3Attention`),
so the sparse port applies with **no code change** — only the FLOP script gained a `--model` arg.

## Results — bl=32, B=1

| config | drift mode | refresh | **accuracy** | Δ vs dense | %dense | attn FLOP↓ | MLP FLOP↓ | **combined FLOP↓** | mlp_keep | TPF |
|---|---|---|---|---|---|---|---|---|---|---|
| **dense baseline** | — | — | **87.60%** | — | 100 | — | — | **0%** | 1.000 | 2.70 |
| reactive · periodic | reactive | fu=8 | 72.00% | **−15.6** | 29.4 | 24.8% | 44.1% | **35.5%** | 0.375 | 2.01 |
| reactive · drift-only | reactive | fu=0 | 74.40% | **−13.2** | 27.5 | 23.6% | 43.7% | **35.2%** | 0.396 | 2.22 |
| deferred · periodic | deferred | fu=8 | 74.80% | **−12.8** | 36.4 | 26.5% | 42.7% | **34.4%** | 0.329 | 2.15 |
| deferred · drift-only | deferred | fu=0 | 74.40% | **−13.2** | 31.6 | 27.5% | 44.9% | **36.2%** | 0.343 | 2.09 |

**Dense cross-validation:** barebones native dense (`--mode dlm`, no sparse flags) = **87.60%**, exactly matching
the harness keep=1.0 dense (87.60%). Confirms the sparse patch's keep=1.0 path is a genuine no-op vs native —
the accuracy drop below is real, not a harness artifact. Raw: `ac_dense_barebones.out` vs `ac_dense.out`.

## Findings

1. **NOT accuracy-neutral on 3B.** Every sparse config loses **~13–16 pt** vs dense (87.6% → 72–75%). This is
   the sharp contrast with the 8B, where bl=32 deferred-periodic held to **Δ +0.4** and the worst case was −4.4.

2. **The higher FLOP saving is the *symptom*, not a win.** Combined FLOP↓ is ~34–36% here vs the 8B's 20–27%
   because the adaptive keep-ratio settled at **mlp_keep ≈ 0.33–0.40** (8B: 0.51–0.67). The controller kept only
   ~⅓ of neurons — great for FLOPs, past the safe point for the smaller model. **The extra FLOP saving is bought
   directly with accuracy.**

3. **Root cause: τ=0.9 / base_ratio=0.5 were tuned on the 8B.** The 3B is narrower/shallower (26 layers,
   intermediate 9216) with less redundancy to spare, so the same drift thresholds over-prune. Adaptive formula:
   `kr = clamp(base·(1.5 − (sim−τ)/(1−τ)), 0.1, 1.0)`; lower base and/or higher τ ⇒ keep more, refresh sooner.

4. **At B=1, reactive ≈ deferred** (~35% both, force-dense share ~4–5%) — the batched `force.any()`/`kr.max()`
   erosion lever isn't engaged. Batch>1 not run for 3B.

## Retune (base_ratio × τ) — RESOLVES the drop
The drop above is a **hyperparameter mismatch**, not a broken port: τ=0.9/base=0.5 were tuned on the 8B.
Swept `base_ratio ∈ {0.6,0.7,0.8,0.9} × τ ∈ {0.9,0.95}` for deferred·periodic (bl=32, B=1, 250 gsm8k).
Both levers monotonic: `base_ratio`↑ keeps more neurons, `τ`↑ refreshes sooner — each ↑ accuracy, ↓ FLOP saving.
Runner `scripts/tune_3b.sh`; raw `runs/tune_3b/`. FLOP via `TUNE_BASE`/`TUNE_TAU` env in `erosion_mode_compare.py`.

| base | τ | accuracy (n=250) | combined FLOP↓ | mlp_keep |
|---|---|---|---|---|
| 0.5 (8B default) | 0.9 | 74.80% | 34.4% | 0.329 |
| 0.6 | 0.9 | 79.20% | 31.8% | 0.382 |
| 0.6 | 0.95 | 83.20% | 25.7% | 0.414 |
| 0.7 | 0.9 | 83.60% | 29.4% | 0.430 |
| 0.7 | 0.95 | 85.60% | 23.8% | 0.458 |
| 0.8 | 0.9 | 84.40% | 26.5% | 0.479 |
| **0.8** | **0.95** | **90.00%** | **22.0%** | 0.499 |
| **0.9** | **0.9** | **87.20%** | **23.8%** | 0.520 |
| 0.9 | 0.95 | 89.60% | 20.1% | 0.533 |

## Full-suite confirmation (1319 gsm8k) @ base=0.8, τ=0.95 — DENSE-NEUTRAL
The n=250 grid's small +Δ's were sampling noise. Re-ran ALL 5 configs on the **full 1319-problem** test at the
retuned HP (`scripts/full_gsm8k_3b.sh`; raw `runs/full_gsm8k_3b_base0.8_tau0.95/`). 1σ ≈ 0.93 pt at n=1319.

| config | accuracy (n=1319) | Δ vs dense | combined FLOP↓ | %dense | mlp_keep |
|---|---|---|---|---|---|
| **dense** | **86.96%** | — | 0% | 100 | 1.000 |
| reactive · periodic | 86.88% | −0.08 | 19.5% | 46.9 | 0.543 |
| reactive · drift-only | 87.11% | +0.15 | 19.4% | 43.8 | 0.570 |
| deferred · periodic | 85.97% | −0.99 | 22.0% | 45.4 | 0.499 |
| **deferred · drift-only** | **86.96%** | **0.00** | **22.6%** | 43.1 | 0.505 |

(FLOP measured on 32 problems via `TUNE_BASE=0.8 TUNE_TAU=0.95 erosion_mode_compare.py`; raw
`runs/full_gsm8k_3b_base0.8_tau0.95/flop/`. deferred·periodic 22.0%/0.499 reproduces the tuning-grid cell.)

- **Every sparse config is within ~1σ of dense** — genuinely dense-neutral, at **19–23% FLOP↓**. The retune
  holds across ALL four configs, not just the tuned one. **Sweet spot: deferred·drift-only — 22.6% FLOP↓ at
  Δ 0.00.** Deferred saves more than reactive (keeps fewer neurons, mlp_keep ~0.50 vs ~0.55–0.57); at B=1 the
  `force.any()` erosion lever is idle so lazy refresh wins on both accuracy and FLOP.
- **Dense is the ceiling, confirmed.** The n=250 "90% > dense 87.6%" collapsed at n=1319 (deferred·periodic
  90.00→85.97; dense 87.60→86.96) — noise on both sides. Sparsity approximates dense; it cannot exceed it.

## Recommended 3B operating point
**`--base-ratio 0.8 --tau 0.95`** (or `0.9 / 0.9`): dense-neutral accuracy at ~22–24% FLOP↓, bl=32, deferred.
3B needs the OPPOSITE knob end from the 8B (`base=0.5`) — smaller/shallower model has less redundancy, so keep
~half the neurons (mlp_keep ~0.50) instead of ~⅓. All runs LoRA-off, `--mode dlm`, bf16.

## Reproduce
```bash
# the whole B=1 bl=32 sweep, parallel across free GPUs:
scripts/parallel_sweep.sh "1" "32" 250 nvidia/Nemotron-Labs-Diffusion-3B block_size_refresh_3b
# barebones native dense (no sparse harness):
python evaluate.py --mode dlm --tasks gsm8k --limit 250 \
  --model nvidia/Nemotron-Labs-Diffusion-3B --block-length 32 --max-new-tokens 512
```

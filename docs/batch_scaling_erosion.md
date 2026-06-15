# Batch-Scaling FLOP-Erosion Study — Results

**Date:** 2026-06-13. Branch `worktree-sparse-attn-port`. Spec:
`docs/superpowers/specs/2026-06-13-batch-scaling-erosion-design.md`; plan:
`docs/superpowers/plans/2026-06-13-batch-scaling-erosion.md`.

Measures how the column-sparsity port's FLOP reduction erodes as the decode batch size
grows 1 → 2 → 4, on the established best config (adaptive attention τ=0.9, base_ratio 0.5,
reactive drift, adaptive delta-cache MLP), and confirms which of two `max`-style reductions
drives the erosion. **Measurement only — no change to the sparse path's behavior.**

## TL;DR

- **Accuracy is batch-invariant:** 91.2% / 91.2% / 90.8% at B=1/2/4 (gsm8k, 250 problems).
  The per-row-attention + shared-consensus-MLP design holds quality at B>1.
- **The sparsity FLOP benefit erodes hard IN REACTIVE MODE:** total-model matmul reduction
  **15.4% → 5.2% → 2.1%** at B=1/2/4. **This is a reactive-mode artifact** — the default **deferred**
  mode is far more batch-robust (**20.3% → 13.5% → 10.1%**, ~4.8× the saving at B=4) at the same
  accuracy. See "Reactive vs deferred" below; deferred is the better mode at batch>1.
- **Both drivers are material — not "keep-inflation alone".** The MLP saving factors as
  `%SPARSE · (1 − keep_frac)`, and BOTH factors degrade with batch: the realized `%SPARSE` falls
  **46.8% → 22.6%** (driver a, `force.any()` refresh — more whole steps forced dense) AND the MLP
  keep fraction rises **0.59 → 0.89** (driver b, `kr.max()` keep-inflation — surviving sparse steps
  keep more). Weighting the collapse multiplicatively gives ≈ **⅔ keep-inflation, ⅓ refresh**.
  (An earlier draft wrongly called refresh "swamped"; that rested on a buggy `%SPARSE` that
  reported the loop's scheduled cadence instead of the realized sparse fraction — see "Measurement
  correctness".)
- **Batched throughput still improves** even as the sparsity benefit erodes: TPF (tokens per
  forward) 1.56 → 2.19 → 3.31 (≈2.1× at B=4), because forwards amortize across the batch.

## Reactive vs deferred — the default (deferred) is far more batch-robust

The erosion above is measured in **reactive** drift mode. Repeating the sweep in **deferred** mode
(`reactive_drift=False`, the default) — same config otherwise — shows the erosion is largely a
reactive artifact. FLOP/structural on 32 gsm8k problems; accuracy on 250.

| mode | B | %dense | attn FLOP↓ | MLP FLOP↓ | **combined FLOP↓** | avg MLP keep | **accuracy** | TPF |
|---|---|---|---|---|---|---|---|---|
| reactive | 1 | 53.2 | 17.9% | 19.0% | **15.4%** | 0.593 | 91.2% | 1.56 |
| reactive | 2 | 67.3 | 4.7% | 6.4% | **5.2%** | 0.804 | 91.2% | 2.19 |
| reactive | 4 | 77.4 | 1.9% | 2.6% | **2.1%** | 0.886 | 90.8% | 3.31 |
| **deferred** | 1 | 44.4 | 24.0% | 25.0% | **20.3%** | 0.550 | 91.2% | ~1.56 |
| **deferred** | 2 | 51.8 | 15.1% | 16.7% | **13.5%** | 0.653 | 91.6% | 2.19 |
| **deferred** | 4 | 53.4 | 11.9% | 12.5% | **10.1%** | 0.732 | 90.8% | 3.13 |

(`%dense` = 100 − realized %SPARSE = fraction of denoise attention calls that ran dense/FILTER.
`attn FLOP↓`/`MLP FLOP↓` = realized 1−ratio. `combined` = total-model. accuracy/TPF from `evaluate.py`,
250 gsm8k. deferred B=1 TPF not separately re-timed — batch-1 amortization matches reactive.)

**Findings:**
- **Accuracy is batch-invariant in BOTH modes** — reactive 91.2/91.2/90.8, deferred 91.2/91.6/90.8.
  Neither mode trades accuracy for its sparsity.
- **Throughput (TPF) is ~mode-independent** — it is set by batch amortization, not the drift policy
  (deferred B=2 = 2.19 = reactive; B=4 3.13 vs 3.31).
- **FLOP is where they split.** Deferred erodes gently (20.3 → 13.5 → 10.1%); reactive collapses
  (15.4 → 5.2 → 2.1%). At B=4 deferred saves **~4.8×** more, at equal accuracy and throughput. Both
  drivers are tamer in deferred: `%dense` plateaus (44 → 52 → 53 vs reactive 53 → 67 → 77) and
  keep-inflation is milder (MLP keep 0.55 → 0.73 vs 0.59 → 0.89).
- **Why:** reactive re-measures drift at the top of EVERY step and forces dense SAME-step, so the
  batched `force.any()` (any row drifts → whole step dense) fires ever more as batch grows. Deferred
  measures only on sparse steps and applies the refresh the NEXT step — much less trigger-happy, so it
  keeps more steps sparse. (Deferred's `force_dense` is ORed across layers too, i.e. more aggressive in
  the layer dimension, yet still erodes less — the same-step-every-step re-evaluation is the dominant
  factor.)

**Takeaway: use deferred at batch>1.** The "batching erodes the saving" headline is a reactive-mode
property; the default deferred mode keeps a ~10% total-model FLOP cut at B=4 with no accuracy cost. The
driver decomposition and `%SPARSE`/keep analysis in the rest of this doc are for the **reactive** config
(the original study target); the same factoring applies to deferred but with much gentler slopes.

## FLOP-erosion measurement (32 random gsm8k problems, left-padded, max_new_tokens 512)

`scripts/flop_analysis.py --erosion-analysis --erosion-batches 1,2,4 --limit 32`
→ `docs/batch_scaling_erosion_flop.md`.

| batch | %SPARSE (realized) | attn FLOP ratio | MLP FLOP ratio | **total reduction** | avg attn keep_num | avg MLP keep frac | avg kr spread | force-dense share (of drift steps) |
|---|---|---|---|---|---|---|---|---|
| 1 | 46.8 | 0.821 | 0.810 | **15.4%** | 122.6 | 0.593 | 0.0000 | 12.4% (n=2524) |
| 2 | 32.7 | 0.953 | 0.936 | **5.2%** | 221.7 | 0.804 | 0.1117 | 32.3% (n=2111) |
| 4 | 22.6 | 0.981 | 0.974 | **2.1%** | 277.3 | 0.886 | 0.2119 | 47.9% (n=1478) |

(FLOP ratio = realized / dense-equivalent matmul; lower = more saving. Total reduction blends
the kv-dependent attention term and the MLP term by their dense per-layer FLOP shares.)

> **`%SPARSE` is the realized sparse fraction** — the fraction of denoise attention calls that
> actually ran the sparse path (`eff_cs==2`, all layers). It **falls** 46.8 → 22.6% as reactive
> `force.any()` refreshes force more whole steps dense. The MLP saving factors exactly as
> `(%SPARSE/100) · (1 − keep_frac)`, which cleanly separates the two drivers: `%SPARSE` ↓ is the
> **refresh** driver (a), keep_frac ↑ is the **keep-inflation** driver (b).
>
> `force-dense share` is a separate diagnostic — the fraction of the `n` *drift-measured* steps in
> which ≥1 row voted dense. It is a per-row **intent** that *explains why* `%SPARSE` falls (in
> reactive mode a vote flips the whole step dense same-step), but its denominator (`div_steps`)
> differs from `%SPARSE`'s (all denoise calls), so it is corroborating, not arithmetically
> `1 − %SPARSE`.

## Accuracy + throughput (250 gsm8k problems, `evaluate.py --sparse --sparse-batch`)

| batch | accuracy | avg_tok | avg_nfe | TPF |
|---|---|---|---|---|
| 1 | 91.20% | 230.0 | 147.7 | 1.56 |
| 2 | 91.20% | 235.4 | 107.3 | 2.19 |
| 4 | 90.80% | 239.6 | 72.4 | 3.31 |

Accuracy is flat to within sampling noise (±~1.5 pt at n=250). avg_nfe (forwards per problem)
drops 147.7 → 72.4 because batched sequences share each forward; that amortization is the
throughput (TPF) win, independent of the column-sparsity FLOP reduction.

## Driver confirm / refute

Both erosion drivers were hypothesized as `max`-style reductions over the per-row drift
decisions (the drift is computed per-row, then collapsed): **(a) `force.any()`** — any row
below τ forces a whole-batch dense refresh (`attention.py:318`/`_reactive_drift_step`); **(b)
`kr.max()`** — the per-row keep ratios collapse to their max so no row is under-served
(`attention.py:324`).

The clean way to weight the two is to factor the MLP realized ratio. With `s` = realized MLP
sparse fraction (== `%SPARSE`, since attention and MLP share `eff_cs` per layer) and `keep_frac`
the kept-neuron fraction on sparse steps, the MLP **saving** is exactly:

```
saving = 1 − mlp_ratio = s · (1 − keep_frac)
```

| batch | s (=%SPARSE) | keep_frac | 1 − keep_frac | saving = s·(1−keep_frac) | MLP ratio |
|---|---|---|---|---|---|
| 1 | 0.468 | 0.593 | 0.407 | 0.190 | 0.810 |
| 2 | 0.327 | 0.804 | 0.196 | 0.064 | 0.936 |
| 4 | 0.226 | 0.886 | 0.114 | 0.026 | 0.974 |

Both factors collapse from B=1→4: `s` ×0.48 (refresh, driver a) and `(1−keep_frac)` ×0.28
(keep-inflation, driver b). In log-share terms that splits the MLP saving loss into ≈ **36%
refresh / 64% keep-inflation** — keep-inflation is the larger driver, but refresh is a full third,
not negligible.

**Driver b (`kr.max()` keep-inflation) — CONFIRMED.** On the steps that stay sparse, the kept
fraction inflates toward dense: avg MLP keep frac **0.593 → 0.804 → 0.886**, kr spread (max − mean)
**0 → 0.112 → 0.212**. A single high-drift row drags the shared `keep_num` up for the whole batch.

**Driver a (`force.any()` refresh) — CONFIRMED, and material (≈⅓), not "swamped".** In reactive
mode any row voting dense flips the whole step to a dense FILTER same-step, so rising divergence
(force-dense share **12.4% → 32.3% → 47.9%** of drift-measured steps) shows up directly as a
**falling realized `%SPARSE`: 46.8% → 32.7% → 22.6%** — the sparse-step count nearly halves.

**(Correction vs. an earlier draft — two metric bugs, both now fixed.)** The first draft (i) read
the force-vote histogram one step early, dropping each block's highest-drift step and biasing votes
low (4.9/28.8/46.6% → 12.4/32.3/47.9%), and (ii) computed `%SPARSE` from the loop's *scheduled*
`ctx.cache_state` instead of the *realized* per-layer `eff_cs`. Bug (ii) is the serious one: in
reactive mode drift forces dense through `eff_cs`, which never touches `ctx.cache_state`, so the old
`%SPARSE` reported the fixed cadence (75/77/79.5, ~batch-invariant) and was blind to every refresh.
That produced the wrong "refresh is swamped, only keep-inflation matters" conclusion. With the
realized `%SPARSE` (now `eff_cs`-based, counted over all layers) both drivers are visible and the
split is ≈⅓ / ⅔. The headline total reduction (15.4/5.2/2.1%) barely moved, because it is
MLP-dominated and the MLP path always used `eff_cs` correctly.

## Attention vs MLP — where the erosion lives

- **MLP** carries the erosion. Its keep fraction inflates 0.593 → 0.886 (reduction 19% → 2.6%),
  and MLP is ~80% of model FLOPs, so it dominates the total collapse. This is *fundamental*:
  the gate/up/down weights are shared across the batch, so one `W[idx]` GEMM computes a single
  consensus neuron set; honoring per-row neuron sets means the union (→ dense) or per-row GEMVs
  (kills the batched GEMM). The delta-cache keeps it accurate (dropped neurons frozen, not
  zeroed — hence flat accuracy), but it cannot keep it cheap once the consensus keep-fraction
  inflates.
- **Attention** erodes too (realized ratio 0.821 → 0.981) and *could* be fixed per-row (each
  sequence owns its KV; varlen packing would give per-row keep_num = its own, not the batch max).
  But the attention kv-dependent term is only ~0.6–0.76% of model FLOPs at these context lengths,
  so recovering it has negligible total-FLOP impact. (These realized attn ratios are higher than an
  earlier draft's 0.731 → 0.882 because the attention FLOP is now charged against the *realized*
  `eff_cs`: reactive force-dense steps correctly count as dense, where the old accounting mis-charged
  them as sparse.)

## Go / no-go for per-row attention (varlen)

**No-go on total-FLOP grounds.** Varlen attention would undo driver b for attention, but
attention is <1% of model FLOPs here — the win is in the noise. The FLOP that matters is the
MLP, and the MLP's erosion is the part that *cannot* be fixed by per-row selection (shared
weights force consensus). So the divergence is large enough to justify per-row attention in
principle, yet the FLOP accounting says it isn't worth the varlen engineering.

**What is actually worth trying (cheap → expensive), as follow-ups (not this phase):**
1. **Relax the `kr.max()` collapse** to `kr.mean()` / a percentile (a ~1-line knob). Attacks
   driver b (the larger, ~⅔). Keeps fewer columns/neurons, recovering FLOP at B>1, at some accuracy
   cost to high-drift rows — bounded by the delta cache for the MLP. Sweep accuracy vs FLOP.
2. **Quorum refresh** (`force` only if ≥k rows drift) instead of `force.any()`. Attacks driver a,
   which is **~⅓ of the erosion — material, not secondary** (this is the corrected weighting). The
   `force.any()` "any one row drags the whole batch dense" policy is exactly the over-refresh tax;
   a quorum directly relaxes it. Pairs naturally with (1) and is comparably worthwhile.
3. **Sequence bucketing** — batch similar-progress sequences together so per-batch divergence
   (and thus `kr.max()` inflation) stays low. Moderate plumbing; attacks the root cause.
4. Otherwise, treat the delta-cache FLOP reduction as a **batch≈1 feature**, and take batched
   **throughput (TPF)** as the separate, orthogonal win at B>1.

## Measurement correctness

Three metric bugs were found and fixed so the numbers mean what their names say:

- **`%SPARSE` measured the schedule, not reality (the serious one).** The attention counter read the
  loop-scheduled `ctx.cache_state` at layer 0. In reactive mode drift forces dense through the
  per-layer `eff_cs` (`layer_cache_state[L]`), which never touches `ctx.cache_state` — so the old
  `%SPARSE` reported the fixed `fixed_update` cadence (75/77/79.5, ~batch-invariant) and was blind to
  every reactive refresh. **`%SPARSE` is now computed from the realized `eff_cs`, counted over all
  layers**, exactly like the MLP path: 46.8 → 32.7 → 22.6%. This is what overturned the earlier
  "refresh is swamped" conclusion. (The attention FLOP ratio was charged off the same scheduled state
  and is likewise corrected — it now charges reactive force-dense steps as dense.)
- **No one-step lag.** The divergence wrapper now reads `last_force_vec`/`last_kr_vec` **after** the
  attention forward stashes them, not before. The prior ordering lagged the histogram a step and
  dropped each block's final (highest-drift) step, biasing votes low (4.9/28.8/46.6% →
  12.4/32.3/47.9%).
- **Clearly-labelled denominators.** `force-dense share` is over `div_steps` (drift-measured steps),
  a different population from `%SPARSE` (all denoise calls); it explains why `%SPARSE` falls but is
  not arithmetically `1 − %SPARSE`. Regression test `test_force_dense_share_over_div_steps_not_pct_sparse`.

The MLP FLOP ratios and keep fractions — which carry the headline conclusion — always used `eff_cs`
and were read fresh, so they did not change; the total reduction moved only 15.5/5.3/2.2 →
15.4/5.2/2.1%.

## Honest caveats

- gsm8k only; structural metrics from 32 problems (they stabilize fast — they are structural),
  accuracy from 250.
- Matmul-only FLOP count (no kernel/memory effects); the reduction is compute, not wall-clock —
  realizing it as latency still needs a fused sparse-MLP kernel (see `docs/mlp_results.md`).
- `%SPARSE` is the realized sparse fraction over all denoise attention calls (`eff_cs==2`). It falls
  46.8 → 22.6% with batch — the direct signature of driver a (refresh). Together with keep_frac it
  factors the MLP saving exactly, so the a-vs-b split is read off the data, not asserted.
- bf16; reactive drift; single config (the established best). Other τ / base_ratio not swept.

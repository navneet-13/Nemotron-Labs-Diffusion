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
- **The sparsity FLOP benefit erodes hard:** total-model matmul reduction **15.5% → 5.3% →
  2.2%** at B=1/2/4.
- **Dominant driver is `kr.max()` keep-inflation (driver b), NOT `force.any()` refresh
  frequency (driver a).** The evidence is the directly-measured keep-inflation: avg attn
  keep_num 130→239, avg MLP keep frac 0.59→0.89, realized ratios climbing in lockstep. Refresh
  divergence does rise with batch (force-dense share 12.4%→47.9% of drift-measured steps), but
  `%SPARSE` did **not fall** (it edged up 75.0→79.5), so the extra forced refreshes are not what
  erases the saving — each sparse step keeping MORE columns/neurons is.
- **Batched throughput still improves** even as the sparsity benefit erodes: TPF (tokens per
  forward) 1.56 → 2.19 → 3.31 (≈2.1× at B=4), because forwards amortize across the batch.

## FLOP-erosion measurement (32 random gsm8k problems, left-padded, max_new_tokens 512)

`scripts/flop_analysis.py --erosion-analysis --erosion-batches 1,2,4 --limit 32`
→ `docs/batch_scaling_erosion_flop.md`.

| batch | %SPARSE | attn FLOP ratio | MLP FLOP ratio | **total reduction** | avg attn keep_num | avg MLP keep frac | avg kr spread | force-dense share (of drift steps) |
|---|---|---|---|---|---|---|---|---|
| 1 | 75.0 | 0.731 | 0.810 | **15.5%** | 130.0 | 0.593 | 0.0000 | 12.4% (n=2524) |
| 2 | 77.1 | 0.852 | 0.936 | **5.3%** | 209.6 | 0.804 | 0.1117 | 32.3% (n=2111) |
| 4 | 79.5 | 0.882 | 0.974 | **2.2%** | 238.8 | 0.886 | 0.2119 | 47.9% (n=1478) |

(FLOP ratio = realized / dense-equivalent matmul; lower = more saving. Total reduction blends
the kv-dependent attention term and the MLP term by their dense per-layer FLOP shares.)

> **The two columns are over DIFFERENT denominators — do not read them as complementary.**
> `%SPARSE` is the realized cache-state of each forward (sparse / filter / dense), read fresh.
> `force-dense share` is the fraction of the `n` *drift-measured* steps in which ≥1 row voted
> dense — a per-row **intent**, not a realized dense step. Under the rectangular cache a vote is
> usually absorbed as a *wider sparse step* (`kr.max()` over-serve), not a dense FILTER. So
> `force-dense share` is **not** `1 − %SPARSE`, and the two need not move oppositely. The
> divergence numbers here are corroborating diagnostics; the load-bearing metrics are the realized
> FLOP ratios and the keep columns (read fresh, no lag — see "Measurement correctness" below).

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

**Driver b (`kr.max()` keep-inflation) — CONFIRMED, DOMINANT.** Every keep metric inflates
monotonically toward dense with batch: avg attn keep_num **130 → 209.6 → 238.8**, avg MLP keep
fraction **0.593 → 0.804 → 0.886**, kr spread (max − mean) **0 → 0.105 → 0.203**. The realized
ratios worsen in lockstep (attn 0.731→0.882, MLP 0.810→0.974). A single high-drift row drags
the shared keep_num/keep-fraction up for the whole batch, and that — not refresh cadence — is
what erases the saving.

**Driver a (`force.any()` refresh) — CONFIRMED PRESENT, but SECONDARY.** The force-vote
histogram shows within-batch disagreement growing sharply with batch: of the drift-measured
steps, the fraction with ≥1 row forcing dense is **12.4% (B=1) → 32.3% (B=2) → 47.9% (B=4)**.
So sequences genuinely diverge. The decisive point is that this divergence does **not** translate
into a smaller sparse-step fraction: `%SPARSE` *rose* (75.0 → 77.1 → 79.5) rather than falling.
This is not a contradiction — a force vote is a per-row intent, and under the rectangular cache it
is usually absorbed as a wider sparse step (`kr.max()` over-serve), not a realized dense FILTER
(the two quantities are over different denominators; see the table note and "Measurement
correctness"). Net: driver a's FLOP impact is secondary to keep-inflation. Divergence is real; its
damage flows through `kr.max()`, not through refresh frequency.

**(Note on the numbers vs. an earlier draft.)** An earlier version of this study reported the
force-dense fractions as 4.9% / 28.8% / 46.6%, computed from a force-vote histogram that was read
one denoise step *before* the drift vector for the step was stashed — so it lagged by a step and
dropped each block's *final* (highest-drift) step entirely, biasing the votes **low**. The
instrumentation now records post-forward (fresh), raising both the step count `n` and the
force-dense share (most at B=1, where the dropped block-final steps dominate: 4.9% → 12.4%). The
load-bearing metrics (realized ratios, keep_num, MLP keep frac) were always read fresh and did not
change. The conclusion is unchanged and marginally strengthened.

## Attention vs MLP — where the erosion lives

- **MLP** carries the erosion. Its keep fraction inflates 0.593 → 0.886 (reduction 19% → 2.6%),
  and MLP is ~80% of model FLOPs, so it dominates the total collapse. This is *fundamental*:
  the gate/up/down weights are shared across the batch, so one `W[idx]` GEMM computes a single
  consensus neuron set; honoring per-row neuron sets means the union (→ dense) or per-row GEMVs
  (kills the batched GEMM). The delta-cache keeps it accurate (dropped neurons frozen, not
  zeroed — hence flat accuracy), but it cannot keep it cheap once the consensus keep-fraction
  inflates.
- **Attention** erodes less (ratio 0.731 → 0.882; reduction 26.9% → 11.8%) and *could* be fixed
  per-row (each sequence owns its KV; varlen packing would give per-row keep_num = its own, not
  the batch max). But the attention kv-dependent term is only ~0.6–0.76% of model FLOPs at these
  context lengths, so recovering it has negligible total-FLOP impact.

## Go / no-go for per-row attention (varlen)

**No-go on total-FLOP grounds.** Varlen attention would undo driver b for attention, but
attention is <1% of model FLOPs here — the win is in the noise. The FLOP that matters is the
MLP, and the MLP's erosion is the part that *cannot* be fixed by per-row selection (shared
weights force consensus). So the divergence is large enough to justify per-row attention in
principle, yet the FLOP accounting says it isn't worth the varlen engineering.

**What is actually worth trying (cheap → expensive), as follow-ups (not this phase):**
1. **Relax the `kr.max()` collapse** to `kr.mean()` / a percentile (a ~1-line knob). It keeps
   fewer columns/neurons, recovering FLOP at B>1, at some accuracy cost to high-drift rows —
   bounded by the delta cache for the MLP. Cheapest experiment with the highest leverage on the
   dominant driver. Sweep accuracy vs FLOP.
2. **Quorum refresh** (`force` only if ≥k rows drift) instead of `force.any()` — minor here
   (driver a is already secondary), but pairs naturally with (1).
3. **Sequence bucketing** — batch similar-progress sequences together so per-batch divergence
   (and thus `kr.max()` inflation) stays low. Moderate plumbing; attacks the root cause.
4. Otherwise, treat the delta-cache FLOP reduction as a **batch≈1 feature**, and take batched
   **throughput (TPF)** as the separate, orthogonal win at B>1.

## Measurement correctness

Two metric subtleties were checked and corrected so the divergence numbers cannot be misread:

- **No one-step lag.** The divergence wrapper (`flop_analysis.py:instrumented_forward`) now reads
  `last_force_vec`/`last_kr_vec` **after** the attention forward stashes them, not before. The
  prior ordering lagged the histogram by a step and silently dropped each block's final
  (highest-drift) step, biasing votes low. Fixed; numbers regenerated. A regression test
  (`test_force_dense_share_over_div_steps_not_pct_sparse`) pins the corrected behavior.
- **Separate, clearly-labelled denominators.** `%SPARSE` (realized per-forward cache state) and
  `force-dense share` (per-row drift *intent* over the `n` drift-measured steps) are different
  populations. They are reported as such; `force-dense share` is explicitly **not** `1 − %SPARSE`.
  The keep columns and realized FLOP ratios — the load-bearing metrics — are read fresh from the
  live cache and were never affected by either subtlety.

## Honest caveats

- gsm8k only; structural metrics from 32 problems (they stabilize fast — they are structural),
  accuracy from 250.
- Matmul-only FLOP count (no kernel/memory effects); the reduction is compute, not wall-clock —
  realizing it as latency still needs a fused sparse-MLP kernel (see `docs/mlp_results.md`).
- `%SPARSE` is a layer-0 per-forward count of realized cache state. Its slight rise with batch is a
  second-order scheduling artifact and is **not** load-bearing; the conclusion rests on the
  freshly-measured keep-inflation, not on `%SPARSE`. It is reported only to show the saving did not
  collapse via *fewer* sparse steps (which would implicate driver a).
- bf16; reactive drift; single config (the established best). Other τ / base_ratio not swept.

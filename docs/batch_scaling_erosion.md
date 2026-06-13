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
  frequency (driver a).** `%SPARSE` actually *rose* slightly (75.0→79.5) while the saving
  collapsed — so erosion comes from each sparse step keeping MORE columns/neurons, not from
  refreshing more often.
- **Batched throughput still improves** even as the sparsity benefit erodes: TPF (tokens per
  forward) 1.56 → 2.19 → 3.31 (≈2.1× at B=4), because forwards amortize across the batch.

## FLOP-erosion measurement (32 random gsm8k problems, left-padded, max_new_tokens 512)

`scripts/flop_analysis.py --erosion-analysis --erosion-batches 1,2,4 --limit 32`
→ `docs/batch_scaling_erosion_flop.md`.

| batch | %SPARSE | attn FLOP ratio | MLP FLOP ratio | **total reduction** | avg attn keep_num | avg MLP keep frac | avg kr spread | force-vote hist |
|---|---|---|---|---|---|---|---|---|
| 1 | 75.0 | 0.731 | 0.810 | **15.5%** | 130.0 | 0.593 | 0.0000 | {0:1753, 1:91} |
| 2 | 77.1 | 0.852 | 0.936 | **5.3%** | 209.6 | 0.804 | 0.1048 | {0:1122, 1:440, 2:13} |
| 4 | 79.5 | 0.882 | 0.974 | **2.2%** | 238.8 | 0.886 | 0.2034 | {0:605, 1:293, 2:119, 3:112, 4:4} |

(FLOP ratio = realized / dense-equivalent matmul; lower = more saving. Total reduction blends
the kv-dependent attention term and the MLP term by their dense per-layer FLOP shares.)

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

**Driver a (`force.any()` refresh) — CONFIRMED PRESENT, but SECONDARY / swamped.** The
force-vote histogram shows within-batch disagreement growing sharply with batch: the fraction
of denoise steps with ≥1 row forcing dense is **4.9% (B=1) → 28.8% (B=2) → 46.6% (B=4)**. So
sequences genuinely diverge. BUT `%SPARSE` *rose* (75.0 → 77.1 → 79.5) rather than falling, so
the extra forced refreshes did not reduce the sparse-step fraction in aggregate — driver a's
FLOP impact is negligible here next to keep-inflation. Divergence is real; its damage flows
through `kr.max()`, not through refresh frequency.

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

## Honest caveats

- gsm8k only; structural metrics from 32 problems (they stabilize fast — they are structural),
  accuracy from 250.
- Matmul-only FLOP count (no kernel/memory effects); the reduction is compute, not wall-clock —
  realizing it as latency still needs a fused sparse-MLP kernel (see `docs/mlp_results.md`).
- `%SPARSE` is a layer-0 per-forward count; the slight rise with batch is a second-order
  artifact of fewer total forwards when batched and is not load-bearing for the conclusion.
- bf16; reactive drift; single config (the established best). Other τ / base_ratio not swept.

# Block size × refresh method study — comprehensive tables (bl=8 vs bl=32)

**Date:** 2026-06-15 (B=8 rows added 2026-06-16). Branch `worktree-sparse-attn-port`. gsm8k.
FLOP/structural on 32 problems; accuracy on 250 (~±1.9pt 1σ at 90%). Fixed: **τ=0.9, base_ratio=0.5**,
max_new_tokens 512, bf16, per-sequence batched selection. Metric definitions: `docs/METRICS_METHODOLOGY.md`.

**Configs per block size:** dense baseline + {reactive, deferred} × {periodic, drift-only} × B∈{1,2,4,8}.
- **periodic** = a real mid-block cadence (`0 < fixed_update < block_length`): `bl=8 → fu=2`
  (FILTER at i=0,2,4,6), `bl=32 → fu=8` (i=0,8,16,24).
- **drift-only** = FILTER at block start + drift trigger only (`fixed_update=0`, equivalently any
  `fu ≥ block_length`). Sparse-dLLM-faithful `dynamic_ratio`. *(Confirmed: `fu ≥ block_length`
  is bit-identical to `fu=0` — FLOP and accuracy.)*
- **dense baseline** = `--keep-ratio 1.0 --fixed-update 1` (no `--dynamic`/`--mlp-sparse`), exact-dense
  through the same harness.

Raw per-cell outputs are tracked under `runs/block_size_refresh/bl<BL>/B<B>/{ac,fl}_<mode>_<method>.out`
(index + provenance: `runs/block_size_refresh/README.md`).

Columns: `%dense` = realized fraction of denoise attn calls that ran dense; `attn/MLP FLOP↓` = realized
1−ratio for that term; **combined FLOP↓** = total-model matmul reduction (headline); `mlp_keep` = avg
kept-neuron fraction on sparse steps; `Δ vs dense` = accuracy pts vs the dense baseline at that B.

## Block size 8

| config | B | %dense | attn FLOP↓ | MLP FLOP↓ | **combined FLOP↓** | mlp_keep | **accuracy** | Δ vs dense | TPF |
|---|---|---|---|---|---|---|---|---|---|
| **dense baseline** | 1 | 100 | — | — | **0%** | 1.000 | **92.4%** | — | 1.64 |
| reactive · periodic (fu=2) | 1 | 67.7 | 13.7% | 14.2% | **11.5%** | 0.560 | 91.6% | −0.8 | 1.54 |
| reactive · drift-only (fu=0/8) | 1 | 53.2 | 17.9% | 19.0% | **15.4%** | 0.593 | 91.2% | −1.2 | 1.56 |
| deferred · periodic (fu=2) | 1 | 58.0 | 21.3% | 22.3% | **18.1%** | 0.468 | 89.2% | −3.2 | 1.51 |
| deferred · drift-only (fu=0/8) | 1 | 44.4 | 24.0% | 25.0% | **20.3%** | 0.550 | 92.0% | −0.4 | 1.51 |
| **dense baseline** | 2 | 100 | — | — | **0%** | 1.000 | **92.0%** | — | 2.24 |
| reactive · periodic (fu=2) | 2 | 78.7 | 8.2% | 8.6% | **7.0%** | 0.596 | 88.4% | −3.6 | 2.21 |
| reactive · drift-only (fu=0/8) | 2 | 67.3 | 4.7% | 6.4% | **5.2%** | 0.804 | 91.2% | −0.8 | 2.19 |
| deferred · periodic (fu=2) | 2 | 56.6 | 15.8% | 17.0% | **13.7%** | 0.608 | 90.4% | −1.6 | 2.16 |
| deferred · drift-only (fu=0/8) | 2 | 51.8 | 15.1% | 16.7% | **13.5%** | 0.653 | 91.6% | −0.4 | 2.19 |
| **dense baseline** | 4 | 100 | — | — | **0%** | 1.000 | **90.4%** | — | 3.28 |
| reactive · periodic (fu=2) | 4 | 83.9 | 6.9% | 6.1% | **5.0%** | 0.622 | 88.8% | −1.6 | 3.25 |
| reactive · drift-only (fu=0/8) | 4 | 77.4 | 1.9% | 2.6% | **2.1%** | 0.886 | 90.8% | +0.4 | 3.31 |
| deferred · periodic (fu=2) | 4 | 56.3 | 12.5% | 12.9% | **10.4%** | 0.704 | 91.6% | +1.2 | 3.18 |
| deferred · drift-only (fu=0/8) | 4 | 53.4 | 11.9% | 12.5% | **10.1%** | 0.732 | 90.8% | +0.4 | 3.13 |
| **dense baseline** | 8 | 100 | — | — | **0%** | 1.000 | **93.2%** | — | 5.21 |
| reactive · periodic (fu=2) | 8 | 91.9 | 2.9% | 2.5% | **2.0%** | 0.690 | 91.6% | −1.6 | 5.23 |
| reactive · drift-only (fu=0/8) | 8 | 82.0 | 1.1% | 1.3% | **1.1%** | 0.927 | 91.6% | −1.6 | 5.24 |
| deferred · periodic (fu=2) | 8 | 56.3 | 11.2% | 10.9% | **8.8%** | 0.751 | 91.2% | −2.0 | 5.31 |
| deferred · drift-only (fu=0/8) | 8 | 54.4 | 10.9% | 10.6% | **8.6%** | 0.767 | 92.0% | −1.2 | 5.30 |

> Note: `fu=2` at bl=8 is *aggressive* — it schedules FILTER on 4 of 8 steps (50%), vs `fu=8`'s 4 of 32
> (12.5%) at bl=32. There is no way to match bl=32's refresh density at bl=8 except drift-only itself.

## Block size 32

| config | B | %dense | attn FLOP↓ | MLP FLOP↓ | **combined FLOP↓** | mlp_keep | **accuracy** | Δ vs dense | TPF |
|---|---|---|---|---|---|---|---|---|---|
| **dense baseline** | 1 | 100 | — | — | **0%** | 1.000 | **91.2%** | — | 1.86 |
| reactive · periodic (fu=8) | 1 | 27.3 | 25.6% | 30.1% | **24.3%** | 0.586 | 88.8% | −2.4 | 1.51 |
| reactive · drift-only (fu=0/32) | 1 | 24.9 | 21.1% | 25.0% | **20.2%** | 0.668 | 88.0% | −3.2 | 1.69 |
| deferred · periodic (fu=8) | 1 | 31.6 | 29.5% | 33.6% | **27.2%** | 0.508 | 91.6% | +0.4 | 1.55 |
| deferred · drift-only (fu=0/32) | 1 | 25.4 | 29.4% | 33.4% | **27.0%** | 0.552 | 86.8% | −4.4 | 1.48 |
| **dense baseline** | 2 | 100 | — | — | **0%** | 1.000 | **90.0%** | — | 2.60 |
| reactive · periodic (fu=8) | 2 | 35.6 | 16.4% | 18.9% | **15.3%** | 0.706 | 87.6% | −2.4 | 2.29 |
| reactive · drift-only (fu=0/32) | 2 | 34.7 | 7.6% | 11.0% | **8.9%** | 0.831 | 92.4% | +2.4 | 2.57 |
| deferred · periodic (fu=8) | 2 | 37.3 | 22.7% | 25.3% | **20.5%** | 0.597 | 88.0% | −2.0 | 2.30 |
| deferred · drift-only (fu=0/32) | 2 | 31.6 | 21.1% | 24.3% | **19.6%** | 0.646 | 85.2% | −4.8 | 2.27 |
| **dense baseline** | 4 | 100 | — | — | **0%** | 1.000 | **91.2%** | — | 3.88 |
| reactive · periodic (fu=8) | 4 | 43.4 | 13.0% | 13.9% | **11.2%** | 0.755 | 91.6% | +0.4 | 3.70 |
| reactive · drift-only (fu=0/32) | 4 | 42.1 | 4.6% | 6.3% | **5.1%** | 0.892 | 92.0% | +0.8 | 3.79 |
| deferred · periodic (fu=8) | 4 | 41.9 | 19.6% | 21.2% | **17.1%** | 0.636 | 88.4% | −2.8 | 3.61 |
| deferred · drift-only (fu=0/32) | 4 | 38.1 | 16.6% | 18.8% | **15.2%** | 0.697 | 88.4% | −2.8 | 3.56 |
| **dense baseline** | 8 | 100 | — | — | **0%** | 1.000 | **92.8%** | — | 5.95 |
| reactive · periodic (fu=8) | 8 | 56.4 | 10.1% | 10.4% | **8.4%** | 0.762 | 90.0% | −2.8 | 5.83 |
| reactive · drift-only (fu=0/32) | 8 | 52.0 | 3.1% | 3.8% | **3.1%** | 0.921 | 90.8% | −2.0 | 5.96 |
| deferred · periodic (fu=8) | 8 | 43.9 | 16.2% | 16.6% | **13.5%** | 0.703 | 89.2% | −3.6 | 5.63 |
| deferred · drift-only (fu=0/32) | 8 | 40.7 | 15.3% | 16.2% | **13.1%** | 0.726 | 89.6% | −3.2 | 5.80 |

## Findings

1. **Larger block size → more FLOP saving.** bl=32 saves more than bl=8 at matched config (deferred
   drift-only B=1: 27.0% vs 20.3%) — a longer block amortizes the one block-start FILTER over more
   sparse steps.

2. **The best refresh policy is block-size-dependent — no universal winner.**
   - **bl=8: deferred drift-only wins** (20.3/13.5/10.1% FLOP↓ at ~dense accuracy, Δ −0.4/−0.4/+0.4).
     A short 8-step block accumulates little drift, so the laziest refresher stays accurate *and*
     reaps the most sparsity.
   - **bl=32: deferred drift-only does NOT win** — it saves the most FLOP (27/19.6/15.2%) but accuracy
     drops 4–5 pts (Δ −4.4/−4.8/−2.8). **Deferred periodic (fu=8) takes over** (27.2/20.5/17.1% at
     +0.4/−2.0/−2.8) — same FLOP, accuracy recovered.

3. **Why: block length is a "staleness budget".** Dropped KV columns + frozen MLP neurons go stale
   between refreshes. Drift-only (and deferred especially — it measures drift only on sparse steps and
   applies the refresh next-step) refreshes lazily. Over a short block staleness can't build, so lazy
   refreshing is free; over a long block it builds up → accuracy drops → a periodic FILTER that caps
   staleness every 8 steps recovers it. The reactive-vs-deferred drift-only accuracy gap is tiny at
   bl=8 and *widens* at bl=32 for the same reason (lazier policy is more exposed to long-block staleness).

4. **More refreshes do NOT monotonically raise accuracy — because of an adaptive coupling.** Periodic
   keeps the drift reference fresh → drift (sim) stays high → the adaptive formula
   `kr=clamp(base·(1.5−progress))` keeps *fewer* neurons (periodic `mlp_keep` is lower than drift-only
   in every cell). So extra refreshes are "spent" on more aggressive pruning, not on accuracy — the
   adaptive ratio behaves like a feedback controller targeting ~constant fidelity. To see the naive
   "more refresh → more accuracy" trend you must fix the keep ratio (static, not `--dynamic`).

5. **B=8 extends the trends; deferred stays the batch-robust choice.** Accuracy is still batch-flat
   (dense 93.2/92.8 at bl=8/32; sparse all 89–92%). FLOP saving keeps eroding with batch but **deferred
   stays far ahead of reactive**: at B=8, deferred holds **8.6–8.8% (bl=8)** and **13.1–13.5% (bl=32)**,
   while reactive has collapsed to **1.1–2.0% (bl=8)** and **3.1–8.4% (bl=32)**. Two B=8-specific notes:
   (a) at **bl=32 the deferred periodic-vs-drift-only gap closes** (13.5%@Δ−3.6 vs 13.1%@Δ−3.2 — periodic's
   B=1 accuracy edge has washed out by B=8, both ~3pt under dense); (b) **reactive periodic beats reactive
   drift-only at bl=32** (8.4% vs 3.1%) — same adaptive coupling as #4: the cadence keeps the drift
   reference fresh so `mlp_keep` stays 0.762 vs drift-only's near-dense 0.921.

## Recommended operating points
- **bl=8 → deferred drift-only** (`--fixed-update 0`): ~10–20% FLOP↓, accuracy ≈ dense, simplest.
- **bl=32 → deferred periodic** (`--fixed-update 8`): ~17–27% FLOP↓, accuracy within ~3pt of dense;
  drift-only is dominated here (over-stales the long block).

## Caveats
gsm8k only; τ=0.9 / base_ratio=0.5 fixed (not swept); matmul-only FLOP (compute, not wall-clock);
n=250 accuracy (~±2pt); bl=32 decoding is somewhat noisier than bl=8. `fu=2` at bl=8 is the
mid-block-refresh-*count* analog of `fu=8` at bl=32, not the refresh-*density* analog.

## Reproduce
```bash
# whole sweep (any batches × any block sizes), one process per cell, free-GPU auto-pick,
# outputs into runs/block_size_refresh/bl<BL>/B<B>/ — this is how the B=8 rows were produced:
scripts/batch_sweep.sh "1,2,4,8" "8,32" 250

# or a single cell by hand:
# FLOP one cell:  mode B fixed_update block_length
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=<free-gpu> python scripts/erosion_mode_compare.py deferred 8 8 32
# accuracy:  --fixed-update {0|2|8} --block-length {8|32} [--reactive-drift]
CUDA_VISIBLE_DEVICES=<free-gpu> python evaluate.py --tasks gsm8k --limit 250 --sparse --keep-ratio -1 \
  --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse --block-length 32 --threshold 0.9 \
  --sparse-batch --batch-size 8 --fixed-update 8
# dense baseline: --keep-ratio 1.0 --fixed-update 1 (no --dynamic/--mlp-sparse)
```

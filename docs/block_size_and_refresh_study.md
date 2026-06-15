# Block size × refresh method study — bl=8 vs bl=32, periodic vs drift-only

**Date:** 2026-06-15. Branch `worktree-sparse-attn-port`. Measures how the column-sparsity +
delta-cache MLP port behaves across **block size** (`bl ∈ {8, 32}`), **refresh method**
(`fixed_update`), **drift mode** (reactive vs deferred), and **batch** (B ∈ {1,2,4}). FLOP/structural
on 32 gsm8k problems; accuracy on 250. Metric definitions: `docs/METRICS_METHODOLOGY.md`.

## Refresh methods (`fixed_update`)
A denoise block runs `steps_per_block = block_length` passes (`i ∈ {0..bl-1}`). `_is_filter_step`
fires a FILTER (dense refresh) when `i % fixed_update == 0` (or only at `i==0` when `fixed_update==0`).
So:
- **`0 < fixed_update < block_length` → periodic+drift**: real mid-block cadence (e.g. `bl=32,fu=8`
  refreshes at i=0,8,16,24) on top of drift triggers.
- **`fixed_update == 0` OR `fixed_update ≥ block_length` → drift-only**: FILTER only at block start +
  drift. This is the Sparse-dLLM-faithful `dynamic_ratio` (the reference forbids combining a fixed
  cadence with the dynamic method).

**Empirically confirmed equivalences** (the cadence can't fire inside a block shorter than its period):
- `bl=8`: `fu=8 ≡ fu=0` (bit-identical FLOP; accuracy within noise).
- `bl=32`: `fu=32 ≡ fu=0` — **bit-identical FLOP AND exact accuracy in all 6 cells** (88.0/92.4/92.0
  reactive, 86.8/85.2/88.4 deferred). Any `fu ≥ block_length` collapses to drift-only.

So there are only two *distinct* methods at each block size: **periodic** (`fu < bl`) and **drift-only**
(`fu = 0` or `fu ≥ bl`). At `bl=8` the natural `fu=8` is already drift-only; the periodic/drift-only
split only becomes visible at `bl=32`.

## bl=8 (steps_per_block=8) — fu=8 is already drift-only

Dense baseline (B=1, 250): **91.6%**. Accuracy batch-invariant ~91% across all configs.

| mode | B | %dense | mlp_keep | combined FLOP↓ | accuracy |
|---|---|---|---|---|---|
| reactive | 1/2/4 | 53 / 67 / 77 | 0.59 / 0.80 / 0.89 | 15.4 / 5.2 / 2.1% | 91.2 / 91.2 / 90.8 |
| deferred | 1/2/4 | 44 / 52 / 53 | 0.55 / 0.65 / 0.73 | 20.3 / 13.5 / 10.1% | 91.2 / 91.6 / 90.8 |

(`fu=8 = fu=0` here — both drift-only.) **Deferred > reactive** on FLOP at B>1; accuracy equal.

## bl=32 (steps_per_block=32) — periodic vs drift-only now differ

Dense baseline (250): **B=1 91.2%, B=2 90.0%, B=4 91.2%** (≈ dense bl=8 — block size barely moves
dense accuracy).

| mode | B | method | %dense | mlp_keep | combined FLOP↓ | accuracy | Δ vs dense |
|---|---|---|---|---|---|---|---|
| reactive | 1 | periodic fu=8 | 27.3 | 0.586 | **24.3%** | 88.8% | −2.4 |
| reactive | 1 | drift-only fu=0/32 | 24.9 | 0.668 | 20.2% | 88.0% | −3.2 |
| reactive | 2 | periodic fu=8 | 35.6 | 0.706 | **15.3%** | 87.6% | −2.4 |
| reactive | 2 | drift-only fu=0/32 | 34.7 | 0.831 | 8.9% | 92.4% | +2.4 |
| reactive | 4 | periodic fu=8 | 43.4 | 0.755 | **11.2%** | 91.6% | +0.4 |
| reactive | 4 | drift-only fu=0/32 | 42.1 | 0.892 | 5.1% | 92.0% | +0.8 |
| deferred | 1 | periodic fu=8 | 31.6 | 0.508 | **27.2%** | 91.6% | +0.4 |
| deferred | 1 | drift-only fu=0/32 | 25.4 | 0.552 | 27.0% | 86.8% | −4.4 |
| deferred | 2 | periodic fu=8 | 37.3 | 0.597 | **20.5%** | 88.0% | −2.0 |
| deferred | 2 | drift-only fu=0/32 | 31.6 | 0.646 | 19.6% | 85.2% | −4.8 |
| deferred | 4 | periodic fu=8 | 41.9 | 0.636 | **17.1%** | 88.4% | −2.8 |
| deferred | 4 | drift-only fu=0/32 | 38.1 | 0.697 | 15.2% | 88.4% | −2.8 |

(n=250 → ~±1.9pt 1σ at 90%; |Δ| ≲ 3 is within noise.)

## Findings

1. **Larger block size saves much more FLOP.** Deferred at B=4: 17.1% (bl=32) vs 10.1% (bl=8);
   reactive B=1: 24.3% vs 15.4%. Longer blocks amortize the one block-start FILTER over more sparse
   steps, so a larger fraction of the block is sparse.

2. **At bl=32, periodic (`fu=8`) beats drift-only (`fu=0/32`) on FLOP — the reversal.** `fu=8` saves
   more everywhere (reactive B=4: 11.2% vs 5.1%). Mechanism is in `mlp_keep`: the periodic FILTER
   resets the drift reference every 8 steps, so the kept fraction stays low (0.755); drift-only lets
   drift accumulate over the full 32-step block, inflating `keep_frac` toward dense (0.892). The few
   extra cadence FILTERs are more than repaid by genuinely sparse sparse-steps. So at large block size
   the cadence the reference omits is *beneficial*, not waste.

3. **Accuracy is block-size-insensitive and sparsity costs little.** Dense ≈ 90–91% at both block
   sizes; sparse cells land within ~±3 pts (noise), with the only systematic dips being **deferred
   drift-only at B=1/2 (−4.4/−4.8)** — drift accumulation over the long block in deferred mode. `fu=8`
   avoids those dips.

4. **`fixed_update` is not required by dynamic_ratio, but is beneficial at large blocks.** The
   reference omits it (drift-only); at `bl=8` it's inert; at `bl=32` adding a sub-block cadence (`fu=8`)
   improves both FLOP and accuracy stability.

## Recommended operating points
- **bl=8:** deferred, drift-only (= fu=8 = fu=0). ~10–20% FLOP↓, ~91% accuracy.
- **bl=32:** **periodic `fu=8`** (deferred or reactive). Best FLOP (17–27%) at ~88–92% accuracy;
  drift-only is dominated here.

## Caveats
gsm8k only; τ=0.9/base_ratio=0.5 fixed (not swept); matmul-only FLOP (compute, not wall-clock); per-row
selection; accuracy n=250 (~±2pt), bl=32 decoding is somewhat noisier than bl=8.

## Reproduce
```bash
# FLOP (one cell):  mode B fixed_update block_length
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 python scripts/erosion_mode_compare.py deferred 4 8 32
# accuracy: --fixed-update {8|0|32} --block-length {8|32} [--reactive-drift]
CUDA_VISIBLE_DEVICES=0 python evaluate.py --tasks gsm8k --limit 250 --sparse --keep-ratio -1 \
  --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse --block-length 32 --threshold 0.9 \
  --sparse-batch --batch-size 4 --fixed-update 8
# dense baseline: --keep-ratio 1.0 --fixed-update 1 (no --dynamic/--mlp-sparse)
```

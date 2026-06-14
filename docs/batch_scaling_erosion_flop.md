# Batch-Scaling FLOP-Erosion — Measured

Config: adaptive attention (tau=0.9, base_ratio=0.5) + reactive drift + adaptive delta-cache MLP, batched per-sequence column selection. Random gsm8k prompts, left-padded. Only batch size varies.

| batch | %SPARSE | attn FLOP ratio | MLP FLOP ratio | total reduction % | avg attn keep_num | avg MLP keep frac | avg kr spread | force-dense share (of drift steps) | force-vote hist |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 75.0 | 0.731 | 0.810 | 15.5 | 130.0 | 0.593 | 0.0000 | 12.4% (n=2524) | {0: 2211, 1: 313} |
| 2 | 77.1 | 0.852 | 0.936 | 5.3 | 209.6 | 0.804 | 0.1117 | 32.3% (n=2111) | {0: 1429, 1: 629, 2: 53} |
| 4 | 79.5 | 0.882 | 0.974 | 2.2 | 238.8 | 0.886 | 0.2119 | 47.9% (n=1478) | {0: 770, 1: 414, 2: 147, 4: 13, 3: 134} |

**Load-bearing metrics** (read FRESH from the live cache, no lag): the realized FLOP ratios, **avg attn keep_num**, **avg MLP keep frac**. Keep-inflation in these is the dominant erosion driver (`kr.max()`).

**Divergence diagnostics** (corroborating only): **avg kr spread** = mean(kr.max - kr.mean); >0 is the `kr.max()` over-serve gap. **force-vote hist** = {n_rows_forcing_dense: step_count}; **force-dense share** = fraction of those steps with >=1 row voting dense. NOTE: the denominator here is `div_steps` (drift-MEASURED steps), a DIFFERENT population from %SPARSE's per-forward step count. force-dense share is NOT `1 - %SPARSE`: a vote is a per-row *intent*, and under the rectangular cache it is usually absorbed as a wider sparse step (`kr.max()` over-serve), not a realized dense FILTER step. Do not read the two as complementary fractions.

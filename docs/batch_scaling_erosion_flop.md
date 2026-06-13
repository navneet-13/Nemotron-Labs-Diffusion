# Batch-Scaling FLOP-Erosion — Measured

Config: adaptive attention (tau=0.9, base_ratio=0.5) + reactive drift + adaptive delta-cache MLP, batched per-sequence column selection. Random gsm8k prompts, left-padded. Only batch size varies.

| batch | %SPARSE | attn FLOP ratio | MLP FLOP ratio | total reduction % | avg attn keep_num | avg MLP keep frac | avg kr spread | force-vote hist |
|---|---|---|---|---|---|---|---|---|
| 1 | 75.0 | 0.731 | 0.810 | 15.5 | 130.0 | 0.593 | 0.0000 | {0: 1753, 1: 91} |
| 2 | 77.1 | 0.852 | 0.936 | 5.3 | 209.6 | 0.804 | 0.1048 | {0: 1122, 1: 440, 2: 13} |
| 4 | 79.5 | 0.882 | 0.974 | 2.2 | 238.8 | 0.886 | 0.2034 | {0: 605, 1: 293, 2: 119, 4: 4, 3: 112} |

**force-vote hist** = {n_rows_forcing_dense: step_count} per denoise step; a mass at n>0 with n<batch is the `force.any()` over-refresh tax. **avg kr spread** = mean(kr.max - kr.mean); >0 is the `kr.max()` keep_num inflation tax.

# B=8 sweep — raw result outputs (tracked evidence)

Per-cell raw outputs behind the **B=8** rows of `docs/block_size_and_refresh_study.md`.
Produced 2026-06-16 by `scripts/batch_sweep.sh` (one process per cell, free-GPU auto-pick).
Accuracy = 250 gsm8k problems/cell; FLOP/structural = 32 problems/cell. τ=0.9, base_ratio=0.5,
max_new_tokens 512, bf16. `fl_*` = FLOP (`erosion_mode_compare.py`); `ac_*` = accuracy (`evaluate.py`).

| cell | combined FLOP↓ | %dense | mlp_keep | accuracy | TPF |
|---|---|---|---|---|---|
| dense · bl8 | — | 100 | 1.000 | 93.20% | 5.21 |
| reactive · periodic · bl8 | 2.0% | 91.9 | 0.690 | 91.60% | 5.23 |
| reactive · drift-only · bl8 | 1.1% | 82.0 | 0.927 | 91.60% | 5.24 |
| deferred · periodic · bl8 | 8.8% | 56.3 | 0.751 | 91.20% | 5.31 |
| deferred · drift-only · bl8 | 8.6% | 54.4 | 0.767 | 92.00% | 5.30 |
| dense · bl32 | — | 100 | 1.000 | 92.80% | 5.95 |
| reactive · periodic · bl32 | 8.4% | 56.4 | 0.762 | 90.00% | 5.83 |
| reactive · drift-only · bl32 | 3.1% | 52.0 | 0.921 | 90.80% | 5.96 |
| deferred · periodic · bl32 | 13.5% | 43.9 | 0.703 | 89.20% | 5.63 |
| deferred · drift-only · bl32 | 13.1% | 40.7 | 0.726 | 89.60% | 5.80 |

Each `.out` file is the full stdout (model load + final `✓ gsm8k` summary / `combined=` line).
FLOP↓ and %dense/mlp_keep come from the `fl_*` files; accuracy/TPF from the `ac_*` files.

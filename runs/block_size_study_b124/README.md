# Block-size study — B=1/2/4 raw accuracy outputs (recovered + verified)

Per-cell accuracy outputs (250 gsm8k each) behind the **B=1/2/4** rows of
`docs/block_size_and_refresh_study.md`. These are the original prior-session logs, recovered from
`/eic/tmp` scratch and brought into the worktree (filenames preserved; only `.log`→`.out` so they
escape the `*.log` gitignore). **Every cell was verified to match the published doc number exactly**
(acc + TPF) before being committed — see the table below.

Naming (prior-session convention): `d`=deferred, `r`/`react`=reactive; `fu0`/`accfu0`=drift-only,
`fu8`/`fu2`=periodic cadence; trailing/embedded digit = batch size.

| file | cell | acc | TPF | matches doc |
|---|---|---|---|---|
| dense_bl8_B1/2/4 | dense · bl8 | 92.4 / 92.0 / 90.4 | 1.64 / 2.24 / 3.28 | ✓ |
| acc_bl8_fu2_r1/2/4 | reactive · periodic · bl8 | 91.6 / 88.4 / 88.8 | 1.54 / 2.21 / 3.25 | ✓ |
| accfu0_react1/2/4 | reactive · drift-only · bl8 | 91.2 / 91.2 / 90.8 | 1.56 / 2.19 / 3.31 | ✓ |
| acc_bl8_fu2_d1/2/4 | deferred · periodic · bl8 | 89.2 / 90.4 / 91.6 | 1.51 / 2.16 / 3.18 | ✓ |
| accfu0_def1/2/4 | deferred · drift-only · bl8 | 92.0 / 91.6 / 90.8 | 1.51 / 2.19 / 3.13 | ✓ |
| dense_bl32_B1/2/4 | dense · bl32 | 91.2 / 90.0 / 91.2 | 1.86 / 2.60 / 3.88 | ✓ |
| acc_bl32_r1/2/4_fu8 | reactive · periodic · bl32 | 88.8 / 87.6 / 91.6 | 1.51 / 2.29 / 3.70 | ✓ |
| acc_bl32_r1/2/4_fu0 | reactive · drift-only · bl32 | 88.0 / 92.4 / 92.0 | 1.69 / 2.57 / 3.79 | ✓ |
| acc_bl32_d1/2/4_fu8 | deferred · periodic · bl32 | 91.6 / 88.0 / 88.4 | 1.55 / 2.30 / 3.61 | ✓ |
| acc_bl32_d1/2/4_fu0 | deferred · drift-only · bl32 | 86.8 / 85.2 / 88.4 | 1.48 / 2.27 / 3.56 | ✓ |

**Notes.**
- These are **accuracy** logs only. The B=1/2/4 **FLOP/structural** numbers (combined FLOP↓, %dense,
  mlp_keep) were not saved as per-cell logs; they live in the tracked tables in
  `docs/block_size_and_refresh_study.md` and `docs/batch_scaling_erosion_flop.md`.
- `/eic/tmp` also held exact duplicates (`acc_b{1,2,4}` = `accfu0_react{1,2,4}`; `acc_def{2,4}` =
  `accfu0_def{2,4}`) and the `fu=32≡drift` confirmation set (`acc_bl32_fu32_*`, identical to the
  `fu0` cells) — not copied here to avoid redundancy.
- For B=8 (run later via `scripts/batch_sweep.sh`), both accuracy AND FLOP raw outputs are tracked in
  `runs/b8_sweep/`. Going forward use `batch_sweep.sh` so every cell lands tracked in `runs/`.

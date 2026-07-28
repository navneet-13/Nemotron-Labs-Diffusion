# runs/block_size_refresh_3b — raw outputs

3B (`nvidia/Nemotron-Labs-Diffusion-3B`) bl=32 B=1 sweep, 2026-07-28.
Writeup: `docs/block_size_and_refresh_study_3b.md`. Runner: `scripts/parallel_sweep.sh`.

Per cell under `bl32/B1/`:
- `ac_dense.out` — harness dense baseline (`--sparse --keep-ratio 1.0 --fixed-update 1`)
- `ac_dense_barebones.out` — native dense (`--mode dlm`, no sparse flags); cross-checks keep=1.0 == native
- `ac_<mode>_<method>.out` — accuracy (250 gsm8k), mode∈{reactive,deferred}, method∈{periodic(fu8),drift(fu0)}
- `fl_<mode>_<method>.out` — FLOP/structural (32 problems), `scripts/erosion_mode_compare.py`
- `progress.log` — dispatch log (which cell on which GPU, launch times)

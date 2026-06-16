# Block-size × refresh-method study — raw run outputs

Canonical, consistently-structured raw outputs behind `docs/block_size_and_refresh_study.md`.

## Layout

```
runs/block_size_refresh/
  bl<BL>/                 # block length: bl8, bl32
    B<B>/                 # decode batch size: B1, B2, B4, B8
      ac_dense.out               # dense baseline (accuracy)
      ac_<mode>_<method>.out     # sparse accuracy
      fl_<mode>_<method>.out     # sparse FLOP/structural (where measured)
```
- `<mode>` ∈ {`reactive`, `deferred`} · `<method>` ∈ {`periodic`, `drift`}
- `ac_` = accuracy run (`evaluate.py`, 250 gsm8k). `fl_` = FLOP/structural (`erosion_mode_compare.py`, 32 problems).
- periodic cadence: bl8 → `fixed_update 2`, bl32 → `fixed_update 8`. drift = `fixed_update 0`.
- Fixed across all cells: τ=0.9, base_ratio=0.5, max_new_tokens 512, bf16, per-sequence batched selection.

## Coverage

- **Accuracy:** all 40 cells (2 block sizes × 4 batches × {dense + reactive/deferred × periodic/drift}).
- **FLOP:** B=8 only (8 cells). B=1/2/4 FLOP was not saved per-cell by the original runs; those numbers
  live in the tracked tables (`docs/block_size_and_refresh_study.md`, `docs/batch_scaling_erosion_flop.md`).
  Regenerate with `scripts/batch_sweep.sh "1,2,4" "8,32"` to fill the missing `fl_*` cells.

## Provenance

- **B=8** produced 2026-06-16 by `scripts/batch_sweep.sh` (one process per cell, free-GPU auto-pick).
- **B=1/2/4** recovered from prior-session `/eic/tmp` scratch; **every cell verified to match the
  published doc accuracy + TPF exactly** before commit.

## Regenerate

```bash
scripts/batch_sweep.sh "1,2,4,8" "8,32" 250   # writes straight into this tree (in-place per cell)
```

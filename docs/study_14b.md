# Nemotron-Labs-Diffusion **14B** — sparsity study (INTERIM: smoke + param search done, full run PENDING)

**Date:** 2026-07-28. Branch `worktree-sparse-attn-port`. gsm8k. Model
`nvidia/Nemotron-Labs-Diffusion-14B` (~13.5B params; hidden 5120, 40 layers, 32q/8kv heads,
intermediate 16384, block_size 32). bf16. Companion to the 3B (`block_size_and_refresh_study_3b.md`)
and 8B (`block_size_and_refresh_study.md`) studies.

## Hardware: 2-GPU sharding (required)
14B bf16 ≈ **27 GB > one 23 GB A5000**, so it can't run single-GPU like 3B (8 GB) / 8B (16 GB).
Added `device_map="auto"` sharding via accelerate (1.14.0): `loader.py` `load_model(device_map=)`,
`evaluate.py --device-map auto`, and `TUNE_DEVICE_MAP` env for `erosion_mode_compare.py`. No `.to()`
when sharded; io_same_device returns output on cuda:0 so the per-layer sparse patch stays device-local.
Each run spans **2 GPUs → 4 configs in parallel** (not 8). Runner `scripts/tune_14b.sh` claims GPU pairs.

## Smoke (sharded, n=32) — feasibility PASS
dense 90.62%, sparse deferred-drift @ base=0.5/τ=0.9 also 90.62%. No cross-device errors; sparse patch
device-safe across the shard boundary. Raw: `runs/smoke_14b/{dense,sparse}.out`.

## Dense baseline (n=250, sharded)
**barebones native (`--mode dlm`) = 92.00%  ==  harness keep=1.0 = 92.00%** — exact match, harness
cross-validated on 14B (keep=1.0 is a genuine no-op vs native). Raw: `runs/tune_14b/dense_*_n250.out`.

## Parameter search — deferred·periodic (fu=8), bl=32, B=1, n=250
Grid `base_ratio ∈ {0.5,0.6,0.7} × τ ∈ {0.9,0.95}`. Both levers monotonic (base↑ keeps more neurons,
τ↑ refreshes sooner; each ↑acc ↓FLOP). Runner `scripts/tune_14b.sh`; raw `runs/tune_14b/`.

| base | τ | accuracy | Δ vs dense (92.0) | combined FLOP↓ | mlp_keep |
|---|---|---|---|---|---|
| 0.5 | 0.90 | 86.00% | −6.0 | 23.5% | 0.578 |
| 0.5 | 0.95 | 89.20% | −2.8 | 17.8% | 0.638 |
| 0.6 | 0.90 | 86.40% | −5.6 | 18.0% | 0.675 |
| 0.6 | 0.95 | 93.60% | +1.6 | 13.1% | 0.728 |
| **0.7** | **0.90** | **92.40%** | **+0.4** | **12.8%** | 0.764 |
| 0.7 | 0.95 | 92.80% | +0.8 | 9.0% | 0.809 |

## Findings (interim)
- **14B is far more sparsity-tolerant than 3B**, milder than 8B: base=0.5 already gives 86% (3B collapsed
  to 74.8% there). Retune target is `base≈0.7` (vs 3B's 0.8, 8B's 0.5).
- **FLOP saving at dense-parity is lower than 3B** (~13% vs ~22%): the bigger model's neurons are more
  individually load-bearing, so parity needs keeping more of them (mlp_keep ~0.76 vs 3B's ~0.50).
- **Tentative operating point: `--base-ratio 0.7 --tau 0.9`** → 92.4% (Δ +0.4) at 12.8% FLOP↓ — dense
  with the most saving among the parity cells. base=0.6/τ=0.95 (93.6%, 13.1%↓) is comparable (the +1.6
  likely noise-high at n=250).

## PENDING (next)
- **Step 3 — full 1319-gsm8k run of ALL 5 configs** (dense + reactive/deferred × periodic/drift-only) at
  the chosen HP, to noise-resolve the pick (like the 3B full-suite). NOT yet run.
- FLOP for the other 3 configs at the chosen HP (only deferred-periodic priced in the grid).

## Reproduce
```bash
# param search (2-GPU cells, sharded):
scripts/tune_14b.sh "0.5,0.6,0.7" "0.9,0.95" 250 nvidia/Nemotron-Labs-Diffusion-14B tune_14b deferred 8 32
# dense baseline (sharded):
CUDA_VISIBLE_DEVICES=0,1 python evaluate.py --mode dlm --tasks gsm8k --limit 250 \
  --model nvidia/Nemotron-Labs-Diffusion-14B --device-map auto --block-length 32 --max-new-tokens 512
```

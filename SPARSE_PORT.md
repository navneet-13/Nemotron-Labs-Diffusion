# Sparse-dLLM Port — START HERE

Entry point for the column-sparsity + delta-cache MLP port onto **Nemotron-Labs-Diffusion-8B**.
This connects the code, the docs, and the steps to run a basic evaluation. (The root `README.md` is
the upstream NVlabs eval-harness readme; this file is the sparse-work overview.)

## What this is

Two independent sparsity mechanisms applied during block-diffusion decode, monkeypatched onto the 8B
model (no upstream modeling files edited):
1. **Attention column sparsity** — re-attend only a kept subset of the committed KV prefix.
2. **MLP delta-cache** — recompute only kept neurons; frozen (not zeroed) for the rest (~80% of FLOPs).

`keep=1.0` is bit-identical to dense. Accuracy is ~batch-invariant (~91% gsm8k); the win is
FLOP/throughput (no wall-clock speedup without a fused kernel).

## Documentation map

| doc | what it covers |
|---|---|
| **`docs/SETUP.md`** | environment setup for a fresh checkout (Python, torch, deps, model access) — **read first** |
| **`docs/SPARSE_PORT_IMPLEMENTATION.md`** | the full technique, every metric, results, repo map, NOT-TODOs, follow-ups |
| **`docs/METRICS_METHODOLOGY.md`** | exactly how FLOP reduction / keep ratio / %SPARSE are measured |
| `docs/batch_scaling_erosion.md` | batch-scaling study (reactive vs deferred, drivers) |
| `docs/block_size_and_refresh_study.md` | bl=8 vs bl=32 × periodic vs drift-only refresh, with dense baseline |
| `docs/SESSION_ROLLOVER.md` | session state / decisions / commit history |
| `sparse_port/README.md` | the package-level API/knobs overview |

## Code map

| path | role |
|---|---|
| `sparse_port/` | the implementation (config, context, attention, mlp, selection, adaptive, cache, patch, generate, loader) |
| `evaluate.py` | the runner — loads the model, applies the sparse patch, drives sparse decode; reports accuracy / TPF |
| `scripts/flop_analysis.py` | FLOP/structural instrumentation + analysis modes |
| `scripts/erosion_mode_compare.py` | per-cell FLOP/ratios for one `(mode, B, fixed_update, block_length)` |
| `scripts/step_decomposition.py` | FILTER/SPARSE step-count split per problem |
| `tests/` | unit tests (65 CPU + 1 GPU); `test_attention_parity` guarantees keep=1.0 == dense |

## Run a basic evaluation (after `docs/SETUP.md`)

```bash
# 0. (machine-specific) point caches off a full home dir if needed — see SETUP.md §7
PY=python   # the env's interpreter

# 1. sanity: CPU unit tests
CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/ -m "not gpu" -q          # 65 pass

# 2. dense baseline (exact-dense via the same harness)
CUDA_VISIBLE_DEVICES=0 $PY evaluate.py --tasks gsm8k --limit 250 \
  --sparse --keep-ratio 1.0 --fixed-update 1 --block-length 8 --threshold 0.9 \
  --sparse-batch --batch-size 1

# 3. sparse decode — canonical config (deferred drift + adaptive delta-cache MLP)
CUDA_VISIBLE_DEVICES=0 $PY evaluate.py --tasks gsm8k --limit 250 \
  --sparse --keep-ratio -1 --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse \
  --block-length 8 --threshold 0.9 --sparse-batch --batch-size 4
#   add --reactive-drift for same-step (Sparse-dLLM-faithful) drift gating
#   --fixed-update K: K=0 (or >= block_length) = drift-only; 0<K<block_length = periodic+drift

# 4. measure FLOP reduction / keep ratio / %SPARSE for that config
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 $PY scripts/erosion_mode_compare.py deferred 4 0 8
```

Key flags: `--sparse` (route through the sparse decoder), `--keep-ratio -1 --dynamic` (adaptive
drift-gated), `--mlp-sparse` (delta-cache MLP), `--reactive-drift` (same-step vs default deferred),
`--fixed-update` (refresh cadence), `--sparse-batch --batch-size N` (per-sequence batched decode).

## Headline results (gsm8k)

- **Accuracy batch-invariant ~91%**; FLOP saving is MLP-dominated.
- **Deferred drift is the better mode at batch>1** (e.g. bl=8: ~10% total-model FLOP↓ at B=4 vs
  reactive's ~2%, same accuracy).
- **Larger block size saves more FLOP** (bl=32 ≈ 15–27% vs bl=8 ≈ 10–20% at matched accuracy).
- **No wall-clock speedup** without a fused sparse-MLP kernel.

See `docs/SPARSE_PORT_IMPLEMENTATION.md` §5 for the full tables.

## Status

Local branch `worktree-sparse-attn-port` (pushed to a personal fork; upstream `origin` = NVlabs,
**not** pushed). All code + docs committed; 65 CPU tests green.

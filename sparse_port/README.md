# sparse_port — column-sparse attention + delta-cache MLP for Nemotron-Labs-Diffusion-8B

Ports the Sparse-dLLM "column sparsity + adaptive keep-ratio" KV-cache pruning **and** a
Chipmunk-style delta-cache MLP onto the official 8B block-diffusion model by monkeypatching the
attention and MLP forwards (`patch.py`) and driving block-diffusion decode with `sparse_generate`.
No official modeling files are edited. `keep=1.0` is bit-identical to dense (`test_attention_parity`).

> **Deep reference:** see `docs/SPARSE_PORT_IMPLEMENTATION.md` for the full technique, the exact
> metric definitions/formulas, measured results (reactive vs deferred), and reproduce commands.
> This file is the package-level overview.

## What it prunes (two independent mechanisms)

1. **Attention column sparsity** — every denoise step re-attends only a kept subset of the committed
   KV prefix. A **FILTER** step computes full dense attention and rebuilds the pruned prefix (top
   `keep_num` columns per GQA kv-head); a **SPARSE** step attends only that prefix. (`attention.py`,
   `selection.py`, `cache.py`.)
2. **MLP delta-cache** (`--mlp-sparse`, `mlp.py`) — SwiGLU `h = silu(gate(x))·up(x)`. A FILTER step
   computes the full MLP and caches `out_full`, the top-`k` neuron indices, and `stale_act`. A SPARSE
   step recomputes **only the kept neurons** → `out = out_cached + down_idx(act_sparse − stale_act)`.
   Dropped neurons keep their **frozen** filter-time value (not zeroed) — this is what keeps pruning
   accuracy-neutral, and it is **~80% of the model's FLOPs**, so it dominates the FLOP saving.

In adaptive mode the MLP follows attention's per-step keep ratio (not a fixed `mlp_keep_ratio`).

## Usage

```bash
# batch=1 column-sparse decode (fixed keep ratio)
python evaluate.py --sparse --keep-ratio 0.5 --tasks gsm8k --limit 200

# adaptive keep-ratio (drift-gated) + delta-cache MLP  — the canonical config
python evaluate.py --sparse --keep-ratio -1 --dynamic --base-ratio 0.5 --tau 0.9 \
  --mlp-sparse --block-length 8 --threshold 0.9 --tasks gsm8k --limit 250

# add reactive (same-step) drift instead of the default deferred (next-step) gating
#   ... --reactive-drift

# per-sequence batched selection (batch>1, LEFT-padded prompts)
python evaluate.py --sparse --sparse-batch --batch-size 8 --keep-ratio -1 --dynamic \
  --base-ratio 0.5 --tau 0.9 --mlp-sparse --tasks gsm8k
```

## Knobs (`SparseConfig` / CLI)

| flag | meaning |
|------|---------|
| `--sparse` | route generation through the column-sparse decoder |
| `--keep-ratio R` | fraction of prefix key columns kept; `-1` ⇒ adaptive |
| `--dynamic` | enable adaptive-ratio cosine-drift gating |
| `--tau` | drift threshold for adaptive gating (`sim < tau` ⇒ refresh / go dense) |
| `--base-ratio` | base keep ratio in the adaptive formula `kr=clamp(base·(1.5−progress),0.1,1)` |
| `--fixed-update N` | rebuild dense+sparse cache every N denoise steps (0 ⇒ block start only) |
| `--reactive-drift` | drift measured same-step (top of forward, per-layer) instead of deferred next-step (default off ⇒ deferred) |
| `--mlp-sparse` | enable the delta-cache MLP neuron pruning |
| `--mlp-keep-ratio` | fixed MLP keep fraction (static mode only; adaptive mode follows attention's ratio) |
| `--sparse-batch` | per-sequence column selection (no batch consensus), batch>1 |
| `--batch-size N` | problems per forward for the batched path (needs `--sparse-batch`) |
| `--per-head` / `--no-per-head` | per-KV-head vs shared importance |
| `--pool-kernel-size` | max-pool importance over seq (odd; 1 disables) |

## Drift gating — deferred (default) vs reactive

Both use the same adaptive formula; they differ in *when* drift forces a dense refresh:

- **Deferred** (`reactive_drift=False`, default): drift measured at the bottom of the SPARSE branch;
  if any row drifts below τ the **next** step becomes a FILTER (1-step lag). One shared decision across
  all layers.
- **Reactive** (`reactive_drift=True`, Sparse-dLLM-faithful): drift measured at the **top of every
  step, per layer** (`_reactive_drift_step`); a drifting row forces **this** step dense same-step. The
  realized per-layer state lives in `ctx.layer_cache_state[L]` (layers can diverge), separate from the
  loop-scheduled `ctx.cache_state`.

**Measured takeaway (gsm8k, B=1/2/4):** accuracy is batch-invariant (~91%) in both modes, but FLOP
saving diverges with batch — **deferred is far more batch-robust** (total-model FLOP↓ 20.3/13.5/10.1%)
than reactive (15.4/5.2/2.1%), because reactive's same-step `force.any()` over-refreshes under batched
selection. **Use deferred at batch>1.** Full table + analysis in `docs/SPARSE_PORT_IMPLEMENTATION.md`
and `docs/batch_scaling_erosion.md`.

## Phase-2 batched path (per-sequence selection)

`--sparse-batch --batch-size N` LEFT-pads N chat prompts so real tokens are right-aligned, then runs
`sparse_generate` once with per-sequence column selection (`sparse_topk_filtering_batched` → a
rectangular `[B, Hkv, keep_num, D]` cache; per-row key *sets*, one shared `keep_num`). Padding
correctness is handled end-to-end:

- **prefill** uses the model's native causal+pad mask via a 2D `attention_mask`;
- **per-row `position_ids`** give every sequence its true RoPE positions (pads clamped), so
  left-padding never shifts a real token's position;
- the **bidirectional denoise step** (which ignores `attention_mask` in diffusion mode) applies an
  additive pad bias inside the patched attention forward — both the dense FILTER step (full prefix)
  and the SPARSE step (per-head bias over surviving columns), so pad KV never influences a real token;
- the **early-stop break is batch-safe** (`.all()` not `.any()`): the block keeps denoising until
  *every* row finishes. Identical to the official `.any()` behavior at batch=1.

The Llama-4 positional attention scale is `1.0` for these sequence lengths
(`floor(pos / max_position_embeddings) = 0`), so a shared `cache_position` across the batch is exact.

### Correctness

- **Masking is argmax/accuracy-preserving:** real-position prefill logits and the cached prefix-K match
  the unpadded run to bf16 epsilon. Verified token-for-token on the tiny **fp32** CPU model
  (`tests/test_batched_eval.py::test_left_pad_masking_parity_fp32_tiny`); full bf16 greedy sequences may
  still diverge after ~16 tokens purely from batched-GEMM nondeterminism (not a masking bug).
- **Batched vs batch=1 (gsm8k-40, keep_ratio=0.5):** accuracy **70.00% (bs=8) == 70.00% (batch=1)**.

## Performance — read carefully (FLOP saving ≠ wall-clock)

- **Throughput from batching is real:** at attention-only `keep=0.5`, batched bs=8 is ~**3.1×**
  faster per problem than bs=1 at identical accuracy (forward amortization). This is the **batch**
  speedup, not the sparsity speedup.
- **The sparsity FLOP cut does NOT translate to wall-clock** in the full adaptive + delta-cache MLP
  config: it is ~**1.9× slower** than dense despite ~15-20% fewer matmul FLOPs, because `weight[idx]`
  gather + sliced GEMM can't use dense cuBLAS and FILTER steps add overhead. Realizing the FLOP saving
  as latency needs a **fused sparse-MLP CUDA kernel** (not built). The measured win is FLOP/throughput.

## Known limitation

The batch runs until *all* rows emit EOS, so a row that finishes early keeps generating to fill the
rectangular block; the eval truncates each row at its first EOS before scoring. `ctx.compact` exists
and is unit-tested but is not invoked by the driver (it keeps the batch rectangular) — no mid-batch
compaction.

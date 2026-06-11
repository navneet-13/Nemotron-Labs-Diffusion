# sparse_port — column-sparse attention for Nemotron-Labs-Diffusion-8B

Ports the Sparse-dLLM "column sparsity + adaptive keep-ratio" KV-cache pruning onto
the official 8B model by monkeypatching `Ministral3Attention.forward` and driving
block-diffusion decode with `sparse_generate`. No official modeling files are edited.

## Usage

```bash
# Phase 1 — batch=1 column-sparse decode
python evaluate.py --sparse --keep-ratio 0.5 --tasks gsm8k --limit 200

# adaptive keep-ratio (drift-gated)
python evaluate.py --sparse --keep-ratio -1 --dynamic --tau 0.9 --tasks gsm8k

# Phase 2 — per-sequence batched selection (batch>1, LEFT-padded prompts)
python evaluate.py --sparse --sparse-batch --batch-size 8 --keep-ratio 0.5 --tasks gsm8k
```

## Knobs (`SparseConfig` / CLI)

| flag | meaning |
|------|---------|
| `--sparse` | route generation through the column-sparse decoder |
| `--keep-ratio R` | fraction of prefix key columns kept; `-1` ⇒ adaptive |
| `--tau` | drift threshold for adaptive gating (`--dynamic`) |
| `--fixed-update N` | rebuild dense+sparse cache every N denoise steps (0 ⇒ block start only) |
| `--dynamic` | enable adaptive-ratio cosine-drift gating |
| `--sparse-batch` | Phase 2: per-sequence column selection (no batch consensus) |
| `--batch-size N` | problems per forward for the batched path (needs `--sparse-batch`) |
| `--per-head` / `--no-per-head` | per-KV-head vs shared importance |
| `--pool-kernel-size` | max-pool importance over seq (odd; 1 disables) |

## Phase 2 batched path (Task 11)

`--sparse-batch --batch-size N` LEFT-pads N chat prompts so real tokens are
right-aligned, then runs `sparse_generate` once with per-sequence column selection.
Padding correctness is handled end-to-end:

- **prefill** uses the model's native causal+pad mask via a 2D `attention_mask`;
- **per-row `position_ids`** give every sequence its true RoPE positions (pads clamped),
  so left-padding never shifts a real token's position;
- the **bidirectional denoise step** (which ignores `attention_mask` in diffusion mode)
  applies an additive pad bias inside the patched attention forward — both the dense
  FILTER step (full prefix) and the SPARSE step (per-head bias over surviving columns),
  so pad KV columns never influence a real token;
- the **early-stop break is batch-safe** (`.all()` not `.any()`): the block keeps
  denoising until *every* row finishes, otherwise unfinished rows' blocks would commit
  mask-token garbage. Identical to the official `.any()` behavior at batch=1.

The Llama-4 positional attention scale is `1.0` for these sequence lengths
(`floor(pos / max_position_embeddings) = 0`), so a shared `cache_position` across the
batch is exact.

### Correctness

- **Masking is argmax/accuracy-preserving:** real-position prefill logits and the cached
  prefix-K match the unpadded run to bf16 epsilon (argmax identical), so left-padding
  does not change which token is committed. Full greedy sequences on the bf16 8B model
  may still diverge after ~16 tokens purely from bf16 batched-GEMM nondeterminism (a
  reduction-order effect of batching, **not** a masking bug). Verified deterministically
  on the tiny **fp32** CPU model, where there is no batched-GEMM nondeterminism:
  `sparse_generate` on a prompt LEFT-padded with K pad tokens reproduces the unpadded
  generation **token-for-token** (`tests/test_batched_eval.py::test_left_pad_masking_parity_fp32_tiny`).
- **Batched vs batch=1 (gsm8k-40, keep_ratio=0.5):** accuracy **70.00% (batched bs=8) ==
  70.00% (batch=1)**. Per-problem answers match on every item except problems the model
  fails either way, where bf16 batched-GEMM nondeterminism diverges (expected, benign).

### Throughput (gsm8k-40, keep_ratio=0.5, max_new_tokens=256, RTX A5000)

| run | accuracy | wall clock | per-problem |
|-----|----------|-----------|-------------|
| batch=1 sparse | 70.00% | 222 s | 5.55 s |
| batched bs=8 sparse | 70.00% | 71 s | 1.77 s |

**~3.1× wall-clock speedup per problem at identical accuracy.**

### Known limitation

The batch runs until *all* rows emit EOS, so a row that finishes early keeps generating
to fill the rectangular block; the eval truncates each row at its first EOS before
scoring. This wastes some compute on already-finished rows (no mid-batch compaction in
the driver — `ctx.compact` exists and is unit-tested but is not invoked here because the
driver keeps the batch rectangular).

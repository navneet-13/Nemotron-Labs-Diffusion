# Batch-Scaling FLOP-Erosion Study — Design

**Date:** 2026-06-13
**Branch:** `worktree-sparse-attn-port`
**Status:** Design approved (measurement-only phase)

## Goal

Quantify how the realized FLOP reduction of the column-sparsity port erodes as the
decode batch size grows 1 → 2 → 4 on random (semantically unrelated) gsm8k prompts,
and confirm or refute the two hypothesized erosion drivers. **Measurement only — no
selection or policy changes in this phase.**

## Background: corrected erosion model (code-accurate as of commit 73c61e6)

An earlier framing (`docs/SESSION_ROLLOVER.md` §9) attributed MLP erosion to *union
growth* of per-sequence kept-neuron sets. Reading the batched code shows that is **not**
what the implementation does:

- **Attention** (`sparse_port/selection.py:sparse_topk_filtering_batched`, invoked at
  `sparse_port/attention.py:264-266`): selects KV columns **per row**, gathered into a
  rectangular `[B, Hkv, keep_num, D]` tensor. Each row keeps its own positions; per-row
  attention FLOP ≈ batch=1.
- **MLP** (`sparse_port/mlp.py:mlp_neuron_importance`, `.mean(dim=(0,1))`): importance is
  averaged over **batch and tokens**, producing **one shared consensus neuron set**
  (`mlp_idx[L]`) for the whole batch, with per-row frozen `out_cache`/`stale_act`. So MLP
  matmul FLOP is **flat by construction** — the code never takes a union.

The real erosion driver is **refresh coupling**. The drift schedule is a shared resource:
both attention (`attention.py:318`) and the deferred/reactive force-dense use **`force.any()`**:

> ANY single row drifting below `tau` forces a **whole-batch** dense FILTER refresh.

As B grows, the probability that *some* row drifts each step rises → more forced FILTERs →
**%SPARSE drops** → realized FLOP saving decays for *both* attention and MLP (they ride the
shared `ctx.cache_state`). This is a max-style coupling, not union growth.

A hypothesized **second-order** driver: the rectangular attention gather needs a single
scalar `keep_num`, but the adaptive ratio `kr_t` is per-row `[B]`. It must reduce to one
value (suspected: max), so a high-drift row would pull `keep_num` up for every row. To be
confirmed during measurement.

## What we measure

Per batch size **B ∈ {1, 2, 4}**, on **random unrelated gsm8k prompts, left-padded** to
equal length (worst case / upper bound on divergence):

| Metric | Source | Sample size | Why |
|---|---|---|---|
| **%SPARSE** = denoise forwards staying `cache_state==2` vs forced to `1` | flop_analysis instrumentation | ~32 | Headline coupling metric; `force.any()` should drive it down with B |
| **Realized attn / MLP / total FLOP reduction** vs dense | flop_analysis | ~32 | The actual erosion |
| **avg `keep_num`** (attn kept cols) + **avg effective MLP keep** | flop_analysis | ~32 | Detects whether the rectangular `keep_num` reduction inflates with B (2nd-order source) |
| **Accuracy** | `evaluate.py --sparse-batch --batch-size B` | 250 | Confirms per-row-attn + shared-consensus-MLP holds quality at B>1 |

Structural metrics (%SPARSE, FLOP, keep_num) stabilize fast, so ~32 problems suffices;
accuracy uses 250 to be directly comparable to the existing batch=1 250-sample runs.

## Fixed config (identical to the batch=1 best-config runs)

Attention adaptive (`keep_ratio=-1, dynamic, tau=0.9`), **reactive drift**,
`mlp_sparse` adaptive, `base_ratio=0.5`, `block_length=8`, `threshold=0.9`, bf16,
`max_new_tokens=512`. Only the batch size varies across runs, so any change in the metrics
is attributable to batch scaling alone.

## Implementation surface

- **Extend `scripts/flop_analysis.py`** (currently batch=1) to:
  - accept `--batch-size B` and build left-padded random-prompt batches,
  - record per-forward `cache_state` to compute %SPARSE,
  - record per-FILTER `keep_num` (attention) and `mlp_idx[L].shape[0]` (MLP) to compute
    avg keep / effective MLP keep,
  - confirm the `kr_t [B] → keep_num` reduction (log the reduction op).
- **Accuracy** via existing `evaluate.py --sparse-batch --batch-size B` (Task 11 batched
  eval path already exists; truncates each row at first EOS).
- **Output:** `docs/batch_scaling_erosion.md` — the erosion curve (table over B), plus an
  explicit confirm/refute of (a) `force.any()` %SPARSE decay and (b) `keep_num` inflation.

## Success criteria

1. A reproducible erosion table over B ∈ {1,2,4} for all four metrics.
2. A clear statement of whether %SPARSE decay (driver a) and `keep_num` inflation
   (driver b) are confirmed as the FLOP-erosion mechanisms, with the numbers to back it.
3. Accuracy at B=2,4 reported against the batch=1 250-sample baseline (91.x% band), so we
   know whether the current shared-consensus design is accuracy-safe before designing a fix.

## Explicitly out of scope (next phase, not this one)

- Any change to the refresh-coupling policy (quorum / `force.mean()` / per-row decoupling).
- Any change to column selection (attention per-row, MLP consensus stay as-is).
- A fused sparse-MLP kernel / wall-clock work.

These are deferred until the erosion curve tells us how big the problem actually is.

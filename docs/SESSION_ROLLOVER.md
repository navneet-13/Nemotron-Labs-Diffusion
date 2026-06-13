# Session Rollover — Sparse-dLLM column-sparsity port to Nemotron-Labs-Diffusion

**Purpose:** lossless context handoff. Everything needed to reconstruct the project state, results,
decisions, bugs, and the next open task. Last updated 2026-06-13.

---

## 0. TL;DR / current state
We ported the Sparse-dLLM "column sparsity + adaptive ratio" technique onto
Nemotron-Labs-Diffusion-8B. **Attention** column-sparsity (KV-prefix pruning) and **MLP**
delta-cache neuron-sparsity both work and are accuracy-neutral on GSM8K. Built subagent-driven
(superpowers), heavily reviewed, 56 tests pass. All on a **local** branch, nothing pushed.

**The big caveat:** there is **NO wall-clock speedup** as implemented — the sparse path is ~1.9×
*slower* than dense despite ~21% fewer FLOPs, because the `weight[idx]` gather + sliced matmul
isn't GPU-kernel-efficient. Realizing the FLOP saving as speed needs a **fused sparse-MLP CUDA
kernel** (not built).

**Next open task (where we stopped):** extend to higher batch sizes (2, 4) — measure how much the
FLOP-reduction *erodes* with batch, and decide how columns should be selected across a multi-
sequence batch. Brainstorming was in progress (see §9).

---

## 1. Environment & how to run
- **Worktree (cwd):** `/research/data/transfer/data/n41/Nemotron-Labs-Diffusion/.claude/worktrees/sparse-attn-port`
- **Branch:** `worktree-sparse-attn-port` (LOCAL only; never pushed). `origin` = `git@github.com:NVlabs/Nemotron-Labs-Diffusion.git` (upstream — do NOT push without explicit OK).
- **Revert tag:** `drift-deferred-v1` (commit 7039e98) = deferred-drift-only, before reactive added.
- **Env:** `source /eic/data/n41/nemotron-diff/env.sh` then use `"$ENV_PREFIX/bin/python"` (= `/eic/data/n41/nemotron-diff/envs/diff/bin/python`). Python 3.11, **torch 2.6.0+cu124** (driver is CUDA 12.4 — must be cu124, NOT cu130), transformers 5.11, datasets 5.0.
- **Model:** `nvidia/Nemotron-Labs-Diffusion-8B`, cached at `/eic/data/n41/nemotron-diff/hf_cache` (HF_HOME set by env.sh). Config: hidden 4096, 34 layers, 32 q-heads / 8 kv-heads, head_dim 128, intermediate_size 14336, vocab 131072, block_size 32, `dlm_paradigm=bidirectional`, `attn_implementation=sdpa`. **MLP module path on the loaded model: `model.encoder.layers[i].mlp`** (attention: `...self_attn`). Official modeling: `…/hf_cache/hub/models--nvidia--Nemotron-Labs-Diffusion-8B/snapshots/16c67f0560b912e93e0cabb6e0c4f5c3086d95fc/modeling_ministral.py` (+ modeling_nemotron_labs_diffusion.py).
- **Hardware:** 8× RTX A5000 (23 GB each). 8B bf16 ≈ 16 GB → fits one GPU.
- **GOTCHAS:** (a) `git commit --no-verify` ALWAYS (a commit-verify hook hangs). (b) CPU tests: `CUDA_VISIBLE_DEVICES="" "$ENV_PREFIX/bin/python" -m pytest tests/ -v` (56 pass). (c) home dir is tiny — everything caches on /eic/data/n41. (d) `kill` needed explicit user permission this session.
- **Results dir:** `/eic/data/n41/nemotron-diff/results/` (gsm8k_*.json + .log).
- **Reference repo (the original):** `/research/data/transfer/data/n41/Sparse-dLLM` (branch `batch-scalling-column`). Key file `sparse_modeling.py`: attention adaptive `sparse_dynamic_ratio_forward` L929-1021; MLP `Fast_dLLM_QwenMLP.sparse_static_forward` L307-406; decoder MLP-ratio feed L1626-1644.

### Run examples
```bash
source /eic/data/n41/nemotron-diff/env.sh
cd /research/.../worktrees/sparse-attn-port
# dense baseline
CUDA_VISIBLE_DEVICES=0 "$ENV_PREFIX/bin/python" evaluate.py --mode dlm --tasks gsm8k --limit 250 --block-length 8 --max-new-tokens 512
# attention-adaptive + MLP delta-cache (deferred), the recommended sparse config
CUDA_VISIBLE_DEVICES=0 "$ENV_PREFIX/bin/python" evaluate.py --sparse --keep-ratio -1 --dynamic --tau 0.9 --mlp-sparse --tasks gsm8k --limit 250 --block-length 8 --max-new-tokens 512 --threshold 0.9
# add --reactive-drift for the Sparse-dLLM same-step method; --base-ratio X to move the adaptive center; --sparse-batch --batch-size N for batched
# FLOP analysis: PYTHONPATH=$PWD "$ENV_PREFIX/bin/python" scripts/flop_analysis.py --adaptive-mlp-analysis   (also --mlp-analysis, default attention)
```

---

## 2. Code layout (`sparse_port/` package — all new code)
- `config.py` — `SparseConfig` dataclass. Fields: `enabled, keep_ratio(-1=adaptive), per_head, pool_kernel_size, fixed_update, dynamic, tau, dynamic_scheme(h_verify|v_verify), base_ratio, batched, mlp_sparse, mlp_keep_ratio, reactive_drift`. `.adaptive` property = `keep_ratio==-1 or dynamic`.
- `selection.py` — `head_importance`, `_select_indices`, `sparse_topk_filtering` (batch-consensus `.mean(0)`), `sparse_topk_filtering_batched` (per-sequence, NO consensus).
- `adaptive.py` — `cosine_drift`, `adaptive_keep_ratio` (scalar) + `cosine_drift_batched`, `adaptive_keep_ratio_batched` (per-row). Formula: `progress=(sim-tau)/(1-tau+1e-9); kr=clamp(base*(1.5-progress),0.1,1.0); force=sim<tau`.
- `cache.py` — `SparseKVCache` (replace-not-append per-layer KV store) + `compact_rows` + `.compact(keep_mask)`.
- `context.py` — `SparseContext`: cache_state(0/1/2), sparse_cache, dynamic_ref[L], last_keep_ratio[L], force_dense, layer_cache_state[L] (reactive), key_pad_mask, sparse_pad[L], mlp_idx[L]/mlp_stale_act[L]/mlp_out_cache[L]. `reset_block()` (per block), `compact(keep_mask)`.
- `attention.py` — `sparse_attention_forward` (bound onto Ministral3Attention). `_project_qkv`, `_read_prefix`, `_drift_metric`, `_additive_bias`, `_attend`, `_reactive_drift_step`.
- `mlp.py` — `mlp_neuron_importance`, `mlp_topk_indices`, `sparse_mlp_forward` (bound onto Ministral3MLP).
- `patch.py` — `apply_sparse_patch(model,cfg)`/`remove_sparse_patch(model)` (monkeypatch attn + MLP, attach shared ctx).
- `generate.py` — `sparse_generate(model, prompt_ids, cfg, ...)` (block-diffusion driver reproducing official generate; `@torch.no_grad()`).
- `loader.py` — `load_model`, `tiny_model` (fp32 CPU tiny model for fast deterministic tests).
- `evaluate.py` (modified) — flags: `--sparse --keep-ratio --tau --fixed-update --dynamic --base-ratio --per-head/--no-per-head --pool-kernel-size --sparse-batch --batch-size --mlp-sparse --mlp-keep-ratio --reactive-drift`. (Also fixed `gsm8k`→`openai/gsm8k` for datasets 5.0.)
- `scripts/flop_analysis.py` — instrumented FLOP measurement (`--mlp-analysis`, `--adaptive-mlp-analysis`).
- Tests: `tests/test_*.py` (selection, adaptive, cache, attention_parity, generate, batched_selection, batched_drift, compaction, eval_flags, mlp, reactive_drift, batched_eval). **56 pass.**
- Docs: `docs/superpowers/plans/{2026-06-11-sparse-attention-port.md, 2026-06-12-mlp-delta-sparsity.md}`, `docs/{flop_analysis.md, flop_analysis_mlp.md, flop_analysis_adaptive.md, mlp_skew.md, mlp_results.md, drift_design.md}`, this file.

---

## 3. Mechanism — Attention column sparsity
Prunes the **committed KV prefix** (`past_key_values.layers[L].keys/.values`) that the inner
denoise step re-attends every step (official read L160-162). `cache_state`: 0=dense passthrough
(delegates to `_orig_forward`, bit-identical), 1=FILTER (dense output + build sparse prefix:
score current-block query·prefix-key, top-`keep_ratio` columns per GQA kv-head, store), 2=SPARSE
(attend current block to `cat(sparse_prefix, current_block_kv)`, `mask=None` bidirectional). Llama-4
q-scaling applied before importance. **keep=1.0 ⇒ exact dense (token-for-token).**
**Batched (Phase 2):** `sparse_topk_filtering_batched` gives per-sequence `keep_indices [B,Hkv,keep_num]`
(rectangular; SDPA handles per-row differing key SETS). Left-pad + additive pad-bias mask
(`key_pad_mask`, `sparse_pad`) so pad KV columns aren't attended. **Attention scales to batch
cleanly — each query row attends only its own keep_num keys, independent of other rows ⇒ NO union
erosion at the attention level.**

## 4. Mechanism — MLP delta-cache (Chipmunk-style)
SwiGLU `h = silu(gate(x))*up(x)` ∈ R^14336. FILTER (cs1): full `out=down(h)`; pick top-k neurons by
`|h|·‖down_col‖`; cache `idx`, `stale_act=h[...,idx]`, `out_full`. SPARSE (cs2): recompute only kept
neurons → `out = out_cached + down_idx(act_sparse − stale_act)`. Identity: dropped neurons keep
their FROZEN filter-time contribution; only kept neurons update ⇒ error = drift of dropped neurons
since last refresh. **keep=1.0 ⇒ exact dense.** **The MLP follows attention's per-step adaptive
keep_ratio** (`ctx.last_keep_ratio[L]`, fallback base_ratio) in adaptive mode — NOT a fixed
`mlp_keep_ratio` (that only applies in static mode). Mirrors Sparse-dLLM decoder L1626-1644.

## 5. Drift gating — deferred vs reactive (flag `reactive_drift`, default False)
Same adaptive formula; differ in timing. **Deferred (default):** sim+ratio computed in the SPARSE
branch, applied at the NEXT filter (1-step lag); drift sets `force_dense` → next step becomes filter.
**Reactive (`reactive_drift=True`, Sparse-dLLM faithful, `sparse_dynamic_ratio_forward`):** sim+ratio
computed at the TOP of every attention step; drift forces THIS step dense (`cache_state→1`), ref
refreshed same-step. Per-layer `layer_cache_state[L]` shares the decision with the same-layer MLP.

---

## 6. RESULTS (all GSM8K, block_length=8, threshold=0.9, max_new_tokens=512, bf16, 1× A5000)

### Accuracy
| run (samples) | config | accuracy |
|---|---|---|
| 200 | dense | 91.5% |
| 200 | attention-only, keep 0.5 | 90.5% |
| 200 | attention-only adaptive (tau0.9) | 90.5% |
| 200 | attention-adaptive + sparse_generate control keep=1.0 | 91.5% (== dense, validates driver) |
| 200 | MLP fixed keep 0.5 / 0.7 / 1.0 (superseded by adaptive-MLP) | 90.5 / 90.5 (t=0.9) ; earlier fixed 91.5 / 89.5 / 92.5 |
| 200 | adaptive-MLP deferred base0.5 / base0.7 | 91.0 / 89.5 |
| 200 | adaptive-MLP reactive base0.5 / base0.7 | 91.5 / 90.5 |
| **250** | **dense** | **91.60%** |
| **250** | **deferred adaptive-MLP (base0.5)** | **91.20%** |
| **250** | **reactive adaptive-MLP (base0.5)** | **90.40%** |
| 200 | batched bs=8 attention(+MLP) | == bs=1 accuracy, ~3.1× wall-clock vs bs=1 |

→ All within ~1 pt of dense. **deferred-vs-reactive accuracy difference is within sampling noise**
(reactive won at n=200, deferred won at n=250 — ordering flipped). No reliable accuracy advantage.

### FLOP reduction (matmul-only, total-model; measured by instrumentation, avg kv_len≈162-205 where MLP≈80% of FLOPs, QKV+out≈19%, attn-kv-term≈0.6-0.76%)
| approach | realized MLP-matmul cut | avg MLP keep frac | %SPARSE steps | TOTAL-model FLOP cut |
|---|---|---|---|---|
| attention-only (adaptive) | — | — | — | **~0.14%** |
| deferred adaptive-MLP | 26.1% | 0.55 | 58% | **~21.1%** |
| reactive adaptive-MLP | 19.8% | 0.61 | 50% | **~16.0%** |
| (fixed MLP keep 0.5 / 0.7) | 26.3 / 16.0% | — | — | ~21.3 / ~13.0% |
- `avg MLP keep frac` = mean over all SPARSE delta-path calls of (kept-neuron count k / 14336), k read from `ctx.mlp_idx[L]`. >0.5 because the adaptive formula bumps the ratio up under drift.
- Realized ≪ nominal because ~50-58% of denoise MLP steps are full-dense FILTER refreshes.
- deferred saves more FLOPs than reactive (refreshes less often → keeps fewer neurons, more sparse steps).

### Throughput — TPS (wall-clock tokens/sec, 250-sample, bs=1, 1× A5000)
| config | TPS (tok/s) | s/problem | TPF (tok/forward) | vs dense |
|---|---|---|---|---|
| dense | 44.74 | 5.44 | 1.64 | 1.0× |
| deferred adaptive-MLP | 23.92 | 9.25 | 1.51 | **0.53× (1.9× SLOWER)** |
| reactive adaptive-MLP | 23.93 | 9.71 | 1.57 | 0.53× |
→ **Sparse is ~1.9× slower in wall-clock** despite ~21% fewer FLOPs: `weight[idx]` gather + sliced
GEMM can't use dense cuBLAS; FILTER steps run full MLP + top-k/cache overhead; per-layer Python
gather overhead. **FLOP reduction ≠ speed without a fused sparse-MLP kernel.** (TPF = diffusion
parallelism, ~flat; TPS = real speed, worse.)

---

## 7. MLP skew probe (docs/mlp_skew.md)
Nemotron SwiGLU MLP is FLAT: ~85% of neurons needed for 90% of output mass (72% for 80%) — flatter
than Qwen SwiGLU (69%/80%), nowhere near ReLU (~26%). Naive neuron-drop would be lossy; the
**delta-cache is what makes pruning accuracy-neutral** (freeze, don't zero). Layers roughly uniform;
only last 2 layers notably more prunable.

## 8. Bugs found & fixed (so they're not reintroduced)
1. **Prefix-pruning bug** (e63cc6d): originally pruned the *current block* not the committed prefix; SPARSE dropped the prefix entirely. Parity tests missed it (keep=1.0+fixed_update=1 = all FILTER). Fixed; added a SPARSE-path keep=1.0 parity test (fixed_update=2).
2. **OOM** (cc64f56): `sparse_generate` lacked `@torch.no_grad()` → autograd graph over ~256 forwards OOM'd. Fixed.
3. **Batched bugs** (c482cdb): official early-stop used `.any()` → one finished row abandoned others' masked blocks (→ `.all()`); eval now truncates each row at first EOS before scoring.
4. **Stale `layer_cache_state`** (789a025): reactive+MLP ran the delta path on the post-block dense refresh (cache_state=0) using a stale per-layer state → corrupted KV cache. Fixed: MLP runs dense when `ctx.cache_state==0`.
5. **MLP used fixed ratio** (fe7b86f): originally `cfg.mlp_keep_ratio` always; corrected so adaptive mode follows attention's per-step `last_keep_ratio[L]` (matches Sparse-dLLM).

---

## 9. Batch-size scaling & FLOP erosion — COMPLETE (2026-06-13)
Full writeup: `docs/batch_scaling_erosion.md`. Spec/plan:
`docs/superpowers/specs/2026-06-13-batch-scaling-erosion-design.md`,
`docs/superpowers/plans/2026-06-13-batch-scaling-erosion.md`. Tooling:
`scripts/flop_analysis.py --erosion-analysis`; raw FLOP table `docs/batch_scaling_erosion_flop.md`.

**Corrected mental model (the old brainstorm framing here was WRONG and the code/measurement
refuted it):** the batched MLP does NOT take a per-seq union — `mlp_neuron_importance.mean(0,1)` is
already a batch-shared CONSENSUS set, so MLP FLOP is flat-by-construction, not union-growing. The
real erosion is two `max`-style collapses of the per-row drift decision: **(a) `force.any()`** (any
row drifts → whole-batch dense refresh) and **(b) `kr.max()`** (per-row keep ratios collapse to the
max so no row is under-served).

**Measured result (config: adaptive τ=0.9 base0.5 + reactive drift + adaptive delta-cache MLP):**
- **Accuracy batch-invariant:** B=1/2/4 = 91.2% / 91.2% / 90.8% (gsm8k, 250). Consensus-MLP +
  per-row-attn holds quality at B>1.
- **FLOP reduction erodes hard:** total-model matmul reduction **15.5% → 5.3% → 2.2%** (B=1/2/4).
- **Dominant driver = (b) `kr.max()` keep-inflation, NOT (a) refresh.** avg attn keep_num
  130→209.6→238.8; avg MLP keep frac 0.593→0.804→0.886; kr_spread 0→0.105→0.203. Meanwhile %SPARSE
  *rose* (75→79.5), so refresh frequency (driver a) did NOT reduce sparse-step fraction — driver a's
  divergence is real (force-vote: 4.9%→28.8%→46.6% of steps have ≥1 row forcing dense) but its FLOP
  impact is swamped by keep-inflation.
- **Throughput (TPF) still climbs:** 1.56→2.19→3.31 (≈2.1× at B=4) — batched forwards amortize;
  orthogonal to the column-sparsity FLOP benefit.

**Conclusion / go-no-go:** per-row varlen attention is **NOT worth it** for total FLOP (attention
kv-term is <1% of model FLOPs; the erosion that matters is the MLP, ~80%, and MLP erosion is
*fundamental* — shared weights force a consensus keep-set that `kr.max()` inflates toward dense). The
delta cache keeps accuracy flat but cannot keep FLOP cheap once the consensus keep-fraction inflates.

**Follow-ups (cheap→expensive, NOT yet done):** (1) relax `kr.max()` → `kr.mean()`/percentile (≈1-line
knob; recovers FLOP at B>1, accuracy cost bounded by delta cache — highest-leverage cheap experiment);
(2) quorum refresh (`force` only if ≥k rows drift) instead of `force.any()`; (3) sequence bucketing by
drift similarity to keep per-batch divergence low; (4) else treat delta-cache FLOP saving as a batch≈1
feature and take batched throughput (TPF) as the separate B>1 win.

**Code added this study (all merged):** per-row `last_kr_vec`/`last_force_vec` stash in
`context.py`+`attention.py` (instrumentation, no behavior change); divergence/keep_num accumulators +
`run_config_batched` + `--erosion-analysis` mode in `scripts/flop_analysis.py`; OOM fix (native bf16
load) in `sparse_port/loader.py` and `evaluate.py`. Tests in `tests/test_flop_erosion.py`.

---

## 10. Status of background work
Nothing running (all GPUs idle). Branch kept local, all committed. Full CPU suite green (incl. new
`test_flop_erosion.py`). The deferred method is still the default (`reactive_drift=False`); reactive
behind the flag; revert tag `drift-deferred-v1`. **Env:** caches/models/tmp redirected to /eic via
`/eic/data/n41/env.sh` (home fs is full at 51G/51G — `~/.bashrc` auto-source could NOT be added,
pending home space; source it manually before runs). GPU runs need `PYTHONPATH=<repo-root>` for
`scripts/flop_analysis.py` (it lives in scripts/, not the root).

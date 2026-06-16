# Session Rollover — Sparse-dLLM column-sparsity port to Nemotron-Labs-Diffusion

**Purpose:** lossless context handoff. Everything needed to reconstruct the project state,
results, decisions, fixes, gotchas, decided-AGAINST items, and open follow-ups — so the next
session does **no redundant work**. Last updated **2026-06-15** (block-size × refresh-method study,
doc/repo hardening, fork push).

> **NEW canonical entry point:** start at **`SPARSE_PORT.md`** (root) → `docs/SETUP.md` →
> `docs/SPARSE_PORT_IMPLEMENTATION.md` → `docs/METRICS_METHODOLOGY.md` → the study docs. This
> rollover is the session-history/decisions handoff; the impl guide is the technical reference.
> Read order to resume: **§A (this session's addendum)** → §0 → §1 (env) → §11 (NOT-TODOs) →
> §12 (follow-ups) → §13 (index).

---

## 0. TL;DR / current state
Ported the Sparse-dLLM "column sparsity + adaptive ratio" technique onto
**Nemotron-Labs-Diffusion-8B**. (Branch now **pushed to a personal fork** — see §A.) Sub-projects,
all **COMPLETE**:
1. **Attention column-sparsity** (KV-prefix pruning, adaptive ratio) — accuracy-neutral on gsm8k.
2. **MLP delta-cache neuron-sparsity** (Chipmunk-style freeze-not-zero) — accuracy-neutral, ~21%
   total-model FLOP cut at batch=1.
3. **Batch-scaling FLOP-erosion study** (this session) — accuracy stays flat at B=1/2/4 but the
   FLOP saving erodes 15.4%→2.1% **in reactive** (both drivers material, ≈⅓ refresh/⅔ keep-inflation);
   **DEFERRED (default) is batch-robust: 20.3%→10.1%, same accuracy** — use deferred at batch>1 (§8).

**Two standing caveats:**
- **No wall-clock speedup** as implemented — the sparse path is ~1.9× *slower* than dense despite
  ~21% fewer FLOPs, because `weight[idx]` gather + sliced matmul isn't cuBLAS-efficient. Realizing
  the FLOP saving as speed needs a **fused sparse-MLP CUDA kernel** (not built).
- **Batching erodes the FLOP saving** (the `kr.max()`/`force.any()` collapse, §6/§8) but **lifts
  throughput** (TPF) regardless.

**No active open implementation task.** All measurement work this session is complete. 65 CPU tests
green. The cheapest *optional* next experiments: τ sweep, and the static-keep refresh sweep (§A.6/§12).

---

## A. SESSION ADDENDUM (2026-06-15) — read this first

This session was **measurement, metric-correctness, and documentation** — NO change to the sparse
mechanism in `sparse_port/` (last code touch there was prior-session `1568065`). What happened:

### A.1 Metric bugs found + fixed (two changed conclusions)
1. **`%SPARSE` measured the *schedule*, not reality** (`31a51ce`). Counted off `ctx.cache_state`
   (loop cadence); in reactive mode drift forces dense via the per-layer `eff_cs`/`layer_cache_state`,
   which bypasses `ctx.cache_state`. Old `%SPARSE` was batch-invariant (~75%) and blind to reactive
   refreshes. **Fixed: read realized `eff_cs`, count per-call over all layers** (mirrors the MLP path).
   Realized `%SPARSE` then falls 46.8→22.6% at B=1/2/4. This **overturned** "driver a (refresh)
   swamped" → BOTH drivers material (≈⅓ refresh / ⅔ keep-inflation). Headline FLOP unchanged.
2. **Divergence one-step lag** (`8c27faa`). Force-vote/kr_spread read *before* the forward stashed the
   vectors. Fixed: read post-forward. force-dense share 4.9/28.8/46.6% → 12.4/32.3/47.9%.
3. **Ratio-of-sums, not mean-of-ratios** (`84b6496`). Confirmed the FLOP reduction already sums actual
   per-(step,layer) FLOPs then ratios (correct, FLOP-weighted) — NOT a mean of per-step ratios. Removed
   a sub-token `int()` on `avg_prefix`. Documented in `docs/METRICS_METHODOLOGY.md`.

### A.2 Block-size × refresh-method study (NEW, COMPLETE) — `docs/block_size_and_refresh_study.md`
Comprehensive tables (dense baseline + {reactive,deferred} × {periodic,drift-only} × B∈{1,2,4,8}) for
**bl=8 and bl=32**. Accuracy on 250 gsm8k; FLOP/structural on 32. Key results:
- **`fixed_update ≥ block_length` ≡ `fixed_update=0` (drift-only)** — confirmed *bit-identical FLOP AND
  exact accuracy* (fu=32 vs fu=0 at bl=32, all 6 cells). Because `steps_per_block = block_length`
  (`generate.py:98`), the period-N cadence can't fire inside an N-step block. So `fu=8` is **inert at
  bl=8** (= drift-only) but **active at bl=32** (FILTER at i=0,8,16,24).
- **Larger block → more FLOP saving** (longer block amortizes the block-start FILTER).
- **Best config is block-size-dependent — no universal winner:**
  - **bl=8 → deferred drift-only** (`--fixed-update 0`): 20.3/13.5/10.1% FLOP↓ at ≈dense accuracy.
  - **bl=32 → deferred periodic** (`--fixed-update 8`): 17–27% FLOP↓; drift-only here over-stales the
    long block and loses 4–5 pts accuracy.
- **Mechanism — "staleness budget":** dropped KV cols + frozen MLP neurons go stale between refreshes;
  short blocks can't accumulate drift (lazy refresh is free), long blocks can (need periodic refresh).
- **Adaptive coupling (why more refreshes ≠ more accuracy):** more refreshes keep drift low → adaptive
  `kr` keeps *fewer* neurons → accuracy ~flat, FLOP profile shifts. To see "more refresh→more acc" you
  must use a **static** keep_ratio (not `--dynamic`).
- Reactive-vs-deferred batch-scaling (corrected, `02770a5`): deferred batch-robust, reactive collapses.
- **B=8 added 2026-06-16 (`375303f`):** trends hold. Accuracy still batch-flat (dense 93.2/92.8 at
  bl=8/32; sparse 89–92%). Deferred stays far ahead of reactive: B=8 deferred 8.6–8.8% (bl=8) /
  13.1–13.5% (bl=32) vs reactive 1.1–2.0% / 3.1–8.4%. At bl=32 the deferred periodic-vs-drift-only
  accuracy edge washes out by B=8 (both ~3pt under dense). Run via **`scripts/batch_sweep.sh
  "1,2,4,8" "8,32" 250`** (in-repo; free-GPU auto-pick). **All raw outputs (B=1/2/4/8) tracked** under
  `runs/block_size_refresh/bl<BL>/B<B>/{ac,fl}_<mode>_<method>.out` (B=1/2/4 recovered from /eic/tmp +
  verified vs doc; B=8 fresh). See [[keep-task-artifacts-in-worktree]].

### A.3 Tooling added (committed)
- `scripts/erosion_mode_compare.py <mode> <B> [fixed_update=8] [block_length=8]` — per-cell FLOP/ratios.
- `scripts/step_decomposition.py <mode> <B> [fixed_update=8] [block_length=8]` — FILTER/SPARSE step split
  (`dense` mode = exact-dense via keep=1.0). Both label `fu≥block_length` as `drift-only`.
- `scripts/flop_analysis.py` instrumentation: realized `%SPARSE`/eff_cs, `force_dense_share`, `div_steps`.

### A.4 Docs added (committed) — the repo is now self-serve
`SPARSE_PORT.md` (root START-HERE) · `docs/SETUP.md` (env) · `docs/SPARSE_PORT_IMPLEMENTATION.md`
(technique+metrics+results+repo map) · `docs/METRICS_METHODOLOGY.md` (how metrics are gathered) ·
`docs/block_size_and_refresh_study.md` (the bl tables) · `requirements.txt` (pinned runtime deps).

### A.5 Env correction + infra (IMPORTANT)
- **Actual live env: torch 2.9.1 / CUDA 12.8 (cu128)**, transformers 4.57.1, datasets 4.8.5, numpy
  2.4.4, Python 3.11.15, **accelerate NOT installed**. The old "cu124" note was STALE — corrected in
  `requirements.txt` + `docs/SETUP.md`.
- **Fork remote:** `fork` → `https://github.com/navneet-13/Nemotron-Labs-Diffusion` (the user's fork;
  HTTPS URL but git's `insteadOf` rewrites to SSH so push needs no PAT). **Pushed** branch
  `worktree-sparse-attn-port` here. `origin` = NVlabs — still do NOT push there.
- **GPU fan-out pattern:** independent `(mode,B,fu,bl)` cells run fully parallel across the 8 GPUs
  (each loads its own ~16 GB bf16 model). **Sweep runner: `scripts/batch_sweep.sh`** (in-repo,
  committable; outputs → tracked `runs/block_size_refresh/bl<BL>/B<B>/`). Pick a FREE GPU per cell (<1 GB used) — the box
  is shared (e.g. the Sparse-dLLM reference repo runs its own evals on some GPUs). Do NOT put runners
  or results in `/eic/tmp` (only the HF model cache goes to /eic). See [[keep-task-artifacts-in-worktree]].

### A.6 What does NOT work / decided-against (this session)
- **`fixed_update ≥ block_length` does nothing vs `fu=0`** — don't expect a periodic effect there.
- **More refreshes do NOT raise accuracy in adaptive mode** (the §A.2 coupling). Only a STATIC-keep
  sweep (`--keep-ratio 0.5 --mlp-keep-ratio 0.5 --fixed-update {1,2,4,8}`, no `--dynamic`) would isolate
  the refresh→accuracy trend — NOT YET RUN (optional follow-up).
- `fu=2` at bl=8 is the refresh-*count* analog of `fu=8`@bl=32, not the *density* analog (4× denser).

### A.7 Commit/push state (as of handoff)
`docs/block_size_and_refresh_study.md` (full bl=8+bl=32 tables) and this rollover addendum were
committed at **`24c84d1`** and **pushed to `fork`**. This §A.7/§14 status update is the only
follow-up commit after that. Everything is committed and pushed — **nothing pending**.

---

## 1. Environment & how to run  ← READ THIS BEFORE RUNNING ANYTHING
- **Worktree (cwd):** `/research/data/transfer/data/n41/Nemotron-Labs-Diffusion/.claude/worktrees/sparse-attn-port`
- **Branch:** `worktree-sparse-attn-port`. **Pushed to `fork`** (user's fork, §A.5); `origin` = NVlabs
  upstream — do NOT push there without explicit OK.
- **Revert tag:** `drift-deferred-v1` (commit `7039e98`) = deferred-drift-only, before reactive added.
- **Python interpreter (LIVE):** `/eic/data/n41/conda-envs/agentic-bench/bin/python` — **Python 3.11.15,
  torch 2.9.1 / CUDA 12.8 (cu128), transformers 4.57.1, datasets 4.8.5, numpy 2.4.4, accelerate NOT
  installed.** (The old "cu124" note was STALE; pinned in `requirements.txt`.) An even older memory
  referenced `/eic/data/n41/nemotron-diff/envs/diff` — a *different, stale* env; agentic-bench is live.
- **Env redirect (MANDATORY — home is FULL):** `source /eic/data/n41/env.sh` before every run.
  Home `/nethome/n41` is **100% full (51G/51G, 0 free)**, so all caches/models/tmp MUST go to
  `/eic`. `env.sh` exports HF_HOME=`/eic/data/n41/nemotron-diff/hf_cache`, HUGGINGFACE_HUB_CACHE,
  HF_DATASETS_CACHE, XDG_CACHE_HOME, PIP_CACHE_DIR, UV_CACHE_DIR, CONDA_PKGS_DIRS, CONDA_ENVS_DIRS,
  TORCH_HOME, TORCH_EXTENSIONS_DIR, TRITON_CACHE_DIR, TMPDIR/TEMP/TMP, MPLCONFIGDIR — all under /eic.
  The **user maintains `env.sh`**; do NOT edit `~/.bashrc` or any system/login file, and do NOT
  `rm` home contents (see [[env-redirect-preference]] memory).
  - **env.sh do-NOT-set gotchas:** never set `TRANSFORMERS_CACHE` (newer transformers mis-resolves
    it vs HF_HOME/hub) or `HF_HUB_OFFLINE=1` (datasets≥4.8 raises before falling back to local
    cache). HF_HOME + HUGGINGFACE_HUB_CACHE are sufficient.
- **Model:** `nvidia/Nemotron-Labs-Diffusion-8B`, cached at `/eic/data/n41/nemotron-diff/hf_cache`.
  Dims: hidden 4096, 34 layers, 32 q-heads / 8 kv-heads, head_dim 128, intermediate 14336, vocab
  131072, block_size 32, `dlm_paradigm=bidirectional`, `attn_implementation=sdpa`. **MLP module path
  on the loaded model: `model.encoder.layers[i].mlp`** (attention: `…self_attn`).
- **Hardware:** 8× RTX A5000 (**23 GB** each). 8B in bf16 ≈ 16-18 GB → fits one GPU; fp32 ≈ 32 GB →
  **OOMs** (see §10 fix).
- **GOTCHAS (all load-bearing):**
  - (a) `git commit --no-verify` ALWAYS (a commit-verify hook hangs).
  - (b) CPU tests: `source /eic/data/n41/env.sh && CUDA_VISIBLE_DEVICES="" /eic/data/n41/conda-envs/agentic-bench/bin/python -m pytest tests/ -m "not gpu" -q` → **65 pass, 1 gpu deselected**.
  - (c) To run `scripts/flop_analysis.py` directly, set **`PYTHONPATH=<repo-root>`** (the script
    lives in `scripts/`, so `import sparse_port` fails otherwise). `evaluate.py` is at the root so
    it doesn't need this.
  - (d) Model load MUST use `from_pretrained(..., torch_dtype=dtype).to(device)` (native bf16), NOT
    `.to(device).to(dtype)` (fp32→OOM on 23 GB). Both `loader.py` and `evaluate.py` fixed.
- **Reference repo (the original):** `/research/data/transfer/data/n41/Sparse-dLLM` (branch
  `batch-scalling-column`). Key file `sparse_modeling.py`: attention adaptive
  `sparse_dynamic_ratio_forward` L929-1021; MLP `Fast_dLLM_QwenMLP.sparse_static_forward` L307-406;
  decoder MLP-ratio feed L1626-1644.

### Run examples (all prefixed with the env source)
```bash
source /eic/data/n41/env.sh
PY=/eic/data/n41/conda-envs/agentic-bench/bin/python
cd /research/data/transfer/data/n41/Nemotron-Labs-Diffusion/.claude/worktrees/sparse-attn-port
# dense baseline (250 gsm8k)
CUDA_VISIBLE_DEVICES=0 $PY evaluate.py --mode dlm --tasks gsm8k --limit 250 --block-length 8 --max-new-tokens 512
# best sparse config (attention adaptive + reactive drift + adaptive delta-cache MLP)
CUDA_VISIBLE_DEVICES=0 $PY evaluate.py --tasks gsm8k --limit 250 --sparse --keep-ratio -1 --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse --reactive-drift --block-length 8 --threshold 0.9
#   add: --sparse-batch --batch-size N   for batched decode
# FLOP analyses (NOTE the PYTHONPATH):
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 $PY scripts/flop_analysis.py --adaptive-mlp-analysis
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 $PY scripts/flop_analysis.py --erosion-analysis --erosion-batches 1,2,4 --limit 32 --max-new-tokens 512 --block-length 8 --threshold 0.9 --erosion-out docs/batch_scaling_erosion_flop.md
```

---

## 2. Code layout (`sparse_port/` package + `scripts/` + tests)
- `config.py` — `SparseConfig`: `enabled, keep_ratio(-1=adaptive), per_head, pool_kernel_size,
  fixed_update, dynamic, tau, dynamic_scheme(h_verify|v_verify), base_ratio, batched, mlp_sparse,
  mlp_keep_ratio, reactive_drift`. `.adaptive` = `keep_ratio==-1 or dynamic`.
- `selection.py` — `head_importance`, `_select_indices`, `sparse_topk_filtering` (batch-consensus
  `.mean(0)`), `sparse_topk_filtering_batched` (per-sequence, NO consensus; rectangular
  `[B,Hkv,keep_num]`, single scalar `keep_num`).
- `adaptive.py` — `cosine_drift`/`adaptive_keep_ratio` (scalar) + `cosine_drift_batched`/
  `adaptive_keep_ratio_batched` (per-row `[B]`). Formula:
  `progress=(sim-tau)/(1-tau+1e-9); kr=clamp(base*(1.5-progress),0.1,1.0); force=sim<tau`.
- `cache.py` — `SparseKVCache` (replace-not-append per-layer KV) + `compact_rows` + `.compact()`.
- `context.py` — `SparseContext`: cache_state(0/1/2), sparse_cache, dynamic_ref[L],
  last_keep_ratio[L], force_dense, layer_cache_state[L] (reactive), key_pad_mask, sparse_pad[L],
  mlp_idx[L]/mlp_stale_act[L]/mlp_out_cache[L], **last_kr_vec[L]/last_force_vec[L]** (NEW this
  session — per-row `[B]` drift vectors, instrumentation-only, stashed by attention, read by
  flop_analysis; cleared in reset_block, compacted in compact). `reset_block()`, `compact(mask)`.
- `attention.py` — `sparse_attention_forward` (+ `_project_qkv`, `_read_prefix`, `_drift_metric`,
  `_additive_bias`, `_attend`, `_reactive_drift_step`). Batched drift branches stash `last_kr_vec`/
  `last_force_vec` then collapse via `kr.max()`/`force.any()` (§6).
- `mlp.py` — `mlp_neuron_importance` (`.mean(0,1)` ⇒ batch-shared **consensus** neuron set),
  `mlp_topk_indices`, `sparse_mlp_forward`.
- `patch.py` — `apply_sparse_patch`/`remove_sparse_patch` (monkeypatch attn+MLP, attach shared ctx).
- `generate.py` — `sparse_generate(model, prompt_ids, cfg, …, attention_mask=)` (block-diffusion
  driver; `@torch.no_grad()`; `attention_mask` = left-padded batched support).
- `loader.py` — `load_model` (native bf16, fixed), `tiny_model` (fp32 CPU, for tests).
- `evaluate.py` (modified) — flags `--sparse --keep-ratio --tau --fixed-update --dynamic
  --base-ratio --per-head/--no-per-head --pool-kernel-size --sparse-batch --batch-size --mlp-sparse
  --mlp-keep-ratio --reactive-drift`; `--mode` (default `dlm`), `--tasks` (default `gsm8k`);
  `gsm8k`→`openai/gsm8k`; native-bf16 load fix.
- `scripts/flop_analysis.py` — instrumented FLOP. Modes `--mlp-analysis`, `--adaptive-mlp-analysis`,
  **`--erosion-analysis`** (NEW; `--erosion-batches`, `--erosion-out`). NEW: `Accum` divergence/
  keep_num fields (`div_steps, force_vote_hist, kr_spread_sum, attn_keep_sum/calls`) + accessors
  (`record_divergence, avg_kr_spread, avg_attn_keep`); `run_config_batched`; `build_erosion_config`;
  `render_erosion_table`; `erosion_main`.
- Tests: `tests/test_*.py` (selection, adaptive, cache, attention_parity, generate,
  batched_selection, batched_drift, compaction, eval_flags, mlp, reactive_drift, batched_eval,
  **test_flop_erosion**). **65 CPU pass + 1 gpu** (`test_run_config_batched_populates_divergence`,
  needs a GPU + `HF_HOME`).

---

## 3. Mechanism — Attention column sparsity
Prunes the **committed KV prefix** (`past_key_values.layers[L].keys/.values`) re-attended every
denoise step. `cache_state`: 0=dense passthrough (`_orig_forward`, bit-identical), 1=FILTER (dense
out + build sparse prefix: score current-block query·prefix-key, top-`keep_ratio` columns per GQA
kv-head, store), 2=SPARSE (attend current block to `cat(sparse_prefix, current_kv)`, `mask=None`
bidirectional). Llama-4 q-scaling before importance. **keep=1.0 ⇒ exact dense.**
**Batched:** `sparse_topk_filtering_batched` → per-sequence `keep_indices [B,Hkv,keep_num]`
(rectangular; SDPA handles per-row differing key SETS, but **uniform keep_num** — see §6).
Left-pad + additive pad-bias (`key_pad_mask`, `sparse_pad`) so pad KV isn't attended. Each query row
attends only its own keys ⇒ **per-row independent (quality-wise)**.

## 4. Mechanism — MLP delta-cache (Chipmunk-style)
SwiGLU `h=silu(gate(x))*up(x) ∈ R^14336`. FILTER (cs1): full `out=down(h)`; pick top-k neurons by
`|h|·‖down_col‖`; cache `idx`, `stale_act=h[…,idx]`, `out_full`. SPARSE (cs2): recompute only kept
neurons → `out = out_cached + down_idx(act_sparse − stale_act)`. Dropped neurons keep their FROZEN
filter-time value (error = their drift since refresh). **keep=1.0 ⇒ exact dense.** In adaptive mode
the MLP follows **attention's per-step `last_keep_ratio[L]`** (fallback base_ratio), NOT a fixed
`mlp_keep_ratio` (static-mode only). **Batched: `mlp_neuron_importance.mean(0,1)` ⇒ ONE batch-shared
consensus neuron set** (per-row out_cache/stale_act still freeze independently). So MLP FLOP is
**flat-by-construction** in batch — it never takes a per-seq union (this refuted an earlier
assumption; §8).

## 5. Drift gating — deferred vs reactive (`reactive_drift`, default False)
Same adaptive formula; differ in timing. **Deferred:** sim+ratio computed in the SPARSE branch,
applied at the NEXT filter (1-step lag). **Reactive (Sparse-dLLM faithful):** sim+ratio at the TOP of
every step; drift forces THIS step dense same-step; per-layer `layer_cache_state[L]` shares the
decision with the same-layer MLP. Accuracy difference is within sampling noise (§7); the batch-scaling
study used **reactive** (the faithful/recommended method).

## 6. Mechanism — the batched `kr.max()` / `force.any()` collapse (the erosion lever)
In batched mode each layer computes **per-row** drift → per-row keep ratio `kr [B]` and force-dense
vote `force [B]` (`cosine_drift_batched`/`adaptive_keep_ratio_batched`). But the sparse cache is a
**rectangular tensor** needing ONE `keep_num` for the whole batch, and there is ONE shared
`cache_state`. So the per-row decisions are collapsed by two `max`-style reductions:
- **`kr.max()`** (`attention.py` reactive `_reactive_drift_step` + deferred SPARSE branch):
  `keep_num = round(prefix_len · kr.max())`. "Keep the MOST columns any row asks for, so no row is
  under-served." ⇒ one high-drift row (kr→1.0) forces the whole batch toward dense.
- **`force.any()`**: any row drifting below τ forces a whole-batch dense refresh.
Both are deliberate **over-serve** choices (correctness-conservative; rectangular-tensor /
shared-cache_state constraint). **They are the entire reason batching erodes the FLOP saving** (§8),
and they erode through DIFFERENT metrics: **`force.any()` → realized %SPARSE falls** (whole steps
forced dense; reactive `eff_cs=1`), **`kr.max()` → keep_frac rises** (surviving sparse steps keep
more). MLP saving = `%SPARSE·(1−keep_frac)`; measured split ≈ ⅓ refresh / ⅔ keep-inflation (NOT
"force.any swamped" — that was a metric bug, §10 #10). The instrumentation stashes the pre-collapse
`kr`/`force` vectors (`last_kr_vec`/`last_force_vec`) so the study measures the divergence directly.

---

## 7. RESULTS — batch=1 port (gsm8k, block 8, threshold 0.9, max_new_tokens 512, bf16, 1 GPU)
### Accuracy (representative)
| run | config | accuracy |
|---|---|---|
| 250 | dense | 91.60% |
| 250 | deferred adaptive-MLP (base0.5) | 91.20% |
| 250 | reactive adaptive-MLP (base0.5) | 90.40% (n=250) / **91.20% (re-measured this session, batched B=1)** |
| 200 | dense / attn-only / keep=1.0 control | 91.5 / 90.5 / 91.5 |
→ All within ~1 pt of dense. **deferred-vs-reactive is within sampling noise** (ordering flipped
between n=200 and n=250). No reliable accuracy advantage either way.

### FLOP reduction (matmul-only, total-model; MLP≈80% of FLOPs, QKV+out≈19%, attn-kv-term≈0.6-0.76%)
| approach | realized MLP cut | avg MLP keep | %SPARSE | TOTAL FLOP cut |
|---|---|---|---|---|
| attention-only (adaptive) | — | — | — | ~0.14% |
| deferred adaptive-MLP | 26.1% | 0.55 | 58% | **~21.1%** |
| reactive adaptive-MLP | 19.8% | 0.61 | 50% | ~16.0% |
Realized ≪ nominal because ~50-58% of denoise MLP steps are full-dense FILTER refreshes.

### Throughput (250-sample, bs=1) — NO wall-clock win
| config | TPS tok/s | TPF | vs dense |
|---|---|---|---|
| dense | 44.74 | 1.64 | 1.0× |
| sparse (deferred/reactive) | ~23.9 | ~1.5 | **0.53× (1.9× SLOWER)** |
`weight[idx]` gather + sliced GEMM can't use dense cuBLAS; FILTER overhead. **FLOP cut ≠ speed
without a fused sparse-MLP kernel.**

---

## 8. RESULTS — batch-scaling FLOP-erosion study (2026-06-13, COMPLETE)
Writeup `docs/batch_scaling_erosion.md`; raw `docs/batch_scaling_erosion_flop.md`; spec
`docs/superpowers/specs/2026-06-13-batch-scaling-erosion-design.md`; plan
`docs/superpowers/plans/2026-06-13-batch-scaling-erosion.md`. Config: adaptive τ=0.9 base0.5 +
reactive drift + adaptive delta-cache MLP. FLOP/structural on 32 random gsm8k problems; accuracy 250.

| batch | %SPARSE (realized) | attn ratio | MLP ratio | **total reduction** | avg attn keep_num | avg MLP keep | kr_spread | force-dense share | accuracy | TPF |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 46.8 | 0.821 | 0.810 | **15.4%** | 122.6 | 0.593 | 0.000 | 12.4% (n=2524) | 91.20% | 1.56 |
| 2 | 32.7 | 0.953 | 0.936 | **5.2%** | 221.7 | 0.804 | 0.112 | 32.3% (n=2111) | 91.20% | 2.19 |
| 4 | 22.6 | 0.981 | 0.974 | **2.1%** | 277.3 | 0.886 | 0.212 | 47.9% (n=1478) | 90.80% | 3.31 |

(**%SPARSE = realized sparse fraction** = denoise attn calls that actually ran sparse (eff_cs==2,
all layers). force-dense share = ≥1-row-voting-dense over div_steps (NOT 1−%SPARSE). All regenerated
2026-06-14 after the §10 #9 + #10 metric fixes; old buggy values: %SPARSE 75/77/79.5 (scheduled
cadence), attn ratio 0.731/0.852/0.882, force-dense 4.9/28.8/46.6%. MLP ratios + keep fracs unchanged.)

**Findings:**
- **Accuracy batch-invariant (~91%)** — consensus-MLP + per-row-attn + delta-cache holds quality.
- **FLOP saving collapses 15.4%→5.2%→2.1%** (~7× loss B=1→4). Headline robust (MLP-dominated).
- **BOTH drivers material — corrected.** MLP saving factors EXACTLY as `%SPARSE·(1−keep_frac)`, and
  both factors degrade: realized **%SPARSE FALLS 46.8→22.6%** (driver a, `force.any()` refresh — more
  whole steps forced dense) AND **MLP keep frac RISES 0.59→0.89** (driver b, `kr.max()` inflation).
  Log-share split ≈ **⅓ refresh / ⅔ keep-inflation**. The earlier "driver a swamped, kr.max dominant"
  claim was WRONG — it rested on the buggy scheduled-cadence %SPARSE (§10 #10) that couldn't see
  reactive refreshes. force.any() DOES flip the whole step dense same-step (`attention.py:152`
  `eff_cs=1 if force.any()`), so votes 12.4→47.9% map directly to the falling %SPARSE.
- **Throughput climbs anyway:** TPF 1.56→2.19→3.31 (~2.1× at B=4; avg_nfe 147.7→72.4) — batched
  forwards amortize, orthogonal to the sparsity FLOP benefit.

**Attention vs MLP:** attention erodes (realized 0.821→0.981) and *could* be fixed per-row (varlen),
but is <1% of FLOPs. MLP erodes severely (0.810→0.974), is ~80% of FLOPs, and **cannot** be fixed
per-row (shared gate/up/down weights force a consensus set; per-row would mean union→dense or per-row
GEMVs that kill the batched GEMM). So the fixable part doesn't matter and the part that matters isn't
fixable per-row.

**Conclusion / go-no-go: per-row varlen attention = NO-GO** for total FLOP. The delta cache keeps
accuracy flat but can't keep FLOP cheap once the consensus keep-fraction inflates.

**REACTIVE vs DEFERRED (2026-06-14, measured both, 6 GPUs in parallel) — the erosion is REACTIVE-ONLY.**
The whole erosion story above is REACTIVE mode. Re-ran the sweep in DEFERRED (default) — accuracy +
combined FLOP↓ side by side (acc 250 gsm8k, FLOP 32):
| mode | B | %dense | combined FLOP↓ | MLP keep | accuracy | TPF |
|---|---|---|---|---|---|---|
| reactive | 1/2/4 | 53/67/77 | 15.4/5.2/2.1% | 0.59/0.80/0.89 | 91.2/91.2/90.8 | 1.56/2.19/3.31 |
| **deferred** | 1/2/4 | 44/52/53 | **20.3/13.5/10.1%** | 0.55/0.65/0.73 | 91.2/91.6/90.8 | ~1.56/2.19/3.13 |
- **Accuracy batch-invariant in BOTH modes (~91%); TPF ~mode-independent (batch-amortization driven).**
- **Deferred erodes GENTLY (20.3→10.1%) vs reactive's collapse (15.4→2.1%); ~4.8× the saving at B=4, same
  acc.** Both drivers tamer in deferred (%dense plateaus 44→53 vs 53→77; keep 0.55→0.73 vs 0.59→0.89).
- **Why:** reactive forces dense SAME-step EVERY step per layer → batched `force.any()` fires constantly
  as B grows; deferred measures only on sparse steps + applies NEXT step → far less trigger-happy.
- **Takeaway: USE DEFERRED at batch>1** (it's already the default). The "batching kills the saving"
  caveat is reactive-specific. NO-GO on varlen still holds (attn <1% FLOPs, mode-independent).
- Reproduce via in-repo tools: `scripts/erosion_mode_compare.py <mode> <B> <fu> <bl>` (FLOP) +
  `evaluate.py … --batch-size N` (accuracy), or `scripts/batch_sweep.sh`. Drop `--reactive-drift`
  for deferred. (The original numbers came from a one-off tmp script — bad habit, superseded.)

**Study commits (all merged, in order):** `cd19982` (drift-vector stash), `203eb19`+`3b10e46`
(divergence/keep_num accumulators + fixes), `1568065` (run_config_batched + loader OOM fix),
`c9906d9` (test hygiene), `72babf0`+`2937845` (--erosion-analysis mode + refactor), `2eaf5ca`
(evaluate.py OOM fix), `9ae9653` (results docs), `effc983` (divergence one-step-lag comment fix).
Spec/plan: `8ab41dd`, `42222c1`, `f9e2165`. Final whole-impl review verdict = **SHIP** (reproduced
the headline numbers, accounting batch-invariant by construction).

---

## 9. MLP skew probe (docs/mlp_skew.md)
Nemotron SwiGLU MLP is FLAT: ~85% of neurons for 90% of output mass (72% for 80%) — flatter than
Qwen (69%/80%), far from ReLU (~26%). Naive neuron-drop would be lossy; the **delta-cache (freeze,
don't zero) is what makes pruning accuracy-neutral.** Layers roughly uniform; only last 2 notably
more prunable.

## 10. Bugs / fixes (so they're not reintroduced)
Prior sessions: 1. prefix-pruning bug (`e63cc6d`); 2. OOM missing `@torch.no_grad()` (`cc64f56`);
3. batched early-stop `.any()`→`.all()` (`c482cdb`); 4. stale `layer_cache_state` on dense refresh
(`789a025`); 5. MLP used fixed ratio not adaptive (`fe7b86f`). **This session:**
6. **Model-load OOM** — `.to(device).to(dtype)` loaded fp32 (~32 GB) → OOM on 23 GB A5000s. Fixed to
   `from_pretrained(..., torch_dtype=dtype).to(device)` in `loader.py` (`1568065`) AND `evaluate.py`
   (`2eaf5ca`). Both yield bf16 weights; numerically equivalent.
7. **`flop_analysis.py` ModuleNotFoundError** — running `python scripts/flop_analysis.py` puts
   `scripts/` (not repo root) on sys.path. Fix: `PYTHONPATH=<repo-root>`.
8. **env.sh broke HF loading** — `TRANSFORMERS_CACHE`=$HF_HOME (no /hub) mis-resolved; `HF_HUB_OFFLINE=1`
   made datasets≥4.8 raise before local fallback. Fix: removed both from env.sh.
9. **Divergence histogram one-step lag — NOW FIXED (2026-06-14).** `instrumented_forward` used to
   read `last_force_vec` BEFORE `real_forward` stashes it, so the force-vote hist + kr_spread were
   one denoise step lagged AND each block's final (highest-drift) step was never read → votes biased
   LOW. Fixed: the divergence read now happens AFTER `real_forward` (fresh, every drift step counted).
   Numbers regenerated; force-dense share rose 4.9/28.8/46.6% → 12.4/32.3/47.9% (n grew
   1844/1575/1133 → 2524/2111/1478). Conclusion unchanged (load-bearing keep metrics were always
   fresh). Also added `force_dense_share()` + `div_steps` to output so the vote denominator is
   explicit and never read as `1−%SPARSE`; regression test
   `test_force_dense_share_over_div_steps_not_pct_sparse`. (Earlier `effc983` only corrected the
   comment; this session actually fixes the instrumentation.)
10. **`%SPARSE` measured the SCHEDULE, not reality — FIXED (2026-06-14), overturned a conclusion.**
   The attention instrumentation counted sparse/filter steps off the loop-scheduled `ctx.cache_state`
   (layer 0 only). In reactive mode drift forces dense via the per-layer `eff_cs`
   (`layer_cache_state[L]`, `attention.py:152`), which never touches `ctx.cache_state` — so the old
   `%SPARSE` reported the fixed `fixed_update` cadence (75/77/79.5, ~batch-invariant) and was BLIND to
   every reactive refresh. The attention FLOP ratio was charged off the same scheduled state (so old
   attn ratio 0.731/0.852/0.882 mis-charged forced-dense steps as sparse). **Fix:** `instrumented_forward`
   now resolves the realized `eff_cs` post-forward (mirroring the MLP path) and counts every layer's
   call → realized %SPARSE 46.8/32.7/22.6%, attn ratio 0.821/0.953/0.981. This OVERTURNED the earlier
   "driver a (refresh) swamped, kr.max dominant" finding: with the real %SPARSE both drivers are
   material (≈⅓ refresh / ⅔ keep-inflation). Total reduction barely moved (15.5/5.3/2.2→15.4/5.2/2.1%;
   MLP-dominated, MLP path always used eff_cs). MLP keep fracs + ratios unchanged. 65 CPU tests green.

---

## 11. Decisions & NOT-TODOs (decided-against — do NOT redo)
- **Per-row varlen attention: NO-GO** (§8). Attention is <1% of model FLOPs; recovering it via a
  varlen kernel is not worth the engineering. The FLOP that matters (MLP) can't be fixed this way.
- **Do NOT push the branch** (origin = NVlabs upstream) without explicit user OK. It's local.
- **Do NOT edit `~/.bashrc` / system / login files**, and do NOT `rm` home contents to free space.
  Redirect caches/models/envs project-wide via `/eic/data/n41/env.sh` ONLY (user maintains it). See
  [[env-redirect-preference]].
- **MLP per-seq union selection: rejected** — it's NOT what the code does (it's consensus), and a
  union would grow toward dense anyway. Don't "fix" the MLP to per-seq selection.
- **Don't claim wall-clock speedup** — there is none without a fused kernel; the win is FLOP/throughput.
- **Permissions:** only prompt for catastrophic/shared-process actions; subagents run
  bypassPermissions. See [[permission-preferences]].

## 12. Open follow-ups / ideas (NONE in progress; pick if continuing)
1. **`kr.max()` → `kr.mean()` / percentile sweep** (≈1-line knob in attention.py reactive + deferred
   batched branches). Attacks driver b (the larger, ~⅔); keeps fewer columns/neurons at B>1,
   under-serving high-drift rows but **bounded by the delta cache** for the MLP. Measure accuracy vs
   FLOP across B=1/2/4. *Recommended next step.*
2. **Quorum refresh** — `force` only if ≥k rows drift, instead of `force.any()`. Attacks driver a,
   which is **~⅓ of the erosion — material, NOT secondary** (corrected; the `force.any()` "any one row
   → whole batch dense" is the over-refresh tax). Comparably worthwhile to #1; pairs with it.
3. **Sequence bucketing** — batch similar-drift sequences so per-batch divergence (and `kr.max()`
   inflation) stays low. Moderate plumbing; attacks the root cause.
4. **Fused sparse-MLP CUDA kernel** — the only path to actual wall-clock speedup from the ~21% FLOP
   cut (Sparse-dLLM ships one). Big lift.
5. **Broader benchmarks** — all results are gsm8k-only; math-500 / others not run.
6. Otherwise: treat the delta-cache FLOP saving as a **batch≈1 feature** and take batched throughput
   (TPF) as the separate B>1 win.

## 13. Cross-reference index
**Entry point:** `SPARSE_PORT.md` (root START-HERE). **Setup:** `docs/SETUP.md` + `requirements.txt`.
**Technical refs (NEW this session):** `docs/SPARSE_PORT_IMPLEMENTATION.md` (technique+metrics+repo map),
`docs/METRICS_METHODOLOGY.md` (how metrics gathered), `docs/block_size_and_refresh_study.md`
(bl=8/bl=32 comprehensive tables). **Scripts:** `scripts/{flop_analysis,erosion_mode_compare,step_decomposition}.py`.
**Earlier docs (in `docs/`):** `batch_scaling_erosion.md` (study writeup), `batch_scaling_erosion_flop.md`
(raw FLOP table), `mlp_results.md`, `flop_analysis{,_mlp,_adaptive}.md`, `mlp_skew.md`, `drift_design.md`,
`superpowers/specs/2026-06-13-batch-scaling-erosion-design.md`,
`superpowers/plans/{2026-06-11-sparse-attention-port.md, 2026-06-12-mlp-delta-sparsity.md, 2026-06-13-batch-scaling-erosion.md}`.
**Memory (`/nethome/n41/.claude/projects/-research-data-transfer-data-n41-Nemotron-Labs-Diffusion/memory/`):**
`MEMORY.md` (index) → `eval-env-location.md`, `eval-results-gsm8k-200.md`, `sparse-dllm-port-project.md`,
`mlp-delta-sparsity.md`, `batch-scaling-erosion.md`, `permission-preferences.md`,
`env-redirect-preference.md`. **Reference:** `/research/data/transfer/data/n41/Sparse-dLLM`
(`batch-scalling-column`, `sparse_modeling.py`).

## 14. Status of background work
Nothing running (all GPUs idle). Branch **pushed to `fork`** — rollover + bl=8/bl=32 study tables at
`24c84d1`, this status fix in the follow-up commit; **nothing uncommitted/pending** (§A.7). 65 CPU tests + 1 gpu green.
Default is `reactive_drift=False` (deferred); reactive behind the flag; revert tag `drift-deferred-v1`. Home fs
full (redirect via env.sh mandatory). No open implementation task; §12 #1 is the recommended optional
next step.

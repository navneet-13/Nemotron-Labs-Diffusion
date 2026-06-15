# Sparse-dLLM Port — Implementation & Metrics Guide

**What this is.** A self-contained engineering handoff for the column-sparsity + MLP delta-cache
port onto **Nemotron-Labs-Diffusion-8B** (a block-diffusion LM). It covers the technique, the exact
code, every metric and how it is computed, the measured results, and how to reproduce them. Read this
to pick the project up cold. For session-level state/decisions see `docs/SESSION_ROLLOVER.md`.

Branch: `worktree-sparse-attn-port` (local only; `origin` = NVlabs upstream — **do not push** without
explicit OK). Last updated 2026-06-15.

---

## 0. TL;DR

- We prune two things during diffusion decode: (1) **attention** re-attends only a kept subset of the
  committed KV prefix (column sparsity), and (2) the **MLP** recomputes only a kept subset of neurons
  via a Chipmunk-style **delta cache** (freeze dropped neurons, don't zero them). `keep=1.0` is
  bit-identical to dense.
- Accuracy is **batch-invariant (~91% gsm8k)** in both drift modes. FLOP saving is **MLP-dominated**.
- **Use deferred drift at batch>1.** Deferred keeps a ~10% total-model FLOP cut at B=4; reactive
  collapses to ~2% (reactive over-refreshes under batched `force.any()`). Same accuracy, same throughput.
- **No wall-clock speedup** as implemented (gather + sliced GEMM ≠ dense cuBLAS); the win is FLOP/throughput.
- Per-row varlen attention = **NO-GO** (attention is <1% of model FLOPs; the MLP — 80% — can't be fixed
  per-row because gate/up/down weights are shared).

---

## 1. Quick start

> **Fresh checkout?** See `docs/SETUP.md` for full environment setup (Python 3.11, CUDA-matched
> torch, `requirements.txt`, model access). The commands below assume that env is ready.

```bash
source /eic/data/n41/env.sh                       # MANDATORY on the dev box: home fs full; redirects caches/models to /eic (machine-specific — see SETUP.md §7)
PY=/eic/data/n41/conda-envs/agentic-bench/bin/python   # the live env (Py3.11, torch cu124, datasets 4.8.5)
cd /research/data/transfer/data/n41/Nemotron-Labs-Diffusion/.claude/worktrees/sparse-attn-port

# CPU unit tests (65 pass, 1 gpu deselected):
CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/ -m "not gpu" -q

# Accuracy + throughput (deferred is the default; add --reactive-drift for reactive):
CUDA_VISIBLE_DEVICES=0 $PY evaluate.py --tasks gsm8k --limit 250 --sparse --keep-ratio -1 \
  --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse --block-length 8 --threshold 0.9 \
  --sparse-batch --batch-size 4

# FLOP / structural analysis (NOTE the PYTHONPATH — flop_analysis.py lives in scripts/):
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 $PY scripts/flop_analysis.py --erosion-analysis \
  --erosion-batches 1,2,4 --limit 32 --block-length 8 --threshold 0.9
```

**Gotchas (all load-bearing):**
- `git commit --no-verify` ALWAYS (a verify hook hangs).
- Model load MUST be `from_pretrained(..., torch_dtype=dtype).to(device)` (native bf16). The
  `.to(device).to(dtype)` pattern loads fp32 (~32 GB) and OOMs on the 23 GB A5000s.
- `env.sh`: do NOT set `TRANSFORMERS_CACHE` or `HF_HUB_OFFLINE=1` (both break HF loading on this stack).
- Hardware: 8× RTX A5000 (23 GB). 8B bf16 ≈ 16 GB → one GPU per run; different configs/batches run
  fully in parallel across GPUs (each loads its own model copy).

---

## 2. Repository map — what each file does

### `sparse_port/` (the implementation package)
| file | responsibility |
|---|---|
| `config.py` | `SparseConfig` dataclass. Fields: `enabled, keep_ratio(-1=adaptive), per_head, pool_kernel_size, fixed_update, dynamic, tau, dynamic_scheme, base_ratio, batched, mlp_sparse, mlp_keep_ratio, reactive_drift`. `.adaptive` = `keep_ratio==-1 or dynamic`. |
| `context.py` | `SparseContext` — the shared per-run state attached to every patched module. Holds `cache_state` (scheduled scalar), `layer_cache_state[L]` (realized per-layer), `sparse_cache`, `dynamic_ref[L]`, `last_keep_ratio[L]`, `force_dense`, `last_kr_vec[L]`/`last_force_vec[L]` (per-row drift vectors, instrumentation), MLP delta-cache buffers (`mlp_idx[L]`, `mlp_stale_act[L]`, `mlp_out_cache[L]`). Methods: `reset_block()`, `compact(mask)`. |
| `attention.py` | `sparse_attention_forward` + helpers (`_project_qkv`, `_read_prefix`, `_drift_metric`, `_reactive_drift_step`, FILTER/SPARSE bodies). The heart of column sparsity. |
| `mlp.py` | `mlp_neuron_importance` (`|h|·‖down_col‖`, batch-consensus via `.mean(0,1)`), `mlp_topk_indices`, `sparse_mlp_forward` (the delta cache). |
| `selection.py` | KV column selection: `sparse_topk_filtering` (batch-consensus `.mean(0)`) and `sparse_topk_filtering_batched` (per-sequence, rectangular `[B,Hkv,keep_num]`). |
| `adaptive.py` | drift → keep ratio. `cosine_drift`/`adaptive_keep_ratio` (scalar) + `cosine_drift_batched`/`adaptive_keep_ratio_batched` (per-row `[B]`). |
| `cache.py` | `SparseKVCache` (per-layer replace-not-append KV) + `compact_rows` + `.compact()`. |
| `patch.py` | `apply_sparse_patch` / `remove_sparse_patch` — monkeypatch attention + MLP forwards, attach the shared `SparseContext`. |
| `generate.py` | `sparse_generate(...)` — the block-diffusion decode driver; owns the denoise loop and the FILTER **schedule** (`_is_filter_step`, `force_next_filter`). |
| `loader.py` | `load_model` (native bf16, the OOM-safe path), `tiny_model` (fp32 CPU, tests). |

### Scripts & harness
| file | what it does |
|---|---|
| `evaluate.py` (repo root) | Accuracy + throughput harness. Sparse flags: `--sparse --keep-ratio --tau --dynamic --base-ratio --per-head --pool-kernel-size --fixed-update --mlp-sparse --mlp-keep-ratio --reactive-drift --sparse-batch --batch-size`. Reports acc / avg_tok / avg_nfe / TPF. |
| `scripts/flop_analysis.py` | All FLOP/structural analysis. `per_layer_flops` (dense FLOP model), `Accum` (instrumentation accumulator), `install_instrumentation` (wraps attention+MLP forwards), `run_config`/`run_config_batched`, and analysis modes: `--mlp-analysis`, `--adaptive-mlp-analysis`, `--erosion-analysis`. **Needs `PYTHONPATH=<repo root>`.** |
| `scripts/erosion_mode_compare.py` | One (mode, B) FLOP+ratio measurement. `argv: <reactive|deferred> <B>`. Used for the reactive-vs-deferred table. |
| `scripts/step_decomposition.py` | One (mode, B) step-count measurement (denoise forwards split into FILTER/SPARSE per problem). `argv: <reactive|deferred|dense> <B>`. |

### Tests (`tests/`)
`test_selection, test_adaptive, test_cache, test_attention_parity, test_generate, test_batched_selection,
test_batched_drift, test_compaction, test_eval_flags, test_mlp, test_reactive_drift, test_batched_eval,
test_flop_erosion`. **65 CPU pass + 1 gpu** (`test_run_config_batched_populates_divergence`).
`test_attention_parity` is the load-bearing guarantee: `keep=1.0` ⇒ bit-identical to dense.

### Docs (`docs/`)
This file (implementation+metrics) · `SESSION_ROLLOVER.md` (session state/decisions) ·
`batch_scaling_erosion.md` (+ `_flop.md`, raw table) · `mlp_skew.md` · `mlp_results.md` ·
`drift_design.md` · `superpowers/specs/` + `superpowers/plans/`.

**Reference implementation (the original):** `/research/data/transfer/data/n41/Sparse-dLLM`
(branch `batch-scalling-column`, `sparse_modeling.py`).

---

## 3. The technique — implementation

### 3.1 Decode skeleton (block diffusion)
`sparse_generate` decodes in blocks of `block_length=8`. For each block it runs repeated **denoise
forwards** (the model re-predicts the masked tokens) until all masked tokens in the block cross the
commit `threshold`. The committed tokens of *earlier* blocks form a growing **KV prefix** that every
denoise forward re-attends. Column sparsity prunes that prefix; the MLP delta-cache prunes neurons.

### 3.2 The `cache_state` machine
Per denoise forward, each layer is in one of three states:
- **0 = dense passthrough** — `_orig_forward`, bit-identical (prefill / post-block causal refresh).
- **1 = FILTER** — full dense attention over the *entire* KV prefix, **and** (re)build the pruned
  sparse prefix (select top-`keep_num` columns). The MLP runs full + recaches. Cost = full.
- **2 = SPARSE** — attend only to the pruned prefix; MLP recomputes only kept neurons. Cost = reduced.

**Scheduled vs realized state (important).** The generate loop sets a single scalar `ctx.cache_state`
from the FILTER schedule (`_is_filter_step`: every `fixed_update=8` steps + first step of a block). The
**realized** state that actually ran is `ctx.layer_cache_state[L]` (per layer). In **deferred** mode the
two agree (drift is folded into the schedule, see 3.5); in **reactive** mode drift forces dense via
`layer_cache_state` and `ctx.cache_state` stays the bare schedule. **Always read the realized state**
(`layer_cache_state`), never the schedule, when measuring — see §4.2 (this was a real bug).

### 3.3 Attention column sparsity (`attention.py`)
- **FILTER (state 1):** score the current block's queries against every prefix key, keep the top
  `keep_num` columns per GQA kv-head (`sparse_topk_filtering[_batched]`), store them in `SparseKVCache`.
  Output is the full dense attention (so FILTER is exact).
- **SPARSE (state 2):** attend the current block to `cat(sparse_prefix, current_block_kv)` with
  `mask=None` (bidirectional). Cost ∝ `keep_num + block` instead of `full_prefix + block`.
- **Batched:** `sparse_topk_filtering_batched` selects per-sequence columns into a *rectangular*
  `[B, Hkv, keep_num, D]` tensor — different key *sets* per row, but a single shared `keep_num`.

### 3.4 MLP delta-cache (Chipmunk-style, `mlp.py`)
SwiGLU `h = silu(gate(x))·up(x) ∈ R^14336`.
- **FILTER:** full `out = down(h)`; pick top-`k` neurons by importance `|h|·‖down_col‖`; cache
  `idx`, `stale_act = h[...,idx]`, and `out_full`.
- **SPARSE:** recompute only kept neurons → `out = out_cached + down_idx(act_sparse − stale_act)`.
  Dropped neurons keep their **frozen** filter-time contribution (error = their drift since refresh).
  This freeze-not-zero is why pruning stays accuracy-neutral even though the MLP is "flat"
  (~85% of neurons carry 90% of output mass — see `mlp_skew.md`).
- **Batched:** `mlp_neuron_importance.mean(0,1)` ⇒ ONE batch-shared **consensus** neuron set (NOT a
  union). Per-row `out_cache`/`stale_act` still freeze independently. MLP FLOP is flat-by-construction
  in batch (it never grows the kept set toward a union).

### 3.5 Adaptive keep ratio & drift (`adaptive.py`)
Per (layer) reference `dynamic_ref[L]` captured at the last dense step. Each step:
```
sim      = cosine_drift(ref, current)                 # 1.0 = no drift
progress = (sim - tau) / (1 - tau + 1e-9)
kr       = clamp(base_ratio * (1.5 - progress), 0.1, 1.0)   # keep ratio for THIS step's selection
force    = sim < tau                                   # vote to refresh (go dense)
```
Low drift (sim→1) → small `kr` (very sparse). High drift (sim→tau) → `kr`→1 and eventually `force`.
Batched variants return per-row `kr[B]`, `force[B]`.

### 3.6 Reactive vs deferred drift (the two modes)
| | **deferred** (`reactive_drift=False`, default) | **reactive** (`reactive_drift=True`) |
|---|---|---|
| drift measured | bottom of SPARSE branch, after the attend | top of **every** step (`_reactive_drift_step`) |
| decision channel | shared `ctx.force_dense |= force.any()` → loop promotes the **next** step to FILTER | per-layer `eff_cs = 1 if (force.any() or scheduled) else 2`, **this** step |
| timing | 1-step lag | same-step |
| layer granularity | global (one flag ORed across all layers) | per-layer (layers diverge) |
| measured on | sparse steps only | every step |

This difference is the whole reactive-vs-deferred FLOP story (§5.2).

### 3.7 Batched collapse — `kr.max()` and `force.any()`
The sparse cache is a rectangular tensor with one `keep_num`, and there is one shared refresh decision,
so per-row drift is collapsed:
- **`kr.max()`** → `keep_num = round(prefix · kr.max())` ("keep the most any row asks for, so no row is
  under-served"). One high-drift row inflates `keep_num` for the whole batch (keep-inflation).
- **`force.any()`** → any row drifting below τ forces a refresh. In reactive this is same-step and
  evaluated every step, so it fires ever more as batch grows.

---

## 4. The metrics — exactly how they are computed

All instrumentation lives in `scripts/flop_analysis.py`. `install_instrumentation()` wraps the
attention and MLP forwards; each call records into an `Accum`. **All accounting reads the realized
per-layer state** (`layer_cache_state`), counted **per call over all layers**.

### 4.1 The FLOP-saving formula
```python
attn_ratio = q_kv_sparse / q_kv_dense        # realized attention kv-work / dense-equivalent
mlp_ratio  = mlp_realized / mlp_dense         # realized MLP neuron-work / dense-equivalent
comp = per_layer_flops(avg_prefix + block_length)
saving% = 100 * ( comp["attn_kv"]*(1-attn_ratio) + comp["mlp"]*(1-mlp_ratio) ) / comp["total"]
```
- **Realized ratios** average over every denoise call, mixing FILTER (cost 1.0) and SPARSE (cost
  reduced). They fold in both the step mix and the keep fraction: `mlp_ratio = %dense + %sparse·keep_frac`.
- **`per_layer_flops`** (2× MAC) gives one layer's dense FLOPs: `mlp` (gate+up+down, ≈80%),
  `qkv_proj`+`out_proj` (≈19%, **never reduced**), `attn_kv` (QKᵀ+A·V, ≈1%, the only attention part
  column-sparsity touches). `total` = sum of all.
- Only `attn_kv` and `mlp` appear in the numerator; the ~19% projections sit in `total` and **dilute**
  the saving. That's why combined (e.g. 15.4%) < MLP-only reduction (19.0%).
- **This is a per-forward saving** — it assumes the same step count as dense. It is matmul-only
  (no softmax/norms/kernel/memory), i.e. compute, not wall-clock.

Worked example (reactive B=1, `attn_ratio=0.821`, `mlp_ratio=0.810`, kv≈300):
`(4.9M·0.179 + 352.3M·0.190) / 441.1M = 67.8M / 441.1M = 15.4%`.

### 4.2 `%SPARSE` / `%dense` (realized)
**Definition:** fraction of denoise attention calls that actually ran the sparse path (`eff_cs==2`),
over all layers. `%dense = 100 − %SPARSE`. Computed from `layer_cache_state` (realized), **not**
`ctx.cache_state` (schedule). *Reading the schedule was a bug that reported the fixed cadence
(75/77/79.5, batch-invariant) and was blind to reactive refreshes — see §6.*

### 4.3 Two-driver decomposition
The MLP saving factors exactly as:
```
1 - mlp_ratio = %sparse · (1 - keep_frac)
```
- **Driver A — refresh** (`force.any()`): `%sparse` falls → fewer cheap steps.
- **Driver B — keep-inflation** (`kr.max()`): `keep_frac` rises → surviving sparse steps keep more.
Decompose the collapse across batches multiplicatively to weight them (reactive: ≈⅓ refresh, ⅔ keep-inflation).

### 4.4 Divergence diagnostics (corroborating, not load-bearing)
- `force_dense_share` = fraction of **drift-measured** steps (`div_steps`) with ≥1 row voting dense.
  Denominator is `div_steps`, a DIFFERENT population from `%SPARSE` (all denoise calls) — it explains
  *why* `%SPARSE` falls but is **not** `1 − %SPARSE`.
- `kr_spread` = mean(`kr.max − kr.mean`) — the per-step over-serve gap from `kr.max()`.
- These are read **post-forward** (fresh); reading pre-forward lagged them a step and dropped each
  block's highest-drift step (a fixed bug, §6).

### 4.5 Step decomposition
`scripts/step_decomposition.py` reports, per problem: denoise forwards split into FILTER (dense) vs
SPARSE, plus `keep_frac`. Normalize to **per-100-steps** for robustness (absolute NFE is sample-noisy
at 32 problems and also drops with batch from forward-amortization, which is orthogonal to sparsity).

### 4.6 Caveats (carry these into any claim)
1. Matmul-only FLOP; compute, not wall-clock. No fused kernel → the sparse path is ~1.9× *slower* than
   dense despite fewer FLOPs (gather + sliced GEMM ≠ dense cuBLAS).
2. The combined saving is **per-forward**, not total-vs-dense. (Sparse separately runs slightly fewer
   forwards than dense — a logit-perturbation side effect, small and noisy; kept out of headline.)
3. Structural metrics (%dense, keep_frac, ratios) stabilize fast at 32 problems; absolute NFE does not
   (use the 250-problem accuracy runs for NFE).
4. gsm8k only; single operating point τ=0.9 / base_ratio=0.5 (not swept).

---

## 5. Results (measured)

### 5.1 batch=1 port (gsm8k, block 8, threshold 0.9, 250 problems, bf16)
| config | accuracy | total-model FLOP↓ | notes |
|---|---|---|---|
| dense | 91.6% | — | baseline |
| adaptive attention + delta-cache MLP (deferred) | 91.2% | ~20% | the headline batch-1 result |
| same, reactive | 91.2% | ~15% | reactive refreshes more even at B=1 |

No wall-clock win: dense TPS ≈ 44.7, sparse ≈ 23.9 (~1.9× slower) — needs a fused sparse-MLP kernel.

### 5.2 Reactive vs deferred batch-scaling (the key result)
Config: adaptive τ=0.9 base0.5 + delta-cache MLP, batched. FLOP/structural on 32 gsm8k; accuracy 250.

| mode | B | %dense | attn↓ | MLP↓ | **combined↓** | mlp_keep | **accuracy** | TPF |
|---|---|---|---|---|---|---|---|---|
| reactive | 1 | 53.2 | 17.9% | 19.0% | **15.4%** | 0.593 | 91.2% | 1.56 |
| reactive | 2 | 67.3 | 4.7% | 6.4% | **5.2%** | 0.804 | 91.2% | 2.19 |
| reactive | 4 | 77.4 | 1.9% | 2.6% | **2.1%** | 0.886 | 90.8% | 3.31 |
| **deferred** | 1 | 44.4 | 24.0% | 25.0% | **20.3%** | 0.550 | 91.2% | ~1.56 |
| **deferred** | 2 | 51.8 | 15.1% | 16.7% | **13.5%** | 0.653 | 91.6% | 2.19 |
| **deferred** | 4 | 53.4 | 11.9% | 12.5% | **10.1%** | 0.732 | 90.8% | 3.13 |

- **Accuracy batch-invariant in both modes (~91%); TPF mode-independent** (set by batch amortization).
- **FLOP diverges:** deferred erodes gently (20.3→10.1%), reactive collapses (15.4→2.1%). At B=4
  deferred saves ~4.8× more, at equal accuracy. **Use deferred at batch>1.**
- **Why:** reactive forces dense same-step every step → batched `force.any()` fires constantly as B
  grows; deferred's lagged, sparse-step-only gating is far less trigger-happy.

### 5.3 Step decomposition (per 100 denoise steps; robust)
| mode | B | sparse steps / 100 | keep_frac | dense-equiv / 100 | saving |
|---|---|---|---|---|---|
| dense | — | 0 | — | 100.0 | 0% |
| reactive | 1/2/4 | 47 / 33 / 23 | 0.59 / 0.80 / 0.89 | 84.6 / 94.8 / 97.9 | 15.4 / 5.2 / 2.1% |
| deferred | 1/2/4 | 56 / 48 / 47 | 0.55 / 0.65 / 0.73 | 79.7 / 86.5 / 89.9 | 20.3 / 13.5 / 10.1% |

Absolute denoise forwards/problem (32 problems, sample-noisy; falls with batch from amortization):
dense 119.9/89.5/61.8 · reactive 105.2/85.5/58.1 · deferred 106.2/70.9/54.8.

---

## 6. Bugs fixed (so they are not reintroduced)
Earlier: prefix-pruning bug; missing `@torch.no_grad()` OOM; batched early-stop `.any()`→`.all()`;
stale `layer_cache_state` on dense refresh; MLP using fixed ratio not adaptive; two model-load OOMs
(native-bf16 fix in `loader.py` + `evaluate.py`); `flop_analysis.py` needs `PYTHONPATH`; `env.sh`
must not set `TRANSFORMERS_CACHE`/`HF_HUB_OFFLINE`.

**Metric bugs fixed this session (both changed/strengthened conclusions):**
1. **Divergence one-step lag** — divergence read pre-forward, so `force_vote_hist`/`kr_spread` lagged a
   step and dropped each block's highest-drift step (votes biased low). Now read post-forward.
2. **`%SPARSE` measured the schedule, not reality** — counted off `ctx.cache_state` (cadence) instead of
   realized `eff_cs`. Old `%SPARSE` was batch-invariant and blind to reactive refreshes; the corrected
   realized `%SPARSE` (46.8→22.6%) overturned the earlier "refresh is swamped" claim → both drivers
   material (≈⅓ refresh / ⅔ keep-inflation). Headline FLOP unchanged (MLP path always used `eff_cs`).

---

## 7. Decisions / NOT-TODOs (decided against — don't redo)
- **Per-row varlen attention: NO-GO.** Attention is <1% of model FLOPs; the MLP (80%) can't be fixed
  per-row (shared gate/up/down → consensus set). Fixable part doesn't matter; part that matters isn't fixable.
- **Don't flatten `cache_state` to a shared scalar in reactive** — the per-layer realized state is the
  point (it keeps layers sparse independently). The clean unification, if desired, is to make
  `cache_state` itself per-layer (init to schedule, reactive overwrites its slot) — behavior-preserving.
- **Don't claim wall-clock speedup** — none without a fused kernel.
- **Don't push the branch**; don't edit `~/.bashrc`/system files; redirect via `/eic/data/n41/env.sh` only.

## 8. Open follow-ups
1. **Why is deferred ~2× more sparse-step-robust at B=4?** Quantified (sparse steps 47 vs 23/100), but
   the precise refresh-frequency mechanism deserves a derivation. Highest-value next analysis.
2. **`kr.max()` → `kr.mean()`/percentile** (attacks keep-inflation, driver b). Less urgent now that
   deferred already sidesteps most erosion.
3. **Quorum refresh** (`force` only if ≥k rows drift) — attacks refresh (driver a, ~⅓, material).
4. **Fused sparse-MLP CUDA kernel** — the only path to real wall-clock speedup from the FLOP cut.
5. **Sweep τ / base_ratio**; broaden beyond gsm8k.
6. Promote a `--erosion-mode reactive|deferred` flag into `flop_analysis.py` (currently the comparison
   uses `scripts/erosion_mode_compare.py`).

## 9. Reproduce every number
```bash
source /eic/data/n41/env.sh; PY=/eic/data/n41/conda-envs/agentic-bench/bin/python; cd <worktree>
# reactive-vs-deferred FLOP+ratios (one cell): mode in {reactive,deferred}, B in {1,2,4}
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 $PY scripts/erosion_mode_compare.py deferred 4
# step decomposition (one cell): mode in {reactive,deferred,dense}
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 $PY scripts/step_decomposition.py deferred 4
# accuracy+TPF (250 gsm8k): drop --reactive-drift for deferred; set --batch-size
CUDA_VISIBLE_DEVICES=0 $PY evaluate.py --tasks gsm8k --limit 250 --sparse --keep-ratio -1 \
  --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse --block-length 8 --threshold 0.9 \
  --sparse-batch --batch-size 4
```
Fan independent (mode, B) cells across GPUs (`CUDA_VISIBLE_DEVICES=0..7`) — they're fully independent.

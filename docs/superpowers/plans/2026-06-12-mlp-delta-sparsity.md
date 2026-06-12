# MLP Delta-Cache Column-Sparsity (Nemotron) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Add Chipmunk-style delta-cache MLP column-sparsity to the existing Nemotron sparse port. Attention keeps its adaptive-ratio prefix pruning; the MLP prunes SwiGLU intermediate neurons at a fixed `mlp_keep_ratio`, sharing attention's drift-driven dense-refresh schedule, with a delta cache so dropped neurons are FROZEN (not zeroed) — only their drift since the last refresh is lost.

**Architecture:** Reuse the existing `sparse_port/` infra (SparseContext, cache_state 0/1/2, drift-triggered FILTER refresh, patch mechanism, sparse_generate). Patch the loaded `Ministral3MLP.forward` the same way attention was patched. Add MLP caches to SparseContext. The MLP follows the SAME `ctx.cache_state` attention sets each step (FILTER=1 → dense + recache; SPARSE=2 → delta).

**Reference (mirror faithfully):** Sparse-dLLM `Fast_dLLM_QwenMLP` at `/research/data/transfer/data/n41/Sparse-dLLM/sparse_modeling.py` L250-507 (`_topk_indices` L279, `sparse_static_forward` L307). The delta math:
- FILTER (cs=1): `out_full = down(silu(gate(x))*up(x))`; `idx = topk(|act|·‖down_col‖, k=keep*I)`; cache `idx`, `stale_act = act[...,idx]`, `out_cached = out_full`. Return `out_full`.
- SPARSE (cs=2): `act_sparse = silu(x@gate.W[idx].T) * (x@up.W[idx].T)`; `delta = (act_sparse - stale_act) @ down.W[:,idx].T`; return `out_cached + delta`.
- Identity: `out = down_dropped(stale) + down_kept(fresh)` — dropped neurons frozen at filter-time value; kept neurons fresh. At keep=1.0 this is EXACTLY dense.

**Model:** Ministral3MLP submodules `gate_proj`,`up_proj`,`down_proj` (each Linear, no bias), `act_fn`; hidden=4096, intermediate=14336, 34 layers. MLP input each denoise step is the current block `[B, block_len, H]` (constant block_len within/across blocks), so cached `out`/`stale_act` shapes align across steps in a block. `reset_block()` must clear MLP caches.

**Env:** worktree `/research/data/transfer/data/n41/Nemotron-Labs-Diffusion/.claude/worktrees/sparse-attn-port`; `source /eic/data/n41/nemotron-diff/env.sh` then `"$ENV_PREFIX/bin/python"`; commit `--no-verify`; GPU 5/6/7 free; CPU tests `CUDA_VISIBLE_DEVICES=""`.

---

## File Structure
- Modify `sparse_port/config.py` — add `mlp_sparse: bool=False`, `mlp_keep_ratio: float=0.5`, `mlp_use_delta: bool=True`.
- Create `sparse_port/mlp.py` — pure functions `mlp_neuron_importance(act, down_norms)`, `mlp_topk_indices(act, down_norms, keep_ratio)`, and `sparse_mlp_forward(self, x)` bound onto the MLP class.
- Modify `sparse_port/context.py` — add per-layer `mlp_idx`, `mlp_stale_act`, `mlp_out_cache` lists; clear in `reset_block()`; compact in `compact()` (per-row).
- Modify `sparse_port/patch.py` — also patch MLP modules when `cfg.mlp_sparse`.
- Modify `evaluate.py` — add `--mlp-sparse`, `--mlp-keep-ratio`, flags into SparseConfig.
- Tests: `tests/test_mlp.py` (pure + parity).

---

## Task M1: MLP config + pure importance/selection/delta functions

**Files:** modify `sparse_port/config.py`; create `sparse_port/mlp.py` (pure parts); `tests/test_mlp.py`.

- [ ] **Step 1: extend SparseConfig** — add fields `mlp_sparse: bool = False`, `mlp_keep_ratio: float = 0.5`, `mlp_use_delta: bool = True` (with docstrings). Do not touch existing fields.

- [ ] **Step 2: write failing tests `tests/test_mlp.py`** (pure functions):

```python
import torch
from sparse_port.mlp import mlp_neuron_importance, mlp_topk_indices


def test_importance_weights_by_down_norm():
    # act [B,T,I]; neuron 2 has small act but huge down-norm -> should rank high
    act = torch.tensor([[[1.0, 1.0, 0.1, 1.0]]])           # [1,1,4]
    down_norms = torch.tensor([1.0, 1.0, 100.0, 1.0])
    imp = mlp_neuron_importance(act, down_norms)            # [I]
    assert imp.shape == (4,)
    assert int(imp.argmax()) == 2


def test_topk_indices_count_and_sorted():
    act = torch.randn(2, 8, 16).abs()
    down_norms = torch.ones(16)
    idx = mlp_topk_indices(act, down_norms, keep_ratio=0.5)
    assert idx.shape == (8,) and torch.equal(idx, idx.sort().values)


def test_topk_keep_all():
    act = torch.randn(1, 4, 10).abs(); dn = torch.ones(10)
    idx = mlp_topk_indices(act, dn, keep_ratio=1.0)
    assert idx.numel() == 10
```

- [ ] **Step 3: run, verify fail.** `CUDA_VISIBLE_DEVICES="" "$ENV_PREFIX/bin/python" -m pytest tests/test_mlp.py -v` → ImportError.

- [ ] **Step 4: implement the pure functions in `sparse_port/mlp.py`:**

```python
"""Delta-cache MLP column-sparsity: pure selection + the bound sparse_mlp_forward."""
import torch
import torch.nn.functional as F


def mlp_neuron_importance(act, down_norms):
    """Per-neuron importance = mean over (batch,tokens) of |act| * down-proj column norm.
    act: [B,T,I]; down_norms: [I]; returns [I]."""
    change = act.abs()
    importance = (change * down_norms.view(1, 1, -1)).mean(dim=(0, 1))   # [I]
    return importance


def mlp_topk_indices(act, down_norms, keep_ratio):
    I = act.shape[-1]
    kr = max(0.01, min(1.0, float(keep_ratio if keep_ratio > 0 else 0.5)))
    k = max(1, int(I * kr))
    imp = mlp_neuron_importance(act, down_norms)
    idx = torch.topk(imp, k=k, dim=-1).indices
    return idx.sort().values
```

- [ ] **Step 5: run, verify pass** (3 tests).

- [ ] **Step 6: commit** `git commit --no-verify -m "feat(mlp): SparseConfig mlp fields + pure neuron importance/topk"`.

---

## Task M2: sparse_mlp_forward (delta cache) + patch MLP + EXACT parity at keep=1.0

**Files:** finish `sparse_port/mlp.py` (`sparse_mlp_forward`); modify `sparse_port/context.py`, `sparse_port/patch.py`; add tests to `tests/test_mlp.py`.

READ the official `Ministral3MLP` in `/eic/data/n41/nemotron-diff/hf_cache/hub/models--nvidia--Nemotron-Labs-Diffusion-8B/snapshots/16c67f0560b912e93e0cabb6e0c4f5c3086d95fc/modeling_ministral.py` to confirm submodule names (`gate_proj`/`up_proj`/`down_proj`/`act_fn`) and the exact baseline `down_proj(act_fn(gate_proj(x))*up_proj(x))`.

- [ ] **Step 1: extend SparseContext** (`context.py`): in `__init__` add `self.mlp_idx=[None]*num_layers`, `self.mlp_stale_act=[None]*num_layers`, `self.mlp_out_cache=[None]*num_layers`. In `reset_block()` reset all three to `[None]*N`. In `compact(keep_mask)` compact each non-None entry's row dim via `compact_rows`.

- [ ] **Step 2: write failing parity tests `tests/test_mlp.py`:**

```python
def test_mlp_delta_keep_all_exact_dense(tiny):
    """keep=1.0 delta path == dense MLP output, exactly (fp32)."""
    import torch
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    mlp = model.model.layers[0].mlp          # adjust path to the real MLP module
    x = torch.randn(1, 8, cfg.hidden_size)
    with torch.no_grad():
        ref = mlp(x)
    ctx = apply_sparse_patch(model, SparseConfig(enabled=True, mlp_sparse=True, mlp_keep_ratio=1.0))
    try:
        ctx.cache_state = 1
        with torch.no_grad():
            out_filter = mlp(x)              # FILTER: full dense + cache
        ctx.cache_state = 2
        with torch.no_grad():
            out_sparse = mlp(x)              # SPARSE: delta, keep=1.0 -> exact
        assert torch.allclose(ref, out_filter, atol=1e-5)
        assert torch.allclose(ref, out_sparse, atol=1e-5)
    finally:
        remove_sparse_patch(model)


def test_mlp_disabled_is_passthrough(tiny):
    import torch
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    mlp = model.model.layers[0].mlp
    x = torch.randn(1, 8, cfg.hidden_size)
    with torch.no_grad():
        ref = mlp(x)
    ctx = apply_sparse_patch(model, SparseConfig(mlp_sparse=False))   # mlp not patched
    try:
        with torch.no_grad():
            got = mlp(x)
        assert torch.equal(ref, got)
    finally:
        remove_sparse_patch(model)
```
(The implementer MUST verify the real submodule path to the MLP — likely `model.model.layers[i].mlp` — and adjust; inspect a tiny model.)

- [ ] **Step 3: run, verify fail.**

- [ ] **Step 4: implement `sparse_mlp_forward(self, x)` in `mlp.py`:**
  - `ctx = getattr(self, "_sparse_ctx", None)`. If `ctx is None or not ctx.cfg.enabled or not ctx.cfg.mlp_sparse or ctx.cache_state == 0`: return `self._orig_forward(x)` (parity).
  - Lazy-init `self._down_norms = torch.linalg.norm(self.down_proj.weight.detach(), dim=0)` (shape [I]) once.
  - cs==1 (FILTER): `gate=self.gate_proj(x); up=self.up_proj(x); act=self.act_fn(gate)*up; out_full=self.down_proj(act)`. `idx = mlp_topk_indices(act, self._down_norms, cfg.mlp_keep_ratio)`. Store `ctx.mlp_idx[L]=idx`, `ctx.mlp_stale_act[L]=act[...,idx].detach()`, `ctx.mlp_out_cache[L]=out_full.detach()`. Return `out_full`.
  - cs==2 (SPARSE): `idx=ctx.mlp_idx[L]`. If idx is None (no filter ran) fall back to `self._orig_forward(x)`. Else: `Wg=self.gate_proj.weight[idx]; Wu=self.up_proj.weight[idx]; act_s=self.act_fn(F.linear(x,Wg))*F.linear(x,Wu)`. `delta_act = act_s - ctx.mlp_stale_act[L]`. `Wd=self.down_proj.weight[:, idx]; delta=F.linear(delta_act, Wd)`. Return `ctx.mlp_out_cache[L] + delta`.
  - Use `self.layer_idx` if present else assign in patch.

- [ ] **Step 5: extend `patch.py`** — in `apply_sparse_patch`, when `cfg.mlp_sparse`, also iterate MLP modules (presence of `gate_proj`+`up_proj`+`down_proj`), save `_orig_forward`, bind `sparse_mlp_forward`, attach `_sparse_ctx`, set `layer_idx`. `remove_sparse_patch` restores them too. (Attention patching unchanged.)

- [ ] **Step 6: run** `CUDA_VISIBLE_DEVICES="" "$ENV_PREFIX/bin/python" -m pytest tests/ -v` → all prior + new pass; the keep=1.0 EXACT parity is the gate.

- [ ] **Step 7: commit** `git commit --no-verify -m "feat(mlp): delta-cache sparse_mlp_forward + MLP patch (exact parity at keep=1.0)"`.

---

## Task M3: wire into generate + evaluate.py flags + GPU smoke

**Files:** modify `evaluate.py`; verify `sparse_generate`/patch handle MLP (cache_state already shared — MLP just follows). Add a generate-level test.

- [ ] **Step 1:** confirm `sparse_generate` needs NO change (MLP reads the same `ctx.cache_state` attention sets; `reset_block` already clears MLP caches via M2). Add a tiny-model test `test_sparse_generate_with_mlp_runs`: `SparseConfig(keep_ratio=-1, dynamic=True, tau=0.9, mlp_sparse=True, mlp_keep_ratio=0.5)` generates without error; and a `mlp_keep_ratio=1.0` run is token-for-token identical to attention-only-adaptive (MLP keep=1.0 is exact, so adding it changes nothing). Assert `torch.equal`.

- [ ] **Step 2:** add `--mlp-sparse` (store_true) and `--mlp-keep-ratio` (float default 0.5) to evaluate.py; thread into SparseConfig (mlp_sparse, mlp_keep_ratio). Non-sparse + attention-only paths unchanged.

- [ ] **Step 3:** arg test asserts `--mlp-sparse`/`--mlp-keep-ratio` in `--help`.

- [ ] **Step 4: GPU smoke** (CUDA_VISIBLE_DEVICES=5): `evaluate.py --sparse --keep-ratio -1 --dynamic --tau 0.9 --mlp-sparse --mlp-keep-ratio 0.5 --tasks gsm8k --limit 5 --max-new-tokens 256` completes; paste summary. Also smoke `--mlp-keep-ratio 1.0` and confirm it matches attention-only adaptive accuracy on the same 5 (exact-MLP sanity).

- [ ] **Step 5: commit** `git commit --no-verify -m "feat(mlp): evaluate.py --mlp-sparse/--mlp-keep-ratio + generate integration"`.

---

## Task M4: E2E acceptance — accuracy + measured FLOP (attn-adaptive + MLP-delta)

**Files:** reuse `scripts/flop_analysis.py` (extend to count MLP kept-neuron FLOPs); results to `docs/`.

- [ ] **Step 1:** extend the FLOP instrumentation to account MLP: dense MLP FLOPs vs delta-path FLOPs (sparse gate/up/down over kept neurons + the cached-out add). Realized MLP FLOP = FILTER steps full + SPARSE steps (keep_ratio·gate/up + keep_ratio·down). Report realized total-model FLOP reduction for attn+MLP combined.
- [ ] **Step 2: acceptance runs** (CUDA_VISIBLE_DEVICES=5, gsm8k limit 200, block 8, threshold 0.9):
  - attn-adaptive + mlp-delta keep_ratio 0.5
  - attn-adaptive + mlp-delta keep_ratio 0.7
  - (control) attn-adaptive + mlp keep_ratio 1.0 == attention-only adaptive (should match 90.5%)
  Record accuracy vs dense 91.5% and the measured total FLOP reduction.
- [ ] **Step 3:** write `docs/mlp_results.md` with the accuracy/FLOP table + verdict on whether delta-cache MLP holds accuracy on flat Nemotron MLP and at what keep_ratio.
- [ ] **Step 4: commit** results.

---

## Self-Review Notes
- Parity gate: mlp_keep_ratio=1.0 is mathematically exact dense (token-for-token), tested in M2 (forward) and M3 (full generate).
- Shares attention's cache_state/drift (no separate MLP drift) per design.
- MLP caches cleared per block (reset_block) and compacted on finish (compact) for batch>1 consistency.
- Coverage: keep<1.0 delta approximation is validated only by the E2E accuracy run (the real test); add a numerical sanity that delta-path with a stale input ≈ dense within expected drift if cheap.

# Sparse-Attention Column-Sparsity Port (Nemotron-Labs-Diffusion) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the Sparse-dLLM "column sparsity + adaptive ratio" KV-cache-pruning technique onto Nemotron-Labs-Diffusion-8B, first attention-only at batch=1 (Phase 1), then extended to batch>1 (Phase 2).

**Architecture:** All new code lives in a clean `sparse_port/` package. The technique attaches to the *already-loaded* official model by **monkeypatching** the `Ministral3Attention.forward` method (the SDPA path the shipped checkpoint uses) and by providing a `sparse_generate` block-diffusion driver. The official model is loaded untouched via `AutoModel.from_pretrained(..., trust_remote_code=True)`; we never vendor or edit the 100 KB official modeling files. Per-step/per-layer state is carried on a `SparseContext` object stashed as an attribute on each attention module (mirroring the official `self_attn.diffusion_lm` precedent). Most logic — importance scoring, top-k column selection, cosine drift, adaptive keep-ratio, the sparse KV cache — is written as **pure functions** that operate on plain tensors and are unit-tested on CPU with synthetic inputs (no model load). Model-coupled glue (attention forward binding, generate driver) is tested for numerical parity on a tiny randomly-initialized config via `AutoModel.from_config`.

**Tech Stack:** Python 3.11, PyTorch 2.6 (cu124), transformers 5.11, pytest. Env: `/eic/data/n41/nemotron-diff/envs/diff` (source `/eic/data/n41/nemotron-diff/env.sh`). GPU: RTX A5000 (CUDA 12.4). Model weights cached at `/eic/data/n41/nemotron-diff/hf_cache`.

**Reference sources the implementer MUST read:**
- Sparse-dLLM algorithm (adapt, do not blindly copy): `/research/data/transfer/data/n41/Sparse-dLLM/sparse_modeling.py` — `sparse_topk_filtering` (L132-241), `cosine_similarity` (L557-573), `sparse_dynamic_ratio_forward` (L888-1156), `_sparse_kv_replace` (L119-129). And `generation_functions.py` `batch_sample` (L20+) for the cache_state schedule.
- Official Nemotron modeling (read to bind/adapt, do not edit): in the HF cache snapshot dir
  `/eic/data/n41/nemotron-diff/hf_cache/hub/models--nvidia--Nemotron-Labs-Diffusion-8B/snapshots/16c67f0560b912e93e0cabb6e0c4f5c3086d95fc/` —
  `modeling_ministral.py` (`Ministral3Attention.forward` L129-190, `repeat_kv` L66/88, `num_key_value_groups` L118, `_get_llama_4_attn_scale` L104, manual K/V cat L160-162) and
  `modeling_nemotron_labs_diffusion.py` (`generate` L379-529, block loop L437, inner step loop L471, `_set_diffusion_lm` L416-419, `_get_num_transfer_tokens` L468).

**Key facts that shape the port (from prior analysis):**
- "Column" = a KV-cache *key position* (seq axis), not a feature channel. Pruning drops positions along dim=2 of K/V `[B, n_kv_heads=8, seq, head_dim=128]`.
- Model is GQA: 32 query heads, 8 KV heads, head_dim 128, 34 layers, `num_key_value_groups=4`.
- Shipped checkpoint runs `dlm_paradigm="bidirectional"`, `attn_implementation="sdpa"` → uses `Ministral3Attention`, NOT FlexAttention. Diffusion mode already sets `attention_mask=None`, so sparse-step "mask=None" semantics are native.
- Importance is computed AFTER the Llama-4 query scaling (`_get_llama_4_attn_scale`) for fidelity.
- Attention-only sparsity was near-lossless in Sparse-dLLM (GSM8K 0.824 @ τ=0.1 vs 0.868 dense); MLP sparsity (out of scope here) caused the accuracy loss.

**Adaptive-ratio formula (the core of "adaptive ratio"), from `sparse_dynamic_ratio_forward`:**
```
base_ratio = 0.5                       # when keep_ratio sentinel == -1
sim_val  = cosine_drift(ref, current)  # cosine sim of last-token metric vs stored reference
progress = (sim_val - tau) / (1 - tau + 1e-6)
factor   = 1.5 - progress
keep_ratio = clamp(base_ratio * factor, 0.1, 1.0)
force_dense = sim_val < tau            # drift → rebuild dense + refresh ref
```

---

## File Structure

- Create `sparse_port/__init__.py` — package exports.
- Create `sparse_port/config.py` — `SparseConfig` dataclass (all knobs).
- Create `sparse_port/selection.py` — pure functions: `head_importance`, `sparse_topk_filtering`, `sparse_topk_filtering_batched`.
- Create `sparse_port/adaptive.py` — pure functions: `cosine_drift`, `adaptive_keep_ratio`.
- Create `sparse_port/cache.py` — `SparseKVCache` (per-layer replace-semantics prefix store) + `compact_rows`.
- Create `sparse_port/context.py` — `SparseContext` dataclass (per-model run/per-layer mutable state).
- Create `sparse_port/attention.py` — `sparse_attention_forward` bound onto the attention class.
- Create `sparse_port/patch.py` — `apply_sparse_patch(model, cfg)` / `remove_sparse_patch(model)`.
- Create `sparse_port/generate.py` — `sparse_generate(model, prompt_ids, cfg, ...)` block-diffusion driver.
- Create `sparse_port/loader.py` — `load_model(model_id, device, dtype)`, `tiny_model(...)` test helper.
- Modify `evaluate.py` — fix `gsm8k`→`openai/gsm8k`; add `--sparse/--keep-ratio/--tau/--fixed-update/--dynamic/--sparse-batch` flags; route through `apply_sparse_patch` + `sparse_generate`; account NFE.
- Create `tests/` — `conftest.py`, `test_selection.py`, `test_adaptive.py`, `test_cache.py`, `test_attention_parity.py`, `test_generate.py`, `test_batched_selection.py`, `test_batched_drift.py`, `test_compaction.py`.
- Create `pytest.ini`, `requirements-dev.txt`.
- Create `sparse_port/README.md` — usage + knob reference.

---

## Task 1: Repo scaffolding, pytest, tiny-model fixture, evaluate.py gsm8k fix

**Files:**
- Create: `sparse_port/__init__.py`, `sparse_port/config.py`, `sparse_port/loader.py`
- Create: `pytest.ini`, `requirements-dev.txt`, `tests/conftest.py`, `tests/test_smoke.py`
- Modify: `evaluate.py:115` (`hf_dataset="gsm8k"` → `"openai/gsm8k"`), `evaluate.py:176` (`if task.hf_dataset == "gsm8k"` → `"openai/gsm8k"`)

- [ ] **Step 1: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
addopts = -q
markers =
    gpu: requires a CUDA GPU and the full 8B model (deselect with -m "not gpu")
```

- [ ] **Step 2: Write `requirements-dev.txt`**

```
pytest>=8
```

- [ ] **Step 3: Write `sparse_port/config.py`**

```python
from dataclasses import dataclass
from typing import Optional


@dataclass
class SparseConfig:
    """All knobs for column-sparsity attention. keep_ratio == -1.0 enables adaptive ratio."""
    enabled: bool = True
    keep_ratio: float = 0.5          # fraction of prefix key positions kept; -1.0 => adaptive
    per_head: bool = True            # per-KV-head importance vs single shared
    pool_kernel_size: int = 3        # max-pool importance over seq (odd; 1 disables)
    fixed_update: int = 8            # static: rebuild dense+sparse every N denoise steps (0 => only at block start)
    dynamic: bool = False            # enable adaptive-ratio drift gating
    tau: float = 0.9                 # drift threshold (dynamic only)
    dynamic_scheme: str = "h_verify" # "h_verify" (last-token hidden) | "v_verify" (last-token value)
    base_ratio: float = 0.5          # base for adaptive formula when keep_ratio == -1
    batched: bool = False            # Phase 2: per-sequence selection (batch>1)

    @property
    def adaptive(self) -> bool:
        return self.keep_ratio == -1.0 or self.dynamic
```

- [ ] **Step 4: Write `sparse_port/loader.py`** (full-model loader + tiny test model via `from_config`)

```python
"""Model loading helpers. Full model for E2E; tiny random model for fast CPU tests."""
import os
import torch

MODEL_ID = "nvidia/Nemotron-Labs-Diffusion-8B"


def load_model(model_id: str = MODEL_ID, device: str = "cuda", dtype=torch.bfloat16):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device).to(dtype)
    model.eval()
    return model, tok


def tiny_model(num_layers: int = 2, hidden: int = 128, n_heads: int = 4,
               n_kv_heads: int = 2, vocab: int = 256, device: str = "cpu"):
    """Build a small randomly-initialized model from the SAME custom config class,
    so attention internals match the real model. No weight download (config is cached).
    Returns (model, config). The implementer must inspect the cached config class to
    set the correct field names; read configuration_nemotron_labs_diffusion.py in the
    snapshot dir. Set head_dim = hidden // n_heads. Keep diffusion/bidirectional mode on.
    """
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    # Shrink. Field names below are the common HF names; verify against the cached config.
    cfg.num_hidden_layers = num_layers
    cfg.hidden_size = hidden
    cfg.num_attention_heads = n_heads
    cfg.num_key_value_heads = n_kv_heads
    cfg.head_dim = hidden // n_heads
    cfg.intermediate_size = hidden * 2
    cfg.vocab_size = vocab
    model = AutoModel.from_config(cfg, trust_remote_code=True).to(device).float()
    model.eval()
    return model, cfg
```

- [ ] **Step 5: Write `sparse_port/__init__.py`**

```python
from .config import SparseConfig

__all__ = ["SparseConfig"]
```

- [ ] **Step 6: Write `tests/conftest.py`**

```python
import pytest
import torch


@pytest.fixture(scope="session")
def tiny():
    from sparse_port.loader import tiny_model
    torch.manual_seed(0)
    model, cfg = tiny_model()
    return model, cfg
```

- [ ] **Step 7: Write `tests/test_smoke.py`** (the tiny model builds and forwards on CPU)

```python
import torch


def test_tiny_model_forward(tiny):
    model, cfg = tiny
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        out = model(ids)
    assert out is not None
```

- [ ] **Step 8: Fix the gsm8k dataset id in `evaluate.py`**

Change `evaluate.py:115` from `hf_dataset="gsm8k",` to `hf_dataset="openai/gsm8k",` and `evaluate.py:176` from `if task.hf_dataset == "gsm8k":` to `if task.hf_dataset == "openai/gsm8k":`.

- [ ] **Step 9: Run smoke test**

Run: `source /eic/data/n41/nemotron-diff/env.sh && "$ENV_PREFIX/bin/python" -m pytest tests/test_smoke.py -v`
Expected: PASS (1 test). If the config field names differ, fix `tiny_model` per the cached config class until it passes.

- [ ] **Step 10: Commit**

```bash
git add sparse_port tests pytest.ini requirements-dev.txt evaluate.py
git commit -m "feat(sparse): scaffolding, tiny-model test fixture, gsm8k dataset-id fix"
```

---

## Task 2: Pure column-selection functions (batch-collapsed, Phase-1 semantics)

**Files:**
- Create: `sparse_port/selection.py`
- Test: `tests/test_selection.py`

Read Sparse-dLLM `sparse_topk_filtering` (L132-241) first. Phase-1 keeps the batch-consensus behavior (`importance.mean(dim=0)`), so all sequences share one mask — correct at batch=1.

- [ ] **Step 1: Write the failing tests in `tests/test_selection.py`**

```python
import torch
from sparse_port.selection import head_importance, sparse_topk_filtering


def _kv(B, Hkv, S, D):
    torch.manual_seed(1)
    return torch.randn(B, Hkv, S, D)


def test_keep_ratio_one_keeps_all_columns():
    q = torch.randn(1, 4, 8, 16)          # [B, Hq, q_len, D]
    k = _kv(1, 2, 32, 16)
    v = _kv(1, 2, 32, 16)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=1.0, n_kv_heads=2,
                                        per_head=True, pool_kernel_size=1)
    assert sk.shape[2] == 32 and sv.shape[2] == 32
    # sorted index covering all positions
    assert torch.equal(idx.sort(dim=-1).values[0, 0], torch.arange(32))


def test_keep_ratio_half_selects_half():
    q = torch.randn(1, 4, 8, 16)
    k = _kv(1, 2, 40, 16)
    v = _kv(1, 2, 40, 16)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=0.5, n_kv_heads=2,
                                        per_head=True, pool_kernel_size=1)
    assert sk.shape[2] == 20 and idx.shape == (1, 2, 20)


def test_selected_columns_have_higher_importance():
    # Construct K so that a known position dominates the q·k score, assert it's kept.
    q = torch.zeros(1, 2, 4, 8); q[..., 0] = 1.0
    k = torch.zeros(1, 1, 10, 8); k[0, 0, 7, 0] = 5.0     # position 7 dominates
    v = torch.randn(1, 1, 10, 8)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=0.2, n_kv_heads=1,
                                        per_head=True, pool_kernel_size=1)
    assert 7 in idx[0, 0].tolist()


def test_gather_matches_index():
    q = torch.randn(1, 4, 8, 16); k = _kv(1, 2, 32, 16); v = _kv(1, 2, 32, 16)
    sk, sv, idx = sparse_topk_filtering(q, k, v, keep_ratio=0.5, n_kv_heads=2,
                                        per_head=True, pool_kernel_size=1)
    exp = torch.gather(k, 2, idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1]))
    assert torch.equal(sk, exp)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_selection.py -v`
Expected: FAIL (ImportError: cannot import name 'sparse_topk_filtering').

- [ ] **Step 3: Implement `sparse_port/selection.py`**

```python
"""Pure column-selection. A 'column' is a KV-cache key position (seq axis)."""
import torch
import torch.nn.functional as F


def head_importance(query_states, dense_k, n_kv_heads, per_head=True):
    """Importance of each key position. q:[B,Hq,q_len,D], k:[B,Hkv,S,D] -> see returns.

    Returns [B, Hkv, S] if per_head else [B, S]. Query is mean-pooled over q_len, scored
    against keys (q-heads grouped into kv-heads by mean within each GQA group)."""
    B, Hq, q_len, D = query_states.shape
    S = dense_k.shape[2]
    groups = Hq // n_kv_heads
    avg_q = query_states.mean(dim=2)                      # [B, Hq, D]
    # expand keys to q-head count for scoring
    k_rep = dense_k.repeat_interleave(groups, dim=1)      # [B, Hq, S, D]
    scores = torch.einsum("bhd,bhsd->bhs", avg_q, k_rep)  # [B, Hq, S]
    if per_head:
        scores = scores.view(B, n_kv_heads, groups, S).mean(dim=2)   # [B, Hkv, S]
    else:
        scores = scores.mean(dim=1)                                  # [B, S]
    return scores


def _select_indices(importance, keep_num, pool_kernel_size):
    """importance: [..., S] -> top-keep_num indices (sorted ascending), shape [..., keep_num]."""
    scored = importance
    if pool_kernel_size and pool_kernel_size > 1:
        pad = pool_kernel_size // 2
        scored = F.max_pool1d(importance, kernel_size=pool_kernel_size, stride=1, padding=pad)
        scored = scored[..., : importance.shape[-1]]
    idx = scored.topk(keep_num, dim=-1).indices
    return idx.sort(dim=-1).values


def sparse_topk_filtering(query_states, dense_k, dense_v, keep_ratio, n_kv_heads,
                          per_head=True, pool_kernel_size=3):
    """Select keep_ratio fraction of key columns (batch-consensus: one shared mask).

    Returns (sparse_k, sparse_v, keep_indices) with keep_indices [B, n_kv_heads, keep_num]."""
    B, Hkv, S, D = dense_k.shape
    keep_num = max(1, int(round(S * keep_ratio)))
    imp = head_importance(query_states, dense_k, n_kv_heads, per_head=per_head)  # [B,Hkv,S] or [B,S]
    imp = imp.mean(dim=0)                                  # consensus over batch
    if per_head:
        idx = _select_indices(imp, keep_num, pool_kernel_size)        # [Hkv, keep_num]
    else:
        idx = _select_indices(imp, keep_num, pool_kernel_size)        # [keep_num]
        idx = idx.unsqueeze(0).expand(Hkv, -1)
    keep_indices = idx.unsqueeze(0).expand(B, -1, -1)                 # [B, Hkv, keep_num]
    gather_idx = keep_indices.unsqueeze(-1).expand(-1, -1, -1, D)
    sparse_k = torch.gather(dense_k, 2, gather_idx)
    sparse_v = torch.gather(dense_v, 2, gather_idx)
    return sparse_k, sparse_v, keep_indices
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_selection.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add sparse_port/selection.py tests/test_selection.py
git commit -m "feat(sparse): pure column top-k selection with GQA per-head consensus"
```

---

## Task 3: SparseKVCache + cosine drift + adaptive keep-ratio formula

**Files:**
- Create: `sparse_port/cache.py`, `sparse_port/adaptive.py`
- Test: `tests/test_cache.py`, `tests/test_adaptive.py`

- [ ] **Step 1: Write failing tests `tests/test_adaptive.py`**

```python
import math
import torch
from sparse_port.adaptive import cosine_drift, adaptive_keep_ratio


def test_cosine_drift_identical_is_one():
    x = torch.randn(1, 32)
    assert abs(cosine_drift(x, x.clone()) - 1.0) < 1e-5


def test_cosine_drift_orthogonal_is_zero():
    a = torch.tensor([[1.0, 0.0]]); b = torch.tensor([[0.0, 1.0]])
    assert abs(cosine_drift(a, b)) < 1e-6


def test_adaptive_ratio_at_sim_equals_tau():
    # progress=0, factor=1.5 -> 0.5*1.5 = 0.75
    kr, force = adaptive_keep_ratio(sim_val=0.9, tau=0.9, base_ratio=0.5)
    assert abs(kr - 0.75) < 1e-6 and force is False


def test_adaptive_ratio_at_sim_one_is_low():
    # progress=1, factor=0.5 -> 0.25
    kr, _ = adaptive_keep_ratio(sim_val=1.0, tau=0.9, base_ratio=0.5)
    assert abs(kr - 0.25) < 1e-6


def test_adaptive_ratio_below_tau_forces_dense_and_clamps_high():
    kr, force = adaptive_keep_ratio(sim_val=0.0, tau=0.9, base_ratio=0.5)
    assert force is True and kr <= 1.0 and kr >= 0.1


def test_adaptive_ratio_clamped_to_bounds():
    kr, _ = adaptive_keep_ratio(sim_val=5.0, tau=0.9, base_ratio=0.5)
    assert kr == 0.1
```

- [ ] **Step 2: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_adaptive.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `sparse_port/adaptive.py`**

```python
"""Cosine-drift metric and the adaptive keep-ratio formula (from sparse_dynamic_ratio_forward)."""
import torch


def cosine_drift(ref, current, reduce="mean"):
    """Cosine similarity between reference and current metric tensors.
    ref/current: [B, F]. Reduces over batch to a python float (Phase-1 scalar)."""
    sim = torch.nn.functional.cosine_similarity(ref.float(), current.float(), dim=-1)  # [B]
    if reduce == "max":
        return float(sim.max())
    return float(sim.mean())


def adaptive_keep_ratio(sim_val, tau, base_ratio=0.5, lo=0.1, hi=1.0):
    """Returns (keep_ratio, force_dense). High sim -> fewer columns; sim<tau -> rebuild dense."""
    progress = (sim_val - tau) / (1.0 - tau + 1e-6)
    factor = 1.5 - progress
    kr = max(lo, min(hi, base_ratio * factor))
    force_dense = sim_val < tau
    return kr, force_dense
```

- [ ] **Step 4: Write failing tests `tests/test_cache.py`**

```python
import torch
from sparse_port.cache import SparseKVCache


def test_replace_not_append():
    c = SparseKVCache(num_layers=2)
    k1 = torch.randn(1, 2, 5, 8); v1 = torch.randn(1, 2, 5, 8)
    c.set(0, k1, v1)
    k2 = torch.randn(1, 2, 3, 8); v2 = torch.randn(1, 2, 3, 8)
    c.set(0, k2, v2)                       # replace, not concat
    gk, gv = c.get(0)
    assert gk.shape[2] == 3 and torch.equal(gk, k2)


def test_layers_independent():
    c = SparseKVCache(num_layers=2)
    c.set(0, torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 4, 8))
    c.set(1, torch.ones(1, 2, 6, 8), torch.ones(1, 2, 6, 8))
    assert c.get(0)[0].shape[2] == 4 and c.get(1)[0].shape[2] == 6


def test_get_unset_returns_none():
    c = SparseKVCache(num_layers=1)
    assert c.get(0) == (None, None)
```

- [ ] **Step 5: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_cache.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 6: Implement `sparse_port/cache.py`**

```python
"""Per-layer sparse prefix KV store with REPLACE (not append) semantics."""
import torch


class SparseKVCache:
    def __init__(self, num_layers):
        self.k = [None] * num_layers
        self.v = [None] * num_layers

    def set(self, layer_idx, k, v):
        self.k[layer_idx] = k
        self.v[layer_idx] = v

    def get(self, layer_idx):
        return self.k[layer_idx], self.v[layer_idx]

    def is_set(self, layer_idx):
        return self.k[layer_idx] is not None

    def reset(self):
        n = len(self.k)
        self.k = [None] * n
        self.v = [None] * n


def compact_rows(tensor, keep_mask):
    """Drop finished batch rows. tensor:[B,...], keep_mask: bool[B]. Phase 2 helper."""
    if tensor is None:
        return None
    return tensor[keep_mask]
```

- [ ] **Step 7: Run all new tests to verify pass**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_adaptive.py tests/test_cache.py -v`
Expected: PASS (9 tests).

- [ ] **Step 8: Commit**

```bash
git add sparse_port/adaptive.py sparse_port/cache.py tests/test_adaptive.py tests/test_cache.py
git commit -m "feat(sparse): sparse KV cache + cosine-drift + adaptive keep-ratio formula"
```

---

## Task 4: SparseContext + attention forward binding (parity at keep_ratio=1.0)

**Files:**
- Create: `sparse_port/context.py`, `sparse_port/attention.py`, `sparse_port/patch.py`
- Test: `tests/test_attention_parity.py`

This is the first model-coupled task. READ the official `Ministral3Attention.forward` (snapshot `modeling_ministral.py` L129-190) to match its exact signature, the q/k/v projection + reshape (L142-144), the Llama-4 scaling (L104), `repeat_kv` (L88), the attention-interface call (L169/182), and the manual K/V cat read path (L160-162). The bound forward must be a drop-in with identical behavior when `ctx is None` or `ctx.cache_state == 0`.

**SparseContext semantics:**
- `cache_state`: 0 = dense passthrough (no sparsity); 1 = FILTER step (run dense attention AND rebuild the sparse prefix cache via `sparse_topk_filtering`); 2 = SPARSE step (attend new queries to `cat(sparse_prefix_K, current_block_K)`).
- Per-layer: `dynamic_ref[layer]`, scratch for drift.

- [ ] **Step 1: Write `sparse_port/context.py`**

```python
"""Mutable per-run / per-layer state, stashed on each attention module as `._sparse_ctx`."""
from sparse_port.cache import SparseKVCache


class SparseContext:
    def __init__(self, cfg, num_layers):
        self.cfg = cfg
        self.cache_state = 0                 # 0 dense | 1 filter | 2 sparse
        self.sparse_cache = SparseKVCache(num_layers)
        self.dynamic_ref = [None] * num_layers
        self.last_keep_ratio = [None] * num_layers
        self.force_dense = False
        self.step = 0
        self.block_idx = 0

    def reset_block(self):
        self.sparse_cache.reset()
        self.dynamic_ref = [None] * len(self.dynamic_ref)
```

- [ ] **Step 2: Write failing test `tests/test_attention_parity.py`**

```python
import copy
import torch


def test_sparse_forward_matches_dense_when_disabled(tiny):
    """With no sparse context (cache_state=0), bound forward == original output."""
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        ref = model(ids).last_hidden_state if hasattr(model(ids), "last_hidden_state") else model(ids)[0]
    apply_sparse_patch(model, SparseConfig(enabled=False))
    with torch.no_grad():
        got = model(ids).last_hidden_state if hasattr(model(ids), "last_hidden_state") else model(ids)[0]
    remove_sparse_patch(model)
    assert torch.allclose(ref, got, atol=1e-4, rtol=1e-4)


def test_filter_step_then_sparse_step_runs(tiny):
    """A manual filter step populates the sparse cache; a sparse step consumes it."""
    from sparse_port.patch import apply_sparse_patch
    from sparse_port.config import SparseConfig
    from sparse_port.context import SparseContext
    model, cfg = tiny
    ctx = apply_sparse_patch(model, SparseConfig(keep_ratio=0.5, pool_kernel_size=1))
    ids = torch.randint(0, cfg.vocab_size, (1, 32))
    ctx.cache_state = 1
    with torch.no_grad():
        model(ids)                       # filter: builds sparse cache
    assert ctx.sparse_cache.is_set(0)
    ctx.cache_state = 2
    with torch.no_grad():
        out = model(ids[:, -4:])         # sparse step over a few new tokens
    assert out is not None
```

NOTE: the exact output-extraction (`last_hidden_state` vs tuple) must be adjusted by the implementer to the real return type; inspect one forward output in a REPL first.

- [ ] **Step 3: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_attention_parity.py -v`
Expected: FAIL (ImportError / no patch).

- [ ] **Step 4: Implement `sparse_port/attention.py`**

Implement `sparse_attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_value=None, cache_position=None, **kwargs)` matching the official signature. Algorithm:
1. Compute `q,k,v` exactly as the official forward (projections + reshape to `[B,H,S,D]`, apply rotary from `position_embeddings`, apply `_get_llama_4_attn_scale` to `q` if the official code does).
2. `ctx = getattr(self, "_sparse_ctx", None)`. If `ctx is None` or `ctx.cache_state == 0` or not `ctx.cfg.enabled`: run the ORIGINAL behavior (call `self._orig_forward` saved by the patch) and return — guarantees parity.
3. If `ctx.cache_state == 1` (filter): run dense attention for the output (original path), AND compute `sparse_k,sparse_v,idx = sparse_topk_filtering(q_scaled, k, v, keep_ratio, n_kv_heads, per_head, pool)` over the PREFIX keys, then `ctx.sparse_cache.set(self.layer_idx, sparse_k, sparse_v)`. Store drift ref if dynamic (Task 6 fills this in; leave a hook).
4. If `ctx.cache_state == 2` (sparse): read `sk,sv = ctx.sparse_cache.get(self.layer_idx)`; attend `q` to `cat([sk, k], dim=2)`/`cat([sv, v], dim=2)` with `attention_mask=None` (diffusion bidirectional), via the same `repeat_kv` + attention interface the official code uses. Return in the official output tuple shape.

Keep a module ref to `n_kv_heads = self.config.num_key_value_heads` (or `self.num_key_value_groups`), `per_head`, `pool` from `ctx.cfg`. Use the saved `self._orig_forward` for all dense paths so numerics match exactly.

- [ ] **Step 5: Implement `sparse_port/patch.py`**

```python
"""Monkeypatch the loaded attention class + attach a SparseContext per attention module."""
from sparse_port.context import SparseContext
from sparse_port.attention import sparse_attention_forward


def _iter_attention_modules(model):
    for module in model.modules():
        # Heuristic: the attention module has q_proj/k_proj/v_proj. Verify name on real model.
        if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
            yield module


def apply_sparse_patch(model, cfg):
    mods = list(_iter_attention_modules(model))
    num_layers = len(mods)
    ctx = SparseContext(cfg, num_layers)
    for layer_idx, m in enumerate(mods):
        if not hasattr(m, "_orig_forward"):
            m._orig_forward = m.forward
        # bind our function as a method
        m.forward = sparse_attention_forward.__get__(m, type(m))
        m._sparse_ctx = ctx
        if not hasattr(m, "layer_idx"):
            m.layer_idx = layer_idx
    model._sparse_ctx = ctx
    return ctx


def remove_sparse_patch(model):
    for m in _iter_attention_modules(model):
        if hasattr(m, "_orig_forward"):
            m.forward = m._orig_forward
            del m._orig_forward
        if hasattr(m, "_sparse_ctx"):
            del m._sparse_ctx
    if hasattr(model, "_sparse_ctx"):
        del model._sparse_ctx
```

- [ ] **Step 6: Iterate to green**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_attention_parity.py -v`
Expected: PASS (2 tests). The first test (disabled → parity) is the critical gate. Debug the bound forward against `_orig_forward` until parity holds to atol 1e-4.

- [ ] **Step 7: Commit**

```bash
git add sparse_port/context.py sparse_port/attention.py sparse_port/patch.py tests/test_attention_parity.py
git commit -m "feat(sparse): attention forward binding + SparseContext (parity at disabled)"
```

---

## Task 5: `sparse_generate` static-schedule driver (parity vs dense generate at keep_ratio=1.0)

**Files:**
- Create: `sparse_port/generate.py`
- Test: `tests/test_generate.py`

READ the official `generate` (snapshot `modeling_nemotron_labs_diffusion.py` L379-529): the block loop (L437), steps-per-block loop (L471), the per-step `self(...)` denoise call, `_get_num_transfer_tokens` (L468), and how the committed-block KV prefix is maintained. `sparse_generate` is a copy of that loop with sparsity plumbing inserted: at each block start and every `cfg.fixed_update` steps set `ctx.cache_state = 1` (filter), otherwise `ctx.cache_state = 2` (sparse). Reset the sparse cache + refs at each new block (`ctx.reset_block()`).

- [ ] **Step 1: Write failing test `tests/test_generate.py`**

```python
import torch


def test_sparse_generate_keep_all_matches_dense(tiny):
    """keep_ratio=1.0 + filter-every-step must reproduce dense generation token-for-token."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out_dense, _ = sparse_generate(model, prompt, SparseConfig(enabled=False),
                                   max_new_tokens=16, block_length=8)
    out_sparse, _ = sparse_generate(model, prompt,
                                    SparseConfig(keep_ratio=1.0, fixed_update=1, pool_kernel_size=1),
                                    max_new_tokens=16, block_length=8)
    assert torch.equal(out_dense, out_sparse)


def test_sparse_generate_returns_nfe(tiny):
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out, nfe = sparse_generate(model, prompt, SparseConfig(keep_ratio=0.5, fixed_update=4),
                               max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and isinstance(nfe, (int, float)) and nfe > 0
```

- [ ] **Step 2: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_generate.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `sparse_port/generate.py`**

Signature: `def sparse_generate(model, prompt_ids, cfg, max_new_tokens=512, block_length=8, threshold=0.9, eos_token_id=None, max_thinking_tokens=6000) -> (output_ids, nfe)`. Steps:
1. `from sparse_port.patch import apply_sparse_patch, remove_sparse_patch`. `ctx = apply_sparse_patch(model, cfg)`.
2. Reproduce the official block-diffusion decode loop (read it; reuse its masking / `_get_num_transfer_tokens` / unmasking schedule verbatim so behavior matches).
3. At each block start: `ctx.block_idx += 1; ctx.reset_block()`. For each denoise step `i`: set `ctx.cache_state = 1 if (cfg.fixed_update == 0 and i == 0) or (cfg.fixed_update and i % cfg.fixed_update == 0) else 2`; if `not cfg.enabled`, force `ctx.cache_state = 0`. Increment an NFE counter each model forward.
4. On exit `remove_sparse_patch(model)`, return `(output_ids, nfe)`.

If reproducing the loop is risky, the implementer MAY instead import the official generate body and inject the `ctx.cache_state` assignment around its per-step `self(...)` call — whichever yields the parity test green. Document which approach was taken in a module docstring.

- [ ] **Step 4: Iterate to green**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_generate.py -v`
Expected: PASS (2 tests). The parity test is the gate.

- [ ] **Step 5: Commit**

```bash
git add sparse_port/generate.py tests/test_generate.py
git commit -m "feat(sparse): static-schedule sparse_generate driver (parity vs dense)"
```

---

## Task 6: Adaptive-ratio integration into the generate driver

**Files:**
- Modify: `sparse_port/attention.py` (populate/read `dynamic_ref`, compute drift), `sparse_port/generate.py` (consume force_dense), `sparse_port/context.py` (per-layer drift fields already present)
- Test: `tests/test_generate.py` (add adaptive cases)

In the FILTER branch of `sparse_attention_forward`, when `ctx.cfg.dynamic`: capture the drift metric per layer — `h_verify` = `hidden_states[:, -1, :]`, `v_verify` = `v[:, :, -1, :].reshape(B, -1)` — store into `ctx.dynamic_ref[layer_idx]`. In the SPARSE branch when dynamic, compute `sim = cosine_drift(ref, current)`, then `kr, force = adaptive_keep_ratio(sim, cfg.tau, cfg.base_ratio)`; stash `ctx.force_dense |= force` and use `kr` for the next filter. The generate loop, after each step, if `ctx.force_dense`: set next step `cache_state=1` and clear the flag.

- [ ] **Step 1: Add failing tests to `tests/test_generate.py`**

```python
def test_adaptive_generate_runs_and_varies_ratio(tiny):
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    import torch
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out, nfe = sparse_generate(
        model, prompt,
        SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.9, fixed_update=0),
        max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and nfe > 0


def test_adaptive_low_tau_keeps_fewer_than_high_tau(tiny):
    """Lower tau should not crash and should not keep MORE columns than near-1 tau on avg."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    import torch
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    _, nfe_hi = sparse_generate(model, prompt, SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.99),
                                max_new_tokens=24, block_length=8)
    _, nfe_lo = sparse_generate(model, prompt, SparseConfig(keep_ratio=-1.0, dynamic=True, tau=0.5),
                                max_new_tokens=24, block_length=8)
    assert nfe_hi > 0 and nfe_lo > 0
```

- [ ] **Step 2: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_generate.py -k adaptive -v`
Expected: FAIL.

- [ ] **Step 3: Implement the drift capture + adaptive consumption** (edit attention.py + generate.py per the description above).

- [ ] **Step 4: Run to verify pass**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_generate.py -v`
Expected: PASS (all generate tests).

- [ ] **Step 5: Commit**

```bash
git add sparse_port/attention.py sparse_port/generate.py sparse_port/context.py tests/test_generate.py
git commit -m "feat(sparse): adaptive-ratio drift gating in generate driver"
```

---

## Task 7: evaluate.py wiring + Phase 1 E2E acceptance on the full 8B model

**Files:**
- Modify: `evaluate.py` (add sparse flags, route generation through `sparse_generate`, account NFE)
- Create: `sparse_port/README.md`
- Test: `tests/test_eval_flags.py` (CPU arg-parsing test, no model)

- [ ] **Step 1: Add a failing arg-parse test `tests/test_eval_flags.py`**

```python
import subprocess, sys, os

def test_evaluate_help_lists_sparse_flags():
    env = dict(os.environ)
    out = subprocess.run([sys.executable, "evaluate.py", "--help"],
                         capture_output=True, text=True, env=env)
    assert "--sparse" in out.stdout and "--keep-ratio" in out.stdout and "--tau" in out.stdout
```

- [ ] **Step 2: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_eval_flags.py -v`
Expected: FAIL.

- [ ] **Step 3: Wire `evaluate.py`** — add CLI flags `--sparse` (bool), `--keep-ratio` (float, default 0.5, -1 for adaptive), `--tau` (float), `--fixed-update` (int), `--dynamic` (bool), `--sparse-batch` (bool). When `--sparse`, build a `SparseConfig` and call `sparse_generate(model, prompt_ids, sp_cfg, max_new_tokens=..., block_length=..., threshold=..., eos_token_id=...)` instead of the dispatch in `generate()`; keep the returned `nfe` for the existing TPF accounting. Import lazily so non-sparse runs are unaffected.

- [ ] **Step 4: Run arg-parse test**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_eval_flags.py -v`
Expected: PASS.

- [ ] **Step 5: GPU smoke (5 problems) — manual gate**

Run: `source /eic/data/n41/nemotron-diff/env.sh && cd <worktree> && CUDA_VISIBLE_DEVICES=0 "$ENV_PREFIX/bin/python" evaluate.py --sparse --keep-ratio 0.5 --tasks gsm8k --limit 5 --max-new-tokens 256`
Expected: runs clean, prints an acc line. Fix any device/dtype/shape issues until it completes.

- [ ] **Step 6: Phase 1 acceptance run (200 problems, background)**

Run dense already known = 91.5% (block 8). Run sparse adaptive + a static point:
```bash
CUDA_VISIBLE_DEVICES=0 "$ENV_PREFIX/bin/python" evaluate.py --sparse --keep-ratio -1 --dynamic --tau 0.9 \
  --tasks gsm8k --limit 200 --output /eic/data/n41/nemotron-diff/results/gsm8k_sparse_adaptive_tau0.9.json \
  > /eic/data/n41/nemotron-diff/results/gsm8k_sparse_adaptive_tau0.9.log 2>&1 &
```
Acceptance: accuracy within ~1-2 pts of 91.5% AND avg_nfe meaningfully below the dense 145.4 (i.e., measured forward-pass / FLOP reduction). Record numbers in `sparse_port/README.md`.

- [ ] **Step 7: Commit**

```bash
git add evaluate.py sparse_port/README.md tests/test_eval_flags.py
git commit -m "feat(sparse): evaluate.py sparse flags + Phase 1 gsm8k acceptance results"
```

---

## Task 8: Phase 2 — per-sequence batched selection (batch>1)

**Files:**
- Modify: `sparse_port/selection.py` (add `sparse_topk_filtering_batched`), `sparse_port/attention.py` (use batched variant when `cfg.batched`)
- Test: `tests/test_batched_selection.py`

Removes the `importance.mean(dim=0)` consensus so each sequence keeps its OWN columns: `keep_indices [B, n_kv_heads, keep_num]` per-row, per-row gather (no `.expand` broadcast).

- [ ] **Step 1: Write failing tests `tests/test_batched_selection.py`**

```python
import torch
from sparse_port.selection import sparse_topk_filtering_batched


def test_per_sequence_indices_can_differ():
    torch.manual_seed(2)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 2, 32, 16); v = torch.randn(2, 2, 32, 16)
    sk, sv, idx = sparse_topk_filtering_batched(q, k, v, keep_ratio=0.25, n_kv_heads=2,
                                                per_head=True, pool_kernel_size=1)
    assert idx.shape == (2, 2, 8)
    # the two sequences should not be forced identical
    assert not torch.equal(idx[0], idx[1])


def test_batched_gather_matches_index():
    q = torch.randn(3, 4, 8, 16); k = torch.randn(3, 2, 20, 16); v = torch.randn(3, 2, 20, 16)
    sk, sv, idx = sparse_topk_filtering_batched(q, k, v, keep_ratio=0.5, n_kv_heads=2,
                                                per_head=True, pool_kernel_size=1)
    exp = torch.gather(k, 2, idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1]))
    assert torch.equal(sk, exp) and sk.shape == (3, 2, 10, 16)
```

- [ ] **Step 2: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_batched_selection.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `sparse_topk_filtering_batched`** in `selection.py`

```python
def sparse_topk_filtering_batched(query_states, dense_k, dense_v, keep_ratio, n_kv_heads,
                                  per_head=True, pool_kernel_size=3):
    """Per-sequence selection: NO batch consensus. keep_indices [B, n_kv_heads, keep_num]."""
    B, Hkv, S, D = dense_k.shape
    keep_num = max(1, int(round(S * keep_ratio)))
    imp = head_importance(query_states, dense_k, n_kv_heads, per_head=per_head)  # [B,Hkv,S] or [B,S]
    if not per_head:
        imp = imp.unsqueeze(1).expand(B, Hkv, S)
    idx = _select_indices(imp, keep_num, pool_kernel_size)        # [B, Hkv, keep_num]
    gather_idx = idx.unsqueeze(-1).expand(-1, -1, -1, D)
    return torch.gather(dense_k, 2, gather_idx), torch.gather(dense_v, 2, gather_idx), idx
```

Then in `attention.py`, when `ctx.cfg.batched`, call the batched variant. SDPA handles per-row differing key lengths natively because keep_num is equal across rows (only the indices differ), so the sparse step works unchanged.

- [ ] **Step 4: Run to verify pass**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_batched_selection.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add sparse_port/selection.py sparse_port/attention.py tests/test_batched_selection.py
git commit -m "feat(sparse): per-sequence batched column selection (Phase 2)"
```

---

## Task 9: Phase 2 — batched drift state (per-sequence dynamic_ref, no scalar reduce)

**Files:**
- Modify: `sparse_port/adaptive.py` (add `cosine_drift_batched`, `adaptive_keep_ratio_batched`), `sparse_port/attention.py` (per-sequence refs + per-row force_dense), `sparse_port/context.py`
- Test: `tests/test_batched_drift.py`

- [ ] **Step 1: Write failing tests `tests/test_batched_drift.py`**

```python
import torch
from sparse_port.adaptive import cosine_drift_batched, adaptive_keep_ratio_batched


def test_cosine_drift_batched_per_row():
    ref = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    cur = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    sims = cosine_drift_batched(ref, cur)            # [2]
    assert sims.shape == (2,)
    assert abs(sims[0].item() - 1.0) < 1e-6 and abs(sims[1].item()) < 1e-6


def test_adaptive_keep_ratio_batched_shapes():
    sims = torch.tensor([0.9, 1.0, 0.0])
    kr, force = adaptive_keep_ratio_batched(sims, tau=0.9, base_ratio=0.5)
    assert kr.shape == (3,) and force.shape == (3,)
    assert abs(kr[0].item() - 0.75) < 1e-5 and bool(force[2]) is True
```

- [ ] **Step 2: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_batched_drift.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement batched drift in `adaptive.py`**

```python
def cosine_drift_batched(ref, current):
    return torch.nn.functional.cosine_similarity(ref.float(), current.float(), dim=-1)  # [B]


def adaptive_keep_ratio_batched(sims, tau, base_ratio=0.5, lo=0.1, hi=1.0):
    progress = (sims - tau) / (1.0 - tau + 1e-6)
    kr = (base_ratio * (1.5 - progress)).clamp(lo, hi)        # [B]
    force = sims < tau                                        # [B] bool
    return kr, force
```

Then thread per-sequence refs/force through `attention.py`/`context.py` when `cfg.batched`. With differing per-row keep_ratio, quantize to a single keep_num for the batch (e.g. `keep_num = int(round(S * kr.max()))`) so the gathered tensor stays rectangular, while still using per-row indices — document this choice in the docstring.

- [ ] **Step 4: Run to verify pass**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_batched_drift.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add sparse_port/adaptive.py sparse_port/attention.py sparse_port/context.py tests/test_batched_drift.py
git commit -m "feat(sparse): per-sequence batched drift + adaptive ratio (Phase 2)"
```

---

## Task 10: Phase 2 — compact sparse cache + refs when sequences finish mid-batch

**Files:**
- Modify: `sparse_port/cache.py` (`SparseKVCache.compact`), `sparse_port/context.py` (`SparseContext.compact`), `sparse_port/generate.py` (call compact on finish)
- Test: `tests/test_compaction.py`

The Sparse-dLLM bug: when finished sequences are dropped from the batch, the stored `dynamic_ref` / sparse cache rows must be dropped in lockstep or they misalign.

- [ ] **Step 1: Write failing tests `tests/test_compaction.py`**

```python
import torch
from sparse_port.cache import SparseKVCache
from sparse_port.context import SparseContext
from sparse_port.config import SparseConfig


def test_cache_compact_drops_finished_rows():
    c = SparseKVCache(num_layers=1)
    c.set(0, torch.arange(3 * 2 * 4 * 8).float().reshape(3, 2, 4, 8),
          torch.zeros(3, 2, 4, 8))
    keep = torch.tensor([True, False, True])
    c.compact(keep)
    assert c.get(0)[0].shape[0] == 2


def test_context_compact_aligns_refs_and_cache():
    ctx = SparseContext(SparseConfig(batched=True), num_layers=1)
    ctx.sparse_cache.set(0, torch.zeros(3, 2, 4, 8), torch.zeros(3, 2, 4, 8))
    ctx.dynamic_ref[0] = torch.arange(3 * 5).float().reshape(3, 5)
    ctx.compact(torch.tensor([True, False, True]))
    assert ctx.sparse_cache.get(0)[0].shape[0] == 2
    assert ctx.dynamic_ref[0].shape[0] == 2
```

- [ ] **Step 2: Run to verify fail**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_compaction.py -v`
Expected: FAIL (no `compact`).

- [ ] **Step 3: Implement `compact`**

In `cache.py` add:
```python
    def compact(self, keep_mask):
        for i in range(len(self.k)):
            if self.k[i] is not None:
                self.k[i] = self.k[i][keep_mask]
                self.v[i] = self.v[i][keep_mask]
```
In `context.py` add:
```python
    def compact(self, keep_mask):
        self.sparse_cache.compact(keep_mask)
        self.dynamic_ref = [r[keep_mask] if r is not None else None for r in self.dynamic_ref]
```
In `generate.py`, wherever the official loop drops finished sequences from the batch, call `ctx.compact(keep_mask)` with the same boolean mask.

- [ ] **Step 4: Run to verify pass**

Run: `"$ENV_PREFIX/bin/python" -m pytest tests/test_compaction.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add sparse_port/cache.py sparse_port/context.py sparse_port/generate.py tests/test_compaction.py
git commit -m "feat(sparse): compact sparse cache + drift refs on sequence finish (Phase 2)"
```

---

## Task 11: Phase 2 E2E acceptance — batched gsm8k throughput

**Files:**
- Modify: `evaluate.py` (support a `--batch-size` for the sparse path if not already present; batched prompt loop)
- Test: GPU acceptance run (manual gate)

- [ ] **Step 1: Ensure `evaluate.py` can batch prompts** when `--sparse-batch --batch-size N`: pad-left a batch of N prompts, run `sparse_generate` once, score each row. If the existing loop is one-at-a-time, add a batched code path guarded by the flag. (Add a small CPU test that the batching helper pads/groups correctly if you extract one.)

- [ ] **Step 2: Full-suite unit tests stay green**

Run: `"$ENV_PREFIX/bin/python" -m pytest -m "not gpu" -v`
Expected: PASS (all CPU tests).

- [ ] **Step 3: Phase 2 acceptance run (background)**

```bash
CUDA_VISIBLE_DEVICES=0 "$ENV_PREFIX/bin/python" evaluate.py --sparse --sparse-batch --batch-size 8 \
  --keep-ratio -1 --dynamic --tau 0.9 --tasks gsm8k --limit 200 \
  --output /eic/data/n41/nemotron-diff/results/gsm8k_sparse_batched_tau0.9.json \
  > /eic/data/n41/nemotron-diff/results/gsm8k_sparse_batched_tau0.9.log 2>&1 &
```
Acceptance: batched accuracy within ~1-2 pts of the Phase-1 batch=1 sparse accuracy AND measured wall-clock throughput gain vs batch=1. Record in `sparse_port/README.md`.

- [ ] **Step 4: Commit**

```bash
git add evaluate.py sparse_port/README.md
git commit -m "feat(sparse): batched gsm8k eval path + Phase 2 acceptance results"
```

---

## Self-Review Notes (already applied)

- **Spec coverage:** Phase 1 (attention-only batch=1) = Tasks 1-7; Phase 2 (batch>1) = Tasks 8-11. Adaptive ratio = Tasks 3 (formula) + 6 (integration). Acceptance "E2E accuracy + savings + parity" = parity tests in Tasks 4/5 + acceptance runs in Tasks 7/11 + unit tests throughout.
- **Naming consistency:** `SparseConfig`, `SparseContext`, `SparseKVCache`, `sparse_topk_filtering(_batched)`, `cosine_drift(_batched)`, `adaptive_keep_ratio(_batched)`, `apply_sparse_patch`/`remove_sparse_patch`, `sparse_generate`, `sparse_attention_forward`, `cache_state` (0/1/2) used consistently across tasks.
- **Known soft spots flagged for the implementer:** (a) exact official forward/generate signatures and the model output type must be read from the cached snapshot — Tasks 4/5 say so explicitly; (b) `tiny_model` config field names must be verified against the cached config class (Task 1 Step 9); (c) batched differing keep_ratio is quantized to one keep_num per batch (Task 9) to keep tensors rectangular.
```

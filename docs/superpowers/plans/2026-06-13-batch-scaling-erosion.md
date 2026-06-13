# Batch-Scaling FLOP-Erosion Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how the column-sparsity FLOP reduction erodes as decode batch size grows 1→2→4 on random gsm8k, and quantify the two confirmed erosion drivers (`force.any()` refresh coupling, `kr.max()` keep_num inflation) plus per-sequence drift divergence — measurement only, no change to sparse behavior.

**Architecture:** Add a per-row drift-vector stash to the attention context (pure side-effect, no behavior change), extend `scripts/flop_analysis.py` with batched runs + divergence/keep_num accumulators, run the erosion configs at B∈{1,2,4}, run 250-sample accuracy at B∈{1,2,4} via the existing `evaluate.py` batched path, and synthesize everything into `docs/batch_scaling_erosion.md`.

**Tech Stack:** Python, PyTorch (bf16 on GPU / fp32 tiny model on CPU), HuggingFace `datasets`, pytest. Spec: `docs/superpowers/specs/2026-06-13-batch-scaling-erosion-design.md`.

**Conventions (used in every command below):**
- Env python: `PY=/eic/data/n41/conda-envs/agentic-bench/bin/python`
- CPU unit tests: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/ -m "not gpu"`
- GPU runs: prefix `CUDA_VISIBLE_DEVICES=<free-gpu>` (pick an idle device with `nvidia-smi`).
- Commits: **always** `git commit --no-verify` (a commit hook hangs in this repo).
- All envs/caches/models live under `/eic/data/n41`, never `$HOME`.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `sparse_port/context.py` | per-run/per-layer mutable state | **Modify** — add `last_kr_vec`, `last_force_vec` per-layer lists; clear in `reset_block()`; compact in `compact()` |
| `sparse_port/attention.py` | sparse attention forward + drift gating | **Modify** — stash the per-row `kr`/`force` vectors in both batched drift branches (reactive `_reactive_drift_step` ~line 145; deferred SPARSE branch ~line 324) |
| `scripts/flop_analysis.py` | measured FLOP instrumentation + driver | **Modify** — divergence/keep_num accumulators, batched run driver, `--erosion-analysis` mode + report writer |
| `tests/test_batched_drift.py` | batched drift unit tests | **Modify** — add stash reset/compact tests |
| `tests/test_flop_erosion.py` | erosion-accumulator + batched-driver tests | **Create** |
| `docs/batch_scaling_erosion.md` | final results writeup | **Create** (by the run, Task 7) |

---

## Task 1: Per-row drift-vector stash (enables divergence measurement)

The per-row `kr [B]` and `force [B]` are computed inside attention's batched drift branches and then collapsed to `kr.max()` / `force.any()`. To measure divergence we must keep the vectors. This is a pure side-effect write — no control flow or output changes.

**Files:**
- Modify: `sparse_port/context.py` (init ~line 17, `reset_block` ~line 50, `compact` ~line 76)
- Modify: `sparse_port/attention.py` (`_reactive_drift_step` ~line 142-145; deferred batched branch ~line 312-324)
- Test: `tests/test_batched_drift.py`

- [ ] **Step 1: Write the failing tests** (append to `tests/test_batched_drift.py`)

```python
def test_drift_vectors_reset_block_clears():
    """reset_block() clears the per-row drift vectors back to [None]."""
    import torch
    from sparse_port.context import SparseContext
    from sparse_port.config import SparseConfig
    ctx = SparseContext(SparseConfig(dynamic=True, batched=True), num_layers=2)
    ctx.last_kr_vec[0] = torch.tensor([0.5, 0.7])
    ctx.last_force_vec[0] = torch.tensor([True, False])
    ctx.reset_block()
    assert ctx.last_kr_vec == [None, None]
    assert ctx.last_force_vec == [None, None]


def test_drift_vectors_compact_drops_rows():
    """compact() drops masked rows from the per-row drift vectors (they HAVE a batch dim,
    unlike scalar last_keep_ratio)."""
    import torch
    from sparse_port.context import SparseContext
    from sparse_port.config import SparseConfig
    ctx = SparseContext(SparseConfig(dynamic=True, batched=True), num_layers=1)
    ctx.last_kr_vec[0] = torch.tensor([0.5, 0.9, 0.3])      # [B=3]
    ctx.last_force_vec[0] = torch.tensor([False, True, False])
    ctx.compact(torch.tensor([True, False, True]))
    assert torch.equal(ctx.last_kr_vec[0], torch.tensor([0.5, 0.3]))
    assert torch.equal(ctx.last_force_vec[0], torch.tensor([False, False]))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_batched_drift.py -k "drift_vectors" -v`
Expected: FAIL — `AttributeError: 'SparseContext' object has no attribute 'last_kr_vec'`.

- [ ] **Step 3: Add the fields + reset + compact in `sparse_port/context.py`**

In `__init__`, immediately after `self.last_keep_ratio = [None] * num_layers` (line 17):

```python
        # Batched drift divergence (measurement): per-layer per-row keep ratio [B]
        # and force-dense vote [B] from the batched drift branch, BEFORE the
        # kr.max()/force.any() collapse. Pure instrumentation; never read by the
        # sparse forward. None outside batched-dynamic mode.
        self.last_kr_vec = [None] * num_layers
        self.last_force_vec = [None] * num_layers
```

In `reset_block`, after the `self.last_keep_ratio = [None] * len(self.last_keep_ratio)` line (line 50):

```python
        self.last_kr_vec = [None] * len(self.last_kr_vec)
        self.last_force_vec = [None] * len(self.last_force_vec)
```

In `compact`, after the `self.sparse_pad = [compact_rows(...)]` line (line 77) — these DO have a row dim, so they must be compacted:

```python
        self.last_kr_vec = [compact_rows(r, keep_mask) for r in self.last_kr_vec]
        self.last_force_vec = [compact_rows(r, keep_mask) for r in self.last_force_vec]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_batched_drift.py -k "drift_vectors" -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Stash the vectors in `sparse_port/attention.py` (reactive batched branch)**

In `_reactive_drift_step`, the `elif cfg.batched:` block (lines 138-145), after `kr = float(kr_t.max())` (line 145) add:

```python
        ctx.last_kr_vec[L] = kr_t.detach()
        ctx.last_force_vec[L] = force.detach()
```

- [ ] **Step 6: Stash the vectors in `sparse_port/attention.py` (deferred batched branch)**

In `sparse_attention_forward`, the `elif cfg.batched and cfg.dynamic and ...` block (lines 307-324), after `ctx.last_keep_ratio[self.layer_idx] = float(kr.max())` (line 324) add:

```python
        ctx.last_kr_vec[self.layer_idx] = kr.detach()
        ctx.last_force_vec[self.layer_idx] = force.detach()
```

- [ ] **Step 7: Run the full batched-drift + parity suite to confirm no behavior change**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_batched_drift.py tests/test_reactive_drift.py tests/test_attention_parity.py -v`
Expected: PASS (all green — the stash is a pure side-effect, parity tests must still pass).

- [ ] **Step 8: Commit**

```bash
git add sparse_port/context.py sparse_port/attention.py tests/test_batched_drift.py
git commit --no-verify -m "feat(drift): stash per-row kr/force vectors for batch-divergence measurement (no behavior change)"
```

---

## Task 2: Divergence + keep_num accumulators in `scripts/flop_analysis.py`

Add accumulator fields and accessors that turn the stashed per-row vectors into the erosion metrics: force-dense vote histogram, mean `kr` spread (`max−mean`), and average attention `keep_num`. Recording reads `ctx.last_force_vec`/`ctx.last_kr_vec` at `layer_idx == 0` (once per forward).

**Files:**
- Modify: `scripts/flop_analysis.py` (`Accum.__init__` ~line 119; new accessors after line 161; `instrumented_forward` step-counting block ~lines 212-218)
- Test: `tests/test_flop_erosion.py` (Create)

- [ ] **Step 1: Write the failing test** (create `tests/test_flop_erosion.py`)

```python
import importlib.util, pathlib
import torch

# Load scripts/flop_analysis.py as a module (it's a script, not a package member).
_spec = importlib.util.spec_from_file_location(
    "flop_analysis",
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "flop_analysis.py",
)
flop_analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flop_analysis)


def test_accum_divergence_records_votes_and_spread():
    acc = flop_analysis.Accum()
    # 2 steps: step A 1-of-3 rows force dense, kr [0.5,0.5,1.0]; step B 0-of-3, kr [0.5,0.5,0.5]
    acc.record_divergence(torch.tensor([False, False, True]), torch.tensor([0.5, 0.5, 1.0]))
    acc.record_divergence(torch.tensor([False, False, False]), torch.tensor([0.5, 0.5, 0.5]))
    assert acc.div_steps == 2
    assert acc.force_vote_hist == {0: 1, 1: 1}          # one step with 0 votes, one with 1
    # mean spread = ((1.0-0.6667) + (0.5-0.5)) / 2 ~= 0.1667
    assert abs(acc.avg_kr_spread() - ((1.0 - (2.0/3.0)) / 2.0)) < 1e-6
    assert abs(acc.avg_attn_keep() - 0.0) < 1e-9        # no keep_num recorded yet


def test_accum_attn_keep_average():
    acc = flop_analysis.Accum()
    acc.attn_keep_sum = 30
    acc.attn_keep_calls = 3
    assert abs(acc.avg_attn_keep() - 10.0) < 1e-9
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_flop_erosion.py -v`
Expected: FAIL — `AttributeError: 'Accum' object has no attribute 'record_divergence'`.

- [ ] **Step 3: Add accumulator fields + accessors in `scripts/flop_analysis.py`**

In `Accum.__init__`, after `self.mlp_sparse_keep_sum = 0` (line 119):

```python
        # --- batch-divergence instrumentation (read from ctx.last_force_vec/kr_vec) ---
        self.div_steps = 0                 # denoise steps with a recorded per-row vector
        self.force_vote_hist = {}          # {n_rows_forcing_dense: count_of_steps}
        self.kr_spread_sum = 0.0           # sum over steps of (kr.max() - kr.mean())
        self.attn_keep_sum = 0             # sum of attention keep_num over SPARSE calls
        self.attn_keep_calls = 0           # number of SPARSE attention calls counted
```

After `avg_mlp_keep_frac` (line 161), add:

```python
    def record_divergence(self, force_vec, kr_vec):
        """Record one denoise step's per-row force-dense votes and kr spread."""
        n_votes = int(force_vec.sum().item())
        self.force_vote_hist[n_votes] = self.force_vote_hist.get(n_votes, 0) + 1
        kr = kr_vec.float()
        self.kr_spread_sum += float(kr.max().item() - kr.mean().item())
        self.div_steps += 1

    def avg_kr_spread(self):
        if self.div_steps == 0:
            return 0.0
        return self.kr_spread_sum / self.div_steps

    def avg_attn_keep(self):
        if self.attn_keep_calls == 0:
            return 0.0
        return self.attn_keep_sum / self.attn_keep_calls
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_flop_erosion.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Wire recording into `instrumented_forward`**

In `instrumented_forward`, inside the `else:` denoise branch, locate the `if self.layer_idx == 0:` step-counting block (lines 212-218). Immediately AFTER that block (still inside `if self.layer_idx == 0:` scope is fine, but place it just after the block at the same indent as the `if self.layer_idx == 0:`):

```python
                    # batch-divergence: record per-row vectors once per forward (layer 0).
                    if self.layer_idx == 0 and ctx is not None:
                        fv, kv = ctx.last_force_vec[0], ctx.last_kr_vec[0]
                        if fv is not None and kv is not None:
                            acc.record_divergence(fv, kv)
                    # attention keep_num (per SPARSE call, all layers) for avg keep.
                    if cache_state == 2 and ctx is not None:
                        sk, _sv2 = ctx.sparse_cache.get(self.layer_idx)
                        if sk is not None:
                            acc.attn_keep_sum += sk.shape[-2]
                            acc.attn_keep_calls += 1
```

- [ ] **Step 6: Run the erosion + smoke suite to confirm nothing broke**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_flop_erosion.py tests/test_smoke.py -v`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add scripts/flop_analysis.py tests/test_flop_erosion.py
git commit --no-verify -m "feat(flop): batch-divergence + keep_num accumulators in flop_analysis"
```

---

## Task 3: Batched run driver in `scripts/flop_analysis.py`

`run_config` is batch=1 (one prompt per `sparse_generate` call). Add a batched variant that left-pads `batch_size` questions per forward and calls `sparse_generate(..., attention_mask=...)` with `cfg.batched=True`, mirroring `evaluate.py:224-257`. Reuse `evaluate.left_pad` to stay DRY.

**Files:**
- Modify: `scripts/flop_analysis.py` (after `run_config`, line 383)
- Test: `tests/test_flop_erosion.py`

- [ ] **Step 1: Write the failing test** (append to `tests/test_flop_erosion.py`)

```python
import pytest


@pytest.mark.gpu
def test_run_config_batched_populates_divergence():
    """B=2 erosion run on the real model populates the divergence accumulators sanely:
    force-vote histogram sums to div_steps, kr spread >= 0, keep_num counted."""
    import torch
    from sparse_port.loader import load_model
    from sparse_port.config import SparseConfig

    model, tok = load_model(device="cuda", dtype=torch.bfloat16)
    set_accum = flop_analysis.install_instrumentation()
    cfg = SparseConfig(enabled=True, keep_ratio=-1.0, dynamic=True, tau=0.9,
                       base_ratio=0.5, fixed_update=8, per_head=True, pool_kernel_size=3,
                       batched=True, mlp_sparse=True, reactive_drift=True)

    class _Args:
        block_length = 8; max_new_tokens = 64; threshold = 0.9; batch_size = 2
    qs = flop_analysis.load_gsm8k(4)
    acc = flop_analysis.run_config_batched(model, tok, qs, cfg, set_accum, _Args())

    assert acc.div_steps > 0
    assert sum(acc.force_vote_hist.values()) == acc.div_steps
    assert acc.avg_kr_spread() >= 0.0
    assert acc.attn_keep_calls > 0
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `CUDA_VISIBLE_DEVICES=<free-gpu> $PY -m pytest tests/test_flop_erosion.py -k batched -v`
Expected: FAIL — `AttributeError: module 'flop_analysis' has no attribute 'run_config_batched'`.

- [ ] **Step 3: Implement `run_config_batched`** (insert after `run_config`, line 383 in `scripts/flop_analysis.py`)

```python
def run_config_batched(model, tokenizer, questions, cfg, set_accum, args):
    """Batched FLOP run: left-pad `args.batch_size` questions per forward and call
    sparse_generate with an attention_mask (mirrors evaluate.py batched path). cfg must
    have batched=True. Accumulates into one Accum across all chunks."""
    import torch
    from sparse_port.generate import sparse_generate
    from evaluate import left_pad
    acc = Accum()
    set_accum(acc)
    n_tok = max(args.block_length, (args.max_new_tokens // args.block_length) * args.block_length)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    t0 = time.time()
    for start in range(0, len(questions), args.batch_size):
        chunk = questions[start:start + args.batch_size]
        seqs = []
        for q in chunk:
            messages = [{"role": "user", "content": q}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            seqs.append(tokenizer(prompt, return_tensors="pt").input_ids[0])
        batch_ids, attn_mask = left_pad(seqs, pad_id)
        batch_ids = batch_ids.to(model.device)
        attn_mask = attn_mask.to(model.device)
        with torch.no_grad():
            sparse_generate(
                model, batch_ids, cfg,
                max_new_tokens=n_tok, block_length=args.block_length,
                threshold=args.threshold, eos_token_id=tokenizer.eos_token_id,
                attention_mask=attn_mask,
            )
    set_accum(None)
    acc.elapsed = time.time() - t0
    return acc
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `CUDA_VISIBLE_DEVICES=<free-gpu> $PY -m pytest tests/test_flop_erosion.py -k batched -v`
Expected: PASS (1 passed). (Loads the 8B model; allow a few minutes.)

- [ ] **Step 5: Commit**

```bash
git add scripts/flop_analysis.py tests/test_flop_erosion.py
git commit --no-verify -m "feat(flop): batched run driver (left-padded, per-seq columns) for erosion study"
```

---

## Task 4: Erosion config + `--erosion-analysis` report mode

Add the fixed erosion config (the established best: adaptive attention + reactive drift + adaptive MLP) and an `--erosion-analysis` mode that sweeps `--erosion-batches` (default `1,2,4`), runs `run_config_batched` at each, and writes a markdown table to `--erosion-out`.

**Files:**
- Modify: `scripts/flop_analysis.py` (`build_erosion_config` after `build_adaptive_mlp_configs` line 350; arg parsing in `main` ~line 698; dispatch in `main` ~line 718)
- Test: `tests/test_flop_erosion.py`

- [ ] **Step 1: Write the failing test** (append to `tests/test_flop_erosion.py`)

```python
def test_build_erosion_config_is_adaptive_reactive_mlp():
    cfg = flop_analysis.build_erosion_config()
    assert cfg.enabled and cfg.dynamic and cfg.batched
    assert cfg.keep_ratio == -1.0 and cfg.tau == 0.9 and cfg.base_ratio == 0.5
    assert cfg.mlp_sparse and cfg.reactive_drift
    assert cfg.fixed_update == 8 and cfg.per_head and cfg.pool_kernel_size == 3


def test_render_erosion_table_has_one_row_per_batch():
    rows = [
        {"batch": 1, "pct_sparse": 60.0, "attn_ratio": 0.77, "mlp_ratio": 0.74,
         "total_reduction": 21.0, "avg_attn_keep": 90.0, "avg_mlp_keep": 0.55,
         "avg_kr_spread": 0.0, "force_vote_hist": {0: 100}, "div_steps": 100},
        {"batch": 2, "pct_sparse": 50.0, "attn_ratio": 0.80, "mlp_ratio": 0.78,
         "total_reduction": 17.0, "avg_attn_keep": 95.0, "avg_mlp_keep": 0.58,
         "avg_kr_spread": 0.05, "force_vote_hist": {0: 60, 1: 40}, "div_steps": 100},
    ]
    md = flop_analysis.render_erosion_table(rows)
    assert "| 1 |" in md and "| 2 |" in md
    assert "%SPARSE" in md
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_flop_erosion.py -k "erosion_config or erosion_table" -v`
Expected: FAIL — `AttributeError: module 'flop_analysis' has no attribute 'build_erosion_config'`.

- [ ] **Step 3: Add `build_erosion_config` + `render_erosion_table`** (after `build_adaptive_mlp_configs`, line 350)

```python
def build_erosion_config():
    """The fixed erosion-study config: adaptive attention + reactive drift + adaptive MLP,
    batched. Identical to the batch=1 best-config runs; only batch size varies."""
    from sparse_port.config import SparseConfig
    return SparseConfig(enabled=True, keep_ratio=-1.0, dynamic=True, tau=0.9,
                        base_ratio=0.5, fixed_update=8, per_head=True, pool_kernel_size=3,
                        batched=True, mlp_sparse=True, reactive_drift=True)


def render_erosion_table(rows):
    """Render the per-batch erosion rows (list of dicts) as a markdown table."""
    L = ["# Batch-Scaling FLOP-Erosion — Measured\n",
         "Config: adaptive attention (tau=0.9, base_ratio=0.5) + reactive drift + adaptive "
         "delta-cache MLP, batched per-sequence column selection. Random gsm8k prompts, "
         "left-padded. Only batch size varies.\n",
         "| batch | %SPARSE | attn FLOP ratio | MLP FLOP ratio | total reduction % | "
         "avg attn keep_num | avg MLP keep frac | avg kr spread | force-vote hist |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(
            f"| {r['batch']} | {r['pct_sparse']:.1f} | {r['attn_ratio']:.3f} | "
            f"{r['mlp_ratio']:.3f} | {r['total_reduction']:.1f} | {r['avg_attn_keep']:.1f} | "
            f"{r['avg_mlp_keep']:.3f} | {r['avg_kr_spread']:.4f} | {r['force_vote_hist']} |"
        )
    L.append("\n**force-vote hist** = {n_rows_forcing_dense: step_count} per denoise step; "
             "a mass at n>0 with n<batch is the `force.any()` over-refresh tax. **avg kr "
             "spread** = mean(kr.max − kr.mean); >0 is the `kr.max()` keep_num inflation tax.\n")
    return "\n".join(L)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/test_flop_erosion.py -k "erosion_config or erosion_table" -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Add CLI flags + dispatch in `main`**

In `main`, after the `--adaptive-mlp-out` argument (line 698):

```python
    p.add_argument("--erosion-analysis", action="store_true",
                   help="Batch-scaling FLOP-erosion sweep (adaptive+reactive+MLP at each "
                        "batch size). Writes --erosion-out.")
    p.add_argument("--erosion-batches", default="1,2,4",
                   help="Comma-separated batch sizes for --erosion-analysis.")
    p.add_argument("--erosion-out", default="docs/batch_scaling_erosion.md")
```

Then in `main`, after the model is loaded and `configs = build_configs()` (line 718), add an early-dispatch block that runs the erosion sweep and returns (so it doesn't fall through to the default analysis). The per-layer dense-baseline FLOP for the `total_reduction` figure reuses the existing analytic helper `per_layer_flops(kv_len)` at the measured avg prefix; compute total reduction as the MLP+attention matmul-weighted blend already used by the adaptive-MLP report (reuse the same arithmetic the file uses near line 575-680). Concretely:

```python
    if args.erosion_analysis:
        import torch
        cfg = build_erosion_config()
        batches = [int(b) for b in args.erosion_batches.split(",")]
        questions = load_gsm8k(args.limit)

        class _A:
            block_length = args.block_length
            max_new_tokens = args.max_new_tokens
            threshold = args.threshold
        rows = []
        for B in batches:
            _A.batch_size = B
            acc = (run_config_batched(model, tokenizer, questions, cfg, set_accum, _A)
                   if B > 1 else run_config(model, tokenizer, questions, cfg, set_accum, _A))
            attn_ratio = acc.realized_ratio()
            mlp_ratio = acc.mlp_realized_ratio()
            # total-model matmul reduction: weight attention-kv term and MLP term by their
            # dense per-layer FLOP shares at the measured avg prefix (same blend as the
            # adaptive-MLP report). kv-term share is small (~0.6-0.76%), MLP ~80%.
            comp = per_layer_flops(int(acc.avg_prefix()) + args.block_length)
            kv_term = comp["attn_kv"]    # scores + av (the kv_len-dependent term)
            mlp_term = comp["mlp"]
            total = comp["total"]
            reduction = 100.0 * (
                (kv_term * (1 - attn_ratio) + mlp_term * (1 - mlp_ratio)) / total)
            rows.append({
                "batch": B, "pct_sparse": acc.pct_sparse(),
                "attn_ratio": attn_ratio, "mlp_ratio": mlp_ratio,
                "total_reduction": reduction, "avg_attn_keep": acc.avg_attn_keep(),
                "avg_mlp_keep": acc.avg_mlp_keep_frac(),
                "avg_kr_spread": acc.avg_kr_spread(),
                "force_vote_hist": acc.force_vote_hist, "div_steps": acc.div_steps,
            })
            print(f"[erosion] B={B}: %SPARSE={acc.pct_sparse():.1f} "
                  f"attn={attn_ratio:.3f} mlp={mlp_ratio:.3f} "
                  f"reduction={reduction:.1f}% kr_spread={acc.avg_kr_spread():.4f} "
                  f"hist={acc.force_vote_hist}", flush=True)
        with open(args.erosion_out, "w") as fh:
            fh.write(render_erosion_table(rows))
        print(f"[erosion] wrote {args.erosion_out}", flush=True)
        return
```

> IMPLEMENTER NOTE: `per_layer_flops(kv_len)` (lines 56-67) returns the dict
> `dict(qkv_proj, scores, av, out_proj, mlp, attn_kv, total)` where `attn_kv == scores + av`
> is the kv_len-dependent term. The blend above uses `attn_kv`, `mlp`, `total` — these are the
> real keys; do not rename them.

- [ ] **Step 6: Smoke-test the mode end-to-end on a tiny limit (GPU)**

Run: `CUDA_VISIBLE_DEVICES=<free-gpu> $PY scripts/flop_analysis.py --erosion-analysis --erosion-batches 1,2 --limit 4 --max-new-tokens 64 --block-length 8 --threshold 0.9 --erosion-out /tmp/erosion_smoke.md`
Expected: prints two `[erosion] B=...` lines and `wrote /tmp/erosion_smoke.md`; the file contains a 2-row table. (Sanity only — limit 4 is not the real measurement.)

- [ ] **Step 7: Commit**

```bash
git add scripts/flop_analysis.py tests/test_flop_erosion.py
git commit --no-verify -m "feat(flop): --erosion-analysis sweep mode + erosion config + table renderer"
```

---

## Task 5: Run the FLOP-erosion measurement (B=1,2,4, ~32 problems)

Structural metrics stabilize fast; ~32 problems suffices. This produces the FLOP/%SPARSE/keep_num/divergence half of the study.

**Files:**
- Produces: `docs/batch_scaling_erosion.md` (overwritten by Task 7 with the full writeup; this run produces the raw FLOP table)

- [ ] **Step 1: Pick a free GPU**

Run: `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader`
Expected: choose an index with low memory use as `<free-gpu>`.

- [ ] **Step 2: Run the erosion sweep**

Run:
```bash
CUDA_VISIBLE_DEVICES=<free-gpu> $PY scripts/flop_analysis.py --erosion-analysis \
    --erosion-batches 1,2,4 --limit 32 --max-new-tokens 512 --block-length 8 \
    --threshold 0.9 --erosion-out docs/batch_scaling_erosion_flop.md
```
Expected: three `[erosion] B=1/2/4` lines; `%SPARSE` should be non-increasing and `total_reduction` non-increasing as B grows (the erosion); `kr_spread` and the `force_vote_hist` n>0 mass should grow with B. File `docs/batch_scaling_erosion_flop.md` written.

- [ ] **Step 3: Capture the numbers**

Read `docs/batch_scaling_erosion_flop.md` and record the per-B row values (you will fold these into the Task 7 writeup). Note explicitly whether %SPARSE decayed (driver a confirmed) and whether avg_attn_keep / kr_spread rose with B (driver b confirmed).

- [ ] **Step 4: Commit the raw FLOP table**

```bash
git add docs/batch_scaling_erosion_flop.md
git commit --no-verify -m "data(erosion): measured FLOP/%SPARSE/keep_num/divergence at B=1,2,4 (32 problems)"
```

---

## Task 6: Run the accuracy measurement (B=1,2,4, 250 problems)

Uses the existing `evaluate.py` batched path — no new code. 250 samples for comparability to the prior batch=1 runs.

- [ ] **Step 1: Run accuracy at B=1 (baseline, sanity vs prior 250-run)**

Run:
```bash
CUDA_VISIBLE_DEVICES=<free-gpu> $PY evaluate.py --task gsm8k --limit 250 \
    --sparse --sparse-batch --batch-size 1 --keep-ratio -1 --dynamic --base-ratio 0.5 \
    --tau 0.9 --mlp-sparse --reactive-drift --block-length 8 --threshold 0.9 \
    2>&1 | tee /tmp/acc_b1.log
```
Expected: prints a final accuracy; should land near the prior reactive-adaptive 250-run (~90–91%). Record the accuracy.

- [ ] **Step 2: Run accuracy at B=2**

Run: same command with `--batch-size 2`, `tee /tmp/acc_b2.log`.
Expected: a final accuracy; record it. (May differ from B=1 within sampling noise — that's a result, not a bug.)

- [ ] **Step 3: Run accuracy at B=4**

Run: same command with `--batch-size 4`, `tee /tmp/acc_b4.log`.
Expected: a final accuracy; record it.

- [ ] **Step 4: Record the three accuracies** (B=1/2/4) with their avg_nfe/TPS if printed, for the Task 7 table. No commit (logs are in /tmp; numbers go into the writeup).

---

## Task 7: Synthesize `docs/batch_scaling_erosion.md` + update rollover/memory

Combine the FLOP/divergence table (Task 5) and the accuracy numbers (Task 6) into the final writeup, with an explicit confirm/refute of the two drivers and the go/no-go signal for per-row attention.

**Files:**
- Create: `docs/batch_scaling_erosion.md`
- Modify: `docs/SESSION_ROLLOVER.md` (results + next-task status), memory `MEMORY.md` + the project memory file.

- [ ] **Step 1: Write `docs/batch_scaling_erosion.md`** containing, with the REAL measured numbers (no placeholders):
  - The per-B table: %SPARSE, attn/MLP/total FLOP reduction, avg attn keep_num, avg MLP keep frac, avg kr spread, force-vote histogram (from `docs/batch_scaling_erosion_flop.md`).
  - The accuracy row per B (from Task 6 logs).
  - **Driver confirm/refute:** state whether %SPARSE decayed with B (driver a: `force.any()`), and whether avg_attn_keep / kr_spread rose with B (driver b: `kr.max()`), with the numbers.
  - **Divergence finding:** the force-vote histogram interpretation — how often only a minority of rows forced a whole-batch refresh (the over-refresh tax magnitude).
  - **Go/no-go for per-row attention:** if divergence is small → consensus is fine, varlen not worth it; if large → next phase is attention-varlen + per-row force-dense, MLP stays consensus+delta (cite the spec's Future directions).
  - Honest caveats: gsm8k-only, structural metrics at 32 problems, matmul-only FLOP, no wall-clock.

- [ ] **Step 2: Update `docs/SESSION_ROLLOVER.md`** — mark the batch-scaling study DONE with the headline erosion numbers, and set the next open task (per-row attention varlen, if warranted by the divergence finding).

- [ ] **Step 3: Update memory** — add a one-line pointer in `/nethome/n41/.claude/projects/-research-data-transfer-data-n41-Nemotron-Labs-Diffusion/memory/MEMORY.md` and a project memory file `batch-scaling-erosion.md` summarizing the result and the attention-vs-MLP asymmetry conclusion.

- [ ] **Step 4: Run the full test suite to confirm green**

Run: `CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/ -m "not gpu" -q`
Expected: all CPU tests pass (the new stash + accumulator + config/table tests included).

- [ ] **Step 5: Commit**

```bash
git add docs/batch_scaling_erosion.md docs/SESSION_ROLLOVER.md
git commit --no-verify -m "docs(erosion): batch-scaling FLOP-erosion results + driver confirm/refute + per-row-attention go/no-go"
```

---

## Self-Review (completed during authoring)

**Spec coverage:** %SPARSE/FLOP/keep_num → Tasks 2,4,5; per-seq divergence → Tasks 1,2,5; accuracy 250 → Task 6; the confirmed `force.any()`/`kr.max()` drivers → measured in Tasks 2,5 and concluded in Task 7; Future-directions asymmetry → cited in Task 7. All five measured quantities and both drivers are covered.

**Placeholder scan:** none — every code step has complete code; the one explicit IMPLEMENTER NOTE (verify `per_layer_flops` key names) is a guard against inventing keys, not a deferred placeholder.

**Type consistency:** `record_divergence(force_vec, kr_vec)`, `avg_kr_spread()`, `avg_attn_keep()`, `force_vote_hist`, `div_steps`, `attn_keep_sum/calls`, `run_config_batched(model, tokenizer, questions, cfg, set_accum, args)`, `build_erosion_config()`, `render_erosion_table(rows)` are named identically across Tasks 1–7. Stash fields `last_kr_vec`/`last_force_vec` match between context.py and attention.py.

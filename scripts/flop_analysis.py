"""Measured FLOP-reduction analysis for the attention column-sparsity port.

Two parts:

  Part A (analytic): per-decoder-layer FLOP budget, with the 2x multiply-add
  convention, split into the kv_len-dependent attention term (QK^T + Attn.V) vs
  the q_len-only terms (QKV proj, out proj, SwiGLU MLP). Only the kv-dependent
  term is reduced by COLUMN sparsity. Reported as a function of kv_len.

  Part B (measured): instruments the real model. We wrap the patched sparse
  attention forward (the SAME function `sparse_port.patch` binds onto every
  attention module) so that on every DENOISE attention call we record the real
  attended key length:
      * SPARSE step  (cache_state 2): kv = len(sparse_prefix) + block
      * FILTER step  (cache_state 1): kv = len(full_prefix)   + block  (runs dense)
      * dense config (cache_state 0): kv = len(full_prefix)   + block
  and, in lockstep, the dense-equivalent length (full_prefix + block) that the
  attention would use with NO pruning. The realized attention-score+AV FLOP
  ratio is then  sum(q*kv_sparse) / sum(q*kv_dense)  over all denoise calls.

  A "denoise" attention call is identified by use_cache=False (the inner
  block-diffusion steps); the causal prefill and post-block KV refresh
  (use_cache=True) are identical across configs and are excluded from the ratio
  (they carry no sparsity), but we report them separately for transparency.

Assumptions / scope:
  * Counts only the dominant per-layer matmuls (QKV proj, QK^T, Attn.V, out
    proj, SwiGLU gate/up/down). Ignores embedding lookup, RMSNorm, rotary,
    softmax, residual adds and the final lm-head -- all negligible or shared.
  * 2x multiply-add FLOP convention throughout.
  * GQA: QK^T / Attn.V cost scales with n_q_heads (keys are repeated to n_q).

Usage:
  CUDA_VISIBLE_DEVICES=5 python scripts/flop_analysis.py --limit 10 \
      --max-new-tokens 256 --block-length 8 --threshold 0.9 \
      --out docs/flop_analysis.md
"""
import argparse
import json
import sys
import time

# --- Model dims (Nemotron-Labs-Diffusion-8B) --------------------------------
HIDDEN = 4096
LAYERS = 34
N_Q_HEADS = 32
N_KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE = 14336
VOCAB = 131072


# --- Part A: analytic per-layer FLOP budget (per query token, q_len = 1) -----
def per_layer_flops(kv_len, q_len=1):
    """Per-decoder-layer FLOPs (2x MAC convention) for q_len queries attending to
    kv_len keys. Returns a dict of the component terms."""
    q_dim = N_Q_HEADS * HEAD_DIM
    kv_dim = N_KV_HEADS * HEAD_DIM
    qkv_proj = 2 * q_len * HIDDEN * (q_dim + 2 * kv_dim)
    scores = 2 * N_Q_HEADS * q_len * kv_len * HEAD_DIM   # QK^T
    av = 2 * N_Q_HEADS * q_len * kv_len * HEAD_DIM       # Attn.V
    out_proj = 2 * q_len * q_dim * HIDDEN
    mlp = 2 * q_len * HIDDEN * INTERMEDIATE * 3          # gate, up, down
    attn_kv = scores + av                                # kv_len-dependent term
    total = qkv_proj + attn_kv + out_proj + mlp
    return dict(qkv_proj=qkv_proj, scores=scores, av=av, out_proj=out_proj,
                mlp=mlp, attn_kv=attn_kv, total=total)


def flop_split(kv_len):
    """Fractional split of a layer's FLOPs at a given kv_len."""
    f = per_layer_flops(kv_len)
    t = f["total"]
    return dict(
        kv_len=kv_len,
        attn_kv_frac=f["attn_kv"] / t,
        qkv_out_frac=(f["qkv_proj"] + f["out_proj"]) / t,
        mlp_frac=f["mlp"] / t,
    )


# --- Part B: instrumentation -------------------------------------------------
class Accum:
    """Per-config accumulator over denoise attention calls (all layers/steps/problems)."""

    def __init__(self):
        self.q_kv_sparse = 0      # sum q_len * kv_attended  (realized)
        self.q_kv_dense = 0       # sum q_len * kv_dense-equivalent (no pruning)
        self.denoise_calls = 0    # per-layer denoise attention calls
        self.prefix_sum = 0       # sum of full-prefix lengths over denoise calls
        # REALIZED denoise attention calls by the state that actually ran (eff_cs), over
        # ALL layers. Their sum == denoise_calls. %SPARSE = sparse/(sparse+filter+dense).
        self.sparse_steps = 0     # ran the sparse (kept-prefix) path  (eff_cs == 2)
        self.filter_steps = 0     # ran dense + rebuilt sparse prefix  (eff_cs == 1)
        self.dense_steps = 0      # dense passthrough                  (eff_cs == 0)
        # context (prefill + refresh) attention, for transparency
        self.ctx_q_kv = 0
        self.ctx_calls = 0
        # --- MLP delta-cache instrumentation (denoise steps only, cache_state 1/2) ---
        # Realized vs dense-equivalent MLP matmul work, in "neuron-token" units
        # (tokens * kept_neurons). The constant 2*3*hidden factor cancels in the ratio,
        # so we accumulate tokens*neurons and report realized/dense.
        self.mlp_realized = 0     # sum tokens * kept_neurons (FILTER: full I; SPARSE: k)
        self.mlp_dense = 0        # sum tokens * I              (dense-equivalent)
        self.mlp_sparse_steps = 0
        self.mlp_filter_steps = 0
        self.mlp_dense_steps = 0  # cs==0 denoise (dense MLP config) -- usually 0
        # MLP context calls (prefill + post-block refresh, cache_state 0): excluded
        # from the denoise ratio (one-time / shared), tracked for transparency.
        self.mlp_ctx_tokens = 0
        self.mlp_ctx_calls = 0
        # --- adaptive-MLP extras (all-layer, not just layer 0) ---------------------
        # For adaptive MLP the kept-neuron count k varies per step (it follows
        # attention's per-step ratio), and in reactive mode each layer decides its own
        # FILTER/SPARSE state. We accumulate over ALL layer calls so %SPARSE and the
        # effective keep fraction reflect every layer, not just layer 0.
        self.mlp_sparse_calls = 0       # cs==2 with a valid cached idx (real delta path)
        self.mlp_filter_calls = 0       # cs==1 (full dense rebuild)
        self.mlp_dense_calls = 0        # cs==2 but no idx yet (dense fallback)
        self.mlp_sparse_keep_sum = 0    # sum of kept-neuron count k over SPARSE calls
        # --- batch-divergence instrumentation (read from ctx.last_force_vec/kr_vec) ---
        self.div_steps = 0                 # denoise steps with a recorded per-row vector
        self.force_vote_hist = {}          # {n_rows_forcing_dense: count_of_steps}
        self.kr_spread_sum = 0.0           # sum over steps of (kr.max() - kr.mean())
        self.attn_keep_sum = 0             # sum of attention keep_num over SPARSE calls
        self.attn_keep_calls = 0           # number of SPARSE attention calls counted

    def avg_prefix(self):
        return self.prefix_sum / max(self.denoise_calls, 1)

    def realized_ratio(self):
        return self.q_kv_sparse / max(self.q_kv_dense, 1)

    def total_denoise_steps(self):
        return self.sparse_steps + self.filter_steps + self.dense_steps

    def pct_sparse(self):
        """Realized %SPARSE: fraction of denoise attention calls that ACTUALLY ran the
        sparse path (eff_cs == 2), over all layers. Reflects reactive force-dense; this is
        the objective 'what fraction was sparse', not the loop's scheduled cadence."""
        denom = self.total_denoise_steps()
        return 100.0 * self.sparse_steps / max(denom, 1)

    # --- MLP accessors ---
    def mlp_realized_ratio(self):
        """Realized MLP matmul ratio over denoise steps (1.0 == full dense)."""
        if self.mlp_dense == 0:
            return 1.0
        return self.mlp_realized / self.mlp_dense

    def mlp_total_denoise_steps(self):
        return self.mlp_sparse_steps + self.mlp_filter_steps + self.mlp_dense_steps

    def mlp_pct_sparse(self):
        denom = self.mlp_total_denoise_steps()
        return 100.0 * self.mlp_sparse_steps / max(denom, 1)

    # --- adaptive-MLP all-layer accessors ---
    def mlp_total_denoise_calls(self):
        return self.mlp_sparse_calls + self.mlp_filter_calls + self.mlp_dense_calls

    def mlp_pct_sparse_calls(self):
        denom = self.mlp_total_denoise_calls()
        return 100.0 * self.mlp_sparse_calls / max(denom, 1)

    def avg_mlp_keep_frac(self):
        """Average kept-neuron fraction k/I over all SPARSE delta-path calls (the
        effective MLP keep ratio, since the adaptive ratio varies per step)."""
        if self.mlp_sparse_calls == 0:
            return float("nan")
        return (self.mlp_sparse_keep_sum / self.mlp_sparse_calls) / INTERMEDIATE

    def record_divergence(self, force_vec, kr_vec):
        """Record one denoise step's per-row force-dense votes and kr spread."""
        n_votes = int(force_vec.sum().item())
        self.force_vote_hist[n_votes] = self.force_vote_hist.get(n_votes, 0) + 1
        kr = kr_vec.float()
        self.kr_spread_sum += float((kr.max() - kr.mean()).item())
        self.div_steps += 1

    def avg_kr_spread(self):
        if self.div_steps == 0:
            return 0.0
        return self.kr_spread_sum / self.div_steps

    def force_dense_share(self):
        """Fraction of DRIFT-MEASURED steps (div_steps) with >=1 row voting dense.
        Denominator is div_steps, NOT total_denoise_steps() -- this is a divergence
        diagnostic over the steps that computed drift, and is deliberately NOT
        1 - pct_sparse/100 (votes are per-row intents, not realized cache states)."""
        if self.div_steps == 0:
            return 0.0
        forcing = sum(c for n, c in self.force_vote_hist.items() if n > 0)
        return 100.0 * forcing / self.div_steps

    def avg_attn_keep(self):
        """Average attention keep_num over SPARSE calls — a raw sparse-prefix TOKEN
        COUNT (not a fraction; contrast avg_mlp_keep_frac which is k/I)."""
        if self.attn_keep_calls == 0:
            return 0.0
        return self.attn_keep_sum / self.attn_keep_calls


def install_instrumentation():
    """Replace the name `sparse_attention_forward` in `sparse_port.patch` with a
    recording wrapper. `apply_sparse_patch` binds whatever that name points to onto
    every attention module, so swapping it here makes every attention call flow
    through the wrapper, which records then delegates to the real forward.

    Returns a callable returning the *current* live Accum (settable via the
    returned `set_accum`)."""
    import sparse_port.patch as patch_mod
    import sparse_port.attention as attn_mod
    import sparse_port.mlp as mlp_mod
    from sparse_port.attention import _read_prefix

    real_forward = attn_mod.sparse_attention_forward
    state = {"acc": None}

    def set_accum(acc):
        state["acc"] = acc

    def _realized_cache_state(ctx, layer_idx):
        """The state attention ACTUALLY executed this call (== what sparse_attention_forward
        and the MLP use): in reactive mode each layer follows its own layer_cache_state[L]
        (drift can force dense same-step); otherwise the loop-scheduled ctx.cache_state.
        MUST be read AFTER real_forward -- reactive sets layer_cache_state inside it."""
        if ctx is None:
            return 0
        if (ctx.cfg.reactive_drift and ctx.cfg.dynamic and ctx.cache_state != 0
                and ctx.layer_cache_state[layer_idx] is not None):
            return ctx.layer_cache_state[layer_idx]
        return ctx.cache_state

    def instrumented_forward(self, hidden_states, position_embeddings, attention_mask,
                             past_key_values=None, cache_position=None, use_cache=False,
                             **kwargs):
        q_len = hidden_states.shape[1]

        out = real_forward(
            self, hidden_states, position_embeddings, attention_mask,
            past_key_values=past_key_values, cache_position=cache_position,
            use_cache=use_cache, **kwargs,
        )

        # All accounting happens AFTER real_forward so we read the REALIZED per-layer state
        # (reactive force-dense is decided inside the forward, in layer_cache_state). Denoise
        # steps don't append to past_key_values (use_cache=False), so the committed prefix is
        # unchanged across the call and is safe to read here.
        acc = state["acc"]
        if acc is not None:
            try:
                ctx = getattr(self, "_sparse_ctx", None)
                old_k, _ = _read_prefix(past_key_values, self.layer_idx)
                full_prefix = old_k.shape[-2] if old_k is not None else 0
                kv_dense = full_prefix + q_len

                if use_cache:
                    # prefill / post-block causal refresh: identical across configs.
                    acc.ctx_q_kv += q_len * kv_dense
                    acc.ctx_calls += 1
                else:
                    # Denoise step. cs = the state attention REALLY ran (not the schedule).
                    cs = _realized_cache_state(ctx, self.layer_idx)
                    sparse_prefix = full_prefix          # FILTER/dense attend the full prefix
                    sk = None
                    if cs == 2 and ctx is not None:      # SPARSE: attended the kept prefix
                        sk, _sv = ctx.sparse_cache.get(self.layer_idx)
                        if sk is not None:
                            sparse_prefix = sk.shape[-2]
                    acc.q_kv_sparse += q_len * (sparse_prefix + q_len)
                    acc.q_kv_dense += q_len * kv_dense
                    acc.denoise_calls += 1
                    acc.prefix_sum += full_prefix
                    # %SPARSE = fraction of denoise attention calls that REALLY ran sparse,
                    # over ALL layers (in reactive mode layers diverge, so per-call is the
                    # only objective count -- a per-layer-0 count would misrepresent the rest).
                    if cs == 2:
                        acc.sparse_steps += 1
                    elif cs == 1:
                        acc.filter_steps += 1
                    else:
                        acc.dense_steps += 1
                    if cs == 2 and sk is not None:
                        acc.attn_keep_sum += sk.shape[-2]
                        acc.attn_keep_calls += 1

                    # Batch-divergence (per-row drift vectors), recorded once per forward at
                    # layer 0. Read post-forward (fresh) -> no one-step lag, every drift step
                    # counted. Denominator is `div_steps` (drift-MEASURED steps), a DIFFERENT
                    # population from the realized-step count above -- reported separately.
                    if self.layer_idx == 0 and ctx is not None:
                        fv, kv = ctx.last_force_vec[0], ctx.last_kr_vec[0]
                        if fv is not None and kv is not None:
                            acc.record_divergence(fv, kv)
            except Exception as e:   # never let instrumentation break a run
                sys.stderr.write(f"[instrument] {e!r}\n")

        return out

    patch_mod.sparse_attention_forward = instrumented_forward

    # --- MLP delta-cache instrumentation ---------------------------------------
    # `apply_sparse_patch` binds `patch_mod.sparse_mlp_forward` onto each MLP module
    # (only when cfg.mlp_sparse). Swap that name for a recording wrapper that reads
    # the SAME SparseContext the MLP sees: cache_state (0 dense/prefill/refresh,
    # 1 FILTER=full, 2 SPARSE=kept-only) and the realized kept-neuron count from
    # ctx.mlp_idx[layer]. Delegates to the real sparse MLP forward unchanged.
    real_mlp_forward = mlp_mod.sparse_mlp_forward

    def instrumented_mlp_forward(self, x):
        acc = state["acc"]
        if acc is not None:
            try:
                ctx = getattr(self, "_sparse_ctx", None)
                L = self.layer_idx
                enabled = (ctx is not None and ctx.cfg.enabled and ctx.cfg.mlp_sparse)
                # Resolve the EFFECTIVE per-layer cache_state EXACTLY as sparse_mlp_forward
                # does: in reactive mode (cfg.reactive_drift & dynamic, on a denoise step)
                # each layer follows its own ctx.layer_cache_state[L]; otherwise the
                # loop-scheduled shared ctx.cache_state. This is what makes the reactive
                # measurement correct (layers diverge), and is byte-identical to the old
                # path for the deferred configs (falls through to ctx.cache_state).
                if ctx is None:
                    cs = 0
                elif (ctx.cfg.reactive_drift and ctx.cfg.dynamic
                      and ctx.cache_state != 0 and ctx.layer_cache_state[L] is not None):
                    cs = ctx.layer_cache_state[L]
                else:
                    cs = ctx.cache_state
                tokens = x.shape[0] * x.shape[1]
                I = INTERMEDIATE
                if not enabled or cs == 0:
                    # prefill / post-block causal refresh, or dense MLP config:
                    # full dense, identical across configs -> context (excluded from
                    # the denoise ratio).
                    acc.mlp_ctx_tokens += tokens
                    acc.mlp_ctx_calls += 1
                elif cs == 1:        # FILTER: full dense 3-projection MLP + recache.
                    acc.mlp_realized += tokens * I
                    acc.mlp_dense += tokens * I
                    acc.mlp_filter_calls += 1
                    if L == 0:
                        acc.mlp_filter_steps += 1
                else:                # cs == 2: SPARSE delta path (kept neurons only).
                    idx = ctx.mlp_idx[L]
                    k = idx.shape[0] if idx is not None else I   # no filter yet -> dense
                    acc.mlp_realized += tokens * k
                    acc.mlp_dense += tokens * I
                    if idx is not None:
                        acc.mlp_sparse_calls += 1
                        acc.mlp_sparse_keep_sum += k
                    else:
                        acc.mlp_dense_calls += 1
                    if L == 0:
                        if idx is not None:
                            acc.mlp_sparse_steps += 1
                        else:
                            acc.mlp_dense_steps += 1
            except Exception as e:
                sys.stderr.write(f"[instrument-mlp] {e!r}\n")
        return real_mlp_forward(self, x)

    patch_mod.sparse_mlp_forward = instrumented_mlp_forward
    return set_accum


# --- Driver ------------------------------------------------------------------
def build_configs():
    from sparse_port.config import SparseConfig
    return {
        "dense":    SparseConfig(enabled=False),
        "static-0.5": SparseConfig(enabled=True, keep_ratio=0.5, dynamic=False,
                                   fixed_update=8, per_head=True, pool_kernel_size=3),
        "adaptive": SparseConfig(enabled=True, keep_ratio=-1.0, dynamic=True, tau=0.9,
                                 base_ratio=0.5, fixed_update=8, per_head=True,
                                 pool_kernel_size=3),
    }


def build_mlp_configs():
    """Configs for the delta-cache MLP analysis: attention adaptive throughout, with
    MLP delta-cache off / keep 0.5 / keep 0.7. `dense` gives the no-pruning avg-kv
    baseline (its MLP runs dense, so it yields no MLP-denoise data, ratio 1.0)."""
    from sparse_port.config import SparseConfig

    def adaptive(**kw):
        base = dict(enabled=True, keep_ratio=-1.0, dynamic=True, tau=0.9,
                    base_ratio=0.5, fixed_update=8, per_head=True, pool_kernel_size=3)
        base.update(kw)
        return SparseConfig(**base)

    return {
        "dense":            SparseConfig(enabled=False),
        "adaptive":         adaptive(),
        "adaptive+mlp0.5":  adaptive(mlp_sparse=True, mlp_keep_ratio=0.5),
        "adaptive+mlp0.7":  adaptive(mlp_sparse=True, mlp_keep_ratio=0.7),
    }


def build_adaptive_mlp_configs():
    """Configs for the FINAL adaptive-MLP analysis (matches the accuracy runs).

    Attention is adaptive column-sparsity (keep_ratio=-1, dynamic, base_ratio=0.5);
    the MLP FOLLOWS attention's per-step adaptive keep_ratio (mlp_sparse=True, NO fixed
    mlp_keep_ratio -- it reads ctx.last_keep_ratio per step). Two drift methods:
      * deferred (reactive_drift=False, default)  -> matches the 91.0% accuracy run.
      * reactive (reactive_drift=True)            -> matches the 91.5% accuracy run.
    `dense` is the no-pruning baseline used only to read the avg dense-equivalent kv_len.
    """
    from sparse_port.config import SparseConfig

    def adaptive(**kw):
        base = dict(enabled=True, keep_ratio=-1.0, dynamic=True, tau=0.9,
                    base_ratio=0.5, fixed_update=8, per_head=True, pool_kernel_size=3)
        base.update(kw)
        return SparseConfig(**base)

    return {
        "dense":             SparseConfig(enabled=False),
        "deferred-adaptive": adaptive(mlp_sparse=True, reactive_drift=False),
        "reactive-adaptive": adaptive(mlp_sparse=True, reactive_drift=True),
    }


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
         "avg attn keep_num | avg MLP keep frac | avg kr spread | force-dense share (of drift steps) | force-vote hist |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        share = r.get("force_dense_share", float("nan"))
        div = r.get("div_steps", 0)
        L.append(
            f"| {r['batch']} | {r['pct_sparse']:.1f} | {r['attn_ratio']:.3f} | "
            f"{r['mlp_ratio']:.3f} | {r['total_reduction']:.1f} | {r['avg_attn_keep']:.1f} | "
            f"{r['avg_mlp_keep']:.3f} | {r['avg_kr_spread']:.4f} | {share:.1f}% (n={div}) | "
            f"{r['force_vote_hist']} |"
        )
    L.append("\n**%SPARSE** = fraction of denoise attention calls that REALLY ran the sparse path "
             "(realized eff_cs==2, all layers), so it falls as reactive force-dense refreshes rise. "
             "The MLP saving factors exactly as `(%SPARSE/100) * (1 - keep_frac)`, separating the two "
             "erosion drivers:\n")
    L.append("- **Driver A, refresh** (`force.any()`): `%SPARSE` falls with batch -- more steps are "
             "forced fully dense. Each sparse step keeps fewer-but the count of sparse steps shrinks.\n")
    L.append("- **Driver B, keep-inflation** (`kr.max()`): **avg MLP keep frac** / **avg attn keep_num** "
             "rise -- the steps that DO stay sparse keep more columns/neurons. **avg kr spread** = "
             "mean(kr.max - kr.mean) is the per-step over-serve gap driving this.\n")
    L.append("Both are material; decompose the MLP-ratio change across batches to weight them.\n")
    L.append("**force-dense share** = fraction of the `n` drift-MEASURED steps (div_steps) in which "
             ">=1 row voted dense -- a per-row *intent* signal that EXPLAINS why %SPARSE falls "
             "(in reactive mode `force.any()` flips the whole step dense same-step). Its denominator "
             "(div_steps) differs from %SPARSE's (all denoise calls), so it is a corroborating "
             "diagnostic, not arithmetically `1 - %SPARSE`.\n")
    return "\n".join(L)


def load_gsm8k(limit):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    ds = ds.select(range(min(limit, len(ds))))
    instruction = (
        "Solve the following math problem. Put the final numerical answer "
        "inside \\boxed{} at the very end.\n\n"
    )
    return [instruction + row["question"] for row in ds]


def run_config(model, tokenizer, questions, cfg, set_accum, args):
    import torch
    from sparse_port.generate import sparse_generate
    acc = Accum()
    set_accum(acc)
    n_tok = max(args.block_length, (args.max_new_tokens // args.block_length) * args.block_length)
    t0 = time.time()
    for q in questions:
        messages = [{"role": "user", "content": q}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad():
            sparse_generate(
                model, prompt_ids, cfg,
                max_new_tokens=n_tok, block_length=args.block_length,
                threshold=args.threshold, eos_token_id=tokenizer.eos_token_id,
            )
    set_accum(None)
    acc.elapsed = time.time() - t0
    return acc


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


def fmt_pct(x):
    return f"{100.0 * x:.2f}%"


def mlp_main(args, model, tokenizer, questions, set_accum):
    """Delta-cache MLP FLOP analysis: measure realized MLP matmul reduction (with the
    FILTER/SPARSE dilution) and combine with attention column-sparsity into a
    total-model FLOP reduction at the measured avg kv_len."""
    configs = build_mlp_configs()
    results = {}
    for name, cfg in configs.items():
        print(f"[run] {name} ({len(questions)} problems) ...", flush=True)
        results[name] = run_config(model, tokenizer, questions, cfg, set_accum, args)

    # Measured avg dense-equivalent kv_len over denoise calls (from the dense run).
    dense_acc = results["dense"]
    avg_kv = (dense_acc.q_kv_dense / max(dense_acc.denoise_calls, 1)) / args.block_length

    split = flop_split(avg_kv)
    attn_share = split["attn_kv_frac"]          # ~0.76%
    mlp_share = split["mlp_frac"]               # ~80%
    qkv_out_share = split["qkv_out_frac"]       # ~19%

    # Attention realized ratio: attention is identical across the adaptive variants;
    # use the plain "adaptive" run.
    attn_realized = results["adaptive"].realized_ratio()
    attn_total_red = attn_share * (1.0 - attn_realized)

    # MLP realized ratios (denoise steps only) for keep 0.5 / 0.7.
    summary = {}
    for name in ("adaptive+mlp0.5", "adaptive+mlp0.7"):
        a = results[name]
        mlp_realized = a.mlp_realized_ratio()
        mlp_total_red = mlp_share * (1.0 - mlp_realized)
        combined = attn_total_red + mlp_total_red
        summary[name] = dict(
            mlp_realized=mlp_realized,
            mlp_reduction=1.0 - mlp_realized,
            mlp_pct_sparse=a.mlp_pct_sparse(),
            mlp_steps=(a.mlp_sparse_steps, a.mlp_filter_steps, a.mlp_dense_steps),
            keep_ratio=configs[name].mlp_keep_ratio,
            mlp_total_red=mlp_total_red,
            combined_total_red=combined,
        )

    md = render_mlp_markdown(args, avg_kv, split, attn_realized, attn_total_red,
                             attn_share, mlp_share, qkv_out_share, summary)
    with open(args.mlp_out, "w") as fh:
        fh.write(md)
    print(f"[done] wrote {args.mlp_out}", flush=True)

    # Console summary.
    print("\n=== MLP delta-cache FLOP analysis (avg kv_len = %.1f) ===" % avg_kv)
    print(f"  shares: attn-kv={fmt_pct(attn_share)}  QKV+out={fmt_pct(qkv_out_share)}  "
          f"MLP={fmt_pct(mlp_share)}")
    print(f"  attn-adaptive: realized={attn_realized:.4f}  "
          f"attn-term-reduction={fmt_pct(1-attn_realized)}  "
          f"total-model={fmt_pct(attn_total_red)}")
    for name, s in summary.items():
        S, Fi, D = s["mlp_steps"]
        print(f"  {name}: keep={s['keep_ratio']}  realized={s['mlp_realized']:.4f}  "
              f"MLP-reduction={fmt_pct(s['mlp_reduction'])}  "
              f"%SPARSE={s['mlp_pct_sparse']:.1f}  (S/F/D={S}/{Fi}/{D})  "
              f"MLP-only-total={fmt_pct(s['mlp_total_red'])}  "
              f"combined-total={fmt_pct(s['combined_total_red'])}")


def adaptive_mlp_main(args, model, tokenizer, questions, set_accum):
    """FINAL adaptive-MLP FLOP analysis: the MLP follows attention's per-step adaptive
    keep_ratio (no fixed mlp_keep_ratio). Measures realized MLP-matmul reduction,
    realized attention-term reduction, and the combined total-model FLOP reduction for
    the deferred and reactive drift methods (matching the accuracy runs)."""
    configs = build_adaptive_mlp_configs()
    results = {}
    for name, cfg in configs.items():
        print(f"[run] {name} ({len(questions)} problems) ...", flush=True)
        results[name] = run_config(model, tokenizer, questions, cfg, set_accum, args)

    # Measured avg dense-equivalent kv_len (per query token) from the dense run.
    dense_acc = results["dense"]
    avg_kv = (dense_acc.q_kv_dense / max(dense_acc.denoise_calls, 1)) / args.block_length

    split = flop_split(avg_kv)
    attn_share = split["attn_kv_frac"]
    mlp_share = split["mlp_frac"]
    qkv_out_share = split["qkv_out_frac"]

    summary = {}
    for name in ("deferred-adaptive", "reactive-adaptive"):
        a = results[name]
        attn_realized = a.realized_ratio()                 # attention runs adaptive here
        attn_total_red = attn_share * (1.0 - attn_realized)
        mlp_realized = a.mlp_realized_ratio()
        mlp_total_red = mlp_share * (1.0 - mlp_realized)
        combined = attn_total_red + mlp_total_red
        summary[name] = dict(
            avg_keep_frac=a.avg_mlp_keep_frac(),
            attn_realized=attn_realized,
            attn_reduction=1.0 - attn_realized,
            attn_total_red=attn_total_red,
            mlp_realized=mlp_realized,
            mlp_reduction=1.0 - mlp_realized,
            mlp_total_red=mlp_total_red,
            mlp_pct_sparse=a.mlp_pct_sparse_calls(),
            mlp_calls=(a.mlp_sparse_calls, a.mlp_filter_calls, a.mlp_dense_calls),
            combined_total_red=combined,
        )

    md = render_adaptive_mlp_markdown(args, avg_kv, split, attn_share, mlp_share,
                                      qkv_out_share, summary)
    with open(args.adaptive_mlp_out, "w") as fh:
        fh.write(md)
    print(f"[done] wrote {args.adaptive_mlp_out}", flush=True)

    # Console summary.
    print("\n=== FINAL adaptive-MLP FLOP analysis (avg kv_len = %.1f) ===" % avg_kv)
    print(f"  shares: attn-kv={fmt_pct(attn_share)}  QKV+out={fmt_pct(qkv_out_share)}  "
          f"MLP={fmt_pct(mlp_share)}")
    for name, s in summary.items():
        S, Fi, D = s["mlp_calls"]
        print(f"  {name}: avg-keep-frac={s['avg_keep_frac']:.4f}  "
              f"%SPARSE={s['mlp_pct_sparse']:.1f}  (S/F/D calls={S}/{Fi}/{D})")
        print(f"      MLP: realized={s['mlp_realized']:.4f}  reduction={fmt_pct(s['mlp_reduction'])}  "
              f"(total-model {fmt_pct(s['mlp_total_red'])})")
        print(f"      attn: realized={s['attn_realized']:.4f}  reduction={fmt_pct(s['attn_reduction'])}  "
              f"(total-model {fmt_pct(s['attn_total_red'])})")
        print(f"      COMBINED total-model FLOP reduction = {fmt_pct(s['combined_total_red'])}")


def erosion_main(args, model, tokenizer, set_accum):
    """Batch-scaling FLOP-erosion sweep: the fixed best config (adaptive attention +
    reactive drift + adaptive MLP, batched) measured at each batch size in
    --erosion-batches. Writes a per-batch markdown table to --erosion-out."""
    import torch
    import types
    cfg = build_erosion_config()
    batches = [int(b) for b in args.erosion_batches.split(",")]
    questions = load_gsm8k(args.limit)

    rows = []
    for B in batches:
        run_args = types.SimpleNamespace(
            block_length=args.block_length,
            max_new_tokens=args.max_new_tokens,
            threshold=args.threshold,
            batch_size=B,
        )
        acc = (run_config_batched(model, tokenizer, questions, cfg, set_accum, run_args)
               if B > 1 else run_config(model, tokenizer, questions, cfg, set_accum, run_args))
        attn_ratio = acc.realized_ratio()
        mlp_ratio = acc.mlp_realized_ratio()
        # total-model matmul reduction: weight the kv-dependent attention term and the
        # MLP term by their dense per-layer FLOP shares at the measured avg prefix.
        # avg_prefix (a mean) is used only for the attn_kv weight; this is EXACT, not an
        # approximation: q_len is constant per call so sum(kv)=N*mean(kv). Keep it float
        # (no int truncation). The reduction itself is ratio-of-sums, never mean-of-ratios.
        comp = per_layer_flops(acc.avg_prefix() + args.block_length)
        kv_term = comp["attn_kv"]      # scores + av (kv_len-dependent term)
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
            "div_steps": acc.div_steps,
            "force_dense_share": acc.force_dense_share(),
            "force_vote_hist": acc.force_vote_hist,
        })
        print(f"[erosion] B={B}: %SPARSE={acc.pct_sparse():.1f} "
              f"attn={attn_ratio:.3f} mlp={mlp_ratio:.3f} "
              f"reduction={reduction:.1f}% kr_spread={acc.avg_kr_spread():.4f} "
              f"force_dense_share={acc.force_dense_share():.1f}%/{acc.div_steps}steps "
              f"hist={acc.force_vote_hist}", flush=True)
    with open(args.erosion_out, "w") as fh:
        fh.write(render_erosion_table(rows))
    print(f"[erosion] wrote {args.erosion_out}", flush=True)


def render_adaptive_mlp_markdown(args, avg_kv, split, attn_share, mlp_share,
                                 qkv_out_share, summary):
    L = []
    L.append("# Adaptive-MLP (follows attention's per-step ratio): measured FLOP reduction\n")
    L.append(f"_Model: Nemotron-Labs-Diffusion-8B (hidden={HIDDEN}, layers={LAYERS}, "
             f"n_q_heads={N_Q_HEADS}, n_kv_heads={N_KV_HEADS}, head_dim={HEAD_DIM}, "
             f"intermediate={INTERMEDIATE}). GQA, SwiGLU MLP._\n")
    L.append(f"_Measured on {args.limit} GSM8K problems, block_length={args.block_length}, "
             f"max_new_tokens={args.max_new_tokens}, threshold={args.threshold}, tau={0.9}. "
             f"Attention is adaptive column-sparsity (keep_ratio=-1, dynamic, base_ratio=0.5); "
             f"the MLP delta-cache FOLLOWS attention's per-step adaptive keep_ratio (no fixed "
             f"mlp_keep_ratio)._\n")
    L.append("FLOP counts are **matmul-only** (2x multiply-add convention). The realized "
             "kept-neuron count `k` is read directly from `ctx.mlp_idx[layer]` at each SPARSE "
             "step, so it reflects the ACTUAL per-step adaptive ratio the MLP used.\n")

    L.append("## Configs\n")
    L.append("- **deferred-adaptive** (`reactive_drift=False`) — matches the 91.0% accuracy run.\n")
    L.append("- **reactive-adaptive** (`reactive_drift=True`) — matches the 91.5% accuracy run.\n")

    L.append("## Per-layer FLOP shares at the measured avg kv_len\n")
    L.append(f"At avg kv_len **{avg_kv:.0f}** (GSM8K, over denoise calls):\n")
    L.append("| component | share of per-layer FLOPs |")
    L.append("|---|---:|")
    L.append(f"| attn kv-dependent term (QK^T + Attn.V) | {fmt_pct(attn_share)} |")
    L.append(f"| QKV proj + out proj | {fmt_pct(qkv_out_share)} |")
    L.append(f"| **MLP (SwiGLU gate+up+down)** | **{fmt_pct(mlp_share)}** |")
    L.append("")

    L.append("## Realized reduction (deferred vs reactive adaptive-MLP)\n")
    L.append("| config | avg MLP keep frac | %SPARSE (MLP) | realized MLP reduction | realized attn reduction | total-model FLOP reduction |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name in ("deferred-adaptive", "reactive-adaptive"):
        s = summary[name]
        L.append(f"| {name} | {s['avg_keep_frac']:.4f} | {s['mlp_pct_sparse']:.1f}% | "
                 f"{fmt_pct(s['mlp_reduction'])} | {fmt_pct(s['attn_reduction'])} | "
                 f"**{fmt_pct(s['combined_total_red'])}** |")
    L.append("")
    L.append("`total-model = attn_share*(1 - attn_realized) + mlp_share*(1 - mlp_realized)` at the "
             "measured avg kv_len. `%SPARSE` and `avg MLP keep frac` are over ALL denoise MLP layer "
             "calls (every layer, not just layer 0) — important because in reactive mode layers "
             "make independent FILTER/SPARSE decisions. `avg MLP keep frac` is the mean kept-neuron "
             "fraction `k/I` over SPARSE delta-path calls (the effective MLP keep ratio).\n")

    L.append("## Per-config detail\n")
    L.append("| config | realized MLP ratio | MLP total-model | realized attn ratio | attn total-model | S/F/D MLP calls |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name in ("deferred-adaptive", "reactive-adaptive"):
        s = summary[name]
        S, Fi, D = s["mlp_calls"]
        L.append(f"| {name} | {s['mlp_realized']:.4f} | {fmt_pct(s['mlp_total_red'])} | "
                 f"{s['attn_realized']:.4f} | {fmt_pct(s['attn_total_red'])} | {S}/{Fi}/{D} |")
    L.append("")

    L.append("## Caveats\n")
    L.append("- **Matmul-only:** counts gate/up/down (and attention QK^T/Attn.V/QKV/out) matmuls "
             "only. The delta path's cached-output add and the FILTER step's top-k selection are "
             "uncounted; no weight-memory / weight-I/O savings (all MLP weights still loaded).\n")
    L.append("- **FILTER dilution:** only SPARSE steps skip neurons; FILTER steps run the full "
             "dense MLP, so realized MLP reduction < (1 - avg_keep_frac).\n")
    L.append("- **Denoise-phase only:** prefill and post-block KV/MLP refresh (cache_state 0) run "
             "dense and are excluded from the ratio (one-time / shared).\n")
    return "\n".join(L)


def render_mlp_markdown(args, avg_kv, split, attn_realized, attn_total_red,
                        attn_share, mlp_share, qkv_out_share, summary):
    L = []
    L.append("# Delta-cache MLP sparsity: measured FLOP-reduction analysis\n")
    L.append(f"_Model: Nemotron-Labs-Diffusion-8B (hidden={HIDDEN}, layers={LAYERS}, "
             f"n_q_heads={N_Q_HEADS}, n_kv_heads={N_KV_HEADS}, head_dim={HEAD_DIM}, "
             f"intermediate={INTERMEDIATE}). GQA, SwiGLU MLP._\n")
    L.append(f"_Measured on {args.limit} GSM8K problems, block_length={args.block_length}, "
             f"max_new_tokens={args.max_new_tokens}, threshold={args.threshold}. "
             f"Attention is adaptive column-sparsity throughout; the MLP variants add "
             f"delta-cache SwiGLU sparsity at the stated keep_ratio._\n")
    L.append("This extends `flop_analysis.md` to the delta-cache MLP. FLOP counts are "
             "**matmul-only** (2x multiply-add convention).\n")

    L.append("## How the delta-cache MLP spends FLOPs\n")
    L.append("Per MLP forward call (per token), by `cache_state`:\n")
    L.append("```")
    L.append("FILTER (cs=1): full SwiGLU = 2 * hidden * intermediate * 3   (gate+up+down, ALL neurons)")
    L.append("               + pick top-k kept neurons; cache idx / stale_act[idx] / full out")
    L.append("SPARSE (cs=2): gate/up/down over ONLY k = keep_ratio*intermediate kept neurons")
    L.append("               ~ keep_ratio * (2 * hidden * intermediate * 3)  + a cheap cached-output add")
    L.append("dense  (cs=0): full (prefill / post-block refresh / dense config) -- excluded from ratio")
    L.append("```")
    L.append("`realized_mlp_ratio = sum(realized matmul) / sum(dense-equivalent matmul)` over "
             "denoise steps (cache_state 1/2). The realized kept-neuron count is read directly "
             "from `ctx.mlp_idx[layer]` at each SPARSE step.\n")
    L.append("**Why realized reduction < (1 - keep_ratio):** FILTER steps run the FULL dense "
             "3-projection MLP to rebuild the kept-neuron cache. Only SPARSE steps actually skip "
             "neurons. So the realized reduction is diluted by the FILTER fraction -- exactly the "
             "same FILTER-dilution effect as in the attention analysis.\n")

    L.append("## Per-layer FLOP shares at the measured avg kv_len\n")
    L.append(f"At avg kv_len **{avg_kv:.0f}** (GSM8K, measured over denoise calls):\n")
    L.append("| component | share of per-layer FLOPs |")
    L.append("|---|---:|")
    L.append(f"| attn kv-dependent term (QK^T + Attn.V) | {fmt_pct(attn_share)} |")
    L.append(f"| QKV proj + out proj | {fmt_pct(qkv_out_share)} |")
    L.append(f"| **MLP (SwiGLU gate+up+down)** | **{fmt_pct(mlp_share)}** |")
    L.append("")
    L.append("The MLP dominates, so MLP sparsity is where total-model FLOP savings actually "
             "come from at these lengths.\n")

    L.append("## Measured realized MLP reduction\n")
    L.append("| config | keep_ratio | realized MLP ratio | realized MLP reduction | %SPARSE MLP steps | S/F/D steps |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, s in summary.items():
        S, Fi, D = s["mlp_steps"]
        L.append(f"| {name} | {s['keep_ratio']} | {s['mlp_realized']:.4f} | "
                 f"{fmt_pct(s['mlp_reduction'])} | {s['mlp_pct_sparse']:.1f}% | "
                 f"{S}/{Fi}/{D} |")
    L.append("")
    for name, s in summary.items():
        ideal = 1.0 - s["keep_ratio"]
        L.append(f"- **{name}**: ideal per-SPARSE-step reduction would be "
                 f"`1 - keep_ratio = {fmt_pct(ideal)}`, but only **{s['mlp_pct_sparse']:.1f}%** of "
                 f"denoise MLP steps are SPARSE (the rest are FILTER = full dense), so the realized "
                 f"MLP reduction is **{fmt_pct(s['mlp_reduction'])}**.")
    L.append("")

    L.append("## Combined total-model FLOP reduction\n")
    L.append("`total = attn_share*(1 - attn_realized) + mlp_share*(1 - mlp_realized)` at the "
             "measured avg kv_len. Attention is adaptive column-sparsity "
             f"(realized ratio {attn_realized:.4f}, attn-term reduction "
             f"{fmt_pct(1-attn_realized)}).\n")
    L.append("| approach | total-model FLOP reduction |")
    L.append("|---|---:|")
    L.append(f"| attention-adaptive alone | {fmt_pct(attn_total_red)} |")
    s05 = summary["adaptive+mlp0.5"]
    s07 = summary["adaptive+mlp0.7"]
    L.append(f"| MLP-0.5 alone | {fmt_pct(s05['mlp_total_red'])} |")
    L.append(f"| MLP-0.7 alone | {fmt_pct(s07['mlp_total_red'])} |")
    L.append(f"| **attention-adaptive + MLP-0.5 (combined)** | **{fmt_pct(s05['combined_total_red'])}** |")
    L.append(f"| attention-adaptive + MLP-0.7 (combined) | {fmt_pct(s07['combined_total_red'])} |")
    L.append("")

    L.append("## Honest bottom line\n")
    L.append(f"At GSM8K lengths (avg kv_len ~{avg_kv:.0f}), delta-cache MLP at keep_ratio 0.5 "
             f"delivers a realized MLP-matmul reduction of only **{fmt_pct(s05['mlp_reduction'])}** "
             f"(not the nominal {fmt_pct(0.5)}), because only **{s05['mlp_pct_sparse']:.1f}%** of "
             f"denoise MLP steps are SPARSE and FILTER steps run full dense -- which, against the "
             f"MLP's {fmt_pct(mlp_share)} share of per-layer FLOPs, is "
             f"**{fmt_pct(s05['mlp_total_red'])}** of total-model FLOPs, vs "
             f"{fmt_pct(attn_total_red)} from attention column-sparsity alone, for a combined "
             f"**{fmt_pct(s05['combined_total_red'])}**.\n")

    L.append("## Caveats\n")
    L.append("- **Matmul-only:** counts gate/up/down (and attention) matmuls only. The delta path "
             "also does a cached-output add (cheap, uncounted) and the FILTER step's top-k "
             "selection + caching (uncounted).\n")
    L.append("- **No weight-memory savings:** delta-cache still loads ALL MLP weights "
             "(gate/up/down over the full intermediate); it only skips *computing* dropped "
             "neurons on SPARSE steps. There is no reduction in parameter memory or weight I/O.\n")
    L.append("- **FILTER refreshes dilute savings:** the realized reduction scales with the "
             "SPARSE fraction; tuning `fixed_update` / drift thresholds to raise %SPARSE raises "
             "the realized MLP reduction (at the usual accuracy trade-off).\n")
    L.append("- **Denoise-phase only:** prefill and post-block KV refresh (cache_state 0) run the "
             "full dense MLP and are excluded from the ratio (one-time / shared across configs), "
             "matching the attention analysis.\n")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-length", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--mlp-keep-ratio", type=float, default=0.5,
                   help="Hypothetical MLP column keep_ratio for Part C headroom.")
    p.add_argument("--out", default="docs/flop_analysis.md")
    p.add_argument("--json-out", default=None)
    p.add_argument("--mlp-analysis", action="store_true",
                   help="Run the delta-cache MLP FLOP analysis (writes --mlp-out).")
    p.add_argument("--mlp-out", default="docs/flop_analysis_mlp.md")
    p.add_argument("--adaptive-mlp-analysis", action="store_true",
                   help="Run the FINAL adaptive-MLP FLOP analysis (MLP follows attention's "
                        "per-step ratio; deferred vs reactive). Writes --adaptive-mlp-out.")
    p.add_argument("--adaptive-mlp-out", default="docs/flop_analysis_adaptive.md")
    p.add_argument("--erosion-analysis", action="store_true",
                   help="Batch-scaling FLOP-erosion sweep (adaptive+reactive+MLP at each "
                        "batch size). Writes --erosion-out.")
    p.add_argument("--erosion-batches", default="1,2,4",
                   help="Comma-separated batch sizes for --erosion-analysis.")
    p.add_argument("--erosion-out", default="docs/batch_scaling_erosion_flop.md")
    args = p.parse_args()

    import torch
    from sparse_port.loader import load_model

    print("[load] model ...", flush=True)
    model, tokenizer = load_model(device="cuda", dtype=torch.bfloat16)

    set_accum = install_instrumentation()
    questions = load_gsm8k(args.limit)

    if args.adaptive_mlp_analysis:
        adaptive_mlp_main(args, model, tokenizer, questions, set_accum)
        return

    if args.mlp_analysis:
        mlp_main(args, model, tokenizer, questions, set_accum)
        return

    if args.erosion_analysis:
        erosion_main(args, model, tokenizer, set_accum)
        return

    configs = build_configs()

    results = {}
    for name, cfg in configs.items():
        print(f"[run] {name} ({len(questions)} problems) ...", flush=True)
        results[name] = run_config(model, tokenizer, questions, cfg, set_accum, args)

    # Measured avg dense-equivalent kv_len over denoise calls (use dense config).
    dense_acc = results["dense"]
    avg_kv = dense_acc.q_kv_dense / max(dense_acc.denoise_calls, 1)  # q_len==block so ~avg kv
    # avg kv per denoise call = (sum q*kv_dense)/sum(q) ; q_len constant = block_length
    avg_kv = avg_kv / args.block_length
    avg_prefix = dense_acc.avg_prefix()

    split_at_avg = flop_split(avg_kv)
    kv_grid = [64, 256, 512, 1024, 4096]
    grid_splits = [flop_split(k) for k in kv_grid]

    # Part C: MLP headroom.
    f_avg = per_layer_flops(avg_kv)
    mlp_frac = f_avg["mlp"] / f_avg["total"]
    mlp_saving_total = mlp_frac * (1.0 - args.mlp_keep_ratio)

    md = render_markdown(args, avg_kv, avg_prefix, split_at_avg, kv_grid, grid_splits,
                         results, mlp_frac, mlp_saving_total)
    with open(args.out, "w") as fh:
        fh.write(md)
    print(f"[done] wrote {args.out}", flush=True)

    if args.json_out:
        payload = dict(
            avg_kv=avg_kv, avg_prefix=avg_prefix, split_at_avg=split_at_avg,
            grid=grid_splits, mlp_frac=mlp_frac, mlp_saving_total=mlp_saving_total,
            configs={
                n: dict(realized_ratio=a.realized_ratio(), avg_prefix=a.avg_prefix(),
                        pct_sparse=a.pct_sparse(), sparse_steps=a.sparse_steps,
                        filter_steps=a.filter_steps, dense_steps=a.dense_steps,
                        denoise_calls=a.denoise_calls)
                for n, a in results.items()
            },
        )
        with open(args.json_out, "w") as fh:
            json.dump(payload, fh, indent=2)

    # Console summary.
    print("\n=== Part A: FLOP split at avg kv_len = %.1f ===" % avg_kv)
    print("  attn-kv: %s | QKV+out: %s | MLP: %s"
          % (fmt_pct(split_at_avg["attn_kv_frac"]),
             fmt_pct(split_at_avg["qkv_out_frac"]),
             fmt_pct(split_at_avg["mlp_frac"])))
    print("\n=== Part B: measured ===")
    attn_share = split_at_avg["attn_kv_frac"]
    for name, a in results.items():
        rr = a.realized_ratio()
        total_red = attn_share * (1.0 - rr)
        print(f"  {name:10s} attn-term-reduction={fmt_pct(1-rr):>7s}  "
              f"total-model-reduction={fmt_pct(total_red):>7s}  "
              f"avg_prefix={a.avg_prefix():6.1f}  %SPARSE={a.pct_sparse():5.1f}  "
              f"(S/F/D steps={a.sparse_steps}/{a.filter_steps}/{a.dense_steps})")
    print("\n=== Part C: MLP headroom ===")
    print(f"  MLP = {fmt_pct(mlp_frac)} of total; keep_ratio={args.mlp_keep_ratio} "
          f"-> total-model saving {fmt_pct(mlp_saving_total)}")


def render_markdown(args, avg_kv, avg_prefix, split_at_avg, kv_grid, grid_splits,
                    results, mlp_frac, mlp_saving_total):
    attn_share = split_at_avg["attn_kv_frac"]
    L = []
    L.append("# Attention column-sparsity: measured FLOP-reduction analysis\n")
    L.append(f"_Model: Nemotron-Labs-Diffusion-8B (hidden={HIDDEN}, layers={LAYERS}, "
             f"n_q_heads={N_Q_HEADS}, n_kv_heads={N_KV_HEADS}, head_dim={HEAD_DIM}, "
             f"intermediate={INTERMEDIATE}). GQA, SwiGLU MLP._\n")
    L.append(f"_Measured on {args.limit} GSM8K problems, block_length={args.block_length}, "
             f"max_new_tokens={args.max_new_tokens}, threshold={args.threshold}._\n")

    L.append("## Formulas (2x multiply-add convention, per decoder layer)\n")
    L.append("For `q_len` query tokens attending to `kv_len` key positions:\n")
    L.append("```")
    L.append("QKV proj   : 2 * q_len * hidden * (n_q*d + 2*n_kv*d)      [q_len only]")
    L.append("QK^T       : 2 * n_q * q_len * kv_len * d                 [kv-dependent]")
    L.append("Attn.V     : 2 * n_q * q_len * kv_len * d                 [kv-dependent]")
    L.append("out proj   : 2 * q_len * (n_q*d) * hidden                 [q_len only]")
    L.append("MLP SwiGLU : 2 * q_len * hidden * intermediate * 3        [q_len only]")
    L.append("```")
    L.append("Column sparsity reduces ONLY the kv-dependent term (QK^T + Attn.V). "
             "Embedding / RMSNorm / rotary / softmax / lm-head are ignored "
             "(negligible or shared across configs).\n")

    L.append("## Part A -- per-layer FLOP split vs kv_len\n")
    L.append("| kv_len | attn-kv term | QKV+out proj | MLP |")
    L.append("|---:|---:|---:|---:|")
    for s in grid_splits:
        L.append(f"| {s['kv_len']} | {fmt_pct(s['attn_kv_frac'])} | "
                 f"{fmt_pct(s['qkv_out_frac'])} | {fmt_pct(s['mlp_frac'])} |")
    L.append(f"| **{avg_kv:.0f} (measured avg)** | **{fmt_pct(split_at_avg['attn_kv_frac'])}** | "
             f"**{fmt_pct(split_at_avg['qkv_out_frac'])}** | **{fmt_pct(split_at_avg['mlp_frac'])}** |")
    L.append("")
    L.append(f"At the measured avg kv_len ({avg_kv:.0f}), the kv-dependent attention term is "
             f"only **{fmt_pct(split_at_avg['attn_kv_frac'])}** of a layer's FLOPs; the MLP "
             f"dominates at **{fmt_pct(split_at_avg['mlp_frac'])}**. The attention term grows "
             f"with kv_len but stays a minority until very long context.\n")

    L.append("## Part B -- measured realized reduction (3 configs)\n")
    L.append(f"`total-model-reduction = attn_kv_share * (1 - realized_ratio)`, "
             f"with `attn_kv_share = {fmt_pct(attn_share)}` at the measured avg kv_len, "
             f"and `realized_ratio = sum(q*kv_sparse)/sum(q*kv_dense)` over denoise calls.\n")
    L.append("| config | attn-term reduction | total-model reduction | avg prefix len | %SPARSE steps | S/F/D steps |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, a in results.items():
        rr = a.realized_ratio()
        total_red = attn_share * (1.0 - rr)
        L.append(f"| {name} | {fmt_pct(1 - rr)} | {fmt_pct(total_red)} | "
                 f"{a.avg_prefix():.1f} | {a.pct_sparse():.1f}% | "
                 f"{a.sparse_steps}/{a.filter_steps}/{a.dense_steps} |")
    L.append("")
    L.append("`S/F/D` = SPARSE / FILTER / dense denoise steps. FILTER steps run full "
             "(dense) attention to rebuild the sparse prefix, so they dilute the realized "
             "savings. The `dense` config runs every denoise step dense (ratio 1.0, the "
             "parity baseline).\n")

    L.append("## Part C -- MLP headroom\n")
    L.append(f"At the measured avg kv_len, the MLP is **{fmt_pct(mlp_frac)}** of total "
             f"per-layer FLOPs. This is the ceiling MLP column sparsity could address. "
             f"A hypothetical MLP keep_ratio of **{args.mlp_keep_ratio}** would cut "
             f"`mlp_frac * (1 - keep_ratio)` = **{fmt_pct(mlp_saving_total)}** of "
             f"total-model FLOPs -- far larger than what attention-only column sparsity "
             f"delivers at these context lengths.\n")

    best_attn = max(
        (attn_share * (1 - a.realized_ratio()) for n, a in results.items() if n != "dense"),
        default=0.0,
    )
    L.append("## Conclusion\n")
    L.append(f"At GSM8K context lengths (avg kv_len ~{avg_kv:.0f}), attention's kv-dependent "
             f"term is a small slice (~{fmt_pct(attn_share)}) of model FLOPs and the MLP "
             f"dominates (~{fmt_pct(mlp_frac)}). Even aggressive attention column sparsity "
             f"therefore yields a small total-model FLOP reduction (best measured "
             f"~{fmt_pct(best_attn)}). MLP column sparsity at keep_ratio "
             f"{args.mlp_keep_ratio} would save ~{fmt_pct(mlp_saving_total)} of total FLOPs, "
             f"motivating an MLP-sparsity port.\n")
    return "\n".join(L)


if __name__ == "__main__":
    main()

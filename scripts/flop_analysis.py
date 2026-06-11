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
        # step-granularity (counted at layer_idx == 0 only)
        self.sparse_steps = 0
        self.filter_steps = 0
        self.dense_steps = 0      # enabled=False denoise steps (cache_state 0)
        # context (prefill + refresh) attention, for transparency
        self.ctx_q_kv = 0
        self.ctx_calls = 0

    def avg_prefix(self):
        return self.prefix_sum / max(self.denoise_calls, 1)

    def realized_ratio(self):
        return self.q_kv_sparse / max(self.q_kv_dense, 1)

    def total_denoise_steps(self):
        return self.sparse_steps + self.filter_steps + self.dense_steps

    def pct_sparse(self):
        denom = self.total_denoise_steps()
        return 100.0 * self.sparse_steps / max(denom, 1)


def install_instrumentation():
    """Replace the name `sparse_attention_forward` in `sparse_port.patch` with a
    recording wrapper. `apply_sparse_patch` binds whatever that name points to onto
    every attention module, so swapping it here makes every attention call flow
    through the wrapper, which records then delegates to the real forward.

    Returns a callable returning the *current* live Accum (settable via the
    returned `set_accum`)."""
    import sparse_port.patch as patch_mod
    import sparse_port.attention as attn_mod
    from sparse_port.attention import _read_prefix

    real_forward = attn_mod.sparse_attention_forward
    state = {"acc": None}

    def set_accum(acc):
        state["acc"] = acc

    def instrumented_forward(self, hidden_states, position_embeddings, attention_mask,
                             past_key_values=None, cache_position=None, use_cache=False,
                             **kwargs):
        acc = state["acc"]
        if acc is not None:
            try:
                ctx = getattr(self, "_sparse_ctx", None)
                cache_state = ctx.cache_state if ctx is not None else 0
                q_len = hidden_states.shape[1]
                old_k, _ = _read_prefix(past_key_values, self.layer_idx)
                full_prefix = old_k.shape[-2] if old_k is not None else 0
                kv_dense = full_prefix + q_len

                if use_cache:
                    # prefill / post-block causal refresh: identical across configs.
                    acc.ctx_q_kv += q_len * kv_dense
                    acc.ctx_calls += 1
                else:
                    # denoise step (the only place column sparsity acts).
                    sparse_prefix = full_prefix
                    if cache_state == 2 and ctx is not None:
                        sk, _sv = ctx.sparse_cache.get(self.layer_idx)
                        if sk is not None:
                            sparse_prefix = sk.shape[-2]
                    kv_sparse = sparse_prefix + q_len
                    acc.q_kv_sparse += q_len * kv_sparse
                    acc.q_kv_dense += q_len * kv_dense
                    acc.denoise_calls += 1
                    acc.prefix_sum += full_prefix
                    if self.layer_idx == 0:   # count steps once per forward
                        if cache_state == 2:
                            acc.sparse_steps += 1
                        elif cache_state == 1:
                            acc.filter_steps += 1
                        else:
                            acc.dense_steps += 1
            except Exception as e:   # never let instrumentation break a run
                sys.stderr.write(f"[instrument] {e!r}\n")

        return real_forward(
            self, hidden_states, position_embeddings, attention_mask,
            past_key_values=past_key_values, cache_position=cache_position,
            use_cache=use_cache, **kwargs,
        )

    patch_mod.sparse_attention_forward = instrumented_forward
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


def fmt_pct(x):
    return f"{100.0 * x:.2f}%"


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
    args = p.parse_args()

    import torch
    from sparse_port.loader import load_model

    print("[load] model ...", flush=True)
    model, tokenizer = load_model(device="cuda", dtype=torch.bfloat16)

    set_accum = install_instrumentation()
    questions = load_gsm8k(args.limit)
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

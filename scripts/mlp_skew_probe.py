#!/usr/bin/env python
"""
MLP SwiGLU captured-mass / skew probe for Nemotron-Labs-Diffusion-8B.

Question: is the SwiGLU intermediate activation skewed enough that MLP *column
sparsity* (keep only the top-k of the 14336 intermediate neurons, skip the rest)
can preserve accuracy?  This measures the precondition (captured mass), NOT
accuracy.  Adapted from Sparse-dLLM's PowerInfer-style power-law analysis
(poer-law-scalling.md / analyze_effective_columns_dense_aware.py).

MLP (Ministral3MLP):
    h = act_fn(gate_proj(x)) * up_proj(x)        # R^14336  (the "columns")
    out = down_proj(h)

Importance metric (DENSE-AWARE / down-weighted = mass each neuron contributes to
the MLP OUTPUT):
    importance_j = mean_tokens |h_j| * ||down_proj[:, j]||_2
We also record the plain |h_j| mean for comparison.

Per layer we sort neurons by importance descending and compute the cumulative
mass curve -> fraction of neurons needed to capture 70/80/90/95% of total mass.

Activations are captured over DENOISING-STEP forward passes (the real MLP compute
during block-diffusion generation), which is where MLP FLOPs are spent.

Usage:
    CUDA_VISIBLE_DEVICES=5 "$ENV_PREFIX/bin/python" scripts/mlp_skew_probe.py \
        --n-problems 16 --max-new-tokens 256
"""
import argparse
import json
import os
import sys
import time

import torch

MODEL_ID = "nvidia/Nemotron-Labs-Diffusion-8B"
INSTRUCTION = (
    "Solve the following math problem. Put the final numerical answer "
    "inside \\boxed{} at the very end.\n\n"
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--n-problems", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-length", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--out-json", default="docs/mlp_skew_raw.json")
    p.add_argument("--out-md", default="docs/mlp_skew.md")
    return p.parse_args()


# ── captured-mass accumulators (one [intermediate] vector per layer) ──────────
class MlpProbe:
    """Wraps each Ministral3MLP.forward to accumulate per-neuron importance."""

    def __init__(self, layers):
        self.n_layers = len(layers)
        self.col_norm = []          # ||down_proj[:, j]||_2  per layer  [I]
        self.sum_dense = []         # sum_t |h_j| * col_norm_j           [I]
        self.sum_abs = []           # sum_t |h_j|                        [I]
        self.n_tokens = [0] * self.n_layers
        self._orig = []
        self.layers = layers
        for li, layer in enumerate(layers):
            mlp = layer.mlp
            w = mlp.down_proj.weight        # [hidden, intermediate]
            # Memory-light column norm: chunk over columns to avoid a full
            # fp32 copy of the [4096, 14336] weight (card is nearly full).
            I = w.shape[1]
            cn = torch.empty(I, dtype=torch.float32, device=w.device)
            step = 1024
            for s in range(0, I, step):
                cn[s:s + step] = w[:, s:s + step].float().norm(dim=0)
            del w
            self.col_norm.append(cn)
            self.sum_dense.append(torch.zeros(I, dtype=torch.float32, device=cn.device))
            self.sum_abs.append(torch.zeros(I, dtype=torch.float32, device=cn.device))
            self._orig.append(mlp.forward)
            self._install(li, mlp)

    def _install(self, li, mlp):
        orig_act, orig_gate, orig_up, orig_down = (
            mlp.act_fn, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        probe = self

        def fwd(x):
            h = orig_act(orig_gate(x)) * orig_up(x)          # [*, I]
            with torch.no_grad():
                flat = h.reshape(-1, h.shape[-1]).abs().float()
                n = flat.shape[0]
                s = flat.sum(dim=0)                           # [I]
                probe.sum_abs[li] += s
                probe.sum_dense[li] += s * probe.col_norm[li]
                probe.n_tokens[li] += n
            return orig_down(h)

        mlp.forward = fwd

    def restore(self):
        for li, layer in enumerate(self.layers):
            layer.mlp.forward = self._orig[li]

    # ── analysis ─────────────────────────────────────────────────────────────
    @staticmethod
    def _mass_fracs(importance, targets):
        """fraction of neurons (sorted desc) needed to reach each target mass."""
        imp, _ = torch.sort(importance.double().cpu(), descending=True)
        total = imp.sum()
        if total <= 0:
            return {t: float("nan") for t in targets}
        cdf = torch.cumsum(imp, dim=0) / total
        I = imp.numel()
        out = {}
        for t in targets:
            k = int(torch.searchsorted(cdf, torch.tensor(t, dtype=cdf.dtype)).item()) + 1
            out[t] = min(k, I) / I
        return out

    def results(self, targets=(0.70, 0.80, 0.90, 0.95)):
        per_layer = []
        for li in range(self.n_layers):
            mean_dense = self.sum_dense[li] / max(1, self.n_tokens[li])
            mean_abs = self.sum_abs[li] / max(1, self.n_tokens[li])
            per_layer.append({
                "layer": li,
                "n_tokens": self.n_tokens[li],
                "intermediate": int(mean_dense.numel()),
                "dense_aware": {f"{int(t*100)}": v
                                for t, v in self._mass_fracs(mean_dense, targets).items()},
                "abs_only": {f"{int(t*100)}": v
                             for t, v in self._mass_fracs(mean_abs, targets).items()},
            })
        return per_layer


def thirds(per_layer, key, tgt):
    """mean neuron-fraction for target `tgt` over early/mid/late thirds."""
    vals = [pl[key][tgt] for pl in per_layer]
    n = len(vals)
    a, b = n // 3, 2 * n // 3
    seg = {"early": vals[:a], "mid": vals[a:b], "late": vals[b:]}
    return {k: (sum(v) / len(v)) for k, v in seg.items()}


def median_layer_frac(per_layer, key, tgt):
    vals = sorted(pl[key][tgt] for pl in per_layer)
    n = len(vals)
    return (vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2]))


def main():
    args = parse_args()
    from transformers import AutoModel, AutoTokenizer
    from datasets import load_dataset

    dev = "cuda"
    torch.set_grad_enabled(False)   # pure inference; avoids retaining autograd temps
    print(f"[load] {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(dev).eval()
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    free, tot = torch.cuda.mem_get_info()
    print(f"[mem] after load: {(tot-free)/2**30:.1f}GB used / {tot/2**30:.1f}GB",
          flush=True)

    layers = model.encoder.layers
    print(f"[probe] hooking {len(layers)} MLP layers (intermediate="
          f"{layers[0].mlp.down_proj.weight.shape[1]})", flush=True)
    probe = MlpProbe(layers)

    print("[data] loading openai/gsm8k test", flush=True)
    ds = load_dataset("openai/gsm8k", "main", split="test")

    t0 = time.time()
    with torch.no_grad():
        for i in range(args.n_problems):
            q = ds[i]["question"]
            messages = [{"role": "user", "content": INSTRUCTION + q}]
            prompt = tok.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
            prompt_ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
            out_ids, nfe = model.generate(
                prompt_ids, max_new_tokens=args.max_new_tokens,
                block_length=args.block_length, threshold=args.threshold,
                eos_token_id=tok.eos_token_id)
            if (i + 1) % 4 == 0 or i == 0:
                print(f"  [{i+1}/{args.n_problems}] nfe={nfe} "
                      f"tokens/layer={probe.n_tokens[0]} ({time.time()-t0:.0f}s)",
                      flush=True)

    probe.restore()
    per_layer = probe.results()

    # ── summary tables ───────────────────────────────────────────────────────
    targets = ["70", "80", "90", "95"]
    summary = {"median": {}, "thirds": {}}
    for t in targets:
        summary["median"][t] = median_layer_frac(per_layer, "dense_aware", t)
        summary["thirds"][t] = thirds(per_layer, "dense_aware", t)

    # uniform keep_ratio capturing >=90% mass in the median layer
    uniform_kr_90 = median_layer_frac(per_layer, "dense_aware", "90")
    # per-layer keep_ratio for 90% mass
    per_layer_kr_90 = [pl["dense_aware"]["90"] for pl in per_layer]

    raw = {
        "model": args.model,
        "n_problems": args.n_problems,
        "max_new_tokens": args.max_new_tokens,
        "block_length": args.block_length,
        "threshold": args.threshold,
        "metric": "dense_aware: mean_t |h_j| * ||down_proj[:,j]||_2",
        "capture": "denoising-step forward passes during block-diffusion generate",
        "n_tokens_per_layer": probe.n_tokens[0],
        "targets": targets,
        "summary_dense_aware": summary,
        "uniform_keep_ratio_90pct_median": uniform_kr_90,
        "per_layer_keep_ratio_90pct": per_layer_kr_90,
        "per_layer": per_layer,
        "reference_swiglu_sparse_dllm": {"neurons_for_80pct_mass": 0.69},
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(raw, f, indent=2)
    print(f"[write] {args.out_json}", flush=True)

    write_md(args, raw, per_layer, summary, uniform_kr_90, per_layer_kr_90)
    print(f"[write] {args.out_md}", flush=True)

    # console digest
    print("\n=== captured-mass (neurons%% needed) dense-aware ===")
    print("segment   70%    80%    90%    95%")
    for seg in ("early", "mid", "late"):
        print(f"{seg:<8}" + "".join(
            f"  {summary['thirds'][t][seg]*100:5.1f}" for t in targets))
    print("median  " + "".join(
        f"  {summary['median'][t]*100:5.1f}" for t in targets))
    print(f"\nuniform keep_ratio for >=90%% mass (median layer): {uniform_kr_90:.3f}")


def write_md(args, raw, per_layer, summary, uniform_kr_90, per_layer_kr_90):
    targets = ["70", "80", "90", "95"]
    L = []
    A = L.append
    A("# Nemotron-Labs-Diffusion-8B — MLP SwiGLU captured-mass / skew probe\n")
    A(f"**Model:** {args.model} (34 layers, hidden=4096, intermediate=14336, SwiGLU)\n")
    A(f"**Probe:** {args.n_problems} GSM8K problems, captured over denoising-step "
      f"forward passes during block-diffusion `generate` "
      f"(block_length={args.block_length}, threshold={args.threshold}, "
      f"max_new_tokens={args.max_new_tokens}). "
      f"~{raw['n_tokens_per_layer']:,} token-activations/layer.\n")
    A("**Importance (dense-aware):** per neuron j, "
      "`importance_j = mean_t |h_j| * ||down_proj[:,j]||_2` — the mass each "
      "intermediate neuron contributes to the MLP **output**. "
      "`h = silu(gate_proj(x)) * up_proj(x)`. Table values = **fraction of the "
      "14336 neurons (sorted by importance) needed to capture X% of total mass** "
      "(lower = more skewed = more prunable).\n")

    A("## Captured-mass table (neurons-fraction needed), dense-aware\n")
    A("| segment | 70% | 80% | 90% | 95% |")
    A("|---|---|---|---|---|")
    for seg in ("early", "mid", "late"):
        A("| " + seg + " | " + " | ".join(
            f"{summary['thirds'][t][seg]*100:.1f}%" for t in targets) + " |")
    A("| **median layer** | " + " | ".join(
        f"{summary['median'][t]*100:.1f}%" for t in targets) + " |")
    A("")
    A("Sparse-dLLM SwiGLU reference (Qwen): **~69% of neurons for 80% mass** "
      "(`|h|`-only metric). The dense-aware metric used above is stricter "
      "(weights neurons by their output-row norm).\n")

    # abs-only comparison (median)
    A("### Comparison: plain `|h_j|`-only metric (no down_proj weighting)\n")
    A("| stat | 80% | 90% |")
    A("|---|---|---|")
    A("| median layer | "
      f"{median_layer_frac(per_layer,'abs_only','80')*100:.1f}% | "
      f"{median_layer_frac(per_layer,'abs_only','90')*100:.1f}% |\n")

    # verdict
    med80 = summary["median"]["80"]
    med90 = summary["median"]["90"]
    A("## Feasibility verdict\n")
    if med90 <= 0.55:
        verdict = ("**GO (skewed).** The median layer reaches 90% output mass with "
                   f"only {med90*100:.0f}% of neurons — column sparsity at "
                   f"keep_ratio≈{med90:.2f} preserves ~90% of the MLP output mass.")
    elif med90 <= 0.75:
        verdict = ("**PARTIAL / moderate skew.** 90% mass needs "
                   f"{med90*100:.0f}% of neurons in the median layer — usable but "
                   "modest pruning; per-layer scheduling matters.")
    else:
        verdict = ("**NO-GO-ish (flat).** 90% mass needs "
                   f"{med90*100:.0f}% of neurons — keep_ratio must stay near 1.0 to "
                   "avoid damaging the output; column sparsity buys little.")
    A(verdict + "\n")
    A(f"- 80% mass: median layer needs **{med80*100:.0f}%** of neurons.\n"
      f"- 90% mass: median layer needs **{med90*100:.0f}%** of neurons.\n")

    A("## Recommended starting keep_ratio\n")
    A(f"- **Uniform:** keep_ratio ≈ **{uniform_kr_90:.2f}** captures ~90% output "
      "mass in the median layer. For an accuracy-preserving first port, round up "
      f"(e.g. {min(1.0, uniform_kr_90+0.1):.2f}) to give margin.\n")
    e = thirds(per_layer, "dense_aware", "90")
    spread = max(e.values()) - min(e.values())
    worth = "worth it" if spread >= 0.10 else "marginal"
    A(f"- **Per-layer scheduling ({worth}):** 90%-mass keep_ratio differs by "
      f"third — early≈{e['early']:.2f}, mid≈{e['mid']:.2f}, late≈{e['late']:.2f} "
      f"(spread {spread:.2f}). Mid layers are typically densest (least prunable); "
      "give them a higher keep_ratio and prune early/late harder.\n")
    A("Per-layer 90%-mass keep_ratios (layer 0..33): " +
      ", ".join(f"{v:.2f}" for v in per_layer_kr_90) + "\n")

    A("## Caveat\n")
    A("Captured-mass ≥90% is a **necessary precondition, not a guarantee** of "
      "accuracy. Zeroing the tail still perturbs every downstream layer and "
      "errors compound across denoising steps. The real test is a GSM8K accuracy "
      "run with column sparsity actually applied at the recommended keep_ratio.\n")

    with open(args.out_md, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()

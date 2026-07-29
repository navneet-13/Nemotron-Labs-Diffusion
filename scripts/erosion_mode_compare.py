"""Measure ONE (drift-mode, batch) erosion cell: realized FLOP ratios, %sparse,
combined reduction, MLP keep, force-dense divergence.

Usage:  PYTHONPATH=<repo-root> python scripts/erosion_mode_compare.py <reactive|deferred> <B> [fixed_update] [block_length] [model_id]

fixed_update selects the refresh method (default 8):
  - 8  -> "periodic+drift": FILTER every 8 steps PLUS drift-triggered (our existing method)
  - 0  -> "dynamic_ratio" (Sparse-dLLM-faithful): FILTER at block start only + drift-triggered

Fan independent cells across GPUs with CUDA_VISIBLE_DEVICES. Pairs with
scripts/step_decomposition.py (step counts) and evaluate.py (accuracy/TPF).
"""
import sys, types, pathlib, importlib.util
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("flop_analysis", ROOT / "scripts" / "flop_analysis.py")
fa = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fa)
from sparse_port.loader import load_model
from sparse_port.config import SparseConfig


def build_cfg(reactive, fixed_update=8):
    """The erosion config; reactive_drift, batch, and fixed_update vary.
    fixed_update=0 == Sparse-dLLM-faithful dynamic_ratio (block-start FILTER + drift only).
    base_ratio/tau default to 0.5/0.9 but can be overridden via env (TUNE_BASE/TUNE_TAU)
    so a hyperparameter sweep can price the accuracy/FLOP tradeoff without editing this file."""
    import os
    base_ratio = float(os.environ.get("TUNE_BASE", "0.5"))
    tau = float(os.environ.get("TUNE_TAU", "0.9"))
    return SparseConfig(enabled=True, keep_ratio=-1.0, dynamic=True, tau=tau, base_ratio=base_ratio,
                        fixed_update=fixed_update, per_head=True, pool_kernel_size=3, batched=True,
                        mlp_sparse=True, reactive_drift=reactive)


def main(mode, B, fixed_update=8, block_length=8, model_id=None, nprob=32):
    cfg = build_cfg(mode == "reactive", fixed_update)
    # cadence only fires when 0 < fixed_update < block_length; otherwise it's drift-only
    # (fu=0 sentinel, OR fu>=block_length where i%fu==0 only at the block-start i=0).
    no_cadence = (fixed_update == 0 or fixed_update >= block_length)
    method = f"drift-only(fu{fixed_update})" if no_cadence else f"periodic+drift(fu{fixed_update})"
    # model_id=None -> loader default (8B); pass e.g. nvidia/Nemotron-Labs-Diffusion-3B to override.
    load_kw = {"model_id": model_id} if model_id else {}
    # TUNE_DEVICE_MAP (e.g. "auto") shards across visible GPUs for models > one GPU (14B).
    import os
    dm = os.environ.get("TUNE_DEVICE_MAP")
    if dm:
        load_kw["device_map"] = dm
    model, tok = load_model(device="cuda", dtype=torch.bfloat16, **load_kw)
    set_accum = fa.install_instrumentation()
    questions = fa.load_gsm8k(nprob)
    args = types.SimpleNamespace(block_length=block_length, max_new_tokens=512, threshold=0.9, batch_size=B)
    acc = (fa.run_config_batched(model, tok, questions, cfg, set_accum, args)
           if B > 1 else fa.run_config(model, tok, questions, cfg, set_accum, args))
    ar, mr = acc.realized_ratio(), acc.mlp_realized_ratio()
    comp = fa.per_layer_flops(int(acc.avg_prefix()) + args.block_length)
    red = 100.0 * ((comp["attn_kv"] * (1 - ar) + comp["mlp"] * (1 - mr)) / comp["total"])
    print(f"[{method}|{mode}] B={B}: pct_sparse={acc.pct_sparse():.1f} %dense={100 - acc.pct_sparse():.1f} "
          f"attn_ratio={ar:.3f} mlp_ratio={mr:.3f} attn_red={100 * (1 - ar):.1f}% "
          f"mlp_red={100 * (1 - mr):.1f}% combined={red:.1f}% mlp_keep={acc.avg_mlp_keep_frac():.3f} "
          f"force_dense_share={acc.force_dense_share():.1f}%/{acc.div_steps} bl={block_length}", flush=True)


if __name__ == "__main__":
    fu = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    bl = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    model_id = sys.argv[5] if len(sys.argv) > 5 else None
    main(sys.argv[1], int(sys.argv[2]), fu, bl, model_id=model_id)

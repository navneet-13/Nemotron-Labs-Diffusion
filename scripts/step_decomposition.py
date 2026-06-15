"""Step decomposition for ONE (mode, batch) cell: average denoise forwards per
problem, split into FILTER (dense) vs SPARSE, plus keep fractions / realized ratios.

Usage:  PYTHONPATH=<repo-root> python scripts/step_decomposition.py <reactive|deferred|dense> <B> [fixed_update]

fixed_update (default 8) selects the refresh method for reactive/deferred:
  8 -> periodic+drift (existing);  0 -> dynamic_ratio (Sparse-dLLM-faithful, block-start FILTER + drift).
'dense' = keep_ratio 1.0, every step FILTER (exact-dense parity) -> the baseline.
NOTE: absolute forwards/problem is sample-noisy at small --nprob and drops with
batch (forward amortization); the robust signal is the FILTER/SPARSE *fractions*.
"""
import sys, types, pathlib, importlib.util
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("flop_analysis", ROOT / "scripts" / "flop_analysis.py")
fa = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fa)
from sparse_port.loader import load_model
from sparse_port.config import SparseConfig


def build_cfg(mode, B, fixed_update=8):
    if mode == "dense":
        return SparseConfig(enabled=True, keep_ratio=1.0, dynamic=False, fixed_update=1,
                            per_head=True, pool_kernel_size=3, batched=(B > 1), mlp_sparse=False)
    return SparseConfig(enabled=True, keep_ratio=-1.0, dynamic=True, tau=0.9, base_ratio=0.5,
                        fixed_update=fixed_update, per_head=True, pool_kernel_size=3, batched=True,
                        mlp_sparse=True, reactive_drift=(mode == "reactive"))


def main(mode, B, fixed_update=8, block_length=8, nprob=32):
    cfg = build_cfg(mode, B, fixed_update)
    # cadence only fires when 0 < fixed_update < block_length; else drift-only.
    if mode == "dense":
        method = "dense"
    elif fixed_update == 0 or fixed_update >= block_length:
        method = f"drift-only(fu{fixed_update})"
    else:
        method = f"periodic+drift(fu{fixed_update})"
    model, tok = load_model(device="cuda", dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    set_accum = fa.install_instrumentation()
    questions = fa.load_gsm8k(nprob)
    args = types.SimpleNamespace(block_length=block_length, max_new_tokens=512, threshold=0.9, batch_size=B)
    acc = (fa.run_config_batched(model, tok, questions, cfg, set_accum, args)
           if B > 1 else fa.run_config(model, tok, questions, cfg, set_accum, args))
    fwd = acc.denoise_calls / L / nprob          # denoise forwards / problem
    filt = acc.filter_steps / L / nprob          # FILTER (dense) forwards-equiv / problem
    spar = acc.sparse_steps / L / nprob
    dens = acc.dense_steps / L / nprob
    ctx = acc.ctx_calls / L / nprob              # prefill + post-block refresh (always dense)
    mr, ar = acc.mlp_realized_ratio(), acc.realized_ratio()
    pct_dense = 100 * (filt + dens) / max(filt + spar + dens, 1e-9)
    print(f"[{method}|{mode}] B={B}: denoise_fwd/prob={fwd:.1f} FILTER={filt:.1f} SPARSE={spar:.1f} "
          f"dense_pass={dens:.1f} ctx(refresh)/prob={ctx:.1f} %dense={pct_dense:.1f} "
          f"mlp_keep={acc.avg_mlp_keep_frac():.3f} mlp_ratio={mr:.3f} attn_ratio={ar:.3f} bl={block_length}", flush=True)


if __name__ == "__main__":
    fu = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    bl = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    main(sys.argv[1], int(sys.argv[2]), fu, bl)

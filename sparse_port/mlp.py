"""Delta-cache MLP column-sparsity: pure selection functions + bound forward."""
import torch
import torch.nn.functional as F


def mlp_neuron_importance(act, down_norms):
    """Per-neuron importance = mean over (batch,tokens) of |act| * down-proj column norm.

    act: [B,T,I]; down_norms: [I]; returns [I].

    Batched note: the mean over (batch,tokens) makes this a single batch-shared
    consensus neuron ranking. In batched mode `mlp_idx` is therefore ONE shared
    neuron set for the whole batch, whereas the per-row `out_cache`/`stale_act`
    freeze each row independently — so the delta math stays correct per-row; only
    *which* neurons are approximated is a batch-shared choice.
    """
    abs_act = act.abs()
    importance = (abs_act * down_norms.view(1, 1, -1)).mean(dim=(0, 1))   # [I]
    return importance


def mlp_topk_indices(act, down_norms, keep_ratio):
    """Sorted top-k SwiGLU neuron indices by |act|*down-norm importance.

    k = max(1, int(I * clamp(keep_ratio))); keep_ratio<=0 falls back to 0.5,
    then clamped to [0.01, 1.0]. act: [B,T,I]; down_norms: [I]; returns sorted [k].
    """
    I = act.shape[-1]
    kr = max(0.01, min(1.0, float(keep_ratio if keep_ratio > 0 else 0.5)))
    k = max(1, int(I * kr))
    imp = mlp_neuron_importance(act, down_norms)
    idx = torch.topk(imp, k=k, dim=-1).indices
    return idx.sort().values


def sparse_mlp_forward(self, x):
    """Delta-cache SwiGLU MLP forward, bound onto each Ministral3MLP by the patch.

    Mirrors Sparse-dLLM `Fast_dLLM_QwenMLP.sparse_static_forward`:
      - cache_state 0 (DENSE) / disabled  -> exact original forward (parity).
      - cache_state 1 (FILTER) -> full dense `down(act_fn(gate(x))*up(x))`; pick top-k
        kept neurons; cache idx / stale_act[idx] / full out. Return the full out.
      - cache_state 2 (SPARSE) -> recompute kept neurons only, add the delta of their
        change since filter-time onto the cached full out. Dropped neurons stay frozen.

    Keep-ratio choice at the FILTER step (mirrors Sparse-dLLM decoder L1626-1633):
      - ADAPTIVE attention mode (cfg.adaptive: keep_ratio == -1 or dynamic) -> the MLP
        follows ATTENTION'S per-step computed ratio, read from
        ctx.last_keep_ratio[layer_idx] (attention stashes it before the MLP runs in the
        same layer), falling back to cfg.base_ratio on the first filter of a block.
      - STATIC (non-adaptive) attention mode -> the MLP uses the configured fixed
        cfg.mlp_keep_ratio. `mlp_keep_ratio` is thus the documented override ONLY for
        static mode.
    At ratio==1.0 (static mlp_keep_ratio=1.0) this is EXACTLY dense: out_cache +
    down(fresh - stale) over ALL neurons == down(fresh).
    """
    ctx = getattr(self, "_sparse_ctx", None)
    if ctx is None or not ctx.cfg.enabled or not ctx.cfg.mlp_sparse:
        return self._orig_forward(x)

    L = self.layer_idx
    cfg = ctx.cfg
    # Reactive mode: follow the SAME-step per-layer dense/sparse decision attention made
    # (ctx.layer_cache_state[L]) so the MLP filters/sparse-attends in lockstep with its
    # own attention layer. Deferred mode (and before the first forward sets it): use the
    # loop-scheduled shared ctx.cache_state -- byte-identical to the original.
    #
    # CRITICAL: only honor the per-layer reactive state on DENOISE steps (ctx.cache_state
    # in {1,2}). On a dense forward the generate loop sets ctx.cache_state=0 and attention
    # returns via the passthrough BEFORE _reactive_drift_step runs, so layer_cache_state[L]
    # is STALE (the last denoise step's value, usually 2). Gating on ctx.cache_state != 0
    # makes the MLP fall through to the dense _orig_forward on the post-block causal
    # refresh, keeping the refreshed KV cache / next-block seed correct.
    if (cfg.reactive_drift and cfg.dynamic and ctx.cache_state != 0
            and ctx.layer_cache_state[L] is not None):
        cache_state = ctx.layer_cache_state[L]
    else:
        cache_state = ctx.cache_state
    if cache_state == 0:
        return self._orig_forward(x)

    # Lazy-init the down-proj column norms ([I]) used for importance weighting.
    if getattr(self, "_down_norms", None) is None:
        self._down_norms = torch.linalg.norm(self.down_proj.weight.detach(), dim=0)

    if cache_state == 1:  # FILTER: full dense + recache.
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = self.act_fn(gate) * up                 # [B,T,I]
        out_full = self.down_proj(act)               # [B,T,H]
        if cfg.adaptive:
            # Adaptive mode: follow attention's per-step ratio (mirrors Sparse-dLLM decoder L1626-1633).
            kr = ctx.last_keep_ratio[L] if ctx.last_keep_ratio[L] is not None else cfg.base_ratio
        else:
            kr = cfg.mlp_keep_ratio
        idx = mlp_topk_indices(act, self._down_norms, kr)
        ctx.mlp_idx[L] = idx
        ctx.mlp_stale_act[L] = act[..., idx].detach()
        ctx.mlp_out_cache[L] = out_full.detach()
        return out_full

    # cache_state == 2: SPARSE delta path.
    idx = ctx.mlp_idx[L]
    if idx is None:                                  # no FILTER ran yet -> dense fallback.
        return self._orig_forward(x)
    Wg = self.gate_proj.weight[idx]                  # [k,H]
    Wu = self.up_proj.weight[idx]                    # [k,H]
    act_s = self.act_fn(F.linear(x, Wg)) * F.linear(x, Wu)   # [B,T,k]
    delta_act = act_s - ctx.mlp_stale_act[L]         # [B,T,k]
    Wd = self.down_proj.weight[:, idx]               # [H,k]
    delta = F.linear(delta_act, Wd)                  # [B,T,H]
    return ctx.mlp_out_cache[L] + delta

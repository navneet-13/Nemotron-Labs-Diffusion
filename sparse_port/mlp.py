"""Delta-cache MLP column-sparsity: pure selection functions.

(The bound `sparse_mlp_forward` and patch wiring are added in Task M2.)
"""
import torch


def mlp_neuron_importance(act, down_norms):
    """Per-neuron importance = mean over (batch,tokens) of |act| * down-proj column norm.

    act: [B,T,I]; down_norms: [I]; returns [I].
    """
    change = act.abs()
    importance = (change * down_norms.view(1, 1, -1)).mean(dim=(0, 1))   # [I]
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

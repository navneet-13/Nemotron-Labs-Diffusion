"""Monkeypatch the loaded attention modules + attach a shared SparseContext.

`apply_sparse_patch` swaps each attention module's `forward` for
`sparse_attention_forward` (saving the original as `_orig_forward`) and attaches one
shared `SparseContext` as `_sparse_ctx`. `remove_sparse_patch` fully restores the model.
"""
from sparse_port.context import SparseContext
from sparse_port.attention import sparse_attention_forward
from sparse_port.mlp import sparse_mlp_forward


def _iter_attention_modules(model):
    for module in model.modules():
        # The Ministral3Attention module is the only one exposing q/k/v_proj.
        if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
            yield module


def _iter_mlp_modules(model):
    for module in model.modules():
        # The Ministral3MLP module is the only one exposing gate/up/down_proj.
        if (hasattr(module, "gate_proj") and hasattr(module, "up_proj")
                and hasattr(module, "down_proj")):
            yield module


def apply_sparse_patch(model, cfg):
    mods = list(_iter_attention_modules(model))
    num_layers = len(mods)
    ctx = SparseContext(cfg, num_layers)
    for layer_idx, m in enumerate(mods):
        if not hasattr(m, "_orig_forward"):
            m._orig_forward = m.forward
        m.forward = sparse_attention_forward.__get__(m, type(m))
        m._sparse_ctx = ctx
        if not hasattr(m, "layer_idx"):
            m.layer_idx = layer_idx
    # MLP delta-cache patch: separate modules (gate/up/down_proj) sharing the SAME ctx.
    # Indexed by MLP order == decoder-layer order, on an independent `layer_idx` so the
    # attention KV-cache layer_idx is never clobbered.
    if cfg.mlp_sparse:
        for layer_idx, m in enumerate(_iter_mlp_modules(model)):
            if not hasattr(m, "_orig_forward"):
                m._orig_forward = m.forward
            m.forward = sparse_mlp_forward.__get__(m, type(m))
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
    for m in _iter_mlp_modules(model):
        if hasattr(m, "_orig_forward"):
            m.forward = m._orig_forward
            del m._orig_forward
        if hasattr(m, "_sparse_ctx"):
            del m._sparse_ctx
    if hasattr(model, "_sparse_ctx"):
        del model._sparse_ctx

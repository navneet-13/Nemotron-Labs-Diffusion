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
    """Build a small randomly-initialized model from the SAME custom config class
    (NemotronLabsDiffusionConfig), so attention internals match the real model.
    No weight download (config + remote code are cached). Returns (model, config).
    Field names verified against the cached config: num_hidden_layers, hidden_size,
    num_attention_heads, num_key_value_heads, head_dim, intermediate_size, vocab_size.
    Diffusion/bidirectional mode (dlm_paradigm="bidirectional") is left at its default.
    """
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    # Shrink. Field names verified against NemotronLabsDiffusionConfig.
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

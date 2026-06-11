import torch


def test_sparse_generate_keep_all_matches_dense(tiny):
    """keep_ratio=1.0 + filter-every-step must reproduce dense generation token-for-token."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out_dense, _ = sparse_generate(model, prompt, SparseConfig(enabled=False),
                                   max_new_tokens=16, block_length=8)
    out_sparse, _ = sparse_generate(model, prompt,
                                    SparseConfig(keep_ratio=1.0, fixed_update=1, pool_kernel_size=1),
                                    max_new_tokens=16, block_length=8)
    assert torch.equal(out_dense, out_sparse)


def test_sparse_generate_returns_nfe(tiny):
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out, nfe = sparse_generate(model, prompt, SparseConfig(keep_ratio=0.5, fixed_update=4),
                               max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and isinstance(nfe, (int, float)) and nfe > 0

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


def test_sparse_path_keep_all_matches_dense(tiny):
    """fixed_update=2 forces alternating FILTER/SPARSE so the SPARSE branch (state 2)
    actually runs. With keep_ratio=1.0 the sparse prefix == full prefix, so output must
    equal dense token-for-token. This gates state-2 correctness (prefix pruning path)."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out_dense, _ = sparse_generate(model, prompt, SparseConfig(enabled=False),
                                   max_new_tokens=16, block_length=8)
    out_sparse, _ = sparse_generate(model, prompt,
                                    SparseConfig(keep_ratio=1.0, fixed_update=2, pool_kernel_size=1),
                                    max_new_tokens=16, block_length=8)
    assert torch.equal(out_dense, out_sparse)


def test_sparse_prefix_is_shorter(tiny):
    """With keep_ratio=0.5 the stored sparse prefix is ~0.5x the committed prefix length."""
    import sparse_port.attention as att
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    records = []  # (full_prefix_len, sparse_prefix_len)
    orig = att.sparse_topk_filtering

    def spy(q, k, v, keep_ratio, n_kv_heads, **kw):
        sk, sv, idx = orig(q, k, v, keep_ratio, n_kv_heads, **kw)
        records.append((k.shape[2], sk.shape[2]))
        return sk, sv, idx

    att.sparse_topk_filtering = spy
    try:
        sparse_generate(model, prompt, SparseConfig(keep_ratio=0.5, pool_kernel_size=1),
                        max_new_tokens=16, block_length=8)
    finally:
        att.sparse_topk_filtering = orig

    assert records, "FILTER step never pruned a prefix"
    full, sparse = records[0]
    assert full >= 4
    assert sparse == round(full * 0.5)
    assert sparse < full


def test_sparse_generate_returns_nfe(tiny):
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out, nfe = sparse_generate(model, prompt, SparseConfig(keep_ratio=0.5, fixed_update=4),
                               max_new_tokens=16, block_length=8)
    assert out.shape[1] >= 8 and isinstance(nfe, (int, float)) and nfe > 0

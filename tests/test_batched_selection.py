import torch
from sparse_port.selection import sparse_topk_filtering_batched


def test_per_sequence_indices_can_differ():
    torch.manual_seed(2)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 2, 32, 16); v = torch.randn(2, 2, 32, 16)
    sk, sv, idx = sparse_topk_filtering_batched(q, k, v, keep_ratio=0.25, n_kv_heads=2,
                                                per_head=True, pool_kernel_size=1)
    assert idx.shape == (2, 2, 8)
    # the two sequences should not be forced identical
    assert not torch.equal(idx[0], idx[1])


def test_batched_gather_matches_index():
    q = torch.randn(3, 4, 8, 16); k = torch.randn(3, 2, 20, 16); v = torch.randn(3, 2, 20, 16)
    sk, sv, idx = sparse_topk_filtering_batched(q, k, v, keep_ratio=0.5, n_kv_heads=2,
                                                per_head=True, pool_kernel_size=1)
    exp = torch.gather(k, 2, idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1]))
    assert torch.equal(sk, exp) and sk.shape == (3, 2, 10, 16)


def test_attention_batched_filter_routes_through_batched_selector(tiny):
    """cfg.batched=True routes the FILTER path through the per-sequence selector on a
    B=2 batch: the stored sparse prefix has batch dim 2 and per-row columns may differ."""
    from sparse_port.patch import apply_sparse_patch, remove_sparse_patch
    from sparse_port.config import SparseConfig
    model, cfg = tiny
    ctx = apply_sparse_patch(
        model, SparseConfig(keep_ratio=0.5, pool_kernel_size=1, batched=True)
    )
    try:
        prompt = torch.randint(0, cfg.vocab_size, (2, 32))
        with torch.no_grad():
            pkv = model(prompt, use_cache=True).past_key_values

        block = torch.randint(0, cfg.vocab_size, (2, 4))
        ctx.cache_state = 1
        with torch.no_grad():
            model(block, past_key_values=pkv, use_cache=False)   # filter: prune prefix
        assert ctx.sparse_cache.is_set(0)
        sk = ctx.sparse_cache.get(0)[0]
        n_kv = model.config.num_key_value_heads
        keep_num = round(32 * 0.5)
        head_dim = model.config.head_dim
        # Rectangular per-sequence sparse prefix [B, Hkv, keep_num, D].
        assert sk.shape == (2, n_kv, keep_num, head_dim)
        # A sparse step over the batch must run end-to-end.
        ctx.cache_state = 2
        with torch.no_grad():
            out = model(block, past_key_values=pkv, use_cache=False)
        assert out is not None
    finally:
        remove_sparse_patch(model)

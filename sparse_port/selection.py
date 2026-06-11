"""Pure column-selection. A 'column' is a KV-cache key position (seq axis)."""
import torch
import torch.nn.functional as F


def head_importance(query_states, dense_k, n_kv_heads, per_head=True):
    """Importance of each key position. q:[B,Hq,q_len,D], k:[B,Hkv,S,D] -> see returns.

    Returns [B, Hkv, S] if per_head else [B, S]. Query is mean-pooled over q_len, scored
    against keys (q-heads grouped into kv-heads by mean within each GQA group)."""
    B, Hq, q_len, D = query_states.shape
    S = dense_k.shape[2]
    groups = Hq // n_kv_heads
    avg_q = query_states.mean(dim=2)                      # [B, Hq, D]
    # expand keys to q-head count for scoring
    k_rep = dense_k.repeat_interleave(groups, dim=1)      # [B, Hq, S, D]
    scores = torch.einsum("bhd,bhsd->bhs", avg_q, k_rep)  # [B, Hq, S]
    if per_head:
        scores = scores.view(B, n_kv_heads, groups, S).mean(dim=2)   # [B, Hkv, S]
    else:
        scores = scores.mean(dim=1)                                  # [B, S]
    return scores


def _select_indices(importance, keep_num, pool_kernel_size):
    """importance: [..., S] -> top-keep_num indices (sorted ascending), shape [..., keep_num]."""
    scored = importance
    if pool_kernel_size and pool_kernel_size > 1:
        pad = pool_kernel_size // 2
        scored = F.max_pool1d(importance, kernel_size=pool_kernel_size, stride=1, padding=pad)
        scored = scored[..., : importance.shape[-1]]
    idx = scored.topk(keep_num, dim=-1).indices
    return idx.sort(dim=-1).values


def sparse_topk_filtering(query_states, dense_k, dense_v, keep_ratio, n_kv_heads,
                          per_head=True, pool_kernel_size=3):
    """Select keep_ratio fraction of key columns (batch-consensus: one shared mask).

    Returns (sparse_k, sparse_v, keep_indices) with keep_indices [B, n_kv_heads, keep_num]."""
    B, Hkv, S, D = dense_k.shape
    keep_num = max(1, int(round(S * keep_ratio)))
    imp = head_importance(query_states, dense_k, n_kv_heads, per_head=per_head)  # [B,Hkv,S] or [B,S]
    imp = imp.mean(dim=0)                                  # consensus over batch
    if per_head:
        idx = _select_indices(imp, keep_num, pool_kernel_size)        # [Hkv, keep_num]
    else:
        idx = _select_indices(imp, keep_num, pool_kernel_size)        # [keep_num]
        idx = idx.unsqueeze(0).expand(Hkv, -1)
    keep_indices = idx.unsqueeze(0).expand(B, -1, -1)                 # [B, Hkv, keep_num]
    gather_idx = keep_indices.unsqueeze(-1).expand(-1, -1, -1, D)
    sparse_k = torch.gather(dense_k, 2, gather_idx)
    sparse_v = torch.gather(dense_v, 2, gather_idx)
    return sparse_k, sparse_v, keep_indices


def sparse_topk_filtering_batched(query_states, dense_k, dense_v, keep_ratio, n_kv_heads,
                                  per_head=True, pool_kernel_size=3):
    """Per-sequence selection: NO batch consensus, each row keeps its OWN columns.

    Unlike `sparse_topk_filtering` there is no `importance.mean(dim=0)`; the top-k is
    taken per-row so the two sequences in a batch may keep different prefix positions.
    keep_num is equal across rows (only the indices differ), so the gathered output is
    rectangular [B, n_kv_heads, keep_num, D] and SDPA handles the per-row index variation
    natively. Returns (sparse_k, sparse_v, keep_indices) with keep_indices
    [B, n_kv_heads, keep_num]."""
    B, Hkv, S, D = dense_k.shape
    keep_num = max(1, int(round(S * keep_ratio)))
    imp = head_importance(query_states, dense_k, n_kv_heads, per_head=per_head)  # [B,Hkv,S] or [B,S]
    if not per_head:
        imp = imp.unsqueeze(1).expand(B, Hkv, S)
    idx = _select_indices(imp, keep_num, pool_kernel_size)        # [B, Hkv, keep_num]
    gather_idx = idx.unsqueeze(-1).expand(-1, -1, -1, D)
    sparse_k = torch.gather(dense_k, 2, gather_idx)
    sparse_v = torch.gather(dense_v, 2, gather_idx)
    return sparse_k, sparse_v, idx

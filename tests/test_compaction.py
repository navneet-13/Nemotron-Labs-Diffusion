"""Task 10: compact the sparse KV cache + drift refs when sequences finish mid-batch.

The Sparse-dLLM bug this guards against: when finished batch rows are dropped, the
per-sequence sparse state (sparse cache rows AND per-row dynamic_ref rows) must be
dropped in lockstep with the surviving batch rows, or it misaligns.
"""
import torch

from sparse_port.cache import SparseKVCache
from sparse_port.context import SparseContext
from sparse_port.config import SparseConfig


def test_cache_compact_drops_finished_rows():
    c = SparseKVCache(num_layers=1)
    c.set(0, torch.arange(3 * 2 * 4 * 8).float().reshape(3, 2, 4, 8),
          torch.zeros(3, 2, 4, 8))
    keep = torch.tensor([True, False, True])
    c.compact(keep)
    assert c.get(0)[0].shape[0] == 2
    assert c.get(0)[1].shape[0] == 2
    # the surviving rows are the original rows 0 and 2, in order
    expected = torch.arange(3 * 2 * 4 * 8).float().reshape(3, 2, 4, 8)[keep]
    assert torch.equal(c.get(0)[0], expected)


def test_context_compact_aligns_refs_and_cache():
    ctx = SparseContext(SparseConfig(batched=True), num_layers=1)
    ctx.sparse_cache.set(0, torch.zeros(3, 2, 4, 8), torch.zeros(3, 2, 4, 8))
    ctx.dynamic_ref[0] = torch.arange(3 * 5).float().reshape(3, 5)
    ctx.compact(torch.tensor([True, False, True]))
    assert ctx.sparse_cache.get(0)[0].shape[0] == 2
    assert ctx.dynamic_ref[0].shape[0] == 2
    # surviving ref rows are rows 0 and 2 of the original
    assert torch.equal(ctx.dynamic_ref[0],
                       torch.arange(3 * 5).float().reshape(3, 5)[[0, 2]])


def test_context_compact_handles_none_refs():
    """dynamic_ref entries that are None (layer never filtered yet) stay None."""
    ctx = SparseContext(SparseConfig(batched=True), num_layers=3)
    ctx.sparse_cache.set(0, torch.zeros(3, 2, 4, 8), torch.zeros(3, 2, 4, 8))
    # layer 0 has a ref, layers 1 and 2 do not (None)
    ctx.dynamic_ref[0] = torch.zeros(3, 5)
    ctx.dynamic_ref[1] = None
    ctx.dynamic_ref[2] = None
    ctx.compact(torch.tensor([True, False, True]))
    assert ctx.dynamic_ref[0].shape[0] == 2
    assert ctx.dynamic_ref[1] is None
    assert ctx.dynamic_ref[2] is None
    # last_keep_ratio is per-LAYER floats, NOT per-row -> untouched by compaction
    assert len(ctx.last_keep_ratio) == 3

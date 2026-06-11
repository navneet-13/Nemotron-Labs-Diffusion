"""CPU tests for the Task-11 batched-eval LEFT-padding helper."""
import torch

from evaluate import left_pad


def test_left_pad_right_aligns_and_masks():
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([7, 8, 9, 10, 11])
    ids, mask = left_pad([a, b], pad_id=0)
    assert ids.shape == (2, 5) and mask.shape == (2, 5)
    # real tokens are right-aligned
    assert torch.equal(ids[0], torch.tensor([0, 0, 1, 2, 3]))
    assert torch.equal(ids[1], torch.tensor([7, 8, 9, 10, 11]))
    # mask marks exactly the real (right-aligned) positions
    assert torch.equal(mask[0], torch.tensor([0, 0, 1, 1, 1]))
    assert torch.equal(mask[1], torch.tensor([1, 1, 1, 1, 1]))
    # generation edge (last column) is real for every row
    assert mask[:, -1].all()


def test_left_pad_equal_length_no_pad():
    a = torch.tensor([1, 2])
    b = torch.tensor([3, 4])
    ids, mask = left_pad([a, b], pad_id=99)
    assert (mask == 1).all()
    assert torch.equal(ids, torch.tensor([[1, 2], [3, 4]]))


def test_left_pad_uses_pad_id():
    ids, mask = left_pad([torch.tensor([5]), torch.tensor([6, 7, 8])], pad_id=42)
    assert ids[0, 0].item() == 42 and ids[0, 1].item() == 42
    assert mask[0].tolist() == [0, 0, 1]


def test_left_pad_masking_parity_fp32_tiny(tiny):
    """LEFT-padding must not change a real sequence's generation.

    Deterministic masking-parity check on the tiny fp32 CPU model (no bf16, no GPU):
    `sparse_generate` on an UNPADDED single prompt vs the SAME prompt left-padded with
    K pad tokens (+ attention_mask, batched=True) must yield identical generated ids,
    token-for-token. keep_ratio=1.0 keeps every prefix column so the two runs select an
    identical set of REAL columns (only the masked pad columns differ), isolating the
    pad-masking + per-row position_ids plumbing. A divergence here would signal a real
    masking bug (at fp32 there is no batched-GEMM nondeterminism to hide behind)."""
    from sparse_port.generate import sparse_generate
    from sparse_port.config import SparseConfig

    model, cfg = tiny
    torch.manual_seed(7)
    seq = torch.randint(0, cfg.vocab_size, (10,))
    cfg_kw = dict(enabled=True, keep_ratio=1.0, fixed_update=1, pool_kernel_size=1,
                  batched=True)

    # Unpadded reference (no attention_mask).
    ref_ids, _ = sparse_generate(model, seq.unsqueeze(0), SparseConfig(**cfg_kw),
                                 max_new_tokens=16, block_length=8, eos_token_id=None)
    ref_gen = ref_ids[:, seq.numel():]

    # Same prompt, LEFT-padded with K pad tokens + matching attention_mask.
    K = 5
    pad_id = 0
    padded = torch.cat([torch.full((K,), pad_id, dtype=torch.long), seq]).unsqueeze(0)
    mask = torch.cat([torch.zeros(K, dtype=torch.long),
                      torch.ones(seq.numel(), dtype=torch.long)]).unsqueeze(0)
    pad_ids, _ = sparse_generate(model, padded, SparseConfig(**cfg_kw),
                                 max_new_tokens=16, block_length=8, eos_token_id=None,
                                 attention_mask=mask)
    pad_gen = pad_ids[:, padded.shape[1]:]

    assert pad_gen.shape == ref_gen.shape
    assert torch.equal(pad_gen, ref_gen), (
        f"left-pad changed the generation:\n  unpadded={ref_gen.tolist()}\n"
        f"  padded  ={pad_gen.tolist()}")

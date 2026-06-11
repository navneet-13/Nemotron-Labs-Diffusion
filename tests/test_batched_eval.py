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

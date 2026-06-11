import torch


def test_tiny_model_forward(tiny):
    model, cfg = tiny
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        out = model(ids)
    assert out is not None

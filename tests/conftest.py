import pytest
import torch


@pytest.fixture(scope="session")
def tiny():
    from sparse_port.loader import tiny_model
    torch.manual_seed(0)
    model, cfg = tiny_model()
    return model, cfg

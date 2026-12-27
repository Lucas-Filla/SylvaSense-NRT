import torch

from src.metrics import IGNORE
from train import loss_fn


def test_loss_ignores_ignored_pixels():
    target = torch.tensor([[[[1, 0, IGNORE]]]])
    a = loss_fn(torch.tensor([[[[2.0, -2.0, 9.0]]]]), target)
    b = loss_fn(torch.tensor([[[[2.0, -2.0, -9.0]]]]), target)
    assert torch.isclose(a, b)

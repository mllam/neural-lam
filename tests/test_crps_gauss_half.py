"""Regression tests for Gaussian CRPS with positive FP16 scales."""

# Third-party
import pytest
import torch

# First-party
from neural_lam.metrics import crps_gauss


@pytest.mark.parametrize("scale", [1e-4, 2**-24])
@pytest.mark.parametrize("value", [-10.0, 10.0])
def test_crps_gauss_half_positive_scale(value, scale):
    pred = torch.full((1, 1, 1), value, dtype=torch.float16, requires_grad=True)
    std = torch.full_like(pred, scale, requires_grad=True)
    loss = crps_gauss(pred, torch.zeros_like(pred), std).sum()
    dp, ds = torch.autograd.grad(loss, (pred, std))
    torch.testing.assert_close(loss, pred.detach().abs().sum())
    torch.testing.assert_close(dp, pred.detach().sign())
    torch.testing.assert_close(ds, torch.full_like(std, -(torch.pi**-0.5)))

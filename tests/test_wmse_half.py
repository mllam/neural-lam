"""Regression tests for normalized FP16 residuals."""

# Third-party
import pytest
import torch

# First-party
from neural_lam.metrics import wmse


@pytest.mark.parametrize("scale", [300.0, 1e-4])
def test_wmse_half_positive_scale(scale):
    pred = torch.full((1, 1, 1), scale, dtype=torch.float16)
    result = wmse(pred, torch.zeros_like(pred), pred.clone())
    torch.testing.assert_close(result, torch.ones(1, dtype=pred.dtype))


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [300.0, 1e-4])
def test_wmse_half_unit_weights_under_autocast(amp_dtype, scale):
    pred = torch.full((1, 1, 1), scale, dtype=torch.float16)
    with torch.autocast("cpu", dtype=amp_dtype):
        result = wmse(pred, torch.zeros_like(pred), torch.ones_like(pred))
    torch.testing.assert_close(result, pred.float().square().reshape(1))


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [300.0, 1e-4])
def test_wmse_half_extreme_weights_under_autocast(amp_dtype, scale):
    pred = torch.full((1, 1, 1), scale, dtype=torch.float16)
    with torch.autocast("cpu", dtype=amp_dtype):
        result = wmse(pred, torch.zeros_like(pred), pred.clone())
    torch.testing.assert_close(result, torch.ones(1, dtype=torch.float32))


def test_wmse_half_nested_autocast_disabled():
    pred = torch.full((1, 1, 1), 300.0, dtype=torch.float16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.autocast("cpu", enabled=False):
            result = wmse(pred, torch.zeros_like(pred), pred.clone())
    torch.testing.assert_close(result, torch.ones(1, dtype=torch.float16))

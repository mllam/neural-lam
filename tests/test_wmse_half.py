"""Regression tests for normalized FP16 residuals."""

import pytest
import torch

from neural_lam.metrics import wmse


@pytest.mark.parametrize("scale", [300.0, 1e-4])
def test_wmse_half_positive_scale(scale):
    pred = torch.full((1, 1, 1), scale, dtype=torch.float16)
    result = wmse(pred, torch.zeros_like(pred), pred.clone())
    torch.testing.assert_close(result, torch.ones(1, dtype=pred.dtype))

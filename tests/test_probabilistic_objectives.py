# Third-party
import pytest
import torch

# First-party
from neural_lam.metrics import (
    DEFINED_METRICS,
    crps_gauss,
    get_metric,
    mae,
    mse,
    nll,
    requires_ensemble,
    requires_pred_std,
    wmae,
    wmse,
)


def _single_residual_case(residual=1.0):
    """Create a minimal broadcast-friendly prediction/target pair."""
    pred = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
    target = torch.full_like(pred, residual)
    return pred, target


def test_wmse_rewards_variance_inflation_for_fixed_residual():
    pred, target = _single_residual_case()

    base_std = torch.tensor([1.0], dtype=torch.float32)
    doubled_std = torch.tensor([2.0], dtype=torch.float32)

    base_loss = wmse(pred, target, base_std)
    doubled_loss = wmse(pred, target, doubled_std)

    torch.testing.assert_close(doubled_loss, base_loss / 4)


def test_wmae_rewards_variance_inflation_for_fixed_residual():
    pred, target = _single_residual_case()

    base_std = torch.tensor([1.0], dtype=torch.float32)
    doubled_std = torch.tensor([2.0], dtype=torch.float32)

    base_loss = wmae(pred, target, base_std)
    doubled_loss = wmae(pred, target, doubled_std)

    torch.testing.assert_close(doubled_loss, base_loss / 2)


def test_nll_prefers_calibrated_std_to_extreme_scales():
    pred, target = _single_residual_case()

    too_small_std = torch.tensor([0.2], dtype=torch.float32)
    residual_scale_std = torch.tensor([1.0], dtype=torch.float32)
    too_large_std = torch.tensor([5.0], dtype=torch.float32)

    small_loss = nll(pred, target, too_small_std)
    residual_scale_loss = nll(pred, target, residual_scale_std)
    large_loss = nll(pred, target, too_large_std)

    assert torch.all(residual_scale_loss < small_loss)
    assert torch.all(residual_scale_loss < large_loss)


def test_crps_gauss_prefers_calibrated_std_to_extreme_scales():
    pred, target = _single_residual_case()

    too_small_std = torch.tensor([0.2], dtype=torch.float32)
    residual_scale_std = torch.tensor([1.0], dtype=torch.float32)
    too_large_std = torch.tensor([5.0], dtype=torch.float32)

    small_loss = crps_gauss(pred, target, too_small_std)
    residual_scale_loss = crps_gauss(pred, target, residual_scale_std)
    large_loss = crps_gauss(pred, target, too_large_std)

    assert torch.all(residual_scale_loss < small_loss)
    assert torch.all(residual_scale_loss < large_loss)


@pytest.mark.parametrize("metric", (mse, mae))
def test_unweighted_metrics_ignore_pred_std(metric):
    pred = torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]], dtype=torch.float32)
    target = torch.tensor([[[[1.0, 0.0], [1.0, 5.0]]]], dtype=torch.float32)
    pred_std = torch.tensor([1.5, 0.5], dtype=torch.float32)

    torch.testing.assert_close(
        metric(pred, target), metric(pred, target, pred_std)
    )


@pytest.mark.parametrize("metric_name", sorted(DEFINED_METRICS))
def test_pred_std_requirement_matches_declaration(metric_name):
    """A metric is callable without a pred_std iff it declares one optional."""
    metric = get_metric(metric_name)
    pred, target = _single_residual_case()

    if requires_ensemble(metric):
        pred = pred.unsqueeze(1).expand(-1, 2, -1, -1, -1)
    if requires_pred_std(metric):
        with pytest.raises(TypeError, match="pred_std"):
            metric(pred, target)
    else:
        metric(pred, target)


def test_probabilistic_losses_support_pred_std_broadcasting():
    pred = torch.tensor(
        [[[[0.0, 1.0], [2.0, 3.0]]]],
        dtype=torch.float32,
    )
    target = torch.tensor(
        [[[[1.0, 0.0], [1.0, 5.0]]]],
        dtype=torch.float32,
    )
    pred_std_broadcast = torch.tensor([1.5, 0.5], dtype=torch.float32)
    pred_std_full = pred_std_broadcast.view(1, 1, 1, 2).expand_as(pred)

    torch.testing.assert_close(
        nll(
            pred,
            target,
            pred_std_broadcast,
            average_grid=False,
            sum_vars=False,
        ),
        nll(
            pred,
            target,
            pred_std_full,
            average_grid=False,
            sum_vars=False,
        ),
    )
    torch.testing.assert_close(
        crps_gauss(
            pred,
            target,
            pred_std_broadcast,
            average_grid=False,
            sum_vars=False,
        ),
        crps_gauss(
            pred,
            target,
            pred_std_full,
            average_grid=False,
            sum_vars=False,
        ),
    )


@pytest.mark.parametrize("scale", [300.0, 1e-4])
def test_nll_half_extreme_positive_scales_finite_and_differentiable(scale):
    pred = torch.full((1, 1, 1), scale, dtype=torch.float16, requires_grad=True)
    target = torch.zeros_like(pred)
    std = torch.full_like(pred, scale, requires_grad=True)

    loss = nll(pred, target, std).sum()
    pred_fp32 = pred.detach().float().requires_grad_(True)
    std_fp32 = std.detach().float().requires_grad_(True)
    expected = nll(pred_fp32, target.float(), std_fp32).sum()

    assert loss.dtype == torch.float16
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected.half(), rtol=1e-2, atol=1e-2)

    dp, ds = torch.autograd.grad(loss, (pred, std))
    dp_ref, ds_ref = torch.autograd.grad(expected, (pred_fp32, std_fp32))
    assert torch.isfinite(dp)
    assert torch.isfinite(ds)
    torch.testing.assert_close(dp, dp_ref.half(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ds, ds_ref.half(), rtol=1e-2, atol=1e-2)


def test_nll_half_subnormal_scale_value_matches_fp32():
    scale = 2**-24
    pred = torch.full((1, 1, 1), scale, dtype=torch.float16)
    target = torch.zeros_like(pred)
    std = torch.full_like(pred, scale)

    loss = nll(pred, target, std)
    expected = nll(pred.float(), target.float(), std.float())

    assert loss.dtype == torch.float16
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected.half(), rtol=1e-2, atol=1e-2)


def test_nll_half_mixed_dtypes_does_not_overflow():
    pred = torch.full((1, 1, 1), 300.0, dtype=torch.float16)
    std = torch.full_like(pred, 300.0)
    target = torch.zeros((1, 1, 1), dtype=torch.float32)

    loss = nll(pred, target, std)
    expected = nll(pred.float(), target, std.float())

    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [300.0, 1e-4])
def test_nll_half_under_autocast_keeps_fp32(amp_dtype, scale):
    pred = torch.full((1, 1, 1), scale, dtype=torch.float16)
    target = torch.zeros_like(pred)
    std = torch.full_like(pred, scale)

    with torch.autocast("cpu", dtype=amp_dtype):
        loss = nll(pred, target, std)

    expected = nll(pred.float(), target.float(), std.float())
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected)

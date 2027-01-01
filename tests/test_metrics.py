"""Direct unit tests for metric lookup and dispatch."""

# Third-party
import pytest
import torch

# First-party
from neural_lam.metrics import (
    DEFINED_METRICS,
    get_metric,
    requires_ensemble,
    requires_pred_std,
)


def _single_residual_case() -> tuple[torch.Tensor, torch.Tensor]:
    pred = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
    target = torch.full_like(pred, 1.0)
    return pred, target


@pytest.mark.parametrize("metric_name", sorted(DEFINED_METRICS))
def test_get_metric_is_case_insensitive(metric_name):
    assert get_metric(metric_name) is DEFINED_METRICS[metric_name]
    assert get_metric(metric_name.upper()) is DEFINED_METRICS[metric_name]


def test_get_metric_rejects_unknown_name_with_value_error():
    with pytest.raises(
        ValueError, match="Unknown metric: 'not_a_metric'"
    ) as exc_info:
        get_metric("not_a_metric")
    for name in DEFINED_METRICS:
        assert repr(name) in str(exc_info.value)


@pytest.mark.parametrize("metric_name", sorted(DEFINED_METRICS))
def test_every_defined_metric_is_callable(metric_name):
    metric = get_metric(metric_name)
    pred, target = _single_residual_case()
    if requires_ensemble(metric):
        pred = pred.unsqueeze(1).expand(-1, 2, -1, -1, -1)
    if requires_pred_std(metric):
        result = metric(pred, target, torch.ones_like(target))
    else:
        result = metric(pred, target)
    assert result.numel() > 0
    assert torch.isfinite(result).all()

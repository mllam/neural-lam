"""Verify evaluation metrics against forecasts in physical units."""

# Standard library
from unittest.mock import MagicMock, Mock

# Third-party
import numpy as np
import pytest
import torch

# First-party
from neural_lam.config import NeuralLAMConfig
from neural_lam.models import (
    DeterministicARForecaster,
    DeterministicForecastingModule,
    ProbabilisticForecastingModule,
)
from tests.dummy_datastore import DummyDatastore
from tests.test_probabilistic_forecaster import (
    ConcreteProbabilisticARForecaster,
    ZeroStepPredictor,
)


@pytest.fixture(params=["per_feature", "grid_first", "feature_first"])
def physical_state_stats(request, monkeypatch):
    datastore = DummyDatastore(n_grid_points=9)
    datastore.ds["boundary_mask"].values[:] = [0, 1, 0, 1, 0, 0, 0, 0, 0]
    stats = datastore.get_standardization_dataarray("state")
    num_vars = datastore.get_num_data_vars("state")
    std = np.linspace(0.5, 3.0, num_vars, dtype=np.float32)
    dims = ("state_feature",)
    if request.param != "per_feature":
        grid_scale = np.linspace(
            1, 4, datastore.num_grid_points, dtype=std.dtype
        )
        std = grid_scale[:, None] * std
        dims = ("grid_index", "state_feature")
    mean = 10 + 3 * std

    for name, values in (("state_mean", mean), ("state_std", std)):
        stats[name] = dims, values
        if request.param == "feature_first":
            stats[name] = stats[name].transpose("state_feature", "grid_index")

    get_stats = datastore.get_standardization_dataarray
    monkeypatch.setattr(
        datastore,
        "get_standardization_dataarray",
        lambda category: stats if category == "state" else get_stats(category),
    )
    return datastore, mean, std


@pytest.mark.parametrize("phase", ["val", "test"])
@pytest.mark.parametrize("ensemble", [False, True], ids=["single", "ensemble"])
def test_evaluation_reports_physical_metrics(
    physical_state_stats, phase, ensemble
):
    datastore, mean, std = physical_state_stats
    config = NeuralLAMConfig(datastores={})
    predictor = ZeroStepPredictor(datastore, output_std=True)
    num_members = 3
    if ensemble:
        forecaster = ConcreteProbabilisticARForecaster(predictor, datastore)
        module = ProbabilisticForecastingModule(
            forecaster, config, datastore, eval_ensemble_size=num_members
        )
        forecaster.compute_training_loss = Mock(
            return_value=(torch.tensor(0.0), {})
        )
    else:
        forecaster = DeterministicARForecaster(predictor, datastore, loss="mse")
        module = DeterministicForecastingModule(
            forecaster, config, datastore, n_example_pred=0
        )

    module._trainer = MagicMock(is_global_zero=True, sanity_checking=False)
    module.log_dict = Mock()
    module.all_gather_cat = lambda values: values
    logged = {}

    def capture(values, prefix, name):
        logged[f"{prefix}_{name}"] = values.numpy()
        return {}

    module.create_metric_log_dict = capture
    # Matching lead and grid counts let the old epoch-end multiplication
    # silently apply the grid scales to lead times when stats are grid-first.
    num_grid_points = datastore.num_grid_points
    num_vars = datastore.get_num_data_vars("state")
    shape = (3, num_grid_points, num_grid_points, num_vars)
    rng = np.random.default_rng(42)
    target = rng.normal(30, 5, size=shape).astype(np.float32)
    interior = datastore.boundary_mask.values == 0
    errors = rng.normal(size=(shape[0], num_members, *shape[1:])).astype(
        np.float32
    )
    errors[..., ~interior, :] = 1e5
    members = target[:, None] + errors
    pred_std = rng.uniform(0.5, 1.5, size=shape).astype(np.float32)

    step = module.validation_step if phase == "val" else module.test_step
    for batch_idx, batch_slice in enumerate((slice(0, 2), slice(2, 3))):
        batch_target = torch.from_numpy(target[batch_slice])
        batch = (
            batch_target[:, :2],
            batch_target,
            torch.empty((*batch_target.shape[:-1], 0)),
            torch.empty((*batch_target.shape[:-1], 0)),
            torch.zeros(batch_target.shape[:2]),
        )
        if ensemble:
            normalized = (members[batch_slice] - mean) / std
            forecaster.sample_ensemble = Mock(
                return_value=(torch.from_numpy(normalized), None)
            )
        else:
            normalized = (members[batch_slice, 0] - mean) / std
            forecaster.forward = Mock(
                return_value=(
                    torch.from_numpy(normalized),
                    torch.from_numpy(pred_std[batch_slice]),
                )
            )
        step(module.on_after_batch_transfer(batch, 0), batch_idx)
    collected = module.val_metrics if phase == "val" else module.test_metrics
    module.aggregate_and_plot_metrics(collected, phase)

    prediction = members.mean(axis=1) if ensemble else members[:, 0]
    error = (prediction - target)[..., interior, :]
    rmse = np.sqrt(np.mean(error**2, axis=(0, 2)))
    expected = {"ens_rmse" if ensemble else "rmse": rmse}
    if ensemble:
        member_error = np.abs(members - target[:, None]).mean(axis=1)
        first, second = np.triu_indices(num_members, k=1)
        pair_error = np.abs(members[:, first] - members[:, second]).mean(axis=1)
        crps = member_error - pair_error / 2
        expected["crps_ens"] = crps[..., interior, :].mean(axis=(0, 2))
    elif phase == "test":
        expected["mae"] = np.abs(error).mean(axis=(0, 2))
        expected["output_std"] = (pred_std * std)[..., interior, :].mean(
            axis=(0, 2)
        )
    assert set(logged) == {f"{phase}_{name}" for name in expected}
    for name, values in expected.items():
        np.testing.assert_allclose(
            logged[f"{phase}_{name}"], values, rtol=1e-5, atol=2e-6
        )

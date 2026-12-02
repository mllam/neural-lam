# Standard library
from pathlib import Path
from shutil import copyfile

# Third-party
import numpy as np
import pytest
import torch
import xarray as xr

# First-party
from neural_lam import config as nlconfig
from neural_lam.datastore.mdp import MDPDatastore
from neural_lam.models import (
    DeterministicARForecaster,
    DeterministicForecastingModule,
    StepPredictor,
)
from neural_lam.weather_dataset import WeatherDataModule, WeatherDataset
from tests.conftest import init_datastore_example
from tests.dummy_datastore import (
    BoundaryDummyDatastore,
    DummyDatastore,
    PerGridStateDummyDatastore,
)

NUM_PAST_FORCING_STEPS = 1
NUM_FUTURE_FORCING_STEPS = 1


class _MockStepPredictor(StepPredictor):
    """Minimal predictor so a DeterministicForecastingModule can be built
    without a graph."""

    def forward(self, prev_state, prev_prev_state, forcing):
        return torch.zeros_like(prev_state), None


def _build_module(datastore, datastore_boundary=None, use_diff_stats=True):
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        }
    )
    predictor = _MockStepPredictor(datastore=datastore, output_std=False)
    forecaster = DeterministicARForecaster(
        predictor, datastore, config=config if use_diff_stats else None
    )
    return DeterministicForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        datastore_boundary=datastore_boundary,
    )


@pytest.mark.requires_real_data
def test_on_after_batch_transfer():
    """The hook standardizes state and forcing as (x - mean) / std and
    leaves shapes, boundary forcing and target times untouched."""
    datastore = init_datastore_example("mdp")
    model = _build_module(datastore)

    num_grid_nodes = datastore.num_grid_points
    num_state_vars = datastore.get_num_data_vars("state")
    num_forcing_vars = datastore.get_num_data_vars("forcing")
    window_size = NUM_PAST_FORCING_STEPS + NUM_FUTURE_FORCING_STEPS + 1
    ar_steps = 2

    init_states = torch.randn(1, 2, num_grid_nodes, num_state_vars)
    target_states = torch.randn(1, ar_steps, num_grid_nodes, num_state_vars)
    forcing = torch.randn(
        1, ar_steps, num_grid_nodes, num_forcing_vars * window_size
    )
    # Without a boundary datastore the boundary tensor is empty
    boundary = torch.empty(1, ar_steps, num_grid_nodes, 0)
    target_times = torch.randint(0, 1000000, (1, ar_steps))

    norm_init, norm_target, norm_forcing, norm_boundary, norm_times = (
        model.on_after_batch_transfer(
            (init_states, target_states, forcing, boundary, target_times), 0
        )
    )

    assert norm_init.shape == init_states.shape
    assert norm_target.shape == target_states.shape
    assert norm_forcing.shape == forcing.shape
    assert torch.equal(norm_boundary, boundary)
    assert torch.equal(norm_times, target_times)

    expected_init = (init_states - model.state_mean) / model.state_std
    expected_target = (target_states - model.state_mean) / model.state_std
    assert torch.allclose(norm_init, expected_init)
    assert torch.allclose(norm_target, expected_target)

    assert num_forcing_vars > 0, "mdp example is expected to have forcing"
    forcing_mean_tiled = model.forcing_mean.repeat_interleave(window_size)
    forcing_std_tiled = model.forcing_std.repeat_interleave(window_size)
    expected_forcing = (forcing - forcing_mean_tiled) / forcing_std_tiled
    assert torch.allclose(norm_forcing, expected_forcing)


@pytest.mark.requires_real_data
def test_normalization_applied_exactly_once():
    """Data fed through WeatherDataset and the hook must be standardized
    exactly once: not skipped (WeatherDataset returns raw data) and not
    applied twice (no leftover CPU-side standardization)."""
    datastore = init_datastore_example("mdp")
    model = _build_module(datastore)

    data_module = WeatherDataModule(
        datastore=datastore,
        ar_steps_train=2,
        ar_steps_eval=2,
        batch_size=2,
        num_workers=0,
        num_past_forcing_steps=NUM_PAST_FORCING_STEPS,
        num_future_forcing_steps=NUM_FUTURE_FORCING_STEPS,
    )
    data_module.setup(stage="fit")
    batch = next(iter(data_module.train_dataloader()))

    raw_init = batch[0]
    norm_init = model.on_after_batch_transfer(batch, 0)[0]

    once = (raw_init - model.state_mean) / model.state_std
    twice = (once - model.state_mean) / model.state_std

    assert torch.allclose(norm_init, once)
    assert not torch.allclose(norm_init, raw_init)  # not zero times
    assert not torch.allclose(norm_init, twice)  # not twice


def test_safe_std_clamps_near_zero():
    """Regression test for https://github.com/mllam/neural-lam/issues/136:
    near-zero std is clamped to machine epsilon (with a warning) so
    standardization cannot produce NaN/Inf."""
    eps = torch.finfo(torch.float32).eps

    with pytest.warns(UserWarning, match="near-zero std"):
        std = DeterministicForecastingModule._safe_std(
            [0.0, 1.0, 2.0], eps, "state"
        )

    assert std[0] == eps
    assert std[1] == 1.0
    assert std[2] == 2.0
    assert torch.isfinite(std).all()


def test_boundary_stack_order_matches_module_tiling():
    """The dataset stacks boundary features feature-major, matching the
    `repeat_interleave` tiling of the statistics in the module."""
    num_past = 1
    num_future = 1
    window_size = num_past + num_future + 1
    datastore = DummyDatastore(n_grid_points=100, n_timesteps=20)
    datastore_boundary = BoundaryDummyDatastore(
        n_grid_points=25, n_timesteps=20
    )
    model = _build_module(
        datastore=datastore, datastore_boundary=datastore_boundary
    )

    dataset = WeatherDataset(
        datastore=datastore,
        datastore_boundary=datastore_boundary,
        split="train",
        ar_steps=2,
        num_past_forcing_steps=NUM_PAST_FORCING_STEPS,
        num_future_forcing_steps=NUM_FUTURE_FORCING_STEPS,
        num_past_boundary_steps=num_past,
        num_future_boundary_steps=num_future,
    )
    batch = tuple(item.unsqueeze(0) for item in dataset[0])
    boundary = batch[3]

    num_boundary_vars = datastore_boundary.get_num_data_vars("forcing")
    assert boundary.shape[-1] == num_boundary_vars * window_size
    # Per-feature statistics must differ, or the tiling order is unobservable.
    assert len(torch.unique(model.boundary_std)) == num_boundary_vars

    for feature in range(num_boundary_vars):
        start = feature * window_size
        slots = boundary[..., start : start + window_size]
        assert torch.all(
            torch.div(slots, 1000, rounding_mode="floor") == feature
        )

    _, _, _, norm_boundary, _ = model.on_after_batch_transfer(batch, 0)

    for feature in range(num_boundary_vars):
        start = feature * window_size
        slots = slice(start, start + window_size)
        expected = (
            boundary[..., slots] - model.boundary_mean[feature]
        ) / model.boundary_std[feature]
        assert torch.allclose(norm_boundary[..., slots], expected)


class _SquareStateDatastore(PerGridStateDummyDatastore):
    N_FEATURES = dict(state=4, forcing=2, static=1)


@pytest.mark.parametrize("order", ["feature", "grid_feature", "feature_grid"])
@pytest.mark.parametrize("square", [False, True])
def test_per_grid_initial_and_target_normalization(order, square):
    """Named axes determine both state normalizations, even when square."""
    datastore = (
        _SquareStateDatastore(order, n_grid_points=4)
        if square
        else PerGridStateDummyDatastore(order)
    )
    model = _build_module(datastore, use_diff_stats=False)
    stats = datastore.get_standardization_dataarray("state")
    mean = stats.state_mean.values
    std = stats.state_std.values
    if order == "feature_grid":
        mean, std = mean.T, std.T
    grid = datastore.num_grid_points
    features = datastore.get_num_data_vars("state")
    init_offset = (
        np.arange(2 * grid * features, dtype=np.float32).reshape(
            1, 2, grid, features
        )
        / 7
    )
    target_offset = (
        np.arange(grid * features, dtype=np.float32).reshape(
            1, 1, grid, features
        )
        / 11
        + 0.5
    )
    init = torch.from_numpy((mean + std * init_offset).astype("float32"))
    target = torch.from_numpy((mean + std * target_offset).astype("float32"))
    batch = (
        init,
        target,
        torch.empty(1, 1, grid, 0),
        torch.empty(1, 1, grid, 0),
        torch.zeros(1, 1),
    )
    got_init, got_target, *_ = model.on_after_batch_transfer(batch, 0)
    np.testing.assert_allclose(
        got_init.numpy(), init_offset, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        got_target.numpy(), target_offset, rtol=1e-5, atol=1e-5
    )
    assert "state_mean" not in model.state_dict()
    assert "state_std" not in model.state_dict()


@pytest.mark.parametrize("order", ["feature", "grid_feature", "feature_grid"])
def test_per_grid_near_zero_state_std(order):
    """Near-zero state std retains the float32 epsilon floor."""
    datastore = PerGridStateDummyDatastore(order, zero_std=True)
    model = _build_module(datastore, use_diff_stats=False)
    stats = datastore.get_standardization_dataarray("state")
    mean = stats.state_mean.values
    std = stats.state_std.values
    if order == "feature_grid":
        mean, std = mean.T, std.T
    raw = torch.from_numpy(
        np.broadcast_to(mean + 1, (9, 5)).copy().astype("float32")
    ).reshape(1, 1, 9, 5)
    batch = (
        raw,
        raw,
        torch.empty(1, 1, 9, 0),
        torch.empty(1, 1, 9, 0),
        torch.zeros(1, 1),
    )
    got_init, got_target, *_ = model.on_after_batch_transfer(batch, 0)
    expected = (raw.numpy() - mean) / np.maximum(std, np.finfo(np.float32).eps)
    np.testing.assert_allclose(got_init.numpy(), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        got_target.numpy(), expected, rtol=1e-5, atol=1e-5
    )
    assert torch.isfinite(got_init).all()


@pytest.mark.requires_real_data  # MDPDatastore guard in conftest.
@pytest.mark.parametrize("order", ["grid_feature", "feature_grid"])
def test_synthetic_mdp_state_batch_normalization(tmp_path, order):
    """Local MDP and WeatherDataset batches normalize in either order."""
    config_path = tmp_path / "synthetic.yaml"
    copyfile(
        Path(
            "tests/datastore_examples/mdp/danra_100m_winds/danra.datastore.yaml"
        ),
        config_path,
    )
    grid = np.arange(9)[:, None]
    feature = np.arange(5)[None, :]
    mean = 10 + 3 * grid + 0.7 * feature
    std = 2 + 0.3 * grid + 0.2 * feature
    diff_mean = (0.4 + 0.07 * grid + 0.03 * feature) * std
    diff_std = (0.8 + 0.11 * grid + 0.05 * feature) * std
    stats_dims = ("grid_index", "state_feature")
    if order == "feature_grid":
        mean, std, diff_mean, diff_std = (
            mean.T,
            std.T,
            diff_mean.T,
            diff_std.T,
        )
        stats_dims = ("state_feature", "grid_index")

    canonical_mean = mean.T if order == "feature_grid" else mean
    canonical_std = std.T if order == "feature_grid" else std
    offsets = (
        0.5 * np.arange(4)[:, None, None]
        + 0.1 * grid[None, :, :]
        + 0.01 * feature[None, :, :]
    )
    physical = (canonical_mean + canonical_std * offsets).astype("float32")
    time = np.array(
        ["2022-04-01", "2022-04-02", "2022-04-03", "2022-04-04"],
        dtype="datetime64[ns]",
    )
    ds = xr.Dataset(
        data_vars={
            "state": (("time", "grid_index", "state_feature"), physical),
            "splits": (
                ("split_name", "split_part"),
                np.array(
                    [
                        ["2022-04-01", "2022-04-03"],
                        ["2022-04-02", "2022-04-03"],
                        ["2022-04-03", "2022-04-04"],
                    ],
                    dtype=str,
                ),
            ),
            "state__train__mean": (stats_dims, mean),
            "state__train__std": (stats_dims, std),
            "state__train__diff_mean": (stats_dims, diff_mean),
            "state__train__diff_std": (stats_dims, diff_std),
        },
        coords={
            "time": time,
            "grid_index": np.arange(9),
            "state_feature": [f"state_feat_{i}" for i in range(5)],
            "x": ("grid_index", np.repeat(np.arange(3), 3)),
            "y": ("grid_index", np.tile(np.arange(3), 3)),
            "split_name": ["train", "val", "test"],
            "split_part": ["start", "end"],
        },
    )
    ds.to_zarr(tmp_path / "synthetic.zarr", consolidated=True)

    datastore = MDPDatastore(config_path, n_boundary_points=0)
    stats = datastore.get_standardization_dataarray("state")
    assert stats.state_mean.dims == stats_dims
    assert stats.state_diff_std_standardized.dims == stats_dims
    model = _build_module(datastore)
    assert "forecaster.per_var_std" not in model.state_dict()
    dataset = WeatherDataset(datastore, split="train", ar_steps=1)
    batch = tuple(item.unsqueeze(0) for item in dataset[0])
    got_init, got_target, *_ = model.on_after_batch_transfer(batch, 0)
    np.testing.assert_allclose(
        got_init.numpy(),
        (batch[0].numpy() - canonical_mean) / canonical_std,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        got_target.numpy(),
        (batch[1].numpy() - canonical_mean) / canonical_std,
        rtol=1e-5,
        atol=1e-5,
    )

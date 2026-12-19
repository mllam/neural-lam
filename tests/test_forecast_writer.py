"""Tests for writing the forecasts made during evaluation to zarr."""

# Third-party
import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import xarray as xr
from cartopy import crs as ccrs

# First-party
from neural_lam import api, forecast_writer, train_model
from neural_lam import config as nlconfig
from neural_lam.forecast_writer import ForecastZarrWriter
from neural_lam.models import ProbabilisticForecastingModule
from neural_lam.weather_dataset import WeatherDataModule
from tests.dummy_datastore import DummyDatastore, EnsembleDummyDatastore
from tests.test_probabilistic_forecaster import (
    ConcreteProbabilisticARForecaster,
    NoisyStepPredictor,
)

N_LEADS = 3
MEAN, STD = 10.0, 2.0
# Rounding errors from (de-)standardizing in single precision
TOLERANCE = dict(rtol=1e-5, atol=1e-5)


class PerfectModule(pl.LightningModule):
    """Forecasts the target states, so what should be written is known."""

    def __init__(self, ensemble_size=None, predicts_std=False):
        super().__init__()
        self.state_mean = torch.tensor(MEAN)
        self.state_std = torch.tensor(STD)
        self.forecaster = torch.nn.Identity()
        self.forecaster.predicts_std = predicts_std
        if ensemble_size is not None:
            self.eval_ensemble_size = ensemble_size

    def test_step(self, batch, batch_idx):
        """Return the standardized targets, shifted by 1 std per member."""
        prediction = (batch[1] - self.state_mean) / self.state_std
        if hasattr(self, "eval_ensemble_size"):
            shifts = torch.arange(self.eval_ensemble_size)
            prediction = prediction[:, None] + shifts.view(1, -1, 1, 1, 1)
        pred_std = (
            torch.full_like(prediction, 0.5)
            if self.forecaster.predicts_std
            else None
        )
        return {"prediction": prediction, "pred_std": pred_std}


class IrregularDatastore(DummyDatastore):
    """Datastore that does not claim its points form a rectilinear grid."""

    is_on_rectilinear_grid = False

    def get_xy(self, category, stacked=True):
        """Positions of the points, in the order they are stored."""
        return np.stack([self.ds.x, self.ds.y], axis=1)


class EnsembleDatastore(EnsembleDummyDatastore):
    """Datastore with ensemble members, and a projection."""

    coords_projection = ccrs.PlateCarree()


def _write_forecasts(
    path, datastore, module, batch_size=2, load_single_member=False, **kwargs
):
    """Run an evaluation with the writer, and open what it wrote."""
    trainer = pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[ForecastZarrWriter(path)],
        **{"devices": 1, **kwargs},
    )
    data_module = WeatherDataModule(
        datastore=datastore,
        ar_steps_eval=N_LEADS,
        batch_size=batch_size,
        num_workers=0,
        load_single_member=load_single_member,
    )
    trainer.test(module, datamodule=data_module, verbose=False)
    return xr.open_zarr(path, decode_timedelta=True)


def _states_at(datastore, times):
    """State of a datastore with analysis data, unstacked if possible."""
    da = datastore.get_dataarray("state", split="test")
    if datastore.is_on_rectilinear_grid:
        da = datastore.unstack_grid_coords(da)
    return da.sel(time=times.drop_vars(["valid_time"]))


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_values_and_coordinates(tmp_path, batch_size):
    """Each value is stored at the time, point and feature it is for."""
    datastore = DummyDatastore(n_grid_points=25)
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr",
        datastore,
        PerfectModule(),
        batch_size=batch_size,
    )

    assert set(ds.data_vars) == {"state"}
    assert ds.state.dims == (
        "analysis_time",
        "elapsed_forecast_duration",
        "x",
        "y",
        "state_feature",
    )
    assert ds.state.dtype == "float32"
    expected = _states_at(datastore, ds.valid_time)
    np.testing.assert_allclose(
        ds.state.values, expected.transpose(*ds.state.dims).values, **TOLERANCE
    )
    np.testing.assert_array_equal(ds.x, expected.x)
    np.testing.assert_array_equal(ds.y, expected.y)

    # With two initial states the first forecast starts at the second time
    times = datastore.get_dataarray("state", split="test").time.values
    step = np.timedelta64(datastore.step_length)
    assert ds.analysis_time[0] == times[1]
    np.testing.assert_array_equal(
        ds.elapsed_forecast_duration, step * np.arange(1, N_LEADS + 1)
    )
    np.testing.assert_array_equal(
        ds.valid_time, ds.analysis_time + ds.elapsed_forecast_duration
    )

    assert ds.state_feature.values.tolist() == datastore.get_vars_names("state")
    assert ds.state_feature_units.values.tolist() == datastore.get_vars_units(
        "state"
    )
    lons_lats = ds[["longitude", "latitude"]].stack(
        grid_index=datastore.spatial_coordinates
    )
    np.testing.assert_allclose(
        np.stack([lons_lats.longitude, lons_lats.latitude], axis=1),
        datastore.get_lat_lon("state"),
    )


def test_irregular_grid_keeps_grid_index(tmp_path):
    """Without a rectilinear grid the points are stored as they are."""
    datastore = IrregularDatastore(n_grid_points=25)
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr", datastore, PerfectModule()
    )
    assert ds.state.dims[2:] == ("grid_index", "state_feature")
    np.testing.assert_allclose(
        ds.state.values,
        _states_at(datastore, ds.valid_time).transpose(*ds.state.dims).values,
        **TOLERANCE,
    )
    np.testing.assert_allclose(
        np.stack([ds.x, ds.y], axis=1), datastore.get_xy("state")
    )


def test_predicted_std(tmp_path):
    """The predicted standard deviation is scaled, but not shifted."""
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr",
        DummyDatastore(n_grid_points=25),
        PerfectModule(predicts_std=True),
    )
    assert ds.state_std.dims == ds.state.dims
    np.testing.assert_allclose(ds.state_std, 0.5 * STD)


def test_ensemble_forecast(tmp_path):
    """The members made from one initial state get their own dimension."""
    datastore = DummyDatastore(n_grid_points=25)
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr", datastore, PerfectModule(ensemble_size=3)
    )
    assert ds.state.dims[:3] == (
        "analysis_time",
        "elapsed_forecast_duration",
        "ensemble_member",
    )
    np.testing.assert_array_equal(ds.ensemble_member, [0, 1, 2])
    expected = _states_at(datastore, ds.valid_time)
    for member in range(3):
        da_member = ds.state.isel(ensemble_member=member)
        np.testing.assert_allclose(
            da_member.values,
            expected.transpose(*da_member.dims).values + member * STD,
            **TOLERANCE,
        )


@pytest.mark.parametrize("is_forecast", [False, True])
@pytest.mark.parametrize("load_single_member", [False, True])
def test_ensemble_datastore(tmp_path, is_forecast, load_single_member):
    """Members of the datastore are separate samples, but end up in the same
    forecast."""
    datastore = EnsembleDatastore(is_forecast=is_forecast)
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr",
        datastore,
        PerfectModule(),
        load_single_member=load_single_member,
    )
    da_state = datastore.get_dataarray("state", split="test")
    if load_single_member:
        assert "ensemble_member" not in ds.dims
        da_state = da_state.isel(ensemble_member=0, drop=True)
    else:
        np.testing.assert_array_equal(
            ds.ensemble_member, da_state.ensemble_member
        )

    if is_forecast:
        # Forecasts start from the second lead time in the datastore
        step = np.timedelta64(datastore.step_length)
        np.testing.assert_array_equal(
            ds.analysis_time, da_state.analysis_time + step
        )
        expected = da_state.isel(
            elapsed_forecast_duration=slice(2, 2 + N_LEADS)
        )
    else:
        expected = _states_at_all_members(da_state, ds.valid_time)
    np.testing.assert_allclose(
        ds.state.values, expected.transpose(*ds.state.dims).values, **TOLERANCE
    )


def _states_at_all_members(da_state, times):
    """Analysis states at the valid times."""
    return da_state.sel(time=times.drop_vars(["valid_time"]))


def test_ensemble_from_every_member_is_refused(tmp_path):
    """There is no layout for an ensemble of ensembles."""
    with pytest.raises(NotImplementedError, match="load_single_member"):
        _write_forecasts(
            tmp_path / "forecasts.zarr",
            EnsembleDatastore(),
            PerfectModule(ensemble_size=2),
        )


class RankModule(PerfectModule):
    """Forecasts the index of the process it runs on."""

    def test_step(self, batch, batch_idx):
        """Return a forecast that is different on each process."""
        return {
            "prediction": torch.full_like(batch[1], self.global_rank),
            "pred_std": None,
        }


@pytest.mark.parametrize("module_class", [PerfectModule, RankModule])
def test_multiple_processes(tmp_path, module_class):
    """Two processes write one complete dataset. They are given an uneven
    number of samples, so that the first one is also run by the second
    process. Only the first process writes it."""
    datastore = EnsembleDatastore(n_ensemble_members=3, n_timesteps=10)
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr",
        datastore,
        module_class(),
        devices=2,
        strategy="ddp_spawn",
    )
    n_samples = ds.analysis_time.size * ds.ensemble_member.size
    assert n_samples % 2 == 1
    # Processes share no chunk, since it has a single forecast
    assert ds.state.encoding["chunks"][0] == 1
    assert ds.state.encoding["chunks"][2] == 1

    if module_class is RankModule:
        da_rank = (ds.state - MEAN) / STD
        ranks = da_rank.isel(
            elapsed_forecast_duration=0, grid_index=0, state_feature=0
        ).values.ravel()
        np.testing.assert_array_equal(ranks, np.arange(n_samples) % 2)
        assert (da_rank == da_rank.isel(elapsed_forecast_duration=0)).all()
        return

    expected = _states_at_all_members(
        datastore.get_dataarray("state", split="test"), ds.valid_time
    )
    np.testing.assert_allclose(
        ds.state.values, expected.transpose(*ds.state.dims).values, **TOLERANCE
    )


def _drop_step(datastore, dim, position):
    """Remove one time step from the data of a datastore."""
    for name in ("_da_state", "_da_forcing"):
        da = getattr(datastore, name)
        setattr(datastore, name, da.drop_isel({dim: position}))


def test_uneven_lead_times_are_kept(tmp_path):
    """Lead times come from the data, not from the nominal time step."""
    datastore = EnsembleDatastore(is_forecast=True, n_forecast_steps=8)
    _drop_step(datastore, "elapsed_forecast_duration", 3)
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr", datastore, PerfectModule()
    )
    np.testing.assert_array_equal(
        ds.elapsed_forecast_duration / np.timedelta64(1, "h"), [1, 3, 4]
    )


def test_gap_in_analysis_data_is_refused(tmp_path):
    """Forecasts across a gap have other lead times than the rest."""
    datastore = EnsembleDatastore(n_timesteps=12)
    _drop_step(datastore, "time", 5)
    with pytest.raises(ValueError, match="not evenly spaced"):
        _write_forecasts(
            tmp_path / "forecasts.zarr", datastore, PerfectModule()
        )
    assert not (tmp_path / "forecasts.zarr").exists()


def test_unfinished_run_leaves_nan(tmp_path):
    """Forecasts that were not made can be told apart from those that were."""
    ds = _write_forecasts(
        tmp_path / "forecasts.zarr",
        DummyDatastore(n_grid_points=25),
        PerfectModule(),
        batch_size=2,
        limit_test_batches=1,
    )
    assert ds.state.isel(analysis_time=slice(0, 2)).notnull().all()
    assert ds.state.isel(analysis_time=slice(2, None)).size > 0
    assert ds.state.isel(analysis_time=slice(2, None)).isnull().all()


def test_chunks(tmp_path, monkeypatch):
    """Chunks hold one forecast at most, and only full fields."""
    num_bytes = 4 * 25  # of one field
    for max_bytes, expected in [
        (100 * num_bytes, (3, 5)),
        (10 * num_bytes, (2, 5)),
        (4 * num_bytes, (1, 4)),
        (num_bytes // 2, (1, 1)),
    ]:
        monkeypatch.setattr(forecast_writer, "_MAX_CHUNK_BYTES", max_bytes)
        assert forecast_writer._choose_chunks(3, 25, 5) == expected

    ds = _write_forecasts(
        tmp_path / "forecasts.zarr",
        DummyDatastore(n_grid_points=25),
        PerfectModule(),
    )
    assert ds.state.encoding["chunks"] == (1, 1, 5, 5, 1)
    assert ds.state.notnull().all()


def test_existing_path_is_not_overwritten(tmp_path):
    """An earlier result is never lost."""
    with pytest.raises(FileExistsError, match="already exists"):
        ForecastZarrWriter(tmp_path)


def test_path_requires_evaluation(tmp_path):
    """Asking for forecasts when training is an error, not ignored."""
    with pytest.raises(ValueError, match="--save_eval_to_zarr_path"):
        api.train(
            config_path="unused.yaml",
            save_eval_to_zarr_path=str(tmp_path / "forecasts.zarr"),
        )


def test_cli_option():
    """The option is passed on from the command line."""
    args = train_model.build_parser().parse_args(
        ["--config_path", "a.yaml", "--save_eval_to_zarr_path", "b.zarr"]
    )
    assert args.save_eval_to_zarr_path == "b.zarr"


def test_evaluate_persistence(tmp_path):
    """Through the API, a persistence forecast is the initial state inside the
    domain, and the true state on the boundary."""
    datastore = DummyDatastore(n_grid_points=25, n_timesteps=12)
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME,
                config_path=str(datastore.root_path),
            )
        }
    )
    path = tmp_path / "forecasts.zarr"
    api.evaluate(
        datastore=datastore,
        config=config,
        model="persistence",
        graph="unused",
        batch_size=2,
        num_workers=0,
        ar_steps_eval=N_LEADS,
        val_steps_to_log=[1],
        create_gif=True,  # creates the directory for the metric plots
        save_eval_to_zarr_path=str(path),
        runs_root=str(tmp_path / "runs"),
        logger_run_name="eval_persistence",
    )
    ds = xr.open_zarr(path, decode_timedelta=True)
    da_mask = datastore.unstack_grid_coords(datastore.boundary_mask)
    da_state = datastore.unstack_grid_coords(
        datastore.get_dataarray("state", split="test")
    )
    expected = xr.where(
        da_mask == 1,
        da_state.sel(time=ds.valid_time.drop_vars("valid_time")),
        da_state.sel(time=ds.analysis_time),
    )
    np.testing.assert_allclose(
        ds.state.values,
        expected.transpose(*ds.state.dims).values,
        **TOLERANCE,
    )


def test_probabilistic_module(tmp_path):
    """The ensemble that is scored is also the one that is written."""
    datastore = DummyDatastore(n_grid_points=25)
    config = nlconfig.NeuralLAMConfig(datastores={})
    module = ProbabilisticForecastingModule(
        ConcreteProbabilisticARForecaster(
            NoisyStepPredictor(datastore), datastore, config=config
        ),
        config,
        datastore,
        eval_ensemble_size=3,
    )
    sampled = []
    sample_ensemble = module.forecaster.sample_ensemble

    def record_ensemble(*args, **kwargs):
        """Sample an ensemble and keep it."""
        ensemble, pred_std = sample_ensemble(*args, **kwargs)
        sampled.append(ensemble * module.state_std + module.state_mean)
        return ensemble, pred_std

    module.forecaster.sample_ensemble = record_ensemble
    module.aggregate_and_plot_metrics = lambda *args, **kwargs: None
    ds = _write_forecasts(tmp_path / "forecasts.zarr", datastore, module)

    da_written = ds.state.stack(grid_index=datastore.spatial_coordinates)
    np.testing.assert_allclose(
        da_written.transpose(
            "analysis_time",
            "ensemble_member",
            "elapsed_forecast_duration",
            "grid_index",
            "state_feature",
        ).values,
        torch.cat(sampled).numpy(),
        **TOLERANCE,
    )

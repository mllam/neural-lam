"""Tests for state grids whose points do not form a rectilinear grid.

The datastores are built by `mllam-data-prep` from small synthetic datasets
with a single `cell` dimension, so nothing is downloaded. They still carry the
`requires_real_data` marker, which `conftest.py` asks of any `MDPDatastore`.
"""

# Standard library
import os
from pathlib import Path

# Third-party
import matplotlib.collections
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import pytorch_lightning as pl
import torch
import xarray as xr
import yaml

# First-party
from neural_lam import config as nlconfig
from neural_lam import vis
from neural_lam.create_graph import (
    create_graph_from_datastore as legacy_create_graph_from_datastore,
)
from neural_lam.create_graph_with_wmg import create_graph_from_datastore
from neural_lam.datastore.mdp import MDPDatastore
from neural_lam.models import (
    MODELS,
    DeterministicARForecaster,
    DeterministicForecastingModule,
)
from neural_lam.weather_dataset import WeatherDataModule, WeatherDataset
from tests.test_graph_creation import _load_validator_module

pytestmark = pytest.mark.requires_real_data

N_POINTS = 300
N_TIMES = 24
DOMAIN_SIZE = 1.0e5  # m
TIMES = pd.date_range("2020-01-01", periods=N_TIMES, freq="3h")
BOUNDARY_WIDTH = 1.0e4  # m


def _scattered_points(n_points=N_POINTS, seed=0):
    """Random x/y positions, shape (n_points, 2)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, DOMAIN_SIZE, size=(n_points, 2))


def _build_config(source_path, grid_mapping, spatial_dims):
    """Build an mllam-data-prep config with one variable per category."""

    def time_range(start, end):
        return dict(start=str(TIMES[start]), end=str(TIMES[end]))

    def build_input(variable, category):
        dims = [*([] if category == "static" else ["time"]), *spatial_dims]
        dim_mapping = {
            "grid_index": grid_mapping,
            f"{category}_feature": dict(
                method="stack_variables_by_var_name", name_format="{var_name}"
            ),
        }
        if category != "static":
            dim_mapping["time"] = dict(method="rename", dim="time")
        return dict(
            path=str(source_path),
            dims=dims,
            variables=[variable],
            dim_mapping=dim_mapping,
            target_output_variable=category,
        )

    train = time_range(0, 11) | dict(
        compute_statistics=dict(
            ops=["mean", "std", "diff_mean", "diff_std"],
            dims=["grid_index", "time"],
        )
    )
    return dict(
        schema_version="v0.5.0",
        dataset_version="v0.1.0",
        output=dict(
            variables=dict(
                static=["grid_index", "static_feature"],
                state=["time", "grid_index", "state_feature"],
                forcing=["time", "grid_index", "forcing_feature"],
            ),
            coord_ranges=dict(time=time_range(0, -1) | dict(step="PT3H")),
            chunking=dict(time=1),
            splitting=dict(
                dim="time",
                splits=dict(
                    train=train, val=time_range(12, 17), test=time_range(18, 23)
                ),
            ),
        ),
        inputs=dict(
            state=build_input("t2m", "state"),
            forcing=build_input("swavr0m", "forcing"),
            static=build_input("orography", "static"),
        ),
        extra=dict(
            projection=dict(
                class_name="LambertConformal",
                kwargs=dict(central_longitude=10.0, central_latitude=56.0),
            )
        ),
    )


def _write_datastore_config(root_path, xy, coord_names=("x", "y")):
    """Write a source dataset with a `cell` dimension and a config for it.

    The state starts out equal to `x`, so that the order of points is testable.
    """
    n_points = len(xy)
    rng = np.random.default_rng(1)
    steps = rng.normal(scale=DOMAIN_SIZE / 10, size=(N_TIMES, n_points))
    steps[0] = 0.0
    ds = xr.Dataset(
        dict(
            t2m=(("time", "cell"), xy[:, 0] + steps.cumsum(axis=0)),
            swavr0m=(("time", "cell"), rng.normal(size=(N_TIMES, n_points))),
            orography=(("cell",), rng.normal(size=n_points)),
        ),
        coords={
            "time": TIMES,
            "cell": np.arange(n_points),
            coord_names[0]: ("cell", xy[:, 0]),
            coord_names[1]: ("cell", xy[:, 1]),
        },
    )
    source_path = root_path / "source.zarr"
    ds.to_zarr(source_path)
    config_path = root_path / "points.datastore.yaml"
    config_path.write_text(
        yaml.safe_dump(
            _build_config(
                source_path,
                grid_mapping=dict(method="rename", dim="cell"),
                spatial_dims=["cell"],
            )
        )
    )
    return config_path


def _add_boundary_mask(config_path, values, dims=("grid_index",)):
    """Add a mask to the dataset the way the datastores guide describes."""
    xr.Dataset(dict(boundary_mask=(dims, values))).to_zarr(
        config_path.with_suffix(".zarr"), mode="a"
    )


def _edge_mask(xy):
    """Mark the points close to the edges of the domain, as 0/1."""
    near_edge = (xy < BOUNDARY_WIDTH) | (xy > DOMAIN_SIZE - BOUNDARY_WIDTH)
    return near_edge.any(axis=1).astype(int)


@pytest.fixture(name="config_path")
def fixture_config_path(tmp_path):
    """Config for a datastore on scattered points."""
    return _write_datastore_config(tmp_path, _scattered_points())


@pytest.fixture(name="datastore")
def fixture_datastore(config_path):
    """Datastore on scattered points, with a boundary mask in its dataset."""
    MDPDatastore(config_path)  # creates the dataset
    _add_boundary_mask(config_path, _edge_mask(_scattered_points()))
    return MDPDatastore(config_path)


def test_points_keep_their_order(datastore):
    """Positions, data and mask are all in the order of the source cells."""
    xy = _scattered_points()

    assert not datastore.is_on_rectilinear_grid
    assert datastore.num_grid_points == N_POINTS
    assert datastore.spatial_coordinates == ["x", "y"]
    np.testing.assert_allclose(datastore.get_xy("state", stacked=True), xy)

    da_state = datastore.get_dataarray("state", split="train")
    np.testing.assert_allclose(
        da_state.isel(time=0, state_feature=0).values, xy[:, 0]
    )
    np.testing.assert_array_equal(datastore.boundary_mask, _edge_mask(xy))
    assert datastore.boundary_mask.indexes["grid_index"].equals(
        da_state.indexes["grid_index"]
    )

    # The lon/lat of each point are those of its own x/y
    lon_lat = datastore.get_lat_lon("state")
    xy_from_lon_lat = datastore.coords_projection.transform_points(
        vis.ccrs.PlateCarree(), lon_lat[:, 0], lon_lat[:, 1]
    )[:, :2]
    np.testing.assert_allclose(xy_from_lon_lat, xy, atol=1e-3)


def test_grid_operations_are_refused(datastore):
    """Operations that need a 2D grid raise rather than fill in a sparse one."""
    with pytest.raises(NotImplementedError, match="complete 2D grid"):
        _ = datastore.rectilinear_grid_shape
    with pytest.raises(NotImplementedError, match="complete 2D grid"):
        datastore.get_xy("state", stacked=False)
    with pytest.raises(NotImplementedError, match="rectilinear grid"):
        legacy_create_graph_from_datastore(
            datastore, output_root_path=str(datastore.root_path / "legacy")
        )


def test_shuffled_grid_is_not_rectilinear(tmp_path):
    """A complete grid in arbitrary order can not be reshaped to 2D."""
    axis = np.linspace(0, DOMAIN_SIZE, 10)
    xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 2
    )
    xy = np.random.default_rng(0).permutation(xy)
    datastore = MDPDatastore(_write_datastore_config(tmp_path, xy))

    assert not datastore.is_on_rectilinear_grid
    np.testing.assert_allclose(datastore.get_xy("state", stacked=True), xy)


@pytest.mark.parametrize(
    "coord_names", [("longitude", "latitude"), ("lon", "lat")]
)
def test_geographic_coordinate_names(tmp_path, coord_names):
    """Points can be positioned by longitude and latitude, in that order."""
    lon_lat = _scattered_points() / DOMAIN_SIZE * 10 + np.array([5.0, 50.0])
    datastore = MDPDatastore(
        _write_datastore_config(tmp_path, lon_lat, coord_names)
    )

    assert datastore.spatial_coordinates == list(coord_names)
    np.testing.assert_allclose(datastore.get_xy("state", stacked=True), lon_lat)
    np.testing.assert_allclose(datastore.get_lat_lon("state"), lon_lat)


def test_unknown_coordinate_names_raise(tmp_path):
    """The error names the coordinates that were found."""
    config_path = _write_datastore_config(
        tmp_path, _scattered_points(), coord_names=("east", "north")
    )
    with pytest.raises(ValueError, match=r"Found .*'east', 'north'"):
        MDPDatastore(config_path)


def test_boundary_width_needs_rectilinear_grid(config_path):
    """Without a mask in the dataset only an empty boundary is defined."""
    with pytest.raises(NotImplementedError, match="n_boundary_points=30"):
        _ = MDPDatastore(config_path).boundary_mask

    mask = MDPDatastore(config_path, n_boundary_points=0).boundary_mask
    assert mask.dims == ("grid_index",)
    assert mask.dtype == int
    assert mask.size == N_POINTS
    assert not mask.any()


def test_mixed_grid_mappings_raise(config_path):
    """`rename` on some inputs and `stack` on others is refused, also if the
    renamed input comes first."""
    MDPDatastore(config_path)  # creates the dataset
    modified = config_path.stat().st_mtime
    config = yaml.safe_load(config_path.read_text())
    config["inputs"]["static"]["dim_mapping"]["grid_index"] = dict(
        method="stack", dims=["x", "y"]
    )
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    os.utime(config_path, (modified, modified))  # keep using the dataset
    with pytest.raises(ValueError, match="all or none of the inputs"):
        MDPDatastore(config_path)


@pytest.mark.parametrize(
    "values, dims, message",
    [
        (np.full(N_POINTS, 2), ("grid_index",), "only contain 0"),
        (np.full(N_POINTS, np.nan), ("grid_index",), "only contain 0"),
        (np.zeros((N_POINTS, 1)), ("grid_index", "extra"), "dimensions"),
    ],
)
def test_malformed_boundary_mask_raises(config_path, values, dims, message):
    """Anything but a 0/1 value per grid point is rejected."""
    MDPDatastore(config_path)  # creates the dataset
    _add_boundary_mask(config_path, values, dims)

    with pytest.raises(ValueError, match=message):
        _ = MDPDatastore(config_path).boundary_mask


def test_boundary_mask_variable_on_rectilinear_grid(tmp_path):
    """A mask in the dataset replaces `n_boundary_points` on any grid, and
    lines up with the data."""
    axis = np.linspace(0, DOMAIN_SIZE, 10)
    values = np.random.default_rng(0).normal(size=(N_TIMES, 10, 10))
    xr.Dataset(
        dict(
            t2m=(("time", "x", "y"), values),
            swavr0m=(("time", "x", "y"), values),
            orography=(("x", "y"), values[0]),
        ),
        coords=dict(time=TIMES, x=axis, y=axis),
    ).to_zarr(tmp_path / "source.zarr")
    config_path = tmp_path / "grid.datastore.yaml"
    config_path.write_text(
        yaml.safe_dump(
            _build_config(
                tmp_path / "source.zarr",
                grid_mapping=dict(method="stack", dims=["x", "y"]),
                spatial_dims=["x", "y"],
            )
        )
    )
    datastore = MDPDatastore(config_path, n_boundary_points=1)
    assert datastore.is_on_rectilinear_grid
    assert int(datastore.boundary_mask.sum()) == 36

    west = (datastore.get_xy("state", stacked=True)[:, 0] == 0).astype(int)
    _add_boundary_mask(config_path, west)
    mask = MDPDatastore(config_path, n_boundary_points=1).boundary_mask
    np.testing.assert_array_equal(mask, west)
    assert (mask.x.values[mask.values == 1] == 0).all()


def test_weather_dataset_sample(datastore):
    """Samples have one entry per point, in the order of the source cells."""
    dataset = WeatherDataset(datastore=datastore, split="train", ar_steps=2)
    init_states, target_states = dataset[0][:2]

    assert init_states.shape == (2, N_POINTS, 1)
    assert target_states.shape == (2, N_POINTS, 1)
    expected = torch.tensor(_scattered_points()[:, 0], dtype=torch.float32)
    torch.testing.assert_close(init_states[0, :, 0], expected)


@pytest.mark.parametrize("archetype", ["keisler", "graphcast", "hierarchical"])
def test_graph_creation(datastore, tmp_path, archetype):
    """Each archetype gives a valid graph that reaches every grid point."""
    graph_dir_path = tmp_path / "graph"
    create_graph_from_datastore(
        datastore,
        output_root_path=str(graph_dir_path),
        archetype=archetype,
        mesh_node_distance=DOMAIN_SIZE / 10,
    )

    report, _, _ = _load_validator_module().validate_graph_directory(
        graph_dir_path
    )
    assert not report.has_fails(), report.summarize()

    for name, grid_row in (("g2m", 0), ("m2g", 1)):
        edge_index = torch.load(
            graph_dir_path / f"{name}_edge_index.pt", weights_only=True
        )
        assert edge_index[grid_row].unique().numel() == N_POINTS


def _trimeshes(fig):
    """All triangle meshes in a figure, in drawing order per axis."""
    return [
        artist
        for ax in fig.axes
        for artist in ax.collections
        if isinstance(artist, matplotlib.collections.TriMesh)
        or type(artist).__name__ == "PolyCollection"
    ]


def test_plot_values_belong_to_their_points(datastore):
    """Each triangle is coloured by its own corners, not by other points."""
    da_state = datastore.get_dataarray("state", split="train")
    da = da_state.isel(time=0, state_feature=0)  # equal to x
    fig, ax = plt.subplots(
        subplot_kw={"projection": datastore.coords_projection}
    )
    mesh = vis.plot_on_axis(ax, da, datastore)

    triangulation = vis._triangulate_grid(datastore, ax.projection)
    corners = triangulation.get_masked_triangles()
    np.testing.assert_allclose(
        np.asarray(mesh.get_array()),
        _scattered_points()[corners, 0].mean(axis=1),
        rtol=1e-6,
    )
    plt.close(fig)


def test_boundary_overlay_covers_thin_boundary(datastore):
    """The overlay fades every triangle touching the boundary, i.e. all those
    that `plot_spatial_error` leaves out, even if the boundary is one point
    wide."""
    is_boundary = np.zeros(N_POINTS, dtype=int)
    is_boundary[[3, 50, 120]] = 1  # isolated, so in no triangle together
    datastore.__dict__["boundary_mask"] = datastore.boundary_mask.copy(
        data=is_boundary
    )
    da = datastore.get_dataarray("state", split="train").isel(
        time=0, state_feature=0
    )
    fig, ax = plt.subplots(
        subplot_kw={"projection": datastore.coords_projection}
    )
    interior_values = np.where(is_boundary == 1, np.nan, da.values)
    vis.plot_on_axis(ax, da, datastore, boundary_alpha=0.7)
    _, overlay = _trimeshes(fig)
    vis.plot_on_axis(ax, da.copy(data=interior_values), datastore)
    interior_mesh = _trimeshes(fig)[-1]

    is_faded = np.isfinite(np.ma.filled(overlay.get_array(), np.nan))
    is_drawn = np.isfinite(np.ma.filled(interior_mesh.get_array(), np.nan))
    assert is_faded.any()
    np.testing.assert_array_equal(is_faded, ~is_drawn)
    plt.close(fig)


def test_plot_prediction_and_spatial_error(datastore):
    """Both public plots work, also with NaN at the boundary as in
    `test_step`, and crop to the interior points."""
    da_state = datastore.get_dataarray("state", split="train")
    da = da_state.isel(time=0, state_feature=0)
    fig = vis.plot_prediction(datastore, da, da, title="Prediction")
    # The field and the boundary overlay, for target and prediction
    assert len(_trimeshes(fig)) == 4
    plt.close(fig)

    error = torch.rand(N_POINTS)
    error[torch.tensor(datastore.boundary_mask.values) == 1] = torch.nan
    fig = vis.plot_spatial_error(error, datastore)
    fig.canvas.draw()
    assert len(_trimeshes(fig)) == 2
    x_min, x_max, y_min, y_max = fig.axes[0].get_extent()
    assert min(x_min, y_min) > 0.5 * BOUNDARY_WIDTH
    assert max(x_max, y_max) < DOMAIN_SIZE
    plt.close(fig)


class _ImageRecordingLogger(pl.loggers.CSVLogger):
    """CSV logger that also keeps the keys of the figures logged to it."""

    def __init__(self, save_dir):
        super().__init__(save_dir)
        self.image_keys = []

    def log_image(self, key, images, step=None):
        """Draw each figure, so that errors in rendering are raised."""
        for figure in images:
            figure.canvas.draw()
        self.image_keys.append((key, step))


@pytest.mark.requires_training
@pytest.mark.parametrize(
    "model_name, archetype",
    [("graph_lam", "keisler"), ("hi_lam", "hierarchical")],
)
def test_train_and_evaluate(datastore, tmp_path, model_name, archetype):
    """Train for an epoch, then evaluate with example and error plots."""
    create_graph_from_datastore(
        datastore,
        output_root_path=str(datastore.root_path / "graph" / archetype),
        archetype=archetype,
        mesh_node_distance=DOMAIN_SIZE / 10,
    )
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        }
    )
    predictor = MODELS[model_name](
        datastore=datastore,
        graph_name=archetype,
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
    )
    model = DeterministicForecastingModule(
        forecaster=DeterministicARForecaster(
            predictor, datastore, config=config, loss="mse"
        ),
        config=config,
        datastore=datastore,
        n_example_pred=1,
        val_steps_to_log=[1, 2],
    )
    data_module = WeatherDataModule(
        datastore=datastore,
        ar_steps_train=2,
        ar_steps_eval=2,
        batch_size=2,
        num_workers=0,
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
    )
    logger = _ImageRecordingLogger(tmp_path / "logs")
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        detect_anomaly=True,
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=logger,
    )
    trainer.fit(model=model, datamodule=data_module)
    assert torch.isfinite(trainer.callback_metrics["val_mean_loss"])

    trainer.test(model=model, datamodule=data_module)
    assert torch.isfinite(trainer.callback_metrics["test_mean_loss"])
    assert {("t2m_example_1", 1), ("t2m_example_1", 2)} <= set(
        logger.image_keys
    )
    loss_maps = Path(logger.save_dir) / "spatial_loss_maps"
    assert {path.name for path in loss_maps.iterdir()} == {
        "loss_t1.pdf",
        "loss_t2.pdf",
    }

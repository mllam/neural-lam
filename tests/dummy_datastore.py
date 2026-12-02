# Standard library
import tempfile
from datetime import timedelta
from functools import cached_property
from pathlib import Path

# Third-party
import isodate
import numpy as np
import xarray as xr
from cartopy import crs as ccrs
from numpy import ndarray

# First-party
from neural_lam.datastore.base import (
    BaseDatastore,
    CartesianGridShape,
)


class DummyDatastore(BaseDatastore):
    """
    Datastore that creates some dummy data for testing purposes. The data
    consists of state, forcing, and static variables, and is stored in a
    regular grid (using Lambert Azimuthal Equal Area projection). The domain
    is centered on Denmark and has a size of 500x500 km.
    """

    SHORT_NAME = "dummydata"
    T0 = isodate.parse_datetime("2021-01-01T00:00:00")
    N_FEATURES = dict(state=5, forcing=2, static=1)
    spatial_coordinates = ("x", "y")
    is_on_rectilinear_grid = True

    # center the domain on Denmark
    latlon_center = [56, 10]  # latitude, longitude
    bbox_size_km = [500, 500]  # km

    def __init__(
        self,
        config_path=None,
        n_grid_points=10000,
        n_timesteps=10,
        step_length=None,
    ) -> None:
        """
        Create a dummy datastore with random data.

        Parameters
        ----------
        config_path : None
            No config file is needed for the dummy datastore. This argument is
            only present to match the signature of the other datastores.
        n_grid_points : int
            The number of grid points in the dataset. Must be a perfect square.
        n_timesteps : int
            The number of timesteps in the dataset.
        step_length : timedelta, optional
            The step length between timesteps. Defaults to timedelta(hours=1).
        """
        assert config_path is None, (
            "No config file is needed for the dummy datastore"
        )

        self._step_length = step_length or timedelta(hours=1)

        # Ensure n_grid_points is a perfect square
        n_points_1d = int(np.sqrt(n_grid_points))
        assert n_points_1d * n_points_1d == n_grid_points, (
            "n_grid_points must be a perfect square"
        )

        # create equal area grid
        lx, ly = self.bbox_size_km
        x = np.linspace(-lx / 2.0 * 1.0e3, lx / 2.0 * 1.0e3, n_points_1d)
        y = np.linspace(-ly / 2.0 * 1.0e3, ly / 2.0 * 1.0e3, n_points_1d)

        xs, ys = np.meshgrid(x, y)

        # Create lat/lon coordinates using equal area projection
        lon_mesh, lat_mesh = (
            ccrs.PlateCarree()
            .transform_points(
                src_crs=self.coords_projection,
                x=xs.flatten(),
                y=ys.flatten(),
            )[:, :2]
            .T
        )

        # Create base dataset with proper coordinates
        self.ds = xr.Dataset(
            coords={
                "x": (
                    "x",
                    x,
                    {"units": "m"},
                ),  # Use first column for x coordinates
                "y": (
                    "y",
                    y,
                    {"units": "m"},
                ),  # Use first row for y coordinates
                "longitude": (
                    "grid_index",
                    lon_mesh.flatten(),
                    {"units": "degrees_east"},
                ),
                "latitude": (
                    "grid_index",
                    lat_mesh.flatten(),
                    {"units": "degrees_north"},
                ),
            }
        )
        # Create data variables with proper dimensions
        for category, n in self.N_FEATURES.items():
            feature_names = [f"{category}_feat_{i}" for i in range(n)]
            feature_units = ["-" for _ in range(n)]  # Placeholder units
            feature_long_names = [
                f"Long name for {name}" for name in feature_names
            ]

            self.ds[f"{category}_feature"] = feature_names
            self.ds[f"{category}_feature_units"] = (
                f"{category}_feature",
                feature_units,
            )
            self.ds[f"{category}_feature_long_name"] = (
                f"{category}_feature",
                feature_long_names,
            )

            # Define dimensions and create random data
            dims = ["grid_index", f"{category}_feature"]
            shape: tuple[int, ...]
            if category != "static":
                dims.append("time")
                shape = (n_grid_points, n, n_timesteps)
            else:
                shape = (n_grid_points, n)

            # Create random data
            data = np.random.randn(*shape)

            # Create DataArray with proper dimensions
            self.ds[category] = xr.DataArray(
                data,
                dims=dims,
                coords={
                    f"{category}_feature": feature_names,
                },
            )

            if category != "static":
                times = [
                    self.T0 + self.step_length * i for i in range(n_timesteps)
                ]
                self.ds.coords["time"] = times

        # Add boundary mask
        self.ds["boundary_mask"] = xr.DataArray(
            np.random.choice([0, 1], size=(n_points_1d, n_points_1d)),
            dims=["x", "y"],
        )

        # Stack the spatial dimensions into grid_index
        self.ds = self.ds.stack(grid_index=self.spatial_coordinates)
        self.is_ensemble = "ensemble_member" in self.ds["state"].dims
        self.has_ensemble_forcing = "ensemble_member" in self.ds["forcing"].dims

        # Create temporary directory for storing derived files
        self._tempdir = tempfile.TemporaryDirectory()
        self._root_path = Path(self._tempdir.name)
        self._num_grid_points = n_grid_points

    def __del__(self):
        """
        Cleanup temporary directory
        """
        if hasattr(self, "_tempdir"):
            self._tempdir.cleanup()

    @property
    def root_path(self) -> Path:
        """
        The root path to the datastore. It is relative to this that any derived
        files (for example the graph components) are stored.

        Returns
        -------
        pathlib.Path
            The root path to the datastore.

        """
        return self._root_path

    @property
    def config(self) -> dict:
        """The configuration of the datastore.

        Returns
        -------
        collections.abc.Mapping
            The configuration of the datastore, any dict like object can be
            returned.

        """
        return {}

    @property
    def step_length(self) -> timedelta:
        """The step length of the dataset as a time interval.

        Returns:
            timedelta: The step length as a datetime.timedelta object.

        """
        return self._step_length

    def get_vars_names(self, category: str) -> list[str]:
        """Get the names of the variables in the given category.

        Parameters
        ----------
        category : str
            The category of the variables (state/forcing/static).

        Returns
        -------
        List[str]
            The names of the variables.

        """
        return self.ds[f"{category}_feature"].values.tolist()

    def get_vars_units(self, category: str) -> list[str]:
        """Get the units of the variables in the given category.

        Parameters
        ----------
        category : str
            The category of the variables (state/forcing/static).

        Returns
        -------
        List[str]
            The units of the variables.

        """
        return self.ds[f"{category}_feature_units"].values.tolist()

    def get_vars_long_names(self, category: str) -> list[str]:
        """Get the long names of the variables in the given category.

        Parameters
        ----------
        category : str
            The category of the variables (state/forcing/static).

        Returns
        -------
        List[str]
            The long names of the variables.

        """
        return self.ds[f"{category}_feature_long_name"].values.tolist()

    def get_num_data_vars(self, category: str) -> int:
        """Get the number of data variables in the given category.

        Parameters
        ----------
        category : str
            The category of the variables (state/forcing/static).

        Returns
        -------
        int
            The number of data variables.

        """
        return self.ds[f"{category}_feature"].size

    def get_standardization_dataarray(self, category: str) -> xr.Dataset:
        """
        Return the standardization (i.e. scaling to mean of 0.0 and standard
        deviation of 1.0) dataarray for the given category. This should contain
        a `{category}_mean` and `{category}_std` variable for each variable in
        the category.
        For `category=="state"`, the dataarray should also contain a
        `state_diff_mean_standardized` and `state_diff_std_standardized`
        variable for the one-step differences of the state variables.
        The returned dataarray should at least have dimensions of
        `({category}_feature)`, but can also include for example `grid_index`
        (if the standardization is done per grid point for example).

        Parameters
        ----------
        category : str
            The category of the dataset (state/forcing/static).

        Returns
        -------
        xr.Dataset
            The standardization dataarray for the given category, with variables
            for the mean and standard deviation of the variables (and
            differences for state variables).

        """
        ds_standardization = xr.Dataset()

        ops = ["mean", "std"]
        if category == "state":
            ops += ["diff_mean_standardized", "diff_std_standardized"]

        for op in ops:
            da_op = xr.ones_like(self.ds[f"{category}_feature"]).astype(float)
            ds_standardization[f"{category}_{op}"] = da_op

        return ds_standardization

    def get_dataarray(
        self, category: str, split: str | None, standardize: bool = False
    ) -> xr.DataArray | None:
        """
        Return the processed data (as a single `xr.DataArray`) for the given
        category of data and test/train/val-split that covers all the data (in
        space and time) of a given category (state/forcing/static). A
        datastore must be able to return for the "state" category, but
        "forcing" and "static" are optional (in which case the method should
        return `None`). For the "static" category the `split` is allowed to be
        `None` because the static data is the same for all splits.

        The returned dataarray is expected to at minimum have dimensions of
        `(grid_index, {category}_feature)` so that any spatial dimensions have
        been stacked into a single dimension and all variables and levels have
        been stacked into a single feature dimension named by the `category` of
        data being loaded.

        For categories of data that have a time dimension (i.e. not static
        data), the dataarray is expected additionally have `(analysis_time,
        elapsed_forecast_duration)` dimensions if `is_forecast` is True, or
        `(time)` if `is_forecast` is False.

        If we have multiple ensemble members of state data, the returned state
        dataarray is expected to have an additional `ensemble_member`
        dimension. If `has_ensemble_forcing=True`, the returned forcing
        dataarray is expected to have an additional `ensemble_member`
        dimension.

        Parameters
        ----------
        category : str
            The category of the dataset (state/forcing/static).
        split : str
            The time split to filter the dataset (train/val/test).
        standardize: bool
            If the dataarray should be returned standardized

        Returns
        -------
        xr.DataArray or None
            The xarray DataArray object with processed dataset.

        """
        dim_order = self.expected_dim_order(category=category)
        da_category = self.ds[category].transpose(*dim_order)

        if standardize:
            return self._standardize_datarray(da_category, category=category)

        return da_category

    @cached_property
    def boundary_mask(self) -> xr.DataArray:
        """
        Return the boundary mask for the dataset, with spatial dimensions
        stacked. Where the value is 1, the grid point is a boundary point, and
        where the value is 0, the grid point is not a boundary point.

        Returns
        -------
        xr.DataArray
            The boundary mask for the dataset, with dimensions
            `('grid_index',)`.

        """
        return self.ds["boundary_mask"]

    def get_xy(self, category: str, stacked: bool) -> ndarray:
        """Return the x, y coordinates of the dataset.

        Parameters
        ----------
        category : str
            The category of the dataset (state/forcing/static).
        stacked : bool
            Whether to stack the x, y coordinates.

        Returns
        -------
        np.ndarray
            The x, y coordinates of the dataset, returned differently based on
            the value of `stacked`:
            - `stacked==True`: shape `(n_grid_points, 2)` where
                               n_grid_points=N_x*N_y.
            - `stacked==False`: shape `(N_x, N_y, 2)`

        """
        # assume variables are stored in dimensions [grid_index, ...]
        ds_category = self.unstack_grid_coords(da_or_ds=self.ds[category])

        da_xs = ds_category.x
        da_ys = ds_category.y

        assert da_xs.ndim == da_ys.ndim == 1, "x and y coordinates must be 1D"

        da_x, da_y = xr.broadcast(da_xs, da_ys)
        da_xy = xr.concat([da_x, da_y], dim="grid_coord")

        if stacked:
            da_xy = da_xy.stack(grid_index=self.spatial_coordinates).transpose(
                "grid_index",
                "grid_coord",
            )
        else:
            dims = [
                "x",
                "y",
                "grid_coord",
            ]
            da_xy = da_xy.transpose(*dims)

        return da_xy.values

    @property
    def coords_projection(self) -> ccrs.Projection:
        """Return the projection object for the coordinates.

        The projection object is used to plot the coordinates on a map.

        Returns
        -------
        cartopy.crs.Projection:
            The projection object.

        """
        # make a projection centered on Denmark
        lat_center, lon_center = self.latlon_center
        return ccrs.LambertAzimuthalEqualArea(
            central_latitude=lat_center, central_longitude=lon_center
        )

    @property
    def num_grid_points(self) -> int:
        """Return the number of grid points in the dataset.

        Returns
        -------
        int
            The number of grid points in the dataset.

        """
        return self._num_grid_points

    @cached_property
    def rectilinear_grid_shape(self) -> CartesianGridShape:
        """The shape of the rectilinear grid, shared by all categories.

        Returns
        -------
        CartesianGridShape:
            The shape of the rectilinear grid, which has `x` and
            `y` attributes.
        """

        n_points_1d = int(np.sqrt(self.num_grid_points))
        return CartesianGridShape(x=n_points_1d, y=n_points_1d)


class PerGridStateDummyDatastore(DummyDatastore):
    """Dummy datastore with distinct state statistics at each grid point."""

    def __init__(
        self, order="grid_feature", n_grid_points=9, zero_std=False
    ) -> None:
        super().__init__(n_grid_points=n_grid_points, n_timesteps=10)
        self.stats_order = order
        self.zero_std = zero_std

    def get_standardization_dataarray(self, category: str) -> xr.Dataset:
        """Return state statistics in the requested named dimension order."""
        stats = super().get_standardization_dataarray(category)
        if category != "state":
            return stats

        grid = np.arange(self.num_grid_points)[:, None]
        feature = np.arange(self.get_num_data_vars("state"))[None, :]
        values = {
            "state_mean": 10 + 3 * grid + 0.7 * feature,
            "state_std": 2 + 0.3 * grid + 0.2 * feature,
            "state_diff_mean_standardized": 0.4 + 0.07 * grid + 0.03 * feature,
            "state_diff_std_standardized": 0.8 + 0.11 * grid + 0.05 * feature,
        }
        if self.zero_std:
            values["state_std"][0, 0] = 0

        for name, value in values.items():
            if self.stats_order == "feature":
                value = value[0]
                dims = ("state_feature",)
            elif self.stats_order == "feature_grid":
                value = value.T
                dims = ("state_feature", "grid_index")
            elif self.stats_order == "grid_feature":
                dims = ("grid_index", "state_feature")
            else:
                raise ValueError(
                    f"Unknown state statistics order: {self.stats_order}"
                )
            stats[name] = xr.DataArray(value, dims=dims)
        return stats


class BoundaryDummyDatastore(DummyDatastore):
    """DummyDatastore without `state` data, like an ERA5 boundary.

    Forcing values encode `feature * 1000 + time` and the forcing statistics
    differ per feature, so the stacking order of the boundary is testable.
    """

    SHORT_NAME = "dummydata_boundary"
    N_FEATURES = dict(state=0, forcing=3, static=1)

    def __init__(self, n_grid_points=400, n_timesteps=10, step_length=None):
        super().__init__(
            n_grid_points=n_grid_points,
            n_timesteps=n_timesteps,
            step_length=step_length,
        )
        state_vars = [
            v
            for v in (
                "state",
                "state_feature",
                "state_feature_units",
                "state_feature_long_name",
            )
            if v in self.ds.variables
        ]
        if state_vars:
            self.ds = self.ds.drop_vars(state_vars)
        self._encode_forcing_by_feature()

    def _encode_forcing_by_feature(self) -> None:
        """Replace forcing values with `feature * 1000 + time`."""
        da_forcing = self.ds["forcing"]
        feature_axis = da_forcing.dims.index("forcing_feature")
        time_axis = da_forcing.dims.index("time")
        shape = [1] * da_forcing.ndim
        shape[feature_axis] = da_forcing.sizes["forcing_feature"]
        features = np.arange(da_forcing.sizes["forcing_feature"]).reshape(shape)
        shape = [1] * da_forcing.ndim
        shape[time_axis] = da_forcing.sizes["time"]
        times = np.arange(da_forcing.sizes["time"]).reshape(shape)
        # In place, rebuilding would drop the `grid_index` MultiIndex
        da_forcing.values[...] = features * 1000.0 + times

    def get_standardization_dataarray(self, category: str) -> xr.Dataset:
        """Return the base statistics, with distinct ones per forcing
        feature."""
        ds = super().get_standardization_dataarray(category=category)
        if category == "forcing":
            n_features = self.N_FEATURES["forcing"]
            ds["forcing_mean"].values[:] = np.arange(1.0, n_features + 1.0)
            ds["forcing_std"].values[:] = np.arange(2.0, n_features + 2.0)
        return ds

    def get_xy(self, category: str, stacked: bool) -> ndarray:
        if category == "state":
            raise KeyError(
                "BoundaryDummyDatastore has no state category; "
                "use 'forcing' instead."
            )
        return super().get_xy(category=category, stacked=stacked)

    def get_vars_names(self, category: str) -> list[str]:
        if category == "state":
            raise KeyError(
                "BoundaryDummyDatastore has no state category; "
                "use 'forcing' instead."
            )
        return super().get_vars_names(category=category)


class EnsembleDummyDatastore(BaseDatastore):
    """Small offline datastore for ensemble WeatherDataset tests.

    Generates synthetic ensemble data (state + forcing) for both analysis
    and forecast modes, with configurable ensemble-member count.  Values
    are deterministic functions of the axis indices so that tests can
    assert exact numeric expectations.
    """

    T0 = np.datetime64("2021-01-01T00:00:00")

    def __init__(
        self,
        *,
        is_forecast: bool = False,
        forcing_has_ensemble: bool = False,
        n_ensemble_members: int = 3,
        n_timesteps: int = 10,
        n_analysis_times: int = 4,
        n_forecast_steps: int = 6,
    ):
        self.is_forecast = is_forecast
        self._forcing_has_ensemble = forcing_has_ensemble
        self._step_length = timedelta(hours=1)
        self._root_path = Path()

        self._state_feature = np.array(["state_feat_0"], dtype=object)
        self._forcing_feature = np.array(["forcing_feat_0"], dtype=object)
        self._grid_index = np.array([0], dtype=int)
        self._ensemble_member = np.arange(n_ensemble_members, dtype=int)

        step_ns = np.timedelta64(int(self._step_length.total_seconds()), "s")

        if is_forecast:
            self._init_forecast_data(
                n_analysis_times,
                n_forecast_steps,
                n_ensemble_members,
                step_ns,
                forcing_has_ensemble,
            )
        else:
            self._init_analysis_data(
                n_timesteps,
                n_ensemble_members,
                step_ns,
                forcing_has_ensemble,
            )
        self.is_ensemble = "ensemble_member" in self._da_state.dims
        self.has_ensemble_forcing = "ensemble_member" in self._da_forcing.dims

    # ---- data initialisation helpers ----------------------------------------

    def _init_forecast_data(
        self,
        n_analysis_times,
        n_forecast_steps,
        n_ensemble_members,
        step_ns,
        forcing_has_ensemble,
    ):
        analysis_time = (
            self.T0 + np.arange(n_analysis_times) * step_ns
        ).astype("datetime64[ns]")
        elapsed = (np.arange(n_forecast_steps) * step_ns).astype(
            "timedelta64[ns]"
        )

        analysis_axis = np.arange(n_analysis_times).reshape(-1, 1, 1, 1, 1)
        forecast_axis = np.arange(n_forecast_steps).reshape(1, -1, 1, 1, 1)
        ensemble_axis = np.arange(n_ensemble_members).reshape(1, 1, -1, 1, 1)

        state_values = (
            analysis_axis * 1000 + forecast_axis * 10 + ensemble_axis
        ).astype(np.float32)
        self._da_state = xr.DataArray(
            state_values,
            dims=(
                "analysis_time",
                "elapsed_forecast_duration",
                "ensemble_member",
                "grid_index",
                "state_feature",
            ),
            coords={
                "analysis_time": analysis_time,
                "elapsed_forecast_duration": elapsed,
                "ensemble_member": self._ensemble_member,
                "grid_index": self._grid_index,
                "state_feature": self._state_feature,
            },
        )

        if forcing_has_ensemble:
            forcing_values = (
                10000
                + analysis_axis * 1000
                + forecast_axis * 10
                + ensemble_axis
            ).astype(np.float32)
            self._da_forcing = xr.DataArray(
                forcing_values,
                dims=(
                    "analysis_time",
                    "elapsed_forecast_duration",
                    "ensemble_member",
                    "grid_index",
                    "forcing_feature",
                ),
                coords={
                    "analysis_time": analysis_time,
                    "elapsed_forecast_duration": elapsed,
                    "ensemble_member": self._ensemble_member,
                    "grid_index": self._grid_index,
                    "forcing_feature": self._forcing_feature,
                },
            )
        else:
            analysis_axis_ne = np.arange(n_analysis_times).reshape(-1, 1, 1, 1)
            forecast_axis_ne = np.arange(n_forecast_steps).reshape(1, -1, 1, 1)
            forcing_values = (
                20000 + analysis_axis_ne * 1000 + forecast_axis_ne * 10
            ).astype(np.float32)
            self._da_forcing = xr.DataArray(
                forcing_values,
                dims=(
                    "analysis_time",
                    "elapsed_forecast_duration",
                    "grid_index",
                    "forcing_feature",
                ),
                coords={
                    "analysis_time": analysis_time,
                    "elapsed_forecast_duration": elapsed,
                    "grid_index": self._grid_index,
                    "forcing_feature": self._forcing_feature,
                },
            )

    def _init_analysis_data(
        self,
        n_timesteps,
        n_ensemble_members,
        step_ns,
        forcing_has_ensemble,
    ):
        time = (self.T0 + np.arange(n_timesteps) * step_ns).astype(
            "datetime64[ns]"
        )
        time_axis = np.arange(n_timesteps).reshape(-1, 1, 1, 1)
        ensemble_axis = np.arange(n_ensemble_members).reshape(1, -1, 1, 1)

        state_values = (time_axis * 100 + ensemble_axis).astype(np.float32)
        self._da_state = xr.DataArray(
            state_values,
            dims=("time", "ensemble_member", "grid_index", "state_feature"),
            coords={
                "time": time,
                "ensemble_member": self._ensemble_member,
                "grid_index": self._grid_index,
                "state_feature": self._state_feature,
            },
        )

        if forcing_has_ensemble:
            forcing_values = (10000 + time_axis * 100 + ensemble_axis).astype(
                np.float32
            )
            self._da_forcing = xr.DataArray(
                forcing_values,
                dims=(
                    "time",
                    "ensemble_member",
                    "grid_index",
                    "forcing_feature",
                ),
                coords={
                    "time": time,
                    "ensemble_member": self._ensemble_member,
                    "grid_index": self._grid_index,
                    "forcing_feature": self._forcing_feature,
                },
            )
        else:
            time_axis_ne = np.arange(n_timesteps).reshape(-1, 1, 1)
            forcing_values = (20000 + time_axis_ne * 100).astype(np.float32)
            self._da_forcing = xr.DataArray(
                forcing_values,
                dims=("time", "grid_index", "forcing_feature"),
                coords={
                    "time": time,
                    "grid_index": self._grid_index,
                    "forcing_feature": self._forcing_feature,
                },
            )

    # ---- BaseDatastore interface --------------------------------------------

    @property
    def root_path(self) -> Path:
        return self._root_path

    @property
    def config(self) -> dict:
        return {}

    @property
    def step_length(self) -> timedelta:
        return self._step_length

    def get_vars_units(self, category: str) -> list[str]:
        return ["-"]

    def get_vars_names(self, category: str) -> list[str]:
        if category == "state":
            return self._state_feature.tolist()
        if category == "forcing":
            return self._forcing_feature.tolist()
        if category == "static":
            return ["static_feat_0"]
        raise NotImplementedError(category)

    def get_vars_long_names(self, category: str) -> list[str]:
        return self.get_vars_names(category=category)

    def get_num_data_vars(self, category: str) -> int:
        return len(self.get_vars_names(category=category))

    def get_standardization_dataarray(self, category: str) -> xr.Dataset:
        ds = xr.Dataset()
        feat_name = f"{category}_feature"
        coords = {feat_name: self.get_vars_names(category=category)}
        ds[f"{category}_mean"] = xr.DataArray(
            [0.0], dims=[feat_name], coords=coords
        )
        ds[f"{category}_std"] = xr.DataArray(
            [1.0], dims=[feat_name], coords=coords
        )
        if category == "state":
            ds["state_diff_mean_standardized"] = xr.DataArray(
                [0.0],
                dims=["state_feature"],
                coords={"state_feature": self._state_feature},
            )
            ds["state_diff_std_standardized"] = xr.DataArray(
                [1.0],
                dims=["state_feature"],
                coords={"state_feature": self._state_feature},
            )
        return ds

    def get_dataarray(
        self, category: str, split: str | None, standardize: bool = False
    ) -> xr.DataArray | None:
        if category == "state":
            da = self._da_state
        elif category == "forcing":
            da = self._da_forcing
        else:
            return None

        if standardize:
            return self._standardize_datarray(da=da, category=category)
        return da

    @property
    def boundary_mask(self) -> xr.DataArray:
        return xr.DataArray(
            [0], dims=("grid_index",), coords={"grid_index": [0]}
        )

    def get_xy(self, category: str, stacked: bool) -> np.ndarray:
        return np.array([[0.0, 0.0]])

    @property
    def coords_projection(self):
        return None

    @property
    def num_grid_points(self) -> int:
        return 1

    @property
    def state_feature_weights_values(self) -> list[float]:
        return [1.0]


def set_framed_boundary(
    datastore: DummyDatastore, width: int = 1
) -> np.ndarray:
    """Replace the random boundary mask with a frame of `width` cells."""
    shape = (
        datastore.rectilinear_grid_shape.x,
        datastore.rectilinear_grid_shape.y,
    )
    mask = np.ones(shape, dtype=int)
    mask[width:-width, width:-width] = 0
    # `grid_index` is the stacked ("x", "y") dimension, so a C-order flatten
    # of an (x, y) array lines up with it.
    datastore.ds["boundary_mask"] = xr.DataArray(
        mask.reshape(-1), dims=["grid_index"]
    )
    datastore.__dict__.pop("boundary_mask", None)  # bust the cached_property
    return mask

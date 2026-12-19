"""Writing of the forecasts made during evaluation to a zarr dataset."""

# Standard library
from pathlib import Path
from typing import Any

# Third-party
import dask.array
import numpy as np
import pytorch_lightning as pl
import torch
import xarray as xr
import zarr
from loguru import logger

# Local
from .datastore.base import BaseDatastore
from .weather_dataset import WeatherDataset

# Uncompressed size of forecast values to fill a chunk up to. Chunks never span
# several forecasts, and are larger than this if a single field is.
_MAX_CHUNK_BYTES = 32 * 2**20

_TIME_ENCODING = {"units": "seconds since 1970-01-01", "dtype": "int64"}


def _grid_layout(
    datastore: BaseDatastore, da_state: xr.DataArray
) -> xr.DataArray:
    """
    Find where each grid point goes in the spatial dimensions of the output.

    Parameters
    ----------
    datastore : BaseDatastore
        Datastore providing the grid.
    da_state : xr.DataArray
        State data from the datastore.

    Returns
    -------
    xr.DataArray
        Positions along `grid_index`, with the coordinates of the grid. Has
        the spatial coordinates of the datastore as dimensions if it is on a
        rectilinear grid, otherwise `grid_index`.
    """
    da_point = da_state.isel(
        {dim: 0 for dim in da_state.dims if dim != "grid_index"}, drop=True
    )
    da_layout = da_point.copy(data=np.arange(da_point.size))
    if datastore.is_on_rectilinear_grid:
        da_layout = datastore.unstack_grid_coords(da_layout)
    elif "grid_index" in da_layout.indexes:
        # A multi-index can not be stored, its levels can
        da_layout = da_layout.reset_index("grid_index")
    layout = da_layout.values

    lons_lats = datastore.get_lat_lon("state")
    for name, values in zip(("longitude", "latitude"), lons_lats.T):
        if name not in da_layout.dims:
            da_layout.coords[name] = (da_layout.dims, values[layout])
    return da_layout


def _forecast_times(dataset: WeatherDataset) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the initial and lead times of the forecasts for a dataset.

    Samples are consecutive steps in the datastore, whatever the time between
    them is, so this uses the times in the datastore.

    Parameters
    ----------
    dataset : WeatherDataset
        The dataset with the samples to make forecasts for.

    Returns
    -------
    init_times : np.ndarray
        Time of the last initial state of each forecast.
    leads : np.ndarray
        Time from there to each target state, the same for all forecasts.

    Raises
    ------
    ValueError
        If the lead times differ between the forecasts.
    """
    init_times = dataset._sample_window_times()[0]
    # Position of the first target state in the first sample
    start = max(dataset.INIT_STEPS, dataset.num_past_forcing_steps)
    steps = start + np.arange(dataset.ar_steps)
    if dataset.datastore.is_forecast:
        launches = dataset.da_state.analysis_time.values[:, np.newaxis]
        valid_times = (
            launches + dataset.da_state.elapsed_forecast_duration.values[steps]
        )
    else:
        samples = np.arange(len(init_times))[:, np.newaxis]
        valid_times = dataset.da_state.time.values[samples + steps]

    leads = valid_times - init_times[:, np.newaxis]
    is_different = (leads != leads[0]).any(axis=1)
    if is_different.any():
        raise ValueError(
            "Can not write the forecasts to one dataset, since they have "
            "different lead times. The time steps in the datastore are not "
            "evenly spaced, e.g. in the forecast from "
            f"{init_times[is_different][0]}."
        )
    return (
        init_times.astype("datetime64[ns]"),
        leads[0].astype("timedelta64[ns]"),
    )


def _choose_chunks(
    num_leads: int, num_points: int, num_features: int
) -> tuple[int, int]:
    """
    Choose how many lead times and features to store per chunk.

    Parameters
    ----------
    num_leads : int
        Number of lead times in a forecast.
    num_points : int
        Number of grid points. All of them are stored in the same chunk.
    num_features : int
        Number of state features.

    Returns
    -------
    tuple of int
        Number of lead times and number of features per chunk, the most that
        fit in `_MAX_CHUNK_BYTES`. Only a chunk with a single lead time has
        less than all features.
    """
    num_fields = _MAX_CHUNK_BYTES // (num_points * np.dtype("float32").itemsize)
    if num_fields >= num_features:
        return min(num_leads, num_fields // num_features), num_features
    return 1, max(1, num_fields)


class ForecastZarrWriter(pl.Callback):
    """
    Write all forecasts made by ``Trainer.test`` to one zarr dataset.

    The forecasts are written in physical units to the variable `state`, with
    dimensions `(analysis_time, elapsed_forecast_duration, [ensemble_member,]
    <grid dimensions>, state_feature)`. A predicted standard deviation is
    written in the same way to `state_std`. The grid dimensions are those of
    the original grid if the datastore is on a rectilinear grid, otherwise
    `grid_index`.

    `analysis_time` is the time of the last initial state, so the first lead
    time is one time step. All forecasts must have the same lead times.

    The dataset is allocated for all samples by the first process, before any
    forecast is made. Every process then writes its own forecasts to chunks no
    other process writes to. Forecasts that were never made, e.g. because the
    run was interrupted, are NaN.
    """

    def __init__(self, path: str | Path) -> None:
        """
        Set up the writer.

        Parameters
        ----------
        path : str or Path
            Where to create the zarr dataset.

        Raises
        ------
        FileExistsError
            If there already is something at `path`.
        """
        super().__init__()
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(
                f"Can not write forecasts to {self.path}, it already exists."
            )
        # Sample indices of each batch on this process
        self._batch_samples: list[list[int]] = []
        # Samples on this process that another process writes
        self._skipped_samples: set[int] = set()
        # Number of ensemble members in the datastore, if they are samples
        self._num_sample_members: int | None = None
        self._layout: np.ndarray = np.empty(0, dtype=int)
        self._arrays: dict[str, Any] = {}  # zarr arrays

    def on_test_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """
        Allocate the dataset and find out which samples to write.

        Parameters
        ----------
        trainer : pl.Trainer
            The trainer running the evaluation.
        pl_module : pl.LightningModule
            The module making the forecasts.

        Raises
        ------
        NotImplementedError
            If an ensemble is made from each member of an ensemble datastore.
        """
        dataloader: Any = trainer.test_dataloaders
        dataset: WeatherDataset = dataloader.dataset
        datastore = dataset.datastore

        # The number of members made from each sample, if not deterministic
        ensemble_size = getattr(pl_module, "eval_ensemble_size", None)
        self._num_sample_members = None
        members = None
        if datastore.is_ensemble and not dataset.load_single_member:
            if ensemble_size is not None:
                raise NotImplementedError(
                    "Can not write an ensemble forecast for each ensemble "
                    "member in the datastore. Use `--load_single_member` to "
                    "start from the first member only."
                )
            members = dataset.da_state.ensemble_member.values
            self._num_sample_members = len(members)
        elif ensemble_size is not None:
            members = np.arange(ensemble_size)

        # Test batches are not shuffled, so this gives the samples in the
        # order that they are run
        self._batch_samples = [list(b) for b in dataloader.batch_sampler]
        self._skipped_samples = self._find_repeated_samples(trainer, pl_module)

        da_layout = _grid_layout(datastore, dataset.da_state)
        self._layout = da_layout.values
        variables = ["state"]
        if getattr(pl_module.forecaster, "predicts_std", False) and (
            ensemble_size is None
        ):
            variables.append("state_std")

        if trainer.is_global_zero:
            self._create_dataset(dataset, da_layout, members, variables)
        trainer.strategy.barrier("forecast_dataset_created")
        group = zarr.open_group(str(self.path), mode="r+")
        self._arrays = {name: group[name] for name in variables}

    def _find_repeated_samples(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> set[int]:
        """
        Find samples also run by an earlier process.

        Lightning repeats samples to give all processes equally many.

        Parameters
        ----------
        trainer : pl.Trainer
            The trainer running the evaluation.
        pl_module : pl.LightningModule
            The module making the forecasts.

        Returns
        -------
        set of int
            Indices of the samples that this process should not write.
        """
        if trainer.world_size == 1:
            return set()
        samples = torch.tensor(
            [sample for batch in self._batch_samples for sample in batch],
            device=pl_module.device,
        )
        all_samples: Any = pl_module.all_gather(samples)
        earlier = all_samples[: trainer.global_rank].flatten().tolist()
        return set(samples.tolist()) & set(earlier)

    def _create_dataset(
        self,
        dataset: WeatherDataset,
        da_layout: xr.DataArray,
        members: np.ndarray | None,
        variables: list[str],
    ) -> None:
        """
        Write the metadata and coordinates, and allocate the variables.

        Parameters
        ----------
        dataset : WeatherDataset
            The dataset with the samples to make forecasts for.
        da_layout : xr.DataArray
            Grid of the output, see `_grid_layout`.
        members : np.ndarray or None
            Ensemble members, if there should be such a dimension.
        variables : list of str
            Names of the variables to allocate.
        """
        datastore = dataset.datastore
        # As objects, since zarr has no stable format for fixed-length strings
        feature_names, feature_units, feature_long_names = (
            np.array(values, dtype=object)
            for values in (
                datastore.get_vars_names("state"),
                datastore.get_vars_units("state"),
                datastore.get_vars_long_names("state"),
            )
        )
        init_times, leads = _forecast_times(dataset)

        leads_per_chunk, features_per_chunk = _choose_chunks(
            len(leads), da_layout.size, len(feature_names)
        )
        sizes = {
            "analysis_time": len(init_times),
            "elapsed_forecast_duration": len(leads),
        }
        chunks = [1, leads_per_chunk]
        if members is not None:
            sizes["ensemble_member"] = len(members)
            chunks.append(1)
        sizes |= {str(dim): size for dim, size in da_layout.sizes.items()}
        sizes["state_feature"] = len(feature_names)
        chunks += [*da_layout.shape, features_per_chunk]

        coords: dict[str, Any] = {
            **{str(name): da for name, da in da_layout.coords.items()},
            "analysis_time": init_times,
            "elapsed_forecast_duration": leads,
            "valid_time": (
                ("analysis_time", "elapsed_forecast_duration"),
                init_times[:, np.newaxis] + leads,
            ),
            "state_feature": feature_names,
            "state_feature_units": ("state_feature", feature_units),
            "state_feature_long_name": ("state_feature", feature_long_names),
        }
        if members is not None:
            coords["ensemble_member"] = members

        # Only describes the variables, no values are computed or written
        unwritten = dask.array.full(
            tuple(sizes.values()), np.nan, dtype="float32", chunks=-1
        )
        ds = xr.Dataset(
            {name: (tuple(sizes), unwritten) for name in variables},
            coords=coords,
        )
        ds.to_zarr(
            self.path,
            mode="w-",
            compute=False,
            encoding={name: {"chunks": tuple(chunks)} for name in variables}
            | {
                "analysis_time": _TIME_ENCODING,
                "valid_time": _TIME_ENCODING,
                "elapsed_forecast_duration": {
                    "units": "seconds",
                    "dtype": "int64",
                },
            },
        )
        logger.info(f"Writing {len(init_times)} forecasts to {self.path}")

    def on_test_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """
        Write the forecasts of one batch.

        Parameters
        ----------
        trainer : pl.Trainer
            The trainer running the evaluation.
        pl_module : pl.LightningModule
            The module making the forecasts.
        outputs : dict
            What `test_step` returned: the standardized `prediction` and its
            `pred_std`, which can be `None`.
        batch : tuple
            The batch the forecasts were made for.
        batch_idx : int
            Index of the batch.
        dataloader_idx : int
            Index of the dataloader, there is only one.
        """
        state_std: Any = pl_module.state_std
        state_mean: Any = pl_module.state_mean

        # One forecast at a time, to not need memory for a whole batch
        for i, sample in enumerate(self._batch_samples[batch_idx]):
            if sample in self._skipped_samples:
                continue
            forecast = {
                "state": outputs["prediction"][i].float() * state_std
                + state_mean
            }
            if "state_std" in self._arrays:
                forecast["state_std"] = (
                    outputs["pred_std"][i].float() * state_std
                )
            for name, tensor in forecast.items():
                if tensor.ndim == 4:
                    # Members come before lead times in an ensemble forecast
                    tensor = tensor.transpose(0, 1)
                fields = tensor.cpu().numpy()[..., self._layout, :]
                if self._num_sample_members is None:
                    self._arrays[name][sample] = fields
                else:
                    time_i, member_i = divmod(sample, self._num_sample_members)
                    self._arrays[name][time_i, :, member_i] = fields

"""Convert named state statistics to the tensor layout used by models."""

# Third-party
import numpy as np
import xarray as xr


def state_stat_values(stat: xr.DataArray) -> np.ndarray:
    """Return state statistics with grid before feature, if grid is present.

    Parameters
    ----------
    stat : xr.DataArray
        State statistics with ``state_feature`` and optional ``grid_index``
        dimensions in either order.

    Returns
    -------
    np.ndarray
        Values with shape ``(state_feature,)`` or
        ``(grid_index, state_feature)``.
    """
    return stat.transpose(
        "grid_index", "state_feature", missing_dims="ignore"
    ).values

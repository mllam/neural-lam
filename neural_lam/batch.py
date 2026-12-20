"""Containers for the samples and batches passed from dataset to model."""

# Standard library
from typing import NamedTuple

# Third-party
import torch


class ForecastBatch(NamedTuple):
    """
    Sample from ``WeatherDataset``, or a batch of them.

    PyTorch collates and pins, and Lightning moves between devices, each field
    of a ``NamedTuple`` separately while preserving its type. No custom
    ``collate_fn`` or ``to`` method is therefore needed.

    Shapes are given for a single sample. Collation adds a leading batch
    dimension ``B`` to every field.

    Attributes
    ----------
    init_states : torch.Tensor
        Interior initial states, shape ``(2, num_grid_nodes, num_state_vars)``.
    target_states : torch.Tensor
        Interior target states, shape
        ``(pred_steps, num_grid_nodes, num_state_vars)``.
    forcing : torch.Tensor
        Windowed interior forcing, shape
        ``(pred_steps, num_grid_nodes, num_windowed_forcing_vars)`` where
        ``num_windowed_forcing_vars = num_forcing_vars``
        ``* (num_past_forcing_steps + num_future_forcing_steps + 1)``.
    boundary_forcing : torch.Tensor
        Windowed forcing from the boundary datastore, shape
        ``(pred_steps, num_boundary_grid_nodes, num_windowed_boundary_vars)``.
        Without a boundary datastore the tensor is empty, with shape
        ``(pred_steps, num_grid_nodes, 0)``.
    target_times : torch.Tensor
        Times of the target steps in nanoseconds since the Unix epoch, dtype
        ``int64``, shape ``(pred_steps,)``.
    """

    init_states: torch.Tensor
    target_states: torch.Tensor
    forcing: torch.Tensor
    boundary_forcing: torch.Tensor
    target_times: torch.Tensor

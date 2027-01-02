"""Abstract base class for graph-based latent decoders."""

# Standard library
from typing import Any

# Third-party
import torch
from torch import nn

# First-party
from neural_lam import utils


class BaseGraphLatentDecoder(nn.Module):
    """
    Abstract decoder mapping a grid representation plus a latent sample on
    mesh to the next-state increment (and optionally std) on the grid.

    Subclasses implement :meth:`combine_with_latent`, which fuses the latent
    representation with the grid representation. The resulting features are
    mapped to either ``num_state_vars`` outputs (mean increment only) or
    ``2 * num_state_vars`` outputs (mean increment, std) depending on
    ``output_std``.
    """

    def __init__(
        self,
        hidden_dim: int,
        latent_dim: int,
        num_state_vars: int,
        hidden_layers: int = 1,
        output_std: bool = True,
    ) -> None:
        """
        Set up the latent embedder, grid-residual MLP and output param map.

        Parameters
        ----------
        hidden_dim : int
            Dimensionality of internal node and edge representations.
            Latent samples are embedded to this dimensionality before
            being fused with the grid representation.
        latent_dim : int
            Dimensionality of the latent variable at each mesh node, i.e.
            the feature dimension of the ``latent_samples`` given to
            ``forward``.
        num_state_vars : int
            Number of state variables predicted at each grid node, i.e.
            the feature dimension of the predicted mean (and std).
        hidden_layers : int
            Number of hidden layers in the internal MLPs (latent embedder,
            grid-residual MLP and output parameter map).
        output_std : bool
            If True, the decoder outputs both mean and std of the
            next-state distribution (the output parameter map produces
            ``2 * num_state_vars`` features per grid node); if False, only
            the mean.

        Raises
        ------
        ValueError
            If ``latent_dim`` is less than 1.
        """
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be at least 1, got {latent_dim}")

        self.grid_update_mlp = utils.make_mlp(
            [hidden_dim] * (hidden_layers + 2)
        )

        self.latent_embedder = utils.make_mlp(
            [latent_dim] + [hidden_dim] * (hidden_layers + 1)
        )

        self.output_std = output_std
        if self.output_std:
            output_dim = 2 * num_state_vars
        else:
            output_dim = num_state_vars

        self.param_map = utils.make_mlp(
            [hidden_dim] * (hidden_layers + 1) + [output_dim], layer_norm=False
        )

    def combine_with_latent(
        self,
        original_grid_rep: torch.Tensor,
        latent_rep: torch.Tensor,
        residual_grid_rep: torch.Tensor,
        graph_emb: dict[str, Any],
    ) -> torch.Tensor:
        """
        Fuse grid and latent representations and return a grid-shaped output.

        Parameters
        ----------
        original_grid_rep : torch.Tensor
            Shape ``(B, num_grid_nodes, hidden_dim)``. Embedded grid input
            features, used as the sender representation when encoding the
            grid onto the mesh.
        latent_rep : torch.Tensor
            Shape ``(B, num_mesh_nodes, hidden_dim)``. Latent sample embedded to
            the internal dimensionality ``hidden_dim``. Where this enters the
            message passing is up to the concrete decoder.
        residual_grid_rep : torch.Tensor
            Shape ``(B, num_grid_nodes, hidden_dim)``. Residually updated grid
            representation, used as the receiver representation when
            decoding the mesh back to the grid. This keeps a direct path
            from the grid input to the output.
        graph_emb : dict
            Embedded static graph node and edge features. The required
            entries depend on the concrete decoder, but include at least
            the ``g2m``, ``m2m`` and ``m2g`` edge embeddings.

        Returns
        -------
        torch.Tensor
            Shape ``(B, num_grid_nodes, hidden_dim)``. Combined grid
            representation, incorporating both the grid input and the
            latent sample.
        """
        raise NotImplementedError("combine_with_latent not implemented")

    def forward(
        self,
        grid_rep: torch.Tensor,
        latent_samples: torch.Tensor,
        graph_emb: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Predict the next-state increment (and optionally std).

        The latent samples are embedded to the internal dimensionality and
        fused with the grid representation by ``combine_with_latent``; the
        result is mapped to distribution parameters. The predicted mean is an
        increment relative to the current state, which the caller adds onto
        the current state (and clamps).

        Parameters
        ----------
        grid_rep : torch.Tensor
            Shape ``(B, num_grid_nodes, hidden_dim)``. Embedded grid input
            features (states, forcing and static features).
        latent_samples : torch.Tensor
            Shape ``(B, num_mesh_nodes, latent_dim)``. Sample of the
            latent variable on the mesh nodes, e.g. drawn from the prior
            or the variational distribution.
        graph_emb : dict
            Embedded static graph node and edge features, forwarded to
            ``combine_with_latent``; includes at least the ``g2m``,
            ``m2m`` and ``m2g`` edge embeddings.

        Returns
        -------
        mean_delta : torch.Tensor
            Shape ``(B, num_grid_nodes, num_state_vars)``. Predicted
            increment of the next state relative to the current state.
        pred_std : torch.Tensor or None
            Shape ``(B, num_grid_nodes, num_state_vars)`` when
            ``output_std`` is True, otherwise None. Predicted std of the
            next state, obtained from the output parameter map through a
            softplus with a positive floor to prevent numerical underflow.
        """
        latent_emb = self.latent_embedder(latent_samples)

        # Residually update the grid rep with a node-wise MLP. This gives a
        # direct path from grid input to output that bypasses the mesh, used
        # as the receiver (base) representation that mesh information is
        # added onto in the final mesh-to-grid step of combine_with_latent.
        residual_grid_rep = grid_rep + self.grid_update_mlp(grid_rep)

        combined_grid_rep = self.combine_with_latent(
            grid_rep, latent_emb, residual_grid_rep, graph_emb
        )

        state_params = self.param_map(combined_grid_rep)

        if self.output_std:
            # When outputting std the param map produces 2 * num_state_vars
            # features per grid node. Split these along the feature dim into
            # the first half (mean delta) and second half (unconstrained std
            # parameters), then map the latter through a softplus to get
            # positive std values.
            mean_delta, std_raw = state_params.chunk(2, dim=-1)
            pred_std = nn.functional.softplus(std_raw) + 1e-4
        else:
            mean_delta = state_params
            pred_std = None

        return mean_delta, pred_std

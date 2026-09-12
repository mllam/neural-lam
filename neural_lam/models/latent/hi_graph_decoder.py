"""Latent decoder for hierarchical graphs."""

# Standard library
from typing import Any

# Third-party
import torch
from torch import nn

# First-party
from neural_lam import utils
from neural_lam.gnn_layers import (
    InteractionNet,
    PropagationNet,
    get_gnn_class,
)

# Local
from .base_decoder import BaseGraphLatentDecoder


class HiGraphLatentDecoder(BaseGraphLatentDecoder):
    """
    Latent decoder for a hierarchical mesh. The grid representation is
    encoded into the bottom mesh level; the message-passing then propagates
    *up* through the hierarchy (mixing in the latent at the top level), then
    *down* through the hierarchy with residual connections back to the
    intra-level reps from the upward pass, and finally maps back to grid
    via an m2g GNN (type set by ``m2g_gnn_type``). The g2m GNN type is set
    by ``g2m_gnn_type``; mesh-up edges always use InteractionNets and
    mesh-down edges always use PropagationNets.
    """

    def __init__(
        self,
        g2m_edge_index: torch.Tensor,
        m2m_edge_index: utils.BufferList,
        m2g_edge_index: torch.Tensor,
        mesh_up_edge_index: utils.BufferList,
        mesh_down_edge_index: utils.BufferList,
        hidden_dim: int,
        latent_dim: int,
        num_state_vars: int,
        intra_level_layers: int,
        hidden_layers: int = 1,
        g2m_gnn_type: str = "InteractionNet",
        m2g_gnn_type: str = "InteractionNet",
        output_std: bool = True,
        num_grid_nodes: int | None = None,
        level_mesh_sizes: list[int] | None = None,
    ) -> None:
        """
        Set up the g2m, m2g, mesh-up/-down and intra-level GNNs.

        Parameters
        ----------
        g2m_edge_index : torch.Tensor
            Shape ``(2, num_edges_g2m)``. Edge index of grid-to-mesh edges.
        m2m_edge_index : BufferList
            Per-level edge indices of intra-level mesh edges, each of shape
            ``(2, num_edges_m2m[l])``.
        m2g_edge_index : torch.Tensor
            Shape ``(2, num_edges_m2g)``. Edge index of mesh-to-grid edges.
        mesh_up_edge_index : BufferList
            Per-level edge indices of upward inter-level mesh edges, each of
            shape ``(2, num_edges_mesh_up[l])``.
        mesh_down_edge_index : BufferList
            Per-level edge indices of downward inter-level mesh edges, each
            of shape ``(2, num_edges_mesh_down[l])``.
        hidden_dim : int
            Dimensionality of internal node and edge representations.
        latent_dim : int
            Dimensionality of the latent variable at each mesh node.
        num_state_vars : int
            Number of state variables predicted at each grid node.
        intra_level_layers : int
            Number of intra-level GNN layers at each mesh level; 0 disables
            intra-level processing.
        hidden_layers : int
            Number of hidden layers in internal MLPs.
        g2m_gnn_type : str
            GNN type for the grid-to-mesh step (key in
            ``gnn_layers.GNN_TYPES``).
        m2g_gnn_type : str
            GNN type for the mesh-to-grid step (key in
            ``gnn_layers.GNN_TYPES``). Inter-level edges are not
            configurable; mesh-up edges always use ``InteractionNet`` and
            mesh-down edges always use ``PropagationNet``.
        output_std : bool
            If True, the decoder outputs both mean and std of the next-state
            distribution; if False, only the mean.
        """
        super().__init__(
            hidden_dim, latent_dim, num_state_vars, hidden_layers, output_std
        )

        # Hierarchical decoder needs at least 2 mesh levels; with a single
        # level the up/down passes are empty and the latent would be
        # silently ignored. Use GraphLatentDecoder instead.
        if len(m2m_edge_index) < 2:
            raise ValueError(
                "HiGraphLatentDecoder requires at least 2 mesh levels "
                f"(got {len(m2m_edge_index)}). Use GraphLatentDecoder for "
                "flat graphs."
            )

        g2m_num_rec = (
            level_mesh_sizes[0] if level_mesh_sizes is not None else None
        )
        self.g2m_gnn = get_gnn_class(g2m_gnn_type)(
            g2m_edge_index,
            hidden_dim,
            hidden_layers=hidden_layers,
            update_edges=False,
            num_rec=g2m_num_rec,
        )
        self.m2g_gnn = get_gnn_class(m2g_gnn_type)(
            m2g_edge_index,
            hidden_dim,
            hidden_layers=hidden_layers,
            update_edges=False,
            num_rec=num_grid_nodes,
        )

        # Mesh-up edges must use InteractionNet: with a PropagationNet the
        # latent rep at the top level would be overwritten rather than
        # residually updated, leaving Z unused at initialization.
        up_rec_sizes = (
            level_mesh_sizes[1:]
            if level_mesh_sizes is not None
            else [None] * len(mesh_up_edge_index)
        )
        self.mesh_up_gnns = nn.ModuleList(
            [
                InteractionNet(
                    edge_index,
                    hidden_dim,
                    hidden_layers=hidden_layers,
                    update_edges=False,
                    num_rec=rec_size,
                )
                for edge_index, rec_size in zip(
                    mesh_up_edge_index, up_rec_sizes
                )
            ]
        )
        # Mesh-down edges must use PropagationNet: each downward step has to
        # push the latent information from the level above into the lower
        # level, so that Z reaches the grid output.
        down_rec_sizes = (
            level_mesh_sizes[:-1]
            if level_mesh_sizes is not None
            else [None] * len(mesh_down_edge_index)
        )
        self.mesh_down_gnns = nn.ModuleList(
            [
                PropagationNet(
                    edge_index,
                    hidden_dim,
                    hidden_layers=hidden_layers,
                    update_edges=False,
                    num_rec=rec_size,
                )
                for edge_index, rec_size in zip(
                    mesh_down_edge_index, down_rec_sizes
                )
            ]
        )

        # None if intra_level_layers == 0, in which case no intra-level
        # processing is done in combine_with_latent
        intra_up_rec_sizes = (
            level_mesh_sizes
            if level_mesh_sizes is not None
            else [None] * len(m2m_edge_index)
        )
        self.intra_up_gnns = (
            nn.ModuleList(
                [
                    utils.make_gnn_seq(
                        edge_index,
                        intra_level_layers,
                        hidden_layers,
                        hidden_dim,
                        num_rec=rec_size,
                    )
                    for edge_index, rec_size in zip(
                        m2m_edge_index, intra_up_rec_sizes
                    )
                ]
            )
            if intra_level_layers > 0
            else None
        )
        intra_down_rec_sizes = (
            level_mesh_sizes[:-1]
            if level_mesh_sizes is not None
            else [None] * (len(m2m_edge_index) - 1)
        )
        self.intra_down_gnns = (
            nn.ModuleList(
                [
                    utils.make_gnn_seq(
                        edge_index,
                        intra_level_layers,
                        hidden_layers,
                        hidden_dim,
                        num_rec=rec_size,
                    )
                    for edge_index, rec_size in zip(
                        list(m2m_edge_index)[:-1], intra_down_rec_sizes
                    )
                ]
            )
            if intra_level_layers > 0
            else None
        )

    def combine_with_latent(
        self,
        original_grid_rep: torch.Tensor,
        latent_rep: torch.Tensor,
        residual_grid_rep: torch.Tensor,
        graph_emb: dict[str, Any],
    ) -> torch.Tensor:
        """
        Hierarchical up-then-down fusion of grid and latent reps.

        Parameters
        ----------
        original_grid_rep : torch.Tensor
            Shape ``(B, num_grid_nodes, hidden_dim)``. Embedded grid input
            features, used as the sender representation in the
            grid-to-mesh step that initializes the bottom mesh level.
        latent_rep : torch.Tensor
            Shape ``(B, num_mesh_nodes[L], hidden_dim)``. Latent sample
            embedded to ``hidden_dim``, defined on the top mesh level
            ``L``. It is used as the receiver representation of the last
            upward step, fusing the latent in at the top of the hierarchy.
        residual_grid_rep : torch.Tensor
            Shape ``(B, num_grid_nodes, hidden_dim)``. Residually updated
            grid representation, used as the receiver representation in
            the mesh-to-grid step.
        graph_emb : dict
            Embedded static graph node and edge features, with at least
            the entries
            ``mesh``: list of ``(B, num_mesh_nodes[l], hidden_dim)``,
            ``g2m``: ``(B, num_edges_g2m, hidden_dim)``,
            ``m2m``: list of ``(B, num_edges_m2m[l], hidden_dim)``,
            ``mesh_up``: list of ``(B, num_edges_mesh_up[l], hidden_dim)``,
            ``mesh_down``: list of
            ``(B, num_edges_mesh_down[l], hidden_dim)`` and
            ``m2g``: ``(B, num_edges_m2g, hidden_dim)``, where ``l`` indexes the
            mesh levels from bottom (0) to top (``L``).

        Returns
        -------
        torch.Tensor
            Shape ``(B, num_grid_nodes, hidden_dim)``. Combined grid
            representation, incorporating both the grid input and the
            latent sample.
        """
        current_mesh_rep = self.g2m_gnn(
            original_grid_rep, graph_emb["mesh"][0], graph_emb["g2m"]
        )

        # Upward pass: intra-level processing, then up to the next level.
        # On the last upward step, the latent replaces the level-L mesh rep
        # so the latent is fused in at the top of the hierarchy.
        mesh_level_reps = []
        m2m_level_reps = []
        for level, (up_gnn, mesh_up_level_rep, mesh_level_rep) in enumerate(
            zip(
                self.mesh_up_gnns,
                graph_emb["mesh_up"],
                graph_emb["mesh"][1:-1] + [latent_rep],
            )
        ):
            new_mesh_rep = current_mesh_rep
            new_m2m_rep = None
            if self.intra_up_gnns is not None:
                new_mesh_rep, new_m2m_rep = self.intra_up_gnns[level](
                    new_mesh_rep, graph_emb["m2m"][level]
                )

            # Saved for residual connections in the downward pass
            mesh_level_reps.append(new_mesh_rep)
            m2m_level_reps.append(new_m2m_rep)

            current_mesh_rep = up_gnn(
                new_mesh_rep, mesh_level_rep, mesh_up_level_rep
            )

        # Top level processing
        if self.intra_up_gnns is not None:
            current_mesh_rep, _ = self.intra_up_gnns[-1](
                current_mesh_rep, graph_emb["m2m"][-1]
            )

        # Downward pass: down GNN, then intra-level processing. Residual
        # connections feed back the intra-level reps from the upward pass.
        for level in reversed(range(len(self.mesh_down_gnns))):
            current_mesh_rep = self.mesh_down_gnns[level](
                current_mesh_rep,
                mesh_level_reps[level],
                graph_emb["mesh_down"][level],
            )
            if self.intra_down_gnns is not None:
                current_mesh_rep, _ = self.intra_down_gnns[level](
                    current_mesh_rep, m2m_level_reps[level]
                )

        grid_rep = self.m2g_gnn(
            current_mesh_rep, residual_grid_rep, graph_emb["m2g"]
        )

        return grid_rep

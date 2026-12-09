"""Check GraphEFM's documented fixed standard-normal latent prior."""

# Standard library
from pathlib import Path

# Third-party
import pytest
import torch

# First-party
from neural_lam.create_graph import create_graph_from_datastore
from neural_lam.models.step_predictors.graph.graph_efm import (
    GraphEFM,
    GraphEFMMultiScale,
)
from tests.dummy_datastore import DummyDatastore


@pytest.fixture(params=["flat", "hierarchical"], scope="module")
def graph_case(request, tmp_path_factory):
    """Build a tiny supported graph of each GraphEFM architecture."""
    hierarchical = request.param == "hierarchical"
    n_grid = 900 if hierarchical else 100
    root = Path(tmp_path_factory.mktemp(f"fixed-prior-{request.param}"))
    datastore = DummyDatastore(n_grid_points=n_grid)
    datastore._root_path = root
    name = request.param
    create_graph_from_datastore(
        datastore,
        str(root / "graph" / name),
        hierarchical=hierarchical,
        n_max_levels=3 if hierarchical else 1,
    )
    return datastore, name, GraphEFM if hierarchical else GraphEFMMultiScale


def make_predictor(graph_case, prior_dist, learn_prior=False):
    """Construct the supported flat or hierarchical predictor."""
    datastore, name, predictor_class = graph_case
    layers = (
        dict(
            prior_intra_level_layers=1,
            encoder_intra_level_layers=1,
            decoder_intra_level_layers=1,
        )
        if predictor_class is GraphEFM
        else dict(
            prior_m2m_layers=1, encoder_m2m_layers=1, decoder_m2m_layers=1
        )
    )
    return predictor_class(
        datastore=datastore,
        graph_name=name,
        hidden_dim=4,
        hidden_layers=1,
        latent_dim=4,
        learn_prior=learn_prior,
        prior_dist=prior_dist,
        **layers,
    )


@pytest.mark.parametrize("prior_dist", ["isotropic", "diagonal"])
def test_fixed_prior_is_standard_normal(graph_case, prior_dist):
    """Fixed prior has unit scale at every latent node and component."""
    predictor = make_predictor(graph_case, prior_dist)
    grid = torch.zeros(2, predictor.num_grid_nodes, 4)
    prior = predictor.prior_model(grid)
    expected_shape = (2, predictor.latent_spatial_dim, 4)
    assert prior.batch_shape == expected_shape
    torch.testing.assert_close(prior.loc, torch.zeros(expected_shape))
    torch.testing.assert_close(prior.stddev, torch.ones(expected_shape))
    posterior = torch.distributions.Normal(
        torch.zeros(expected_shape), torch.ones(expected_shape)
    )
    kl = torch.distributions.kl_divergence(posterior, prior)
    torch.testing.assert_close(
        kl, torch.zeros(expected_shape), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("prior_dist", ["isotropic", "diagonal"])
def test_learned_prior_keeps_requested_distribution(graph_case, prior_dist):
    """Learned prior retains its distribution type and graph dimensions."""
    predictor = make_predictor(graph_case, prior_dist, learn_prior=True)
    assert predictor.prior_model.output_dist == prior_dist
    grid = torch.zeros(2, predictor.num_grid_nodes, 4)
    prior = predictor.prior_model(grid, graph_emb=predictor.embedd_graph(2))
    assert prior.batch_shape == (2, predictor.latent_spatial_dim, 4)
    assert torch.isfinite(prior.stddev).all()
    assert (prior.stddev > 0).all()


def test_fixed_prior_rejects_unknown_distribution(graph_case):
    """Unsupported prior distribution still raises during construction."""
    with pytest.raises(ValueError, match="Unknown encoder output distribution"):
        make_predictor(graph_case, "unsupported")

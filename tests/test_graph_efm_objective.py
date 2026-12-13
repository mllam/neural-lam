"""Exact objective regressions independent of graph construction and data."""

# Standard library
from unittest.mock import Mock

# Third-party
import pytest
import torch
from torch import nn
from torch.distributions import Normal

# First-party
from neural_lam import metrics
from neural_lam.models.forecasters.graph_efm import GraphEFMForecaster
from tests.dummy_datastore import DummyDatastore


class ObjectivePredictor(nn.Module):
    """Expose known Gaussian distributions for objective tests."""

    predicts_std = True

    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.25))
        self.log_std = nn.Parameter(torch.tensor(0.0))
        self.states = []
        self.prior_flags = []
        self.graphs = []
        self.embedding_calls = 0

    def embedd_graph(self, batch_size):
        self.embedding_calls += 1
        return {}

    def posterior_step(
        self, prev, prev_prev, forcing, target, graph, compute_prior=True
    ):
        self.states.append(prev.detach().clone())
        self.prior_flags.append(compute_prior)
        shape = (prev.shape[0], 2, 1)
        posterior = Normal(self.mean.expand(shape), torch.ones(shape))
        prior = (
            Normal(torch.zeros(shape), torch.ones(shape))
            if compute_prior
            else None
        )
        return (
            prior,
            posterior,
            self.mean.expand_as(prev),
            self.log_std.exp().expand_as(prev),
        )

    def forward(self, prev, prev_prev, forcing, graph_emb=None):
        self.graphs.append(graph_emb)
        return self.mean + torch.randn_like(prev), self.log_std.exp().expand_as(
            prev
        )


@pytest.fixture
def objective():
    datastore = DummyDatastore(n_grid_points=25)
    predictor = ObjectivePredictor()
    forecaster = GraphEFMForecaster(predictor, datastore, kl_beta=0.3)
    mask = forecaster.interior_mask[0, :, 0].bool()
    init = torch.zeros(2, 2, 25, 5)
    forcing = torch.zeros(2, 3, 25, 6)
    target = torch.ones(2, 3, 25, 5)
    return forecaster, predictor, mask, init, forcing, target


def test_gaussian_elbo_and_boundary_rollout(objective):
    forecaster, predictor, mask, init, forcing, target = objective
    loss, logs = forecaster.compute_training_loss(init, forcing, target, mask)
    expected_nll = -Normal(torch.tensor(0.25), torch.tensor(1.0)).log_prob(
        torch.tensor(1.0)
    )
    expected_nll = expected_nll * mask.sum() * 5 * 3
    expected_kl = torch.tensor(0.5 * 0.25**2 * 2 * 3)
    torch.testing.assert_close(loss, expected_nll + 0.3 * expected_kl)
    torch.testing.assert_close(logs["elbo_kl"], expected_kl)
    assert len(predictor.states) == 3
    torch.testing.assert_close(
        predictor.states[1][:, ~mask], target[:, 0, ~mask]
    )
    torch.testing.assert_close(
        predictor.states[1][:, mask], torch.full_like(target[:, 0, mask], 0.25)
    )
    loss.backward()
    assert predictor.mean.grad.abs() > 0
    assert predictor.log_std.grad > 0


@pytest.mark.parametrize("members", [2, 5])
def test_crps_matches_pairwise_fair_estimator(objective, members):
    forecaster, predictor, mask, init, forcing, target = objective
    forecaster.kl_beta = 0
    forecaster.crps_weight = 0.7
    forecaster.crps_members = members
    torch.manual_seed(7)
    ensemble = torch.randn(2, members, 3, 25, 5, requires_grad=True)
    forecaster.sample_ensemble = Mock(return_value=(ensemble, None))
    loss, logs = forecaster.compute_training_loss(init, forcing, target, mask)
    first = (ensemble - target.unsqueeze(1)).abs().mean(1)
    pairwise = (ensemble.unsqueeze(2) - ensemble.unsqueeze(1)).abs().sum((1, 2))
    expected = first - pairwise / (2 * members * (members - 1))
    expected = expected[:, :, mask].sum(-1).mean()
    torch.testing.assert_close(logs["crps"], expected)
    torch.testing.assert_close(loss, -logs["elbo_likelihood"] + 0.7 * expected)
    assert not any(predictor.prior_flags)
    forecaster.sample_ensemble.assert_called_once_with(
        init, forcing, target, members, graph_emb={}
    )
    loss.backward()
    assert ensemble.grad.abs().sum() > 0


def test_zero_crps_skips_prior_trajectories(objective):
    forecaster, predictor, mask, init, forcing, target = objective
    forecaster.kl_beta = 0
    forecaster.sample_ensemble = Mock(
        side_effect=AssertionError("unexpected sampling")
    )
    forecaster.compute_training_loss(init, forcing, target, mask)
    assert not any(predictor.prior_flags)
    forecaster.sample_ensemble.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kl_beta": -1},
        {"kl_beta": float("nan")},
        {"crps_weight": -1},
        {"crps_weight": float("inf")},
        {"crps_members": 1},
    ],
)
def test_invalid_objective_settings(kwargs):
    with pytest.raises(ValueError, match="must be"):
        GraphEFMForecaster(
            ObjectivePredictor(), DummyDatastore(n_grid_points=25), **kwargs
        )


def test_graph_efm_cli_options_preserve_zero_and_false():
    """Graph-EFM flags use run config defaults and accept explicit zeros."""
    # First-party
    from neural_lam.config import ModelConfig, TrainRunConfig
    from neural_lam.train_model import build_parser

    args = build_parser().parse_args(
        [
            "--config_path",
            "unused.yaml",
            "--kl_beta",
            "0",
            "--crps_weight",
            "0",
            "--no-learn_prior",
        ]
    )
    assert args.kl_beta == 0
    assert args.crps_weight == 0
    assert args.learn_prior is False
    assert args.prior_layers == ModelConfig().prior_layers
    assert args.crps_members == TrainRunConfig().crps_members


@pytest.mark.parametrize(
    "devices,num_nodes,distributed",
    [
        (1, 1, False),
        ([0], 1, False),
        (2, 1, True),
        ([0, 1], 1, True),
        (1, 2, True),
        ("auto", 1, True),
    ],
)
@pytest.mark.parametrize("kl_beta", [0, 1])
def test_graph_efm_training_strategy(
    objective, monkeypatch, devices, num_nodes, distributed, kl_beta
):
    """Unused-parameter detection is confined to distributed warm-up."""
    # First-party
    from neural_lam.utils import training_strategy

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    forecaster = objective[0]
    forecaster.kl_beta = kl_beta
    expected = (
        "ddp_find_unused_parameters_true"
        if distributed and kl_beta == 0
        else "auto"
    )
    assert (
        training_strategy(
            devices, num_nodes, find_unused_parameters=forecaster.kl_beta == 0
        )
        == expected
    )


def test_crps_reuses_graph_across_independent_prior_trajectories(objective):
    """Training embeds once for both variational and all prior rollouts."""
    forecaster, predictor, mask, init, forcing, target = objective
    forecaster.crps_weight = 1
    forecaster.crps_members = 3
    loss, _ = forecaster.compute_training_loss(init, forcing, target, mask)
    assert predictor.embedding_calls == 1
    assert len(predictor.graphs) == 3 * forcing.shape[1]
    assert all(graph is predictor.graphs[0] for graph in predictor.graphs)
    loss.backward()
    assert predictor.mean.grad.abs() > 0


def test_prior_ensemble_caches_embeddings_without_caching_samples(objective):
    """Evaluation also shares embeddings while drawing distinct members."""
    forecaster, predictor, mask, init, forcing, target = objective
    ensemble, _ = forecaster.sample_ensemble(init, forcing, target, 2)
    assert predictor.embedding_calls == 1
    assert not torch.equal(ensemble[:, 0, :, mask], ensemble[:, 1, :, mask])
    torch.testing.assert_close(ensemble[:, 0, :, ~mask], target[:, :, ~mask])


def _config_for_weights(weights):
    """Build a config with manual state weights in datastore order."""
    # First-party
    from neural_lam.config import (
        ManualStateFeatureWeighting,
        NeuralLAMConfig,
        TrainingConfig,
    )

    datastore = DummyDatastore(n_grid_points=25)
    names = datastore.get_vars_names(category="state")
    config = NeuralLAMConfig(
        datastores={},
        training=TrainingConfig(
            state_feature_weighting=ManualStateFeatureWeighting(
                weights=dict(zip(names, weights, strict=True))
            )
        ),
    )
    return datastore, config


def _weighted_objective(weights):
    """Build an objective with CRPS feature weights enabled."""
    datastore, config = _config_for_weights(weights)
    forecaster = GraphEFMForecaster(
        ObjectivePredictor(),
        datastore,
        config=config,
        kl_beta=0,
        crps_weight=0.7,
        crps_use_feature_weights=True,
    )
    mask = forecaster.interior_mask[0, :, 0].bool()
    init = torch.zeros(2, 2, 25, 5)
    forcing = torch.zeros(2, 3, 25, 6)
    target = torch.ones(2, 3, 25, 5)
    return forecaster, mask, init, forcing, target, torch.tensor(weights)


def test_crps_feature_weights_scale_per_variable_scores():
    """Weighted CRPS multiplies each variable before summing."""
    weights = [0.5, 1.0, 1.5, 2.0, 2.5]
    forecaster, mask, init, forcing, target, weight_tensor = (
        _weighted_objective(weights)
    )
    torch.manual_seed(7)
    ensemble = torch.randn(2, 3, 3, 25, 5)
    forecaster.sample_ensemble = Mock(return_value=(ensemble, None))

    _, logs = forecaster.compute_training_loss(init, forcing, target, mask)
    per_var = metrics.crps_ens_fair(
        ensemble,
        target,
        mask=mask,
        average_grid=True,
        sum_vars=False,
    )
    expected = (per_var * weight_tensor).sum(dim=-1).mean()
    torch.testing.assert_close(logs["crps"], expected)


def test_crps_default_still_sums_variable_scores(objective):
    """Without the flag, CRPS keeps the unweighted variable sum."""
    forecaster, predictor, mask, init, forcing, target = objective
    forecaster.kl_beta = 0
    forecaster.crps_weight = 0.7
    assert forecaster.crps_feature_weights is None
    torch.manual_seed(7)
    ensemble = torch.randn(2, 3, 3, 25, 5)
    forecaster.sample_ensemble = Mock(return_value=(ensemble, None))

    _, logs = forecaster.compute_training_loss(init, forcing, target, mask)
    expected = metrics.crps_ens_fair(
        ensemble,
        target,
        mask=mask,
        average_grid=True,
        sum_vars=True,
    ).mean()
    torch.testing.assert_close(logs["crps"], expected)


def test_uniform_crps_feature_weights_average_over_variables():
    """Uniform weights turn the variable sum into a variable mean."""
    # First-party
    from neural_lam.config import (
        NeuralLAMConfig,
        TrainingConfig,
        UniformFeatureWeighting,
    )

    datastore = DummyDatastore(n_grid_points=25)
    config = NeuralLAMConfig(
        datastores={},
        training=TrainingConfig(
            state_feature_weighting=UniformFeatureWeighting()
        ),
    )
    forecaster = GraphEFMForecaster(
        ObjectivePredictor(),
        datastore,
        config=config,
        kl_beta=0,
        crps_weight=0.7,
        crps_use_feature_weights=True,
    )
    mask = forecaster.interior_mask[0, :, 0].bool()
    init = torch.zeros(2, 2, 25, 5)
    forcing = torch.zeros(2, 3, 25, 6)
    target = torch.ones(2, 3, 25, 5)
    torch.manual_seed(7)
    ensemble = torch.randn(2, 3, 3, 25, 5)
    forecaster.sample_ensemble = Mock(return_value=(ensemble, None))

    _, logs = forecaster.compute_training_loss(init, forcing, target, mask)
    per_var = metrics.crps_ens_fair(
        ensemble,
        target,
        mask=mask,
        average_grid=True,
        sum_vars=False,
    )
    unweighted = metrics.crps_ens_fair(
        ensemble,
        target,
        mask=mask,
        average_grid=True,
        sum_vars=True,
    ).mean()
    torch.testing.assert_close(logs["crps"], per_var.mean(dim=-1).mean())
    torch.testing.assert_close(logs["crps"], unweighted / 5)


def test_crps_feature_weights_require_config():
    """Enabling weighted CRPS without a config fails clearly."""
    with pytest.raises(ValueError, match="require a config"):
        GraphEFMForecaster(
            ObjectivePredictor(),
            DummyDatastore(n_grid_points=25),
            crps_use_feature_weights=True,
        )


@pytest.mark.parametrize(
    "weights",
    [
        [1.0, 1.0, 1.0, 1.0, float("nan")],
        [1.0, 1.0, 1.0, 1.0, -1.0],
    ],
)
def test_invalid_crps_feature_weights(weights):
    """Non-finite or negative weights are rejected."""
    datastore, config = _config_for_weights(weights)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        GraphEFMForecaster(
            ObjectivePredictor(),
            datastore,
            config=config,
            crps_use_feature_weights=True,
        )


def test_crps_feature_weights_cli_default_and_enabled():
    """The CLI flag defaults off and can be enabled explicitly."""
    # First-party
    from neural_lam.config import TrainRunConfig
    from neural_lam.train_model import build_parser

    parser = build_parser()
    default_args = parser.parse_args(["--config_path", "unused.yaml"])
    assert default_args.crps_use_feature_weights is False
    enabled_args = parser.parse_args(
        ["--config_path", "unused.yaml", "--crps_use_feature_weights"]
    )
    assert enabled_args.crps_use_feature_weights is True
    assert TrainRunConfig().crps_use_feature_weights is False


def test_build_forecaster_propagates_crps_feature_weights():
    """The run config setting reaches the Graph-EFM forecaster."""
    # Standard library
    from argparse import Namespace

    # First-party
    from neural_lam.config import (
        NeuralLAMConfig,
        TrainingConfig,
        UniformFeatureWeighting,
    )
    from neural_lam.models.step_predictors.graph.graph_efm import GraphEFM
    from neural_lam.train_model import build_forecaster

    datastore = DummyDatastore(n_grid_points=25)
    config = NeuralLAMConfig(
        datastores={},
        training=TrainingConfig(
            state_feature_weighting=UniformFeatureWeighting()
        ),
    )
    args = Namespace(
        crps_use_feature_weights=True,
        kl_beta=0.0,
        crps_weight=0.7,
        crps_members=2,
        eval_ensemble_size=3,
        gradient_checkpointing=False,
    )
    forecaster, _, module_kwargs = build_forecaster(
        args,
        config,
        datastore,
        Mock(spec=GraphEFM),
    )
    torch.testing.assert_close(
        forecaster.crps_feature_weights,
        torch.full((5,), 0.2),
    )
    assert module_kwargs == {"eval_ensemble_size": 3}

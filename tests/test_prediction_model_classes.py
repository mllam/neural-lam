# Standard library
import typing
from argparse import Namespace
from typing import TYPE_CHECKING

# Third-party
import pytest
import pytorch_lightning as pl
import torch
import xarray as xr

# First-party
from neural_lam import config as nlconfig
from neural_lam.datastore.base import BaseDatastore
from neural_lam.models import (
    BaseDeterministicForecaster,
    BaseProbabilisticARForecaster,
    BaseProbabilisticForecaster,
    DeterministicARForecaster,
    DeterministicForecastingModule,
    StepPredictor,
    unroll_forecast,
)
from tests.conftest import init_datastore_example
from tests.dummy_datastore import DummyDatastore

if TYPE_CHECKING:
    # First-party
    from neural_lam.datastore.base import BaseDatastore


class NoStaticDummyDatastore(DummyDatastore):
    """DummyDatastore variant that returns None for static features."""

    def get_dataarray(self, category, split, standardize=False):
        if category == "static":
            return None
        return super().get_dataarray(category, split, standardize=standardize)


class MockStepPredictor(StepPredictor):
    def __init__(self, datastore, **kwargs):
        super().__init__(datastore, **kwargs)

    def forward(self, prev_state, prev_prev_state, forcing):
        # Return zeros for state
        # The true state will be mixed in at boundaries
        pred_state = torch.zeros_like(prev_state)
        pred_std = torch.zeros_like(prev_state) if self.output_std else None
        return pred_state, pred_std


@pytest.mark.requires_real_data
def test_ar_forecaster_unroll():
    datastore = init_datastore_example("mdp")
    predictor = MockStepPredictor(
        datastore=datastore,
        output_std=False,
    )

    forecaster = DeterministicARForecaster(predictor, datastore)

    # Override masks to test boundary masking behaviour
    forecaster.interior_mask = torch.zeros_like(forecaster.interior_mask)
    forecaster.interior_mask[0, 0] = 1  # One node is interior
    forecaster.boundary_mask = 1 - forecaster.interior_mask

    B, num_grid_nodes = 2, predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    num_past_forcing_steps = 1
    num_future_forcing_steps = 1
    d_forcing = datastore.get_num_data_vars(category="forcing") * (
        num_past_forcing_steps + num_future_forcing_steps + 1
    )
    pred_steps = 3
    init_states = torch.ones(B, 2, num_grid_nodes, d_state)
    forcing_features = torch.ones(B, pred_steps, num_grid_nodes, d_forcing)
    true_states = torch.ones(B, pred_steps, num_grid_nodes, d_state) * 5.0

    prediction, pred_std = forecaster(
        init_states, forcing_features, true_states
    )

    assert prediction.shape == (B, pred_steps, num_grid_nodes, d_state)

    # Boundary (where interior_mask == 0) should equal true_state (5.0)
    # Interior (where interior_mask == 1) should equal predictor output (0.0)
    assert torch.all(prediction[:, :, 0, :] == 0.0)
    assert torch.all(prediction[:, :, 1:, :] == 5.0)


@pytest.mark.requires_real_data
def test_ar_forecaster_compute_loss_from_forecast():
    datastore = init_datastore_example("mdp")
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        }
    )
    predictor = MockStepPredictor(datastore=datastore, output_std=False)
    forecaster = DeterministicARForecaster(
        predictor, datastore, config=config, loss="mse"
    )

    B, num_grid_nodes = 2, predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    prediction = torch.zeros(B, num_grid_nodes, d_state)
    target = torch.ones(B, num_grid_nodes, d_state)
    mask = torch.ones(num_grid_nodes, dtype=torch.bool)

    # pred_std=None falls back to forecaster.per_var_std and applies the
    # forecaster's own configured scoring rule (self.loss)
    scored = forecaster.compute_loss_from_forecast(
        prediction, target, None, mask=mask
    )
    expected = forecaster.loss(
        prediction, target, forecaster.per_var_std, mask=mask
    )
    assert torch.equal(scored, expected)

    # An explicit pred_std is used as-is, not overridden by per_var_std
    explicit_std = torch.full((d_state,), 2.0)
    scored_explicit = forecaster.compute_loss_from_forecast(
        prediction, target, explicit_std, mask=mask
    )
    expected_explicit = forecaster.loss(
        prediction, target, explicit_std, mask=mask
    )
    assert torch.equal(scored_explicit, expected_explicit)


@pytest.mark.requires_real_data
def test_ar_forecaster_without_config_raises_on_use_not_construction():
    """A predictor that doesn't output std plus no config is a valid,
    unambiguous state at construction time (the forecaster may only ever
    be used for inference), so DeterministicARForecaster must not raise
    there. It should only raise once scoring is actually attempted and has
    no std to use, and the error should come from the forecaster itself,
    not a wrapping module."""
    datastore = init_datastore_example("mdp")
    predictor = MockStepPredictor(datastore=datastore, output_std=False)

    # Construction succeeds even though predicts_std=False and config=None
    forecaster = DeterministicARForecaster(predictor, datastore)
    assert forecaster.per_var_std is None

    B, num_grid_nodes = 2, predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    prediction = torch.zeros(B, num_grid_nodes, d_state)
    target = torch.ones(B, num_grid_nodes, d_state)

    with pytest.raises(ValueError, match="per_var_std fallback"):
        forecaster.compute_loss_from_forecast(prediction, target, None)

    num_past_forcing_steps = 1
    num_future_forcing_steps = 1
    d_forcing = datastore.get_num_data_vars(category="forcing") * (
        num_past_forcing_steps + num_future_forcing_steps + 1
    )
    pred_steps = 3
    init_states = torch.ones(B, 2, num_grid_nodes, d_state)
    forcing_features = torch.ones(B, pred_steps, num_grid_nodes, d_forcing)
    true_states = torch.ones(B, pred_steps, num_grid_nodes, d_state)

    with pytest.raises(ValueError, match="per_var_std fallback"):
        forecaster.compute_training_loss(
            init_states,
            forcing_features,
            true_states,
            interior_mask_bool=torch.ones(num_grid_nodes, dtype=torch.bool),
        )


@pytest.mark.requires_real_data
def test_ar_forecaster_without_config_scores_with_unweighted_loss():
    """The std fallback is only needed by scoring rules that use a std, so
    an unweighted loss must score without a config, rather than demanding a
    per_var_std it would immediately ignore."""
    datastore = init_datastore_example("mdp")
    predictor = MockStepPredictor(datastore=datastore, output_std=False)

    forecaster = DeterministicARForecaster(predictor, datastore, loss="mse")
    assert forecaster.per_var_std is None

    B, num_grid_nodes = 2, predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    prediction = torch.zeros(B, num_grid_nodes, d_state)
    target = torch.ones(B, num_grid_nodes, d_state)

    scored = forecaster.compute_loss_from_forecast(prediction, target, None)
    torch.testing.assert_close(scored, torch.full((B,), float(d_state)))


def test_forecaster_hierarchy_is_a_tree():
    """The two forecaster families share auto-regressive unrolling through
    ``unroll_forecast`` rather than through a common ancestor, so every
    forecaster has a single base and no diamond can arise. ``BaseForecaster``
    itself is the exception, combining nn.Module with ABC."""
    for forecaster_class in (
        BaseDeterministicForecaster,
        DeterministicARForecaster,
        BaseProbabilisticForecaster,
        BaseProbabilisticARForecaster,
    ):
        assert len(forecaster_class.__bases__) == 1, forecaster_class


@pytest.mark.requires_real_data
def test_unroll_forecast_reproduces_deterministic_forward():
    """The unrolling both families call is a plain function, so calling it
    directly gives exactly what DeterministicARForecaster.forward does."""
    datastore = init_datastore_example("mdp")
    predictor = MockStepPredictor(datastore=datastore, output_std=False)
    forecaster = DeterministicARForecaster(predictor, datastore)

    B, num_grid_nodes = 2, predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    d_forcing = datastore.get_num_data_vars(category="forcing") * 3
    pred_steps = 3
    init_states = torch.ones(B, 2, num_grid_nodes, d_state)
    forcing_features = torch.ones(B, pred_steps, num_grid_nodes, d_forcing)
    boundary_states = torch.ones(B, pred_steps, num_grid_nodes, d_state) * 5.0

    prediction, pred_std = forecaster(
        init_states, forcing_features, boundary_states
    )
    direct_prediction, direct_std = unroll_forecast(
        predictor,
        init_states,
        forcing_features,
        boundary_states,
        forecaster.boundary_mask,
        forecaster.interior_mask,
    )

    assert torch.equal(prediction, direct_prediction)
    assert pred_std is None
    assert direct_std is None


@pytest.mark.requires_real_data
def test_forecasting_module_checkpoint(tmp_path):
    datastore = init_datastore_example("mdp")

    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        }
    )

    # Build predictor and forecaster externally, then inject into
    # DeterministicForecastingModule
    # First-party
    from neural_lam.models import MODELS

    predictor_class = MODELS["graph_lam"]
    predictor = predictor_class(
        datastore=datastore,
        graph_name="1level",
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr="sum",
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
        output_std=False,
    )
    forecaster = DeterministicARForecaster(
        predictor, datastore, config=config, loss="mse"
    )

    model = DeterministicForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        lr=1e-3,
        restore_opt=False,
        n_example_pred=1,
        val_steps_to_log=[1],
        metrics_watch=[],
    )

    ckpt_path = tmp_path / "test.ckpt"
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
    )
    trainer.strategy.connect(model)
    trainer.save_checkpoint(ckpt_path)

    # Build a fresh forecaster structure for loading weights into
    load_predictor = predictor_class(
        datastore=datastore,
        graph_name="1level",
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr="sum",
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
        output_std=False,
    )
    load_forecaster = DeterministicARForecaster(
        load_predictor, datastore, config=config, loss="mse"
    )

    # Load from checkpoint
    loaded_model = DeterministicForecastingModule.load_from_checkpoint(
        ckpt_path,
        datastore=datastore,
        forecaster=load_forecaster,
        weights_only=False,
    )

    # Validate the correct internal hierarchy has been constructed
    assert loaded_model.forecaster.predictor.__class__.__name__ == "GraphLAM"

    # Verify that outputs match (checkpoint successfully restored weights)
    B, num_grid_nodes = 2, model.forecaster.predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    num_past_forcing_steps = 1
    num_future_forcing_steps = 1
    d_forcing = datastore.get_num_data_vars(category="forcing") * (
        num_past_forcing_steps + num_future_forcing_steps + 1
    )
    init_states = torch.ones(B, 2, num_grid_nodes, d_state)
    forcing_features = torch.ones(B, 1, num_grid_nodes, d_forcing)
    boundary_states = torch.ones(B, 1, num_grid_nodes, d_state) * 5.0

    with torch.no_grad():
        out_before = model.forecaster(
            init_states, forcing_features, boundary_states
        )
        out_after = loaded_model.forecaster(
            init_states, forcing_features, boundary_states
        )

    assert torch.allclose(out_before[0], out_after[0])


@pytest.mark.requires_real_data
def test_forecasting_module_old_checkpoint(tmp_path):
    datastore = init_datastore_example("mdp")

    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        }
    )

    # First-party
    from neural_lam.models import MODELS

    predictor_class = MODELS["graph_lam"]
    predictor = predictor_class(
        datastore=datastore,
        graph_name="1level",
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr="sum",
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
        output_std=False,
    )
    # Use distinctive non-default values so we can detect silent fallback
    # to DeterministicForecastingModule's defaults during load.
    saved_loss = "mse"
    saved_lr = 0.123
    saved_create_gif = True
    saved_val_steps = [2]
    saved_n_example_pred = 7

    forecaster = DeterministicARForecaster(
        predictor, datastore, config=config, loss=saved_loss
    )

    model = DeterministicForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        lr=saved_lr,
        restore_opt=False,
        n_example_pred=saved_n_example_pred,
        create_gif=saved_create_gif,
        val_steps_to_log=saved_val_steps,
        metrics_watch=[],
    )

    ckpt_path = tmp_path / "test_old.ckpt"
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
    )
    trainer.strategy.connect(model)
    trainer.save_checkpoint(ckpt_path)

    # Manually hack the checkpoint to emulate a pre-refactor checkpoint:
    # both the state_dict (flat keys) AND the hyper_parameters (nested
    # under an argparse Namespace called 'args' as old ARModel saved them).
    ckpt = torch.load(ckpt_path, weights_only=False)
    old_state_dict = {}
    for k, v in ckpt["state_dict"].items():
        if k.startswith("forecaster.predictor."):
            # Revert structural rename to emulate old flat keys
            new_k = k.replace("forecaster.predictor.", "")
            if "encoding_grid_mlp" in new_k:
                new_k = new_k.replace("encoding_grid_mlp", "g2m_gnn.grid_mlp")
            old_state_dict[new_k] = v
        else:
            old_state_dict[k] = v
    ckpt["state_dict"] = old_state_dict

    ckpt["hyper_parameters"] = {
        "args": Namespace(
            loss=saved_loss,
            lr=saved_lr,
            restore_opt=False,
            n_example_pred=saved_n_example_pred,
            create_gif=saved_create_gif,
            val_steps_to_log=saved_val_steps,
            metrics_watch=[],
            var_leads_metrics_watch={},
        ),
        "config": ckpt["hyper_parameters"]["config"],
    }
    torch.save(ckpt, ckpt_path)

    # Build a fresh forecaster structure for loading weights into
    load_predictor = predictor_class(
        datastore=datastore,
        graph_name="1level",
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr="sum",
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
        output_std=False,
    )
    load_forecaster = DeterministicARForecaster(
        load_predictor, datastore, config=config, loss=saved_loss
    )

    # Load from hacked old checkpoint
    loaded_model = DeterministicForecastingModule.load_from_checkpoint(
        ckpt_path,
        datastore=datastore,
        forecaster=load_forecaster,
        weights_only=False,
    )

    # Validate the correct internal hierarchy has been constructed
    assert loaded_model.forecaster.predictor.__class__.__name__ == "GraphLAM"

    # Hyperparameters nested in the legacy 'args' namespace must round-trip
    # rather than silently falling back to DeterministicForecastingModule
    # defaults.
    assert loaded_model.hparams.lr == saved_lr
    assert loaded_model.hparams.val_steps_to_log == saved_val_steps
    assert loaded_model.create_gif is saved_create_gif
    assert loaded_model.n_example_pred == saved_n_example_pred

    # Verify that outputs match (checkpoint successfully restored weights)
    B, num_grid_nodes = 2, model.forecaster.predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    num_past_forcing_steps = 1
    num_future_forcing_steps = 1
    d_forcing = datastore.get_num_data_vars(category="forcing") * (
        num_past_forcing_steps + num_future_forcing_steps + 1
    )
    init_states = torch.ones(B, 2, num_grid_nodes, d_state)
    forcing_features = torch.ones(B, 1, num_grid_nodes, d_forcing)
    boundary_states = torch.ones(B, 1, num_grid_nodes, d_state) * 5.0

    with torch.no_grad():
        out_before = model.forecaster(
            init_states, forcing_features, boundary_states
        )
        out_after = loaded_model.forecaster(
            init_states, forcing_features, boundary_states
        )

    assert torch.allclose(out_before[0], out_after[0])


@pytest.mark.requires_real_data
def test_graph_lam_no_static_features():
    """GraphLAM (real GNN) should run a forward pass when the datastore has
    no static features - verifying that the empty static tensor flows through
    the graph encoder/processor/decoder without error."""
    base_datastore = init_datastore_example("mdp")

    class NoStaticWrapper:
        """Delegate everything to the real datastore, but return None for
        static so StepPredictor creates an empty (N, 0) static buffer."""

        def __init__(self, ds):
            self._ds = ds

        def __getattr__(self, name):
            return getattr(self._ds, name)

        def get_dataarray(self, category, split=None, standardize=False):
            if category == "static":
                return None
            return self._ds.get_dataarray(
                category, split, standardize=standardize
            )

    datastore = NoStaticWrapper(base_datastore)

    # First-party
    from neural_lam.models import MODELS

    predictor = MODELS["graph_lam"](
        datastore=datastore,
        graph_name="1level",
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr="sum",
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
        output_std=False,
    )

    assert predictor.grid_static_features.shape[1] == 0

    forecaster = DeterministicARForecaster(
        predictor, typing.cast("BaseDatastore", datastore)
    )
    B = 2
    num_grid_nodes = predictor.num_grid_nodes
    d_state = base_datastore.get_num_data_vars(category="state")
    d_forcing = base_datastore.get_num_data_vars(category="forcing") * 3
    init_states = torch.zeros(B, 2, num_grid_nodes, d_state)
    forcing_features = torch.zeros(B, 1, num_grid_nodes, d_forcing)
    boundary_states = torch.zeros(B, 1, num_grid_nodes, d_state)

    with torch.no_grad():
        prediction, pred_std = forecaster(
            init_states, forcing_features, boundary_states
        )

    assert prediction.shape == (B, 1, num_grid_nodes, d_state)
    assert pred_std is None


def test_step_predictor_no_static_features():
    """Model should run correctly when the datastore has no static features,
    using an empty (N, 0) tensor in place of static features."""
    datastore = NoStaticDummyDatastore()

    predictor = MockStepPredictor(
        datastore=datastore,
        output_std=False,
    )

    # Static features buffer should exist but be empty (zero width)
    assert predictor.grid_static_features.shape == (
        datastore.num_grid_points,
        0,
    )

    # Verify a forward pass works end-to-end via DeterministicARForecaster
    forecaster = DeterministicARForecaster(predictor, datastore)
    B, num_grid_nodes = 2, predictor.num_grid_nodes
    d_state = datastore.get_num_data_vars(category="state")
    d_forcing = datastore.get_num_data_vars(category="forcing")
    init_states = torch.zeros(B, 2, num_grid_nodes, d_state)
    forcing_features = torch.zeros(B, 1, num_grid_nodes, d_forcing)
    boundary_states = torch.zeros(B, 1, num_grid_nodes, d_state)

    prediction, pred_std = forecaster(
        init_states, forcing_features, boundary_states
    )
    assert prediction.shape == (B, 1, num_grid_nodes, d_state)
    assert pred_std is None


@pytest.mark.parametrize("lower,upper", [(5.0, 1.0), (1.0, 1.0)])
def test_step_predictor_invalid_clamping_limits(lower, upper):
    """Lower clamping limit must be smaller than upper, else ValueError.

    Checked with a raise rather than an ``assert``, which ``python -O`` strips.
    """
    datastore = DummyDatastore()
    feature = datastore.get_vars_names(category="state")[0]
    predictor = MockStepPredictor(
        datastore=datastore,
        output_clamping_lower={feature: lower},
        output_clamping_upper={feature: upper},
    )

    with pytest.raises(ValueError, match="must be smaller than upper"):
        predictor.prepare_clamping_params(datastore)


@pytest.mark.parametrize(
    "layout", ["per-feature", "grid-first", "feature-first"]
)
@pytest.mark.parametrize("mode", ["lower", "upper", "two-sided", "none"])
@pytest.mark.parametrize(
    "num_grid_nodes,num_state_vars,clamped_idx",
    [(4, 3, [0, 2]), (4, 4, [0, 2]), (4, 1, [0]), (1, 3, [0, 2])],
    ids=["rectangular", "square", "one-feature", "one-grid-point"],
)
def test_step_predictor_clamps_with_state_statistics(
    monkeypatch, layout, mode, num_grid_nodes, num_state_vars, clamped_idx
):
    """Normalize each physical bound with the statistics for its grid cell."""
    datastore = NoStaticDummyDatastore(n_grid_points=num_grid_nodes)
    datastore.ds = datastore.ds.isel(state_feature=slice(num_state_vars))
    feature_names = datastore.get_vars_names("state")
    feature = torch.arange(num_state_vars, dtype=torch.float32)
    grid = torch.arange(num_grid_nodes, dtype=torch.float32).unsqueeze(-1)
    mean = 2 * feature + 3
    std = feature + 1
    dims = ("state_feature",)
    if layout != "per-feature":
        mean = mean + 3 * grid
        std = std + 2 * grid
        dims = ("grid_index", "state_feature")
    stats = xr.Dataset(
        {
            "state_mean": (dims, mean.numpy()),
            "state_std": (dims, std.numpy()),
        },
        coords={"state_feature": feature_names},
    )
    if layout == "feature-first":
        stats = stats.transpose("state_feature", "grid_index")
    monkeypatch.setattr(
        datastore, "get_standardization_dataarray", lambda category: stats
    )

    physical_midpoint = 40 + 10 * feature
    physical_lower = physical_midpoint - 5
    physical_upper = physical_midpoint + 5
    has_lower = mode in ("lower", "two-sided")
    has_upper = mode in ("upper", "two-sided")
    # Reverse config order to check that bound columns follow state order.
    configured_lower = (
        {
            feature_names[i]: physical_lower[i].item()
            for i in reversed(clamped_idx)
        }
        if has_lower
        else {}
    )
    configured_upper = (
        {
            feature_names[i]: physical_upper[i].item()
            for i in reversed(clamped_idx)
        }
        if has_upper
        else {}
    )
    predictor = MockStepPredictor(
        datastore,
        output_clamping_lower=configured_lower,
        output_clamping_upper=configured_upper,
    )
    predictor.prepare_clamping_params(datastore)

    torch.testing.assert_close(predictor.state_mean, mean)
    torch.testing.assert_close(predictor.state_std, std)
    for actual, physical, active in (
        (predictor.sigmoid_lower_lims, physical_lower, mode == "two-sided"),
        (predictor.sigmoid_upper_lims, physical_upper, mode == "two-sided"),
        (predictor.softplus_lower_lims, physical_lower, mode == "lower"),
        (predictor.softplus_upper_lims, physical_upper, mode == "upper"),
    ):
        expected = ((physical - mean) / std)[..., clamped_idx]
        torch.testing.assert_close(
            actual, expected if active else torch.empty(0)
        )

    prev_state = ((physical_midpoint - mean) / std).expand(
        2, num_grid_nodes, num_state_vars
    )
    torch.testing.assert_close(
        predictor.get_clamped_new_state(
            torch.zeros_like(prev_state), prev_state
        ),
        prev_state,
    )
    delta = torch.stack(
        (
            torch.full_like(prev_state[0], -100),
            torch.full_like(prev_state[1], 100),
        )
    )
    updated = predictor.get_clamped_new_state(delta, prev_state)
    physical = updated * std + mean
    if has_lower:
        torch.testing.assert_close(
            physical[0, :, clamped_idx],
            physical_lower[clamped_idx].expand(num_grid_nodes, -1),
        )
    if has_upper:
        torch.testing.assert_close(
            physical[1, :, clamped_idx],
            physical_upper[clamped_idx].expand(num_grid_nodes, -1),
        )
    unclamped_idx = (
        sorted(set(range(num_state_vars)) - set(clamped_idx))
        if mode != "none"
        else list(range(num_state_vars))
    )
    torch.testing.assert_close(
        updated[..., unclamped_idx], (prev_state + delta)[..., unclamped_idx]
    )


@pytest.mark.parametrize("layout", ["grid-first", "feature-first"])
def test_step_predictor_clamps_zero_variance_grid_cells(monkeypatch, layout):
    """Use the batch normalization scale for zero and sub-epsilon std."""
    datastore = NoStaticDummyDatastore(n_grid_points=4)
    datastore.ds = datastore.ds.isel(state_feature=slice(3))
    lower, upper, both = datastore.get_vars_names("state")
    eps = torch.finfo(torch.float32).eps
    mean = torch.tensor([[0.0, 2.0, 1.0]]).expand(4, -1)
    std = torch.tensor(
        [[0.0, 2.0, 1.0], [0.5, 0.0, 2.0], [2.0, 1.0, 0.0], [eps / 2] * 3]
    )
    expected_std = torch.tensor(
        [[eps, 2.0, 1.0], [0.5, eps, 2.0], [2.0, 1.0, eps], [eps] * 3]
    )
    dims = ("grid_index", "state_feature")
    stats = xr.Dataset(
        {"state_mean": (dims, mean.numpy()), "state_std": (dims, std.numpy())},
        coords={"state_feature": [lower, upper, both]},
    )
    if layout == "feature-first":
        stats = stats.transpose("state_feature", "grid_index")
    monkeypatch.setattr(
        datastore, "get_standardization_dataarray", lambda category: stats
    )
    predictor = MockStepPredictor(
        datastore,
        output_clamping_lower={lower: 0.0, both: 0.0},
        output_clamping_upper={upper: 2.0, both: 2.0},
    )
    predictor.prepare_clamping_params(datastore)

    for actual, expected in (
        (predictor.softplus_lower_lims, torch.zeros(4, 1)),
        (predictor.softplus_upper_lims, torch.zeros(4, 1)),
        (predictor.sigmoid_lower_lims, -1 / expected_std[:, 2:]),
        (predictor.sigmoid_upper_lims, 1 / expected_std[:, 2:]),
    ):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected)

    prev_state = torch.tensor([1.0, -1.0, 0.0]).expand(2, 4, -1)
    delta = torch.tensor([-100.0, 100.0]).view(2, 1, 1).expand_as(prev_state)
    prediction = predictor.get_clamped_new_state(delta, prev_state)
    assert torch.isfinite(prediction).all()
    physical = prediction * expected_std + mean
    torch.testing.assert_close(physical[0, :, [0, 2]], torch.zeros(4, 2))
    torch.testing.assert_close(physical[1, :, [1, 2]], torch.full((4, 2), 2.0))


def test_step_predictor_loads_legacy_per_feature_clamping_buffers():
    """Strictly load clamping buffers from a legacy per-feature checkpoint."""
    datastore = NoStaticDummyDatastore(n_grid_points=4)
    first, second, third = datastore.get_vars_names("state")[:3]
    predictor = MockStepPredictor(
        datastore,
        output_clamping_lower={first: 4.0, second: -3.0},
        output_clamping_upper={first: 8.0, third: 5.0},
    )
    predictor.prepare_clamping_params(datastore)
    legacy_state_dict = {
        "sigmoid_lower_lims": torch.tensor([3.0]),
        "sigmoid_upper_lims": torch.tensor([7.0]),
        "softplus_lower_lims": torch.tensor([-4.0]),
        "softplus_upper_lims": torch.tensor([4.0]),
        "clamp_lower_upper_idx": torch.tensor([0]),
        "clamp_lower_idx": torch.tensor([1]),
        "clamp_upper_idx": torch.tensor([2]),
    }
    torch.testing.assert_close(predictor.state_dict(), legacy_state_dict)
    predictor.load_state_dict(legacy_state_dict, strict=True)


def _single_feature_clamping_predictor(
    monkeypatch, layout="grid-first", mode="two-sided"
):
    """Build a single-feature predictor with distinct bounds across the grid."""
    datastore = NoStaticDummyDatastore(n_grid_points=4)
    datastore.ds = datastore.ds.isel(state_feature=slice(1))
    (feature,) = datastore.get_vars_names("state")
    dims = ("grid_index", "state_feature")
    stats = xr.Dataset(
        {
            "state_mean": (dims, [[1.0], [2.0], [4.0], [8.0]]),
            "state_std": (dims, [[1.0], [2.0], [2.0], [4.0]]),
        },
        coords={"state_feature": [feature]},
    )
    if layout == "feature-first":
        stats = stats.transpose("state_feature", "grid_index")
    monkeypatch.setattr(
        datastore, "get_standardization_dataarray", lambda category: stats
    )
    predictor = MockStepPredictor(
        datastore,
        output_clamping_lower={feature: 0.0} if mode != "upper" else {},
        output_clamping_upper={feature: 10.0} if mode != "lower" else {},
    )
    predictor.prepare_clamping_params(datastore)
    return predictor


@pytest.mark.parametrize("layout", ["grid-first", "feature-first"])
@pytest.mark.parametrize("mode", ["lower", "upper", "two-sided"])
def test_step_predictor_loads_legacy_and_modern_per_grid_bounds(
    monkeypatch, layout, mode
):
    """Keep recomputed bounds for legacy loads and restore modern bounds."""
    predictor = _single_feature_clamping_predictor(monkeypatch, layout, mode)
    model = torch.nn.ModuleDict({"predictor": predictor})
    lower = torch.tensor([[-1.0], [-1.0], [-2.0], [-2.0]])
    upper = torch.tensor([[9.0], [4.0], [3.0], [0.5]])
    expected_bounds = {
        "lower": {"predictor.softplus_lower_lims": lower},
        "upper": {"predictor.softplus_upper_lims": upper},
        "two-sided": {
            "predictor.sigmoid_lower_lims": lower,
            "predictor.sigmoid_upper_lims": upper,
        },
    }[mode]
    legacy = model.state_dict()
    for key, bound in expected_bounds.items():
        # Old grid-first indexing saved one bound based on the first cell.
        legacy[key] = bound[0].clone()

    model.load_state_dict(legacy, strict=True)
    for key, bound in expected_bounds.items():
        torch.testing.assert_close(model.state_dict()[key], bound)
        torch.testing.assert_close(legacy[key], bound[0])

    modern = model.state_dict()
    for key, bound in expected_bounds.items():
        modern[key] = bound + 0.25
    model.load_state_dict(modern, strict=True)
    for key in expected_bounds:
        torch.testing.assert_close(model.state_dict()[key], modern[key])


@pytest.mark.parametrize(
    "key,replacement,error",
    [
        ("unrelated", torch.zeros(1), "size mismatch for unrelated"),
        ("linear.weight", torch.zeros(1, 1), "size mismatch for linear.weight"),
        ("linear.bias", None, "Missing key"),
        ("predictor.sigmoid_lower_lims", None, "Missing key"),
        (
            "predictor.sigmoid_upper_lims",
            torch.zeros(2),
            "size mismatch for predictor.sigmoid_upper_lims",
        ),
        (
            "predictor.sigmoid_upper_lims",
            torch.zeros(4, 1),
            "size mismatch for predictor.sigmoid_lower_lims",
        ),
    ],
)
def test_legacy_per_grid_bounds_preserve_strict_loading(
    monkeypatch, key, replacement, error
):
    """Keep strict checks for unrelated keys and invalid bound shapes."""
    predictor = _single_feature_clamping_predictor(monkeypatch)
    model = torch.nn.ModuleDict(
        {"predictor": predictor, "linear": torch.nn.Linear(2, 1)}
    )
    model.register_buffer("unrelated", torch.zeros(2))
    legacy = model.state_dict()
    for bound in ("sigmoid_lower_lims", "sigmoid_upper_lims"):
        name = f"predictor.{bound}"
        legacy[name] = legacy[name][0].clone()
    if replacement is None:
        del legacy[key]
    else:
        legacy[key] = replacement
    with pytest.raises(RuntimeError, match=error):
        model.load_state_dict(legacy, strict=True)

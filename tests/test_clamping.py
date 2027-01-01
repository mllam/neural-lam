# Standard library
from pathlib import Path

# Third-party
import pytest
import torch

# First-party
from neural_lam import config as nlconfig
from neural_lam.create_graph_with_wmg import create_graph_from_datastore
from neural_lam.datastore.mdp import MDPDatastore
from neural_lam.models import GraphLAM
from neural_lam.models.step_predictors.base import StepPredictor
from tests.conftest import init_datastore_example
from tests.dummy_datastore import DummyDatastore


class _MockPredictor(StepPredictor):
    def forward(self, prev_state, prev_prev_state, forcing):
        return prev_state, None


def test_prepare_clamping_params_rejects_unknown_features():
    datastore = DummyDatastore()
    predictor = _MockPredictor(
        datastore, output_clamping_lower={"missing_feature": 0.0}
    )
    with pytest.raises(ValueError, match="unknown features"):
        predictor.prepare_clamping_params(datastore)


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_prepare_clamping_params_rejects_non_finite_limits(limit, bound):
    datastore = DummyDatastore()
    feature = datastore.get_vars_names(category="state")[0]
    limits = {bound: {feature: limit}}
    predictor = _MockPredictor(
        datastore,
        output_clamping_lower=limits.get("lower"),
        output_clamping_upper=limits.get("upper"),
    )
    with pytest.raises(ValueError, match="must be a finite number"):
        predictor.prepare_clamping_params(datastore)


@pytest.mark.parametrize("limit", ["0", None, True])
@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_prepare_clamping_params_rejects_non_numeric_limits(limit, bound):
    datastore = DummyDatastore()
    feature = datastore.get_vars_names(category="state")[0]
    limits = {bound: {feature: limit}}
    predictor = _MockPredictor(
        datastore,
        output_clamping_lower=limits.get("lower"),
        output_clamping_upper=limits.get("upper"),
    )
    with pytest.raises(ValueError, match="must be a finite number"):
        predictor.prepare_clamping_params(datastore)


@pytest.mark.parametrize(("lower", "upper"), [(1.0, 1.0), (2.0, 1.0)])
def test_prepare_clamping_params_rejects_inverted_bounds(lower, upper):
    datastore = DummyDatastore()
    feature = datastore.get_vars_names(category="state")[0]
    predictor = _MockPredictor(
        datastore,
        output_clamping_lower={feature: lower},
        output_clamping_upper={feature: upper},
    )
    with pytest.raises(ValueError, match="must be smaller than"):
        predictor.prepare_clamping_params(datastore)


# Clamping is checked on a model built on the mdp example datastore
@pytest.mark.requires_real_data
def test_clamping():
    datastore = init_datastore_example(MDPDatastore.SHORT_NAME)

    graph_name = "1level"

    graph_dir_path = Path(datastore.root_path) / "graph" / graph_name

    if not graph_dir_path.exists():
        create_graph_from_datastore(
            datastore=datastore,
            output_root_path=str(graph_dir_path),
            archetype="keisler",
        )

    class ModelArgs:
        output_std = False
        loss = "mse"
        restore_opt = False
        n_example_pred = 1
        graph = graph_name
        hidden_dim = 4
        hidden_layers = 1
        processor_layers = 2
        mesh_aggr = "sum"
        lr = 1.0e-3
        val_steps_to_log = [1, 3]
        ar_steps_eval = 3
        metrics_watch = []
        num_past_forcing_steps = 1
        num_future_forcing_steps = 1

    model_args = ModelArgs()

    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        },
        training=nlconfig.TrainingConfig(
            output_clamping=nlconfig.OutputClamping(
                lower={"t2m": 0.0, "r2m": 0.0},
                upper={"r2m": 1.0, "u100m": 100.0},
            )
        ),
    )

    model = GraphLAM(
        datastore=datastore,
        graph_name=model_args.graph,
        hidden_dim=model_args.hidden_dim,
        hidden_layers=model_args.hidden_layers,
        processor_layers=model_args.processor_layers,
        mesh_aggr=model_args.mesh_aggr,
        num_past_forcing_steps=model_args.num_past_forcing_steps,
        num_future_forcing_steps=model_args.num_future_forcing_steps,
        output_std=model_args.output_std,
        output_clamping_lower=config.training.output_clamping.lower,
        output_clamping_upper=config.training.output_clamping.upper,
    )

    features = datastore.get_vars_names(category="state")
    original_state = torch.zeros(1, 1, len(features))
    zero_delta = original_state.clone()

    # Get a state well within the bounds
    original_state[:, :, model.clamp_lower_upper_idx] = (
        model.sigmoid_lower_lims + model.sigmoid_upper_lims
    ) / 2
    original_state[:, :, model.clamp_lower_idx] = model.softplus_lower_lims + 10
    original_state[:, :, model.clamp_upper_idx] = model.softplus_upper_lims - 10

    # Get a delta that tries to push the state out of bounds
    delta = torch.ones_like(zero_delta)
    delta[:, :, model.clamp_lower_upper_idx] = (
        model.sigmoid_upper_lims - model.sigmoid_lower_lims
    ) / 3
    delta[:, :, model.clamp_lower_idx] = -5
    delta[:, :, model.clamp_upper_idx] = 5

    # Check that a delta of 0 gives unchanged state
    zero_prediction = model.get_clamped_new_state(zero_delta, original_state)
    assert (abs(original_state - zero_prediction) < 1e-6).all().item()

    # Make predictions towards bounds for each feature
    prediction = zero_prediction.clone()
    n_loops = 100
    for i in range(n_loops):
        prediction = model.get_clamped_new_state(delta, prediction)

    # check that unclamped states are as expected
    # delta is 1, so they should be 1*n_loops
    assert (
        (
            abs(
                prediction[
                    :,
                    :,
                    list(
                        set(range(len(features)))
                        - set(model.clamp_lower_upper_idx.tolist())
                        - set(model.clamp_lower_idx.tolist())
                        - set(model.clamp_upper_idx.tolist())
                    ),
                ]
                - n_loops
            )
            < 1e-6
        )
        .all()
        .item()
    )

    # Check that clamped states are within bounds
    # they should not be at the bounds but allow it due to numerical precision
    assert (
        (
            model.sigmoid_lower_lims
            <= prediction[:, :, model.clamp_lower_upper_idx]
            <= model.sigmoid_upper_lims
        )
        .all()
        .item()
    )
    assert (
        (model.softplus_lower_lims <= prediction[:, :, model.clamp_lower_idx])
        .all()
        .item()
    )
    assert (
        (prediction[:, :, model.clamp_upper_idx] <= model.softplus_upper_lims)
        .all()
        .item()
    )

    # Check that prediction is within bounds in original non-normalized space
    unscaled_prediction = prediction * model.state_std + model.state_mean
    features_idx = {f: i for i, f in enumerate(features)}
    lower_lims = {
        features_idx[f]: lim
        for f, lim in config.training.output_clamping.lower.items()
    }
    upper_lims = {
        features_idx[f]: lim
        for f, lim in config.training.output_clamping.upper.items()
    }
    assert (
        (
            torch.tensor(list(lower_lims.values()))
            <= unscaled_prediction[:, :, list(lower_lims.keys())]
        )
        .all()
        .item()
    )
    assert (
        (
            unscaled_prediction[:, :, list(upper_lims.keys())]
            <= torch.tensor(list(upper_lims.values()))
        )
        .all()
        .item()
    )

    # Check that a prediction from a state starting outside the bounds is also
    # pushed within bounds. 3 delta should be enough to give an initial state
    # out of bounds so 5 is well outside
    invalid_state = original_state + 5 * delta
    assert (
        not (
            model.sigmoid_lower_lims
            <= invalid_state[:, :, model.clamp_lower_upper_idx]
            <= model.sigmoid_upper_lims
        )
        .any()
        .item()
    )
    assert (
        not (
            model.softplus_lower_lims
            <= invalid_state[:, :, model.clamp_lower_idx]
        )
        .any()
        .item()
    )
    assert (
        not (
            invalid_state[:, :, model.clamp_upper_idx]
            <= model.softplus_upper_lims
        )
        .any()
        .item()
    )
    invalid_prediction = model.get_clamped_new_state(zero_delta, invalid_state)
    assert (
        (
            model.sigmoid_lower_lims
            <= invalid_prediction[:, :, model.clamp_lower_upper_idx]
            <= model.sigmoid_upper_lims
        )
        .all()
        .item()
    )
    assert (
        (
            model.softplus_lower_lims
            <= invalid_prediction[:, :, model.clamp_lower_idx]
        )
        .all()
        .item()
    )
    assert (
        (
            invalid_prediction[:, :, model.clamp_upper_idx]
            <= model.softplus_upper_lims
        )
        .all()
        .item()
    )

    # Above tests only check the upper sigmoid limit.
    # Repeat to check lower sigmoid limit

    # Make predictions towards bounds for each feature
    prediction = zero_prediction.clone()
    n_loops = 100
    for i in range(n_loops):
        prediction = model.get_clamped_new_state(-delta, prediction)

    # Check that clamped states are within bounds
    assert (
        (
            model.sigmoid_lower_lims
            <= prediction[:, :, model.clamp_lower_upper_idx]
            <= model.sigmoid_upper_lims
        )
        .all()
        .item()
    )

    # Check that prediction is within bounds in original non-normalized space
    assert (
        (
            torch.tensor(list(lower_lims.values()))
            <= unscaled_prediction[:, :, list(lower_lims.keys())]
        )
        .all()
        .item()
    )
    assert (
        (
            unscaled_prediction[:, :, list(upper_lims.keys())]
            <= torch.tensor(list(upper_lims.values()))
        )
        .all()
        .item()
    )

    # Check that a prediction from a state starting outside the bounds is also
    # pushed within bounds. 3 delta should be enough to give an initial state
    # out of bounds so 5 is well outside
    invalid_state = original_state - 5 * delta
    assert (
        not (
            model.sigmoid_lower_lims
            <= invalid_state[:, :, model.clamp_lower_upper_idx]
            <= model.sigmoid_upper_lims
        )
        .any()
        .item()
    )
    invalid_prediction = model.get_clamped_new_state(zero_delta, invalid_state)
    assert (
        (
            model.sigmoid_lower_lims
            <= invalid_prediction[:, :, model.clamp_lower_upper_idx]
            <= model.sigmoid_upper_lims
        )
        .all()
        .item()
    )

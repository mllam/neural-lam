# Standard library
import math

# Third-party
import pytest
import torch

# First-party
from neural_lam import config as nlconfig
from neural_lam.loss_weighting import (
    get_manual_state_feature_weights,
    get_per_var_std,
    get_uniform_state_feature_weights,
)
from tests.conftest import init_datastore_example
from tests.dummy_datastore import DummyDatastore


def _config(datastore, state_feature_weighting):
    """Build a config for the datastore with the given feature weighting."""
    return nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        },
        training=nlconfig.TrainingConfig(
            state_feature_weighting=state_feature_weighting
        ),
    )


def test_per_var_std_divides_by_sqrt_of_manual_weights():
    """The dummy datastore has a unit difference std for every feature, so
    the returned std is exactly one over the square root of each weight."""
    datastore = DummyDatastore()
    weights = [1.0, 4.0, 0.25, 1.0, 16.0]
    config = _config(
        datastore,
        nlconfig.ManualStateFeatureWeighting(
            weights=dict(zip(datastore.get_vars_names("state"), weights))
        ),
    )

    per_var_std = get_per_var_std(config=config, datastore=datastore)

    torch.testing.assert_close(
        per_var_std, torch.tensor([1.0, 0.5, 2.0, 1.0, 0.25])
    )


def test_per_var_std_uniform_weighting_scales_by_num_features():
    """Uniform weighting gives every one of the dummy datastore's five
    features a weight of 1/5, and so a std of sqrt(5)."""
    datastore = DummyDatastore()
    config = _config(datastore, nlconfig.UniformFeatureWeighting())

    per_var_std = get_per_var_std(config=config, datastore=datastore)

    torch.testing.assert_close(
        per_var_std, torch.full((5,), math.sqrt(5.0), dtype=torch.float32)
    )


@pytest.mark.requires_real_data
def test_per_var_std_uses_the_difference_std():
    """Under unit weights the std is the standardized one-step-difference
    std, which for a real datastore is not the state std."""
    datastore = init_datastore_example("mdp")
    da_state_stats = datastore.get_standardization_dataarray(category="state")
    config = _config(
        datastore,
        nlconfig.ManualStateFeatureWeighting(
            weights={name: 1.0 for name in datastore.get_vars_names("state")}
        ),
    )

    per_var_std = get_per_var_std(config=config, datastore=datastore)

    torch.testing.assert_close(
        per_var_std,
        torch.tensor(
            da_state_stats.state_diff_std_standardized.values,
            dtype=torch.float32,
        ),
    )
    assert not torch.allclose(
        per_var_std,
        torch.tensor(da_state_stats.state_std.values, dtype=torch.float32),
    )


@pytest.mark.parametrize(
    "bad_weight",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_manual_state_feature_weights_reject_invalid_values(bad_weight):
    """Manual weights must be finite and strictly positive."""
    datastore = DummyDatastore()
    names = datastore.get_vars_names("state")
    weights = {name: 1.0 for name in names}
    weights[names[0]] = bad_weight
    weighting = nlconfig.ManualStateFeatureWeighting(weights=weights)

    with pytest.raises(ValueError, match="finite positive number"):
        get_manual_state_feature_weights(weighting, datastore)


def test_manual_state_feature_weights_reject_mutated_weights():
    """Mutating the weights after construction is validated at use time."""
    datastore = DummyDatastore()
    names = datastore.get_vars_names("state")
    weights = {name: 1.0 for name in names}
    weighting = nlconfig.ManualStateFeatureWeighting(weights=weights)
    weights[names[0]] = 0.0

    with pytest.raises(ValueError, match="finite positive number"):
        get_manual_state_feature_weights(weighting, datastore)


class _NoStateDatastore(DummyDatastore):
    def get_vars_names(self, category):
        """Return no state feature names."""
        if category == "state":
            return []
        return super().get_vars_names(category)


def test_uniform_state_feature_weights_reject_empty_state():
    """An empty state feature list raises ValueError, not ZeroDivisionError."""
    with pytest.raises(ValueError, match="no state features"):
        get_uniform_state_feature_weights(_NoStateDatastore())

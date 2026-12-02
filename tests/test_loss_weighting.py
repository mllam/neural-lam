# Standard library
import math

# Third-party
import numpy as np
import pytest
import torch

# First-party
from neural_lam import config as nlconfig
from neural_lam.loss_weighting import get_per_var_std
from neural_lam.metrics import wmse
from tests.conftest import init_datastore_example
from tests.dummy_datastore import DummyDatastore, PerGridStateDummyDatastore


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


@pytest.mark.parametrize("order", ["feature", "grid_feature", "feature_grid"])
def test_per_grid_difference_std_weights_feature_axis(order):
    """Nonuniform feature weighting preserves grid-dependent difference std."""
    datastore = PerGridStateDummyDatastore(order)
    weights = np.array([1.0, 4.0, 0.25, 9.0, 16.0])
    config = _config(
        datastore,
        nlconfig.ManualStateFeatureWeighting(
            weights=dict(zip(datastore.get_vars_names("state"), weights))
        ),
    )
    stats = datastore.get_standardization_dataarray("state")
    diff_std = stats.state_diff_std_standardized.values
    if order == "feature_grid":
        diff_std = diff_std.T
    expected = diff_std / np.sqrt(weights)

    per_var_std = get_per_var_std(config, datastore)
    np.testing.assert_allclose(per_var_std.numpy(), expected, rtol=1e-6)

    # The fallback standard deviation must broadcast across batch and lead axes.
    prediction = torch.ones(2, 3, 9, 5)
    entry_loss = wmse(
        prediction,
        torch.zeros_like(prediction),
        per_var_std,
        average_grid=False,
        sum_vars=False,
    )
    np.testing.assert_allclose(
        entry_loss.numpy(),
        np.broadcast_to(1 / expected**2, entry_loss.shape),
        rtol=1e-5,
    )

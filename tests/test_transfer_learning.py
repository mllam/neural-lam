"""Tests for selective component initialization from Lightning checkpoints."""

# Standard library
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

# Third-party
import pytest
import pytorch_lightning as pl
import torch
from lightning_fabric.plugins.precision import DoublePrecision
from torch.utils.data import DataLoader

# First-party
from neural_lam import api
from neural_lam import config as nlconfig
from neural_lam.create_graph import create_graph_from_datastore
from neural_lam.models import (
    DeterministicARForecaster,
    DeterministicForecastingModule,
    GraphLAM,
)
from neural_lam.train_model import (
    _checkpoint_loading_kwargs,
    _load_trusted_checkpoint,
)
from tests.dummy_datastore import DummyDatastore

TRANSFER_COMPONENTS = (
    "forecaster.predictor.processor",
    "forecaster.predictor.mesh_embedder",
    "forecaster.predictor.m2m_embedder",
)


class ReducedStateDummyDatastore(DummyDatastore):
    """Dummy datastore with fewer target state variables."""

    N_FEATURES = dict(DummyDatastore.N_FEATURES, state=3)


class MetadataProvider(torch.nn.Module):
    """Configurable provider used to exercise the metadata contract."""

    def __init__(self, result):
        super().__init__()
        self.result = result

    def get_pretrained_compatibility_metadata(self):
        """Return the configured result or raise the configured exception."""
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def create_flat_graph(datastore):
    """Create the one-level graph required by the test GraphLAM models."""
    graph_dir = Path(datastore.root_path) / "graph" / "1level"
    create_graph_from_datastore(
        datastore=datastore,
        output_root_path=str(graph_dir),
        n_max_levels=1,
    )


@pytest.fixture(scope="module")
def different_feature_datastores():
    """Create source and target datastores with different state variables."""
    source_datastore = DummyDatastore(n_grid_points=81)
    target_datastore = ReducedStateDummyDatastore(n_grid_points=81)
    create_flat_graph(source_datastore)
    create_flat_graph(target_datastore)
    return source_datastore, target_datastore


def build_module(
    datastore,
    hidden_dim=4,
    *,
    loss="mse",
    lr=1.0e-3,
    n_example_pred=1,
    create_gif=False,
    val_steps_to_log=None,
    train_steps_to_log=None,
    metrics_watch=None,
    restore_opt=False,
    args=None,
    mesh_aggr="sum",
):
    """Build a small deterministic GraphLAM forecasting module."""
    if val_steps_to_log is None:
        val_steps_to_log = [1]
    if train_steps_to_log is None:
        train_steps_to_log = []
    if metrics_watch is None:
        metrics_watch = []
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME,
                config_path=str(datastore.root_path),
            )
        }
    )
    predictor = GraphLAM(
        datastore=datastore,
        graph_name="1level",
        hidden_dim=hidden_dim,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr=mesh_aggr,
        num_past_forcing_steps=0,
        num_future_forcing_steps=0,
    )
    forecaster = DeterministicARForecaster(
        predictor,
        datastore,
        config=config,
        loss=loss,
    )
    module = DeterministicForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        lr=lr,
        restore_opt=restore_opt,
        n_example_pred=n_example_pred,
        create_gif=create_gif,
        val_steps_to_log=val_steps_to_log,
        train_steps_to_log=train_steps_to_log,
        metrics_watch=metrics_watch,
        args=args,
    )
    return module, config


def save_lightning_checkpoint(module, path):
    """Save a real Lightning checkpoint without running a training epoch."""
    trainer = pl.Trainer(
        default_root_dir=path.parent,
        accelerator="cpu",
        max_epochs=0,
        logger=False,
        enable_checkpointing=False,
    )
    trainer.strategy.connect(module)
    trainer.save_checkpoint(path, weights_only=False)


def clone_state(module):
    """Clone a module state for before/after comparisons."""
    return {key: value.clone() for key, value in module.state_dict().items()}


def assert_state_equal(actual, expected):
    """Assert that a module state exactly matches a saved state."""
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        assert torch.equal(value, expected[key]), key


def load_selected_components(
    checkpoint_path,
    target_module,
    target_config,
    target_datastore,
    components=TRANSFER_COMPONENTS,
    allow_missing_compatibility_metadata=False,
    allow_incompatible_pretrained_behavior=False,
):
    """Load selected source components into a fresh target module."""
    return _load_trusted_checkpoint(
        DeterministicForecastingModule.load_from_checkpoint,
        checkpoint_path,
        forecaster=target_module.forecaster,
        config=target_config,
        datastore=target_datastore,
        datastore_boundary=target_module.datastore_boundary,
        lr=target_module.hparams.lr,
        restore_opt=target_module.restore_opt,
        n_example_pred=target_module.n_example_pred,
        create_gif=target_module.create_gif,
        val_steps_to_log=target_module.hparams.val_steps_to_log,
        train_steps_to_log=target_module.hparams.train_steps_to_log,
        metrics_watch=target_module.hparams.metrics_watch,
        var_leads_metrics_watch=target_module.hparams.var_leads_metrics_watch,
        target_args=(
            target_module.hparams.args or Namespace(model="graph_lam")
        ),
        pretrained_components=list(components),
        allow_missing_compatibility_metadata=(
            allow_missing_compatibility_metadata
        ),
        allow_incompatible_pretrained_behavior=(
            allow_incompatible_pretrained_behavior
        ),
        map_location="cpu",
        strict=True,
    )


def test_selective_loading_across_state_variable_counts(
    different_feature_datastores, tmp_path
):
    """Load compatible GraphLAM components across dataset dimensions."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    source_predictor = source.forecaster.predictor
    target_predictor = target.forecaster.predictor

    assert source_predictor.grid_input_dim != target_predictor.grid_input_dim
    assert source_predictor.grid_output_dim != target_predictor.grid_output_dim
    graph_tensors = (
        "m2m_edge_index",
        "m2m_features",
        "mesh_static_features",
        "g2m_edge_index",
        "m2g_edge_index",
        "g2m_features",
        "m2g_features",
    )
    for name in graph_tensors:
        assert torch.equal(
            getattr(source_predictor, name),
            getattr(target_predictor, name),
        ), name

    with torch.no_grad():
        for index, path in enumerate(TRANSFER_COMPONENTS, start=1):
            for parameter in source.get_submodule(path).parameters():
                parameter.fill_(index / 10)

    target_state_before = clone_state(target)
    checkpoint_path = tmp_path / "source.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    source_state = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )["state_dict"]

    selected_prefixes = tuple(f"{path}." for path in TRANSFER_COMPONENTS)
    assert any(
        not torch.equal(target_state_before[key], source_state[key])
        for key in target_state_before
        if key.startswith(selected_prefixes)
    )

    loaded = load_selected_components(
        checkpoint_path,
        target,
        target_config,
        target_datastore,
    )
    loaded_state = loaded.state_dict()
    for key, value in loaded_state.items():
        if key.startswith(selected_prefixes):
            assert torch.equal(value, source_state[key]), key
        else:
            assert torch.equal(value, target_state_before[key]), key

    loaded.freeze_components(["forecaster.predictor.processor"])
    processor = loaded.forecaster.predictor.processor
    assert all(
        not parameter.requires_grad for parameter in processor.parameters()
    )

    predictor = loaded.forecaster.predictor
    batch_size = 2
    num_grid_nodes = predictor.num_grid_nodes
    num_state_vars = target_datastore.get_num_data_vars("state")
    num_forcing_vars = target_datastore.get_num_data_vars("forcing")
    prev_state = torch.randn(batch_size, num_grid_nodes, num_state_vars)
    prev_prev_state = torch.randn(batch_size, num_grid_nodes, num_state_vars)
    forcing = torch.randn(batch_size, num_grid_nodes, num_forcing_vars)

    prediction, prediction_std = predictor(
        prev_state,
        prev_prev_state,
        forcing,
    )
    assert prediction.shape == prev_state.shape
    assert prediction_std is None

    prediction.square().mean().backward()
    assert all(parameter.grad is None for parameter in processor.parameters())
    for path in TRANSFER_COMPONENTS[1:]:
        trainable_gradients = [
            parameter.grad
            for parameter in loaded.get_submodule(path).parameters()
        ]
        assert all(gradient is not None for gradient in trainable_gradients)
        assert all(
            torch.isfinite(gradient).all() for gradient in trainable_gradients
        )


@pytest.mark.parametrize("failure", ["missing", "shape"])
def test_invalid_component_state_does_not_modify_target(
    different_feature_datastores, tmp_path, failure
):
    """Reject an incomplete or shape-incompatible component atomically."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    target_state_before = clone_state(target)
    checkpoint_path = tmp_path / f"invalid_{failure}.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    processor_key = next(
        key
        for key in checkpoint["state_dict"]
        if key.startswith("forecaster.predictor.processor.")
    )
    if failure == "missing":
        del checkpoint["state_dict"][processor_key]
        error = "Incompatible state keys"
    else:
        checkpoint["state_dict"][processor_key] = torch.empty(1)
        error = "Incompatible parameter shapes"
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match=error):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
        )

    assert_state_equal(target.state_dict(), target_state_before)


def test_legacy_checkpoint_requires_explicit_compatibility_override(
    different_feature_datastores, tmp_path
):
    """Warn and load legacy weights only when the caller opts in."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "legacy_without_metadata.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    del checkpoint["neural_lam_pretrained_compatibility"]
    torch.save(checkpoint, checkpoint_path)

    with pytest.warns(
        UserWarning,
        match=(
            "caller is responsible for graph and model-behavior compatibility"
        ),
    ):
        loaded = load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
            allow_missing_compatibility_metadata=True,
        )

    assert_state_equal(
        loaded.forecaster.predictor.processor.state_dict(),
        source.forecaster.predictor.processor.state_dict(),
    )


@pytest.mark.parametrize(
    ("metadata", "match"),
    [
        (None, "not a mapping"),
        (
            {"forecaster.predictor": {"graph_v1": "value"}},
            "unsupported field",
        ),
    ],
)
def test_malformed_metadata_cannot_use_missing_metadata_override(
    different_feature_datastores, tmp_path, metadata, match
):
    """Distinguish malformed present metadata from absent legacy metadata."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "malformed_metadata.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    checkpoint["neural_lam_pretrained_compatibility"] = metadata
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match=match):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
            allow_missing_compatibility_metadata=True,
        )


@pytest.mark.parametrize(
    ("result", "match"),
    [
        ({}, "returned no fields"),
        ("invalid", "must contain fields"),
        (
            RuntimeError("provider failure"),
            "provider at 'invalid_provider' failed",
        ),
    ],
)
def test_compatibility_provider_contract(
    different_feature_datastores, result, match
):
    """Report invalid provider output with the owning module path."""
    source_datastore, _ = different_feature_datastores
    module, _ = build_module(source_datastore)
    module.invalid_provider = MetadataProvider(result)

    with pytest.raises(ValueError, match=match):
        module._get_pretrained_compatibility_metadata()


def test_compatibility_provider_must_be_callable(different_feature_datastores):
    """Reject provider attributes that cannot produce metadata."""
    source_datastore, _ = different_feature_datastores
    module, _ = build_module(source_datastore)
    module.invalid_provider = torch.nn.Module()
    module.invalid_provider.get_pretrained_compatibility_metadata = "invalid"

    with pytest.raises(ValueError, match="not callable"):
        module._get_pretrained_compatibility_metadata()


def test_multiple_component_validation_is_atomic(
    different_feature_datastores, tmp_path
):
    """Do not load an earlier valid component if a later one is invalid."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    target_state_before = clone_state(target)
    checkpoint_path = tmp_path / "multiple_components.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)

    with pytest.raises(ValueError, match="Incompatible parameter shapes"):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=(
                "forecaster.predictor.processor",
                "forecaster.predictor.output_map",
            ),
        )

    assert_state_equal(target.state_dict(), target_state_before)


def test_graph_compatibility_metadata_is_required(
    different_feature_datastores, tmp_path
):
    """Reject a checkpoint with no compatibility metadata."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    target_state_before = clone_state(target)
    checkpoint_path = tmp_path / "graph_missing.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    del checkpoint["neural_lam_pretrained_compatibility"]
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="does not contain compatibility"):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
        )

    assert_state_equal(target.state_dict(), target_state_before)


def test_graph_compatibility_rejects_different_loaded_graph(tmp_path):
    """Reject graph differences present before predictor construction."""
    source_datastore = DummyDatastore(n_grid_points=81)
    target_datastore = ReducedStateDummyDatastore(n_grid_points=81)
    create_flat_graph(source_datastore)
    create_flat_graph(target_datastore)
    target_graph_path = (
        Path(target_datastore.root_path)
        / "graph"
        / "1level"
        / "m2m_features.pt"
    )
    target_features = torch.load(target_graph_path, weights_only=True)
    target_features[0][0, 0] += 1
    torch.save(target_features, target_graph_path)

    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "graph_mismatch.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)

    with pytest.raises(
        ValueError, match="incompatible with the target model graph"
    ):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
            allow_incompatible_pretrained_behavior=True,
        )


def test_full_restore_preserves_source_compatibility_metadata(tmp_path):
    """Keep full restores permissive without relabeling source weights."""
    source_datastore = DummyDatastore(n_grid_points=81)
    target_datastore = DummyDatastore(n_grid_points=81)
    create_flat_graph(source_datastore)
    create_flat_graph(target_datastore)
    target_graph_path = (
        Path(target_datastore.root_path)
        / "graph"
        / "1level"
        / "m2m_features.pt"
    )
    target_features = torch.load(target_graph_path, weights_only=True)
    target_features[0][0, 0] += 1
    torch.save(target_features, target_graph_path)

    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "full_restore_graph_mismatch.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    source_checkpoint = torch.load(checkpoint_path, weights_only=False)

    loaded = DeterministicForecastingModule.load_from_checkpoint(
        checkpoint_path,
        forecaster=target.forecaster,
        config=target_config,
        datastore=target_datastore,
        map_location="cpu",
        strict=True,
        **_checkpoint_loading_kwargs(),
    )
    assert_state_equal(loaded.state_dict(), source.state_dict())

    restored_checkpoint_path = tmp_path / "restored_on_target_graph.ckpt"
    save_lightning_checkpoint(loaded, restored_checkpoint_path)
    restored_checkpoint = torch.load(
        restored_checkpoint_path,
        weights_only=False,
    )
    compatibility_key = "neural_lam_pretrained_compatibility"
    assert (
        restored_checkpoint[compatibility_key]
        == (source_checkpoint[compatibility_key])
    )
    assert restored_checkpoint[compatibility_key] != (
        target._get_pretrained_compatibility_metadata()
    )

    fresh_target, fresh_config = build_module(target_datastore)
    with pytest.raises(
        ValueError, match="incompatible with the target model graph"
    ):
        load_selected_components(
            restored_checkpoint_path,
            fresh_target,
            fresh_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
        )

    loaded.on_train_start()
    trained_checkpoint_path = tmp_path / "trained_on_target_graph.ckpt"
    save_lightning_checkpoint(loaded, trained_checkpoint_path)
    trained_checkpoint = torch.load(
        trained_checkpoint_path,
        weights_only=False,
    )
    assert trained_checkpoint[compatibility_key] == (
        target._get_pretrained_compatibility_metadata()
    )


def test_metadata_free_full_restore_remains_metadata_free(tmp_path):
    """Do not relabel legacy weights during an ordinary restore and save."""
    source_datastore = DummyDatastore(n_grid_points=81)
    target_datastore = DummyDatastore(n_grid_points=81)
    create_flat_graph(source_datastore)
    create_flat_graph(target_datastore)
    target_graph_path = (
        Path(target_datastore.root_path)
        / "graph"
        / "1level"
        / "m2m_features.pt"
    )
    target_features = torch.load(target_graph_path, weights_only=True)
    target_features[0][0, 0] += 1
    torch.save(target_features, target_graph_path)

    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    legacy_path = tmp_path / "metadata_free_source.ckpt"
    save_lightning_checkpoint(source, legacy_path)
    legacy_checkpoint = torch.load(legacy_path, weights_only=False)
    del legacy_checkpoint["neural_lam_pretrained_compatibility"]
    torch.save(legacy_checkpoint, legacy_path)

    restored = DeterministicForecastingModule.load_from_checkpoint(
        legacy_path,
        forecaster=target.forecaster,
        config=target_config,
        datastore=target_datastore,
        map_location="cpu",
        strict=True,
        **_checkpoint_loading_kwargs(),
    )
    resaved_path = tmp_path / "metadata_free_resaved.ckpt"
    save_lightning_checkpoint(restored, resaved_path)
    resaved = torch.load(resaved_path, weights_only=False)
    assert "neural_lam_pretrained_compatibility" not in resaved

    fresh_target, fresh_config = build_module(target_datastore)
    with pytest.raises(ValueError, match="does not contain compatibility"):
        load_selected_components(
            resaved_path,
            fresh_target,
            fresh_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
        )


def test_graph_fingerprint_is_independent_of_tensor_strides(
    different_feature_datastores,
):
    """Hash equal graph tensors identically regardless of singleton strides."""
    source_datastore, _ = different_feature_datastores
    module, _ = build_module(source_datastore)
    predictor = module.forecaster.predictor
    canonical = torch.tensor([[0], [1]])
    singleton_stride = torch.tensor([[0, 1]]).t()
    assert canonical.stride() != singleton_stride.stride()
    assert singleton_stride.contiguous().stride() == (1, 2)

    predictor.g2m_edge_index = canonical
    canonical_fingerprint = predictor._compute_graph_compatibility_fingerprint()
    predictor.g2m_edge_index = singleton_stride
    assert (
        predictor._compute_graph_compatibility_fingerprint()
        == canonical_fingerprint
    )


def test_graph_identity_is_stable_across_fp64_transfer(
    different_feature_datastores, tmp_path
):
    """Use construction-time graph identity after runtime FP64 conversion."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    source_predictor = source.forecaster.predictor
    fingerprint = source_predictor._graph_compatibility_fingerprint
    DoublePrecision().convert_module(source)
    target.forecaster.double()
    assert source_predictor._graph_compatibility_fingerprint == fingerprint

    precise_value = 1 + 2**-30
    with torch.no_grad():
        next(source_predictor.processor.parameters()).fill_(precise_value)

    checkpoint_path = tmp_path / "fp64_source.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    loaded = load_selected_components(
        checkpoint_path,
        target,
        target_config,
        target_datastore,
        components=("forecaster.predictor.processor",),
    )

    assert_state_equal(
        loaded.forecaster.predictor.processor.state_dict(),
        source.forecaster.predictor.processor.state_dict(),
    )
    loaded_value = next(
        loaded.forecaster.predictor.processor.parameters()
    ).flatten()[0]
    assert loaded_value.item() == precise_value


@pytest.mark.parametrize(
    ("source_model", "match"),
    [
        ("hi_lam", "source predictor 'hi_lam'"),
        ([], "invalid source predictor identifier"),
    ],
)
def test_legacy_override_rejects_invalid_source_identity(
    different_feature_datastores, tmp_path, source_model, match
):
    """Do not let missing metadata hide a known predictor mismatch."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(
        source_datastore,
        args=Namespace(model=source_model),
    )
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "known_hilam_source.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    del checkpoint["neural_lam_pretrained_compatibility"]
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match=match):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.grid_embedder",),
            allow_missing_compatibility_metadata=True,
        )


def test_direct_selective_load_requires_separate_target_args(
    different_feature_datastores, tmp_path
):
    """Prevent target args from replacing source identity before validation."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(
        source_datastore,
        args=Namespace(model="hi_lam"),
    )
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "direct_legacy_source.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    del checkpoint["neural_lam_pretrained_compatibility"]
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="target_args must be provided"):
        DeterministicForecastingModule.load_from_checkpoint(
            checkpoint_path,
            forecaster=target.forecaster,
            config=target_config,
            datastore=target_datastore,
            args=Namespace(model="graph_lam"),
            pretrained_components=["forecaster.predictor.grid_embedder"],
            allow_missing_compatibility_metadata=True,
            map_location="cpu",
            strict=True,
            **_checkpoint_loading_kwargs(),
        )


def test_model_behavior_mismatch_requires_explicit_override(
    different_feature_datastores, tmp_path
):
    """Reject changed execution semantics unless the caller opts in."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore, mesh_aggr="sum")
    target, target_config = build_module(target_datastore, mesh_aggr="mean")
    checkpoint_path = tmp_path / "behavior_mismatch.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)

    with pytest.raises(ValueError, match="incompatible model behavior"):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
        )

    with pytest.warns(UserWarning, match="mesh_aggr"):
        loaded = load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
            allow_incompatible_pretrained_behavior=True,
        )
    assert_state_equal(
        loaded.forecaster.predictor.processor.state_dict(),
        source.forecaster.predictor.processor.state_dict(),
    )


@pytest.mark.parametrize("malformed_value", [None, {}])
def test_behavior_override_rejects_malformed_metadata(
    different_feature_datastores, tmp_path, malformed_value
):
    """Require a valid behavior record before applying its override."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "malformed_behavior.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    metadata = checkpoint["neural_lam_pretrained_compatibility"]
    metadata["forecaster.predictor"]["model_behavior"] = malformed_value
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="model_behavior requires"):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=("forecaster.predictor.processor",),
            allow_incompatible_pretrained_behavior=True,
        )


def test_target_hyperparameters_override_source_checkpoint(
    different_feature_datastores, tmp_path
):
    """Keep target forecasting and training settings during initialization."""
    source_datastore, target_datastore = different_feature_datastores
    source_args = Namespace(
        lr=0.1,
        restore_opt=False,
        n_example_pred=7,
        create_gif=True,
        val_steps_to_log=[2],
        train_steps_to_log=[2],
        metrics_watch=["source_metric"],
        var_leads_metrics_watch={},
    )
    target_args = Namespace(
        lr=0.002,
        restore_opt=False,
        n_example_pred=3,
        create_gif=False,
        val_steps_to_log=[1],
        train_steps_to_log=[1],
        metrics_watch=["target_metric"],
        var_leads_metrics_watch={},
    )
    source, _ = build_module(
        source_datastore,
        loss="mse",
        lr=0.1,
        n_example_pred=7,
        create_gif=True,
        val_steps_to_log=[2],
        train_steps_to_log=[2],
        metrics_watch=["source_metric"],
        args=source_args,
    )
    target, target_config = build_module(
        target_datastore,
        loss="wmse",
        lr=0.002,
        n_example_pred=3,
        create_gif=False,
        val_steps_to_log=[1],
        train_steps_to_log=[1],
        metrics_watch=["target_metric"],
        args=target_args,
    )
    checkpoint_path = tmp_path / "source_hparams.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)

    loaded = load_selected_components(
        checkpoint_path,
        target,
        target_config,
        target_datastore,
        components=("forecaster.predictor.processor",),
    )

    assert loaded.hparams.lr == target.hparams.lr
    assert loaded.n_example_pred == target.n_example_pred
    assert loaded.create_gif == target.create_gif
    assert loaded.hparams.val_steps_to_log == [1]
    assert loaded.hparams.train_steps_to_log == [1]
    assert loaded.hparams.metrics_watch == ["target_metric"]
    assert loaded.hparams.config == target_config
    assert vars(loaded.hparams.args) == vars(target_args)
    assert loaded.forecaster.loss is target.forecaster.loss


def test_transferred_checkpoint_full_reload_does_not_reinitialize(
    different_feature_datastores, tmp_path
):
    """Fully reload transferred state without repeating initialization."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target_args = Namespace(
        lr=0.002,
        restore_opt=False,
        n_example_pred=1,
        create_gif=False,
        val_steps_to_log=[1],
        train_steps_to_log=[],
        metrics_watch=[],
        var_leads_metrics_watch={},
        pretrained_checkpoint="source.ckpt",
        pretrained_components=["forecaster.predictor.processor"],
    )
    target, target_config = build_module(
        target_datastore,
        lr=0.002,
        args=target_args,
    )
    source_checkpoint = tmp_path / "source_resume.ckpt"
    save_lightning_checkpoint(source, source_checkpoint)
    transferred = load_selected_components(
        source_checkpoint,
        target,
        target_config,
        target_datastore,
        components=("forecaster.predictor.processor",),
    )

    transferred_checkpoint = tmp_path / "transferred.ckpt"
    save_lightning_checkpoint(transferred, transferred_checkpoint)
    fresh_target, fresh_config = build_module(target_datastore, lr=0.002)
    resumed = DeterministicForecastingModule.load_from_checkpoint(
        transferred_checkpoint,
        forecaster=fresh_target.forecaster,
        config=fresh_config,
        datastore=target_datastore,
        map_location="cpu",
        strict=True,
        **_checkpoint_loading_kwargs(),
    )

    assert resumed._pretrained_components == ()
    assert_state_equal(resumed.state_dict(), transferred.state_dict())


def test_transfer_selection_is_consumed_before_same_instance_restore(
    different_feature_datastores, tmp_path
):
    """Restore complete state on an instance previously used for transfer."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    source_checkpoint = tmp_path / "one_shot_source.ckpt"
    save_lightning_checkpoint(source, source_checkpoint)
    transferred = load_selected_components(
        source_checkpoint,
        target,
        target_config,
        target_datastore,
        components=("forecaster.predictor.processor",),
    )
    assert transferred._pretrained_components == ()

    complete, _ = build_module(target_datastore)
    with torch.no_grad():
        complete.forecaster.predictor.output_map[0].weight.fill_(7)
    complete_state = clone_state(complete)
    complete_checkpoint = tmp_path / "complete_target.ckpt"
    save_lightning_checkpoint(complete, complete_checkpoint)

    with torch.no_grad():
        transferred.forecaster.predictor.output_map[0].weight.fill_(123)
    trainer = pl.Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        max_epochs=0,
        logger=False,
        enable_checkpointing=False,
    )
    trainer.strategy.connect(transferred)
    connector = trainer._checkpoint_connector
    connector.resume_start(complete_checkpoint, weights_only=False)
    connector.restore_model()

    assert_state_equal(transferred.state_dict(), complete_state)


@pytest.mark.requires_training
def test_transferred_checkpoint_resumes_training_state(
    different_feature_datastores, tmp_path
):
    """Resume optimizer and loop state after a transferred model is saved."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(
        target_datastore, args=Namespace(model="graph_lam")
    )
    source_checkpoint = tmp_path / "source_training.ckpt"
    save_lightning_checkpoint(source, source_checkpoint)
    transferred = load_selected_components(
        source_checkpoint,
        target,
        target_config,
        target_datastore,
        components=("forecaster.predictor.processor",),
    )

    batch_size = 1
    pred_steps = 1
    num_grid_nodes = target_datastore.num_grid_points
    num_state_vars = target_datastore.get_num_data_vars("state")
    num_forcing_vars = target_datastore.get_num_data_vars("forcing")
    batch = (
        torch.randn(batch_size, 2, num_grid_nodes, num_state_vars),
        torch.randn(batch_size, pred_steps, num_grid_nodes, num_state_vars),
        torch.randn(batch_size, pred_steps, num_grid_nodes, num_forcing_vars),
        torch.empty(batch_size, pred_steps, num_grid_nodes, 0),
        torch.zeros(batch_size, pred_steps, dtype=torch.int64),
    )
    train_loader = DataLoader([batch], batch_size=None)
    first_trainer = pl.Trainer(
        default_root_dir=tmp_path / "first_run",
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
    )
    first_trainer.fit(transferred, train_dataloaders=train_loader)
    assert first_trainer.global_step == 1

    transferred_checkpoint = tmp_path / "trained_transfer.ckpt"
    first_trainer.save_checkpoint(transferred_checkpoint)
    checkpoint = torch.load(transferred_checkpoint, weights_only=False)
    assert checkpoint["optimizer_states"][0]["state"]

    resumed, _ = build_module(target_datastore, restore_opt=True)
    resume_trainer = pl.Trainer(
        default_root_dir=tmp_path / "resumed_run",
        accelerator="cpu",
        max_epochs=2,
        limit_train_batches=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
    )
    resume_trainer.fit(
        resumed,
        train_dataloaders=train_loader,
        ckpt_path=transferred_checkpoint,
        weights_only=False,
    )
    assert resume_trainer.global_step == 2
    resumed_optimizer_state = resume_trainer.optimizers[0].state_dict()["state"]
    optimizer_steps = [
        int(state["step"].item()) for state in resumed_optimizer_state.values()
    ]
    assert optimizer_steps
    assert min(optimizer_steps) == 2

    eval_trainer = pl.Trainer(
        default_root_dir=tmp_path / "eval_run",
        accelerator="cpu",
        logger=pl.loggers.CSVLogger(save_dir=tmp_path / "eval_run"),
        enable_checkpointing=False,
    )
    eval_trainer.test(
        model=resumed,
        dataloaders=train_loader,
        ckpt_path=transferred_checkpoint,
        weights_only=False,
    )


@pytest.mark.requires_training
def test_api_transfer_resume_and_evaluate(
    different_feature_datastores, tmp_path
):
    """Exercise the production fit path with a saved GraphLAM checkpoint."""
    source_datastore, target_datastore = different_feature_datastores
    _, source_config = build_module(source_datastore)
    _, target_config = build_module(target_datastore)
    shared_options = {
        "model": "graph_lam",
        "graph": "1level",
        "hidden_dim": 4,
        "hidden_layers": 1,
        "processor_layers": 1,
        "batch_size": 2,
        "num_workers": 0,
        "ar_steps_train": 1,
        "ar_steps_eval": 1,
        "val_steps_to_log": [1],
        "num_sanity_val_steps": 0,
        "runs_root": str(tmp_path / "runs"),
    }
    source_run = api.train(
        datastore=source_datastore,
        config=source_config,
        epochs=1,
        logger_run_name="source",
        **shared_options,
    )
    assert source_run.checkpoint_path is not None
    selected_path = "forecaster.predictor.processor"
    transferred_run = api.train(
        datastore=target_datastore,
        config=target_config,
        epochs=1,
        logger_run_name="transfer",
        pretrained_checkpoint=str(source_run.checkpoint_path),
        pretrained_components=[selected_path],
        freeze_components=[selected_path],
        **shared_options,
    )
    assert transferred_run.checkpoint_path is not None
    source_state = torch.load(source_run.checkpoint_path, weights_only=False)[
        "state_dict"
    ]
    transfer_state = torch.load(
        transferred_run.checkpoint_path, weights_only=False
    )["state_dict"]
    processor_keys = [
        key for key in source_state if key.startswith(f"{selected_path}.")
    ]
    assert processor_keys
    assert all(
        torch.equal(source_state[key], transfer_state[key])
        for key in processor_keys
    )

    resumed_run = api.train(
        datastore=target_datastore,
        config=target_config,
        epochs=2,
        logger_run_name="resume",
        load=str(transferred_run.checkpoint_path),
        restore_opt=True,
        freeze_components=[selected_path],
        **shared_options,
    )
    assert resumed_run.checkpoint_path is not None
    resumed_checkpoint = torch.load(
        resumed_run.checkpoint_path, weights_only=False
    )
    assert resumed_checkpoint["epoch"] == 1
    assert all(
        torch.equal(source_state[key], resumed_checkpoint["state_dict"][key])
        for key in processor_keys
    )
    eval_run = api.evaluate(
        datastore=target_datastore,
        config=target_config,
        load=str(resumed_run.checkpoint_path),
        n_example_pred=0,
        logger_run_name="evaluate",
        **{
            key: value
            for key, value in shared_options.items()
            if key not in {"ar_steps_train", "num_sanity_val_steps"}
        },
    )
    assert eval_run.rmse_plot.exists()


@pytest.mark.parametrize("missing_metadata", [False, True])
def test_selective_loading_reuses_legacy_namespace_migration(
    different_feature_datastores, tmp_path, missing_metadata
):
    """Transfer from flat-key checkpoints, including pre-metadata versions."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(
        source_datastore, args=Namespace(model="graph_lam")
    )
    target, target_config = build_module(target_datastore)
    checkpoint_path = tmp_path / "legacy.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    checkpoint["state_dict"] = {
        key.removeprefix("forecaster.predictor.").replace(
            "encoding_grid_mlp", "g2m_gnn.grid_mlp"
        )
        if key.startswith("forecaster.predictor.")
        else key: value
        for key, value in checkpoint["state_dict"].items()
    }
    if missing_metadata:
        del checkpoint["neural_lam_pretrained_compatibility"]
    torch.save(checkpoint, checkpoint_path)

    warning = (
        pytest.warns(UserWarning, match="caller is responsible")
        if missing_metadata
        else nullcontext()
    )
    with warning:
        loaded = load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=(
                "forecaster.predictor.processor",
                "forecaster.predictor.encoding_grid_mlp",
            ),
            allow_missing_compatibility_metadata=missing_metadata,
        )
    assert_state_equal(
        loaded.forecaster.predictor.processor.state_dict(),
        source.forecaster.predictor.processor.state_dict(),
    )
    assert_state_equal(
        loaded.forecaster.predictor.encoding_grid_mlp.state_dict(),
        source.forecaster.predictor.encoding_grid_mlp.state_dict(),
    )


@pytest.mark.parametrize(
    ("components", "match"),
    [
        (["forecaster.predictor.unknown"], "Unknown pretrained component"),
        (["forecaster.predictor.grid_embedder.1"], "has no state to load"),
    ],
)
def test_invalid_component_paths_do_not_modify_target(
    different_feature_datastores,
    tmp_path,
    components,
    match,
):
    """Reject invalid component paths without modifying the target."""
    source_datastore, target_datastore = different_feature_datastores
    source, _ = build_module(source_datastore)
    target, target_config = build_module(target_datastore)
    target_state_before = clone_state(target)
    checkpoint_path = tmp_path / "source.ckpt"
    save_lightning_checkpoint(source, checkpoint_path)

    with pytest.raises(ValueError, match=match):
        load_selected_components(
            checkpoint_path,
            target,
            target_config,
            target_datastore,
            components=components,
        )

    assert_state_equal(target.state_dict(), target_state_before)


@pytest.mark.parametrize(
    ("components", "match"),
    [
        (
            [
                "forecaster.predictor.processor",
                "forecaster.predictor.processor",
            ],
            "Duplicate component paths",
        ),
        (
            ["forecaster.predictor", "forecaster.predictor.processor"],
            "must not overlap",
        ),
        (["forecaster..predictor"], "Invalid component paths"),
        ([123], "Component paths must be strings"),
    ],
)
def test_component_path_validation(components, match):
    """Validate component path syntax without constructing a checkpoint."""
    with pytest.raises(ValueError, match=match):
        DeterministicForecastingModule._validate_component_paths(components)

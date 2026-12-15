# Standard library
from argparse import Namespace
from pathlib import Path

# Third-party
import pytorch_lightning as pl
import torch

# First-party
from neural_lam import config as nlconfig
from neural_lam.create_graph import create_graph_from_datastore
from neural_lam.models import (
    DeterministicARForecaster,
    DeterministicForecastingModule,
    GraphLAM,
)
from neural_lam.train_model import load_forecasting_module_from_checkpoint
from tests.dummy_datastore import DummyDatastore


def test_saved_checkpoint_excludes_datastore_and_forecaster(tmp_path):
    """
    Regression check for issue #148: heavy non-pickle-safe objects
    (`datastore`, `forecaster`) must be excluded from the saved Lightning
    hyperparameters so that checkpoints stay small and portable, and so
    that `load_from_checkpoint` requires them to be passed in explicitly.
    """
    datastore = DummyDatastore()

    # Build the minimum graph the GraphLAM predictor needs.
    graph_dir_path = Path(datastore.root_path) / "graph" / "1level"
    if not graph_dir_path.exists():
        create_graph_from_datastore(
            datastore=datastore,
            output_root_path=str(graph_dir_path),
            n_max_levels=1,
        )

    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME,
                config_path=datastore.root_path,
            )
        },
    )

    predictor = GraphLAM(
        datastore=datastore,
        graph_name="1level",
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr="sum",
        num_past_forcing_steps=0,
        num_future_forcing_steps=0,
        output_std=False,
        output_clamping_lower=config.training.output_clamping.lower,
        output_clamping_upper=config.training.output_clamping.upper,
    )
    forecaster = DeterministicARForecaster(
        predictor, datastore, config=config, loss="mse"
    )
    model = DeterministicForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        lr=1.0e-3,
        n_example_pred=1,
        val_steps_to_log=[1],
    )

    # Lightning's in-memory hparams must already drop these.
    assert "datastore" not in model.hparams
    assert "forecaster" not in model.hparams

    # And the on-disk checkpoint round-trip must agree.
    trainer = pl.Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        max_epochs=0,
        logger=False,
        enable_checkpointing=False,
    )
    trainer.strategy.connect(model)

    ckpt_path = tmp_path / "test.ckpt"
    trainer.save_checkpoint(ckpt_path, weights_only=False)

    # In-process checkpoint, trusted source.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "hyper_parameters" in ckpt
    assert "datastore" not in ckpt["hyper_parameters"]
    assert "forecaster" not in ckpt["hyper_parameters"]


def test_load_deterministic_checkpoint_without_saved_config(tmp_path):
    """Deterministic checkpoints omitting ``config`` in hyperparameters load.

    Regression check for legacy ``ARModel`` and pre-config deterministic
    checkpoints: ``load_forecasting_module_from_checkpoint`` must forward
    ``config`` to ``DeterministicForecastingModule.load_from_checkpoint``
    regardless of model family.
    """
    datastore = DummyDatastore()

    graph_dir_path = Path(datastore.root_path) / "graph" / "1level"
    if not graph_dir_path.exists():
        create_graph_from_datastore(
            datastore=datastore,
            output_root_path=str(graph_dir_path),
            n_max_levels=1,
        )

    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME,
                config_path=datastore.root_path,
            )
        },
    )
    args = Namespace(
        model="graph_lam",
        graph="1level",
        hidden_dim=4,
        hidden_layers=1,
        processor_layers=1,
        mesh_aggr="sum",
        num_past_forcing_steps=0,
        num_future_forcing_steps=0,
        output_std=False,
        loss="mse",
        lr=1.0e-3,
        restore_opt=False,
        n_example_pred=1,
        create_gif=False,
        val_steps_to_log=[1],
        metrics_watch=[],
        var_leads_metrics_watch={},
    )
    predictor = GraphLAM(
        datastore=datastore,
        graph_name=args.graph,
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        processor_layers=args.processor_layers,
        mesh_aggr=args.mesh_aggr,
        num_past_forcing_steps=args.num_past_forcing_steps,
        num_future_forcing_steps=args.num_future_forcing_steps,
        output_std=args.output_std,
        output_clamping_lower=config.training.output_clamping.lower,
        output_clamping_upper=config.training.output_clamping.upper,
    )
    forecaster = DeterministicARForecaster(
        predictor, datastore, config=config, loss=args.loss
    )
    model = DeterministicForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        lr=args.lr,
        n_example_pred=args.n_example_pred,
        val_steps_to_log=args.val_steps_to_log,
        args=args,
    )

    trainer = pl.Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        max_epochs=0,
        logger=False,
        enable_checkpointing=False,
    )
    trainer.strategy.connect(model)

    ckpt_path = tmp_path / "modern.ckpt"
    trainer.save_checkpoint(ckpt_path, weights_only=False)

    # Emulate a pre-#700 ARModel checkpoint: flat state_dict keys and
    # hyper_parameters containing only 'args' (no 'config').
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["state_dict"] = {
        k.removeprefix("forecaster.predictor.").removeprefix("forecaster."): v
        for k, v in ckpt["state_dict"].items()
    }
    ckpt["hyper_parameters"] = {"args": args}
    legacy_ckpt_path = tmp_path / "legacy_ar_model.ckpt"
    torch.save(ckpt, legacy_ckpt_path)

    caller_config = nlconfig.NeuralLAMConfig(datastores=config.datastores)
    restored = load_forecasting_module_from_checkpoint(
        str(legacy_ckpt_path), caller_config, datastore
    )

    assert isinstance(restored, DeterministicForecastingModule)
    assert restored.hparams.config == caller_config
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)

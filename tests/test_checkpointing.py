# Standard library
import copy
from argparse import Namespace
from pathlib import Path

# Third-party
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

# First-party
from neural_lam import api, train_model
from neural_lam import config as nlconfig
from tests.dummy_datastore import DummyDatastore


class TinyModule(pl.LightningModule):
    """Small module to exercise checkpoint callbacks quickly in CI."""

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def forward(self, x):
        return self.layer(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return torch.nn.functional.mse_loss(self(x), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


@pytest.mark.requires_training
def test_last_checkpoint_saved_without_validation(tmp_path):
    """The rescue (`last`) checkpoint is written at train-epoch end even
    when validation is skipped entirely, which is the whole point of
    decoupling the two callbacks - an HPC job that crashes or times out
    between validations should still have a recent snapshot to resume from.
    """
    train_loader = DataLoader(
        TensorDataset(torch.randn(8, 1), torch.randn(8, 1)), batch_size=2
    )

    ckpt_dir = Path(tmp_path) / "checkpoints"
    val_checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="min_val_loss",
        monitor="val_mean_loss",
        mode="min",
        save_top_k=1,
        save_on_train_epoch_end=False,
    )
    latest_checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="last",
        monitor=None,
        save_top_k=1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
        enable_version_counter=False,
    )

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_model_summary=False,
        callbacks=[val_checkpoint, latest_checkpoint],
        limit_val_batches=0,
    )
    trainer.fit(TinyModule(), train_dataloaders=train_loader)

    assert (ckpt_dir / "last.ckpt").exists()


SAVED_LR = 1e-3


class StartRecorder(pl.Callback):
    """Keep a copy of the state the first training step starts from."""

    def on_train_start(self, trainer, pl_module):
        self.epoch = trainer.current_epoch
        self.global_step = trainer.global_step
        self.weights = copy.deepcopy(pl_module.state_dict())
        self.optimizer = copy.deepcopy(trainer.optimizers[0].state_dict())
        self.hparams = pl_module.hparams


@pytest.fixture
def start(monkeypatch):
    """Recorder attached to every trainer that ``fit`` creates."""
    recorder = StartRecorder()
    trainer_class = pl.Trainer

    def build_trainer(*args, callbacks, **kwargs):
        return trainer_class(*args, callbacks=[*callbacks, recorder], **kwargs)

    monkeypatch.setattr(train_model.pl, "Trainer", build_trainer)
    return recorder


def _train(datastore_and_config, runs_root, name, **kwargs):
    datastore, config = datastore_and_config
    settings = dict(
        model="graph_lam",
        graph="1level",
        hidden_dim=4,
        processor_layers=1,
        batch_size=2,
        num_workers=0,
        num_sanity_val_steps=0,
        ar_steps_eval=1,
        val_steps_to_log=[1],
        lr=SAVED_LR,
    )
    settings.update(kwargs)
    return api.train(
        datastore=datastore,
        config=config,
        runs_root=str(runs_root),
        logger_run_name=name,
        **settings,
    )


@pytest.fixture(scope="module")
def datastore_and_config():
    datastore = DummyDatastore(n_grid_points=100, n_timesteps=10)
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=str(datastore.root_path)
            )
        }
    )
    api.create_graph(datastore=datastore, name="1level", archetype="keisler")
    return datastore, config


@pytest.fixture(scope="module")
def saved_runs(datastore_and_config, tmp_path_factory):
    """Last checkpoint after two epochs of training, for each model."""
    runs_root = tmp_path_factory.mktemp("saved")
    return {
        model: _train(
            datastore_and_config, runs_root, model, model=model, epochs=2
        ).checkpoint_dir
        / "last.ckpt"
        for model in ("graph_lam", "graph_efm_ms")
    }


def _assert_same_weights(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("model", ["graph_lam", "graph_efm_ms"])
def test_load_starts_new_run_from_saved_weights(
    datastore_and_config, saved_runs, start, tmp_path, model
):
    """--load alone takes the weights from the checkpoint and nothing else.

    The number of epochs equals the number already trained, so nothing would
    be trained if the epoch counter was restored.
    """
    saved = torch.load(saved_runs[model], weights_only=False)
    run = _train(
        datastore_and_config,
        tmp_path,
        "new",
        model=model,
        load=str(saved_runs[model]),
        epochs=2,
        lr=5e-4,
        val_steps_to_log=[],
        loss="mae",
    )

    _assert_same_weights(start.weights, saved["state_dict"])
    assert (start.epoch, start.global_step) == (0, 0)
    assert start.optimizer["state"] == {}
    assert start.optimizer["param_groups"][0]["lr"] == 5e-4
    # Settings come from the new run, not from the checkpoint
    assert start.hparams.lr == 5e-4
    assert start.hparams.val_steps_to_log == []
    assert start.hparams.args.loss == "mae"

    last = torch.load(run.checkpoint_dir / "last.ckpt", weights_only=False)
    assert last["global_step"] == saved["global_step"]
    assert run.checkpoint_path.parent == run.checkpoint_dir


@pytest.mark.parametrize("model", ["graph_lam", "graph_efm_ms"])
def test_load_training_state_resumes_run(
    datastore_and_config, saved_runs, start, tmp_path, model
):
    """--load_training_state continues from where the checkpoint was saved."""
    saved = torch.load(saved_runs[model], weights_only=False)
    run = _train(
        datastore_and_config,
        tmp_path,
        "resumed",
        model=model,
        load=str(saved_runs[model]),
        load_training_state=True,
        epochs=3,
        lr=5e-4,
    )

    _assert_same_weights(start.weights, saved["state_dict"])
    assert (start.epoch, start.global_step) == (2, saved["global_step"])
    saved_optimizer = saved["optimizer_states"][0]
    assert start.optimizer["param_groups"] == saved_optimizer["param_groups"]
    assert start.optimizer["param_groups"][0]["lr"] == SAVED_LR
    assert start.optimizer["state"].keys() == saved_optimizer["state"].keys()
    for index, state in saved_optimizer["state"].items():
        _assert_same_weights(start.optimizer["state"][index], state)

    last = torch.load(run.checkpoint_dir / "last.ckpt", weights_only=False)
    assert last["global_step"] == saved["global_step"] * 3 // 2
    assert run.checkpoint_path.parent == run.checkpoint_dir


@pytest.mark.parametrize(
    "epochs,expected", [(3, "last.ckpt"), (2, None)], ids=["trained", "done"]
)
def test_resumed_run_does_not_return_previous_checkpoint(
    datastore_and_config, saved_runs, tmp_path, epochs, expected
):
    """Without a new validation, the best checkpoint is still the old one."""
    run = _train(
        datastore_and_config,
        tmp_path,
        "resumed",
        load=str(saved_runs["graph_lam"]),
        load_training_state=True,
        epochs=epochs,
        val_interval=4,
    )

    assert run.checkpoint_path == (expected and run.checkpoint_dir / expected)


@pytest.mark.parametrize("best_deleted", [False, True])
def test_resume_in_same_directory(datastore_and_config, tmp_path, best_deleted):
    """The best checkpoint so far is kept, or replaced by the last if gone."""
    first = _train(datastore_and_config, tmp_path, "run", epochs=1)
    assert first.checkpoint_path.name == "min_val_loss.ckpt"
    last = first.checkpoint_dir / "last.ckpt"
    saved = torch.load(last, weights_only=False)

    # No validation loss can be below -1, so the next one is always worse
    (best_state,) = (
        state
        for state in saved["callbacks"].values()
        if state.get("monitor") == "val_mean_loss"
    )
    best_state["best_k_models"] = {
        path: torch.tensor(-1.0) for path in best_state["best_k_models"]
    }
    torch.save(saved, last)
    if best_deleted:
        first.checkpoint_path.unlink()

    second = _train(
        datastore_and_config,
        tmp_path,
        "run",
        load=str(last),
        load_training_state=True,
        epochs=2,
    )

    resumed = torch.load(last, weights_only=False)
    assert resumed["global_step"] == 2 * saved["global_step"]
    assert second.checkpoint_path == (
        last if best_deleted else first.checkpoint_path
    )
    assert [path.name for path in first.checkpoint_dir.glob("min_val*")] == (
        [] if best_deleted else ["min_val_loss.ckpt"]
    )


def test_load_pre_refactor_checkpoint(
    datastore_and_config, saved_runs, start, tmp_path
):
    """Weights saved by the old ``ARModel`` can be loaded for a new run."""
    saved = torch.load(saved_runs["graph_lam"], weights_only=False)
    old = dict(saved)
    old["state_dict"] = {
        name.removeprefix("forecaster.predictor.")
        .removeprefix("forecaster.")
        .replace("encoding_grid_mlp", "g2m_gnn.grid_mlp"): value
        for name, value in saved["state_dict"].items()
    }
    old["hyper_parameters"] = {
        "args": Namespace(lr=0.1, loss="wmse", restore_opt=True),
        "restore_opt": True,
    }
    old_path = tmp_path / "old.ckpt"
    torch.save(old, old_path)

    _train(datastore_and_config, tmp_path, "new", load=str(old_path), epochs=1)

    _assert_same_weights(start.weights, saved["state_dict"])
    assert start.hparams.lr == SAVED_LR


def test_load_training_state_requires_load():
    """There is nothing to resume without a checkpoint."""
    with pytest.raises(ValueError, match="Set --load"):
        api.train(config_path="unused.yaml", load_training_state=True)

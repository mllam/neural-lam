# Standard library
import warnings
from pathlib import Path

# Third-party
import pytest
import pytorch_lightning as pl
import torch

# First-party
from neural_lam import config as nlconfig
from neural_lam.create_graph_with_wmg import create_graph_from_datastore
from neural_lam.datastore import DATASTORES
from neural_lam.models import (
    DeterministicARForecaster,
    DeterministicForecastingModule,
    GraphLAM,
    ProbabilisticForecastingModule,
    StepPredictor,
)
from neural_lam.weather_dataset import WeatherDataModule
from tests.conftest import (
    init_datastore_boundary_example,
    init_datastore_example,
)
from tests.dummy_datastore import DummyDatastore, set_framed_boundary
from tests.test_probabilistic_forecaster import (
    ConcreteProbabilisticARForecaster,
    NoisyStepPredictor,
)

# Model architecture defaults for tests
GRAPH = "1level"
HIDDEN_DIM = 4
HIDDEN_LAYERS = 1
PROCESSOR_LAYERS = 2
MESH_AGGR = "sum"
NUM_PAST_FORCING_STEPS = 1
NUM_FUTURE_FORCING_STEPS = 1


def build_trainer(sanity_check=False):
    """Build a one-epoch trainer on whatever devices are available."""
    if torch.cuda.is_available():
        device_name = "cuda"
        torch.set_float32_matmul_precision(
            "high"
        )  # Allows using Tensor Cores on A100s

        if torch.cuda.device_count() < 2:
            warnings.warn(
                "Running test suite on a single CUDA device. "
                "Multi-device testing still required.",
                UserWarning,
            )

    else:
        device_name = "cpu"

    trainer = pl.Trainer(
        max_epochs=1,
        deterministic=True,
        accelerator=device_name,
        # Dynamically allocate devices
        # to support single-GPU machines
        devices=2 if torch.cuda.device_count() >= 2 else 1,
        log_every_n_steps=1,
        # use `detect_anomaly` to ensure that we don't have NaNs popping up
        # during training
        detect_anomaly=True,
        limit_train_batches=2,
        limit_val_batches=2,
        num_sanity_val_steps=2 if sanity_check else 0,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
    )
    return trainer


def build_data_module(datastore, datastore_boundary=None):
    """Build the data module the training tests train and validate on."""
    return WeatherDataModule(
        datastore=datastore,
        datastore_boundary=datastore_boundary,
        ar_steps_train=3,
        ar_steps_eval=5,
        batch_size=2,
        num_workers=0,
        num_past_forcing_steps=NUM_PAST_FORCING_STEPS,
        num_future_forcing_steps=NUM_FUTURE_FORCING_STEPS,
    )


def build_config(datastore):
    """Build a default config pointing at the given datastore."""
    return nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=datastore.root_path
            )
        }
    )


def run_simple_training(
    datastore,
    set_output_std,
    sanity_check=False,
    metrics_watch=None,
    var_leads_metrics_watch=None,
    datastore_boundary=None,
):
    """
    Run one epoch of a simple model training setup using the given datastore.

    Parameters
    ----------
    datastore : BaseDatastore
        Datastore to load data from for training
    set_output_std : bool
        If --output_std should be set during training
    sanity_check : bool, default False
        Whether to run Lightning's sanity validation steps before training.
    datastore_boundary : BaseDatastore, optional
        Boundary datastore to load boundary forcing from during training
    """
    if metrics_watch is None:
        metrics_watch = []
    if var_leads_metrics_watch is None:
        var_leads_metrics_watch = {}

    trainer = build_trainer(sanity_check=sanity_check)

    graph_name = "1level"

    graph_dir_path = Path(datastore.root_path) / "graph" / graph_name

    if not graph_dir_path.exists():
        create_graph_from_datastore(
            datastore=datastore,
            output_root_path=str(graph_dir_path),
            archetype="keisler",
        )

    data_module = build_data_module(datastore, datastore_boundary)

    config = build_config(datastore)

    # Build predictor and forecaster externally, then inject into
    # DeterministicForecastingModule
    # First-party
    from neural_lam.models import MODELS, DeterministicARForecaster

    predictor_class = MODELS["graph_lam"]
    predictor = predictor_class(
        datastore=datastore,
        graph_name=graph_name,
        hidden_dim=HIDDEN_DIM,
        hidden_layers=HIDDEN_LAYERS,
        processor_layers=PROCESSOR_LAYERS,
        mesh_aggr=MESH_AGGR,
        num_past_forcing_steps=NUM_PAST_FORCING_STEPS,
        num_future_forcing_steps=NUM_FUTURE_FORCING_STEPS,
        output_std=set_output_std,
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
        datastore_boundary=datastore_boundary,
        lr=1.0e-3,
        restore_opt=False,
        n_example_pred=1,
        val_steps_to_log=[1, 3],
        metrics_watch=metrics_watch,
        var_leads_metrics_watch=var_leads_metrics_watch,
    )
    trainer.fit(model=model, datamodule=data_module)


@pytest.mark.requires_training
@pytest.mark.parametrize("datastore_name", DATASTORES.keys())
def test_training(datastore_name):
    datastore = init_datastore_example(datastore_name)

    if not datastore.is_on_rectilinear_grid:
        pytest.skip(
            f"Skipping test for {datastore_name} as "
            f"it is not a rectilinear grid datastore."
        )

    run_simple_training(
        datastore,
        set_output_std=False,
        # the sanity loop is the validation that already runs for every
        # datastore after the train batches, minus the logging
        sanity_check=datastore_name == DummyDatastore.SHORT_NAME,
    )


@pytest.mark.requires_training
@pytest.mark.requires_real_data
def test_training_output_std():
    datastore = init_datastore_example("mdp")  # Test only with mdp datastore
    run_simple_training(datastore, set_output_std=True)


@pytest.mark.requires_training
@pytest.mark.requires_real_data
def test_ensemble_training():
    """Run one epoch through ProbabilisticForecastingModule.

    There is no concrete ensemble model in the repo yet, so this trains the
    mock forecaster the ensemble unit tests use, exercising the training
    step, the ensemble validation step and the epoch-end aggregation of the
    ensemble metrics.
    """
    datastore = init_datastore_example("mdp")  # Test only with mdp datastore
    config = build_config(datastore)

    predictor = NoisyStepPredictor(datastore=datastore, output_std=False)
    forecaster = ConcreteProbabilisticARForecaster(
        predictor, datastore, config=config, train_num_members=2
    )
    model = ProbabilisticForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        eval_ensemble_size=2,
        lr=1.0e-3,
    )

    trainer = build_trainer()
    trainer.fit(model=model, datamodule=build_data_module(datastore))

    # Both loops reported the forecaster's objective. The ensemble metrics
    # are logged as figures rather than scalars, so they show up here only
    # by their aggregation having run without error.
    logged = trainer.callback_metrics
    assert torch.isfinite(logged["train_loss"])
    assert torch.isfinite(logged["val_mean_loss"])


@pytest.mark.requires_training
@pytest.mark.requires_real_data
def test_training_with_boundary():
    """One epoch of training with a boundary datastore."""
    datastore = init_datastore_example("mdp")
    datastore_boundary = init_datastore_boundary_example("mdp")
    run_simple_training(
        datastore,
        set_output_std=False,
        datastore_boundary=datastore_boundary,
    )


def test_all_gather_cat_single_device():
    """
    Test that all_gather_cat preserves tensor shape on single-device runs.
    On a single device, all_gather returns the tensor unchanged (no new
    leading dim), so all_gather_cat should not flatten any existing dims.
    """

    class MockModule:
        """Minimal object with mocked single-device all_gather."""

        def all_gather(self, tensor_to_gather, sync_grads=False):
            # Single-device behavior: return tensor unchanged
            return tensor_to_gather

    module = MockModule()
    # Bind the real DeterministicForecastingModule.all_gather_cat to our mock
    get_fn = DeterministicForecastingModule.all_gather_cat.__get__
    module.all_gather_cat = get_fn(module, MockModule)  # type: ignore

    # Simulate a 3D metric tensor: (N_eval, pred_steps, d_f)
    tensor = torch.randn(4, 3, 5)
    result = module.all_gather_cat(tensor)  # type: ignore

    # On single device, shape must be preserved
    assert result.shape == tensor.shape, (
        f"all_gather_cat changed shape on single device: "
        f"{tensor.shape} -> {result.shape}"
    )
    assert torch.equal(result, tensor)


def test_all_gather_cat_multi_device_simulation():
    """
    Test that all_gather_cat correctly flattens when all_gather adds a
    leading dimension (simulating multi-device behavior).
    """

    class MockModule:
        """Object with mocked multi-device all_gather."""

        def all_gather(self, tensor, sync_grads=False):
            # Simulate 2-GPU all_gather: prepend a dim of size 2
            return torch.stack([tensor, tensor], dim=0)

    module = MockModule()
    # Bind the real DeterministicForecastingModule.all_gather_cat to our mock
    get_fn = DeterministicForecastingModule.all_gather_cat.__get__
    module.all_gather_cat = get_fn(module, MockModule)  # type: ignore

    tensor = torch.randn(4, 3, 5)  # (N_eval, pred_steps, d_f)
    result = module.all_gather_cat(tensor)  # type: ignore

    # Should flatten (2, 4, 3, 5) -> (8, 3, 5)
    assert result.shape == (
        8,
        3,
        5,
    ), f"all_gather_cat wrong shape on multi-device: {result.shape}"
    # Validate values match expected concatenation along dim 0
    expected = torch.cat([tensor, tensor], dim=0)
    assert torch.equal(result, expected), (
        "all_gather_cat produced incorrectly ordered/combined values "
        "on multi-device simulation"
    )


def test_test_step_excludes_boundary_from_spatial_loss(tmp_path):
    """
    Regression test for issue #569.

    `test_step` built its spatial loss map over every grid node, while every
    other loss and metric call in the module restricts itself to the interior
    via `interior_mask_bool`. Boundary nodes therefore leaked into the plotted
    loss maps and into the saved `mean_spatial_loss.pt`.

    Run `trainer.test()` end to end on a datastore with a known boundary mask
    and check that the saved map is NaN on the boundary and finite inside.
    """
    # 20x20 is the smallest grid `create_graph_from_datastore` still builds a
    # `1level` mesh for.
    datastore = DummyDatastore(n_grid_points=400, n_timesteps=10)
    set_framed_boundary(datastore)

    graph_dir_path = Path(datastore.root_path) / "graph" / GRAPH
    if not graph_dir_path.exists():
        create_graph_from_datastore(
            datastore=datastore,
            output_root_path=str(graph_dir_path),
            archetype="keisler",
        )

    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME,
                config_path=datastore.root_path,
            )
        }
    )

    predictor = GraphLAM(
        datastore=datastore,
        graph_name=GRAPH,
        hidden_dim=HIDDEN_DIM,
        hidden_layers=HIDDEN_LAYERS,
        processor_layers=1,
        mesh_aggr=MESH_AGGR,
        num_past_forcing_steps=0,
        num_future_forcing_steps=0,
        output_std=False,
        output_clamping_lower=config.training.output_clamping.lower,
        output_clamping_upper=config.training.output_clamping.upper,
    )
    model = DeterministicForecastingModule(
        forecaster=DeterministicARForecaster(
            predictor, datastore, config=config, loss="mse"
        ),
        config=config,
        datastore=datastore,
        lr=1.0e-3,
        restore_opt=False,
        n_example_pred=0,  # skip example plotting, not what is under test
        val_steps_to_log=[1],
    )

    data_module = WeatherDataModule(
        datastore=datastore,
        ar_steps_train=1,
        ar_steps_eval=2,
        batch_size=1,
        num_workers=0,
        num_past_forcing_steps=0,
        num_future_forcing_steps=0,
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        logger=pl.loggers.CSVLogger(save_dir=str(tmp_path)),
        log_every_n_steps=1,
        enable_checkpointing=False,
    )
    trainer.test(model=model, datamodule=data_module)

    saved_path = Path(trainer.logger.save_dir) / "mean_spatial_loss.pt"
    assert saved_path.exists(), "test epoch did not save a spatial loss map"

    # (len(val_steps_to_log), num_grid_nodes)
    mean_spatial_loss = torch.load(saved_path, weights_only=True)
    assert mean_spatial_loss.shape == (1, datastore.num_grid_points)

    boundary = torch.tensor(datastore.boundary_mask.values, dtype=torch.bool)
    assert torch.isnan(mean_spatial_loss[:, boundary]).all(), (
        "boundary nodes must be excluded from the test spatial loss map, "
        "consistent with every other loss call in the module"
    )
    assert torch.isfinite(mean_spatial_loss[:, ~boundary]).all(), (
        "interior nodes must keep finite loss values"
    )


def test_early_stopping_config_validation():
    """Verify TrainRunConfig validation rules for early stopping."""
    # Defaults should not raise
    cfg = nlconfig.TrainRunConfig()
    assert not cfg.early_stopping
    assert cfg.early_stopping_patience == 10
    assert cfg.early_stopping_min_delta == 0.0
    assert cfg.early_stopping_monitor == "val_mean_loss"
    assert cfg.early_stopping_mode == "min"

    # Enabled with valid parameters
    nlconfig.TrainRunConfig(
        early_stopping=True,
        early_stopping_patience=5,
        early_stopping_min_delta=0.01,
        early_stopping_monitor="val_mean_loss",
        early_stopping_mode="max",
    )

    # Empty monitor
    with pytest.raises(
        ValueError, match="early_stopping_monitor must be a non-empty string."
    ):
        nlconfig.TrainRunConfig(early_stopping=True, early_stopping_monitor="")

    with pytest.raises(
        ValueError, match="early_stopping_monitor must be a non-empty string."
    ):
        nlconfig.TrainRunConfig(
            early_stopping=True, early_stopping_monitor="   "
        )

    # Invalid patience
    with pytest.raises(
        ValueError, match="early_stopping_patience must be at least 1"
    ):
        nlconfig.TrainRunConfig(early_stopping=True, early_stopping_patience=0)

    with pytest.raises(
        ValueError, match="early_stopping_patience must be at least 1"
    ):
        nlconfig.TrainRunConfig(early_stopping=True, early_stopping_patience=-1)

    # Invalid min_delta (negative finite, nan, inf, -inf)
    for invalid_delta in (
        -0.1,
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ):
        with pytest.raises(
            ValueError,
            match="early_stopping_min_delta must be a finite non-negative",
        ):
            nlconfig.TrainRunConfig(
                early_stopping=True, early_stopping_min_delta=invalid_delta
            )

    # Valid min_delta (zero and positive finite values)
    cfg_zero = nlconfig.TrainRunConfig(
        early_stopping=True, early_stopping_min_delta=0.0
    )
    assert cfg_zero.early_stopping_min_delta == 0.0

    cfg_pos = nlconfig.TrainRunConfig(
        early_stopping=True, early_stopping_min_delta=0.05
    )
    assert cfg_pos.early_stopping_min_delta == 0.05

    # Early stopping disabled preserves values without validation
    cfg_disabled = nlconfig.TrainRunConfig(
        early_stopping=False, early_stopping_min_delta=-1.0
    )
    assert cfg_disabled.early_stopping_min_delta == -1.0

    # Mutating values after construction is caught by validate()
    cfg_mutated = nlconfig.TrainRunConfig(early_stopping=False)
    cfg_mutated.early_stopping = True
    cfg_mutated.early_stopping_patience = 0
    with pytest.raises(
        ValueError, match="early_stopping_patience must be at least 1"
    ):
        cfg_mutated.validate()

    # Invalid mode
    with pytest.raises(
        ValueError, match="early_stopping_mode must be 'min' or 'max'"
    ):
        nlconfig.TrainRunConfig(
            early_stopping=True, early_stopping_mode="invalid"
        )


def test_early_stopping_cli_parsing():
    """Verify CLI parser parses and forwards early stopping arguments."""
    # First-party
    from neural_lam.train_model import build_parser

    parser = build_parser()

    # Defaults
    args = parser.parse_args(["--config_path", "dummy.yaml"])
    assert args.early_stopping is False
    assert args.early_stopping_patience == 10
    assert args.early_stopping_min_delta == 0.0
    assert args.early_stopping_monitor == "val_mean_loss"
    assert args.early_stopping_mode == "min"

    # Explicit flags
    args = parser.parse_args(
        [
            "--config_path",
            "dummy.yaml",
            "--early_stopping",
            "--early_stopping_patience",
            "5",
            "--early_stopping_min_delta",
            "0.05",
            "--early_stopping_monitor",
            "custom_val_loss",
            "--early_stopping_mode",
            "max",
        ]
    )
    assert args.early_stopping is True
    assert args.early_stopping_patience == 5
    assert args.early_stopping_min_delta == 0.05
    assert args.early_stopping_monitor == "custom_val_loss"
    assert args.early_stopping_mode == "max"

    # --no-early_stopping flag
    args = parser.parse_args(
        ["--config_path", "dummy.yaml", "--no-early_stopping"]
    )
    assert args.early_stopping is False


def test_early_stopping_callback_registration(monkeypatch, tmp_path):
    """
    Verify pl.callbacks.EarlyStopping is registered only when enabled
    and not in eval mode.
    """
    # First-party
    from neural_lam import train_model

    captured_callbacks = []

    class MockTrainer:
        def __init__(self, *args, callbacks=None, **kwargs):
            nonlocal captured_callbacks
            captured_callbacks = callbacks or []
            self.global_rank = 0

        def fit(self, *args, **kwargs):
            pass

        def test(self, *args, **kwargs):
            pass

    class DummyPredictor(StepPredictor):
        def __init__(self, datastore):
            super().__init__(datastore)
            self.param = torch.nn.Parameter(torch.zeros(1))

        def forward(self, prev_state, prev_prev_state, forcing):
            return prev_state + self.param * 0.0, None

    monkeypatch.setattr(pl, "Trainer", MockTrainer)
    monkeypatch.setattr(
        train_model.utils, "setup_training_logger", lambda **kwargs: None
    )
    monkeypatch.setattr(
        train_model.utils,
        "init_training_logger_metrics",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        train_model,
        "build_predictor",
        lambda *args, **kwargs: DummyPredictor(datastore),
    )

    datastore = DummyDatastore(n_grid_points=400, n_timesteps=10)
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME,
                config_path=datastore.root_path,
            )
        }
    )

    # 1. Disabled (default)
    train_config = nlconfig.TrainRunConfig(early_stopping=False)
    train_model.fit(
        model_config=nlconfig.ModelConfig(),
        train_config=train_config,
        data_config=nlconfig.DataConfig(),
        compute_config=nlconfig.ComputeConfig(devices=["auto"]),
        logging_config=nlconfig.LoggingConfig(runs_root=str(tmp_path)),
        config=config,
        datastore=datastore,
    )
    es_callbacks = [
        c
        for c in captured_callbacks
        if isinstance(c, pl.callbacks.EarlyStopping)
    ]
    assert len(es_callbacks) == 0
    ckpt_callbacks = [
        c
        for c in captured_callbacks
        if isinstance(c, pl.callbacks.ModelCheckpoint)
    ]
    assert {c.filename for c in ckpt_callbacks} == {"min_val_loss", "last"}

    # 2. Enabled
    train_config = nlconfig.TrainRunConfig(
        early_stopping=True,
        early_stopping_patience=7,
        early_stopping_min_delta=0.02,
        early_stopping_monitor="val_mean_loss",
        early_stopping_mode="min",
    )
    train_model.fit(
        model_config=nlconfig.ModelConfig(),
        train_config=train_config,
        data_config=nlconfig.DataConfig(),
        compute_config=nlconfig.ComputeConfig(devices=["auto"]),
        logging_config=nlconfig.LoggingConfig(runs_root=str(tmp_path)),
        config=config,
        datastore=datastore,
    )
    es_callbacks = [
        c
        for c in captured_callbacks
        if isinstance(c, pl.callbacks.EarlyStopping)
    ]
    assert len(es_callbacks) == 1
    assert es_callbacks[0].monitor == "val_mean_loss"
    assert es_callbacks[0].patience == 7
    assert abs(es_callbacks[0].min_delta) == 0.02
    assert es_callbacks[0].mode == "min"
    ckpt_callbacks = [
        c
        for c in captured_callbacks
        if isinstance(c, pl.callbacks.ModelCheckpoint)
    ]
    assert {c.filename for c in ckpt_callbacks} == {"min_val_loss", "last"}
    assert any(
        c.filename == "min_val_loss" and c.monitor == "val_mean_loss"
        for c in ckpt_callbacks
    )
    assert any(
        c.filename == "last" and c.monitor is None for c in ckpt_callbacks
    )

    # 3. Enabled but eval mode active
    train_config = nlconfig.TrainRunConfig(
        early_stopping=True,
        eval="test",
    )
    train_model.fit(
        model_config=nlconfig.ModelConfig(),
        train_config=train_config,
        data_config=nlconfig.DataConfig(),
        compute_config=nlconfig.ComputeConfig(devices=["auto"]),
        logging_config=nlconfig.LoggingConfig(runs_root=str(tmp_path)),
        config=config,
        datastore=datastore,
    )
    es_callbacks = [
        c
        for c in captured_callbacks
        if isinstance(c, pl.callbacks.EarlyStopping)
    ]
    assert len(es_callbacks) == 0


def _build_dummy_training_components():
    """Build deterministic dummy model, config, datastore, and datamodule."""
    datastore = DummyDatastore(n_grid_points=400, n_timesteps=10)
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME,
                config_path=str(datastore.root_path),
            )
        }
    )

    class TrainableDummyPredictor(StepPredictor):
        def __init__(self, ds):
            super().__init__(ds)
            self.param = torch.nn.Parameter(torch.zeros(1))

        def forward(self, prev_state, prev_prev_state, forcing):
            return prev_state + self.param * 0.0, None

    predictor = TrainableDummyPredictor(datastore)
    forecaster = DeterministicARForecaster(
        predictor=predictor,
        datastore=datastore,
        config=config,
        loss="mse",
    )
    model = DeterministicForecastingModule(
        forecaster=forecaster,
        config=config,
        datastore=datastore,
        lr=1.0e-3,
        n_example_pred=0,
        val_steps_to_log=[1],
    )
    data_module = WeatherDataModule(
        datastore=datastore,
        ar_steps_train=1,
        ar_steps_eval=1,
        batch_size=1,
        num_workers=0,
        num_past_forcing_steps=0,
        num_future_forcing_steps=0,
    )
    return datastore, config, predictor, model, data_module


def _extract_early_stopping_state(ckpt_path):
    """Return the serialized EarlyStopping state dict from a Lightning ckpt."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for key, state in ckpt.get("callbacks", {}).items():
        if key.startswith("EarlyStopping"):
            return state
    raise AssertionError(f"No EarlyStopping state found in {ckpt_path}")


@pytest.mark.requires_training
def test_early_stopping_terminates_training(tmp_path):
    """Verify early stopping halts training when validation loss plateaus."""
    _, _, _, model, data_module = _build_dummy_training_components()

    # Patience of 2 with 10 max epochs: should stop around epoch 3
    early_stopping_callback = pl.callbacks.EarlyStopping(
        monitor="val_mean_loss",
        patience=2,
        min_delta=0.0,
        mode="min",
    )

    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="cpu",
        devices=1,
        callbacks=[early_stopping_callback],
        check_val_every_n_epoch=1,
        logger=False,
        enable_checkpointing=False,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
    )

    trainer.fit(model=model, datamodule=data_module)
    assert trainer.current_epoch < 10, (
        "Early stopping failed to halt training: ran for "
        f"{trainer.current_epoch} epochs"
    )
    assert early_stopping_callback.stopped_epoch > 0


@pytest.mark.requires_training
def test_early_stopping_state_restored_from_checkpoint(tmp_path):
    """
    Verify that EarlyStopping callback state is serialized and restored
    across checkpoints through trainer.fit(..., ckpt_path=...).
    """
    # Import train_model so PyTorch safe_globals are registered without
    # using torch.serialization.safe_globals(), whose __exit__ strips
    # previously registered globals for subsequent tests.
    # First-party
    import neural_lam.train_model  # noqa: F401

    _, _, _, model, data_module = _build_dummy_training_components()

    # Phase 1: Train for 2 epochs with patience=4.
    # Non-improving constant loss increments wait_count to 1.
    ckpt_cb = pl.callbacks.ModelCheckpoint(
        dirpath=str(tmp_path),
        filename="test_ckpt",
        save_top_k=1,
        monitor=None,
    )
    es_original = pl.callbacks.EarlyStopping(
        monitor="val_mean_loss",
        patience=4,
        min_delta=0.0,
        mode="min",
    )
    trainer1 = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        callbacks=[ckpt_cb, es_original],
        check_val_every_n_epoch=1,
        logger=False,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
    )
    trainer1.fit(model=model, datamodule=data_module)

    assert es_original.wait_count == 1
    assert es_original.stopped_epoch == 0
    ckpt_path = ckpt_cb.best_model_path
    assert Path(ckpt_path).exists()

    # Phase 2: Resume training with new trainer and new EarlyStopping instance.
    # Setting max_epochs=5 provides exactly 3 remaining validation
    # opportunities (epochs 2, 3, 4).
    # - If state is restored: wait_count begins at 1 and increments
    #   1 -> 2 -> 3 -> 4, reaching patience=4 and halting early with
    #   stopped_epoch > 0.
    # - If state is NOT restored (reset to 0): wait_count would only reach 3
    #   and training would run through all 5 epochs without early stopping.
    es_resumed = pl.callbacks.EarlyStopping(
        monitor="val_mean_loss",
        patience=4,
        min_delta=0.0,
        mode="min",
    )
    trainer2 = pl.Trainer(
        max_epochs=5,
        accelerator="cpu",
        devices=1,
        callbacks=[es_resumed],
        check_val_every_n_epoch=1,
        logger=False,
        enable_checkpointing=False,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
    )

    trainer2.fit(model=model, datamodule=data_module, ckpt_path=ckpt_path)

    # Proves state was restored from checkpoint
    assert es_resumed.wait_count >= 4
    assert es_resumed.stopped_epoch > 0
    assert trainer2.should_stop is True


@pytest.mark.requires_training
def test_early_stopping_val_interval_counts_checks(monkeypatch, tmp_path):
    """
    Verify patience counts validation checks rather than epochs when
    val_interval > 1 through train_model.fit().
    """
    # First-party
    from neural_lam import train_model

    datastore, config, predictor, _, _ = _build_dummy_training_components()
    monkeypatch.setattr(
        train_model,
        "build_predictor",
        lambda *args, **kwargs: predictor,
    )

    # With val_interval=2 and patience=2:
    # val runs at epochs 1 (best), 3 (wait=1), 5 (wait=2 -> stop).
    run = train_model.fit(
        model_config=nlconfig.ModelConfig(),
        train_config=nlconfig.TrainRunConfig(
            epochs=10,
            batch_size=1,
            ar_steps_train=1,
            ar_steps_eval=1,
            loss="mse",
            val_interval=2,
            num_sanity_val_steps=0,
            val_steps_to_log=[1],
            n_example_pred=0,
            early_stopping=True,
            early_stopping_patience=2,
        ),
        data_config=nlconfig.DataConfig(
            num_past_forcing_steps=0,
            num_future_forcing_steps=0,
            num_workers=0,
        ),
        compute_config=nlconfig.ComputeConfig(devices=1),
        logging_config=nlconfig.LoggingConfig(
            runs_root=str(tmp_path),
            logger_run_name="es_val_interval",
        ),
        config=config,
        datastore=datastore,
    )

    last_ckpt = run.checkpoint_dir / "last.ckpt"
    assert last_ckpt.exists()
    es_state = _extract_early_stopping_state(last_ckpt)
    assert es_state["wait_count"] == 2
    assert es_state["stopped_epoch"] == 5


@pytest.mark.requires_training
def test_early_stopping_mode_max_and_min_delta(tmp_path):
    """Verify mode='max' and non-zero min_delta thresholds."""
    # Third-party
    from torch.utils.data import DataLoader, TensorDataset

    class SequenceMetricModule(pl.LightningModule):
        def __init__(self, scores):
            super().__init__()
            self.scores = scores
            self.layer = torch.nn.Linear(1, 1)
            self.val_call = 0

        def training_step(self, batch, batch_idx):
            x, y = batch
            return torch.nn.functional.mse_loss(self.layer(x), y)

        def validation_step(self, batch, batch_idx):
            score = self.scores[self.val_call]
            self.val_call += 1
            self.log("val_score", torch.tensor(score), on_epoch=True)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.0)

    loader = DataLoader(
        TensorDataset(torch.zeros(1, 1), torch.zeros(1, 1)), batch_size=1
    )
    # Epoch 0: 1.0 (baseline)
    # Epoch 1: 1.6 (+0.6 >= min_delta 0.5 -> improves, best=1.6, wait=0)
    # Epoch 2: 1.8 (+0.2 < 0.5 -> wait=1)
    # Epoch 3: 1.9 (+0.3 < 0.5 -> wait=2 == patience -> stops)
    module = SequenceMetricModule([1.0, 1.6, 1.8, 1.9, 2.0])
    es_cb = pl.callbacks.EarlyStopping(
        monitor="val_score",
        patience=2,
        min_delta=0.5,
        mode="max",
    )
    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="cpu",
        devices=1,
        callbacks=[es_cb],
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    assert es_cb.best_score.item() == pytest.approx(1.6)
    assert es_cb.wait_count == 2
    assert es_cb.stopped_epoch == 3
    assert trainer.should_stop is True


@pytest.mark.requires_training
def test_early_stopping_fit_and_resume_pipeline(monkeypatch, tmp_path):
    """
    Verify end-to-end early stopping, checkpoint preservation, and callback
    state restoration through train_model.fit(..., load=...).
    """
    # First-party
    from neural_lam import train_model

    datastore, config, predictor, _, _ = _build_dummy_training_components()
    monkeypatch.setattr(
        train_model,
        "build_predictor",
        lambda *args, **kwargs: predictor,
    )

    common_kwargs = dict(
        model_config=nlconfig.ModelConfig(),
        data_config=nlconfig.DataConfig(
            num_past_forcing_steps=0,
            num_future_forcing_steps=0,
            num_workers=0,
        ),
        compute_config=nlconfig.ComputeConfig(devices=1),
        config=config,
        datastore=datastore,
    )

    # Phase 1: Train for 2 epochs with patience=4 -> wait_count reaches 1
    run1 = train_model.fit(
        train_config=nlconfig.TrainRunConfig(
            epochs=2,
            batch_size=1,
            ar_steps_train=1,
            ar_steps_eval=1,
            loss="mse",
            val_interval=1,
            num_sanity_val_steps=0,
            val_steps_to_log=[1],
            n_example_pred=0,
            early_stopping=True,
            early_stopping_patience=4,
        ),
        logging_config=nlconfig.LoggingConfig(
            runs_root=str(tmp_path),
            logger_run_name="fit_phase1",
        ),
        **common_kwargs,
    )

    best_ckpt1 = run1.checkpoint_dir / "min_val_loss.ckpt"
    last_ckpt1 = run1.checkpoint_dir / "last.ckpt"
    assert best_ckpt1.exists()
    assert last_ckpt1.exists()
    assert run1.checkpoint_path == best_ckpt1
    state1 = _extract_early_stopping_state(last_ckpt1)
    assert state1["wait_count"] == 1
    assert state1["stopped_epoch"] == 0

    # Phase 2: Resume via load=last.ckpt with epochs=5 (3 remaining checks).
    # Only if wait_count=1 was restored can it reach patience=4 and stop.
    run2 = train_model.fit(
        train_config=nlconfig.TrainRunConfig(
            epochs=5,
            batch_size=1,
            ar_steps_train=1,
            ar_steps_eval=1,
            loss="mse",
            val_interval=1,
            num_sanity_val_steps=0,
            val_steps_to_log=[1],
            n_example_pred=0,
            load=str(last_ckpt1),
            early_stopping=True,
            early_stopping_patience=4,
        ),
        logging_config=nlconfig.LoggingConfig(
            runs_root=str(tmp_path),
            logger_run_name="fit_phase2",
        ),
        **common_kwargs,
    )

    best_ckpt2 = run2.checkpoint_dir / "min_val_loss.ckpt"
    last_ckpt2 = run2.checkpoint_dir / "last.ckpt"
    assert best_ckpt2.exists()
    assert last_ckpt2.exists()
    state2 = _extract_early_stopping_state(last_ckpt2)
    assert state2["wait_count"] == 4
    assert state2["stopped_epoch"] == 4

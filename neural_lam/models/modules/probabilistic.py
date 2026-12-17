"""Lightning module evaluating probabilistic forecasters."""

# Standard library
import warnings
from typing import Any

# Third-party
import torch

# Local
from ... import metrics
from ...config import NeuralLAMConfig
from ...datastore.base import BaseDatastore
from ..forecasters.probabilistic import BaseProbabilisticForecaster
from .base import BaseForecastingModule, Batch


class ProbabilisticForecastingModule(BaseForecastingModule):
    """
    Lightning module evaluating a forecaster by sampling an ensemble.

    Training is inherited unchanged from ``BaseForecastingModule``: the
    wrapped forecaster assembles its own training loss. Validation and
    testing are ensemble based instead of deterministic: an ensemble is
    sampled through ``forecaster.sample_ensemble`` and scored with
    ensemble-mean RMSE and fair CRPS per lead time and variable,
    with validation also reporting the forecaster's own objective. The
    module makes no assumption on how members are produced, only that
    repeated sampling is what an ensemble is made of.
    """

    # The wrapped forecaster's forward must sample, so that repeating it
    # yields an ensemble
    forecaster: BaseProbabilisticForecaster

    def __init__(
        self,
        forecaster: BaseProbabilisticForecaster,
        config: NeuralLAMConfig,
        datastore: BaseDatastore,
        *,
        eval_ensemble_size: int,
        datastore_boundary: BaseDatastore | None = None,
        lr: float = 1e-3,
        restore_opt: bool = False,
        n_example_pred: int = 1,
        create_gif: bool = False,
        val_steps_to_log: list[int] | None = None,
        train_steps_to_log: list[int] | None = None,
        metrics_watch: list[str] | None = None,
        var_leads_metrics_watch: dict[int, list[int]] | None = None,
        args: Any | None = None,
        pretrained_components: list[str] | None = None,
        target_args: Any | None = None,
        allow_missing_compatibility_metadata: bool = False,
        allow_incompatible_pretrained_behavior: bool = False,
    ) -> None:
        """
        Initialize the module and store the evaluation ensemble size.

        Parameters
        ----------
        forecaster : BaseProbabilisticForecaster
            The forecaster to evaluate. Its ``forward`` returns one sampled
            forecast; ``sample_ensemble`` draws the ensemble evaluated
            during validation and testing.
        config : NeuralLAMConfig
            Configuration object for the neural LAM model.
        datastore : BaseDatastore
            Datastore providing grid metadata and data access.
        eval_ensemble_size : int
            Number of ensemble members sampled during validation and
            testing. At least two are needed for fair CRPS;
            single-member evaluation reports only ensemble-mean error.
            Keyword-only and required.
        datastore_boundary : BaseDatastore, optional
            Boundary forcing datastore, used for its standardization
            statistics.
        lr : float, default 1e-3
            Learning rate for the optimizer.
        restore_opt : bool, default False
            Whether to restore optimizer state from checkpoint.
        n_example_pred : int, default 1
            Number of example predictions to plot during testing. Unused
            here, since ``test_step`` plots no examples.
        create_gif : bool, default False
            Whether to create GIFs of example predictions. Unused here, for
            the same reason.
        val_steps_to_log : list of int, optional
            Specific predicted steps to log during validation/testing.
            Unused here: nothing this module reports decomposes per step,
            since the ensemble metrics are logged for every step at once as
            heatmaps and the objective is a single scalar.
        train_steps_to_log : list of int, optional
            Specific predicted steps to log during training. Has no effect
            unless the forecaster's objective decomposes per step; see
            ``BaseForecastingModule.training_step``.
        metrics_watch : list of str, optional
            List of metrics to watch and log specifically.
        var_leads_metrics_watch : dict of {int: list of int}, optional
            Mapping from variable index to a list of predicted steps to log
            individually for the configured metrics.
        args : argparse.Namespace, optional
            Pre-refactor ``ARModel`` checkpoint hyperparameters; see
            ``BaseForecastingModule.__init__``.
        pretrained_components : list of str, optional
            Nested module paths, such as ``forecaster.predictor.processor``,
            to initialize from the checkpoint being loaded. This transient
            setting only acts when passed explicitly; it is not restored from
            the saved ``args`` namespace.
        target_args : argparse.Namespace, optional
            Target-run hyperparameters supplied separately during selective
            initialization; see ``BaseForecastingModule.__init__``.
        allow_missing_compatibility_metadata : bool, default False
            Whether selective initialization may proceed when a checkpoint
            predates compatibility metadata. Known mismatches remain errors.
        allow_incompatible_pretrained_behavior : bool, default False
            Whether selective initialization may proceed when known model
            execution settings differ. Graph mismatches remain errors.

        Raises
        ------
        ValueError
            If ``eval_ensemble_size`` is less than 1.
        """
        super().__init__(
            forecaster=forecaster,
            config=config,
            datastore=datastore,
            datastore_boundary=datastore_boundary,
            lr=lr,
            restore_opt=restore_opt,
            n_example_pred=n_example_pred,
            create_gif=create_gif,
            val_steps_to_log=val_steps_to_log,
            train_steps_to_log=train_steps_to_log,
            metrics_watch=metrics_watch,
            var_leads_metrics_watch=var_leads_metrics_watch,
            pretrained_components=pretrained_components,
            target_args=target_args,
            allow_missing_compatibility_metadata=(
                allow_missing_compatibility_metadata
            ),
            allow_incompatible_pretrained_behavior=(
                allow_incompatible_pretrained_behavior
            ),
            args=args,
        )
        if eval_ensemble_size < 1:
            raise ValueError(
                "eval_ensemble_size must be at least 1, "
                f"got {eval_ensemble_size}"
            )
        # The base class names the hyperparameters it knows about; this one
        # is ours, so record it here. A second call merges rather than
        # replaces, so both end up saved.
        self.save_hyperparameters({"eval_ensemble_size": eval_ensemble_size})
        self.eval_ensemble_size = eval_ensemble_size
        metric_names = ["ens_mse"]
        if eval_ensemble_size > 1:
            metric_names.append("crps_ens")
        self.val_metrics = {name: [] for name in metric_names}
        self.test_metrics = {name: [] for name in metric_names}

    def _ensemble_step(
        self,
        batch: Batch,
    ) -> dict[str, torch.Tensor]:
        """
        Score an ensemble with mean error and fair CRPS.

        Validation and testing share one sampled ensemble. Every metric is
        computed on interior nodes per lead time and variable. Fair CRPS
        requires at least two members; single-member evaluation reports
        only mean error. Epoch aggregation takes the square root of mean
        squared error after sample averaging and rescales both metrics
        to the variables' physical units.

        The forecaster's training objective is logged separately by
        _log_objective, since its sampling procedure may differ.

        Parameters
        ----------
        batch : tuple
            The batch of data.

        Returns
        -------
        dict[str, torch.Tensor]
            Per-variable metrics, each with shape
            (B, pred_steps, num_state_vars), for epoch-end aggregation.
        """
        init_states, target_states, forcing_features, _boundary, _ = batch
        ensemble, _ = self.forecaster.sample_ensemble(
            init_states,
            forcing_features,
            target_states,
            num_members=self.eval_ensemble_size,
        )
        ensemble_mean = ensemble.mean(dim=1)

        entry_mses = metrics.mse(
            ensemble_mean,
            target_states,
            mask=self.interior_mask_bool,
            sum_vars=False,
        )  # (B, pred_steps, num_state_vars)

        values = {"ens_mse": entry_mses}
        if self.eval_ensemble_size > 1:
            values["crps_ens"] = metrics.crps_ens_fair(
                ensemble,
                target_states,
                mask=self.interior_mask_bool,
                sum_vars=False,
            )
        return values

    def _log_objective(
        self,
        batch: Batch,
    ) -> None:
        """
        Log the forecaster's own training objective as ``val_mean_loss``.

        Named as ``DeterministicForecastingModule`` names it, so that
        ``ModelCheckpoint`` has a scalar to monitor. What that objective is
        stays entirely up to the forecaster, and it costs a forward pass of
        its own rather than being derived from the sampled ensemble, since
        the two need not agree on either the member count or the scoring
        rule. Validation only: nothing monitors the test phase, so paying
        that pass again there would buy nothing.

        Parameters
        ----------
        batch : tuple
            The batch of data.
        """
        init_states, target_states, forcing_features, _boundary, _ = batch
        batch_loss, loss_components = self.forecaster.compute_training_loss(
            init_states,
            forcing_features,
            target_states,
            interior_mask_bool=self.interior_mask_bool,
        )

        log_dict = {
            f"val_{name}": value for name, value in loss_components.items()
        }
        log_dict["val_mean_loss"] = batch_loss
        self.log_dict(
            log_dict,
            on_epoch=True,
            sync_dist=True,
            batch_size=init_states.shape[0],
        )

    def validation_step(
        self,
        batch: Batch,
        batch_idx: int,
    ) -> None:
        """
        Perform a single ensemble validation step.

        Logs the forecaster's objective as ``val_mean_loss``, scores the
        ensemble mean against the target states (see ``_ensemble_step``) and
        collects error and fair CRPS for epoch-end aggregation.

        Parameters
        ----------
        batch : tuple
            The batch of data.
        batch_idx : int
            The index of the batch.
        """
        # Note that we here do two forward passes: One for computing loss
        # and one for computing ensemble metrics. Required as computing loss
        # might not involve making a forecast the same way as during inference.
        self._log_objective(batch)
        for name, values in self._ensemble_step(batch).items():
            self.val_metrics[name].append(values)

    def test_step(
        self,
        batch: Batch,
        batch_idx: int,
    ) -> None:
        """
        Perform a single ensemble test step.

        Scores the ensemble mean against the target states (see
        ``_ensemble_step``) and collects error and fair CRPS for
        epoch-end aggregation.

        Parameters
        ----------
        batch : tuple
            The batch of data.
        batch_idx : int
            The index of the batch.
        """
        for name, values in self._ensemble_step(batch).items():
            self.test_metrics[name].append(values)

    def on_test_epoch_end(self) -> None:
        """
        Perform actions at the end of the test epoch.

        Aggregates the ensemble test metrics. Implements
        ``BaseForecastingModule.on_test_epoch_end`` without the spatial loss
        maps and example plots that ``DeterministicForecastingModule`` adds,
        since ``test_step`` here does not populate them.
        """
        self.aggregate_and_plot_metrics(self.test_metrics, prefix="test")

        metrics_watch = (
            self.hparams.metrics_watch  # ty: ignore[unresolved-attribute]
        )
        if self.trainer.is_global_zero and metrics_watch:
            unmatched = set(metrics_watch) - self.matched_metrics
            if unmatched:
                warnings.warn(
                    "The following metrics in --metrics_watch "
                    "were not found during test phase: "
                    f"{sorted(unmatched)}. Ensure the metric prefix "
                    "matches the evaluation mode (expected 'test_')."
                )

        self.matched_metrics = set()

        for metric_list in self.test_metrics.values():
            metric_list.clear()

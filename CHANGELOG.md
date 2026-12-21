# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [unreleased](https://github.com/mllam/neural-lam/compare/v0.7.0...HEAD)

### Added

- Add selective pretrained component initialization and freezing for GraphLAM
  transfer learning [\#856](https://github.com/mllam/neural-lam/pull/856)
  @Karvy-Singh
- Add Graph-EFM ensemble forecasting with variational training and CRPS
  [\#712](https://github.com/mllam/neural-lam/pull/712) @Sir-Sloth-The-Lazy

- Add deterministic and probabilistic forecaster/module interfaces with
  shared autoregressive unrolling and forecaster-owned training objectives.
  [\#700](https://github.com/mllam/neural-lam/pull/700) @Sir-Sloth-The-Lazy

- Add `--gradient_checkpointing` flag for autoregressive rollout gradient checkpointing in `DeterministicARForecaster`, reducing peak activation memory during training unrolls [\#807](https://github.com/mllam/neural-lam/pull/807) @Sharkyii

- Add the `hello_world_danra.py` marimo tutorial (prepare the DANRA example data, build a graph, train and evaluate `graph_lam` on CPU, all through `neural_lam.api`), executed at docs build time so the docs page shows its outputs; `train_model` now exits non-zero on errors (`@logger.catch(reraise=True)`) [\#577](https://github.com/mllam/neural-lam/pull/577) @Sharkyii

- Add a high-level programmatic Python API (`neural_lam.api`) exposing typed keyword-only `train`, `evaluate` and `create_graph` functions; `train` and `evaluate` return a `Run` handle with the run's checkpoint and plot paths. The training CLI now parses into the typed run config dataclasses (`ModelConfig`, `TrainRunConfig`, `DataConfig`, `ComputeConfig`, `LoggingConfig`) and calls the same `neural_lam.train_model.fit` [\#715](https://github.com/mllam/neural-lam/pull/715) @GiGiKoneti

- Add `PersistencePredictor` baseline model (`--model persistence`) that returns the previous state unchanged, enabling standard evaluation of a persistence baseline through the existing pipeline [\#677](https://github.com/mllam/neural-lam/pull/677) @GiGiKoneti

- Add optional boundary datastore support: `NeuralLAMConfig` now takes a named `datastores` dict. `WeatherDataset` loads boundary forcing from such a datastore and `__getitem__` returns a 5-tuple `(init_states, target_states, forcing, boundary, target_times)`. New CLI args `--num_past_boundary_steps` / `--num_future_boundary_steps` control the boundary forcing window. Expose `MDPDatastore`'s boundary-mask width as `n_boundary_points` on a `datastores.<name>` entry in `config.yaml`. New `is_on_rectilinear_grid` property to `BaseDatastore`, reporting whether a datastore's grid points form a complete 2D grid. [\#635](https://github.com/mllam/neural-lam/pull/635) @sadamov

- Add a Sphinx + `sphinx-autoapi` documentation site (intro, install, quickstart, auto-generated API reference) on `myst-parser` and `sphinx-book-theme`, published with GitHub Pages. Notebooks are now marimo `.py` files, exported to Markdown at docs build time [\#272](https://github.com/mllam/neural-lam/pull/272) @Mohit-Lakra

### Changed

- Require PyTorch Lightning 2.6.0 or newer and explicitly enable full loading
  only on trusted checkpoint calls, including training resume and evaluation
  [\#856](https://github.com/mllam/neural-lam/pull/856) @Karvy-Singh

- Rename the `InteractionNet` and `PropagationNet` parameter `input_dim` to
  `feature_dim` to reflect that it defines both input and output representation
  widths [\#864](https://github.com/mllam/neural-lam/pull/864) @Karvy-Singh

- Replace the single `datastore` config key with a named `datastores` mapping; a datastore's role now follows from the categories it provides, and existing configs must move their datastore under a named entry in `datastores:`. `BaseRegularGridDatastore` is removed and its members moved onto `BaseDatastore`, gated on the new `is_on_rectilinear_grid` property. Datastores on a rectilinear grid (complete 2D `x`/`y` grid, spacing need not be uniform) must set `is_on_rectilinear_grid = True` and implement `grid_shape_state`; the gated members raise `NotImplementedError` otherwise [\#635](https://github.com/mllam/neural-lam/pull/635) @sadamov

- Rename datastore property `grid_shape_state` to `rectilinear_grid_shape` [\#826](https://github.com/mllam/neural-lam/pull/826) @raaj-2222

### Fixed

- Create evaluation run directories even when no example predictions are
  requested, so metric plots can be saved
  [\#856](https://github.com/mllam/neural-lam/pull/856) @Karvy-Singh

- Fix `InteractionNet` and `PropagationNet` dimension mismatches when `hidden_dim` differs from `input_dim` [\#836](https://github.com/mllam/neural-lam/pull/836) @Karvy-Singh

- Raise a `ValueError` for `--val_interval` below 1 in `train_model.fit`; `0` previously crashed with a `ZeroDivisionError` inside Lightning after the model was built, and negative values were silently accepted [\#847](https://github.com/mllam/neural-lam/pull/847) @nikhil3495

- Fix CLI usage in the datastores guide: the `mllam_data_prep` commands passed the datastore config with a nonexistent `--config` flag instead of as a positional argument, and the `compute_standardization_stats` command passed it positionally instead of with `--datastore_config_path` [\#893](https://github.com/mllam/neural-lam/pull/893) @Ritwik389

- Fix shifted test spatial loss map titles and `spatial_loss_maps/loss_t{n}.pdf` filenames when `val_steps_to_log` contains steps outside the evaluation rollout [\#752](https://github.com/mllam/neural-lam/pull/752) @vikramsingh920

- Fix `WeatherDataset.__len__` undercounting samples by `num_future_forcing_steps` when a datastore has no forcing data, sometimes raising a spurious `ValueError` in `__init__` [\#735](https://github.com/mllam/neural-lam/pull/735) @AshNicolus

- Fix `MDPDatastore.boundary_mask` marking the entire domain as boundary instead of none when `n_boundary_points=0`, since `slice(n, -n)` is an empty selection (not the whole array) when `n == 0` [\#728](https://github.com/mllam/neural-lam/pull/728) @AshNicolus

- Fix `NpyFilesDatastoreMEPS` returning each analysis time once per ensemble member, which duplicated every sample `num_ensemble_members` times per epoch; the deduplication intended in [\#386](https://github.com/mllam/neural-lam/pull/386) had not landed [\#806](https://github.com/mllam/neural-lam/pull/806) @AshNicolus

- Fix `MDPDatastore` raising `KeyError` for `category="static"` when the datastore has no static data, instead of returning `None`/`[]` as documented and as `category="forcing"` already correctly does [\#733](https://github.com/mllam/neural-lam/pull/733) @AshNicolus

- Fix stale docstring in `CustomMLFlowLogger.log_image` documenting old `sys.exit(1)` behavior that was replaced with re-raise in [\#496](https://github.com/mllam/neural-lam/pull/496) [\#724](https://github.com/mllam/neural-lam/pull/724) @AshNicolus

- Raise a `ValueError` when only one of `metrics_watch` and `var_leads_metrics_watch` is set, instead of silently logging no watched metrics [\#785](https://github.com/mllam/neural-lam/pull/785) @KumarShivam1908

- Fix flux standardization statistics weighting for short final batches and exclude distributed padding samples [\#782](https://github.com/mllam/neural-lam/pull/782) @Karvy-Singh

- Fix `fractional_plot_bundle` docstring describing `fraction` as a denominator of the figure width, when it is a multiplier applied to both the width and the height [\#774](https://github.com/mllam/neural-lam/pull/774) @nikhil3495

### Maintenance

- Speed up the training tests by trimming Lightning Trainer and DataLoader overhead, and test the spawned DataLoader workers separately [\#812](https://github.com/mllam/neural-lam/pull/812) @Karvy-Singh

- Add automated PR claim check workflow (`pr-claim-check.yml`) and triage script to flag pull requests without a linked issue, competing PRs for the same issue, or unedited PR template placeholders [\#819](https://github.com/mllam/neural-lam/pull/819) @GiGiKoneti

- Fix the GPU CI job silently running on CPU: use an NVIDIA `g4dn.xlarge` cirun instance instead of the AMD `g4ad.xlarge`, install `--extra gpu-cu128` to match the runner's CUDA 12.2 driver, assert `torch.cuda.is_available()`, and run only the GPU-relevant tests there [\#802](https://github.com/mllam/neural-lam/pull/802) @varma1221

- Add a `lychee` pre-commit hook checking Markdown links and section anchors (config in `.github/lychee.toml`, run once per push in CI) and a PR-template reminder to update `CONTRIBUTING.md` / `AGENTS.md` [\#738](https://github.com/mllam/neural-lam/pull/738) @KumarShivam1908

- Add `requires_real_data` and `requires_training` pytest markers (the latter replaces `slow`), an automatic `quick` marker for tests needing neither, and build the dummy graph once in the plotting tests, so `pytest -m quick` gives a fast check; import mlflow lazily in `CustomMLFlowLogger` so plain `import neural_lam` no longer loads it. [\#750](https://github.com/mllam/neural-lam/pull/750) @KumarShivam1908

- Modernize linting and formatting toolchain by migrating `black`/`isort`/`flake8` to Ruff (with `ANN` rules enforcing type annotation coverage in `neural_lam/`) and adding `pyproject-fmt`, `python-check-blanket-noqa`, and `no-commit-to-branch` pre-commit hooks [\#614](https://github.com/mllam/neural-lam/pull/614) @Shivampal157

- Restructure the README as a concise front door with links into the docs, and move its detailed guides (install options, datastores, graph creation, training and evaluation, logging) into the docs site [\#808](https://github.com/mllam/neural-lam/pull/808) @tyrobro

- Rename remaining non-canonical dimension names (`d_*`, `N_*`, `M_*`) in shape annotations and docstrings to Dimension Glossary names [\#825](https://github.com/mllam/neural-lam/pull/825) @Omega-127

- Bump [`casperdcl/deploy-pypi`](https://github.com/casperdcl/deploy-pypi) from 2 to 3 [\#868](https://github.com/mllam/neural-lam/pull/868) @dependabot

- Bump [`actions/deploy-pages`](https://github.com/actions/deploy-pages) from 4 to 5 [\#866](https://github.com/mllam/neural-lam/pull/866) @dependabot

- Set up dependabot to keep GitHub Actions, pre-commit hooks and `uv.lock` up to date [\#718](https://github.com/mllam/neural-lam/pull/718) @observingClouds

- Bump `[astral-sh/setup-uv](https://github.com/astral-sh/setup-uv)` from 5 to 7 [#870](https://github.com/mllam/neural-lam/pull/870) @dependabot

- Bump `[actions/upload-artifact](https://github.com/actions/upload-artifact)` from 4 to 7 [#869](https://github.com/mllam/neural-lam/pull/869) @dependabot

- Bump `[actions/checkout](https://github.com/actions/checkout)` from 2 to 7 [#867](https://github.com/mllam/neural-lam/pull/867) @dependabot

## [v0.7.0](https://github.com/mllam/neural-lam/releases/tag/v0.7.0)

This release contains two major improvements to the codebase: splitting the monolithic `ARModel` into a modular `ForecasterModule` / `Forecaster` / `StepPredictor` hierarchy and adding graph creation through the weather-model-graphs package.
It also contains a number of smaller improvements, bug fixes and maintenance updates.

### Added

- Add latent encoder/decoder modules and the `GraphEFM` (hierarchical) / `GraphEFMMultiScale` (flat) step predictors for the Graph-EFM ensemble forecasting model. [\#648](https://github.com/mllam/neural-lam/pull/648) @Sir-Sloth-The-Lazy

- Add `neural_lam.create_graph_with_wmg` CLI which builds `keisler`, `graphcast` and `hierarchical` graphs with [weather-model-graphs](https://github.com/mllam/weather-model-graphs), deprecating `neural_lam.create_graph`. [\#596](https://github.com/mllam/neural-lam/pull/596) @prajwal-tech07

- Add `--num_sanity_val_steps` CLI argument to control sanity validation steps before training [\#694](https://github.com/mllam/neural-lam/pull/694)

- Add `--train_steps_to_log` CLI option to log training loss for individual unroll steps, and deduplicate common prediction and loss computation steps across loops [\#675](https://github.com/mllam/neural-lam/pull/675) @GiGiKoneti


- Add `PropagationNet` GNN layer that incentivises directional message
  propagation from sender to receiver nodes, and expose it alongside
  `InteractionNet` through four new CLI arguments (`--g2m_gnn_type`,
  `--m2g_gnn_type`, `--mesh_up_gnn_type`, `--mesh_down_gnn_type`) so
  each edge-type's GNN can be chosen independently. A `GNN_TYPES` registry
  and `get_gnn_class()` helper make it straightforward to register further
  GNN types in the future.
  [\#507](https://github.com/mllam/neural-lam/pull/507)
  @Sir-Sloth-The-Lazy

- Extend `BufferList.__getitem__` with slice and negative-index support (Python sequence semantics); out-of-bounds integer access raises `IndexError`. [\#472](https://github.com/mllam/neural-lam/pull/472) @sudhansu-24

- Split the training checkpoint setup into two callbacks: a validation-driven one that keeps the best `val_mean_loss` checkpoint (`min_val_loss.ckpt`) and a separate rescue callback that writes `last.ckpt` at every train-epoch end. Long HPC jobs that crash or time out between validation runs can resume from `last.ckpt` instead of losing all progress since the previous validation [\#250](https://github.com/mllam/neural-lam/pull/250) @Jayant-kernel

- Graph storage specification (`docs/graph_storage_spec.md`), PEP 723–compliant validator script (`docs/validate_graph.py`), and pre-commit hook keeping the spec in sync with the validator for the torch-tensors-on-disk graph format currently used in neural-lam [\#323](https://github.com/mllam/neural-lam/pull/323) @leifdenby

### Changed

- Move data normalization from CPU (`WeatherDataset`) to GPU
  (`BaseForecastingModule.on_after_batch_transfer`) for improved performance and
  multi-GPU compatibility. `WeatherDataset` / `WeatherDataModule` no longer
  take a `standardize` argument.
  [\#239](https://github.com/mllam/neural-lam/pull/239) @Sharkyii

- Split `ARModel` into `BaseForecastingModule`, `Forecaster` and
  `StepPredictor`, and reorganise `neural_lam.models` to mirror the new
  hierarchy (`forecasters/`, `step_predictors/`, `step_predictors/graph/`).
  Decouple `NeuralLAMConfig` from the predictor stack: `StepPredictor` and
  the graph-based predictors now take `output_clamping_lower` /
  `output_clamping_upper` dicts directly instead of the full config, so
  `NeuralLAMConfig` no longer propagates below `BaseForecastingModule`.
  [\#208](https://github.com/mllam/neural-lam/pull/208)
  @Sir-Sloth-The-Lazy

- Change metric heatmap (`plot_error_map`, now `plot_error_heatmap`) to use a
  shared cross-variable color scale instead of per-row normalization, add a
  colorbar, and scale figure size and font sizes with grid dimensions
  [\#376](https://github.com/mllam/neural-lam/pull/376)

- Consolidate all training/evaluation run outputs (checkpoints, logger files, plots) into a single `runs/<run-name>/` directory instead of scattering across `saved_models/`, `lightning_logs/`, `wandb/`, and `mlruns/` [\#580](https://github.com/mllam/neural-lam/pull/580) @sudhansu-24

### Fixed

- Raise `ValueError` instead of a bare `assert` when an `output_clamping` `lower` limit is not smaller than its `upper` limit in `StepPredictor.prepare_clamping_params`, so the check is no longer stripped under `python -O` [\#757](https://github.com/mllam/neural-lam/pull/757) @RudraDudhat2509

- Derive the `plot_error_heatmap` lead-time axis label from a full unit-name
  lookup instead of `time_step_unit[0]`, which rendered `minutes`,
  `milliseconds` and `microseconds` all as "m" and `unknown` as "u"; the
  label now reads e.g. "min" / "ms" and falls back to "steps" when no unit
  divides the step length evenly [\#743](https://github.com/mllam/neural-lam/pull/743) @nikhil3495

- Reject `step < 1` in `--train_steps_to_log`, `--val_steps_to_log`, and `--var_leads_metrics_watch` at CLI parse time, instead of silently logging the wrong step's loss via negative-index wraparound in `ForecasterModule._log_step_loss` [\#746](https://github.com/mllam/neural-lam/pull/746) @RudraDudhat2509

- Fix `compute_standardization_stats.py --distributed` silently keeping padded rows and dropping real ones when `len(dataset) % world_size != 0`. Padded rows are now masked out per rank before the gather. [\#748](https://github.com/mllam/neural-lam/pull/748) @nikhil3495

- Set `workers=True` in `seed_everything` to properly seed DataLoader workers, ensuring uncorrelated random states across processes when `num_workers > 0` [\#716](https://github.com/mllam/neural-lam/pull/716) @GiGiKoneti

- Fix `StepPredictor.forward` docstring stating the argument order backwards (`(X_{t-1}, X_t, forcing_t)` instead of `(X_t, X_{t-1}, forcing_t)`), contradicting its own per-parameter docs and signature [\#731](https://github.com/mllam/neural-lam/pull/731) @AshNicolus

- Fix `graph_lam` training and checkpoint reloads crashing on hierarchical-only GNN options, by routing both call sites through a `build_predictor` helper that only passes `mesh_up_gnn_type` / `mesh_down_gnn_type` to `BaseHiGraphModel` subclasses. [\#688](https://github.com/mllam/neural-lam/pull/688) @gitcommit90

- Build the training logger config from the public `datastore.config` accessor instead of the MDP-specific private `_config` attribute, so any datastore implementing `BaseDatastore` can be driven through the training entry point without raising `AttributeError` [\#723](https://github.com/mllam/neural-lam/pull/723) @zakirkg

- Exclude boundary nodes from the spatial loss maps computed in `test_step`, so the plotted loss maps and the saved `mean_spatial_loss.pt` cover the interior only, consistent with every other loss and metric call in `ForecasterModule` [\#720](https://github.com/mllam/neural-lam/pull/720) @RajdeepKushwaha5 @NoiceHax

- Fix `RuntimeError` in `HiLAMParallel` forward pass on hierarchical graphs by offsetting edge indices into the global mesh node index space [\#680](https://github.com/mllam/neural-lam/pull/680)

- Fix `IndexError` in HiLAM forward pass by offsetting grid nodes in `zero_index_g2m`/`zero_index_m2g` by the total mesh-node count across all levels [\#643](https://github.com/mllam/neural-lam/pull/643) @Sir-Sloth-The-Lazy

- Fix `AssertionError` in `aggregate_and_plot_metrics` when using `--metrics_watch` flags by using `isinstance` dispatch for figure vs scalar logging [\#303](https://github.com/mllam/neural-lam/pull/303) @AftAb-25

- Resolve `xarray` `FacetGrid` `DeprecationWarning` in `plot_example.py` by using a compatibility shim [\#482](https://github.com/mllam/neural-lam/pull/482) @sohampatil01-svg

- Fix missing space in `loss_weighting.py` error message f-string concatenation that produced "featurein" instead of "feature in" [\#573](https://github.com/mllam/neural-lam/pull/573) @RajdeepKushwaha5

- Add missing bounds check in `test_step` to prevent `IndexError` when `val_steps_to_log` exceeds prediction steps [\#220](https://github.com/mllam/neural-lam/pull/220) @santhil-cyber

- Fix `IndexError` in distributed flux stats gathering and silent diff stats shape corruption in `compute_standardization_stats.py` when running with `--distributed` and `world_size > 1` [\#411](https://github.com/mllam/neural-lam/pull/411) @RajdeepKushwaha5

- Raise `ValueError` for unsupported `--logger` values in `setup_training_logger`, preventing a misleading `UnboundLocalError` on misconfigured logger types [\#463](https://github.com/mllam/neural-lam/pull/463) @Ritinikhil

- Fix image overwriting in `plot_examples` for non-Wandb loggers by including the example index in the log key (the previous logic had the two branches inverted relative to its own comment) [\#205](https://github.com/mllam/neural-lam/pull/205) @Shristi-Goel

- Close the `PIL.Image` file handle and delete the temporary `.png` after upload in `CustomMLFlowLogger.log_image`, fixing a resource leak and temp-file accumulation in CWD; replace `sys.exit(1)` on `NoCredentialsError` with a re-raise so callers can handle the failure [\#496](https://github.com/mllam/neural-lam/pull/496) @Zrahay

- Reset `plotted_examples` and clear `test_metrics` at the end of `on_test_epoch_end` so repeated `trainer.test()` calls on the same model instance regenerate example plots and start from a clean metric slate instead of silently skipping plots and accumulating tensors [\#437](https://github.com/mllam/neural-lam/pull/437) @RajdeepKushwaha5

- Default the matplotlib backend to `Agg` to prevent `RuntimeError: main thread is not in main loop` in headless or multi-threaded contexts, without overriding a user-set `MPLBACKEND` [\#277](https://github.com/mllam/neural-lam/pull/277) @sahilkr31

- Log every figure passed to `CustomMLFlowLogger.log_image` instead of silently dropping all but the first, using per-figure indexed keys (`{key}_{i}`) when more than one is supplied [\#499](https://github.com/mllam/neural-lam/pull/499) @Raj-Taware

- Validate `--var_leads_metrics_watch` variable indices against the datastore in `train_model.py` so an out-of-range index raises a clear CLI error immediately, instead of an `IndexError` deep in the first validation epoch after potentially hours of training [\#306](https://github.com/mllam/neural-lam/pull/306) @Ayushhgit

- Fix `WeatherDataset.__len__` off-by-one in analysis mode (was undercounting by 1 sample), include `num_past_forcing_steps` in the forecast-mode minimum-horizon check, validate forcing-side forecast horizon when forcing is present, and use `min(n_state, n_forcing)` when both are present in analysis mode; raise `IndexError` for out-of-range indices in `WeatherDataset.__getitem__` (with Python-style negative indexing support) [\#312](https://github.com/mllam/neural-lam/pull/312) @kshirajahere

### Maintenance

- Cache the mdp example input data in CI with fsspec `simplecache`, so the DANRA inputs are no longer downloaded on every run [\#751](https://github.com/mllam/neural-lam/pull/751) @KumarShivam1908

- Use the combined `actions/cache` step for the meps test-data cache in CI, so a PR that restores the existing cache no longer saves a duplicate copy under its own branch [\#754](https://github.com/mllam/neural-lam/pull/754) @KumarShivam1908

- Rename the `d_mesh_static` mesh-node static-feature dimension to `num_mesh_static_vars` in comments and docstrings, matching the canonical `num_*` naming. [\#695](https://github.com/mllam/neural-lam/pull/695) @uttam12331

- Add 100% type-hint coverage across `neural_lam/`, align all type annotations with PEP 585 and PEP 604, and adopt `ty` (astral-sh) for type checking [\#673](https://github.com/mllam/neural-lam/pull/673) @GiGiKoneti

- Add a root `CONTRIBUTING.md` walking a new contributor from fork to merged PR (issue triage, environment setup pointing at the README install section, pre-commit, code standards, the exact local test command CI runs, PR template / CHANGELOG expectations, monthly dev-meeting pointer, Slack + issues for help), and trim `AGENTS.md` and the README "Development and Contributing" section down to pointers at it [\#407](https://github.com/mllam/neural-lam/pull/407) @ANANYA542

- Split the monolithic `neural_lam/utils.py` into a `neural_lam/utils/` package with one module per concern (`buffer_list`, `graph`, `networks`, `plot`, `logging`, `tensor`, `time`); `utils/__init__.py` re-exports the full public API so existing imports are unaffected. Pure code movement, no behavioural change. [\#682](https://github.com/mllam/neural-lam/pull/682) @Sir-Sloth-The-Lazy

- Add comprehensive type hints to GraphLAM in `neural_lam/models/step_predictors/graph/graph_lam.py` [\#669](https://github.com/mllam/neural-lam/pull/669) @GiGiKoneti

- Add comprehensive type hints to ARForecaster in `neural_lam/models/forecasters/autoregressive.py` [\#663](https://github.com/mllam/neural-lam/pull/663) @GiGiKoneti

- Add comprehensive type hints to StepPredictor in `neural_lam/models/step_predictors/base.py` [\#665](https://github.com/mllam/neural-lam/pull/665) @GiGiKoneti

- Add comprehensive type hints to BaseGraphModel in `neural_lam/models/step_predictors/graph/base.py` [\#667](https://github.com/mllam/neural-lam/pull/667) @GiGiKoneti

- Establish 100% docstring coverage across `neural_lam/` via an `interrogate` pre-commit hook, add a Dimension Glossary to the README for canonical tensor-shape names, and rewrite public docstrings in NumPy style to serve as the entry point for the autoapi pipeline ([\#196](https://github.com/mllam/neural-lam/issues/196) / [\#272](https://github.com/mllam/neural-lam/issues/272)). [\#252](https://github.com/mllam/neural-lam/pull/252) @Mohit-Lakra

- Register a `slow` pytest marker and apply it to `test_training` and `test_training_output_std` so contributors can skip long-running training tests during local iteration via `pytest -m "not slow"`. [\#651](https://github.com/mllam/neural-lam/pull/651) @sadamov

- Add a short README pointer to [\#163](https://github.com/mllam/neural-lam/issues/163) for DGX Spark / PyTorch container compatibility notes, so users hitting `torch_scatter` errors know where to find the known-working / known-failing combos [\#266](https://github.com/mllam/neural-lam/pull/266) @Jayant-kernel

- Group the existing Neural-LAM citation papers in the README under a `### Core Neural-LAM Publications` subheading for clearer structure [\#633](https://github.com/mllam/neural-lam/pull/633) @HetaviM29

- Add unit tests for `inverse_softplus` covering roundtrip identity (parametrized over `beta`), near-zero clamping, and above-threshold linear passthrough [\#419](https://github.com/mllam/neural-lam/pull/419) @Riteesh-NITT

- Add regression test that `datastore` and `forecaster` stay excluded from the saved Lightning hyperparameters (in-memory and on-disk after a checkpoint round-trip), so `load_from_checkpoint` continues to require them to be passed in explicitly ([#148](https://github.com/mllam/neural-lam/issues/148)) [\#232](https://github.com/mllam/neural-lam/pull/232) @Jayant-kernel

- Add comprehensive type hints to `neural_lam/metrics.py` [\#447](https://github.com/mllam/neural-lam/pull/447) @sidhantpande

- Add type hints to methods in `neural_lam/custom_loggers.py` [\#455](https://github.com/mllam/neural-lam/pull/455) @sidhantpande

- Add comprehensive type hints to `neural_lam/gnn_layers.py` [\#647](https://github.com/mllam/neural-lam/pull/647) @GiGiKoneti

- Add comprehensive type hints to `neural_lam/weather_dataset.py` [\#631](https://github.com/mllam/neural-lam/pull/631) @GiGiKoneti

- Add comprehensive type hints to `neural_lam/vis.py` [\#625](https://github.com/mllam/neural-lam/pull/625) @GiGiKoneti

- Add comprehensive type hints to `neural_lam/datastore/mdp.py` and `neural_lam/plot_graph.py` [\#622](https://github.com/mllam/neural-lam/pull/622) @GiGiKoneti

- Group `train_model.py --help` output into logical sections (Core, Runtime, Model Architecture, Training, Evaluation, Logger, Metrics & Monitoring, Data Loading & Forcing) with a terminal-width-aware formatter [\#641](https://github.com/mllam/neural-lam/pull/641) @varma1221

- Fix GPU CI torch version resolution to query the target wheel index instead of PyPI [\#639](https://github.com/mllam/neural-lam/pull/639) @Sir-Sloth-The-Lazy

- Explicitly cleanup the temporary directory in `DummyDatastore` by adding a `__del__` method, preventing `ResourceWarning` during garbage collection in tests [\#487](https://github.com/mllam/neural-lam/pull/487) @sohampatil01-svg

- Add comprehensive type hints to all functions and class methods in `utils.py` [\#620](https://github.com/mllam/neural-lam/pull/620) @GiGiKoneti

- Add probabilistic objective regression coverage for weighted losses and `pred_std` broadcasting semantics [\#504](https://github.com/mllam/neural-lam/pull/504) @kshirajahere

- Add comprehensive type hints to `neural_lam/create_graph.py` [\#618](https://github.com/mllam/neural-lam/pull/618) @GiGiKoneti

- Select the torch build via mutually-exclusive `cpu`, `gpu` (CUDA 13.0) and
  `gpu-cu128` (CUDA 12.8) extras routed through `[tool.uv.sources]`, with torch
  versions pinned per CUDA build and a committed `uv.lock`. CI now installs and
  tests only with `uv` (CPU + CUDA 13.0); the `pip` install path is still
  documented in the README. The default GPU build moves from CUDA 12.8 to 13.0;
  users on other CUDA versions install the matching `torch` variant manually
  (see README) [\#604](https://github.com/mllam/neural-lam/pull/604) @RajdeepKushwaha5

- Add edge count consistency check to `test_graph_creation.py` [\#301](https://github.com/mllam/neural-lam/pull/301) @osten-antonio

- Add more detailed (module and function name) coverage linting errors [\#659](https://github.com/mllam/neural-lam/pull/659) @leifdenby

## [v0.6.0](https://github.com/mllam/neural-lam/releases/tag/v0.6.0)

This release introduces new features including GIF animation support, wandb run resumption, and improved ensemble loading, alongside a large number of bug fixes and maintenance updates.

### Added

- Add support for GIF animation generation for model predictions [\#218](https://github.com/mllam/neural-lam/pull/218) @kartikangiras

- Add `AGENTS.md` file to the repo to give agents more information about the codebase and the contribution culture.[\#416](https://github.com/mllam/neural-lam/pull/416) @sadamov

- Enable `pin_memory` in DataLoaders when GPU is available for faster async CPU-to-GPU data transfers [\#236](https://github.com/mllam/neural-lam/pull/236) @abhaygoudannavar

- Expose `--wandb_id` CLI argument to allow resuming an existing W&B run by
  ID. When provided, `resume="allow"` is set automatically so the same job
  script works for both the initial submission and all resubmissions, making
  it suitable for HPC systems with limited job runtimes or that may crash.
  [\#197](https://github.com/mllam/neural-lam/pull/197) @Mani212005

### Changed

- Change the default ensemble-loading behavior in `WeatherDataset` / `WeatherDataModule` to use all ensemble members as independent samples for ensemble datastores (with matching ensemble-member selection for forcing when available); single-member behavior now requires explicitly opting in via `--load_single_member` [\#332](https://github.com/mllam/neural-lam/pull/332) @kshirajahere

- Refactor graph loading: move zero-indexing out of the model and update plotting to prepare using the research-branch graph I/O [\#184](https://github.com/mllam/neural-lam/pull/184) @zweihuehner

- Replace `print()`-based `rank_zero_print` with `loguru` `logger.info()` for structured log-level control [\#33](https://github.com/mllam/neural-lam/issues/33)

- Switch to lat/lon-based plotting with `pcolormesh` and `cartopy` for accurate spatial visualisation regardless of underlying projection. [\#168](https://github.com/mllam/neural-lam/pull/168) @sadamov

- Infer spatial coordinate names for MDPDatastore (rather than assuming names `x` and `y`), allows for e.g. lat/lon regular grids [\#169](https://github.com/mllam/neural-lam/pull/169) @leifdenby

### Fixed

- Fix validation crash in `plot_error_map` and resolve DDP NCCL initialization error on single-device setups [\#193](https://github.com/mllam/neural-lam/pull/193) @AdityaKumarSethia

- Fix `--metrics_watch` handling to avoid AttributeError when unset and improve warning behavior during evaluation [#420](https://github.com/mllam/neural-lam/pull/420) @archit7-beep

- Standardize all script references to use `create_graph` instead of the legacy `create_mesh` name in README and `pyproject.toml`, and fix minor README typos [\#426](https://github.com/mllam/neural-lam/pull/426) @GiGiKoneti

- Initialize `da_forcing_mean` and `da_forcing_std` to `None` when forcing data is absent, fixing `AttributeError` in `WeatherDataset` with `standardize=True` [\#369](https://github.com/mllam/neural-lam/issues/369) @Sir-Sloth-The-Lazy

- Ensure proper sorting of `analysis_time` in `NpyFilesDatastoreMEPS._get_analysis_times` independent of the order in which files are processed with glob [\#386](https://github.com/mllam/neural-lam/pull/386) @Gopisokk

- Replace `shell=True` subprocess call in `compute_standardization_stats.py` with a safe argument list and Python-side hostname parsing to prevent command injection via `SLURM_JOB_NODELIST` [\#264](https://github.com/mllam/neural-lam/pull/264) @ashum9

- Avoid NaN when standardizing fields with zero std [#189](https://github.com/mllam/neural-lam/pull/189) @varunsiravuri
- Replaces multiple `assert` statements used for runtime input validation with explicit `ValueError` [\#279](https://github.com/mllam/neural-lam/pull/279) @Sir-Sloth-The-Lazy

- Fix README image paths to use absolute GitHub URLs so images display correctly on PyPI [\#188](https://github.com/mllam/neural-lam/pull/188) @bk-simon

- Fix typo in `ar_model.py` that causes `AttributeError` during evaluation [\#204](https://github.com/mllam/neural-lam/pull/204) @ritinikhil

- Changed the hardcoded True to a conditional check "persistent_workers=self.num_workers > 0" [\#235](https://github.com/mllam/neural-lam/pull/235) @santhil-cyber

- Avoid eager download of the MEPS example dataset during pytest collection by lazily initializing it in `tests/conftest.py`, allowing tests to run without triggering a dataset download at import time. [#391](https://github.com/mllam/neural-lam/pull/391) @Saptami191

- `fractional_plot_bundle` now correctly multiplies by fraction instead of dividing [\#222](https://github.com/mllam/neural-lam/pull/222) @santhil-cyber

- Fix `all_gather_cat` producing wrong shapes on single-device runs by only flattening when `all_gather` actually introduces a new leading dimension [\#424](https://github.com/mllam/neural-lam/pull/424) @RajdeepKushwaha5

- Fix Slack domain link [\#288](https://github.com/mllam/neural-lam/pull/288) @sadamov

### Maintenance

- Update PR template to clarify milestone/roadmap requirement and maintenance changes [\#186](https://github.com/mllam/neural-lam/pull/186) @joeloskarsson

- Update CI/CD to use python 3.13 for testing and full range of current python versions for linting (3.10 - 3.14) [\#173](https://github.com/mllam/neural-lam/pull/173) @observingClouds

- Move development dependencies to dependency-group [\#174](https://github.com/mllam/neural-lam/pull/174) @observingClouds

- Update CI/CD to use only uv for full test suite and drop pdm [\#178](https://github.com/mllam/neural-lam/pull/178) @observingClouds

- Fix caching of MEPS example data in CI/CD [\#181](https://github.com/mllam/neural-lam/pull/181) @observingClouds

- Migrated build backend from PDM to Hatchling with hatch-vcs and added uv build in deploy CI

- Warn when running with `--eval` without `--load` to avoid accidentally evaluating randomly initialized weights [#190](https://github.com/mllam/neural-lam/pull/190) @varunsiravuri

## [v0.5.0](https://github.com/mllam/neural-lam/releases/tag/v0.5.0)

This release contains maintenance and fixes, preventing some unexpected crashes and improving CICD and testing.

### Added

- Expose run name as optional command line argument `--logger_run_name` to allow user-defined names
[\#156](https://github.com/mllam/neural-lam/pull/156) @observingClouds

- Add support for any forecast step size(`step_length`) [\#172](https://github.com/mllam/neural-lam/pull/172) @observingClouds

### Fixed

- Change default logging argument to prevent crash when running eval
[\#145](https://github.com/mllam/neural-lam/pull/145) @joeloskarsson

- Fix wrong grid dimensionality when running with --output_std, resulting in crash
[\#147](https://github.com/mllam/neural-lam/pull/147) @joeloskarsson

- Fix the order in create_graph.py which caused wrong G2M and M2G
[\#150](https://github.com/mllam/neural-lam/pull/150) @YUTAIPAN

- Adding a more robust LaTeX availability check function [\#162](https://github.com/mllam/neural-lam/pull/162) @lorenzo30salgado

### Maintenance

- Add link to full MEPS data [\#102](https://github.com/mllam/neural-lam/pull/102) @joeloskarsson

- Introducing `mypy` for static type checking and fixing type hints accordingly [\#113](https://github.com/mllam/neural-lam/pull/113) @observingClouds

- Change all argparse instances to use ArgumentDefaultsHelpFormatter for easier maintaining defaults.
[\#145](https://github.com/mllam/neural-lam/pull/145) @joeloskarsson

- Allow triggering CI manually to e.g. test for recent software incompatibilities. [\152](https://github.com/mllam/neural-lam/pull/152) @observingClouds

- Fix `torch` version detection during CI when testing on CPU with pdm [\#154](https://github.com/mllam/neural-lam/pull/154) @leifdenby

- Update link to MEPS example data [\#155](https://github.com/mllam/neural-lam/pull/155) @joeloskarsson

- Change deprecated `pynvml` dependency to `nvidia-ml-py` [\#176](https://github.com/mllam/neural-lam/pull/176) @observingClouds

## [v0.4.0](https://github.com/mllam/neural-lam/releases/tag/v0.4.0)

This release introduces a number of improvements to logging, multi-node training and variable rescaling, without making any major changes to the neural-lam structure.

### Added

- Add support for MLFlow logging and metrics tracking. [\#77](https://github.com/mllam/neural-lam/pull/77)
  @khintz

- Add support for multi-node training.
[\#103](https://github.com/mllam/neural-lam/pull/103) @simonkamuk @sadamov

- Add option to clamp output prediction using limits specified in config file [\#92](https://github.com/mllam/neural-lam/pull/92) @SimonKamuk

- Add publication of releases to pypi.org. [\#71](https://github.com/mllam/neural-lam/pull/71) @leifdenby, @observingClouds

### Fixed
- Only print on rank 0 to avoid duplicates of all print statements.
[\#103](https://github.com/mllam/neural-lam/pull/103) @simonkamuk @sadamov

- Fix MLFlow exception import introduced in [\#77](https://github.com/mllam/neural-lam/pull/77).
  [\#111](https://github.com/mllam/neural-lam/pull/111)
  @observingClouds

- Fix duplicate tensor copy to CPU [\#106](https://github.com/mllam/neural-lam/pull/106) @observingClouds

- Fix bug where the inverse_softplus used in clamping caused nans in the gradients [\#123](https://github.com/mllam/neural-lam/pull/123) @SimonKamuk

- Add standardization to state diff stats from mdp datastore [\#122](https://github.com/mllam/neural-lam/pull/122) @SimonKamuk

- Set ci/cd badges to refer to the new test matrix [\#130](https://github.com/mllam/neural-lam/pull/130) @SimonKamuk

- use correct split of data with the `--eval val` or `--eval test` cli arguments [\#139](https://github.com/mllam/neural-lam/pull/139) @SimonKamuk

- Fix step length calculation when dt >= 24h [\#141](https://github.com/mllam/neural-lam/pull/141) @deinal

### Maintenance
- update ci/cd testing to use cuda 12.8 [\#140](https://github.com/mllam/neural-lam/pull/140) @SimonKamuk

- update ci/cd testing to use pre-commit v3.0.1 [\#140](https://github.com/mllam/neural-lam/pull/140) @SimonKamuk

- update AWS GPU ci/cd to use ami with larger (200GB) root volume and ensure
  nvme drive is used for pip venvn
  [\#126](https://github.com/mllam/neural-lam/pull/126), @leifdenby

- update ci/cd testing setup to install torch version compatible with neural-lam
  dependencies [\#115](https://github.com/mllam/neural-lam/pull/115), @leifdenby

- switch to new npyfiles MEPS and mdp DANRA test datasets which are coincident
  in time and space (on cropped ~100x100 grid-point domain)
  [\#110](https://github.com/mllam/neural-lam/pull/110), @leifdenby

- use dynamic versioning based on git tags and commit hashes
  [\#118](https://github.com/mllam/neural-lam/pull/118), @observingClouds

 - add detect_anomaly=True to pl.Trainer in test_training.py [\#124](https://github.com/mllam/neural-lam/pull/124), @SimonKamuk

## [v0.3.0](https://github.com/mllam/neural-lam/releases/tag/v0.3.0)

This release introduces Datastores to represent input data from different sources (including zarr and numpy) while keeping graph generation within neural-lam.

### Added

- Introduce Datastores to represent input data from different sources, including zarr and numpy.
  [\#66](https://github.com/mllam/neural-lam/pull/66)
 @leifdenby @sadamov

- Implement standardization of static features when loaded in ARModel [\#96](https://github.com/mllam/neural-lam/pull/96) @joeloskarsson

### Fixed

- Fix wandb environment variable disabling wandb during tests. Now correctly uses WANDB_MODE=disabled. [\#94](https://github.com/mllam/neural-lam/pull/94) @joeloskarsson

- Fix bugs introduced with datastores functionality relating visualation plots [\#91](https://github.com/mllam/neural-lam/pull/91) @leifdenby

## [v0.2.0](https://github.com/mllam/neural-lam/releases/tag/v0.2.0)

### Added
- Added tests for loading dataset, creating graph, and training model based on reduced MEPS dataset stored on AWS S3, along with automatic running of tests on push/PR to GitHub, including push to main branch. Added caching of test data to speed up running tests.
  [\#38](https://github.com/mllam/neural-lam/pull/38) [\#55](https://github.com/mllam/neural-lam/pull/55)
  @SimonKamuk

- Replaced `constants.py` with `data_config.yaml` for data configuration management
  [\#31](https://github.com/mllam/neural-lam/pull/31)
  @sadamov

- new metrics (`nll` and `crps_gauss`) and `metrics` submodule, stddiv output option
  [c14b6b4](https://github.com/mllam/neural-lam/commit/c14b6b4323e6b56f1f18632b6ca8b0d65c3ce36a)
  @joeloskarsson

- ability to "watch" metrics and log
  [c14b6b4](https://github.com/mllam/neural-lam/commit/c14b6b4323e6b56f1f18632b6ca8b0d65c3ce36a)
  @joeloskarsson

- pre-commit setup for linting and formatting
  [\#6](https://github.com/mllam/neural-lam/pull/6), [\#8](https://github.com/mllam/neural-lam/pull/8)
  @sadamov, @joeloskarsson

- added github pull-request template to ease contribution and review process
  [\#53](https://github.com/mllam/neural-lam/pull/53), @leifdenby

- ci/cd setup for running both CPU and GPU-based testing both with pdm and pip based installs [\#37](https://github.com/mllam/neural-lam/pull/37), @khintz, @leifdenby

### Changed

- Clarify routine around requesting reviewer and assignee in PR template
  [\#74](https://github.com/mllam/neural-lam/pull/74)
  @joeloskarsson

- Argument Parser updated to use action="store_true" instead of 0/1 for boolean arguments.
  (https://github.com/mllam/neural-lam/pull/72)
  @ErikLarssonDev

-  Optional multi-core/GPU support for statistics calculation in `create_parameter_weights.py`
  [\#22](https://github.com/mllam/neural-lam/pull/22)
  @sadamov

- Robust restoration of optimizer and scheduler using `ckpt_path`
  [\#17](https://github.com/mllam/neural-lam/pull/17)
  @sadamov

- Updated scripts and modules to use `data_config.yaml` instead of `constants.py`
  [\#31](https://github.com/mllam/neural-lam/pull/31)
  @sadamov

- Added new flags in `train_model.py` for configuration previously in `constants.py`
  [\#31](https://github.com/mllam/neural-lam/pull/31)
  @sadamov

- moved batch-static features ("water cover") into forcing component return by `WeatherDataset`
  [\#13](https://github.com/mllam/neural-lam/pull/13)
  @joeloskarsson

- change validation metric from `mae` to `rmse`
  [c14b6b4](https://github.com/mllam/neural-lam/commit/c14b6b4323e6b56f1f18632b6ca8b0d65c3ce36a)
  @joeloskarsson

- change RMSE definition to compute sqrt after all averaging
  [\#10](https://github.com/mllam/neural-lam/pull/10)
  @joeloskarsson

### Removed

- `WeatherDataset(torch.Dataset)` no longer returns "batch-static" component of
  training item (only `prev_state`, `target_state` and `forcing`), the batch static features are
  instead included in forcing
  [\#13](https://github.com/mllam/neural-lam/pull/13)
  @joeloskarsson

### Maintenance

- simplify pre-commit setup by 1) reducing linting to only cover static
  analysis excluding imports from external dependencies (this will be handled
  in build/test cicd action introduced later), 2) pinning versions of linting
  tools in pre-commit config (and remove from `requirements.txt`) and 3) using
  github action to run pre-commit.
  [\#29](https://github.com/mllam/neural-lam/pull/29)
  @leifdenby

- change copyright formulation in license to encompass all contributors
  [\#47](https://github.com/mllam/neural-lam/pull/47)
  @joeloskarsson

- Fix incorrect ordering of x- and y-dimensions in comments describing tensor
  shapes for MEPS data
  [\#52](https://github.com/mllam/neural-lam/pull/52)
  @joeloskarsson

- Cap numpy version to < 2.0.0 (this cap was removed in #37, see below)
  [\#68](https://github.com/mllam/neural-lam/pull/68)
  @joeloskarsson

- Remove numpy < 2.0.0 version cap
  [\#37](https://github.com/mllam/neural-lam/pull/37)
  @leifdenby

- turn `neural-lam` into a python package by moving all `*.py`-files into the
  `neural_lam/` source directory and updating imports accordingly. This means
  all cli functions are now invoke through the package name, e.g. `python -m
  neural_lam.train_model` instead of `python train_model.py` (and can be done
  anywhere once the package has been installed).
  [\#32](https://github.com/mllam/neural-lam/pull/32), @leifdenby

- move from `requirements.txt` to `pyproject.toml` for defining package dependencies.
  [\#37](https://github.com/mllam/neural-lam/pull/37), @leifdenby

- Add slack and new publication info to readme
  [\#78](https://github.com/mllam/neural-lam/pull/78)
  @joeloskarsson

## [v0.1.0](https://github.com/mllam/neural-lam/releases/tag/v0.1.0)

First tagged release of `neural-lam`, matching Oskarsson et al 2023 publication
(<https://arxiv.org/abs/2309.17370>)

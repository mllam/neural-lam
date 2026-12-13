# Dataset migrations

Some bugs in [mllam-data-prep](https://github.com/mllam/mllam-data-prep)
produced wrong values in datasets that neural-lam reads through `MDPDatastore`.
Upgrading mllam-data-prep fixes new datasets, but not the `.zarr` files that
neural-lam has already built next to your datastore configs. This page explains,
for each bug, which neural-lam datasets are affected, what it means for models
you have trained, and what to do.

The repair scripts themselves live in the `migrations/` folder of
mllam-data-prep (added in
[mllam-data-prep#137](https://github.com/mllam/mllam-data-prep/pull/137)), so
there is only one copy of each.

These are migrations of datasets on disk. Migrations of checkpoints are
handled separately.

## Before changing a dataset: stats are not stored in checkpoints

neural-lam does not save normalisation statistics in checkpoints. `state_mean`,
`state_std`, `diff_mean`, `diff_std` and the forcing and boundary statistics are
registered as non-persistent buffers. They are read from the datastore every
time a model is built, including when a checkpoint is loaded with `--load`.

So repairing or recreating a dataset changes what every existing checkpoint
trained on it does. Such a checkpoint learned to output state increments that
are scaled by the old statistics. With the new statistics, its forecasts change.

- If you still need to evaluate or reproduce models trained on the old
  dataset, copy the datastore config and its `.zarr` before repairing. Point
  those runs at the copy, e.g. `danra.unpatched.yaml` and
  `danra.unpatched.zarr`.
- Retrain, or fine-tune, models against the repaired dataset.

## Statistics computed on wrongly differenced data (mllam-data-prep [#111](https://github.com/mllam/mllam-data-prep/pull/111))

**Affected:** datasets used through `MDPDatastore` that were built with
mllam-data-prep v0.7.0 or earlier. neural-lam requires `diff_mean` and
`diff_std` for the `state` variables, and the usual
`ops: [mean, std, diff_mean, diff_std]` produces a `state__train__diff_std`
computed as `std(diff(diff(x)))` instead of `std(diff(x))`. Datasets used
through `NpyFilesDatastoreMEPS` are not affected, because that datastore
computes its own statistics.

**Effect on models:** `state_diff_std_standardized` (`diff_std / state_std`) is
used to:

- rescale the predicted state increments in the graph-based step predictors
  (`graph_lam`, `hi_lam`, `hi_lam_parallel`, Graph-EFM);
- set the per-variable standard deviation used in place of `pred_std` by
  forecasters that do not predict their own;
- normalise plots with `normalization="diff_std"`.

**What to do:** check the dataset, and repair it in place if needed, with
mllam-data-prep's `migrations/fix_diff_stats_pr111.py`, which you can run
straight from its URL.
The `.zarr` is next to the datastore config, with the same name:

```bash
SCRIPT=https://raw.githubusercontent.com/mllam/mllam-data-prep/main/migrations/fix_diff_stats_pr111.py
uv run $SCRIPT path/to/danra.datastore.zarr          # report only
uv run $SCRIPT path/to/danra.datastore.zarr --write  # repair in place
```

Read [the section above](#before-changing-a-dataset-stats-are-not-stored-in-checkpoints)
before passing `--write`.

You can also recreate the dataset instead. Move the `.zarr` away and neural-lam
rebuilds it on the next run. That only gives correct statistics if the installed
mllam-data-prep includes #111. Until a release includes it, install
mllam-data-prep from its `main` branch.

## Wrong boundary margin when cropping with a convex hull (mllam-data-prep [#116](https://github.com/mllam/mllam-data-prep/pull/116))

**Affected:** boundary datastores (`datastores.<name>` in `config.yaml`) whose
mllam-data-prep config uses `output.domain_cropping` with
`margin_width_degrees > 0`, built with mllam-data-prep v0.7.0 or earlier.
Latitude and longitude were swapped when computing the distance to the convex
hull of the interior domain. As a result, the wrong grid points were kept in
the boundary margin.

**Effect on models:** none yet. neural-lam loads and normalises boundary
forcing, but models do not take it as input until
[#138](https://github.com/mllam/neural-lam/issues/138) lands. Graph creation does
not use the boundary datastore either.

**What to do:** there is no repair script, because the points that were cropped
away are not in the dataset. Recreate the boundary dataset before training
with it: move its `.zarr` away, install a mllam-data-prep version that includes
#116 (from `main` until it is released), and neural-lam rebuilds it on the
next run.

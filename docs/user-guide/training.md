# Training and Evaluation

## Train Models

Models can be trained using `python -m neural_lam.train_model --config_path <config_path>`.
Run `python -m neural_lam.train_model --help` for a full list of training options.
A few of the key ones are outlined below:

* `--config_path`: Path to the configuration for neural-lam (for example in `data/myexperiment/config.yaml`).
* `--model`: Which model to train
* `--graph`: Which graph to use with the model
* `--epochs`: Number of epochs to train for
* `--processor_layers`: Number of GNN layers to use in the processing part of the model
* `--ar_steps_train`: Number of time steps to unroll for when making predictions and computing the loss
* `--ar_steps_eval`: Number of time steps to unroll for during validation steps
* `--loss`: Which of the loss functions in `neural_lam/metrics.py` to train on
* `--gradient_checkpointing`: For deterministic models, recompute autoregressive step activations in the backward pass to reduce peak memory at the cost of extra compute.

Checkpoints of trained models are stored under `runs/<run-name>/checkpoints/`, alongside Lightning and logger outputs for the same run.
The implemented models are:

### Graph-LAM

This is the basic graph-based LAM model.
The encode-process-decode framework is used with a mesh graph in order to make one-step predictions.
This model class is used both for the L1-LAM and GC-LAM models from the [paper](https://arxiv.org/abs/2309.17370), only with different graphs.

To train 1L-LAM use
```
python -m neural_lam.train_model --model graph_lam --graph 1level ...
```

To train GC-LAM use
```
python -m neural_lam.train_model --model graph_lam --graph multiscale ...
```

### Hi-LAM

A version of Graph-LAM that uses a hierarchical mesh graph and performs sequential message passing through the hierarchy during processing.

To train Hi-LAM use
```
python -m neural_lam.train_model --model hi_lam --graph hierarchical ...
```

### Hi-LAM-Parallel

A version of Hi-LAM where all message passing in the hierarchical mesh (up, down, inter-level) is ran in parallel.
Not included in the paper as initial experiments showed worse results than Hi-LAM, but could be interesting to try in more settings.

To train Hi-LAM-Parallel use
```
python -m neural_lam.train_model --model hi_lam_parallel --graph hierarchical ...
```

### Graph-EFM

Graph-EFM is a latent-variable ensemble forecasting model that generates
spatially coherent weather scenarios with one network pass per forecast step.
Use `--model graph_efm --graph hierarchical` for a hierarchical mesh or
`--model graph_efm_ms --graph multiscale` for a flat multiscale mesh.
The [Graph-EFM paper](https://arxiv.org/abs/2406.04759) describes the model
and its staged training procedure.

The variational objective combines a Gaussian reconstruction likelihood with
`--kl_beta` times the KL divergence between the target-conditioned variational
encoder and latent prior. `--loss` applies to deterministic models;
Graph-EFM always uses Gaussian negative log likelihood. Use `--output_std`
to learn observation scales; otherwise they come from one-step difference
statistics and configured feature weights.

Graph-EFM options are CLI arguments:

| Option | Default | Purpose |
| --- | --- | --- |
| `--latent_dim` | `--hidden_dim` | Latent size at each latent mesh node |
| `--prior_layers` | 2 | Prior mesh depth |
| `--encoder_layers` | 2 | Variational encoder mesh depth |
| `--decoder_layers` | 4 | Decoder mesh depth |
| `--learn_prior` / `--no-learn_prior` | learned | Learned or standard normal prior |
| `--prior_dist` | isotropic | Isotropic or diagonal prior covariance |
| `--kl_beta` | 1.0 | KL weight; zero skips the prior in the variational rollout |
| `--crps_weight` | 0.0 | Fair CRPS weight; zero disables extra rollouts |
| `--crps_members` | 2 | Independent prior trajectories for fair CRPS (at least two) |
| `--eval_ensemble_size` | 5 | Members sampled during validation and testing |

A starting curriculum is the hierarchical MEPS schedule from
[Table 13 of the paper](https://arxiv.org/html/2406.04759v2#A9.T13):

| Stage | Epochs in stage | Learning rate | Rollout steps | KL weight | CRPS weight |
| --- | --- | --- | --- | --- | --- |
| Autoencoder warm-up | 300 | 1e-3 | 1 | 0 | 0 |
| Learn prior | 100 | 1e-3 | 1 | 1 | 0 |
| Longer rollouts | 200 | 5e-4 | 4 | 1 | 0 |
| Calibrate ensembles | 50 | 5e-4 | 4 | 1 | 1e6 |
| Extend lead time | 100 | 5e-4 | 6 | 1 | 1e6 |

Tune these weights for your dataset and observation scales. To change stage,
load the previous checkpoint and set the new objective and rollout options:

```bash
python -m neural_lam.train_model --config_path <config> \
  --model graph_efm --graph hierarchical --load <warmup.ckpt> \
  --kl_beta 1 --crps_weight 0 --ar_steps_train 1 --lr 1e-3 --epochs 400
```

Repeat the checkpoint's non-default architecture options when using
`--load`. Set `--epochs` to the cumulative target (400 after the first
two stages above). Omit `--restore_opt` when starting a new stage with
a different learning rate.

### Persistence

A trivial baseline model that returns the previous state unchanged at each step (`--model persistence`).
Since it has no learnable parameters, it must be evaluated directly without training (e.g. `--eval val` or `--eval test`).

Checkpoint files for our models trained on the MEPS data are available upon request.

### High Performance Computing

The training script can be run on a cluster with multiple GPU-nodes.
Neural LAM is set up to use PyTorch Lightning's `DDP` backend for distributed training.
The code can be used on systems both with and without slurm.
If the cluster has multiple nodes, set the `--num_nodes` argument accordingly.

Using SLURM, the job can be started with `sbatch slurm_job.sh` with a shell script like the following.
```
#!/bin/bash -l
#SBATCH --job-name=Neural-LAM
#SBATCH --time=24:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --partition=normal
#SBATCH --mem=444G
#SBATCH --no-requeue
#SBATCH --exclusive
#SBATCH --output=runs/slurm_logs/neurallam_out_%j.log
#SBATCH --error=runs/slurm_logs/neurallam_err_%j.log

# Load necessary modules or activate environment, for example:
conda activate neural-lam

srun -ul python -m neural_lam.train_model \
    --config_path /path/to/config.yaml \
    --num_nodes $SLURM_JOB_NUM_NODES
```

When using on a system without SLURM, where all GPU's are visible, it is possible to select a subset of GPU's to use for training with the `devices` cli argument, e.g. `--devices 0 1` to use the first 2 GPU's.

> **DGX Spark / container compatibility:** see [issue #163](https://github.com/mllam/neural-lam/issues/163) for a list of currently known-working and known-failing PyTorch / CUDA / container combinations on DGX Spark.

## Evaluate Models

Evaluation is also done using `python -m neural_lam.train_model --config_path <config-path>`, but using the `--eval` option.
Use `--eval val` to evaluate the model on the validation set and `--eval test` to evaluate on test data.
Most of the training options are also relevant for evaluation.
Some options specifically important for evaluation are:

* `--load`: Path to model checkpoint file (`.ckpt`) to load parameters from
* `--n_example_pred`: Number of example predictions to plot during evaluation.
* `--ar_steps_eval`: Number of time steps to unroll for during evaluation
* `--save_eval_to_zarr_path`: Where to write all forecasts as a zarr dataset, see [Saving forecasts](#saving-forecasts)

For example, for a `graph_lam` model trained on the `keisler` graph (`--model` and `--graph` must match the ones used for training):

```bash
python -m neural_lam.train_model \
    --eval test \
    --config_path <config> \
    --model graph_lam \
    --graph keisler \
    --load <checkpoint-path>
```

**Note:** While it is technically possible to use multiple GPUs for running evaluation, this is strongly discouraged.
If using multiple devices the `DistributedSampler` will replicate some samples to make sure all devices have the same batch size, meaning that evaluation metrics will be unreliable.
A possible workaround is to just use batch size 1 during evaluation.
This issue stems from PyTorch Lightning.
See for example [this PR](https://github.com/Lightning-AI/torchmetrics/pull/1886) for more discussion.

(saving-forecasts)=
### Saving forecasts

Add `--save_eval_to_zarr_path <path>` to write every forecast made during evaluation to a new zarr dataset, for example for verification with other tools.
The path must not exist yet.
The metrics are still computed.

```python
import xarray as xr

ds = xr.open_zarr("forecasts.zarr", decode_timedelta=True)
# 2 m temperature of the first forecast, 6 hours ahead
ds.state.sel(state_feature="t2m", elapsed_forecast_duration="6h").isel(analysis_time=0)
```

The forecasts are in the units of the original data, in the variable `state` with the dimensions

* `analysis_time`: time of the last initial state, so the first lead time is one time step
* `elapsed_forecast_duration`: lead time, with `valid_time` as the sum of the two
* `ensemble_member`: only for ensemble forecasts from Graph-EFM, or if each ensemble member in the datastore is forecast separately
* the spatial dimensions of the datastore, typically `x` and `y`, or `grid_index` if the points are not on a rectilinear grid
* `state_feature`: variable

Models trained with `--output_std` also give a `state_std`.
Boundary points contain the boundary condition, not a forecast.

Evaluation on multiple GPUs writes to the same dataset, and repeated samples are only written once.
Forecasts missing because a run was interrupted are NaN.

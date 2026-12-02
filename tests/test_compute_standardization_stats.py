# Standard library
from datetime import timedelta

# Third-party
import pytest
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# First-party
from neural_lam.datastore.npyfilesmeps import compute_standardization_stats
from neural_lam.datastore.npyfilesmeps.compute_standardization_stats import (
    PaddedWeatherDataset,
)


class _StubDataset:
    """Minimal dataset stub."""

    def __init__(self, n_samples: int):
        self._n = n_samples

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx):
        return torch.zeros(4)


# -- PaddedWeatherDataset ---------------------------------------------------


class TestPaddedWeatherDataset:
    """Tests for PaddedWeatherDataset helper."""

    def test_padded_length(self):
        """Pad total to next multiple of world_size."""
        ds = PaddedWeatherDataset(_StubDataset(10), world_size=4, batch_size=4)
        assert len(ds) == 12

    def test_no_padding_needed(self):
        """No padding when evenly divisible."""
        ds = PaddedWeatherDataset(_StubDataset(16), world_size=4, batch_size=4)
        assert len(ds) == 16

    def test_padded_item_returns_last_real(self):
        """Padded indices return the last real sample."""
        ds = PaddedWeatherDataset(_StubDataset(10), world_size=4, batch_size=4)
        item_real = ds[9]
        for padded_idx in range(10, len(ds)):
            assert torch.equal(item_real, ds[padded_idx])


# -- Flux stats aggregation ------------------------------------------------


class _FluxIsIndexDataset:
    """Dataset whose sample ``i`` has state and flux equal to ``i``."""

    n_samples = 101

    def __init__(self, **_):
        self._n = self.n_samples

    def __len__(self):
        return self._n

    def __getitem__(self, idx):
        state = torch.full((65, 1, 1), float(idx))
        forcing = torch.full((2, 3, 1), float(idx))
        return state[:2], state[2:], forcing, torch.zeros(0), torch.zeros(1)


def _run_distributed_stats(rank, world_size, n_samples, config_path, init_path):
    """Run one real Gloo rank of the standardization-statistics job."""
    compute_standardization_stats.init_datastore = lambda **_: object()
    _FluxIsIndexDataset.n_samples = n_samples
    compute_standardization_stats.WeatherDataset = _FluxIsIndexDataset
    compute_standardization_stats.get_rank = lambda: rank
    compute_standardization_stats.get_world_size = lambda: world_size
    compute_standardization_stats.torch.cuda.is_available = lambda: False

    def setup(_rank, _world_size):
        compute_standardization_stats.dist.init_process_group(
            "gloo",
            init_method=init_path.as_uri(),
            rank=_rank,
            world_size=_world_size,
            timeout=timedelta(seconds=60),
        )

    compute_standardization_stats.setup = setup
    compute_standardization_stats.main(
        datastore_config_path=config_path,
        batch_size=8,
        step_length=timedelta(hours=1),
        n_workers=0,
        distributed=True,
    )


class TestFluxStats:
    """Flux statistics weight samples rather than DataLoader batches."""

    def test_main_weights_short_final_batch_by_sample(
        self, tmp_path, monkeypatch
    ):
        """The generated flux stats match all 101 synthetic samples."""
        monkeypatch.setattr(
            compute_standardization_stats,
            "init_datastore",
            lambda **_: object(),
        )
        monkeypatch.setattr(
            compute_standardization_stats,
            "WeatherDataset",
            _FluxIsIndexDataset,
        )

        compute_standardization_stats.main(
            datastore_config_path=tmp_path / "config.yaml",
            batch_size=8,
            step_length=timedelta(hours=1),
            n_workers=0,
            distributed=False,
        )

        samples = torch.arange(101).float()
        expected = torch.stack((samples.mean(), samples.std(unbiased=False)))
        flux_stats = torch.load(
            tmp_path / "static" / "flux_stats.pt", weights_only=True
        )
        torch.testing.assert_close(flux_stats, expected)

    @pytest.mark.parametrize(
        "n_samples, world_size",
        [(97, 4)],
    )
    def test_main_gathers_short_batches_without_distributed_padding(
        self, tmp_path, n_samples, world_size
    ):
        """Gather each sample once despite short batches and padding."""
        mp.spawn(
            _run_distributed_stats,
            args=(
                world_size,
                n_samples,
                tmp_path / "config.yaml",
                tmp_path / "dist_init",
            ),
            nprocs=world_size,
            join=True,
        )

        samples = torch.arange(n_samples).float()
        expected = torch.stack((samples.mean(), samples.std(unbiased=False)))
        flux_stats = torch.load(
            tmp_path / "static" / "flux_stats.pt", weights_only=True
        )
        torch.testing.assert_close(flux_stats, expected)
        parameter_mean = torch.load(
            tmp_path / "static" / "parameter_mean.pt", weights_only=True
        )
        parameter_std = torch.load(
            tmp_path / "static" / "parameter_std.pt", weights_only=True
        )
        torch.testing.assert_close(parameter_mean, expected[0].unsqueeze(0))
        torch.testing.assert_close(parameter_std, expected[1].unsqueeze(0))
        diff_mean = torch.load(
            tmp_path / "static" / "diff_mean.pt", weights_only=True
        )
        diff_std = torch.load(
            tmp_path / "static" / "diff_std.pt", weights_only=True
        )
        torch.testing.assert_close(diff_mean, torch.zeros(1))
        torch.testing.assert_close(diff_std, torch.zeros(1))


class _TailChangeDataset:
    """One 65-step forecast with changes only in the final two leads."""

    def __init__(self, **_):
        self.state = torch.tensor([0.0] * 63 + [6.0, 12.0]).view(65, 1, 1)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        forcing = torch.zeros(63, 1, 1)
        return (
            self.state[:2],
            self.state[2:],
            forcing,
            torch.zeros(0),
            torch.zeros(1),
        )


def test_three_hour_difference_stats_include_final_valid_pairs(
    tmp_path, monkeypatch
):
    """Every valid three-hour pair contributes to difference statistics."""
    monkeypatch.setattr(
        compute_standardization_stats, "init_datastore", lambda **_: object()
    )
    monkeypatch.setattr(
        compute_standardization_stats, "WeatherDataset", _TailChangeDataset
    )

    compute_standardization_stats.main(
        datastore_config_path=tmp_path / "config.yaml",
        batch_size=1,
        step_length=timedelta(hours=3),
        n_workers=0,
        distributed=False,
    )

    raw = torch.tensor([0.0] * 63 + [6.0, 12.0])
    standardized_differences = (raw[3:] - raw[:-3]) / raw.std(unbiased=False)
    expected = torch.stack(
        (
            standardized_differences.mean(),
            standardized_differences.std(unbiased=False),
        )
    )
    actual = torch.stack(
        tuple(
            torch.load(
                tmp_path / "static" / f"diff_{name}.pt", weights_only=True
            )
            for name in ("mean", "std")
        )
    ).flatten()
    torch.testing.assert_close(
        actual,
        expected,
        msg=f"actual mean/std {actual.tolist()}, expected {expected.tolist()}",
    )


def _difference_series(sample_index):
    """Return two distinguishable features with changes at the final leads."""
    lead = torch.arange(65, dtype=torch.float32)
    first = (sample_index + 1) * lead
    second = (4 - sample_index) * lead
    first[63] += 6 * (sample_index + 1)
    first[64] += 12 * (sample_index + 1)
    second[63] += 2 * (sample_index + 1)
    second[64] += 5 * (sample_index + 1)
    return torch.stack((first, second), dim=-1).unsqueeze(1)


class _DifferenceSeriesDataset:
    """Three distinct 65-lead samples with two state features each."""

    def __init__(self, **_):
        pass

    def __len__(self):
        return 3

    def __getitem__(self, idx):
        state = _difference_series(idx)
        forcing = torch.full((63, 1, 1), float(10 + idx))
        return state[:2], state[2:], forcing, torch.zeros(0), torch.zeros(1)


def _expected_difference_stats(stride):
    """Calculate population statistics from every valid raw lead pair."""
    raw = torch.stack([_difference_series(i) for i in range(3)]).double()
    state_std = raw.std(dim=(0, 1, 2), unbiased=False)
    differences = (raw[:, stride:] - raw[:, :-stride]) / state_std
    return torch.stack(
        (
            differences.mean(dim=(0, 1, 2)),
            differences.std(dim=(0, 1, 2), unbiased=False),
        )
    ).float()


def _saved_difference_stats(static_path):
    """Read the mean and standard deviation created by the real job."""
    return torch.stack(
        tuple(
            torch.load(static_path / f"diff_{name}.pt", weights_only=True)
            for name in ("mean", "std")
        )
    )


@pytest.mark.parametrize("stride", [1, 2, 3, 5, 8])
def test_difference_stats_use_every_valid_pair_for_supported_strides(
    tmp_path, monkeypatch, stride
):
    """Keep one-hour/divisible controls and include remainder tails."""
    monkeypatch.setattr(
        compute_standardization_stats, "init_datastore", lambda **_: object()
    )
    monkeypatch.setattr(
        compute_standardization_stats,
        "WeatherDataset",
        _DifferenceSeriesDataset,
    )
    compute_standardization_stats.main(
        datastore_config_path=tmp_path / "config.yaml",
        batch_size=2,
        step_length=timedelta(hours=stride),
        n_workers=0,
        distributed=False,
    )
    actual = _saved_difference_stats(tmp_path / "static")
    expected = _expected_difference_stats(stride)
    torch.testing.assert_close(
        actual,
        expected,
        msg=(
            f"stride={stride}: actual {actual.tolist()}, "
            f"expected {expected.tolist()}"
        ),
    )


def _run_distributed_difference_stats(rank, world_size, config_path, init_path):
    """Run the same three-sample statistics job on two CPU/Gloo ranks."""
    compute_standardization_stats.init_datastore = lambda **_: object()
    compute_standardization_stats.WeatherDataset = _DifferenceSeriesDataset
    compute_standardization_stats.get_rank = lambda: rank
    compute_standardization_stats.get_world_size = lambda: world_size
    compute_standardization_stats.torch.cuda.is_available = lambda: False

    def setup(_rank, _world_size):
        compute_standardization_stats.dist.init_process_group(
            "gloo",
            init_method=init_path.as_uri(),
            rank=_rank,
            world_size=_world_size,
            timeout=timedelta(seconds=60),
        )

    compute_standardization_stats.setup = setup
    compute_standardization_stats.main(
        datastore_config_path=config_path,
        batch_size=2,
        step_length=timedelta(hours=3),
        n_workers=0,
        distributed=True,
    )


def test_distributed_difference_stats_include_tail_with_padding(
    tmp_path,
):
    """Two ranks must score all three distinct samples exactly once."""
    world_size = 2
    mp.spawn(
        _run_distributed_difference_stats,
        args=(world_size, tmp_path / "config.yaml", tmp_path / "dist_init"),
        nprocs=world_size,
        join=True,
    )

    static_path = tmp_path / "static"
    raw = torch.stack([_difference_series(i) for i in range(3)]).double()
    for name, expected in (
        ("parameter_mean", raw.mean(dim=(0, 1, 2)).float()),
        ("parameter_std", raw.std(dim=(0, 1, 2), unbiased=False).float()),
        (
            "flux_stats",
            torch.stack(
                (
                    torch.tensor(11.0),
                    torch.tensor([10.0, 11.0, 12.0]).std(unbiased=False),
                )
            ),
        ),
    ):
        actual = torch.load(static_path / f"{name}.pt", weights_only=True)
        torch.testing.assert_close(actual, expected)

    actual = _saved_difference_stats(static_path)
    expected = _expected_difference_stats(3)
    torch.testing.assert_close(
        actual,
        expected,
        msg=(
            f"distributed actual {actual.tolist()}, "
            f"expected {expected.tolist()}"
        ),
    )


# -- Bug 2: positional depadding after distributed gather ------------------


class _IndexEchoDataset:
    """Dataset stub whose items echo their own index."""

    def __init__(self, n_samples: int):
        self._n = n_samples

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(idx)


class TestRealSampleMasks:
    """Per-rank masks drop exactly the padded rows the DataLoader yields."""

    @pytest.mark.parametrize(
        "total_samples, world_size, batch_size",
        [
            (16, 4, 4),  # no padding
            (103, 4, 8),  # one padded row, on rank 3 only
            (101, 4, 8),  # old prefix slice kept pads 101, 102, dropped 95, 99
            (97, 4, 8),  # each pad is alone in a 1-row last batch (empty mask)
            (10, 4, 4),  # per-rank count below batch_size
        ],
    )
    def test_masked_batches_recover_each_real_sample_once(
        self, total_samples, world_size, batch_size
    ):
        """Pads echo total_samples - 1, so a leaked pad shows as a duplicate."""
        ds = PaddedWeatherDataset(
            _IndexEchoDataset(total_samples), world_size, batch_size
        )
        recovered = []
        for rank in range(world_size):
            sampler = DistributedSampler(
                ds, num_replicas=world_size, rank=rank, shuffle=False
            )
            loader = DataLoader(ds, batch_size, sampler=sampler)
            masks = ds.real_sample_masks(sampler)
            assert len(masks) == len(loader)
            for batch, mask in zip(loader, masks):
                recovered.extend(batch[mask].tolist())

        assert sorted(recovered) == list(range(total_samples))

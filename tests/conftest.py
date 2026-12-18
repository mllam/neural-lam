# Standard library
import os

# Skip the GCE metadata lookup gcsfs does for the public ERA5 bucket, which
# times out on most HPC nodes. Must be set before google.auth is imported.
os.environ["NO_GCE_CHECK"] = "true"

# Standard library
from datetime import timedelta
from pathlib import Path

# Third-party
import fsspec
import pooch
import pytest
import yaml
from pytorch_lightning.utilities import rank_zero_only

# First-party
from neural_lam.datastore import DATASTORES, init_datastore
from neural_lam.datastore.npyfilesmeps import (
    compute_standardization_stats as compute_standardization_stats_meps,
)

# Local
from .dummy_datastore import DummyDatastore

# Disable weights and biases to avoid unnecessary logging
# and to avoid having to deal with authentication
os.environ["WANDB_MODE"] = "disabled"

# The mdp example inputs are read through `simplecache::https://`, which with
# zarr 3 needs an async https filesystem. mllam-data-prep does not accept
# storage_options yet, so set this globally.
fsspec.config.conf["https"] = {"asynchronous": True}


@pytest.fixture(autouse=True)
def ensure_rank_zero(monkeypatch):
    """Ensure rank_zero_only.rank == 0 so @rank_zero_only-decorated functions
    execute their body regardless of state left by prior training tests."""
    monkeypatch.setattr(rank_zero_only, "rank", 0, raising=False)


DATASTORE_EXAMPLES_ROOT_PATH = Path("tests/datastore_examples")

# Initializing variables for the s3 client
S3_BUCKET_NAME = "mllam-testdata"
S3_ENDPOINT_URL = "https://object-store.os-api.cci1.ecmwf.int"
S3_FILE_PATH = "neural-lam/npy/meps_example_reduced.v0.3.0.tar.gz"
S3_FULL_PATH = "/".join([S3_ENDPOINT_URL, S3_BUCKET_NAME, S3_FILE_PATH])
TEST_DATA_KNOWN_HASH = (
    "af16d87099944dda152cc988ce347173da68c56d3739c86ec53c8132981a93e6"
)


def download_meps_example_reduced_dataset():
    # Download and unzip test data into data/meps_example_reduced
    root_path = DATASTORE_EXAMPLES_ROOT_PATH / "npyfilesmeps"
    dataset_path = root_path / "meps_example_reduced"

    pooch.retrieve(
        url=S3_FULL_PATH,
        known_hash=TEST_DATA_KNOWN_HASH,
        processor=pooch.Untar(extract_dir=""),
        path=root_path,
        fname=S3_FILE_PATH.split("/")[-1],
    )

    config_path = dataset_path / "meps_example_reduced.datastore.yaml"

    with config_path.open() as f:
        config = yaml.safe_load(f)

    config_changed = False
    if "class" in config["projection"]:
        # XXX: should update the dataset stored on S3 with the change below
        #
        # rename the `projection.class` key to `projection.class_name` in the
        # config this is because the `class` key is reserved for the class
        # attribute of the object and so we can't use it to define a python
        # dataclass
        config["projection"]["class_name"] = config["projection"].pop("class")
        config_changed = True

    if isinstance(config["dataset"].get("step_length"), (int, float)):
        # XXX: should update the dataset stored on S3 with the change below
        #
        # `meps_example_reduced` stores 1-hourly steps; bare integer `3` was
        # left over from before #172 changed `step_length` to `timedelta` and
        # would otherwise be parsed as 3 seconds.
        config["dataset"]["step_length"] = "PT1H"
        config_changed = True

    if config_changed:
        with config_path.open("w") as f:
            yaml.dump(config, f)

    # create parameters, only run if the files we expect are not present
    expected_parameter_files = [
        "parameter_mean.pt",
        "parameter_std.pt",
        "diff_mean.pt",
        "diff_std.pt",
    ]
    expected_parameter_filepaths = [
        dataset_path / "static" / fn for fn in expected_parameter_files
    ]
    if any(not p.exists() for p in expected_parameter_filepaths):
        compute_standardization_stats_meps.main(
            datastore_config_path=config_path,
            batch_size=8,
            step_length=timedelta(hours=3),
            n_workers=0,
            distributed=False,
        )

    return config_path


DATASTORES_EXAMPLES = dict(
    mdp=(
        DATASTORE_EXAMPLES_ROOT_PATH
        / "mdp"
        / "danra_100m_winds"
        / "danra.datastore.yaml"
    ),
    npyfilesmeps=None,
    dummydata=None,
)

DATASTORES_BOUNDARY_EXAMPLES = {
    "mdp": (
        DATASTORE_EXAMPLES_ROOT_PATH
        / "mdp"
        / "era5_1000hPa_danra_100m_winds"
        / "era5.datastore.yaml"
    ),
}

DATASTORES[DummyDatastore.SHORT_NAME] = DummyDatastore

# Datastore kinds whose examples are real data, downloaded on first use
REAL_DATA_DATASTORE_KINDS = ("mdp", "npyfilesmeps")


def pytest_collection_modifyitems(items):
    """Mark tests parametrized with a ``datastore_name`` that needs real
    example data with ``requires_real_data``, and tests needing neither real
    data nor training with ``quick``."""
    for item in items:
        callspec = getattr(item, "callspec", None)
        if (
            callspec is not None
            and callspec.params.get("datastore_name")
            in REAL_DATA_DATASTORE_KINDS
        ):
            item.add_marker(pytest.mark.requires_real_data)
        if not (
            item.get_closest_marker("requires_real_data")
            or item.get_closest_marker("requires_training")
        ):
            item.add_marker(pytest.mark.quick)


def _fail_unmarked_example_datastore(kind):
    """Return a callable that fails the test constructing ``kind``."""

    def fail(*args, **kwargs):
        pytest.fail(
            f"This test constructs the '{kind}' example datastore, which "
            "needs real example data. Mark it with "
            "@pytest.mark.requires_real_data."
        )

    return fail


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Fail tests that construct a real example datastore without the
    ``requires_real_data`` marker, so that
    ``pytest -m "not requires_real_data"`` never needs the example data.

    Wrapping the whole test protocol, rather than using an autouse fixture,
    also covers module- and session-scoped fixtures set up for the test.
    """
    if item.get_closest_marker("requires_real_data"):
        return (yield)

    with pytest.MonkeyPatch.context() as mp:
        for kind in REAL_DATA_DATASTORE_KINDS:
            mp.setattr(
                DATASTORES[kind],
                "__init__",
                _fail_unmarked_example_datastore(kind),
            )
        # the npyfilesmeps example is downloaded before its datastore is built
        mp.setitem(
            globals(),
            "download_meps_example_reduced_dataset",
            _fail_unmarked_example_datastore("npyfilesmeps"),
        )
        return (yield)


def init_datastore_example(datastore_kind):
    if (
        datastore_kind == "npyfilesmeps"
        and DATASTORES_EXAMPLES["npyfilesmeps"] is None
    ):
        DATASTORES_EXAMPLES["npyfilesmeps"] = (
            download_meps_example_reduced_dataset()
        )

    datastore = init_datastore(
        datastore_kind=datastore_kind,
        config_path=DATASTORES_EXAMPLES[datastore_kind],
    )

    return datastore


def init_datastore_boundary_example(datastore_kind):
    datastore_boundary = init_datastore(
        datastore_kind=datastore_kind,
        config_path=DATASTORES_BOUNDARY_EXAMPLES[datastore_kind],
    )
    return datastore_boundary

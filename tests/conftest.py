import os
import pathlib
import re
import warnings
from collections.abc import Callable, Generator
from typing import Any

import pytest
import torch
import torch.distributed as dist
from hypothesis import strategies as st
from mpi4py import MPI

from beast.comm import shutdown_comm

comm = MPI.COMM_WORLD
mpi_size = comm.Get_size()
mpi_rank = comm.Get_rank()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--device",
        help="Device to run tests on (cpu or cuda)",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )


def pytest_configure(config: pytest.Config) -> None:
    # Register the custom mark to avoid PytestUnknownMarkWarning
    config.addinivalue_line(
        "markers",
        "dist(n_ranks): Mark test to run only when running parallel tests, and optionaly, only with the specified ranks",
    )
    config.addinivalue_line(
        "markers",
        "gpu: Mark test to run only when a CUDA device is available and selected",
    )

    warnings.filterwarnings("ignore", category=DeprecationWarning, module="torch")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch")


def pytest_runtest_setup(item: pytest.Item) -> None:
    # Check if the test has the 'dist' marker or the 'gpu' marker, and skip if the conditions are not met
    gpu_marker = item.get_closest_marker("gpu")
    if gpu_marker and (
        not torch.cuda.is_available()
        or item.config.getoption("--device") not in ["cuda", "gpu"]
    ):
        pytest.skip("Skipping GPU test since CUDA is not available or not selected.")

    skip_marker = item.get_closest_marker("dist")
    if skip_marker:
        ranks = int(skip_marker.args[0]) if len(skip_marker.args) == 1 else None
        if mpi_size < 2 or (ranks is not None and ranks != mpi_size):
            pytest.skip(
                f"Skipping distributed test, only {mpi_size} ranks available, but {ranks if ranks else '> 1'} required"
            )


@pytest.fixture(autouse=True)
def _reset_process_mesh() -> Generator[None, None, None]:
    """Tear down any process mesh a test created.

    ``beast.comm`` keeps the mesh in module-level state, so a test that builds
    one leaks it into every test that follows. That made outcomes depend on
    collection order -- ``test_save_checkpoint`` in particular assumes no mesh
    exists and only passed while the other distributed tests were erroring out
    before they could create one.
    """
    yield
    shutdown_comm()


@pytest.fixture(scope="session")
def device(request: Any) -> torch.device:
    device = request.config.getoption("--device")
    torch.set_default_device("cpu")
    if device == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")

    else:
        local_id = mpi_rank % torch.cuda.device_count()
        device = torch.device("cuda", local_id)
        return device


@pytest.fixture(autouse=True, scope="session")
def dist_env(device: torch.device) -> Generator[None, None, None]:
    """Initialize the distributed process group once for the entire test session."""
    if device.type == "cuda":
        torch.cuda.set_device(device)
        assert dist.is_nccl_available()
    else:
        assert dist.is_gloo_available()

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12345"

    dist.init_process_group(
        backend="nccl" if device.type == "cuda" else "gloo",
        rank=mpi_rank,
        world_size=mpi_size,
        device_id=device.index if device.type == "cuda" else None,
    )
    if not dist.is_initialized():
        raise RuntimeError("Process group initialization failed.")
    yield None
    dist.destroy_process_group()


@st.composite
def dist_st(
    draw: Callable[[st.SearchStrategy], Any], strategy: st.SearchStrategy
) -> Any:
    """Decorator to make a strategy MPI-aware."""
    # Get the strategy
    data = draw(strategy)

    # Broadcast the strategy to all ranks
    sync_data = comm.bcast(data, root=0)

    return sync_data


@pytest.fixture()
def shared_tmp_path(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    tmp_path: pathlib.Path | None = None
    if mpi_rank == 0:
        tmp_path = tmp_path_factory.mktemp("test_data")
    shared_path: pathlib.Path = comm.bcast(tmp_path, root=0)
    return shared_path


def transplanted_parameters(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Map every parameter of a converted model to the deterministic name it came from.

    A variational mean ``<module>._<var>_mean`` maps to ``<module>.<var>``, a
    parameter that was not converted keeps its name, spreads are left out.
    """
    return {
        re.sub(r"\._(\w+)_mean$", r".\1", name): parameter
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if not name.endswith("_log_std")
    }

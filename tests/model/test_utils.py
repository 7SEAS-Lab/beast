import math

import mpi4py.MPI as MPI
import pytest
import torch
import torch.distributed as dist
import torch_blue.vi as vi
import torch_blue.vi.distributions as vidist
from _pytest.mark.structures import ParameterSet
from conftest import transplanted_parameters
from jigsaw.modules import DistributedConvTranspose2d, DistributedLinear
from small_models import small_beast_config

from beast.comm import create_process_mesh_dict
from beast.model.beast_model import Beast
from beast.model.utils import convert_jigsaw_vi, count_model_parameters

WORLD_SIZE = MPI.COMM_WORLD.Get_size()


def _mesh(mesh_dims: list[int], id: str) -> ParameterSet:
    required = math.prod(mesh_dims)
    return pytest.param(
        mesh_dims,
        id=id,
        marks=pytest.mark.skipif(
            WORLD_SIZE != required,
            reason=f"mesh_dims {mesh_dims} needs {required} ranks, got {WORLD_SIZE}",
        ),
    )


MESH_DIMS = [
    _mesh([1, 1, 1, 1], "unsharded"),
    _mesh([1, 1, 1, 2], "channel2-only"),
    _mesh([1, 1, 2, 2], "spatial2-channel2"),
    _mesh([1, 1, 4, 2], "spatial4-channel2"),
]


# Selects between ``Transformer`` and ``NiceTransformer`` blocks (and their
# distributed variants); the latter add NiceNorm layers and their noise MLPs.
NICE_NORM = [
    pytest.param(False, id="plain"),
    pytest.param(True, id="nice"),
]


QK_NORM = [
    pytest.param(False, id="no-qk-norm"),
    pytest.param(True, id="qk-norm"),
]


def _build_sharded_model(
    small_config: dict,
    device: torch.device,
    mesh_dims: list[int],
) -> tuple[Beast, dict[str, dist.ProcessGroup]]:
    """Build a ``Beast`` on a process mesh; also return the mesh."""
    process_mesh_dict = create_process_mesh_dict(
        mesh_dims=mesh_dims, device_type=device.type
    )

    sharded_model = Beast(
        **small_config,
        dropout=1e-1,
        dtp_group=process_mesh_dict["DTP"],
        channel_group=process_mesh_dict["JChannel"],
        spatial_group=process_mesh_dict["JSpatial"],
        device=device,
    ).to(device)

    return sharded_model, process_mesh_dict


@pytest.mark.parametrize("mesh_dims", MESH_DIMS)
@pytest.mark.parametrize("nice_norm", NICE_NORM)
@pytest.mark.parametrize("qk_norm", QK_NORM)
def test_count_model_parameters_before_conversion(
    device: torch.device, mesh_dims: list[int], nice_norm: bool, qk_norm: bool
) -> None:
    """A sharded model's deterministic parameter count must match an
    equivalent, unsharded reference model's count.
    """
    small_config = small_beast_config(
        bayesian=False, nice_norm=nice_norm, qk_norm=qk_norm
    )

    reference_model = Beast(**small_config, dropout=1e-1, device=device)
    reference_count = sum(
        p.numel() for p in reference_model.parameters() if p.requires_grad
    )

    sharded_model, process_mesh_dict = _build_sharded_model(
        small_config, device, mesh_dims
    )
    sharded_count = count_model_parameters(
        sharded_model,
        process_mesh_dict=process_mesh_dict,
        pending_bayesian_conversion=False,
    )

    assert sharded_count == reference_count


@pytest.mark.parametrize("mesh_dims", MESH_DIMS)
@pytest.mark.parametrize("nice_norm", NICE_NORM)
@pytest.mark.parametrize("keep_weights", [False, True])
def test_convert_jigsaw_vi_keep_weights(
    device: torch.device, mesh_dims: list[int], nice_norm: bool, keep_weights: bool
) -> None:
    """With `keep_weights`, every weight becomes the mean of its distribution."""
    model, process_mesh_dict = _build_sharded_model(
        small_beast_config(nice_norm=nice_norm), device, mesh_dims
    )
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters(remove_duplicate=False)
    }

    convert_jigsaw_vi(
        model,
        process_mesh_dict["JChannel"],
        process_mesh_dict["JSpatial"],
        keep_weights=keep_weights,
    )

    after = transplanted_parameters(model)
    assert after.keys() == before.keys()
    converted = [
        name.removesuffix("._weight_mean") + ".weight"
        for name, _ in model.named_parameters(remove_duplicate=False)
        if name.endswith("._weight_mean")
    ]
    assert converted
    if keep_weights:
        for name, parameter in after.items():
            assert torch.equal(parameter, before[name]), name
    else:
        for name in converted:
            assert not torch.equal(after[name], before[name]), name


@pytest.mark.parametrize("mesh_dims", MESH_DIMS[1:])
@pytest.mark.parametrize("keep_weights", [False, True])
def test_convert_jigsaw_vi_initializes_like_unsharded_layer(
    device: torch.device, mesh_dims: list[int], keep_weights: bool
) -> None:
    """Sharded layers get the fan-in, and so the spreads, of the unsharded layer."""
    config = small_beast_config()
    sharded, process_mesh_dict = _build_sharded_model(config, device, mesh_dims)
    reference = Beast(**config, dropout=1e-1, device=device)
    distribution = vidist.Normal(std=0.15)

    convert_jigsaw_vi(
        sharded,
        process_mesh_dict["JChannel"],
        process_mesh_dict["JSpatial"],
        variational_distribution=distribution,
        keep_weights=keep_weights,
    )
    vi.convert_to_vimodule(reference, variational_distribution=distribution)

    reference_modules = dict(reference.named_modules())
    checked = 0
    for name, module in sharded.named_modules():
        if not isinstance(module, (DistributedLinear, DistributedConvTranspose2d)):
            continue
        expected = reference_modules[name]
        assert module._calculate_fan_in() == expected._calculate_fan_in(), name
        for spread, log_std in module.named_parameters(recurse=False):
            if spread.endswith("_log_std"):
                expected_log_std = getattr(expected, spread).unique()
                assert torch.equal(log_std.unique(), expected_log_std), name
        checked += 1
    assert checked

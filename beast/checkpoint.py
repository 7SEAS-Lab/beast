"""Utilities for saving and loading model checkpoints and state_dicts."""

import math
import re
import warnings
from typing import Any, Tuple, cast

import torch
import torch.distributed as dist
import torch_blue.vi as vi
from torch.nn.parallel import DistributedDataParallel as DDP

from beast.comm import get_process_group


def is_checkpoint_writer() -> bool:
    """Return whether this rank writes its JChannel shard's checkpoint file.

    Every rank in ``DDP`` (``DP x SP``) x ``JSpatial`` holds the same shard, so
    exactly one of them, rank 0 in both groups, writes it. Without a process
    mesh, global rank 0 writes.

    Returns
    -------
    bool
        True on the writing rank.
    """
    if not dist.is_initialized():
        return True
    try:
        ddp_group = get_process_group("DDP")
        spatial_group = get_process_group("JSpatial")
    except ValueError:
        return dist.get_rank() == 0
    return ddp_group.rank() == 0 and spatial_group.rank() == 0


def save_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    step: int | None,
    loss: float,
) -> str:
    """Save a checkpoint named ``cp-epoch{epoch}[-step{step}][-jc{rank}].pt``.

    Without a ``JChannel`` process group the model is assumed to be
    non-distributed and is written by global rank 0. Otherwise each channel
    rank writes its own shard, from the rank 0 of the ``DDP`` group.

    Parameters
    ----------
    checkpoint_path : str
        Directory to write the checkpoint to.
    model : torch.nn.Module
        Model to save.
    optimizer : torch.optim.Optimizer or None
        Optimizer to save.
    epoch : int
        Current epoch.
    step : int or None
        Current step (batch). Omitted from the file name if None or 0.
    loss : float
        Average loss value.

    Returns
    -------
    str
        Path of the checkpoint file, on every rank.
    """
    try:
        channel_group: dist.ProcessGroup | None = get_process_group("JChannel")

    except ValueError:
        channel_group = None

    channel_group_rank = -1 if channel_group is None else channel_group.rank()

    # Ensure loss is a plain float to avoid tensor attributes on save
    loss_value = float(loss) if isinstance(loss, (int, float, torch.Tensor)) else loss
    cp = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
        if optimizer is not None
        else None,
        "epoch": epoch,
        "step": step,
        "channel_group_rank": channel_group_rank,
        "loss": loss_value,
        "format": 1,
    }
    step_str = f"-step{step}" if step else ""
    channel_str = f"-jc{channel_group.rank()}" if channel_group else ""
    model_name = f"cp-epoch{epoch}" + step_str + channel_str

    if is_checkpoint_writer():
        torch.save(
            cp,
            f"{checkpoint_path}/{model_name}.pt",
            _use_new_zipfile_serialization=False,
        )
    return f"{checkpoint_path}/{model_name}.pt"


def load_checkpoint(
    checkpoint_path: str, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    """Load a checkpoint written by :func:`save_checkpoint`.

    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint file.
    map_location : str or torch.device, default: "cpu"
        Where to remap the stored tensors, as in :func:`torch.load`.

    Returns
    -------
    dict[str, Any]
        The checkpoint, with the keys ``model_state_dict``,
        ``optimizer_state_dict``, ``epoch``, ``step``, ``channel_group_rank``,
        ``loss`` and ``format``.
    """
    return cast(
        dict[str, Any],
        torch.load(checkpoint_path, map_location=map_location, weights_only=False),
    )


def parse_checkpoint_path(fname: str) -> dict[str, Any] | None:
    """Parse epoch, step and channel rank from a checkpoint file name.

    Parameters
    ----------
    fname : str
        File name of the form ``cp-epoch{n}[-step{n}][-jc{n}].pt``.

    Returns
    -------
    dict[str, Any] or None
        The keys ``epoch``, ``step``, ``jchannel_rank`` and ``fname``, with
        `math.inf` for a missing step or channel rank. None, with a warning,
        if `fname` does not match the pattern.
    """
    m = re.match(r"cp-epoch(\d+)(?:-step(\d+))?(?:-jc(\d+))?\.pt$", fname)
    if not m:
        warnings.warn(f"File {fname} does not match the beast cp naming pattern.")
        return None

    epoch, step, jchannel_rank = (
        int(m.group(1)),
        int(m.group(2)) if m.group(2) else math.inf,
        int(m.group(3)) if m.group(3) else math.inf,
    )

    return {
        "epoch": epoch,
        "step": step,
        "jchannel_rank": jchannel_rank,
        "fname": fname,
    }


def load_state_dict(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    model_state_dict: dict,
    optimizer_state_dict: dict,
    last_epoch: int,
) -> Tuple[torch.nn.Module, torch.optim.Optimizer | None, int]:
    """Load model and optimizer state, adapting to DDP-wrapped models.

    A ``module.`` key prefix is added or stripped as needed to match `model`.
    If loading fails, the error is printed on rank 0 and the returned epoch is 0.

    Parameters
    ----------
    model : torch.nn.Module
        Model to load the state into.
    optimizer : torch.optim.Optimizer or None
        Optimizer to load the state into.
    model_state_dict : dict
        State dict of the model.
    optimizer_state_dict : dict
        State dict of the optimizer.
    last_epoch : int
        Last completed epoch of the checkpoint.

    Returns
    -------
    tuple[torch.nn.Module, torch.optim.Optimizer or None, int]
        The model, the optimizer and the epoch to resume from.
    """
    # DDP checks
    is_state_dict_ddp = any(k.startswith("module.") for k in model_state_dict.keys())
    if isinstance(model, DDP) and not is_state_dict_ddp:
        model_state_dict = {f"module.{k}": v for k, v in model_state_dict.items()}
    elif not isinstance(model, DDP) and is_state_dict_ddp:
        model_state_dict = {
            k.replace("module.", "", 1): v for k, v in model_state_dict.items()
        }

    model.load_state_dict(model_state_dict)
    if optimizer is not None:
        optimizer.load_state_dict(optimizer_state_dict)
    start_epoch = last_epoch + 1 if last_epoch is not None else 0

    return (
        model,
        optimizer,
        start_epoch,
    )  # return optimizer regardless, even if it is None


class TransplantLayoutError(ValueError):
    """The model state of a checkpoint does not match the layout of the model."""


def transplant_weights(
    model: torch.nn.Module,
    checkpoint_file: str,
    map_location: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load the model state of a checkpoint into `model`, which keeps its layout.

    The checkpoint is typically deterministic, and `model` is converted to a
    Bayesian model afterwards, keeping the loaded weights as the means. A
    ``module.`` key prefix, written for a model wrapped in DDP, is stripped.

    Parameters
    ----------
    model : torch.nn.Module
        Model to load the weights into, not wrapped in DDP.
    checkpoint_file : str
        Path to a checkpoint written by :func:`save_checkpoint`, holding the
        shard of this rank.
    map_location : str or torch.device, default: "cpu"
        Where to remap the stored tensors, as in :func:`torch.load`.

    Returns
    -------
    dict[str, torch.Tensor]
        The loaded model state, without the ``module.`` prefix, to check the
        model against with :func:`verify_transplant`.

    Raises
    ------
    TransplantLayoutError
        If the keys or shapes of the model state differ from those of `model`,
        which is then left unchanged. To transplant the ``JChannel`` shards
        of a checkpoint into a single-process model, merge them with
        :func:`merge_channel_shards` and build the model with ``norm_shards``
        equal to the number of shards.
    """
    checkpoint = load_checkpoint(checkpoint_file, map_location=map_location)
    state_dict = {
        key.removeprefix("module."): tensor
        for key, tensor in checkpoint["model_state_dict"].items()
    }
    target = model.state_dict()
    missing = sorted(target.keys() - state_dict.keys())
    unexpected = sorted(state_dict.keys() - target.keys())
    shapes = [
        f"{key} {tuple(state_dict[key].shape)} != {tuple(target[key].shape)}"
        for key in sorted(target.keys() & state_dict.keys())
        if state_dict[key].shape != target[key].shape
    ]
    problems = [
        f"{len(keys)} {kind}, e.g. {keys[:3]}"
        for kind, keys in [
            ("missing keys", missing),
            ("unexpected keys", unexpected),
            ("differing shapes (checkpoint != model)", shapes),
        ]
        if keys
    ]
    if problems:
        raise TransplantLayoutError(
            f"{checkpoint_file} does not match the layout of the model: "
            f"{'; '.join(problems)}. It was probably written with a different "
            "number of JChannel ranks: merge its channel shards with "
            "beast.checkpoint.merge_channel_shards and transplant them into the "
            "single-process model built with norm_shards equal to the number of "
            "shards, or check the model configuration."
        )
    model.load_state_dict(state_dict, strict=True)
    return state_dict


def verify_transplant(
    model: torch.nn.Module, state_dict: dict[str, torch.Tensor]
) -> None:
    """Check that the parameters of `model` hold the transplanted weights.

    A variational parameter is compared with the source tensor of its
    variable if it is the primary parameter of its distribution, such as
    ``<module>._weight_mean`` with ``<module>.weight``, and skipped otherwise,
    such as the spread ``<module>._weight_log_std``. A parameter that was not
    converted is compared with the source tensor of the same name. The source
    tensors are cast to the dtype and device of the parameter and compared
    exactly.

    With an initialized process group, this is collective over the default
    group: every rank calls it, and every rank raises if any rank fails.

    Parameters
    ----------
    model : torch.nn.Module
        Model after :func:`transplant_weights`, converted to a Bayesian model
        or not, not wrapped in DDP.
    state_dict : dict[str, torch.Tensor]
        Source state dict returned by :func:`transplant_weights`.

    Raises
    ------
    RuntimeError
        If a parameter differs from its source tensor or has none, on any rank.
    """
    failed = []
    for prefix, module in model.named_modules(remove_duplicate=False):
        dot = f"{prefix}." if prefix else ""
        # Maps the variational parameters to their variable, or None for spreads.
        variables: dict[str, str | None] = {}
        if isinstance(module, vi.VIModule) and module.random_variables is not None:
            for var in module.random_variables:
                distribution = module.variational_distribution[var]
                if distribution is None:
                    continue
                for parameter in distribution.distribution_parameters:
                    name = module.variational_parameter_name(var, parameter)
                    primary = parameter == distribution.primary_parameter
                    variables[name] = var if primary else None
        for name, tensor in module.named_parameters(recurse=False):
            source = variables.get(name, name)
            if source is None:
                continue
            expected = state_dict.get(dot + source)
            if expected is None or not torch.equal(
                expected.to(device=tensor.device, dtype=tensor.dtype), tensor
            ):
                failed.append(dot + name)

    total = len(failed)
    if dist.is_initialized():
        counts = [0] * dist.get_world_size()
        dist.all_gather_object(counts, total)
        total = sum(counts)
    if total:
        raise RuntimeError(
            f"{total} parameter(s) on all ranks differ from the transplanted "
            f"weights or have none, {len(failed)} on this rank, e.g. {failed[:5]}."
        )


_BLOCK = r"transformer_(?:1|down|2)\.\d+"
"""Pattern of the module path of a transformer block in `~beast.model.Beast`."""

_QK_NORM = re.compile(rf"{_BLOCK}\.attention_block\.[qk]_norm\.(?:weight|bias)")
"""Pattern of the query and key norm parameters of a transformer block."""

_WEIGHT_LEAVES = ("weight", "_weight_mean", "_weight_log_std")
"""Names of the weight parameters, deterministic and variational."""

_BIAS_LEAVES = ("bias", "_bias_mean", "_bias_log_std")
"""Names of the bias parameters, deterministic and variational."""

_MERGE_RULES: list[tuple[re.Pattern[str], tuple[int, int], tuple[int, int]]] = [
    (re.compile(pattern), weight, bias)
    for pattern, weight, bias in [
        # Convolutions gather the input channels and shard the output channels.
        (r"patch_embedding|downsample", (0, 1), (0, 1)),
        # Transposed convolutions hold the output channels in weight dim 1.
        (r"upsample", (1, 1), (0, 1)),
        # The gathered input is [x_0, x_res_0, x_1, x_res_1], not [x, x_res].
        (r"patch_recovery", (1, 2), (0, 1)),
        # DistributedLinear: input dim of the weight and the output (bias) sharded.
        (
            rf"upsample_mix|{_BLOCK}\.(?:mlp\.linear[12]|attention_block\.head_concat)",
            (1, 1),
            (0, 1),
        ),
        # Rank r computes [q, k, v] of its heads, rows (3, heads // C, head_dim).
        (rf"{_BLOCK}\.attention_block\.qkv", (1, 3), (0, 3)),
        (rf"{_BLOCK}\.layer_norm[12]\.scale_shift\.linear1", (0, 1), (0, 1)),
        # Rank r computes [scale_r, shift_r]; NiceNorm expects [scale, shift].
        (rf"{_BLOCK}\.layer_norm[12]\.scale_shift\.linear2", (1, 2), (0, 2)),
        (rf"{_BLOCK}\.layer_norm[12]", (0, 1), (0, 1)),
    ]
]
"""Module path, ``(dim, groups)`` of the weight and of the bias for each channel-sharded layer.

The shards are concatenated along ``dim``. Each shard holds ``groups`` blocks
along dim 0, which are then reordered from shard-major to block-major.
"""


def _merge_shards(
    name: str, shards: list[torch.Tensor], stack_qk_norm: bool
) -> torch.Tensor:
    """Merge the ``JChannel`` shards of one parameter of a distributed Beast.

    Parameters
    ----------
    name : str
        Name of the parameter in the distributed model, with or without the
        ``module.`` prefix.
    shards : list[torch.Tensor]
        The parameter, or a tensor of its shape such as an optimizer state, of
        every channel rank, in rank order.
    stack_qk_norm : bool
        Whether to stack the query and key norms of the shards into a
        ``(C, head_dim)`` tensor, otherwise take the first shard.

    Returns
    -------
    torch.Tensor
        The tensor of the single-process model.

    Raises
    ------
    ValueError
        If `name` is not a parameter of a channel-sharded Beast.
    """
    stripped = name.removeprefix("module.")
    if _QK_NORM.fullmatch(stripped):
        return torch.stack(shards) if stack_qk_norm else shards[0]
    module, _, leaf = stripped.rpartition(".")
    for pattern, weight, bias in _MERGE_RULES:
        if not pattern.fullmatch(module):
            continue
        if leaf in _WEIGHT_LEAVES:
            dim, groups = weight
        elif leaf in _BIAS_LEAVES:
            dim, groups = bias
        else:
            break
        blocks: torch.Tensor = torch.cat(shards, dim).unflatten(
            0, (len(shards), groups, -1)
        )
        return blocks.transpose(0, 1).flatten(0, 2)
    raise ValueError(f"No channel merge rule for the parameter {name!r}")


def _rename(name: str, nice: bool) -> str:
    """Rename a parameter of the distributed Beast to its single-process name.

    Parameters
    ----------
    name : str
        Name in the distributed model.
    nice : bool
        Whether the model has NICE transformer blocks, whose MLP is ``MLP`` in
        the single-process model.

    Returns
    -------
    str
        Name in the single-process model.
    """
    name = name.replace(".scale_shift.", ".shift_scale_mlp.")
    return re.sub(r"(\.\d+)\.mlp\.", r"\1.MLP.", name) if nice else name


def _merge_named(
    named_shards: dict[str, list[torch.Tensor]], shard_qk_norm: bool | None
) -> dict[str, torch.Tensor]:
    """Merge the ``JChannel`` shards of the named tensors of a distributed Beast.

    Parameters
    ----------
    named_shards : dict[str, list[torch.Tensor]]
        The shards of every channel rank, in rank order, by parameter name in
        the distributed model.
    shard_qk_norm : bool or None
        Whether the query and key norms are sharded. If None, they are if they
        differ between the shards.

    Returns
    -------
    dict[str, torch.Tensor]
        The merged tensors, by parameter name in the single-process model. A
        single shard is only renamed.

    Raises
    ------
    ValueError
        If the shards of a tensor differ in shape, if `shard_qk_norm` is False
        but the query and key norms differ between the shards, or if a name is
        not a parameter of a channel-sharded Beast.
    """
    differ = [
        name
        for name, shards in named_shards.items()
        if _QK_NORM.fullmatch(name.removeprefix("module."))
        and not all(torch.equal(s, shards[0]) for s in shards[1:])
    ]
    if differ and shard_qk_norm is False:
        raise ValueError(
            f"shard_qk_norm is False, but {len(differ)} query and key norms "
            f"differ between the channel shards, e.g. {differ[0]!r}"
        )
    stack_qk_norm = bool(differ) if shard_qk_norm is None else shard_qk_norm
    nice = any(".scale_shift." in name for name in named_shards)
    merged = {}
    for name, shards in named_shards.items():
        shapes = {tuple(s.shape) for s in shards}
        if len(shapes) > 1:
            raise ValueError(f"The shards of {name!r} differ in shape: {shapes}")
        merged[_rename(name, nice)] = (
            shards[0]
            if len(shards) == 1
            else _merge_shards(name, shards, stack_qk_norm)
        )
    return merged


def _canonical_names(state_dict: dict[str, torch.Tensor]) -> dict[str, str]:
    """Map every key of a Beast state dict to the first key of the same tensor.

    The ``params.*`` entries of `~beast.model.Beast` re-register its layers, so
    they share storage with a parameter outside ``params``.

    Parameters
    ----------
    state_dict : dict[str, torch.Tensor]
        State dict, with or without the ``module.`` prefix.

    Returns
    -------
    dict[str, str]
        The key of the first entry outside ``params`` holding the same tensor,
        by key.

    Raises
    ------
    ValueError
        If a ``params.*`` entry shares no storage with an entry outside
        ``params``, e.g. because the state dict was copied tensor by tensor.
    """
    owners: dict[tuple[int, torch.Size, tuple[int, ...]], str] = {}
    canonical = {}
    for key, tensor in state_dict.items():
        ident = (tensor.data_ptr(), tensor.shape, tensor.stride())
        if key.removeprefix("module.").startswith("params."):
            if ident not in owners:
                raise ValueError(
                    f"{key!r} shares no storage with an entry outside params; "
                    "load the state dict with torch.load to keep the sharing"
                )
            canonical[key] = owners[ident]
        else:
            canonical[key] = owners.setdefault(ident, key)
    return canonical


def parameter_names_from_state_dict(state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Return the parameter names of a Beast state dict in ``named_parameters`` order.

    Each tensor is named by its first key, which skips the ``params.*`` aliases.
    Beast has no buffers, so these are the names of ``named_parameters()``.

    Parameters
    ----------
    state_dict : dict[str, torch.Tensor]
        State dict of a Beast, with or without the ``module.`` prefix.

    Returns
    -------
    list[str]
        Names of the distinct tensors, in state dict order.
    """
    return [key for key, first in _canonical_names(state_dict).items() if key == first]


def merge_channel_shards(
    state_dicts: list[dict[str, torch.Tensor]], *, shard_qk_norm: bool | None = None
) -> dict[str, torch.Tensor]:
    """Merge the ``JChannel`` checkpoints of a distributed Beast into one state dict.

    The result loads with ``strict=True`` into the single-process Beast built
    with ``norm_shards`` equal to the number of shards and the same options,
    made variational like the distributed one if it is Bayesian. Its inputs
    and outputs are the concatenation of those of the channel ranks, in rank
    order. The ``params.*`` entries are the merged tensors of the layers they
    alias, and a ``module.`` key prefix is kept.

    Parameters
    ----------
    state_dicts : list[dict[str, torch.Tensor]]
        Model state dicts of every channel rank, in rank order, as saved by
        :func:`save_checkpoint` and loaded with :func:`load_checkpoint`.
    shard_qk_norm : bool, optional
        Whether the model was built with ``shard_qk_norm``, so that each shard
        has its own query and key norms. Inferred from whether they differ
        between the shards if None.

    Returns
    -------
    dict[str, torch.Tensor]
        State dict of the single-process model.

    Raises
    ------
    ValueError
        If the state dicts differ in keys or shapes, hold a key that is not a
        parameter of a channel-sharded Beast, or have query and key norms that
        differ between the shards although `shard_qk_norm` is False.
    """
    first = state_dicts[0]
    for rank, state_dict in enumerate(state_dicts[1:], start=1):
        if state_dict.keys() != first.keys():
            raise ValueError(
                f"The keys of shard {rank} differ from those of shard 0: "
                f"{sorted(state_dict.keys() ^ first.keys())}"
            )
    canonical = _canonical_names(first)
    merged = _merge_named(
        {
            key: [state_dict[key] for state_dict in state_dicts]
            for key, owner in canonical.items()
            if key == owner
        },
        shard_qk_norm,
    )
    nice = any(".scale_shift." in key for key in first)
    return {
        _rename(key, nice): merged[_rename(owner, nice)]
        for key, owner in canonical.items()
    }


def merge_channel_shards_optimizer(
    optimizer_state_dicts: list[dict[str, Any]],
    source_names: list[str],
    target_names: list[str],
    *,
    shard_qk_norm: bool | None = None,
) -> dict[str, Any]:
    """Merge the ``JChannel`` optimizer states of a distributed Beast.

    Each per-parameter state tensor is merged like its parameter in
    :func:`merge_channel_shards`. The parameter groups keep their options, with
    the parameters renumbered to the target optimizer.

    Parameters
    ----------
    optimizer_state_dicts : list[dict[str, Any]]
        Optimizer state dicts of every channel rank, in rank order.
    source_names : list[str]
        Names of the parameters of the distributed model in the order the
        optimizer received them, group by group, which is the order of their
        indices in the state dict. With a single parameter group, these are
        given by :func:`parameter_names_from_state_dict`.
    target_names : list[str]
        Names of the parameters of the single-process model in the order the
        target optimizer receives them. Each parameter group must hold the
        same parameters as in the source optimizer, in model order.
    shard_qk_norm : bool, optional
        Whether the query and key norms are sharded, as in
        :func:`merge_channel_shards`. Inferred from the states if None.

    Returns
    -------
    dict[str, Any]
        State dict for the optimizer of the single-process model.

    Raises
    ------
    ValueError
        If the shards differ in their parameter groups, stored states or
        steps, if `source_names` and `target_names` do not name the same
        parameters, or if a parameter group of the target is not a contiguous
        range of `target_names`.
    """
    first = optimizer_state_dicts[0]
    for rank, state_dict in enumerate(optimizer_state_dicts[1:], start=1):
        if state_dict["param_groups"] != first["param_groups"]:
            raise ValueError(
                f"The parameter groups of shard {rank} differ from shard 0"
            )
        if {i: s.keys() for i, s in state_dict["state"].items()} != {
            i: s.keys() for i, s in first["state"].items()
        }:
            raise ValueError(f"The stored states of shard {rank} differ from shard 0")
    n_params = sum(len(group["params"]) for group in first["param_groups"])
    if n_params != len(source_names):
        raise ValueError(
            f"The optimizer has {n_params} parameters, but {len(source_names)} "
            "source names are given"
        )
    nice = any(".scale_shift." in name for name in source_names)
    renamed = [_rename(name.removeprefix("module."), nice) for name in source_names]
    target_index = {
        name.removeprefix("module."): i for i, name in enumerate(target_names)
    }
    if sorted(renamed) != sorted(target_index):
        raise ValueError(
            "source_names and target_names do not name the same parameters: "
            f"{sorted(set(renamed) ^ target_index.keys())}"
        )

    state: dict[int, dict[str, Any]] = {
        target_index[renamed[i]]: {} for i in first["state"]
    }
    for key in {key for s in first["state"].values() for key in s}:
        named_shards = {
            source_names[i]: [s["state"][i][key] for s in optimizer_state_dicts]
            for i in first["state"]
        }
        if key == "step":
            for name, steps in named_shards.items():
                if not all(torch.equal(step, steps[0]) for step in steps[1:]):
                    raise ValueError(f"The step of {name!r} differs between the shards")
            merged = {
                _rename(n.removeprefix("module."), nice): s[0]
                for n, s in named_shards.items()
            }
        else:
            merged = {
                name.removeprefix("module."): tensor
                for name, tensor in _merge_named(named_shards, shard_qk_norm).items()
            }
        for name, value in merged.items():
            state[target_index[name]][key] = value

    param_groups = [
        {**group, "params": sorted(target_index[renamed[i]] for i in group["params"])}
        for group in first["param_groups"]
    ]
    if [i for group in param_groups for i in group["params"]] != list(
        range(len(target_names))
    ):
        raise ValueError(
            "The parameter groups are not contiguous ranges of target_names; list "
            "the target parameters in the order the optimizer receives them"
        )
    return {"state": state, "param_groups": param_groups}

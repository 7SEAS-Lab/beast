import copy
import pathlib
import re
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch_blue.vi as vi
import torch_blue.vi.distributions as vidist
from conftest import transplanted_parameters
from small_models import SMALL_BEAST_OVERRIDES, small_beast_config

from beast.checkpoint import (
    TransplantLayoutError,
    is_checkpoint_writer,
    load_checkpoint,
    load_state_dict,
    merge_channel_shards,
    merge_channel_shards_optimizer,
    parameter_names_from_state_dict,
    save_checkpoint,
    transplant_weights,
    verify_transplant,
)
from beast.comm import create_process_mesh_dict, get_process_group, wrap_ddp
from beast.layers.nice_norm import NiceNorm
from beast.model import Beast, convert_jigsaw_vi, get_model
from beast.utils import set_all_seeds


class TestCheckpoint:
    def test_save_checkpoint(
        self,
        shared_tmp_path: pathlib.Path,
    ) -> None:
        """Test to save and load a dummy model. If running distributed, assumes only ddp group, so a single checkpoint should be written."""
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters())
        loss_value = 1.2

        full_path = save_checkpoint(
            str(shared_tmp_path), model, optimizer, epoch=0, step=1, loss=loss_value
        )
        dist.barrier()
        checkpoint_list = list(shared_tmp_path.iterdir())
        assert len(checkpoint_list) == 1

        checkpoint = load_checkpoint(full_path)

        assert isinstance(checkpoint["model_state_dict"], dict)
        assert isinstance(checkpoint["optimizer_state_dict"], dict)
        assert isinstance(checkpoint["epoch"], int)
        assert isinstance(checkpoint["step"], int)
        assert checkpoint["loss"] == loss_value

    @pytest.mark.dist(4)
    def test_dist_save_checkpoint(
        self,
        shared_tmp_path: pathlib.Path,
    ) -> None:
        """Test to save and load a dummy model. DTP parallelism, should produce two checkpoint files."""
        create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters())
        loss_value = 1.2

        full_path = save_checkpoint(
            str(shared_tmp_path), model, optimizer, epoch=0, step=1, loss=loss_value
        )
        dist.barrier()
        checkpoint_list = list(shared_tmp_path.iterdir())
        assert len(checkpoint_list) == 2
        checkpoint = load_checkpoint(full_path)

        assert isinstance(checkpoint["model_state_dict"], dict)
        assert isinstance(checkpoint["optimizer_state_dict"], dict)
        assert isinstance(checkpoint["epoch"], int)
        assert isinstance(checkpoint["step"], int)
        assert checkpoint["loss"] == loss_value

    @pytest.mark.dist(4)
    @pytest.mark.parametrize(
        "mesh_dims", [[1, 1, 2, 2], [1, 1, 4, 1], [2, 1, 2, 1], [1, 2, 2, 1]]
    )
    def test_one_writer_per_channel_shard(
        self, device: torch.device, mesh_dims: list[int]
    ) -> None:
        """Exactly one rank per JChannel shard writes, also with JSpatial > 1."""
        create_process_mesh_dict(mesh_dims=mesh_dims)
        writers = torch.zeros(mesh_dims[-1], device=device)
        writers[get_process_group("JChannel").rank()] = float(is_checkpoint_writer())
        dist.all_reduce(writers)
        assert writers.tolist() == [1.0] * mesh_dims[-1]

    @pytest.mark.gpu
    @pytest.mark.dist(4)
    @pytest.mark.parametrize("bayesian", [False, True])
    @pytest.mark.parametrize("mesh_dims", [[4, 1, 1, 1], [1, 1, 2, 2]])
    def test_save_beast_checkpoint(
        self,
        device: torch.device,
        shared_tmp_path: pathlib.Path,
        bayesian: bool,
        mesh_dims: list[int],
    ) -> None:
        """Test that initializing, saving, and loading beast works."""
        create_process_mesh_dict(mesh_dims=mesh_dims)
        channel_group = get_process_group("JChannel")
        spatial_group = get_process_group("JSpatial")
        dtp_group = get_process_group("DTP")

        config = small_beast_config()
        model = get_model(
            "BEASTLING",
            **SMALL_BEAST_OVERRIDES,
            dropout=0 if bayesian else 1e-1,
            bayesian=bayesian,
            device=device,
            dtp_group=dtp_group,
            channel_group=channel_group,
            spatial_group=spatial_group,
        ).to(device)
        if bayesian:
            convert_jigsaw_vi(model, channel_group, spatial_group)
            # torch types Module attributes as Tensor | Module only.
            model.return_log_probs = False  # type: ignore[assignment]

        dist.barrier()
        model = wrap_ddp(
            model,
            device_id=device.index,
            ddp_group=get_process_group("DDP"),
        )

        input_beastling = torch.rand(
            2,
            config["in_channels"] // channel_group.size(),
            config["height"],
            config["width"] // spatial_group.size(),
            device=device,
        )
        with torch.no_grad():
            set_all_seeds(42)
            if bayesian:
                output_native = model(input_beastling, samples=2)
            else:
                output_native = model(input_beastling)

        optimizer = torch.optim.AdamW(model.parameters())
        loss_value = 1.2

        full_path = save_checkpoint(
            str(shared_tmp_path), model, optimizer, epoch=0, step=1, loss=loss_value
        )
        dist.barrier()

        checkpoint_list = list(shared_tmp_path.iterdir())
        assert len(checkpoint_list) == channel_group.size()

        checkpoint = load_checkpoint(full_path)

        assert isinstance(checkpoint["model_state_dict"], dict)
        assert isinstance(checkpoint["optimizer_state_dict"], dict)
        assert isinstance(checkpoint["epoch"], int)
        assert isinstance(checkpoint["step"], int)
        assert checkpoint["loss"] == loss_value

        model_loaded, optimizer_loaded, start_epoch = load_state_dict(
            model,
            optimizer,
            checkpoint["model_state_dict"],
            checkpoint["optimizer_state_dict"],
            checkpoint["epoch"],
        )

        with torch.no_grad():
            set_all_seeds(42)
            if bayesian:
                output_loaded = model_loaded(input_beastling, samples=2)
            else:
                output_loaded = model_loaded(input_beastling)
        assert torch.allclose(output_loaded, output_native)


def _small_beast(seed: int, device: torch.device, **overrides: Any) -> Beast:
    set_all_seeds(seed)
    return Beast(**small_beast_config(**overrides), dropout=1e-1, device=device)


def _assert_transplanted(
    model: torch.nn.Module, source: dict[str, torch.Tensor]
) -> None:
    """Compare the means and unconverted parameters of `model` with `source`."""
    transplanted = transplanted_parameters(model)
    assert transplanted.keys() == source.keys()
    for name, tensor in source.items():
        assert torch.equal(transplanted[name], tensor), name


@pytest.mark.parametrize("ddp_prefix", [False, True])
def test_transplant_weights_round_trip(
    tmp_path: pathlib.Path, device: torch.device, ddp_prefix: bool
) -> None:
    source = _small_beast(0, device)
    prefix = "module." if ddp_prefix else ""
    state = {f"{prefix}{k}": v for k, v in source.state_dict().items()}
    torch.save({"model_state_dict": state}, tmp_path / "cp.pt")

    model = _small_beast(1, device)
    loaded = transplant_weights(model, str(tmp_path / "cp.pt"))

    assert loaded.keys() == source.state_dict().keys()
    for key, tensor in source.state_dict().items():
        assert torch.equal(model.state_dict()[key], tensor), key
    verify_transplant(model, loaded)

    vi.convert_to_vimodule(model, keep_weights=True)
    verify_transplant(model, loaded)
    _assert_transplanted(model, dict(source.named_parameters(remove_duplicate=False)))


@pytest.mark.dist(4)
@pytest.mark.parametrize("mesh_dims", [[1, 1, 2, 2], [2, 1, 1, 2]])
@pytest.mark.parametrize("nice_norm", [False, True])
def test_dist_transplant_weights_round_trip(
    shared_tmp_path: pathlib.Path,
    device: torch.device,
    mesh_dims: list[int],
    nice_norm: bool,
) -> None:
    """Each rank transplants its shard and keeps it as the means."""
    groups = create_process_mesh_dict(mesh_dims=mesh_dims, device_type=device.type)
    mesh = {
        "dtp_group": groups["DTP"],
        "channel_group": groups["JChannel"],
        "spatial_group": groups["JSpatial"],
        "nice_norm": nice_norm,
    }
    source = _small_beast(0, device, **mesh)
    path = save_checkpoint(str(shared_tmp_path), source, None, 0, None, 0.0)
    dist.barrier()

    model = _small_beast(1, device, **mesh)
    loaded = transplant_weights(model, path)
    for key, tensor in source.state_dict().items():
        assert torch.equal(model.state_dict()[key], tensor), key

    convert_jigsaw_vi(model, groups["JChannel"], groups["JSpatial"], keep_weights=True)
    verify_transplant(model, loaded)
    _assert_transplanted(model, dict(source.named_parameters(remove_duplicate=False)))


def _rename_first_key(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    first = next(iter(state))
    return {f"renamed.{k}" if k == first else k: v for k, v in state.items()}


@pytest.mark.parametrize(
    ("overrides", "edit"),
    [
        pytest.param({"embed_dim": 32}, dict, id="other-config"),
        pytest.param({}, _rename_first_key, id="renamed-key"),
    ],
)
def test_transplant_weights_rejects_other_layout(
    tmp_path: pathlib.Path,
    device: torch.device,
    overrides: dict[str, Any],
    edit: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
) -> None:
    source = _small_beast(0, device, **overrides)
    torch.save({"model_state_dict": edit(source.state_dict())}, tmp_path / "cp.pt")
    model = _small_beast(1, device)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    with pytest.raises(TransplantLayoutError, match="merge its channel shards"):
        transplant_weights(model, str(tmp_path / "cp.pt"))

    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[key]), key


def _converted_sequential(
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    set_all_seeds(0)
    source = torch.nn.Sequential(
        torch.nn.Linear(4, 3), torch.nn.LayerNorm(3), torch.nn.Linear(3, 2)
    )
    model = copy.deepcopy(source).to(dtype)
    vi.convert_to_vimodule(model, keep_weights=True)
    return model, source.state_dict()


def test_verify_transplant_casts_source_to_parameter_dtype() -> None:
    model, source = _converted_sequential(torch.bfloat16)
    assert not torch.equal(
        model.get_parameter("0._weight_mean").float(), source["0.weight"]
    )
    verify_transplant(model, source)


def test_verify_transplant_detects_changed_weight() -> None:
    model, source = _converted_sequential()
    with torch.no_grad():
        model.get_parameter("2._weight_mean")[0, 0] += 1

    with pytest.raises(RuntimeError, match=r"\['2\._weight_mean'\]"):
        verify_transplant(model, source)


@pytest.mark.parametrize(
    ("key", "parameter"),
    [("0.bias", "0._bias_mean"), ("1.weight", "1.weight")],
)
def test_verify_transplant_detects_missing_source(key: str, parameter: str) -> None:
    model, source = _converted_sequential()
    del source[key]

    with pytest.raises(RuntimeError, match=re.escape(f"['{parameter}']")):
        verify_transplant(model, source)


@pytest.mark.dist()
def test_verify_transplant_raises_on_every_rank() -> None:
    model, source = _converted_sequential()
    if dist.get_rank() == 0:
        with torch.no_grad():
            model.get_parameter("0._bias_mean")[0] += 1

    with pytest.raises(RuntimeError, match="1 parameter"):
        verify_transplant(model, source)


MERGE_VARIANTS = {
    "bayesian-nice-sharded-qk": dict(
        bayesian=True, nice_norm=True, qk_norm=True, shard_qk_norm=True
    ),
    "deterministic-qk": dict(bayesian=False, nice_norm=False, qk_norm=True),
}

LOW_LR_KEYS = ("patch_embedding", "downsample", "upsample", "patch_recovery")


def _optimizer_order(names: list[str]) -> list[str]:
    """Order parameter names like the two AdamW groups of GrandBellbeast."""
    low = [n for n in names if any(k in n for k in LOW_LR_KEYS)]
    return low + [n for n in names if n not in low]


def _adamw(model: torch.nn.Module) -> torch.optim.AdamW:
    params = dict(model.named_parameters())
    order = _optimizer_order(list(params))
    n_low = sum(any(k in n for k in LOW_LR_KEYS) for n in order)
    return torch.optim.AdamW(
        [
            {"params": [params[n] for n in order[:n_low]], "lr": 1e-4},
            {"params": [params[n] for n in order[n_low:]], "lr": 1e-3},
        ],
        betas=(0.9, 0.9),
        eps=1e-6,
        weight_decay=0,
    )


def _forward(model: torch.nn.Module, x: torch.Tensor, bayesian: bool) -> torch.Tensor:
    set_all_seeds(7)
    out: torch.Tensor = model(x, samples=1) if bayesian else model(x)
    return out


def _perturb_shards(model: torch.nn.Module, rank: int, shard_qk_norm: bool) -> None:
    """Make every shard differ, but keep the norms replicated over JChannel equal."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            replicated = "_norm." in name and "attention_block" in name
            torch.manual_seed(100 + (0 if replicated and not shard_qk_norm else rank))
            p.add_(0.1 * torch.randn_like(p))


def _gather_output(
    out_local: torch.Tensor,
    spatial_group: dist.ProcessGroup,
    channel_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Gather the output shards of a ``[1, 1, 2, 2]`` mesh into the full output."""
    gathered = out_local.detach()
    for group, dim in ((spatial_group, -1), (channel_group, -3)):
        parts = [torch.empty_like(gathered) for _ in range(2)]
        dist.all_gather(parts, gathered.contiguous(), group=group)
        gathered = torch.cat(parts, dim=dim)
    return gathered


# JSpatial is 2: gloo cannot run the halo exchange of DistributedRoll within one rank.
@pytest.mark.dist(4)
@pytest.mark.parametrize("variant", MERGE_VARIANTS)
def test_merged_channel_shards_match_distributed_model(
    variant: str, device: torch.device, shared_tmp_path: pathlib.Path
) -> None:
    """The merged checkpoint gives the outputs and the next optimizer step of the distributed model."""
    config = small_beast_config(**MERGE_VARIANTS[variant])
    bayesian = config["bayesian"]
    shard_qk_norm = config.get("shard_qk_norm", False)
    mesh = create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
    channel_group, spatial_group = mesh["JChannel"], mesh["JSpatial"]
    rank = channel_group.rank()

    torch.manual_seed(0)
    model: torch.nn.Module = Beast(
        **config,
        device=device,
        dtp_group=mesh["DTP"],
        channel_group=channel_group,
        spatial_group=spatial_group,
    )
    if bayesian:
        convert_jigsaw_vi(model, channel_group, spatial_group)
        model.return_log_probs = False  # type: ignore[assignment]
    _perturb_shards(model, rank, shard_qk_norm)
    model = wrap_ddp(model, device_id=None, ddp_group=mesh["DDP"]).eval()
    assert parameter_names_from_state_dict(model.state_dict()) == [
        n for n, _ in model.named_parameters()
    ]
    optimizer = _adamw(model)

    torch.manual_seed(1)
    x = torch.randn(2, config["in_channels"], config["height"], config["width"])
    x_local = x.chunk(2, dim=1)[rank].chunk(2, dim=-1)[spatial_group.rank()]
    _forward(model, x_local, bayesian).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad()

    path = save_checkpoint(str(shared_tmp_path), model, optimizer, 0, 1, 0.0)
    dist.barrier()
    shards = [load_checkpoint(path.replace(f"jc{rank}", f"jc{r}")) for r in (0, 1)]
    source_state = shards[0]["model_state_dict"]
    state = merge_channel_shards([s["model_state_dict"] for s in shards])

    torch.manual_seed(0)
    seq = Beast(**config, norm_shards=2, device=device).eval()
    if bayesian:
        vi.utils.convert.ban_convert(NiceNorm, ban_mode="submodule")
        vi.convert_to_vimodule(
            seq,
            variational_distribution=vidist.Normal(std=0.15),
            prior=vidist.Normal(),
            rescale_prior=False,
            kaiming_initialization=True,
            prior_initialization=False,
            return_log_probs=True,
            keep_weights=False,
        )
        seq.return_log_probs = False  # type: ignore[assignment]
    seq_optimizer = _adamw(seq)
    optimizer_state = merge_channel_shards_optimizer(
        [s["optimizer_state_dict"] for s in shards],
        _optimizer_order(parameter_names_from_state_dict(source_state)),
        _optimizer_order([n for n, _ in seq.named_parameters()]),
    )
    load_state_dict(seq, seq_optimizer, state, optimizer_state, 0)
    # The params.* aliases share storage with the merged tensors.
    assert parameter_names_from_state_dict(state) == [
        f"module.{n}" for n, _ in seq.named_parameters()
    ]

    # Every weight sample is its mean. A standard deviation of exactly 0 gives
    # NaN gradients in the local reparametrization of torch_blue.
    with torch.no_grad():
        for m in (model, seq):
            for name, p in m.named_parameters():
                if name.endswith("_log_std"):
                    p.fill_(-30.0)

    out_local = _forward(model, x_local, bayesian)
    gathered = _gather_output(out_local, spatial_group, channel_group)
    out = _forward(seq, x, bayesian)
    torch.testing.assert_close(out, gathered, rtol=1e-4, atol=1e-5)

    out_local.square().sum().backward()
    optimizer.step()
    out.square().sum().backward()
    seq_optimizer.step()

    path = save_checkpoint(str(shared_tmp_path), model, optimizer, 1, 2, 0.0)
    dist.barrier()
    stepped = merge_channel_shards(
        [
            load_checkpoint(path.replace(f"jc{rank}", f"jc{r}"))["model_state_dict"]
            for r in (0, 1)
        ]
    )
    for key, value in seq.state_dict().items():
        # The k_norm shift has no effect on the attention: its gradient is
        # round-off, which Adam scales to full steps.
        if "k_norm.bias" in key:
            continue
        torch.testing.assert_close(
            value, stepped[f"module.{key}"], rtol=1e-4, atol=1e-5, msg=key
        )


@pytest.mark.dist(4)
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(
            dict(nice_norm=True, qk_norm=True, shard_qk_norm=True),
            id="nice-sharded-qk",
        ),
        pytest.param(dict(nice_norm=False, qk_norm=True), id="qk"),
    ],
)
def test_transplant_merged_channel_shards_into_single_process_model(
    overrides: dict[str, Any],
    device: torch.device,
    shared_tmp_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """A shard does not transplant into the single-process model, the merged shards do."""
    config = small_beast_config(**overrides)
    mesh = create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
    channel_group, spatial_group = mesh["JChannel"], mesh["JSpatial"]
    rank = channel_group.rank()

    torch.manual_seed(0)
    model: torch.nn.Module = Beast(
        **config,
        device=device,
        dtp_group=mesh["DTP"],
        channel_group=channel_group,
        spatial_group=spatial_group,
    )
    _perturb_shards(model, rank, config.get("shard_qk_norm", False))
    model = wrap_ddp(model, device_id=None, ddp_group=mesh["DDP"]).eval()
    path = save_checkpoint(str(shared_tmp_path), model, None, 0, None, 0.0)
    dist.barrier()

    torch.manual_seed(1)
    seq = Beast(**config, norm_shards=2, device=device).eval()
    with pytest.raises(TransplantLayoutError, match="merge_channel_shards"):
        transplant_weights(seq, path)

    merged = merge_channel_shards(
        [
            load_checkpoint(path.replace(f"jc{rank}", f"jc{r}"), device)[
                "model_state_dict"
            ]
            for r in (0, 1)
        ]
    )
    torch.save({"model_state_dict": merged}, tmp_path / "merged.pt")
    loaded = transplant_weights(seq, str(tmp_path / "merged.pt"), device)

    torch.manual_seed(2)
    x = torch.randn(
        2, config["in_channels"], config["height"], config["width"], device=device
    )
    x_local = x.chunk(2, dim=1)[rank].chunk(2, dim=-1)[spatial_group.rank()]
    with torch.no_grad():
        gathered = _gather_output(
            _forward(model, x_local, False), spatial_group, channel_group
        )
        out = _forward(seq, x, False)
    torch.testing.assert_close(out, gathered, rtol=1e-4, atol=1e-5)

    vi.utils.convert.ban_convert(NiceNorm, ban_mode="submodule")
    vi.convert_to_vimodule(seq, keep_weights=True)
    assert any(name.endswith("_mean") for name, _ in seq.named_parameters())
    verify_transplant(seq, loaded)
    _assert_transplanted(seq, {k.removeprefix("module."): v for k, v in merged.items()})


def _shard(w: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"module.upsample_mix.weight": w, "module.upsample_mix.bias": b}


def test_merge_channel_shards_concatenates_and_keeps_prefix() -> None:
    w, b = torch.randn(4, 6), torch.randn(4)
    shards = [_shard(w[:, :3], b[:2]), _shard(w[:, 3:], b[2:])]

    merged = merge_channel_shards(shards)

    assert merged.keys() == shards[0].keys()
    assert torch.equal(merged["module.upsample_mix.weight"], w)
    assert torch.equal(merged["module.upsample_mix.bias"], b)


def test_merge_channel_shards_regenerates_aliases() -> None:
    shards = []
    for _ in range(2):
        weight = torch.randn(3, 4, 2, 2)
        shards.append(
            {"patch_embedding.weight": weight, "params.low_lr.0.weight": weight}
        )

    merged = merge_channel_shards(shards)

    assert merged["params.low_lr.0.weight"] is merged["patch_embedding.weight"]
    assert merged["patch_embedding.weight"].shape == (6, 4, 2, 2)


def test_merge_channel_shards_single_shard_only_renames() -> None:
    weight = torch.randn(8, 4)
    key = "transformer_1.0.layer_norm1.scale_shift.linear1.weight"
    shard = {key: weight, "transformer_1.0.mlp.linear1.weight": weight.T}

    merged = merge_channel_shards([shard])

    assert merged.keys() == {
        "transformer_1.0.layer_norm1.shift_scale_mlp.linear1.weight",
        "transformer_1.0.MLP.linear1.weight",
    }
    assert (
        merged["transformer_1.0.layer_norm1.shift_scale_mlp.linear1.weight"] is weight
    )


def test_merge_channel_shards_rejects_unknown_key() -> None:
    shard = {"head.weight": torch.zeros(2)}
    with pytest.raises(ValueError, match="'head.weight'"):
        merge_channel_shards([shard, shard])


def test_merge_channel_shards_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="differ in shape"):
        merge_channel_shards(
            [{"downsample.bias": torch.zeros(2)}, {"downsample.bias": torch.zeros(3)}]
        )


def test_merge_channel_shards_rejects_unshared_alias() -> None:
    shard = {"downsample.bias": torch.zeros(2), "params.low_lr.1.bias": torch.zeros(2)}
    with pytest.raises(ValueError, match="shares no storage"):
        merge_channel_shards([shard, shard])


@pytest.mark.parametrize("shard_qk_norm", [None, True, False])
def test_merge_channel_shards_qk_norm(shard_qk_norm: bool | None) -> None:
    key = "transformer_2.1.attention_block.q_norm.weight"
    norms = [torch.randn(4), torch.randn(4)]
    shards = [{key: n} for n in norms]

    if shard_qk_norm is False:
        with pytest.raises(ValueError, match="differ between the channel shards"):
            merge_channel_shards(shards, shard_qk_norm=shard_qk_norm)
        replicated = merge_channel_shards([{key: norms[0]}] * 2, shard_qk_norm=False)
        assert torch.equal(replicated[key], norms[0])
    else:
        merged = merge_channel_shards(shards, shard_qk_norm=shard_qk_norm)
        assert torch.equal(merged[key], torch.stack(norms))


def test_merge_channel_shards_optimizer_remaps_groups() -> None:
    names = ["upsample_mix.weight", "transformer_1.0.layer_norm1.weight"]
    states: list[dict[str, Any]] = [
        {
            "state": {
                i: {"step": torch.tensor(1.0), "exp_avg": torch.full((2, 1), r + i)}
                for i in range(2)
            },
            "param_groups": [{"lr": 0.1, "params": [0]}, {"lr": 1.0, "params": [1]}],
        }
        for r in range(2)
    ]
    states[0]["state"][1]["exp_avg"] = torch.zeros(2)
    states[1]["state"][1]["exp_avg"] = torch.ones(2)

    merged = merge_channel_shards_optimizer(states, names, names)

    assert merged["param_groups"] == [
        {"lr": 0.1, "params": [0]},
        {"lr": 1.0, "params": [1]},
    ]
    assert torch.equal(merged["state"][0]["exp_avg"], torch.tensor([[0.0, 1.0]] * 2))
    assert torch.equal(merged["state"][1]["exp_avg"], torch.tensor([0.0, 0, 1, 1]))

    states[1]["state"][0]["step"] = torch.tensor(2.0)
    with pytest.raises(ValueError, match="step"):
        merge_channel_shards_optimizer(states, names, names)

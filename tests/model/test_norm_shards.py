"""Tests for the norm_shards option of the single-process Beast model."""

import pytest
import torch
import torch_blue.vi as vi
import torch_blue.vi.distributions as vidist
from small_models import small_beast_config

from beast.comm import create_process_mesh_dict
from beast.layers.nice_norm import NiceNorm
from beast.layers.sharded_norm import HeadShardedLayerNorm
from beast.model.beast_model import Beast

VARIANTS = {
    "bayesian-nice-sharded-qk": dict(
        bayesian=True, nice_norm=True, qk_norm=True, shard_qk_norm=True
    ),
    "deterministic": dict(bayesian=False, nice_norm=False, qk_norm=False),
}


def _build(variant: str, norm_shards: int, device: torch.device) -> Beast:
    config = VARIANTS[variant]
    torch.manual_seed(0)
    model = Beast(
        **small_beast_config(**config), norm_shards=norm_shards, device=device
    )
    if config["bayesian"]:
        vi.utils.convert.ban_convert(NiceNorm, ban_mode="submodule")
        vi.convert_to_vimodule(
            model,
            variational_distribution=vidist.Normal(std=0.15),
            prior=vidist.Normal(),
            rescale_prior=False,
            kaiming_initialization=True,
            prior_initialization=False,
            return_log_probs=True,
            keep_weights=False,
        )
    return model


@pytest.mark.parametrize("variant", VARIANTS)
def test_norm_shards_keeps_state_dict_keys(variant: str, device: torch.device) -> None:
    sharded = _build(variant, 2, device).state_dict()
    plain = _build(variant, 1, device).state_dict()

    assert sharded.keys() == plain.keys()
    for key, value in sharded.items():
        if key.endswith(
            ("q_norm.weight", "q_norm.bias", "k_norm.weight", "k_norm.bias")
        ):
            assert value.shape == (2, *plain[key].shape)
        else:
            assert value.shape == plain[key].shape, key


def test_sharded_qk_norms_stay_deterministic(device: torch.device) -> None:
    model = _build("bayesian-nice-sharded-qk", 2, device)

    norms = [m for n, m in model.named_modules() if n.endswith(("q_norm", "k_norm"))]
    assert norms
    for norm in norms:
        assert isinstance(norm, HeadShardedLayerNorm)
        assert not isinstance(norm, vi.VIModule)


@pytest.mark.parametrize("variant", VARIANTS)
def test_norm_shards_forward(variant: str, device: torch.device) -> None:
    model = _build(variant, 2, device)
    config = small_beast_config()
    x = torch.randn(
        1, config["in_channels"], config["height"], config["width"], device=device
    )

    with torch.no_grad():
        y = model(x)

    out = y[0] if isinstance(y, tuple) else y
    assert out.shape[-3:] == (config["out_channels"], config["height"], config["width"])
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("overrides", "match"),
    [({"embed_dim": 63}, "embed_dim=63"), ({"heads": [4, 6, 3]}, "heads")],
)
def test_norm_shards_must_divide_embed_dim_and_heads(
    overrides: dict, match: str, device: torch.device
) -> None:
    with pytest.raises(ValueError, match=match):
        Beast(**small_beast_config(**overrides), norm_shards=2, device=device)


@pytest.mark.dist(2)
def test_norm_shards_rejects_distributed_model(device: torch.device) -> None:
    mesh = create_process_mesh_dict(mesh_dims=[1, 1, 1, 2])

    with pytest.raises(ValueError, match="single-process"):
        Beast(
            **small_beast_config(),
            norm_shards=2,
            dtp_group=mesh["DTP"],
            channel_group=mesh["JChannel"],
            spatial_group=mesh["JSpatial"],
            device=device,
        )

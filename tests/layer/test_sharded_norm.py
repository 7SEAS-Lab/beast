"""Tests for beast.layers.sharded_norm"""

import pytest
import torch
import torch_blue.vi as vi
import torch_blue.vi.distributions as vidist

from beast.layers.sharded_norm import HeadShardedLayerNorm, ShardedLayerNorm


def _randomize(module: torch.nn.Module) -> None:
    with torch.no_grad():
        for p in module.parameters():
            p.normal_()


@pytest.mark.parametrize("elementwise_affine", [False, True])
def test_sharded_layer_norm_equals_per_chunk_layer_norms(
    elementwise_affine: bool,
) -> None:
    dim, n_shards = 12, 3
    norm = ShardedLayerNorm(dim, n_shards, elementwise_affine=elementwise_affine)
    _randomize(norm)
    chunks = [
        torch.nn.LayerNorm(dim // n_shards, elementwise_affine=elementwise_affine)
        for _ in range(n_shards)
    ]
    if elementwise_affine:
        for chunk, w, b in zip(
            chunks, norm.weight.chunk(n_shards), norm.bias.chunk(n_shards)
        ):
            chunk.load_state_dict({"weight": w, "bias": b})
    x = torch.randn(2, 5, dim)

    expected = torch.cat(
        [chunk(xc) for chunk, xc in zip(chunks, x.chunk(n_shards, dim=-1))], dim=-1
    )
    torch.testing.assert_close(norm(x), expected)


def test_sharded_layer_norm_with_one_shard_is_layer_norm() -> None:
    norm = ShardedLayerNorm(8)
    _randomize(norm)
    reference = torch.nn.LayerNorm(8)
    reference.load_state_dict(norm.state_dict())
    x = torch.randn(3, 4, 8)

    torch.testing.assert_close(norm(x), reference(x), rtol=0, atol=0)


def test_sharded_layer_norm_state_dict_matches_layer_norm() -> None:
    norm = ShardedLayerNorm(8, 2)
    reference = torch.nn.LayerNorm(8)

    shapes = {k: v.shape for k, v in norm.state_dict().items()}
    assert shapes == {k: v.shape for k, v in reference.state_dict().items()}


def test_sharded_layer_norm_rejects_indivisible_shape() -> None:
    with pytest.raises(ValueError, match="normalized_shape=10"):
        ShardedLayerNorm(10, 3)


@pytest.mark.parametrize("head_axis", [-3, -2])
def test_head_sharded_layer_norm_equals_per_group_layer_norms(head_axis: int) -> None:
    heads, head_dim, n_shards = 6, 4, 3
    norm = HeadShardedLayerNorm(head_dim, n_shards, head_axis=head_axis)
    _randomize(norm)
    groups = [torch.nn.LayerNorm(head_dim) for _ in range(n_shards)]
    for group, w, b in zip(groups, norm.weight, norm.bias):
        group.load_state_dict({"weight": w, "bias": b})
    shape = (2, heads, 5, head_dim) if head_axis == -3 else (2, 5, heads, head_dim)
    x = torch.randn(shape)

    expected = torch.cat(
        [group(xg) for group, xg in zip(groups, x.chunk(n_shards, dim=head_axis))],
        dim=head_axis,
    )
    torch.testing.assert_close(norm(x), expected)


@pytest.mark.parametrize(
    "norm",
    [ShardedLayerNorm(8, 2), HeadShardedLayerNorm(4, 2)],
    ids=["ShardedLayerNorm", "HeadShardedLayerNorm"],
)
def test_norms_stay_deterministic_under_vi_conversion(norm: torch.nn.Module) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), norm)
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

    assert isinstance(model[0], vi.VIModule)
    assert not isinstance(model[1], vi.VIModule)
    assert {name for name, _ in model[1].named_parameters()} == {"weight", "bias"}

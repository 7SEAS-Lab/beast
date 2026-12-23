"""Tests for the relative position bias of the windowed attention."""

from typing import Any

import pytest
import torch
import torch.distributed as dist
from jigsaw import parallel  # type: ignore
from small_models import small_beast_config

from beast.comm import create_process_mesh_dict
from beast.layers import transformer
from beast.layers.position_bias import RelativePositionBias
from beast.model.beast_model import Beast
from beast.model.utils import convert_jigsaw_vi


def _naive_bias(table: torch.Tensor, window: tuple[int, int]) -> torch.Tensor:
    """Bias by looping over all token pairs, tokens numbered ``i * lon + j``."""
    wlat, wlon = window
    n = wlat * wlon
    out = torch.empty(table.shape[0], n, n, dtype=table.dtype)
    for a in range(n):
        for b in range(n):
            di = a // wlon - b // wlon
            dj = a % wlon - b % wlon
            out[:, a, b] = table[:, di + wlat - 1, dj + wlon - 1]
    return out


def _copy_by_name(source: torch.nn.Module, target: torch.nn.Module) -> None:
    """Copy every parameter of ``source`` into the same-named one of ``target``."""
    targets = dict(target.named_parameters())
    with torch.no_grad():
        for name, p in source.named_parameters():
            targets[name].copy_(p)


class TestRelativePositionBias:
    @pytest.mark.parametrize("window", [(3, 4), (2, 2), (4, 1), (1, 5)])
    def test_matches_pairwise_offsets(self, window: tuple[int, int]) -> None:
        bias = RelativePositionBias(window, heads=3)
        with torch.no_grad():
            bias.table.normal_()
        torch.testing.assert_close(
            bias(), _naive_bias(bias.table.detach(), window), rtol=0, atol=0
        )

    def test_head_slice(self) -> None:
        full = RelativePositionBias((3, 4), heads=4)
        with torch.no_grad():
            full.table.normal_()
        part = RelativePositionBias((3, 4), heads=4, head_slice=(2, 4))
        part.load_state_dict(full.state_dict())
        torch.testing.assert_close(part(), full()[2:4], rtol=0, atol=0)

    def test_starts_at_zero_and_gets_gradients(self) -> None:
        bias = RelativePositionBias((3, 4), heads=2)
        assert bias.table.shape == (2, 5, 7)
        assert not bias.table.any()
        weights = torch.randn(2, 12, 12)
        (bias() * weights).sum().backward()
        assert bias.table.grad is not None
        # Every offset occurs for some pair of tokens, so every entry gets a
        # gradient: the sum of the weights over the pairs with that offset.
        torch.testing.assert_close(
            bias.table.grad[:, 2, 3], weights.diagonal(dim1=1, dim2=2).sum(-1)
        )


@pytest.mark.parametrize("nice", [False, True])
class TestSerialBlock:
    window = (4, 4)

    def _blocks(
        self, nice: bool, device: torch.device
    ) -> tuple[torch.nn.Module, torch.nn.Module]:
        cls = transformer.NiceTransformer if nice else transformer.TransformerBlock
        kwargs: dict[str, Any] = dict(
            in_dim=32, embed_dim=32, out_dim=32, heads=4, dropout=0.0, device=device
        )
        if nice:
            kwargs["noise_dim"] = 8
        plain = cls(**kwargs).eval()
        biased = cls(
            **kwargs, window_size=self.window, relative_position_bias=True
        ).eval()
        _copy_by_name(plain, biased)
        return plain, biased

    def _run(self, model: torch.nn.Module, x: torch.Tensor, nice: bool) -> torch.Tensor:
        if nice:
            return model(x, torch.ones(x.shape[0], 8, device=x.device))
        return model(x)

    def test_zero_bias_changes_nothing(self, nice: bool, device: torch.device) -> None:
        plain, biased = self._blocks(nice, device)
        x = torch.randn(3, 16, 32, device=device)
        with torch.no_grad():
            torch.testing.assert_close(
                self._run(biased, x, nice), self._run(plain, x, nice)
            )

    def test_bias_acts_and_learns(self, nice: bool, device: torch.device) -> None:
        plain, biased = self._blocks(nice, device)
        with torch.no_grad():
            biased.position_bias.table.normal_()
        x = torch.randn(3, 16, 32, device=device)
        y = self._run(biased, x, nice)
        assert not torch.allclose(y, self._run(plain, x, nice))
        y.square().mean().backward()
        assert biased.position_bias.table.grad.abs().sum() > 0

    def test_needs_window_size(self, nice: bool, device: torch.device) -> None:
        cls = transformer.NiceTransformer if nice else transformer.TransformerBlock
        with pytest.raises(ValueError, match="window_size"):
            cls(32, 32, 32, 4, device=device, relative_position_bias=True)


class TestBeastWithBias:
    def test_windows_and_parameter_count(self, device: torch.device) -> None:
        config = small_beast_config()
        plain = Beast(**config, device=device)
        model = Beast(**config, device=device, relative_position_bias=True)
        outer, inner = config["window_size_outer"], config["window_size_inner"]
        expected = 0
        for blocks, window, heads in (
            (model.transformer_1, outer, config["heads"][0]),
            (model.transformer_down, inner, config["heads"][1]),
            (model.transformer_2, outer, config["heads"][2]),
        ):
            for block in blocks:
                assert block.position_bias.window_size == tuple(window)
                assert block.position_bias.table.shape[0] == heads
                expected += block.position_bias.table.numel()
        n_plain = sum(p.numel() for p in plain.parameters())
        assert sum(p.numel() for p in model.parameters()) - n_plain == expected
        assert all(b.position_bias is None for b in plain.transformer_1)

    def test_starts_as_without_bias(self, device: torch.device) -> None:
        config = small_beast_config()
        plain = Beast(**config, device=device).eval()
        model = Beast(**config, device=device, relative_position_bias=True).eval()
        _copy_by_name(plain, model)
        x = torch.rand(
            2, config["in_channels"], config["height"], config["width"], device=device
        )
        with torch.no_grad():
            torch.testing.assert_close(model(x), plain(x))

    def test_every_table_gets_gradients(self, device: torch.device) -> None:
        config = small_beast_config()
        model = Beast(**config, device=device, relative_position_bias=True)
        x = torch.rand(
            1, config["in_channels"], config["height"], config["width"], device=device
        )
        model(x).square().mean().backward()
        blocks = [*model.transformer_1, *model.transformer_down, *model.transformer_2]
        assert all(b.position_bias.table.grad.abs().sum() > 0 for b in blocks)


class TestDistributedBias:
    @pytest.mark.dist(4)
    @pytest.mark.parametrize("nice", [False, True])
    def test_replicated_and_sliced_by_heads(
        self, nice: bool, device: torch.device
    ) -> None:
        """Every rank holds the full table, marked over JSpatial and JChannel,
        uses the rows of its own heads, and ends up with the same gradient."""
        mesh = create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
        spatial, channel = mesh["JSpatial"], mesh["JChannel"]
        window, heads, dim = (4, 4), 4, 64
        cls = (
            transformer.DistributedNICETransformer
            if nice
            else transformer.DistributedTransformer
        )
        extra: dict[str, Any] = dict(noise_dim=8) if nice else {}
        block = cls(
            in_dim=dim,
            embed_dim=dim,
            out_dim=dim,
            heads=heads,
            dropout=0.0,
            local_rank=mesh["DTP"].rank(),
            device=device,
            model_group=mesh["DTP"],
            spatial_group=spatial,
            channel_group=channel,
            dtype=torch.float32,
            window_size=window,
            relative_position_bias=True,
            **extra,
        )
        table = block.position_bias.table
        ranks = [
            dist.get_process_group_ranks(g) for g in parallel.replica_groups(table)
        ]
        assert ranks == [
            dist.get_process_group_ranks(spatial),
            dist.get_process_group_ranks(channel),
        ]

        # The same values everywhere, as an optimizer step would leave them.
        torch.manual_seed(0)
        with torch.no_grad():
            table.copy_(torch.randn(table.shape).to(device))
        local = heads // channel.size()
        first = channel.rank() * local
        full = RelativePositionBias(window, heads, device=device)
        full.load_state_dict(block.position_bias.state_dict())
        torch.testing.assert_close(
            block.position_bias(), full()[first : first + local], rtol=0, atol=0
        )

        x = torch.randn(3, 16, dim // channel.size(), device=device)
        args = (torch.ones(3, 8, device=device),) if nice else ()
        block(x, *args).square().mean().backward()
        grad = table.grad
        assert grad is not None and grad.abs().sum() > 0
        grads = [torch.empty_like(grad) for _ in range(dist.get_world_size())]
        dist.all_gather(grads, grad.contiguous())
        for g in grads:
            torch.testing.assert_close(g, grad, rtol=0, atol=0)

    @pytest.mark.dist(4)
    def test_bayesian_conversion_keeps_bias(self, device: torch.device) -> None:
        mesh = create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
        config = small_beast_config(bayesian=True, nice_norm=True)
        model = Beast(
            **config,
            dropout=0,
            dtp_group=mesh["DTP"],
            channel_group=mesh["JChannel"],
            spatial_group=mesh["JSpatial"],
            device=device,
            relative_position_bias=True,
        ).to(device)
        convert_jigsaw_vi(model, mesh["JChannel"], mesh["JSpatial"])
        bias = model.transformer_1[0].position_bias
        assert isinstance(bias, RelativePositionBias)
        assert isinstance(bias.table, torch.nn.Parameter)
        x = torch.rand(
            1,
            config["in_channels"] // mesh["JChannel"].size(),
            config["height"],
            config["width"] // mesh["JSpatial"].size(),
            device=device,
        )
        y = model(x, samples=2)
        y = y[0] if isinstance(y, tuple) else y
        y.square().mean().backward()
        assert bias.table.grad is not None and bias.table.grad.abs().sum() > 0


class TestBackend:
    def test_bias_falls_back_to_sdpa_under_te(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(transformer, "USE_TE_DPA", True)
        assert transformer._attn_backend(False) == "te"
        assert transformer._attn_backend(True) == "sdpa"
        monkeypatch.setattr(transformer, "USE_TE_DPA", False)
        assert transformer._attn_backend(False) == "sdpa"
        assert transformer._attn_backend(True) == "sdpa"

from collections.abc import Iterator

import pytest
import torch
import torch.distributed as dist
from small_models import small_beast_config
from torch_blue.vi import convert_to_vimodule

from beast.comm import create_process_mesh_dict
from beast.model.beast_config import BEAST_CONFIGURATIONS
from beast.model.beast_model import Beast
from beast.model.utils import convert_jigsaw_vi
from beast.utils import set_all_seeds

pytestmark = pytest.mark.gpu


class TestBeastlingModel:
    @pytest.mark.parametrize("n_timesteps", [1, 2])
    @pytest.mark.parametrize("bayesian", [False])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_beastling(
        self, n_timesteps: int, bayesian: bool, batch_size: int, device: torch.device
    ) -> None:
        small_config = small_beast_config(bayesian=bayesian)
        small_config["in_channels"] = small_config["in_channels"] * n_timesteps
        model = Beast(**small_config, dropout=0 if bayesian else 1e-1, device=device)

        # Test a forward pass with dummy data
        with torch.no_grad():
            x = torch.rand(
                batch_size,
                small_config["in_channels"],
                small_config["height"],
                small_config["width"],
                device=device,
            )
            if bayesian:
                convert_to_vimodule(model, return_log_probs=True)
                y = model(x, samples=2)
                assert y.shape == (
                    2,
                    batch_size,
                    small_config["out_channels"],
                    small_config["height"],
                    small_config["width"],
                )
            else:
                y = model(x)
                assert y.shape == (
                    batch_size,
                    small_config["out_channels"],
                    small_config["height"],
                    small_config["width"],
                )


class TestDistBeastlingModel:
    @pytest.mark.dist(4)
    @pytest.mark.parametrize("n_timesteps", [1, 2])
    @pytest.mark.parametrize("bayesian", [False, True])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_4way_beastling(
        self,
        n_timesteps: int,
        bayesian: bool,
        batch_size: int,
        device: torch.device,
    ) -> None:
        process_mesh_dict = create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
        jchannel_pg = process_mesh_dict["JChannel"]
        jspatial_pg = process_mesh_dict["JSpatial"]
        dtp_pg = process_mesh_dict["DTP"]

        small_config = small_beast_config(bayesian=bayesian)
        small_config["in_channels"] = small_config["in_channels"] * n_timesteps
        model = Beast(
            **small_config,
            dropout=0 if bayesian else 1e-1,
            dtp_group=dtp_pg,
            channel_group=jchannel_pg,
            spatial_group=jspatial_pg,
            device=device,
        ).to(device)

        # Test a forward pass with dummy data
        with torch.no_grad():
            x = torch.rand(
                batch_size,
                small_config["in_channels"] // jchannel_pg.size(),
                small_config["height"],
                small_config["width"] // jspatial_pg.size(),
                device=device,
            )
            if bayesian:
                convert_jigsaw_vi(model, jchannel_pg, jspatial_pg)
                y = model(x, samples=2)
                assert y.shape == (
                    2,
                    batch_size,
                    small_config["out_channels"] // jchannel_pg.size(),
                    small_config["height"],
                    small_config["width"] // jspatial_pg.size(),
                )
            else:
                y = model(x)
                assert y.shape == (
                    batch_size,
                    small_config["out_channels"] // jchannel_pg.size(),
                    small_config["height"],
                    small_config["width"] // jspatial_pg.size(),
                )


@pytest.mark.skip("Model to large for Horeka")
@pytest.mark.gpu
class TestDistBeastModel:
    @pytest.mark.dist(4)
    @pytest.mark.parametrize("n_timesteps", [1, 2])
    @pytest.mark.parametrize("bayesian", [False, True])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_4way_beast(
        self,
        n_timesteps: int,
        bayesian: bool,
        batch_size: int,
        device: torch.device,
    ) -> None:
        process_mesh_dict = create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
        jchannel_pg = process_mesh_dict["JChannel"]
        jspatial_pg = process_mesh_dict["JSpatial"]
        dtp_pg = process_mesh_dict["DTP"]

        large_config = BEAST_CONFIGURATIONS["BEAST-JUPITER-0.7B-1.8K"]["config"].copy()
        large_config["bayesian"] = bayesian
        large_config["in_channels"] = large_config["in_channels"] * n_timesteps
        model = Beast(
            **large_config,
            dropout=0 if bayesian else 1e-1,
            dtp_group=dtp_pg,
            channel_group=jchannel_pg,
            spatial_group=jspatial_pg,
            device=device,
        )

        # Test a forward pass with dummy data
        with torch.no_grad():
            x = torch.rand(
                batch_size,
                large_config["in_channels"] // jchannel_pg.size(),
                large_config["height"],
                large_config["width"] // jspatial_pg.size(),
                device=device,
            )
            if bayesian:
                convert_to_vimodule(model, return_log_probs=True)
                y = model(x, samples=2)
                assert y.shape == (
                    2,
                    batch_size,
                    large_config["out_channels"] // jchannel_pg.size(),
                    large_config["height"],
                    large_config["width"] // jspatial_pg.size(),
                )
            else:
                y = model(x)
                assert y.shape == (
                    batch_size,
                    large_config["out_channels"] // jchannel_pg.size(),
                    large_config["height"],
                    large_config["width"] // jspatial_pg.size(),
                )


def _gather_across(
    model: torch.nn.Module, group: dist.ProcessGroup
) -> Iterator[tuple[str, list[torch.Tensor]]]:
    """Yield each parameter of ``model`` gathered across ``group``, with its name."""
    for name, parameter in model.named_parameters():
        local = parameter.detach().contiguous()
        buffers = [torch.empty_like(local) for _ in range(group.size())]
        dist.all_gather(buffers, local, group=group)
        yield name, buffers


@pytest.mark.gpu
class TestBeastlingInit:
    """Which parameters are replicated across the mesh, and which are sharded.

    ``JSpatial`` is domain parallelism: every rank holds the whole model and
    the modules broadcast their parameters over that group, so all parameters
    must be bit-identical along it.

    ``JChannel`` is tensor parallelism: ranks own different shards, so randomly
    initialised parameters must differ along it. Constant initialisations
    (LayerNorm ones/zeros, zeroed biases) are equal on every rank by
    construction and carry no information, so they are excluded rather than
    asserted on.

    Note this only covers *initialisation*. A parameter that is replicated in
    shape but never synchronised will still start out consistent here and only
    diverge once training applies differing per-rank gradients; catching that
    needs an optimizer-step test, not this one.
    """

    @pytest.mark.dist(4)
    @pytest.mark.parametrize("bayesian", [False, True])
    @pytest.mark.parametrize("qk_norm", [False, True])
    def test_init_sharing(
        self, qk_norm: bool, bayesian: bool, device: torch.device
    ) -> None:
        process_mesh_dict = create_process_mesh_dict(mesh_dims=[1, 1, 2, 2])
        jchannel_pg = process_mesh_dict["JChannel"]
        jspatial_pg = process_mesh_dict["JSpatial"]
        dtp_pg = process_mesh_dict["DTP"]

        # Seed differently on every rank on purpose. Replicated parameters have
        # to end up identical because the modules broadcast them, not because
        # the ranks happened to draw the same random numbers.
        set_all_seeds(1000 + dist.get_rank())

        config = small_beast_config(qk_norm=qk_norm, bayesian=bayesian)
        model = Beast(
            **config,
            dropout=0 if bayesian else 1e-1,
            dtp_group=dtp_pg,
            channel_group=jchannel_pg,
            spatial_group=jspatial_pg,
            device=device,
        ).to(device)
        if bayesian:
            convert_jigsaw_vi(model, jchannel_pg, jspatial_pg)

        # --- JSpatial: everything replicated -------------------------------
        not_replicated = [
            name
            for name, shards in _gather_across(model, jspatial_pg)
            if not all(torch.equal(shards[0], shard) for shard in shards[1:])
        ]
        assert not not_replicated, (
            "parameters differ across JSpatial despite the spatial broadcast, "
            f"so ranks start from different weights: {not_replicated}"
        )

        # --- JChannel: randomly initialised parameters are sharded ----------
        not_sharded = []
        for name, shards in _gather_across(model, jchannel_pg):
            # A constant tensor is the same on every rank whether it is sharded
            # or not, so it cannot distinguish the two.
            if shards[0].numel() == 0 or shards[0].unique().numel() == 1:
                continue
            if all(torch.equal(shards[0], shard) for shard in shards[1:]):
                not_sharded.append(name)

        assert not not_sharded, (
            "parameters are identical across JChannel although randomly "
            "initialised, i.e. replicated without any group synchronising "
            f"them: {not_sharded}"
        )


class TestResidualOutput:
    """`residual_output` adds the last input timestep in fp32 to the prediction."""

    @staticmethod
    def _configs(n_in: int, n_out: int) -> tuple[dict, int]:
        config = small_beast_config()
        n_vars = config["out_channels"]
        n_masks = config["in_channels"] - n_vars
        config.update(in_channels=n_in * n_vars + n_masks, out_channels=n_out * n_vars)
        return config, n_vars

    @pytest.mark.parametrize(("n_in", "n_out"), [(1, 1), (2, 1), (2, 2)])
    def test_matches_identity_shifted_weights(
        self, n_in: int, n_out: int, device: torch.device
    ) -> None:
        """Shifting the centre tap by the identity converts between the two."""
        config, n_vars = self._configs(n_in, n_out)
        set_all_seeds(0)
        full = Beast(**config, device=device).eval()
        resid = Beast(
            **config,
            device=device,
            residual_output=True,
            n_in_timesteps=n_in,
            n_out_timesteps=n_out,
        ).eval()

        # Shift the loaded parameter in place: `patch_recovery` is also
        # registered in `params["low_lr"]`, so an edited state-dict entry
        # would be overwritten by its alias.
        resid.load_state_dict(full.state_dict())
        first_last_step = config["embed_dim"] + (n_in - 1) * n_vars
        with torch.no_grad():
            weight = resid.patch_recovery.weight
            for step in range(n_out):
                for v in range(n_vars):
                    weight[step * n_vars + v, first_last_step + v, 1, 1] -= 1.0

        x = torch.rand(
            2, config["in_channels"], config["height"], config["width"], device=device
        )
        tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.no_grad():
                torch.testing.assert_close(resid(x), full(x), rtol=1e-5, atol=1e-5)
        finally:
            torch.backends.cudnn.allow_tf32 = tf32

    def test_fp32_add_under_autocast(self, device: torch.device) -> None:
        """Under bf16 autocast only the predicted change is rounded to bf16."""
        config, n_vars = self._configs(2, 1)
        model = Beast(
            **config, device=device, residual_output=True, n_in_timesteps=2
        ).eval()
        x = torch.rand(
            1, config["in_channels"], config["height"], config["width"], device=device
        )
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            y = model(x)
        assert y.dtype == torch.float32
        # The change is on the bf16 grid up to the fp32 rounding of the sum
        # (~1e-7), far below the bf16 spacing (~1e-3); the full state is not.
        change = y - x[:, n_vars : 2 * n_vars]
        torch.testing.assert_close(change, change.bfloat16().float(), rtol=0, atol=1e-6)
        assert not torch.equal(y, y.bfloat16().float())

    @pytest.mark.parametrize(
        ("n_in", "n_out", "in_channels"), [(1, 5, None), (3, 1, None), (2, 1, 20)]
    )
    def test_rejects_bad_layout(
        self, n_in: int, n_out: int, in_channels: int | None, device: torch.device
    ) -> None:
        config, _ = self._configs(1, 1)
        if in_channels is not None:
            config["in_channels"] = in_channels
        with pytest.raises(ValueError, match="residual_output"):
            Beast(
                **config,
                device=device,
                residual_output=True,
                n_in_timesteps=n_in,
                n_out_timesteps=n_out,
            )


class TestUpsampleSmooth:
    """``upsample_mode="conv_transpose_smooth"`` adds a zero-initialised 3x3 conv."""

    def test_starts_as_conv_transpose(self, device: torch.device) -> None:
        config = small_beast_config()
        plain = Beast(**config, device=device).eval()
        smooth = Beast(
            **config, device=device, upsample_mode="conv_transpose_smooth"
        ).eval()
        # Copy by name: `params["low_lr"]` aliases the layers under shifted
        # indices, so a state dict would not line up.
        targets = dict(smooth.named_parameters())
        with torch.no_grad():
            for name, p in plain.named_parameters():
                targets[name].copy_(p)
        assert not any(p.any() for p in smooth.upsample_smooth.parameters())

        x = torch.rand(
            2, config["in_channels"], config["height"], config["width"], device=device
        )
        with torch.no_grad():
            torch.testing.assert_close(smooth(x), plain(x), rtol=0, atol=0)

    def test_smoothing_conv_gets_gradients(self, device: torch.device) -> None:
        config = small_beast_config()
        model = Beast(**config, device=device, upsample_mode="conv_transpose_smooth")
        x = torch.rand(
            1, config["in_channels"], config["height"], config["width"], device=device
        )
        model(x).square().mean().backward()
        assert model.upsample_smooth.weight.grad.abs().sum() > 0
        assert any(m is model.upsample_smooth for m in model.params["low_lr"])

    def test_parameter_count(self, device: torch.device) -> None:
        config = small_beast_config()
        n_plain = sum(p.numel() for p in Beast(**config, device=device).parameters())
        n_smooth = sum(
            p.numel()
            for p in Beast(
                **config, device=device, upsample_mode="conv_transpose_smooth"
            ).parameters()
        )
        embed = config["embed_dim"]
        assert n_smooth - n_plain == 9 * embed * embed + embed

    def test_rejects_unknown_mode(self, device: torch.device) -> None:
        with pytest.raises(ValueError, match="upsample_mode"):
            Beast(**small_beast_config(), device=device, upsample_mode="nearest")

"""The BEAST (Bayesian Exascale Atmospheric Swin Transformer) model."""

import warnings
from typing import Any, Sequence

import torch
import torch.distributed as dist
from jigsaw import parallel  # type: ignore
from jigsaw.modules import (  # type: ignore[import-not-found]
    DistributedConv2d,
    DistributedConvTranspose2d,
    DistributedLinear,
    DistributedRoll,
    Roll,
)

from beast.layers import transformer

UPSAMPLE_MODES = ("conv_transpose", "conv_transpose_smooth", "interpolate")
"""Accepted values of `Beast`'s ``upsample_mode``."""


class Beast(torch.nn.Module):
    """Bayesian Exascale Atmospheric Swin Transformer.

    The input is patch-embedded, passed through windowed transformer blocks at
    full resolution, downsampled by 2 for a second set of blocks, upsampled and
    passed through a third set, and finally recovered to the output channels
    from the concatenation with the patch embedding. Each set alternates plain
    and shifted windows.

    The model is sharded over the ``JSpatial`` and ``JChannel`` process groups
    if `dtp_group` has more than one rank. Its inputs and outputs are then the
    local shards, and its layers distributed jigsaw layers.

    Parameters
    ----------
    height : int
        Global height of the input, in grid points.
    width : int
        Global width of the input, in grid points.
    in_channels : int
        Global number of input channels.
    out_channels : int
        Global number of output channels.
    embed_dim : int
        Global embedding dimension. Doubled after the downsampling.
    heads : Sequence[int]
        Global number of attention heads in each of the three sets of blocks.
    kernel_size : int
        Kernel size of the patch embedding and recovery.
    stride : int
        Stride of the patch embedding and recovery.
    padding : int
        Padding of the convolutions.
    dilation : int
        Dilation of the convolutions.
    window_size_outer : Sequence[int]
        Attention window ``(lat, lon)`` in the first and third set of blocks.
        Entries must be even.
    window_size_inner : Sequence[int]
        Attention window ``(lat, lon)`` in the second set of blocks. Entries
        must be even.
    n_full_blocks : Sequence[int]
        Number of plain-and-shifted block pairs in each of the three sets.
    noise_dim : int
        Size of the noise vector for the NICE normalization. Required even if
        `nice_norm` is False.
    device : torch.device
        Device to place the model on.
    dropout : float, default: 0.1
        Dropout probability of the distributed model, set to 0 if `bayesian`.
        The single-process model always uses a dropout of 1e-3.
    qk_norm : bool, default: False
        Whether to normalize queries and keys in the attention.
    shard_qk_norm : bool, default: False
        Give each ``JChannel`` shard of the distributed model its own query and
        key norm instead of one shared by all heads. Needed to load models
        trained with jigsaw before the norms were shared (e.g. the
        ``BEAST-JUPITER-0.7B-1.8K`` checkpoints of August 2026), at the
        ``JChannel`` size they were trained with.
    mlp_ratio : float, default: 1.0
        Hidden dimension of the transformer MLPs as a multiple of their
        input dimension.
    upsample_mode : {"conv_transpose", "conv_transpose_smooth", "interpolate"}, default: "conv_transpose"
        How the second set of blocks is upsampled back to the outer grid.
        ``"conv_transpose"`` uses a 2x2 transposed convolution with stride 2
        followed by an ``embed_dim -> embed_dim`` `upsample_mix`.
        ``"interpolate"`` uses bilinear x2 interpolation, periodic in
        longitude, followed by a ``2 * embed_dim -> embed_dim`` `upsample_mix`;
        it has no `upsample` layer, so its parameters differ from those of
        ``"conv_transpose"``. ``"conv_transpose_smooth"`` is
        ``"conv_transpose"`` plus `upsample_smooth`, a 3x3 convolution added
        residually to the transposed convolution's output, to let the model
        damp the 2-token pattern the transposed convolution can leave.
    residual_output : bool, default: False
        Predict the change from the last input timestep instead of the full
        state. The last input timestep is added to every output timestep in
        fp32, outside autocast, so that the output is not rounded to the
        precision of `patch_recovery` (bf16 under autocast). The parameters are
        the same as without it: shifting the centre tap of `patch_recovery` by
        the identity converts between the two.
    n_in_timesteps : int, default: 1
        Number of input timesteps stacked in the input channels. Only used with
        `residual_output`.
    n_out_timesteps : int, default: 1
        Number of output timesteps stacked in the output channels. Only used
        with `residual_output`.
    relative_position_bias : bool, default: False
        Add a learned relative position bias to the attention logits of every
        transformer block, one table per block over the offsets within its
        window, as in Swin. The attention has no position information
        otherwise. Starts at zero, so the model starts out as without it. The
        attention runs on torch SDPA, as the Transformer Engine kernels take no
        bias, even if ``BEAST_USE_TE_DPA`` is set. Adds parameters, so
        checkpoints without it do not load into a model with it.
    bayesian : bool, default: False
        Whether the distributed layers are Bayesian.
    nice_norm : bool, default: False
        Whether to use NICE normalization in the transformer blocks.
    dtype : torch.dtype, default: torch.float32
        Data type of the model.
    channel_group : dist.ProcessGroup, optional
        The ``JChannel`` process group.
    spatial_group : dist.ProcessGroup, optional
        The ``JSpatial`` process group.
    dtp_group : dist.ProcessGroup, optional
        The ``DTP`` process group. The model is sharded if it has more than
        one rank.
    up_group : dist.ProcessGroup, optional
        The ``SP`` process group. Only stored on the model.
    **kwargs
        Accepted and ignored, so unknown keyword arguments do not raise an
        error.

    Attributes
    ----------
    dropout : float
        Dropout probability of the distributed model: 0 if `bayesian`,
        otherwise the `dropout` argument.
    activation : torch.nn.GELU
        Activation applied before `upsample_mix`.
    channel_group_size : int
        Size of `channel_group`, or 1 if it is None.
    spatial_group_size : int
        Size of `spatial_group`, or 1 if it is None.
    dtp_group_size : int
        Size of `dtp_group`, or 1 if it is None.
    up_group_size : int
        Size of `up_group`, or 1 if it is None.
    local_rank : int
        Rank of this process in `dtp_group`, or 0 if it is None.
    patch_embedding : torch.nn.Conv2d or jigsaw.modules.DistributedConv2d
        Convolution from `in_channels` to `embed_dim` channels.
    downsample : torch.nn.Conv2d or jigsaw.modules.DistributedConv2d
        Convolution with stride 2 from `embed_dim` to ``2 * embed_dim``
        channels, before the second set of blocks.
    upsample : torch.nn.ConvTranspose2d or jigsaw.modules.DistributedConvTranspose2d
        Transposed convolution with stride 2 from ``2 * embed_dim`` to
        `embed_dim` channels, after the second set of blocks. Only built if
        `upsample_mode` is ``"conv_transpose"`` or ``"conv_transpose_smooth"``.
    upsample_smooth : torch.nn.Conv2d or jigsaw.modules.DistributedConv2d
        3x3 convolution from `embed_dim` to `embed_dim` channels, added to the
        output of `upsample`, with a periodic longitude halo of one column.
        Initialised to zero, so the model starts out as with
        ``"conv_transpose"`` (unless `bayesian`, where the conversion to
        variational layers re-initialises it). Only built if `upsample_mode` is
        ``"conv_transpose_smooth"``.
    upsample_mix : torch.nn.Linear or jigsaw.modules.DistributedLinear
        Linear layer over the channels after the upsampling, to `embed_dim`
        channels from `embed_dim` (``"conv_transpose"``,
        ``"conv_transpose_smooth"``) or ``2 * embed_dim`` (``"interpolate"``).
    patch_recovery : torch.nn.Conv2d or jigsaw.modules.DistributedConv2d
        3x3 convolution from the bilinearly upsampled output of the third set
        of blocks, concatenated with the input, to `out_channels` channels.
        Applied with a periodic longitude halo of one column.
    roll_lon_fwd : jigsaw.modules.Roll or jigsaw.modules.DistributedRoll
        Rolls the longitudes by +1, to fetch the western halo column.
    roll_lon_bwd : jigsaw.modules.Roll or jigsaw.modules.DistributedRoll
        Rolls the longitudes by -1, to fetch the eastern halo column.
    transformer_1 : torch.nn.ModuleList
        Transformer blocks of the first set, at full resolution.
    transformer_down : torch.nn.ModuleList
        Transformer blocks of the second set, after `downsample`.
    transformer_2 : torch.nn.ModuleList
        Transformer blocks of the third set, after `upsample`.
    roll_out : jigsaw.modules.Roll or jigsaw.modules.DistributedRoll
        Shifts the field by half of `window_size_outer`, for the shifted-window
        blocks of the first and third sets.
    unroll_out : jigsaw.modules.Roll or jigsaw.modules.DistributedRoll
        Reverts the shift of `roll_out`.
    roll_in : jigsaw.modules.Roll or jigsaw.modules.DistributedRoll
        Shifts the field by half of `window_size_inner`, for the shifted-window
        blocks of the second set.
    unroll_in : jigsaw.modules.Roll or jigsaw.modules.DistributedRoll
        Reverts the shift of `roll_in`.
    params : torch.nn.ModuleDict
        The layers, grouped for separate learning rates: ``"low_lr"`` holds the
        convolutions and `upsample_mix`, ``"normal_lr"`` the transformer
        blocks.
    """

    def __init__(
        self,
        *,
        # Input
        height: int,
        width: int,
        in_channels: int,
        # Output
        out_channels: int,
        # Model Architecture
        embed_dim: int,
        heads: Sequence[int],
        kernel_size: int,
        stride: int,
        padding: int,
        dilation: int,
        # Windows
        window_size_outer: Sequence[int],
        window_size_inner: Sequence[int],
        n_full_blocks: Sequence[int],
        # Noise
        noise_dim: int,
        # Device,
        device: torch.device,
        # Dropout
        dropout: float | None = None,
        # Norm
        qk_norm: bool = False,
        shard_qk_norm: bool = False,
        # MLP
        mlp_ratio: float = 1.0,
        # Upsampling
        upsample_mode: str = "conv_transpose",
        # Output
        residual_output: bool = False,
        n_in_timesteps: int = 1,
        n_out_timesteps: int = 1,
        # Attention
        relative_position_bias: bool = False,
        # Boolean flags
        bayesian: bool = False,
        nice_norm: bool = False,
        # Dtype
        dtype: torch.dtype = torch.float32,
        # Process Groups
        channel_group: dist.ProcessGroup | None = None,
        spatial_group: dist.ProcessGroup | None = None,
        dtp_group: dist.ProcessGroup | None = None,
        up_group: dist.ProcessGroup | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        self.height = height
        self.width = width
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.embed_dim = embed_dim
        self.heads = heads
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.window_size_outer = window_size_outer
        self.window_size_inner = window_size_inner
        self.n_full_blocks = n_full_blocks
        self.noise_dim = noise_dim
        if bayesian and dropout:
            warnings.warn(
                f"dropout={dropout} is ignored for Bayesian models, using 0.0.",
                UserWarning,
            )
        self.dropout = 0.0 if bayesian else (dropout if dropout is not None else 1e-1)
        self.device = device
        self.channel_group = channel_group
        self.spatial_group = spatial_group
        self.dtp_group = dtp_group
        self.up_group = up_group
        self.dtype = dtype
        self.bayesian = bayesian
        self.qk_norm = qk_norm
        self.shard_qk_norm = shard_qk_norm
        self.mlp_ratio = mlp_ratio
        self.upsample_mode = upsample_mode
        self.residual_output = residual_output
        self.n_in_timesteps = n_in_timesteps
        self.n_out_timesteps = n_out_timesteps
        self.relative_position_bias = relative_position_bias
        self.nice_norm = nice_norm

        self._build_model()

    def _build_model(self) -> None:
        """Check the configuration and build the layers.

        The sharded layers are built if the ``DTP`` group has more than one
        rank, otherwise single-process layers. The layers are also grouped into
        ``params["low_lr"]`` (convolutions and the upsampling mix) and
        ``params["normal_lr"]`` (transformer blocks), for separate learning
        rates.

        Raises
        ------
        AssertionError
            If a window size is odd, or the width is not divisible by the size
            of `spatial_group` times the patch and window sizes.
        ValueError
            If `upsample_mode` is not ``"conv_transpose"``,
            ``"conv_transpose_smooth"`` or ``"interpolate"``,
            or if `residual_output` is set and the channels do not split into
            timesteps evenly on every ``JChannel`` shard.
        """
        if self.upsample_mode not in UPSAMPLE_MODES:
            raise ValueError(
                f"upsample_mode must be one of {UPSAMPLE_MODES}, "
                f"got {self.upsample_mode!r}."
            )
        # Input channels of `upsample_mix`: the transposed convolution halves
        # the channels, the interpolation keeps them.
        self._conv_transpose = self.upsample_mode != "interpolate"
        self._mix_in_dim = (
            self.embed_dim if self._conv_transpose else 2 * self.embed_dim
        )

        assert self.window_size_outer[0] % 2 == 0, (
            "window_outer[0] size must be divisible by 2"
        )
        assert self.window_size_outer[1] % 2 == 0, (
            "window_outer[1] size must be divisible by 2"
        )
        assert self.window_size_inner[0] % 2 == 0, (
            "window_inner[0] size must be divisible by 2"
        )
        assert self.window_size_inner[1] % 2 == 0, (
            "window_inner[1] size must be divisible by 2"
        )

        # Activation
        self.activation = torch.nn.GELU()

        self.channel_group_size = (
            dist.get_world_size(group=self.channel_group)
            if self.channel_group is not None
            else 1
        )
        self.spatial_group_size = (
            dist.get_world_size(group=self.spatial_group)
            if self.spatial_group is not None
            else 1
        )
        self.dtp_group_size = (
            dist.get_world_size(group=self.dtp_group)
            if self.dtp_group is not None
            else 1
        )
        self.up_group_size = (
            dist.get_world_size(group=self.up_group) if self.up_group is not None else 1
        )

        if self.residual_output:
            self._check_residual_layout()

        self._parallelism = self.dtp_group_size

        self.local_rank = self.dtp_group.rank() if self.dtp_group is not None else 0

        assert (
            self.width
            % (self.spatial_group_size * self.kernel_size * self.window_size_outer[1])
            == 0
        ), "Width of outer layer is not divisible by outer window size."
        assert (
            self.width
            % (
                self.spatial_group_size
                * 2
                * self.kernel_size
                * self.window_size_inner[1]
            )
            == 0
        ), "Width of inner layer is not divisible by outer window size."

        # Patch embedding
        if self._parallelism > 1:
            self._build_dist_model()
        else:
            self._build_sequential_model()

        upsample = [self.upsample] if self._conv_transpose else []
        if self.upsample_mode == "conv_transpose_smooth":
            upsample.append(self.upsample_smooth)
        self.params = torch.nn.ModuleDict(
            {
                "low_lr": torch.nn.ModuleList(
                    [
                        self.patch_embedding,
                        self.downsample,
                        *upsample,
                        self.upsample_mix,
                        self.patch_recovery,
                    ]
                ),
                "normal_lr": torch.nn.ModuleList(
                    [self.transformer_1, self.transformer_down, self.transformer_2]
                ),
            }
        )

    def _build_dist_model(self) -> None:
        """Build the layers sharded over the ``JSpatial`` and ``JChannel`` groups.

        Raises
        ------
        AssertionError
            If `channel_group`, `spatial_group` or `dtp_group` is None.
        """
        assert self.channel_group is not None, (
            "channel_group must not be None for distributed model"
        )
        assert self.spatial_group is not None, (
            "spatial_group must not be None for distributed model"
        )

        assert self.dtp_group is not None, (
            "dtp_group must not be None for distributed model"
        )

        self.patch_embedding: torch.nn.Module = DistributedConv2d(
            self.in_channels,
            self.embed_dim,  # global values
            self.kernel_size,
            self.device,
            self.spatial_group,
            self.channel_group,
            stride=self.stride,
            padding=(self.padding,),
            dilation=self.dilation,
            groups=1,
            bias=True,
            dtype=self.dtype,
        )

        self.downsample: torch.nn.Module = DistributedConv2d(
            self.embed_dim,
            self.embed_dim * 2,  # global values
            2,
            self.device,
            self.spatial_group,
            self.channel_group,
            stride=2,
            padding=(self.padding,),
            dilation=self.dilation,
            groups=1,
            bias=True,
            dtype=self.dtype,
        )

        if self._conv_transpose:
            self.upsample: torch.nn.Module = DistributedConvTranspose2d(
                self.embed_dim * 2,
                self.embed_dim,  # global values
                2,
                self.device,
                self.spatial_group,
                self.channel_group,
                stride=2,
                padding=self.padding,
                dilation=self.dilation,
                groups=1,
                bias=True,
                dtype=self.dtype,
            )
        if self.upsample_mode == "conv_transpose_smooth":
            # Applied like `patch_recovery`: periodic halo, then cropped.
            self.upsample_smooth: torch.nn.Module = DistributedConv2d(
                self.embed_dim,
                self.embed_dim,  # global values
                3,
                self.device,
                self.spatial_group,
                self.channel_group,
                stride=1,
                padding=(1, 1),
                dilation=1,
                groups=1,
                bias=True,
                dtype=self.dtype,
            )
            self._zero_init(self.upsample_smooth)

        # each process would have weights: [embed //2 , embed]
        self.upsample_mix: torch.nn.Module = DistributedLinear(
            in_dim=self._mix_in_dim,
            out_dim=self.embed_dim,
            bias=True,
            local_rank=self.local_rank,
            device=self.device,
            model_group=self.channel_group,
            row_group=self.spatial_group,
            col_group=self.channel_group,
        )

        # Smoothing convolution after the bilinear upsampling. Its input carries
        # one periodic halo column on each side (see `_lon_halo`); jigsaw's
        # zero/neighbour padding only reaches the outputs cropped afterwards.
        self.patch_recovery: torch.nn.Module = DistributedConv2d(
            self.embed_dim + self.in_channels,
            self.out_channels,  # global values
            3,
            self.device,
            self.spatial_group,
            self.channel_group,
            stride=1,
            padding=(1, 1),
            dilation=1,
            groups=1,
            bias=True,
            dtype=self.dtype,
        )

        # Rolls by one longitude: their first/last column is the periodic
        # neighbour of the local shard, also across the rank 0 / last-rank seam.
        self.roll_lon_fwd: torch.nn.Module = DistributedRoll(
            shifts=(1,),
            dims=(-1,),
            distributed_dims=(-1,),
            spatial_groups=(self.spatial_group,),
            device=self.device,
            dtype=self.dtype,
        )
        self.roll_lon_bwd: torch.nn.Module = DistributedRoll(
            shifts=(-1,),
            dims=(-1,),
            distributed_dims=(-1,),
            spatial_groups=(self.spatial_group,),
            device=self.device,
            dtype=self.dtype,
        )

        # Transformer blocks
        if self.nice_norm:
            self.transformer_1 = torch.nn.ModuleList(
                [
                    transformer.DistributedNICETransformer(
                        in_dim=self.embed_dim,
                        embed_dim=self.embed_dim,
                        out_dim=self.embed_dim,
                        heads=self.heads[0],
                        noise_dim=self.noise_dim,
                        dropout=self.dropout,  # dropout
                        local_rank=self.local_rank,
                        device=self.device,
                        model_group=self.dtp_group,
                        spatial_group=self.spatial_group,
                        channel_group=self.channel_group,
                        qk_norm=self.qk_norm,
                        shard_qk_norm=self.shard_qk_norm,
                        dtype=self.dtype,
                        mlp_ratio=self.mlp_ratio,
                        window_size=self.window_size_outer,
                        relative_position_bias=self.relative_position_bias,
                    ).to(self.device)
                    for _ in torch.arange(2 * self.n_full_blocks[0])
                ]
            )

            self.transformer_down = torch.nn.ModuleList(
                [
                    transformer.DistributedNICETransformer(
                        in_dim=self.embed_dim * 2,
                        embed_dim=self.embed_dim * 2,
                        out_dim=self.embed_dim * 2,
                        heads=self.heads[1],
                        noise_dim=self.noise_dim,
                        dropout=self.dropout,  # dropout
                        local_rank=self.local_rank,
                        device=self.device,
                        model_group=self.dtp_group,
                        spatial_group=self.spatial_group,
                        channel_group=self.channel_group,
                        qk_norm=self.qk_norm,
                        shard_qk_norm=self.shard_qk_norm,
                        dtype=self.dtype,
                        mlp_ratio=self.mlp_ratio,
                        window_size=self.window_size_inner,
                        relative_position_bias=self.relative_position_bias,
                    ).to(self.device)
                    for _ in torch.arange(2 * self.n_full_blocks[1])
                ]
            )

            self.transformer_2 = torch.nn.ModuleList(
                [
                    transformer.DistributedNICETransformer(
                        in_dim=self.embed_dim,
                        embed_dim=self.embed_dim,
                        out_dim=self.embed_dim,
                        heads=self.heads[2],
                        noise_dim=self.noise_dim,
                        dropout=self.dropout,  # dropout
                        local_rank=self.local_rank,
                        device=self.device,
                        model_group=self.dtp_group,
                        spatial_group=self.spatial_group,
                        channel_group=self.channel_group,
                        qk_norm=self.qk_norm,
                        shard_qk_norm=self.shard_qk_norm,
                        dtype=self.dtype,
                        mlp_ratio=self.mlp_ratio,
                        window_size=self.window_size_outer,
                        relative_position_bias=self.relative_position_bias,
                    ).to(self.device)
                    for _ in torch.arange(2 * self.n_full_blocks[2])
                ]
            )
        else:
            self.transformer_1 = torch.nn.ModuleList(
                [
                    transformer.DistributedTransformer(
                        in_dim=self.embed_dim,
                        embed_dim=self.embed_dim,
                        out_dim=self.embed_dim,
                        heads=self.heads[0],
                        dropout=self.dropout,  # dropout
                        local_rank=self.local_rank,
                        device=self.device,
                        model_group=self.dtp_group,
                        spatial_group=self.spatial_group,
                        channel_group=self.channel_group,
                        qk_norm=self.qk_norm,
                        shard_qk_norm=self.shard_qk_norm,
                        dtype=self.dtype,
                        mlp_ratio=self.mlp_ratio,
                        window_size=self.window_size_outer,
                        relative_position_bias=self.relative_position_bias,
                    ).to(self.device)
                    for _ in torch.arange(2 * self.n_full_blocks[0])
                ]
            )

            self.transformer_down = torch.nn.ModuleList(
                [
                    transformer.DistributedTransformer(
                        in_dim=self.embed_dim * 2,
                        embed_dim=self.embed_dim * 2,
                        out_dim=self.embed_dim * 2,
                        heads=self.heads[1],
                        dropout=self.dropout,  # dropout
                        local_rank=self.local_rank,
                        device=self.device,
                        model_group=self.dtp_group,
                        spatial_group=self.spatial_group,
                        channel_group=self.channel_group,
                        qk_norm=self.qk_norm,
                        shard_qk_norm=self.shard_qk_norm,
                        dtype=self.dtype,
                        mlp_ratio=self.mlp_ratio,
                        window_size=self.window_size_inner,
                        relative_position_bias=self.relative_position_bias,
                    ).to(self.device)
                    for _ in torch.arange(2 * self.n_full_blocks[1])
                ]
            )

            self.transformer_2 = torch.nn.ModuleList(
                [
                    transformer.DistributedTransformer(
                        in_dim=self.embed_dim,
                        embed_dim=self.embed_dim,
                        out_dim=self.embed_dim,
                        heads=self.heads[2],
                        dropout=self.dropout,  # dropout
                        local_rank=self.local_rank,
                        device=self.device,
                        model_group=self.dtp_group,
                        spatial_group=self.spatial_group,
                        channel_group=self.channel_group,
                        qk_norm=self.qk_norm,
                        shard_qk_norm=self.shard_qk_norm,
                        dtype=self.dtype,
                        mlp_ratio=self.mlp_ratio,
                        window_size=self.window_size_outer,
                        relative_position_bias=self.relative_position_bias,
                    ).to(self.device)
                    for _ in torch.arange(2 * self.n_full_blocks[2])
                ]
            )

        self.roll_out: torch.nn.Module = DistributedRoll(
            shifts=(self.window_size_outer[0] // 2, self.window_size_outer[1] // 2),
            dims=(-3, -2),
            distributed_dims=(-2,),
            spatial_groups=(self.spatial_group,),
            device=self.device,
            dtype=self.dtype,
        )

        self.unroll_out: torch.nn.Module = DistributedRoll(
            shifts=(
                -(self.window_size_outer[0] // 2),
                -(self.window_size_outer[1] // 2),
            ),
            dims=(-3, -2),
            distributed_dims=(-2,),
            spatial_groups=(self.spatial_group,),
            device=self.device,
            dtype=self.dtype,
        )
        self.roll_in: torch.nn.Module = DistributedRoll(
            shifts=(self.window_size_inner[0] // 2, self.window_size_inner[1] // 2),
            dims=(-3, -2),
            distributed_dims=(-2,),
            spatial_groups=(self.spatial_group,),
            device=self.device,
            dtype=self.dtype,
        )

        self.unroll_in: torch.nn.Module = DistributedRoll(
            shifts=(
                -(self.window_size_inner[0] // 2),
                -(self.window_size_inner[1] // 2),
            ),
            dims=(-3, -2),
            distributed_dims=(-2,),
            spatial_groups=(self.spatial_group,),
            device=self.device,
            dtype=self.dtype,
        )

        # The weight is replicated over the spatial group too; DistributedLinear
        # marks only its bias, over row_group, and syncs both in its forward.
        for p in self.upsample_mix.parameters():
            parallel.mark_replicated(p, self.spatial_group, extend=True)
        parallel.broadcast_replicas(self.upsample_mix)

    def _build_sequential_model(self) -> None:
        """Build the single-process layers."""
        self.patch_embedding = torch.nn.Conv2d(
            self.in_channels,
            self.embed_dim,  # global values
            self.kernel_size,
            self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=1,
            bias=True,
            device=self.device,
            dtype=self.dtype,
        )

        self.downsample = torch.nn.Conv2d(
            self.embed_dim,
            self.embed_dim * 2,  # global values
            2,
            2,
            padding=self.padding,
            dilation=self.dilation,
            groups=1,
            device=self.device,
            bias=True,
            dtype=self.dtype,
        )

        if self._conv_transpose:
            self.upsample = torch.nn.ConvTranspose2d(
                self.embed_dim * 2,
                self.embed_dim,  # global values
                2,
                2,
                padding=self.padding,
                dilation=self.dilation,
                groups=1,
                device=self.device,
                bias=True,
                dtype=self.dtype,
            )
        if self.upsample_mode == "conv_transpose_smooth":
            self.upsample_smooth = torch.nn.Conv2d(
                self.embed_dim,
                self.embed_dim,
                3,
                1,
                padding=(1, 1),
                bias=True,
                device=self.device,
                dtype=self.dtype,
            )
            self._zero_init(self.upsample_smooth)

        self.upsample_mix = torch.nn.Linear(
            self._mix_in_dim,
            self.embed_dim,
            bias=True,
            device=self.device,
            dtype=self.dtype,
        )

        self.patch_recovery = torch.nn.Conv2d(
            self.embed_dim + self.in_channels,
            self.out_channels,  # global values
            3,
            1,
            padding=(1, 1),
            dilation=1,
            bias=True,
            groups=1,
            device=self.device,
            dtype=self.dtype,
        )

        self.roll_lon_fwd = Roll(shifts=(1,), dims=(-1,))
        self.roll_lon_bwd = Roll(shifts=(-1,), dims=(-1,))

        # Use normal transformer if `nice_norm` is set to false
        block_cls = (
            transformer.NiceTransformer
            if self.nice_norm
            else transformer.TransformerBlock
        )
        # Only the NICE blocks take the size of the noise vector
        block_kwargs: dict[str, Any] = (
            {"noise_dim": self.noise_dim} if self.nice_norm else {}
        )
        block_kwargs["qk_norm"] = self.qk_norm
        block_kwargs["mlp_ratio"] = self.mlp_ratio
        block_kwargs["relative_position_bias"] = self.relative_position_bias

        self.transformer_1 = torch.nn.ModuleList(
            [
                block_cls(
                    in_dim=self.embed_dim,
                    embed_dim=self.embed_dim,
                    out_dim=self.embed_dim,
                    heads=self.heads[0],
                    dropout=1e-3,
                    device=self.device,
                    window_size=self.window_size_outer,
                    **block_kwargs,
                ).to(self.device)
                for i in torch.arange(2 * self.n_full_blocks[0])
            ]
        )

        self.transformer_down = torch.nn.ModuleList(
            [
                block_cls(
                    in_dim=self.embed_dim * 2,
                    embed_dim=self.embed_dim * 2,
                    out_dim=self.embed_dim * 2,
                    heads=self.heads[1],
                    dropout=1e-3,
                    device=self.device,
                    window_size=self.window_size_inner,
                    **block_kwargs,
                ).to(self.device)
                for i in torch.arange(2 * self.n_full_blocks[1])
            ]
        )

        self.transformer_2 = torch.nn.ModuleList(
            [
                block_cls(
                    in_dim=self.embed_dim,
                    embed_dim=self.embed_dim,
                    out_dim=self.embed_dim,
                    heads=self.heads[2],
                    dropout=1e-3,
                    device=self.device,
                    window_size=self.window_size_outer,
                    **block_kwargs,
                ).to(self.device)
                for i in torch.arange(2 * self.n_full_blocks[2])
            ]
        )

        self.roll_out = Roll(
            shifts=(self.window_size_outer[0] // 2, self.window_size_outer[1] // 2),
            dims=(-3, -2),
        )
        self.unroll_out = Roll(
            shifts=(-self.window_size_outer[0] // 2, -self.window_size_outer[1] // 2),
            dims=(-3, -2),
        )
        self.roll_in = Roll(
            shifts=(self.window_size_inner[0] // 2, self.window_size_inner[1] // 2),
            dims=(-3, -2),
        )
        self.unroll_in = Roll(
            shifts=(-self.window_size_inner[0] // 2, -self.window_size_inner[1] // 2),
            dims=(-3, -2),
        )

    @staticmethod
    def _zero_init(module: torch.nn.Module) -> None:
        """Set all parameters of `module` to zero, in place."""
        with torch.no_grad():
            for p in module.parameters():
                p.zero_()

    def _check_residual_layout(self) -> None:
        """Check that the last input timestep lines up with the outputs.

        The input channels of a ``JChannel`` shard are its variables for each
        input timestep, followed by the constant masks; its output channels are
        its variables for each output timestep. Every shard must hold the same
        number of variables, so that the last input timestep can be added to
        each output timestep locally.

        Raises
        ------
        ValueError
            If the channels do not split into timesteps evenly on every shard.
        """
        n_in, n_out = self.n_in_timesteps, self.n_out_timesteps
        if n_in < 1 or n_out < 1 or self.out_channels % n_out:
            raise ValueError(
                f"residual_output needs out_channels={self.out_channels} to be "
                f"a multiple of n_out_timesteps={n_out} >= 1, and "
                f"n_in_timesteps={n_in} >= 1."
            )
        n_vars = self.out_channels // n_out
        if n_vars % self.channel_group_size or n_in * n_vars > self.in_channels:
            raise ValueError(
                f"residual_output needs the {n_vars} variables to split evenly "
                f"over {self.channel_group_size} JChannel shards, and "
                f"in_channels={self.in_channels} to hold {n_in} timesteps of "
                f"them."
            )

    def _last_input_step(self, x: torch.Tensor) -> torch.Tensor:
        """Return the local variables of the last input timestep, in fp32.

        Parameters
        ----------
        x : torch.Tensor
            Local input of shape ``(..., in_channels, lat, lon)``.

        Returns
        -------
        torch.Tensor
            Shape ``(..., variables, lat, lon)``, the variables of this
            ``JChannel`` shard.
        """
        n_vars = self.out_channels // self.n_out_timesteps // self.channel_group_size
        start = (self.n_in_timesteps - 1) * n_vars
        return x[..., start : start + n_vars, :, :].float()

    def _add_last_input_step(
        self, x: torch.Tensor, x_last: torch.Tensor
    ) -> torch.Tensor:
        """Add the last input timestep to every output timestep, in fp32.

        Parameters
        ----------
        x : torch.Tensor
            Predicted change of shape ``(..., out_channels, lat, lon)``.
        x_last : torch.Tensor
            Output of `_last_input_step`.

        Returns
        -------
        torch.Tensor
            The fp32 prediction of the full state, shaped like `x`.
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_last = torch.cat([x_last] * self.n_out_timesteps, dim=-3)
            return x.float() + x_last

    def _lon_halo(self, x: torch.Tensor) -> torch.Tensor:
        """Pad the local shard periodically by one longitude on each side.

        The halo columns come from the neighbouring ``JSpatial`` ranks, and the
        first and last rank wrap around to each other, since longitude is
        periodic. With one rank the field wraps onto itself.

        Parameters
        ----------
        x : torch.Tensor
            Local field of shape ``(batch, channels, lat, lon)``.

        Returns
        -------
        torch.Tensor
            Field of shape ``(batch, channels, lat, lon + 2)``.
        """
        left = self.roll_lon_fwd(x)[..., :1]
        right = self.roll_lon_bwd(x)[..., -1:]
        return torch.cat((left, x, right), dim=-1)

    def _upsample(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample the output of the second set of blocks by 2.

        With `upsample_mode` ``"conv_transpose"`` this applies `upsample`. With
        ``"conv_transpose_smooth"`` it adds `upsample_smooth` of that, applied
        with a periodic longitude halo of one column that is cropped again. With
        ``"interpolate"`` it interpolates bilinearly, periodic in longitude:
        with one halo column on each side, the upsampled columns
        ``[2, 2 lon + 2)`` only depend on true or periodic neighbours and are
        kept. Latitudes are clamped at the poles.

        Parameters
        ----------
        x : torch.Tensor
            Local field of shape ``(batch, 2 * embed_dim, lat, lon)``, with the
            channels sharded over ``JChannel``.

        Returns
        -------
        torch.Tensor
            Local field of shape ``(batch, channels, 2 lat, 2 lon)``, with
            `embed_dim` (``"conv_transpose"``, ``"conv_transpose_smooth"``) or
            ``2 * embed_dim`` (``"interpolate"``) global channels.
        """
        if self.upsample_mode == "conv_transpose":
            return self.upsample(x)
        if self.upsample_mode == "conv_transpose_smooth":
            x = self.upsample(x)  # [B, C, 2 lat, 2 lon]
            smooth = self.upsample_smooth(self._lon_halo(x))  # [.., 2 lon + 2]
            return x + smooth[..., 1:-1]
        x = self._lon_halo(x)  # [B, 2C, lat, lon + 2]
        x = torch.nn.functional.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )  # [B, 2C, 2 lat, 2 lon + 4]
        return x[..., 2:-2]  # [B, 2C, 2 lat, 2 lon]

    def _get_windows(self, x: torch.Tensor, window_size: Sequence[int]) -> torch.Tensor:
        """Split a field into non-overlapping attention windows.

        Parameters
        ----------
        x : torch.Tensor
            Field of shape ``(batch, lat, lon, channels)``.
        window_size : Sequence[int]
            Window size ``(lat, lon)``. Must divide the field size.

        Returns
        -------
        torch.Tensor
            Windows of shape ``(batch * n_windows, window_lat * window_lon,
            channels)``.
        """
        batch_size, xlat, xlon, channels = x.shape
        x = x.reshape(
            batch_size,
            xlat // window_size[0],
            window_size[0],
            xlon // window_size[1],
            window_size[1],
            channels,
        )
        x = x.permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(-1, window_size[0] * window_size[1], channels)  # windows
        return x

    def _reverse_windows(
        self,
        x: torch.Tensor,
        batch_size: int,
        xlat: int,
        xlon: int,
        channels: int,
        window_size: Sequence[int],
    ) -> torch.Tensor:  # noqa: N803
        """Reassemble a field from its attention windows.

        This is the inverse of :meth:`_get_windows`.

        Parameters
        ----------
        x : torch.Tensor
            Windows of shape ``(batch * n_windows, window_lat * window_lon,
            channels)``.
        batch_size : int
            Batch size of the field.
        xlat : int
            Number of latitudes of the field.
        xlon : int
            Number of longitudes of the field.
        channels : int
            Number of channels of the field.
        window_size : Sequence[int]
            Window size ``(lat, lon)``.

        Returns
        -------
        torch.Tensor
            Field of shape ``(batch, lat, lon, channels)``.
        """
        x = x.reshape(
            batch_size,
            xlat // window_size[0],
            xlon // window_size[1],
            window_size[0],
            window_size[1],
            channels,
        )
        x = x.permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(batch_size, xlat, xlon, channels)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the output fields from the input fields.

        A new noise vector for the NICE normalization is drawn on every call,
        also if `nice_norm` is False.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, in_channels, height, width)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, out_channels, height, width)``.
        """
        # noise has shape [(sample), batch, noise_dim]
        noise = (
            torch.randn(x.shape[0], self.noise_dim, device=self.device).to(self.dtype)
            / self.noise_dim
        )

        # x has global shape (B, channels, xlat, xlon)
        x_res = x.clone()
        # Taken before any layer, so it keeps the input's precision.
        x_last = self._last_input_step(x) if self.residual_output else None
        x = self.patch_embedding(x)

        batch_size, channels, xlat, xlon = x.shape  # noqa: N806
        x = x.permute(0, 2, 3, 1).contiguous()

        # attention
        for i in range(self.n_full_blocks[0]):
            x = self._get_windows(x, self.window_size_outer)
            # x has shape: [(S), B*n_windows, window_size_outer[0] * window_size_outer[1], channels]
            n_windows = x.shape[0] // batch_size
            # noise has shape [B, noise_dim] --> use interleave to make it [B*n_windows]
            noise_transformer = noise.repeat_interleave(n_windows, dim=0)
            if self.nice_norm:
                x = self.transformer_1[i * 2](x, noise_transformer)
            else:
                x = self.transformer_1[i * 2](x)
            x = self._reverse_windows(
                x, batch_size, xlat, xlon, channels, self.window_size_outer
            )
            x = self.roll_out(x)
            x = self._get_windows(x, self.window_size_outer)
            if self.nice_norm:
                x = self.transformer_1[i * 2 + 1](
                    x,
                    noise_transformer,
                )
            else:
                x = self.transformer_1[i * 2 + 1](
                    x,
                )
            x = self._reverse_windows(
                x, batch_size, xlat, xlon, channels, self.window_size_outer
            )
            x = self.unroll_out(x)  # [B, lat, lon, channels]

        x_res2 = x.clone()
        x = x.permute(0, 3, 1, 2).contiguous()
        # (B, channels, lat, lon)
        x = self.downsample(x)
        # (B, 2*channels, lat/2, lon/2)

        batch_size, channels, xlat, xlon = x.shape  # noqa: N806
        x = x.permute(0, 2, 3, 1).contiguous()

        for i in range(self.n_full_blocks[1]):
            x = self._get_windows(x, self.window_size_inner)
            n_windows = x.shape[0] // batch_size
            noise_transformer_down = noise.repeat_interleave(n_windows, dim=0)
            if self.nice_norm:
                x = self.transformer_down[i * 2](
                    x,
                    noise_transformer_down,
                )
            else:
                x = self.transformer_down[i * 2](
                    x,
                )
            x = self._reverse_windows(
                x, batch_size, xlat, xlon, channels, self.window_size_inner
            )
            x = self.roll_in(x)
            x = self._get_windows(x, self.window_size_inner)
            if self.nice_norm:
                x = self.transformer_down[i * 2 + 1](
                    x,
                    noise_transformer_down,
                )
            else:
                x = self.transformer_down[i * 2 + 1](
                    x,
                )
            x = self._reverse_windows(
                x, batch_size, xlat, xlon, channels, self.window_size_inner
            )
            x = self.unroll_in(x)  # [B, lat, lon, channels]

        x = x.permute(0, 3, 1, 2).contiguous()

        x = self._upsample(x)

        batch_size, _, xlat, xlon = x.shape

        x = x.permute(0, 2, 3, 1).flatten(start_dim=1, end_dim=2).contiguous()
        x = self.activation(x)
        x = self.upsample_mix(x)
        channels = x.shape[-1]  # local embed_dim
        x = x.reshape(batch_size, xlat, xlon, channels)

        x = x + x_res2

        for i in range(self.n_full_blocks[2]):
            x = self._get_windows(x, self.window_size_outer)
            n_windows = x.shape[0] // batch_size
            noise_transformer = noise.repeat_interleave(n_windows, dim=0)

            if self.nice_norm:
                x = self.transformer_2[i * 2](
                    x,
                    noise_transformer,
                )
            else:
                x = self.transformer_2[i * 2](
                    x,
                )
            x = self._reverse_windows(
                x, batch_size, xlat, xlon, channels, self.window_size_outer
            )
            x = self.roll_out(x)
            x = self._get_windows(x, self.window_size_outer)
            if self.nice_norm:
                x = self.transformer_2[i * 2 + 1](
                    x,
                    noise_transformer,
                )
            else:
                x = self.transformer_2[i * 2 + 1](
                    x,
                )
            x = self._reverse_windows(
                x, batch_size, xlat, xlon, channels, self.window_size_outer
            )
            x = self.unroll_out(x)  # [B, lat, lon, channels]
        batch_size, xlat, xlon, channels = x.shape  # noqa: N806
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W_local]

        # Bilinear x2 upsampling, periodic in longitude. With one halo column on
        # each side the upsampled columns [1, 2 W_local + 3) are exact, the
        # outer two are clamped at the shard edge, so keep one exact halo
        # column per side for the smoothing convolution.
        x = self._lon_halo(x)  # [B, C, H, W_local + 2]
        x = torch.nn.functional.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )  # [B, C, 2H, 2 W_local + 4]
        x = x[..., 1:-1]  # [B, C, 2H, 2 W_local + 2]

        x_res = self._lon_halo(x_res)  # [B, in_channels, 2H, 2 W_local + 2]
        x = self.patch_recovery(torch.cat((x, x_res), dim=-3))
        # Outputs at the halo columns saw jigsaw's padding instead of periodic
        # neighbours; the same crop on every rank removes them.
        x = x[..., 1:-1]  # [B, out_channels, 2H, 2 W_local]
        if self.residual_output:
            x = self._add_last_input_step(x, x_last)
        return x

"""Layer norms that reproduce, on one process, the norms of a channel-sharded model."""

import torch
import torch_blue.vi as vi


class ShardedLayerNorm(torch.nn.LayerNorm):
    """Layer norm that normalizes contiguous chunks of the last dimension separately.

    Equals concatenating `n_shards` layer norms over ``normalized_shape //
    n_shards`` channels each, as the ranks of a ``JChannel`` group of size
    `n_shards` apply them to their channel shards. The scale and shift span the
    full width, so the state dict matches that of
    ``torch.nn.LayerNorm(normalized_shape)``.

    Parameters
    ----------
    normalized_shape : int
        Size of the normalized last dimension.
    n_shards : int, default: 1
        Number of chunks normalized separately. Must divide
        `normalized_shape`. With 1 this is a plain :class:`torch.nn.LayerNorm`.
    eps : float, default: 1e-5
        Added to the variance for numerical stability.
    elementwise_affine : bool, default: True
        Whether to learn a scale.
    bias : bool, default: True
        Whether to learn a shift, if `elementwise_affine`.
    device : torch.device, optional
        Device to place parameters on.
    dtype : torch.dtype, optional
        Data type of the parameters.

    Raises
    ------
    ValueError
        If `n_shards` does not divide `normalized_shape`.
    """

    def __init__(
        self,
        normalized_shape: int,
        n_shards: int = 1,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if normalized_shape % n_shards:
            raise ValueError(
                f"normalized_shape={normalized_shape} is not divisible by "
                f"n_shards={n_shards}"
            )
        super().__init__(
            normalized_shape,
            eps=eps,
            elementwise_affine=elementwise_affine,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.n_shards = n_shards

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Normalize each chunk of the last dimension and apply the scale and shift.

        Parameters
        ----------
        input : torch.Tensor
            Tensor whose last dimension has size `normalized_shape`.

        Returns
        -------
        torch.Tensor
            Tensor of the same shape as `input`.
        """
        if self.n_shards == 1:
            return super().forward(input)
        chunk = self.normalized_shape[0] // self.n_shards
        x = torch.nn.functional.layer_norm(
            input.unflatten(-1, (self.n_shards, chunk)), (chunk,), eps=self.eps
        )
        x = x.flatten(-2)
        if self.weight is not None:
            x = x * self.weight
        if self.bias is not None:
            x = x + self.bias
        return x

    def extra_repr(self) -> str:
        """Return the layer norm fields and the number of shards.

        Returns
        -------
        str
            The fields of :class:`torch.nn.LayerNorm` and `n_shards`.
        """
        return f"{super().extra_repr()}, n_shards={self.n_shards}"


class HeadShardedLayerNorm(torch.nn.Module):
    """Query or key norm with its own scale and shift for each contiguous group of heads.

    Equals `n_shards` separate ``torch.nn.LayerNorm(head_dim)``, each applied to
    one of `n_shards` contiguous groups of heads, as the ranks of a ``JChannel``
    group of size `n_shards` hold them with sharded query and key norms.

    Parameters
    ----------
    head_dim : int
        Size of each head, the normalized last dimension.
    n_shards : int
        Number of head groups. Must divide the number of heads of the input.
    eps : float, default: 1e-5
        Added to the variance for numerical stability.
    head_axis : int, default: -3
        Negative index of the heads axis of the input: -3 for the ``(batch,
        heads, seq, head_dim)`` layout of torch SDPA, -2 for the ``(batch, seq,
        heads, head_dim)`` layout of Transformer Engine.
    device : torch.device, optional
        Device to place parameters on.
    dtype : torch.dtype, optional
        Data type of the parameters.

    Attributes
    ----------
    weight : torch.nn.Parameter
        Scale of each head group, of shape ``(n_shards, head_dim)``.
    bias : torch.nn.Parameter
        Shift of each head group, of shape ``(n_shards, head_dim)``.
    """

    def __init__(
        self,
        head_dim: int,
        n_shards: int,
        eps: float = 1e-5,
        head_axis: int = -3,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.n_shards = n_shards
        self.eps = eps
        self.head_axis = head_axis
        self.weight = torch.nn.Parameter(
            torch.ones(n_shards, head_dim, device=device, dtype=dtype)
        )
        self.bias = torch.nn.Parameter(
            torch.zeros(n_shards, head_dim, device=device, dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each head and apply the scale and shift of its group.

        Parameters
        ----------
        x : torch.Tensor
            Queries or keys, with the heads at `head_axis` and `head_dim` last.

        Returns
        -------
        torch.Tensor
            Tensor of the same shape as `x`.
        """
        x = torch.nn.functional.layer_norm(x, (self.head_dim,), eps=self.eps)
        x = x.unflatten(self.head_axis, (self.n_shards, -1))
        # Broadcast each group's affine over its heads and every axis up to head_dim.
        shape = (self.n_shards,) + (1,) * (-self.head_axis - 1) + (self.head_dim,)
        x = x * self.weight.view(shape) + self.bias.view(shape)
        return x.flatten(self.head_axis - 1, self.head_axis)

    def extra_repr(self) -> str:
        """Return the head size, number of shards, epsilon and heads axis.

        Returns
        -------
        str
            `head_dim`, `n_shards`, `eps` and `head_axis`.
        """
        return (
            f"head_dim={self.head_dim}, n_shards={self.n_shards}, eps={self.eps}, "
            f"head_axis={self.head_axis}"
        )


# torch_blue bans classes by exact type, so subclasses of torch.nn.LayerNorm
# would otherwise become variational.
vi.utils.convert.ban_convert([ShardedLayerNorm, HeadShardedLayerNorm])

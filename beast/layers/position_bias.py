"""Learned relative position bias for windowed attention (as in Swin)."""

from collections.abc import Sequence

import torch


class RelativePositionBias(torch.nn.Module):
    """Learned attention bias that depends on the offset between two tokens.

    For a window of ``(lat, lon)`` tokens, every head has one learned value per
    offset ``(d_lat, d_lon)`` with ``|d_lat| < lat`` and ``|d_lon| < lon``. The
    bias between query token ``a`` and key token ``b`` is the value of their
    offset, added to the attention logits. Tokens are numbered latitude-major,
    ``i * lon + j``, as ``Beast._get_windows`` lays them out.

    The table starts at zero, so a model with the bias starts out computing
    exactly what it would without it.

    Parameters
    ----------
    window_size : Sequence[int]
        Window size ``(lat, lon)`` in tokens.
    heads : int
        Number of heads the table holds values for.
    head_slice : tuple[int, int], optional
        Heads ``[start, stop)`` whose bias `forward` returns, e.g. the heads of
        one ``JChannel`` shard. Default: all heads.
    device : torch.device, optional
        Device of the table.

    Attributes
    ----------
    table : torch.nn.Parameter
        Bias of shape ``(heads, 2 * lat - 1, 2 * lon - 1)``; entry
        ``[h, d_lat + lat - 1, d_lon + lon - 1]`` is head ``h``'s bias for the
        offset ``(d_lat, d_lon)`` from key to query.
    """

    def __init__(
        self,
        window_size: Sequence[int],
        heads: int,
        head_slice: tuple[int, int] | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.window_size = (int(window_size[0]), int(window_size[1]))
        self.heads = heads
        self.head_slice = head_slice if head_slice is not None else (0, heads)
        wlat, wlon = self.window_size
        self.table = torch.nn.Parameter(
            torch.zeros(heads, 2 * wlat - 1, 2 * wlon - 1, device=device)
        )

    def forward(self) -> torch.Tensor:
        """Return the bias of the selected heads for all pairs of window tokens.

        Returns
        -------
        torch.Tensor
            Bias of shape ``(heads, n, n)`` with ``n = lat * lon``, entry
            ``[h, a, b]`` for query token ``a`` and key token ``b``.
        """
        wlat, wlon = self.window_size
        start, stop = self.head_slice
        # Flip both offset axes, so that a sliding window over them runs from
        # the largest offset to the smallest. `unfold` then gives, without an
        # index tensor of size n^2, r[h, P, p, Q, q] = table[h, 2 lat - 2 - P - Q,
        # 2 lon - 2 - p - q]. With P = lat - 1 - i_a, Q = i_b, p = lon - 1 - j_a
        # and q = j_b this is the bias for the offset (i_a - i_b, j_a - j_b).
        t = self.table[start:stop].flip(-2, -1)
        r = t.unfold(1, wlat, 1).unfold(2, wlon, 1)  # [h, P, p, Q, q]
        r = r.flip(1, 2)  # [h, i_a, j_a, i_b, j_b]
        n = wlat * wlon
        return r.reshape(stop - start, n, n)

"""ERA5 datasets: zarr-backed, dummy and event-based for evaluation."""

import dataclasses as dc
import os
from datetime import datetime, timedelta
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset

from beast.comm import execute_in_waves

SUBSAMPLING_FACTOR = int(os.getenv("BEAST_DS_HOURLY_SUBSAMPLING", 1))
"""Hours between the timesteps that the dataset uses.

Set with the environment variable ``BEAST_DS_HOURLY_SUBSAMPLING``; 1 by default.
When a time range is set, only timesteps whose hour is a multiple of this value
are kept. The time step `dt` advances the time index by
``dt // SUBSAMPLING_FACTOR``, so the data must have hourly timesteps.
"""


class ERA5Distributed(Dataset):
    """ERA5 dataset of ``(input, target)`` pairs read from a zarr directory.

    Inputs and targets stack one or more timesteps along the channel dimension,
    and inputs are followed by the constant masks. Values are normalized with
    the stored per-variable mean and standard deviation.

    If the ``DTP`` group has more than one rank, each rank loads only its
    shard: one of two channel halves and a slice of the longitudes. With an odd
    number of channels, constant masks are moved between the halves and the
    second half is zero-padded, so that both halves have the same size.

    A single rank can emit the channel layout of two ranks with
    `channel_layout_shards`, for a model trained with a ``JChannel`` group of
    size 2 that runs on one process: inputs, targets and loss weights are the
    items of ranks 0 and 1 of a ``DTP`` group of size 2, concatenated along the
    channels, over the whole grid. All variables are read once and permuted.

    Parameters
    ----------
    pg_rank : int
        Rank in the ``DTP`` process group.
    pg_size : int
        Size of the ``DTP`` process group.
    data_path : str
        Path to the zarr directory.
    constant_masks_path : str
        Directory containing the constant mask files.
    constant_masks : List[str]
        File names of the constant masks to use.
    normalization_dir : str
        Directory containing ``norm_mean.npy`` and ``norm_std.npy``.
    dt : int, default: 6
        Time between timesteps, in hours.
    n_in_timesteps : int, default: 1
        Number of input timesteps.
    n_out_timesteps : int, default: 1
        Number of output timesteps.
    dtype : torch.dtype, default: torch.float32
        Data type of inputs and targets.
    dsync_access : bool, default: False
        Whether to open the data in waves, to spread out file system access.
        Recommended beyond 512 nodes.
    time_range : Tuple[str, str], optional
        Start (inclusive) and end (exclusive) of the samples to use, formatted
        ``%Y-%m-%d``.
    transform : Callable, optional
        Transformation applied to the input.
    target_transform : Callable, optional
        Transformation applied to the target. Defaults to `transform`.
    rollout : int, default: 1
        Number of rollout steps. The target holds ``n_out_timesteps * rollout``
        timesteps.
    channel_layout_shards : {1, 2}, default: 1
        Number of channel ranks whose layout a single rank emits, see above.

    Attributes
    ----------
    in_timesteps : int
        Number of input timesteps, `n_in_timesteps`.
    out_timesteps : int
        Number of output timesteps, `n_out_timesteps`.
    dtp_size : int
        Size of the ``DTP`` process group, `pg_size`.
    dtp_rank : int
        Rank in the ``DTP`` process group, `pg_rank`.
    channel_layout_shards : int
        Number of channel ranks whose layout this rank emits,
        `channel_layout_shards`.
    datapath : str
        Path to the zarr directory, `data_path`.
    years : Tuple[str, str] or None
        Time range of the samples, `time_range`.
    mask_path : str
        Directory containing the constant mask files, `constant_masks_path`.
    zarr_data : xarray.Dataset
        The opened data, restricted to `time_range`.
    norm_values : dict[str, np.ndarray]
        Normalization ``"mean"`` and ``"std"`` per variable.
    n_data_items : int
        Number of timesteps in `zarr_data`.
    xlat, xlon : int
        Global grid size, rounded down to an even number.
    n_variables : int
        Global number of variables.
    constant_masks : np.ndarray
        Constant masks, of shape ``(n_masks, xlat, xlon)``.
    n_masks : int
        Number of constant masks.
    in_var : Tuple[int, int]
        Range of variables loaded by this rank.
    in_masks : Tuple[int, int]
        Range of constant masks used by this rank.
    in_out_xlon : Tuple[int, int]
        Range of longitudes loaded by this rank.
    input_pad_oddrank, output_pad_oddrank : int
        Channels of zero padding appended to inputs and targets on odd ranks.

    Raises
    ------
    ValueError
        If `channel_layout_shards` is not 1 or 2, or is 2 with a ``DTP`` group
        of more than one rank.
    """

    def __init__(
        self,
        pg_rank: int,
        pg_size: int,
        data_path: str,
        constant_masks_path: str,
        constant_masks: List[str],
        normalization_dir: str,
        dt: int = 6,
        n_in_timesteps: int = 1,
        n_out_timesteps: int = 1,
        dtype: torch.dtype = torch.float32,
        dsync_access: bool = False,
        time_range: Tuple[str, str] | None = None,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        rollout: int = 1,
        channel_layout_shards: int = 1,
    ):
        if channel_layout_shards not in (1, 2):
            raise ValueError(
                f"channel_layout_shards must be 1 or 2, got {channel_layout_shards}"
            )
        if channel_layout_shards > 1 and pg_size > 1:
            raise ValueError(
                f"channel_layout_shards={channel_layout_shards} needs a DTP group "
                f"of one rank, got {pg_size}"
            )
        self.channel_layout_shards = channel_layout_shards
        self.dt = dt
        self.in_timesteps = n_in_timesteps
        self.out_timesteps = n_out_timesteps

        self.dtype = dtype
        self.dtp_size = pg_size
        self.dtp_rank = pg_rank

        self.datapath = data_path
        self.years = time_range
        self.mask_path: str = constant_masks_path
        self.rollout = rollout
        mask_list = constant_masks

        self.norm_values: dict[str, np.ndarray] = {}

        def load_data() -> None:
            """Open the zarr data, restrict it to `time_range` and load masks and normalization."""
            try:
                self.zarr_data = xr.open_dataset(self.datapath, engine="zarr")
            except Exception:
                raise OSError(
                    "Given path does not point to a zarr directory. Data must be in zarr format."
                )

            try:
                self.xlat = self.zarr_data.sizes["latitude"]
                self.xlon = self.zarr_data.sizes["longitude"]
            except Exception:
                raise Exception(
                    "Zarr directory has no dimensions `latitude` and/or `longitude`. Cannot access spatial dimension"
                )

            if self.xlat % 2 == 1:
                self.xlat -= 1
            if self.xlon % 2 == 1:
                self.xlon -= 1

            try:
                times = pd.to_datetime(self.zarr_data.time)
            except Exception:
                raise Exception(
                    "Time values of data cannot be accessed. Zarr data must be chunked in the time domain. "
                )

            if self.years is not None:
                train_years = times[
                    (times >= self.years[0])
                    & (times < self.years[1])
                    & (times.hour % SUBSAMPLING_FACTOR == 0)
                ]
                self.zarr_data = self.zarr_data.sel(time=train_years)

            try:
                self.n_data_items = self.zarr_data.sizes["time"]
            except Exception:
                raise Exception(
                    "Zarr directory has no dimension `time`. Cannot access temporal dimension"
                )

            try:
                self.n_variables = self.zarr_data.sizes["feature"]
            except Exception:
                raise Exception(
                    "Zarr directory has no dimension `feature`. Cannot access feature dimension"
                )

            self.constant_masks = self._load_constant_mask_2d(self.mask_path, mask_list)
            self.n_masks = self.constant_masks.shape[0]

            self.norm_values["mean"] = np.load(f"{normalization_dir}/norm_mean.npy")
            self.norm_values["std"] = np.load(f"{normalization_dir}/norm_std.npy")

        if dsync_access:
            execute_in_waves(load_data)
        else:
            load_data()

        self._setup_domain_decomposition()

        self.transform = transform
        if target_transform is None:
            self.target_transform = transform
        else:
            self.target_transform = target_transform

        try:
            _ = self.__getitem__(0)
        except Exception as err:
            raise RuntimeError(
                "Dataset was instantiated, but data items cannot be loaded. Data "
                "seems to be empty, or does not contain `fields`."
            ) from err

    def _setup_domain_decomposition(self) -> None:
        """Compute the rank local shards of variables, masks and longitude, and the padding of odd ranks."""
        if self.dtp_size > 1:
            row, col = self.dtp_rank % 2, self.dtp_rank // 2
            # rank 0: [0,0], rank 1 = [1,0], rank 2 = [0,1], rank 3 = [1,1]
            self.in_var, self.in_masks, self.input_pad_oddrank = self._channel_split(
                row
            )
            # The extra variable of rank 0 is padded once per output timestep
            self.output_pad_oddrank = (self.n_variables % 2) * self.out_timesteps

            # split into 2 "longitude" pieces for 4-way parallel and 4 for 8-way
            self.in_out_xlon = (
                col * self.xlon // (self.dtp_size // 2),
                (col + 1) * self.xlon // (self.dtp_size // 2),
            )

        else:
            # Single-rank (no domain parallelism): all variables.
            self.in_var = (0, self.n_variables)
            self.in_masks = (0, self.n_masks)
            self.in_out_xlon = (0, self.xlon)
            self.input_pad_oddrank = 0
            self.output_pad_oddrank = 0
            if self.channel_layout_shards == 2:
                self._input_index = self._layout_index(self.in_timesteps, True)
                self._target_index = self._layout_index(
                    self.out_timesteps * self.rollout, False
                )

    def _channel_split(self, row: int) -> tuple[tuple[int, int], tuple[int, int], int]:
        """Return the variables and masks of one channel half, and the input padding of the second half.

        Parameters
        ----------
        row : int
            The channel half, 0 or 1.

        Returns
        -------
        in_var : tuple[int, int]
            Range of variables of the half.
        in_masks : tuple[int, int]
            Range of constant masks of the half.
        input_pad : int
            Channels of zero padding appended to the inputs of the second half.
        """
        half = self.n_variables - self.n_variables // 2
        in_var = (0, half) if row == 0 else (half, self.n_variables)

        # With an odd number of variables, rank 0 holds one more per input
        # timestep. The masks counteract this imbalance as far as they can.
        input_inbalance = (self.n_variables % 2) * self.in_timesteps
        remaining_masks = self.n_masks - input_inbalance
        if remaining_masks >= 0:
            # Distribute the remaining masks evenly across the channel halves
            split = remaining_masks - remaining_masks // 2
            in_masks = (0, split) if row == 0 else (split, self.n_masks)
            input_pad = remaining_masks % 2
        else:
            # Fewer masks than the imbalance: pad the second half
            in_masks = (0, 0) if row == 0 else (0, self.n_masks)
            input_pad = input_inbalance - self.n_masks
        return in_var, in_masks, input_pad

    def _layout_index(self, steps: int, with_masks: bool) -> torch.Tensor:
        """Return, for each channel of the two-rank layout, its index in the natural layout.

        The natural layout stacks all variables of each timestep, then the
        masks if `with_masks`, then one zero channel that every padding
        channel points to.

        Parameters
        ----------
        steps : int
            Number of timesteps.
        with_masks : bool
            Whether the layout is an input, with masks and input padding, or a
            target, with output padding.

        Returns
        -------
        torch.Tensor
            Indices into the natural layout, one per channel of the layout of
            ranks 0 and 1 concatenated.
        """
        n_vars = self.n_variables
        zero = steps * n_vars + (self.n_masks if with_masks else 0)
        index: list[int] = []
        for row in (0, 1):
            in_var, in_masks, input_pad = self._channel_split(row)
            for t in range(steps):
                index += range(t * n_vars + in_var[0], t * n_vars + in_var[1])
            if with_masks:
                index += range(
                    steps * n_vars + in_masks[0], steps * n_vars + in_masks[1]
                )
                pad = input_pad
            else:
                pad = (n_vars % 2) * self.out_timesteps
            if row == 1:
                index += [zero] * pad
        return torch.tensor(index)

    def _shard_layout(self, sample: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """Permute a natural layout sample into the two-rank layout.

        Parameters
        ----------
        sample : torch.Tensor
            Sample in the natural layout of :meth:`_layout_index`, without the
            zero channel, of shape ``(..., channels, xlat, xlon)``.
        index : torch.Tensor
            Indices from :meth:`_layout_index`.

        Returns
        -------
        torch.Tensor
            The sample in the layout of ranks 0 and 1 concatenated.
        """
        zero = sample.new_zeros(*sample.shape[:-3], 1, *sample.shape[-2:])
        return torch.cat([sample, zero], dim=-3).index_select(
            -3, index.to(sample.device)
        )

    def to_natural_order(self, sample: torch.Tensor) -> torch.Tensor:
        """Reorder a target or model output into the variable order of the data.

        With two layout shards, the padding is dropped and the channels become
        all variables of the first timestep, then of the second, and so on.
        With one, `sample` is returned unchanged.

        Parameters
        ----------
        sample : torch.Tensor
            Target or output, of shape ``(..., channels, xlat, xlon)``, with
            any number of timesteps.

        Returns
        -------
        torch.Tensor
            The reordered sample, with ``n_variables`` channels per timestep.
        """
        if self.channel_layout_shards == 1:
            return sample
        pad = (self.n_variables % 2) * self.out_timesteps
        steps = (sample.shape[-3] - pad) // self.n_variables
        # The padding points past the variables, so it sorts last
        index = torch.argsort(self._layout_index(steps, False))
        return sample.index_select(
            -3, index[: steps * self.n_variables].to(sample.device)
        )

    def __len__(self) -> int:
        """Return the number of samples that have a complete input and target.

        Returns
        -------
        int
            The number of samples.
        """
        return int(
            self.n_data_items
            - (self.in_timesteps + self.rollout * self.out_timesteps - 1)
            * (self.dt // SUBSAMPLING_FACTOR)
        )

    def _get_sample_list(self, idx: int, steps: int) -> list[torch.Tensor]:
        """Load and normalize consecutive timesteps of this rank's shard.

        Parameters
        ----------
        idx : int
            Index of the first timestep.
        steps : int
            Number of timesteps to load, `dt` hours apart.

        Returns
        -------
        list[torch.Tensor]
            One tensor of shape ``(channel shard, xlat, longitude shard)`` per
            timestep.
        """
        sample_list: list[torch.Tensor] = []
        for i in range(steps):
            sample = self.zarr_data.isel(
                time=(idx + i * (self.dt // SUBSAMPLING_FACTOR)),
                feature=range(self.in_var[0], self.in_var[1]),
                latitude=range(0, self.xlat),
                longitude=range(self.in_out_xlon[0], self.in_out_xlon[1]),
            )["fields"].values

            sample = (
                sample
                - self.norm_values["mean"][self.in_var[0] : self.in_var[1]].reshape(
                    -1, 1, 1
                )
            ) / self.norm_values["std"][self.in_var[0] : self.in_var[1]].reshape(
                -1, 1, 1
            )

            sample_list.append(torch.tensor(sample, dtype=self.dtype))

        return sample_list

    def _padsample(self, sample: torch.Tensor, inbalance: int) -> torch.Tensor:
        """Zero-pad the channels on ranks that hold the second channel half.

        Parameters
        ----------
        sample : torch.Tensor
            Sample with channels in the third-to-last dimension, of shape
            ``(..., channels, xlat, longitude shard)``.
        inbalance : int
            Number of zero channels to append.

        Returns
        -------
        torch.Tensor
            The padded sample on odd ranks of a distributed dataset, otherwise
            `sample` unchanged.
        """
        if self.dtp_size > 1:
            # Odd ranks hold the second half of the channels
            if (inbalance != 0) and (self.dtp_rank % 2 == 1):
                # Pads the channel dimension (third from last) at the end
                sample = torch.nn.functional.pad(sample, (0, 0, 0, 0, 0, inbalance))
        return sample

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one normalized ``(input, target)`` pair.

        Parameters
        ----------
        idx : int
            Global index of the first input timestep.

        Returns
        -------
        input : torch.Tensor
            Shape ``(channel shard * n_in_timesteps + masks, xlat, longitude shard)``.
        target : torch.Tensor
            Shape ``(channel shard * n_out_timesteps * rollout, xlat, longitude shard)``.
        """
        input_list = self._get_sample_list(idx, steps=self.in_timesteps)
        input_list.append(self._get_constant_masks().to(self.dtype))
        input = torch.cat(input_list, dim=0)

        # Output data
        target_idx = idx + self.in_timesteps * (self.dt // SUBSAMPLING_FACTOR)

        target_list = self._get_sample_list(
            target_idx, steps=self.out_timesteps * self.rollout
        )
        target = torch.cat(target_list, dim=0)
        if self.channel_layout_shards == 2:
            input = self._shard_layout(input, self._input_index)
            target = self._shard_layout(target, self._target_index)
        else:
            input = self._padsample(input, self.input_pad_oddrank)
            target = self._padsample(target, self.output_pad_oddrank)

        if self.transform is not None:
            input = self.transform(input)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return input, target

    def _get_constant_masks(self) -> torch.Tensor:
        """Return the rank local shard of the constant masks.

        Returns
        -------
        torch.Tensor
            Shape ``(masks of this rank, xlat, longitude shard)``.
        """
        return torch.tensor(
            self.constant_masks[
                self.in_masks[0] : self.in_masks[1],
                : self.xlat,
                self.in_out_xlon[0] : self.in_out_xlon[1],
            ]
        )

    def get_feature_weights(self, channel_rank: int, sst_idx: int = 4) -> torch.Tensor:
        """Return per-feature loss weights that mask SST over land.

        With two layout shards, the weights of both channel halves are
        concatenated, as for the target.

        Parameters
        ----------
        channel_rank : int
            Rank in the ``JChannel`` process group. SST is masked only on
            rank 0, which holds the first channel half.
        sst_idx : int, default: 4
            Index of SST among the variables.

        Returns
        -------
        torch.Tensor
            Weights of shape ``(channel shard * n_out_timesteps, xlat, longitude
            shard)``, 1 everywhere except 0 for SST over land.
        """
        if self.channel_layout_shards == 2:
            in_vars = [self._channel_split(row)[0] for row in (0, 1)]
        else:
            in_vars = [self.in_var]

        weights = []
        for row, in_var in enumerate(in_vars):
            n_vars = in_var[1] - in_var[0]
            feature_weights = torch.ones(
                n_vars * self.out_timesteps,
                self.xlat,
                self.in_out_xlon[1] - self.in_out_xlon[0],
            )
            if channel_rank == 0 and row == 0:
                sea = 1 - self._get_land_sea_mask(folder_path=self.mask_path)
                for i in range(self.out_timesteps):
                    feature_weights[i * n_vars + sst_idx] = sea
            weights.append(feature_weights)

        return torch.cat(weights)

    def _get_land_sea_mask(
        self, folder_path: str, sst_mask_name: str = "sst_mask.npy"
    ) -> torch.Tensor:
        """Return the land-sea mask of this rank, 1 over land.

        Parameters
        ----------
        folder_path : str
            Directory containing the mask file.
        sst_mask_name : str, default: "sst_mask.npy"
            Name of the mask file.

        Returns
        -------
        torch.Tensor
            Float32 mask of shape ``(xlat, longitude shard)``.
        """
        return torch.tensor(
            np.load(os.path.join(folder_path, sst_mask_name))[
                : self.xlat, self.in_out_xlon[0] : self.in_out_xlon[1]
            ]
        ).to(torch.float32)

    def _load_constant_mask_2d(
        self, folder_path: str, mask_list: List[str]
    ) -> np.ndarray:
        """Load the constant masks that are appended to the input.

        Parameters
        ----------
        folder_path : str
            Directory containing the mask files.
        mask_list : List[str]
            File names of the masks.

        Returns
        -------
        np.ndarray
            Masks stacked to shape ``(n_masks, n_lat, n_lon)``.
        """
        # Load data from numpy files

        data = []
        for mask in mask_list:
            data.append(np.load(os.path.join(folder_path, mask)))

        masks = np.stack(data, axis=0)
        return masks

    def input_from_list(self, sample_list: list[torch.Tensor]) -> torch.Tensor:
        """Build a model input from a list of timesteps.

        The last `in_timesteps` entries are concatenated along the channel
        dimension, followed by the constant masks, and padded or, with two
        layout shards, permuted as in :meth:`__getitem__`.

        Parameters
        ----------
        sample_list : list[torch.Tensor]
            Batched timesteps, each ``(batch, channel shard, xlat, longitude shard)``.
            With two layout shards, each holds all variables in data order.

        Returns
        -------
        torch.Tensor
            The model input.
        """
        input_samples = sample_list[-self.in_timesteps :]
        batch_dim = input_samples[0].shape[0]
        cmasks = self._get_constant_masks().unsqueeze(0).repeat(batch_dim, 1, 1, 1)
        input_samples.append(cmasks.to(self.dtype))
        input = torch.cat(input_samples, dim=-3)
        if self.channel_layout_shards == 2:
            return self._shard_layout(input, self._input_index)
        return self._padsample(input, self.input_pad_oddrank)

    def list_from_output(
        self, output: torch.Tensor, feature_weights: torch.Tensor, fill: float
    ) -> list[torch.Tensor]:
        """Split the model output into timesteps and mask fixed values.

        Parameters
        ----------
        output : torch.Tensor
            Model output of shape ``(batch, channel shard * out_timesteps, xlat, longitude shard)``.
        feature_weights : torch.Tensor
            Loss weights, see :meth:`get_feature_weights`. Output where they
            are 0 is replaced by ``fill``.
        fill : float
            Value for the masked output.

        Returns
        -------
        list[torch.Tensor]
            One tensor per output timestep, moved to the CPU so that long
            rollouts do not fill up GPU memory. With two layout shards, each
            holds all variables in data order, see :meth:`to_natural_order`.
        """
        # Output shape: LSN, LBS, C, lat, lon

        target_list = []
        n_vars = self.in_var[1] - self.in_var[0]
        output = torch.where(feature_weights == 0, fill, output)
        output = self.to_natural_order(output)
        for i in range(self.out_timesteps):
            target_list.append(
                output[:, n_vars * i : n_vars * (i + 1), :, :].contiguous().cpu()
            )

        return target_list


class ERA5Dummy(ERA5Distributed):
    """Dataset of random or constant ``(input, target)`` pairs of a given shape.

    Inputs and targets stack one or more timesteps along the channel dimension.
    If the ``DTP`` group has more than one rank, each rank generates only its
    shard: one of two channel halves and a slice of the longitudes.

    Parameters
    ----------
    pg_rank : int
        Rank in the ``DTP`` process group.
    pg_size : int
        Size of the ``DTP`` process group.
    global_shape : Tuple[int, int, int]
        Global ``(channel, latitude, longitude)`` shape of one timestep.
    fill_value : float, optional
        Value to fill inputs and targets with. If None or 0, they are random.
    time_range : Tuple[str, str], optional
        Start and end of the time range, formatted ``%Y-%m-%d``. Defaults to
        the year 2000.
    dt : int, default: 6
        Time between timesteps, in hours.
    n_in_timesteps : int, default: 1
        Number of input timesteps.
    n_out_timesteps : int, default: 1
        Number of output timesteps.
    dtype : torch.dtype, default: torch.float32
        Data type of inputs and targets.
    transform : Callable, optional
        Transformation applied to the input.
    target_transform : Callable, optional
        Transformation applied to the target. Defaults to ``transform``.
    rollout : int, default: 1
        Number of rollout steps. The target holds ``n_out_timesteps * rollout``
        timesteps.

    Attributes
    ----------
    in_timesteps : int
        Number of input timesteps, `n_in_timesteps`.
    out_timesteps : int
        Number of output timesteps, `n_out_timesteps`.
    dtp_size : int
        Size of the ``DTP`` process group, `pg_size`.
    dtp_rank : int
        Rank in the ``DTP`` process group, `pg_rank`.
    channel_layout_shards : int
        Always 1: the dummy dataset emits only the layout of its own rank.
    years : Tuple[str, str] or None
        Time range, `time_range`. If None, the year 2000 is used.
    n_variables, xlat, xlon : int
        Global channel and grid sizes, with the grid rounded down to an even
        number.
    n_data_items : int
        Number of hourly timesteps in the time range.
    mask_path : str
        Empty, since the dummy dataset has no constant masks.
    constant_masks : np.ndarray
        Empty array of shape ``(0, xlat, xlon)``.
    n_masks : int
        Number of constant masks, always 0.
    in_out_xlat : List[int]
        Range of latitudes generated by this rank, always the whole grid.
    in_var : Tuple[int, int]
        Range of variables generated by this rank.
    in_masks : Tuple[int, int]
        Range of constant masks used by this rank, always empty.
    in_out_xlon : Tuple[int, int]
        Range of longitudes generated by this rank.
    input_pad_oddrank, output_pad_oddrank : int
        Channels of zero padding appended to inputs and targets on odd ranks.
    """

    def __init__(
        self,
        pg_rank: int,
        pg_size: int,
        global_shape: Tuple[int, int, int],
        fill_value: float | None = None,
        time_range: Tuple[str, str] | None = None,
        dt: int = 6,
        n_in_timesteps: int = 1,
        n_out_timesteps: int = 1,
        dtype: torch.dtype = torch.float32,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        rollout: int = 1,
    ):
        self.dt = dt
        self.in_timesteps = n_in_timesteps
        self.out_timesteps = n_out_timesteps
        self.rollout = rollout

        self.dtype = dtype
        self.dtp_size = pg_size
        self.dtp_rank = pg_rank
        self.channel_layout_shards = 1
        self.years = time_range

        self.fill_value = fill_value
        # Filter desired time points based on parameters and return file statistics.
        if self.years is not None:
            max_date = datetime.strptime(self.years[1], "%Y-%m-%d")
            min_date = datetime.strptime(self.years[0], "%Y-%m-%d")
        else:
            max_date = datetime.strptime("2000-12-31", "%Y-%m-%d")
            min_date = datetime.strptime("2000-01-01", "%Y-%m-%d")
        print(f"Dummy Dataset max_date {max_date}, min_date {min_date} ")

        self.n_variables, self.xlat, self.xlon = global_shape
        self.n_data_items = int((max_date - min_date).days * 24)
        print(f"Dummy Dataset n_data_items {self.n_data_items} ")

        if self.xlat % 2 == 1:
            self.xlat -= 1
        if self.xlon % 2 == 1:
            self.xlon -= 1

        # The dummy dataset has no constant masks, so the variable imbalance is fully padded on odd ranks
        self.mask_path = ""
        self.constant_masks = np.zeros((0, self.xlat, self.xlon))
        self.n_masks = 0

        self.in_out_xlat = [0, self.xlat]
        self._setup_domain_decomposition()

        self.transform = transform
        if target_transform is None:
            self.target_transform = transform
        else:
            self.target_transform = target_transform

    def _get_sample_list(self, idx: int, steps: int) -> list[torch.Tensor]:
        """Generate the samples of ``steps`` consecutive timesteps.

        Parameters
        ----------
        idx : int
            Index of the first timestep. Samples are generated, so every index
            returns equivalent data.
        steps : int
            Number of timesteps.

        Returns
        -------
        list[torch.Tensor]
            One tensor per timestep, of shape
            ``(channel shard, xlat, longitude shard)``, filled with
            ``fill_value`` or, if it is ``None`` or 0, with uniform random
            numbers.
        """
        shape = (
            self.in_var[1] - self.in_var[0],
            self.in_out_xlat[1] - self.in_out_xlat[0],
            self.in_out_xlon[1] - self.in_out_xlon[0],
        )
        sample_list = []
        for _ in range(steps):
            if self.fill_value:
                sample = torch.full(shape, self.fill_value, dtype=self.dtype)
            else:
                sample = torch.rand(shape, dtype=self.dtype)

            sample_list.append(sample)

        return sample_list


@dc.dataclass
class Event:
    """An extreme weather event from EWB, with its time window and bounding box.

    Attributes
    ----------
    id : str
        Event identifier.
    event_type : str
        Type of the event.
    title : str
        Event title.
    start_date, end_date : datetime
        Start and end of the event.
    lat_min, lat_max, lon_min, lon_max : float
        Latitude and longitude bounds of the event region.
    """

    id: str
    event_type: str
    title: str
    start_date: datetime
    end_date: datetime
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


class EWBEra5(ERA5Distributed):
    """ERA5 initial conditions for forecasting ExtremeWeatherBench (EWB) events.

    Each item is one event at one lead time, together with the input timesteps
    to start the forecast from. Data is read, normalized and sharded as in
    :class:`ERA5Distributed`.

    Parameters
    ----------
    event_list : Sequence[Event]
        Events to forecast.
    lead_times : Sequence[int]
        Lead times to forecast each event at, in hours.
    pg_rank : int
        Rank in the ``DTP`` process group.
    pg_size : int
        Size of the ``DTP`` process group.
    data_path : str
        Path to the zarr directory.
    constant_masks_path : str
        Directory containing the constant mask files.
    constant_masks : List[str]
        File names of the constant masks to use.
    normalization_dir : str
        Directory containing ``norm_mean.npy`` and ``norm_std.npy``.
    dt : int, default: 6
        Time between timesteps, in hours.
    n_in_timesteps : int, default: 1
        Number of input timesteps.
    n_out_timesteps : int, default: 1
        Number of output timesteps per model step.
    dtype : torch.dtype, default: torch.float32
        Data type of the inputs.
    dsync_access : bool, default: False
        Whether to open the data in waves, to spread out file system access.
        Recommended beyond 512 nodes.
    time_range : Tuple[str, str], optional
        Start (inclusive) and end (exclusive) of the samples to use, formatted
        ``%Y-%m-%d``.
    transform : Callable, optional
        Transformation applied to the input.
    target_transform : Callable, optional
        Transformation applied to the target. Defaults to `transform`.
    channel_layout_shards : {1, 2}, default: 1
        Number of channel ranks whose layout :meth:`input_from_list` builds.
        With 2, the items hold all variables in data order.

    Attributes
    ----------
    event_lead_list : list[tuple[Event, int]]
        Every combination of event and lead time, in item order.
    """

    def __init__(
        self,
        event_list: Sequence["Event"],
        lead_times: Sequence[int],
        pg_rank: int,
        pg_size: int,
        data_path: str,
        constant_masks_path: str,
        constant_masks: List[str],
        normalization_dir: str,
        dt: int = 6,
        n_in_timesteps: int = 1,
        n_out_timesteps: int = 1,
        dtype: torch.dtype = torch.float32,
        dsync_access: bool = False,
        time_range: Tuple[str, str] | None = None,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        channel_layout_shards: int = 1,
    ) -> None:
        # Setup event list
        self.event_lead_list: list[tuple[Event, int]] = [
            (event, lead_time) for event in event_list for lead_time in lead_times
        ]

        super().__init__(
            pg_rank,
            pg_size,
            data_path,
            constant_masks_path,
            constant_masks,
            normalization_dir,
            dt,
            n_in_timesteps,
            n_out_timesteps,
            dtype,
            dsync_access,
            time_range,
            transform,
            target_transform,
            channel_layout_shards=channel_layout_shards,
        )

    def __len__(self) -> int:
        """Return the number of events times the number of lead times.

        Returns
        -------
        int
            The number of items.
        """
        return len(self.event_lead_list)

    def _input_dates(self, start_date: datetime, lead_time: int) -> list[datetime]:
        """Return the input timestamps of one forecast, oldest first.

        The forecast is initialized at ``start_date - lead_time``. That is the
        last input, preceded by ``in_timesteps - 1`` earlier inputs spaced `dt`
        hours apart.

        Parameters
        ----------
        start_date : datetime
            Start of the event being forecast.
        lead_time : int
            Lead time in hours. May be negative, which initializes the forecast
            after the event has started.

        Returns
        -------
        list[datetime]
            The `in_timesteps` input timestamps, in ascending order.
        """
        first_date = start_date - timedelta(
            hours=(lead_time + self.dt * (self.in_timesteps - 1))
        )
        return [
            first_date + timedelta(hours=i * self.dt) for i in range(self.in_timesteps)
        ]

    def __getitem__(self, idx: int) -> tuple[Event, int, list[torch.Tensor]]:  # type:ignore[override]
        """Return one event, its lead time and the input timesteps to forecast from.

        Parameters
        ----------
        idx : int
            Index of the item.

        Returns
        -------
        event : Event
            The event to forecast.
        lead_time : int
            Lead time of the forecast, in hours.
        inputs : list[torch.Tensor]
            The normalized input timesteps of this rank's shard, oldest first,
            each of shape ``(1, channel shard, xlat, longitude shard)``.
        """
        event, lead_time = self.event_lead_list[idx]

        samples = []
        for date in self._input_dates(event.start_date, lead_time):
            sample = (
                self.zarr_data.sel(time=date)
                .isel(
                    feature=slice(self.in_var[0], self.in_var[1]),
                    latitude=slice(0, self.xlat),
                    longitude=slice(self.in_out_xlon[0], self.in_out_xlon[1]),
                )["fields"]
                .values
            )

            sample = (
                sample
                - self.norm_values["mean"][self.in_var[0] : self.in_var[1]].reshape(
                    -1, 1, 1
                )
            ) / self.norm_values["std"][self.in_var[0] : self.in_var[1]].reshape(
                -1, 1, 1
            )

            samples.append(torch.tensor(sample, dtype=self.dtype).unsqueeze(0))

        return event, lead_time, samples

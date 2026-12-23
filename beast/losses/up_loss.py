"""KL loss for Bayesian neural networks with uncertainty parallelism (UP).

With UP, the ensemble samples of a Bayesian model are spread over the ``SP``
process group.
"""

import math
from typing import Any, Optional, cast

import torch
import torch.distributed as dist
import torch_blue.vi as vi
from torch import Tensor
from torch_blue.vi.distributions import MeanFieldNormal

VARIANCE_FLOOR = 1e-10
"""Lower bound of the aggregated sample variance; the std is constant below it."""


class UPAllGaussLoss(vi.AnalyticalKullbackLeiblerLoss):
    """KL loss with Gaussian predictive, variational and prior distributions.

    The predictive mean and standard deviation are estimated from the samples of
    all ranks in `up_group`. The prior matching term is computed per parameter
    tensor by :class:`PriorMatching`.

    Parameters
    ----------
    model : vi.VIModule
        The variational inference model.
    dataset_size : int
        Size of the dataset.
    up_group : dist.ProcessGroup, optional
        Process group the ensemble samples are spread over, usually the ``SP``
        process group. Defaults to all ranks.
    feature_weights : Tensor, optional
        Weights applied to the model output and target, per variable or per
        grid point.
    heat : float, default: 1.0
        Heat / cold posterior parameter of the KL loss.
    track : bool, default: False
        Whether to track the loss components.
    use_fmod : bool, default: False
        Whether to apply `torch.fmod` to the predictive log probabilities before
        summing, which avoids float precision loss and does not affect
        gradients.

    Attributes
    ----------
    feature_weights : Tensor or None
        `feature_weights`, reshaped to ``(1, 1, variables, lat, lon)`` so that
        they broadcast over the samples and the batch. Per-variable weights
        have ``lat`` and ``lon`` of size 1.
    aggregate_statistics : Callable
        :meth:`MeanStdPriorMatchingAggregation.apply`, which computes the
        predictive mean and standard deviation over `up_group` and the prior
        matching term.
    """

    def __init__(
        self,
        model: vi.VIModule,
        dataset_size: int,
        up_group: Optional[dist.ProcessGroup] = None,
        feature_weights: Optional[Tensor] = None,
        heat: float = 1.0,
        track: bool = False,
        use_fmod: bool = False,
    ) -> None:
        super().__init__(
            model,
            MeanFieldNormal(),
            divergence_type=vi.NormalNormalDivergence(),
            dataset_size=dataset_size,
            heat=heat,
            track=track,
        )

        self.up_group = up_group if up_group is not None else dist.group.WORLD

        if feature_weights is None:
            self.feature_weights = None
        elif len(feature_weights.shape) == 1:
            self.feature_weights = feature_weights.reshape(
                (1, 1, -1, 1, 1)
            )  # (sample, batch, variables, lat, lon)
        else:
            self.feature_weights = feature_weights.reshape(
                (
                    1,
                    1,
                    feature_weights.shape[-3],
                    feature_weights.shape[-2],
                    feature_weights.shape[-1],
                )
            )  # (sample, batch, variables, lat, lon)
        self.aggregate_statistics = MeanStdPriorMatchingAggregation.apply

        self.use_fmod = use_fmod

        # Stored as a plain int: this loss always needs the dataset size
        self._dataset_size: int = dataset_size

    def data_fitting(
        self,
        mean: Tensor,
        std: Tensor,
        target: Tensor,
        dataset_size: Optional[int] = None,
    ) -> Tensor:
        """Compute the data fitting term.

        Parameters
        ----------
        mean : Tensor
            Mean of the predictive distribution.
        std : Tensor
            Standard deviation of the predictive distribution.
        target : Tensor
            Target values.
        dataset_size : int, optional
            Overrides the dataset size given at construction.

        Returns
        -------
        Tensor
            The negative log likelihood, scaled by the dataset size.
        """
        n_data = self._dataset_size if dataset_size is None else dataset_size
        log_prob = self.predictive_distribution.log_prob_from_parameters(
            target, (mean, std.log())
        ).mean(dim=0)

        if self.use_fmod:
            log_prob = torch.fmod(log_prob, 1.0)

        data_fit = -n_data * log_prob.sum()

        return cast(Tensor, data_fit)

    def _get_prior_matching_inputs(
        self,
    ) -> tuple[tuple[tuple[float, float], ...], list[Tensor], list[Tensor]]:
        """Collect the inputs of :class:`PriorMatching`, without copies.

        Walks the model like ``_get_flat_params`` of the base class, but returns
        the prior parameters as floats and the variational parameters
        themselves instead of flattened, concatenated copies.

        Returns
        -------
        priors : tuple of tuple of float
            Prior mean and log standard deviation of each parameter tensor.
        means : list of Tensor
            Variational means, in the order of `priors`.
        log_stds : list of Tensor
            Variational log standard deviations, in the order of `priors`.
        """
        priors, means, log_stds = [], [], []
        for module in self.model.modules():
            if getattr(module, "random_variables", None) is None:
                continue

            for var, prior in zip(module.random_variables, module.prior.values()):
                if prior is None:
                    continue

                prior_mean, prior_log_std = (
                    float(p) if p is not None else 0.0
                    for p in (getattr(prior, name) for name in prior.distribution_parameters)
                )
                mean, log_std = module.get_variational_parameters(var)
                priors.append((prior_mean, prior_log_std))
                means.append(mean)
                log_stds.append(log_std)
        return tuple(priors), means, log_stds

    def split_forward(
        self,
        model_output: Tensor,
        target: Tensor,
        dataset_size: Optional[int] = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute the data fitting and prior matching terms separately.

        The prior matching term is computed per parameter tensor by
        :class:`PriorMatching`, without flattened copies of the parameters.

        Parameters
        ----------
        model_output : Tensor
            Output of the Bayesian model, with a leading sample dimension.
        target : Tensor
            Ground truth targets.
        dataset_size : int, optional
            Overrides the dataset size given at construction.

        Returns
        -------
        data_fit : Tensor
            How well the model fits the data.
        prior_matching : Tensor
            How well the variational distribution matches the prior.
        """
        if self.feature_weights is not None:
            weighted_output = model_output * self.feature_weights
            weighted_target = target * self.feature_weights[0]
        else:
            weighted_output = model_output
            weighted_target = target

        mean, std, _, _, _ = self.aggregate_statistics(
            weighted_output,
            self.up_group,
            None,
            None,
            None,
            None,
            self.feature_weights,
        )
        priors, means, log_stds = self._get_prior_matching_inputs()
        prior_matching = PriorMatching.apply(priors, *means, *log_stds)

        data_fit = self.data_fitting(mean, std, weighted_target, dataset_size)

        if self._track and self.log is not None:
            # torch_blue annotates self.log as Dict[str, List[Tensor]] but appends
            # the result of .item() to it, i.e. a float. Mirroring the base class's
            # behaviour means mirroring its annotation mismatch.
            self.log["data_fitting"].append(data_fit.item())  # type: ignore[arg-type]
            self.log["prior_matching"].append(prior_matching.item())  # type: ignore[arg-type]

        return data_fit, prior_matching

    def forward(
        self,
        model_output: Tensor,
        target: Tensor,
        dataset_size: Optional[int] = None,
    ) -> Tensor:
        """Compute the total loss, ``data_fit + heat * prior_matching``.

        Parameters
        ----------
        model_output : Tensor
            Output of the Bayesian model, with a leading sample dimension.
        target : Tensor
            Ground truth targets.
        dataset_size : int, optional
            Overrides the dataset size given at construction.

        Returns
        -------
        Tensor
            The combined loss.
        """
        data_fit, prior_matching = self.split_forward(
            model_output, target, dataset_size
        )

        return data_fit + cast(float, self.heat) * prior_matching


class MeanStdPriorMatchingAggregation(torch.autograd.Function):
    """Autograd function that aggregates sample statistics over the ``SP`` process group.

    The prior matching loss is computed while the second all-reduce is in flight.
    """

    @staticmethod
    def forward(
        samples: Tensor,
        up_process_group: dist.ProcessGroup,
        prior_means: Optional[Tensor] = None,
        prior_log_stds: Optional[Tensor] = None,
        variational_means: Optional[Tensor] = None,
        variational_log_stds: Optional[Tensor] = None,
        feature_weights: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Compute the sample mean and standard deviation and the prior matching loss.

        Parameters
        ----------
        samples : Tensor
            Local samples, along dimension 0.
        up_process_group : dist.ProcessGroup
            Process group the samples are spread over, usually the ``SP``
            process group.
        prior_means : Tensor, optional
            Means of the prior distributions, flattened.
        prior_log_stds : Tensor, optional
            Log standard deviations of the prior distributions, flattened.
        variational_means : Tensor, optional
            Means of the variational distributions, flattened. If None, the
            prior matching term is skipped; :class:`UPAllGaussLoss` computes it
            with :class:`PriorMatching` instead, without flattened copies.
        variational_log_stds : Tensor, optional
            Log standard deviations of the variational distributions, flattened.
        feature_weights : Tensor, optional
            Weights applied to the samples before aggregation.

        Returns
        -------
        mean : Tensor
            Mean over the samples of all ranks in `up_process_group`.
        std : Tensor
            Standard deviation over the samples of all ranks in
            `up_process_group`.
        prior_matching : Tensor or None
            The prior matching loss, None if it is skipped.
        variance_ratio : Tensor or None
            Ratio of variational to prior variance, kept for the backward pass.
        mse_part_half : Tensor or None
            Deviation of the variational from the prior means, scaled by the
            prior variance. Kept for the backward pass.

        Raises
        ------
        ValueError
            If fewer than 2 samples are available in total across the UP group.
        """
        up_size = up_process_group.size()
        total_samples = samples.shape[0] * up_size
        if total_samples < 2:
            raise ValueError(
                f"MeanStdPriorMatchingAggregation needs at least 2 samples in total to estimate the variance, got {total_samples}."
            )

        # Pass 1: exact global mean. One field, blocking -- we need the result
        # before we can form deviations.
        s1 = samples.sum(dim=0)
        dist.all_reduce(s1, op=dist.ReduceOp.SUM, group=up_process_group)
        mean = s1 / total_samples

        # Pass 2: sum of squared deviations about the shared mean. Because the
        # deviations are centred, there is no cancellation between two large
        # nearly-equal quantities the way there is in E[x^2] - E[x]^2.
        dev = samples - mean
        m2 = (dev * dev).sum(dim=0)
        handle = dist.all_reduce(
            m2,
            op=dist.ReduceOp.SUM,
            group=up_process_group,
            async_op=True,
        )

        if variational_means is not None:
            prior_matching, variance_ratio, mse_part_half = gaussian_prior_matching(
                prior_means, prior_log_stds, variational_means, variational_log_stds
            )
        else:
            prior_matching = variance_ratio = mse_part_half = None

        handle.wait()
        var = m2 / (total_samples - 1)
        std = torch.sqrt(var.clamp_min(VARIANCE_FLOOR))

        if feature_weights is not None:
            replace_val = feature_weights == 0.0
            if feature_weights.shape[-1] == 1:
                replace_val = replace_val.reshape(1, -1, 1, 1)
            else:
                replace_val = replace_val.reshape(
                    1,
                    feature_weights.shape[-3],
                    feature_weights.shape[-2],
                    feature_weights.shape[-1],
                )
            replace_val = replace_val.expand(
                std.shape[0], -1, std.shape[2], std.shape[3]
            )
            std = torch.where(replace_val, 1.0, std)

        return mean, std, prior_matching, variance_ratio, mse_part_half

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], outputs: tuple[Any, ...]
    ) -> None:
        """Save the tensors needed by the backward pass.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        inputs : tuple[Any, ...]
            Arguments of :meth:`forward`.
        outputs : tuple[Any, ...]
            Outputs of :meth:`forward`.
        """
        (
            samples,
            up_process_group,
            prior_means,
            prior_log_stds,
            variational_means,
            variational_log_stds,
            feature_weights,
        ) = inputs
        mean, std, prior_matching, variance_ratio, mse_part_half = outputs

        if variance_ratio is not None:
            ctx.mark_non_differentiable(variance_ratio, mse_part_half)
        ctx.up_process_group = up_process_group
        ctx.save_for_backward(samples, mean, std, variance_ratio, mse_part_half)

    @staticmethod
    def backward(
        ctx: Any,
        grad_mean: Tensor,
        grad_std: Tensor,
        grad_pm: Tensor,
        grad_vr: None,
        grad_mse_half: None,
    ) -> tuple[Tensor, None, None, None, Tensor, Tensor, None]:
        """Compute the gradients with respect to the samples and variational parameters.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        grad_mean : Tensor
            Gradient with respect to the mean.
        grad_std : Tensor
            Gradient with respect to the standard deviation.
        grad_pm : Tensor
            Gradient with respect to the prior matching loss.
        grad_vr : None
            Gradient with respect to the variance ratio. Ignored, since the
            variance ratio is not differentiable.
        grad_mse_half : None
            Gradient with respect to `mse_part_half`. Ignored, since
            `mse_part_half` is not differentiable.

        Returns
        -------
        Tensor
            Gradient with respect to the input samples.
        None
            No gradient for the up_process_group.
        None
            No gradient for the prior_means.
        None
            No gradient for the prior_log_stds.
        Tensor
            Gradient with respect to the variational_means.
        Tensor
            Gradient with respect to the variational_log_stds.
        None
            No gradient for the feature_weights.
        """
        up_process_group = ctx.up_process_group
        samples, mean, std, variance_ratio, mse_part_half = ctx.saved_tensors

        n_loc = samples.shape[0]
        n_glob = n_loc * up_process_group.size()

        mean = mean.unsqueeze(dim=0)
        std = std.unsqueeze(dim=0)
        grad_mean = grad_mean.unsqueeze(dim=0)
        grad_std = grad_std.unsqueeze(dim=0)
        # Where the forward clamped the variance, the std is constant, so no
        # gradient reaches the samples through it.
        std_floor = torch.sqrt(
            torch.tensor(VARIANCE_FLOOR, dtype=std.dtype, device=std.device)
        )
        grad_std = torch.where(std > std_floor, grad_std, 0.0)

        grad_samples = (grad_mean / n_glob) + (grad_std / (n_glob - 1)) * (
            samples - mean
        ) / std

        if variance_ratio is None:
            grad_var_means = grad_var_log_stds = None
        else:
            grad_pm = grad_pm.expand_as(variance_ratio)
            grad_var_means = grad_pm * mse_part_half
            grad_var_log_stds = grad_pm * (variance_ratio - 1)

        return (
            grad_samples * up_process_group.size(),
            None,
            None,
            None,
            grad_var_means,
            grad_var_log_stds,
            None,
        )


@torch.compile
def gaussian_prior_matching(
    prior_means: Tensor,
    prior_log_stds: Tensor,
    variational_means: Tensor,
    variational_log_stds: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute the KL divergence of the variational from the prior Gaussians.

    Parameters
    ----------
    prior_means : Tensor
        Means of the prior distribution.
    prior_log_stds : Tensor
        Log standard deviations of the prior distribution.
    variational_means : Tensor
        Means of the variational distribution.
    variational_log_stds : Tensor
        Log standard deviations of the variational distribution.

    Returns
    -------
    prior_matching : Tensor
        The KL divergence, summed over all parameters.
    variance_ratio : Tensor
        Ratio of variational to prior variance, clamped to ``[1e-6, 1e6]``.
    mse_part_half : Tensor
        Deviation of the variational from the prior means, scaled by the prior
        variance.
    """
    variational_variance = torch.exp(2 * variational_log_stds)
    prior_variance = torch.exp(
        torch.tensor(2, device=variational_means.device) * prior_log_stds
    )
    variance_ratio = variational_variance / prior_variance
    variance_ratio = torch.clamp(variance_ratio, min=1e-6, max=1e6)

    mse_part_half = (variational_means - prior_means) / prior_variance
    mse_part = (variational_means - prior_means) * mse_part_half

    raw_kl = (mse_part + variance_ratio - variance_ratio.log() - 1) / 2

    prior_matching = raw_kl.sum()

    return prior_matching, variance_ratio, mse_part_half


class PriorMatching(torch.autograd.Function):
    """Prior matching term of Gaussian variational and prior distributions.

    Computes the same KL divergence as :func:`gaussian_prior_matching`, one
    parameter tensor at a time instead of over flattened copies of all
    parameters. The backward pass recomputes the elementwise gradient from the
    parameters, so only references to them are kept in between. The extra
    memory is a few times the largest parameter tensor instead of several times
    all parameters.
    """

    @staticmethod
    def forward(
        ctx: Any, priors: tuple[tuple[float, float], ...], *params: Tensor
    ) -> Tensor:
        """Compute the KL divergence of the variational from the prior Gaussians.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        priors : tuple of tuple of float
            Prior mean and log standard deviation of each parameter tensor.
        *params : Tensor
            The variational means of all parameter tensors, followed by their
            variational log standard deviations, both in the order of `priors`.

        Returns
        -------
        Tensor
            The KL divergence, summed over all parameters.
        """
        n_tensors = len(priors)
        ctx.priors = priors
        ctx.save_for_backward(*params)

        prior_matching = params[0].new_zeros(()) if params else torch.zeros(())
        for (prior_mean, prior_log_std), mean, log_std in zip(
            priors, params[:n_tensors], params[n_tensors:]
        ):
            prior_matching = prior_matching + _gaussian_kl_sum(
                mean.reshape(-1), log_std.reshape(-1), prior_mean, prior_log_std
            )
        return prior_matching

    @staticmethod
    def backward(ctx: Any, grad_pm: Tensor) -> tuple[Optional[Tensor], ...]:
        """Compute the gradients with respect to the variational parameters.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        grad_pm : Tensor
            Gradient with respect to the prior matching loss.

        Returns
        -------
        tuple of Tensor or None
            None for `priors`, then the gradients with respect to the
            variational means and log standard deviations.
        """
        params = ctx.saved_tensors
        n_tensors = len(ctx.priors)
        grad_means, grad_log_stds = [], []
        for (prior_mean, prior_log_std), mean, log_std in zip(
            ctx.priors, params[:n_tensors], params[n_tensors:]
        ):
            grad_mean, grad_log_std = _gaussian_kl_grads(
                mean.reshape(-1), log_std.reshape(-1), prior_mean, prior_log_std, grad_pm
            )
            grad_means.append(grad_mean.view_as(mean))
            grad_log_stds.append(grad_log_std.view_as(log_std))
        return (None, *grad_means, *grad_log_stds)


@torch.compile(dynamic=True)
def _gaussian_kl_sum(
    mean: Tensor, log_std: Tensor, prior_mean: float, prior_log_std: float
) -> Tensor:
    """Sum the KL divergence of one parameter tensor, as :func:`gaussian_prior_matching`.

    Parameters
    ----------
    mean : Tensor
        Variational means, flattened.
    log_std : Tensor
        Variational log standard deviations, flattened.
    prior_mean : float
        Prior mean.
    prior_log_std : float
        Prior log standard deviation.

    Returns
    -------
    Tensor
        The KL divergence, summed over the tensor.
    """
    prior_variance = math.exp(2 * prior_log_std)
    variance_ratio = torch.exp(2 * log_std) / prior_variance
    variance_ratio = torch.clamp(variance_ratio, min=1e-6, max=1e6)

    mse_part_half = (mean - prior_mean) / prior_variance
    mse_part = (mean - prior_mean) * mse_part_half

    return ((mse_part + variance_ratio - variance_ratio.log() - 1) / 2).sum()


@torch.compile(dynamic=True)
def _gaussian_kl_grads(
    mean: Tensor,
    log_std: Tensor,
    prior_mean: float,
    prior_log_std: float,
    grad_pm: Tensor,
) -> tuple[Tensor, Tensor]:
    """Gradient of :func:`_gaussian_kl_sum`, as in :class:`MeanStdPriorMatchingAggregation`.

    Parameters
    ----------
    mean : Tensor
        Variational means, flattened.
    log_std : Tensor
        Variational log standard deviations, flattened.
    prior_mean : float
        Prior mean.
    prior_log_std : float
        Prior log standard deviation.
    grad_pm : Tensor
        Gradient with respect to the prior matching loss.

    Returns
    -------
    grad_mean : Tensor
        Gradient with respect to `mean`.
    grad_log_std : Tensor
        Gradient with respect to `log_std`, from the clamped variance ratio.
    """
    prior_variance = math.exp(2 * prior_log_std)
    variance_ratio = torch.exp(2 * log_std) / prior_variance
    variance_ratio = torch.clamp(variance_ratio, min=1e-6, max=1e6)

    mse_part_half = (mean - prior_mean) / prior_variance
    return grad_pm * mse_part_half, grad_pm * (variance_ratio - 1)

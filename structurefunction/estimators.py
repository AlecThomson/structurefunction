"""Turn accumulated sums into structure functions and resampled covariances."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from structurefunction.kernels.common import Kind, Stat
from structurefunction.types import CrossRegionWeight, ErrorMethod

if TYPE_CHECKING:
    from structurefunction.types import FloatArray, IntArray


class Moment(IntEnum):
    """Per-region source sums for the intrinsic variance (last axis)."""

    WEIGHT = 0
    """Sum of source weights."""
    VALUE = 1
    """Weighted sum of values, relative to the full-sample weighted mean."""
    SQUARE = 2
    """Weighted sum of squared values, relative to the same mean."""
    ERROR_VAR = 3
    """Weighted sum of error variances."""


@dataclass(frozen=True, slots=True)
class Estimate:
    """Per-bin estimates from accumulated sums (internal units)."""

    sf: FloatArray
    """Noise-debiased structure function."""
    noise_bias: FloatArray
    """Weighted mean noise bias that was subtracted."""
    separation: FloatArray
    """Weighted mean separation of contributing pairs/triplets."""
    count: FloatArray
    """Number of contributing pairs/triplets (fractional with soft binning)."""
    weight: FloatArray
    """Sum of stencil weights."""
    variance: float
    """Weighted intrinsic variance of the sources, ``Var(f) - <sigma^2>``."""
    cov: FloatArray | None
    """Covariance of ``sf`` between bins, or ``None``."""
    samples: FloatArray | None
    """Resampled ``sf`` (jackknife or bootstrap), shape ``(n_sample, n_bin)``."""
    acf: FloatArray | None
    """Autocorrelation ``1 - sf / (2 variance)`` (2-point only, else ``None``)."""
    acf_cov: FloatArray | None
    """Covariance of ``acf`` between bins, or ``None``."""


def region_moments(
    values: FloatArray,
    error_var: FloatArray,
    weights: FloatArray,
    labels: IntArray,
    n_regions: int,
) -> FloatArray:
    """Source sums per region, shape ``(region, Moment)``."""
    # Centring first keeps SQUARE/WEIGHT - (VALUE/WEIGHT)^2 free of cancellation.
    centred = values - np.sum(weights * values) / np.sum(weights)
    sums = [weights, weights * centred, weights * centred**2, weights * error_var]
    return np.column_stack([np.bincount(labels, s, n_regions) for s in sums])


def _variance(moments: FloatArray) -> FloatArray:
    """Intrinsic variance from sums of shape ``(..., Moment)``."""
    w = moments[..., Moment.WEIGHT]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = moments[..., Moment.VALUE] / w
        return (
            moments[..., Moment.SQUARE] / w
            - mean**2
            - moments[..., Moment.ERROR_VAR] / w
        )


def _acf(sf: FloatArray, variance: FloatArray) -> FloatArray:
    """``1 - sf / (2 variance)``, NaN where the variance is not positive."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(variance > 0, 1.0 - sf / (2.0 * variance), np.nan)


def _sf_from_totals(tot: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``(sf, bias)`` from totals of shape ``(..., n_bin, n_stat)``."""
    w = tot[..., Stat.WEIGHT]
    with np.errstate(invalid="ignore", divide="ignore"):
        bias = np.where(w > 0, tot[..., Stat.ERROR_BIAS] / w, np.nan)
        sf = np.where(w > 0, tot[..., Stat.SQUARED_DIFF] / w, np.nan) - bias
    return sf, bias


def estimate(
    acc: FloatArray,
    moments: FloatArray,
    n_point: int,
    error_method: ErrorMethod,
    cross_region_weight: CrossRegionWeight,
    n_boot: int,
    rng: np.random.Generator,
) -> Estimate:
    """Structure function, bias, separations, autocorrelation and covariances.

    The variance normalising the autocorrelation is resampled with the same
    regions as the structure function, so ``acf_cov`` includes its scatter.

    Args:
        acc: Accumulator ``(kind, bin, region, stat)`` summed over threads.
        moments: Source sums ``(region, Moment)`` from :func:`region_moments`.
        n_point: Stencil size; the autocorrelation is only defined for 2.
        error_method: Resampling scheme.
        cross_region_weight: Jackknife weight for cross-region contributions.
        n_boot: Number of bootstrap resamples.
        rng: Random generator for the bootstrap.

    Returns:
        The estimates; ``cov`` and ``acf_cov`` are ``None`` for
        ``ErrorMethod.NONE``.
    """
    mark = acc[Kind.MARK]  # (bin, region, stat)
    total = mark.sum(axis=1)  # (bin, stat)
    sf, bias = _sf_from_totals(total)
    w = total[:, Stat.WEIGHT]
    with np.errstate(invalid="ignore", divide="ignore"):
        sep = np.where(w > 0, total[:, Stat.SEPARATION] / w, np.nan)
    count = total[:, Stat.COUNT]
    n_regions = acc.shape[2]
    total_moments = moments.sum(axis=0)
    variance = float(_variance(total_moments))

    samples: FloatArray | None = None
    var_samples: FloatArray | None = None
    scale = 0.0
    if error_method == ErrorMethod.JACKKNIFE and n_regions > 1:
        alpha = 0.5 if cross_region_weight == CrossRegionWeight.MATCH else 1.0
        removed = acc[Kind.AUTO] + alpha * acc[Kind.CROSS]  # (bin, region, stat)
        loo = total[:, None, :] - removed  # (bin, region, stat)
        samples, _ = _sf_from_totals(np.moveaxis(loo, 1, 0))  # (region, bin)
        var_samples = _variance(total_moments - moments)  # (region,)
        scale = (n_regions - 1) / n_regions
    elif error_method == ErrorMethod.BOOTSTRAP and n_regions > 1:
        counts = rng.multinomial(n_regions, np.full(n_regions, 1.0 / n_regions), n_boot)
        counts_f = counts.astype(np.float64)
        boot = np.einsum("sp,bpk->sbk", counts_f, mark)
        samples, _ = _sf_from_totals(boot)
        var_samples = _variance(counts_f @ moments)  # (sample,)
        scale = 1.0 / (n_boot - 1)

    acf = _acf(sf, np.asarray(variance)) if n_point == 2 else None
    cov: FloatArray | None = None
    acf_cov: FloatArray | None = None
    if samples is not None and var_samples is not None:
        cov = scale * _nan_outer_sum(samples - _nanmean(samples))
        if n_point == 2:
            acf_samples = _acf(samples, var_samples[:, None])
            acf_cov = scale * _nan_outer_sum(acf_samples - _nanmean(acf_samples))
    return Estimate(
        sf=sf,
        noise_bias=bias,
        separation=sep,
        count=count,
        weight=w,
        variance=variance,
        cov=cov,
        samples=samples,
        acf=acf,
        acf_cov=acf_cov,
    )


def _nan_outer_sum(resid: FloatArray) -> FloatArray:
    """``sum_s r_s r_s^T`` treating NaN residuals (empty bins) as missing."""
    finite = np.isfinite(resid)
    r = np.where(finite, resid, 0.0)
    out = r.T @ r
    # Bins never populated in any sample stay NaN.
    seen = finite.any(axis=0)
    out[~seen, :] = np.nan
    out[:, ~seen] = np.nan
    return out


def _nanmean(samples: FloatArray) -> FloatArray:
    """Mean over samples, NaN (without a warning) for never-populated bins."""
    finite = np.isfinite(samples)
    n = finite.sum(axis=0)
    total = np.where(finite, samples, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, total / np.maximum(n, 1), np.nan)

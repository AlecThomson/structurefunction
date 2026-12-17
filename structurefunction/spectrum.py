"""Angular power spectra from structure functions.

The structure function is a linear function of the angular power spectrum
(:mod:`structurefunction.kernels.legendre`), so band powers follow from a
linear fit with the full covariance. The relation is exact on the sphere: no
flat-sky approximation is made. Noise bias, gaps and edges of the survey are
already dealt with by the structure function.

Deriving spectra from correlation functions is standard practice: see Szapudi
et al. 2001 (arXiv:astro-ph/0010256) for the CMB and Schneider et al. 2002
(arXiv:astro-ph/0206182) for cosmic shear.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import exprel, gammaln, rgamma

from structurefunction import units
from structurefunction.kernels.legendre import legendre_band_sums
from structurefunction.types import ErrorMethod, FitModel, FloatArray, IntArray

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from structurefunction.fitting import FitResult
    from structurefunction.results import SFResult
    from structurefunction.types import BoolArray


@dataclass(frozen=True, slots=True)
class PSResult:
    """Band powers ``C_l`` of an angular power spectrum.

    For small angles ``C_l`` equals the flat-sky 2D power spectrum ``P(k)`` at
    ``k = l`` per radian, with ``C(0) = int d^2k / (2 pi)^2 P(k)``.
    """

    power: FloatArray
    """``C_l`` at ``ell``. Not forced to be positive."""
    power_err: FloatArray
    """Square root of the covariance diagonal."""
    cov: FloatArray
    """Band-to-band covariance of ``power``."""
    ell: FloatArray
    """Multipole at the (geometric) centre of each band."""
    ell_edges: IntArray
    """Band ``b`` holds multipoles ``ell_edges[b] <= l < ell_edges[b + 1]``."""
    power_unit: u.UnitBase | None
    """Unit of ``power`` (value unit squared, steradian), or ``None``."""
    band_slope: float
    """``C_l ~ l^-band_slope`` was assumed within each band."""
    chi2: float
    """Chi-squared of the structure function given the band powers."""
    n_data: int
    """Number of separation bins fitted."""
    n_point: int
    """Number of points in the stencil of the structure function."""


def power_spectrum(
    result: SFResult,
    bands: int | ArrayLike = 8,
    band_slope: float | None = None,
    use: BoolArray | None = None,
) -> PSResult:
    """Band powers of the angular power spectrum behind a structure function.

    See :func:`power_spectrum_from_arrays` for the method, and for structure
    functions computed elsewhere.

    Args:
        result: Two- or three-point structure function with a covariance. Use
            narrow bins: at least twice as many as ``bands``.
        bands: Number of log-spaced bands, or explicit integer edges.
        band_slope: Assumed shape within each band, ``C_l ~ l^-band_slope``
            (default: fitted).
        use: Separation bins to fit (default: ``result.reliable``).

    Returns:
        The band powers and their covariance.

    Raises:
        ValueError: Without a covariance, on invalid bands, or with too few
            separation bins or regions for the number of bands.
        NotImplementedError: For 3D separations.
    """
    if result.cov is None or result.error_method == ErrorMethod.NONE:
        msg = "a power spectrum needs a covariance: use jackknife or bootstrap errors"
        raise ValueError(msg)
    mask = result.reliable if use is None else use
    sf = result.sf[mask]
    cov = result.cov[np.ix_(mask, mask)]
    unit = result.sf_unit
    return power_spectrum_from_arrays(
        result.separation[mask],
        sf if unit is None else u.Quantity(sf, unit),
        cov if unit is None else u.Quantity(cov, unit**2),
        n_regions=result.n_regions,
        n_point=result.n_point,
        bands=bands,
        band_slope=band_slope,
    )


def power_spectrum_from_arrays(
    separation: u.Quantity,
    sf: ArrayLike | u.Quantity,
    cov: ArrayLike | u.Quantity,
    n_regions: int | None,
    n_point: int = 2,
    bands: int | ArrayLike = 8,
    band_slope: float | None = None,
) -> PSResult:
    """Band powers from a structure function computed by any code.

    Two further bands, below and above the requested range, are fitted and
    discarded, so that power outside the range does not bias the result. The
    monopole does not affect structure functions and is not constrained.

    The measurement-error term must already be subtracted from ``sf``: for two
    points, the mean of ``sigma_1^2 + sigma_2^2`` over the pairs in each bin.
    From a correlation function, ``sf = 2 <f^2> - 2 <f_1 f_2>``.

    Args:
        separation: Mean separation of each bin, with angular units.
        sf: Structure function ``<(f_1 - f_2)^2>`` (no factor of 1/2) or
            ``<(f_+ - 2 f_0 + f_-)^2>`` per bin.
        cov: Covariance matrix of ``sf``, with units if ``sf`` has them.
        n_regions: Number of jackknife or bootstrap regions (patches) used to
            estimate ``cov``, or ``None`` if it is known exactly.
        n_point: Stencil size, 2 or 3.
        bands: Number of log-spaced bands between the multipoles matching the
            largest and smallest separations, or explicit integer edges. Bands
            at low multipoles are merged if they would hold none.
        band_slope: Assumed shape within each band, ``C_l ~ l^-band_slope``.
            Default: the slope of the single power-law spectrum that best fits
            the structure function. A poor choice biases the band powers.

    Returns:
        The band powers and their covariance.

    Raises:
        TypeError: If ``separation`` has no unit, or only one of ``sf`` and
            ``cov`` has.
        ValueError: On mismatched shapes, non-finite values, invalid bands, or
            too few separation bins or regions for the number of bands.
        NotImplementedError: For 3D separations.
    """
    if n_point not in {2, 3}:
        msg = f"n_point must be 2 or 3, got {n_point}"
        raise ValueError(msg)
    data, data_cov, unit = units.split_structure_function(separation, sf, cov)
    if not separation.unit.is_equivalent(u.rad):
        msg = "power spectra are only implemented for angular separations"
        raise NotImplementedError(msg)
    theta = np.asarray(separation.to_value(u.rad), dtype=np.float64)
    n_data = int(theta.size)
    if n_data == 0:
        msg = "no usable separation bins"
        raise ValueError(msg)

    edges = _band_edges(bands, float(theta.min()), float(theta.max()))
    padded = _with_outer_bands(edges)
    n_fitted = padded.size - 1
    if n_data <= n_fitted:
        msg = (
            f"{n_data} usable separation bins for {n_fitted} bands "
            "(including those outside the range)"
        )
        raise ValueError(msg)
    if band_slope is None:
        band_slope = _single_slope(
            theta, data, data_cov, int(padded[-1]), n_point, n_regions
        )
    centre = _band_centres(padded)
    design = _design(theta, padded, band_slope, n_point)
    power, power_cov, chi2 = _least_squares(design, data, data_cov, n_regions)
    first = int(np.searchsorted(padded, edges[0]))
    keep = slice(first, first + edges.size - 1)
    return PSResult(
        power=power[keep],
        power_err=np.sqrt(np.diag(power_cov))[keep],
        cov=power_cov[keep, keep],
        ell=centre[keep],
        ell_edges=edges,
        power_unit=None if unit is None else unit * u.sr,
        band_slope=band_slope,
        chi2=chi2,
        n_data=n_data,
        n_point=n_point,
    )


def power_law_spectrum(
    fit: FitResult,
    ell: ArrayLike,
    n_point: int,
    theta: FloatArray | None = None,
) -> FloatArray:
    """``C_l`` of the field whose structure function is a fitted power law.

    A two-point structure function ``A t^s`` corresponds to

        C_l = pi A s 2^s Gamma(1 + s/2) / Gamma(1 - s/2)
              * Gamma(l - s/2) / Gamma(l + s/2 + 2),

    which tends to ``l^-(s + 2)``. This is exact on the sphere when ``t`` is
    the chord ``2 sin(t / 2)``, so it differs from the angle only for
    separations near a radian. The three-point structure function of the same
    field is larger by ``4 - 2^s``.

    It follows from inverting the Legendre series, as ``corr2cl`` does in CAMB
    (https://github.com/cmbant/CAMB/blob/1.6.0/camb/correlations.py),

        C_l = 2 pi int_{-1}^{1} C(x) P_l(x) dx,  x = cos t,

    with ``C(x) = -A [2 (1 - x)]^(s/2) / 2`` up to a constant, which only
    affects ``l = 0``. The integral of ``(1 - x)^(s/2) P_l(x)`` is DLMF 18.17.36
    with ``alpha = beta = 0`` (https://dlmf.nist.gov/18.17.E36). The flat-sky
    limit is DLMF 10.22.43 (https://dlmf.nist.gov/10.22.E43).

    Args:
        fit: A ``power_law`` fit from :func:`structurefunction.fitting.fit_sf`.
        ell: Multipoles, above ``s / 2``.
        n_point: Stencil size of the structure function that was fitted.
        theta: Parameters to use, e.g. a posterior sample (default: best fit).

    Returns:
        ``C_l`` in ``fit.sf_unit`` steradian.

    Raises:
        ValueError: If the fit is not a power law, or its slope is not between
            0 and 2 (two-point) or 4 (three-point). Steeper spectra saturate
            the stencil, so the slope no longer measures them.
        NotImplementedError: For 3D separations.
    """
    if fit.model != FitModel.POWER_LAW:
        msg = f"need a power_law fit, got {fit.model}"
        raise ValueError(msg)
    if n_point not in {2, 3}:
        msg = f"n_point must be 2 or 3, got {n_point}"
        raise ValueError(msg)
    if not fit.separation_unit.is_equivalent(u.rad):
        msg = "power spectra are only implemented for angular separations"
        raise NotImplementedError(msg)
    log_amplitude, slope = fit.map if theta is None else theta
    limit = 2.0 * (n_point - 1)
    if not 0.0 < slope < limit:
        msg = f"slope must be between 0 and {limit:g}, got {slope:.3g}"
        raise ValueError(msg)
    multipole = np.asarray(ell, dtype=np.float64)
    half = 0.5 * slope
    if np.any(multipole <= half):
        msg = f"multipoles must be above {half:.3g}"
        raise ValueError(msg)

    pivot = float((fit.pivot * fit.separation_unit).to_value(u.rad))
    amplitude = 10.0**log_amplitude * pivot**-slope
    if n_point == 2:
        inverse_gamma = rgamma(1.0 - half)
    else:
        # SF3(t) = 4 SF2(t) - SF2(2 t), so A_2 = A_3 / (4 - 2^s). This is
        # 1 / [Gamma(1 - s/2) (4 - 2^s)], finite at s = 2 where both vanish,
        # from Gamma(2 - x) = (1 - x) Gamma(1 - x) and exprel(x) = (e^x - 1) / x.
        log_4 = math.log(4.0)
        inverse_gamma = rgamma(2.0 - half) / (
            4.0 * log_4 * exprel(-log_4 * (1.0 - half))
        )
    scale = math.pi * amplitude * slope * 2.0**slope * math.gamma(1.0 + half)
    tail = np.exp(gammaln(multipole - half) - gammaln(multipole + half + 2.0))
    return np.asarray(scale * inverse_gamma * tail, dtype=np.float64)


def _band_edges(
    bands: int | ArrayLike, min_separation: float, max_separation: float
) -> IntArray:
    """Validated integer band edges."""
    if np.ndim(bands) == 0:
        n_bands = int(np.asarray(bands))
        if n_bands < 1:
            msg = f"need at least one band, got {n_bands}"
            raise ValueError(msg)
        low = max(2.0 * math.pi / max_separation, 2.0)
        high = math.pi / min_separation
        if high <= low + 1.0:
            msg = "the separations span too small a range for a power spectrum"
            raise ValueError(msg)
        spaced = np.rint(np.geomspace(low, high, n_bands + 1))
        return np.unique(spaced).astype(np.intp)
    edges = np.asarray(bands)
    integers = edges.astype(np.intp)
    if (
        edges.ndim != 1
        or edges.size < 2
        or np.any(integers != edges)
        or np.any(np.diff(integers) <= 0)
        or integers[0] < 1
    ):
        msg = "band edges must be strictly increasing integers of at least 1"
        raise ValueError(msg)
    return integers


def _with_outer_bands(edges: IntArray, factor: int = 8) -> IntArray:
    """Add a band down to the dipole and one up to ``factor`` times the top edge."""
    below = [1] if edges[0] > 1 else []
    return np.concatenate((below, edges, [factor * edges[-1]])).astype(np.intp)


def _band_centres(edges: IntArray) -> FloatArray:
    """Geometric mean of the first and last multipole of each band."""
    return np.asarray(np.sqrt(edges[:-1] * (edges[1:] - 1.0)), dtype=np.float64)


def _design(
    separation: FloatArray, edges: IntArray, band_slope: float, n_point: int
) -> FloatArray:
    """Structure function per unit ``C_l`` at each band centre."""
    multipole = np.arange(edges[-1], dtype=np.float64)
    multipole[0] = 1.0  # the monopole is never summed
    band = np.maximum(np.searchsorted(edges, multipole, side="right") - 1, 0)
    shape = (multipole / _band_centres(edges)[band]) ** -band_slope
    return np.asarray(legendre_band_sums(separation, shape, edges, n_point))


def _single_slope(
    separation: FloatArray,
    sf: FloatArray,
    sf_cov: FloatArray,
    max_ell: int,
    n_point: int,
    n_regions: int | None,
) -> float:
    """Slope of the power-law ``C_l`` that best fits the structure function."""
    edges = np.array([1, max_ell], dtype=np.intp)

    def chi2(slope: float) -> float:
        design = _design(separation, edges, slope, n_point)
        return _least_squares(design, sf, sf_cov, n_regions)[2]

    return float(minimize_scalar(chi2, bounds=(0.0, 6.0), method="bounded").x)


def _least_squares(
    design: FloatArray,
    data: FloatArray,
    data_cov: FloatArray,
    n_regions: int | None,
) -> tuple[FloatArray, FloatArray, float]:
    """Generalised least squares with a covariance estimated from ``n_regions``.

    Noise in ``data_cov`` makes the naive parameter covariance too small and
    adds scatter to the estimate; both are corrected for, unless ``n_regions``
    is ``None``. With ``f = n_regions - 1`` degrees of freedom and ``r`` more data
    than parameters, the naive covariance is low by ``(f - r) / f`` and the true
    one is larger than with a perfect ``data_cov`` by ``(f - 1) / (f - r - 1)``:
    Eqs. 38 and 50 of Rao 1967, Proc. 5th Berkeley Symp. 1, 355
    (https://digitalassets.lib.berkeley.edu/math/ucb/text/math_s5_v1_article-22.pdf).

    desilike applies the same two corrections to leading order, as the factors
    of Hartlap et al. 2007 and Percival et al. 2014 (``hartlap2007_factor`` and
    ``percival2014_factor`` in
    https://github.com/cosmodesi/desilike/blob/4c77845a48fe444b1e8f7f4ce406072071b0ed01/desilike/likelihoods/base.py).

    Returns:
        Parameters, their covariance and chi-squared.
    """
    n_data, n_par = design.shape
    inflation = 1.0
    if n_regions is not None:
        freedom = n_regions - 1
        spare = n_data - n_par
        if freedom <= max(spare + 1, n_data - 1):
            msg = f"{n_regions} regions are too few for {n_data} separation bins"
            raise ValueError(msg)
        inflation = (
            freedom * (freedom - 1) / ((freedom - spare) * (freedom - spare - 1))
        )
    chol = np.linalg.cholesky(data_cov)
    white_design = solve_triangular(chol, design, lower=True)
    white_data = solve_triangular(chol, data, lower=True)
    # Band powers span many decades: scale columns before factorising.
    scale = np.linalg.norm(white_design, axis=0)
    q, r = np.linalg.qr(white_design / scale)
    inverse = np.linalg.inv(r) / scale[:, None]
    params = inverse @ (q.T @ white_data)
    residual = white_data - white_design @ params
    cov = inflation * inverse @ inverse.T
    return params, cov, float(residual @ residual)

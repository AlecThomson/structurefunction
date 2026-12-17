from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from typing import Literal

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from scipy.integrate import quad
from scipy.special import eval_legendre
from scipy.stats import wishart

from structurefunction import (
    ErrorMethod,
    FitModel,
    FitResult,
    SFResult,
    power_law_spectrum,
    power_spectrum,
    power_spectrum_from_arrays,
    structure_function,
)
from structurefunction.kernels.legendre import legendre_band_sums
from structurefunction.spectrum import _least_squares
from structurefunction.types import FloatArray

from reference import angsep, sf_from_spectrum, unit_vectors


def power_law_c_ell(alpha: float, n_ell: int) -> FloatArray:
    """``l^-alpha`` with no monopole."""
    ell = np.arange(n_ell, dtype=np.float64)
    ell[0] = np.inf
    return ell**-alpha


def noiseless(c_ell: FloatArray, n_point: int, max_sep: float = 60.0) -> SFResult:
    """The exact structure function of ``c_ell``, with 1% uncorrelated errors."""
    edges = np.geomspace(0.5, max_sep, 25)
    separation = np.sqrt(edges[:-1] * edges[1:])
    sf = sf_from_spectrum(np.radians(separation), c_ell, n_point)
    return SFResult(
        sf=sf,
        sf_err=0.01 * sf,
        noise_bias=np.zeros_like(sf),
        saturation=float("nan"),
        sf_unit=None,
        cov=np.diag((0.01 * sf) ** 2),
        acf=None,
        acf_err=None,
        acf_cov=None,
        separation=separation * u.deg,
        bin_edges=edges * u.deg,
        count=np.full(sf.size, 1e4),
        weight=np.full(sf.size, 1e4),
        n_point=n_point,
        n_regions=200,
        error_method=ErrorMethod.JACKKNIFE,
        min_count=10,
        reliable=np.ones(sf.size, dtype=bool),
        region_size=None,
    )


def power_law_fit(slope: float, log10_amplitude: float = 0.3) -> FitResult:
    theta = np.array([log10_amplitude, slope])
    return FitResult(
        model=FitModel.POWER_LAW,
        names=("log10_amplitude", "slope"),
        map=theta,
        median=theta,
        lower=theta,
        upper=theta,
        samples=theta[None],
        log_evidence=None,
        chi2=0.0,
        n_data=10,
        aic=0.0,
        bic=0.0,
        pivot=2.0,
        separation_unit=u.deg,
        sf_unit=None,
    )


@pytest.mark.parametrize("n_point", [2, 3])
def test_kernel_matches_reference(n_point: int) -> None:
    separation = np.array([1e-3, 0.02, 0.5, 2.0, 3.1])
    c_ell = power_law_c_ell(2.5, 500)
    edges = np.array([1, 2, 30, 500])
    bands = legendre_band_sums(separation, c_ell, edges, n_point)
    for band, (low, high) in enumerate(pairwise(edges)):
        only = np.where((np.arange(500) >= low) & (np.arange(500) < high), c_ell, 0.0)
        expected = sf_from_spectrum(separation, only, n_point)
        np.testing.assert_allclose(bands[:, band], expected, rtol=1e-6, atol=1e-13)


@pytest.mark.parametrize("n_point", [2, 3])
@pytest.mark.parametrize("alpha", [2.5, 11 / 3])
def test_recovers_exact_power_law(alpha: float, n_point: int) -> None:
    edges = np.array([4, 8, 16, 32, 64, 128])
    c_ell = power_law_c_ell(alpha, 8 * 128)
    spectrum = power_spectrum(noiseless(c_ell, n_point), bands=edges)
    assert spectrum.band_slope == pytest.approx(alpha, abs=0.01)
    np.testing.assert_allclose(spectrum.power, spectrum.ell**-alpha, rtol=0.02)
    np.testing.assert_array_equal(spectrum.ell_edges, edges)


def test_default_bands_follow_the_separations() -> None:
    result = noiseless(power_law_c_ell(3.0, 3000), 2)
    spectrum = power_spectrum(result, bands=6)
    assert spectrum.power.size == 6
    assert spectrum.ell_edges[0] == round(360 / result.separation.value.max())
    assert spectrum.ell_edges[-1] == round(180 / result.separation.value.min())
    assert spectrum.cov.shape == (6, 6)


def test_power_has_units_of_solid_angle() -> None:
    result = replace(noiseless(power_law_c_ell(3.0, 3000), 2), sf_unit=u.K**2)
    assert power_spectrum(result).power_unit == u.K**2 * u.sr


def test_noisy_covariance_inflates_errors() -> None:
    result = noiseless(power_law_c_ell(3.0, 3000), 2)
    many = power_spectrum(replace(result, n_regions=10_000))
    few = power_spectrum(replace(result, n_regions=40))
    np.testing.assert_allclose(few.power, many.power)
    assert np.all(few.power_err > 1.2 * many.power_err)


def test_exact_covariance_needs_no_inflation() -> None:
    result = noiseless(power_law_c_ell(3.0, 3000), 2)
    assert result.cov is not None
    exact = power_spectrum_from_arrays(
        result.separation, result.sf, result.cov, n_regions=None
    )
    many = power_spectrum(replace(result, n_regions=10**7))
    np.testing.assert_allclose(exact.power_err, many.power_err, rtol=1e-4)


def test_arrays_with_units() -> None:
    result = noiseless(power_law_c_ell(3.0, 3000), 2)
    assert result.cov is not None
    plain = power_spectrum(result)
    spectrum = power_spectrum_from_arrays(
        result.separation.to(u.arcmin),
        result.sf * u.K**2,
        (result.cov * u.K**4).to(u.mK**4),
        n_regions=result.n_regions,
    )
    assert spectrum.power_unit == u.K**2 * u.sr
    np.testing.assert_allclose(spectrum.power, plain.power, rtol=1e-6)
    np.testing.assert_allclose(spectrum.power_err, plain.power_err, rtol=1e-6)


@pytest.mark.slow_uncompiled
def test_matches_treecorr_structure_function() -> None:
    treecorr = pytest.importorskip("treecorr")
    rng = np.random.default_rng(3)
    n, sigma = 2000, 0.2
    lon = rng.uniform(0, 360, n)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    f = np.sin(np.radians(lon) * 5) * np.cos(np.radians(lat) * 3)
    f += rng.normal(0, sigma, n)
    f -= f.mean()
    where = {"ra": lon, "dec": lat, "ra_units": "deg", "dec_units": "deg"}
    config = {
        "min_sep": 1.0,
        "max_sep": 100.0,
        "nbins": 14,
        "sep_units": "deg",
        "metric": "Arc",
        "bin_slop": 0,
        "var_method": "jackknife",
    }
    values = treecorr.Catalog(k=f, npatch=40, rng=np.random.default_rng(0), **where)
    squares = treecorr.Catalog(k=f**2, patch=values.patch, **where)
    kk = treecorr.KKCorrelation(config)
    kk.process(values)
    nk = treecorr.NKCorrelation(config)
    nk.process(values, squares)
    cov = treecorr.estimate_multi_cov(
        [nk, kk], "jackknife", func=lambda c: 2 * c[0].xi - 2 * c[1].xi
    )
    bands = np.array([4, 8, 16, 32, 64])
    theirs = power_spectrum_from_arrays(
        kk.meanr * u.deg,
        2 * nk.xi - 2 * kk.xi - 2 * sigma**2,
        cov,
        n_regions=40,
        bands=bands,
    )
    ours = power_spectrum(
        structure_function(
            f,
            np.full(n, sigma),
            SkyCoord(lon * u.deg, lat * u.deg),
            bins=np.geomspace(1, 100, 15) * u.deg,
            jk_regions=values.patch,
            bin_tolerance=0,
            progress=False,
        ),
        bands=bands,
    )
    assert np.all(np.abs(theirs.power - ours.power) < 0.1 * ours.power_err)
    np.testing.assert_allclose(theirs.power_err, ours.power_err, rtol=0.1)


def test_arrays_reject_bad_input() -> None:
    result = noiseless(power_law_c_ell(3.0, 3000), 2)
    r, sf, cov = result.separation, result.sf, result.cov
    assert cov is not None
    with pytest.raises(TypeError, match="must be a Quantity"):
        power_spectrum_from_arrays(r.value, sf, cov, n_regions=None)
    with pytest.raises(TypeError, match="both be Quantities"):
        power_spectrum_from_arrays(r, sf * u.K**2, cov, n_regions=None)
    with pytest.raises(ValueError, match="24 separations but sf"):
        power_spectrum_from_arrays(r, sf, np.diag(cov), n_regions=None)
    with pytest.raises(ValueError, match="must be finite"):
        power_spectrum_from_arrays(
            r, np.where(sf == sf[0], np.nan, sf), cov, n_regions=None
        )
    with pytest.raises(ValueError, match="n_point must be 2 or 3"):
        power_spectrum_from_arrays(r, sf, cov, n_regions=None, n_point=4)


@pytest.mark.slow_uncompiled
@pytest.mark.parametrize("slope", [0.5, 1.0, 5 / 3])
def test_power_law_spectrum_two_point(slope: float) -> None:
    fit = power_law_fit(slope)
    n_ell = 200_000
    c_ell = np.zeros(n_ell)
    c_ell[1:] = power_law_spectrum(fit, np.arange(1, n_ell), n_point=2)
    # Wide angles too: exact in the chord.
    separation = np.radians([2.0, 10.0, 60.0, 170.0])
    chord = np.degrees(2 * np.sin(separation / 2))
    sf = legendre_band_sums(separation, c_ell, np.array([1, n_ell]), 2)[:, 0]
    # The sum converges slowly for shallow slopes, hence the tolerance.
    np.testing.assert_allclose(sf, 10**0.3 * (chord / 2.0) ** slope, rtol=0.015)


@pytest.mark.slow_uncompiled
@pytest.mark.parametrize("slope", [1.0, 5 / 3, 2.0, 3.0])
def test_power_law_spectrum_three_point(slope: float) -> None:
    fit = power_law_fit(slope)
    n_ell = 200_000
    c_ell = np.zeros(n_ell)
    c_ell[2:] = power_law_spectrum(fit, np.arange(2, n_ell), n_point=3)
    # Small angles: the dipole, undefined for slopes above 2, is left out.
    separation = np.radians([0.1, 0.3, 1.0])
    sf = legendre_band_sums(separation, c_ell, np.array([2, n_ell]), 3)[:, 0]
    expected = 10**0.3 * (np.degrees(separation) / 2.0) ** slope
    np.testing.assert_allclose(sf, expected, rtol=0.01)


@pytest.mark.parametrize("slope", [0.5, 1.0, 5 / 3])
def test_power_law_spectrum_matches_numerical_integral(slope: float) -> None:
    """``C_l = 2 pi int C(x) P_l(x) dx``, integrated without the closed form."""
    amplitude = 10**0.3 * np.radians(2.0) ** -slope
    ells = [1, 2, 5, 20]
    expected = [
        quad(
            lambda t, ell=ell: (
                2 * np.pi * np.sin(t) * eval_legendre(ell, np.cos(t))
                * -0.5 * amplitude * (2 * np.sin(t / 2)) ** slope
            ),
            0, np.pi, epsabs=0, epsrel=1e-8, limit=500,
        )[0]
        for ell in ells
    ]  # fmt: skip
    np.testing.assert_allclose(
        power_law_spectrum(power_law_fit(slope), ells, n_point=2), expected, rtol=1e-6
    )


def test_error_correction_matches_monte_carlo() -> None:
    """Quoted errors equal the real scatter when the covariance is noisy."""
    rng = np.random.default_rng(0)
    n_data, n_regions, n_trials = 12, 30, 20_000
    x = np.linspace(-1, 1, n_data)
    design = np.column_stack((np.ones(n_data), x, x**2))
    true_cov = 0.5 ** np.abs(np.subtract.outer(np.arange(n_data), np.arange(n_data)))
    data = rng.multivariate_normal(np.zeros(n_data), true_cov, n_trials)
    sampled = wishart(n_regions - 1, true_cov / (n_regions - 1))
    covs = np.asarray(sampled.rvs(n_trials, rng))
    fits = [
        _least_squares(design, data[i], covs[i], n_regions) for i in range(n_trials)
    ]
    scatter = np.var([params for params, _, _ in fits], axis=0)
    quoted = np.mean([np.diag(cov) for _, cov, _ in fits], axis=0)
    np.testing.assert_allclose(quoted, scatter, rtol=0.05)
    # Without the correction the errors are far too small.
    naive = [np.diag(_least_squares(design, data[0], c, None)[1]) for c in covs]
    assert np.all(np.mean(naive, axis=0) < 0.6 * scatter)


def test_power_law_spectrum_uses_theta() -> None:
    fit = power_law_fit(1.0)
    doubled = power_law_spectrum(
        fit, [10.0], n_point=2, theta=np.array([0.3 + np.log10(2), 1.0])
    )
    np.testing.assert_allclose(doubled, 2 * power_law_spectrum(fit, [10.0], n_point=2))


def test_power_law_spectrum_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="slope must be between 0 and 2"):
        power_law_spectrum(power_law_fit(2.5), [10.0], n_point=2)
    with pytest.raises(ValueError, match="slope must be between 0 and 4"):
        power_law_spectrum(power_law_fit(4.5), [10.0], n_point=3)
    with pytest.raises(ValueError, match="multipoles must be above"):
        power_law_spectrum(power_law_fit(1.0), [0.0], n_point=2)
    with pytest.raises(ValueError, match="n_point must be 2 or 3"):
        power_law_spectrum(power_law_fit(1.0), [10.0], n_point=4)
    with pytest.raises(ValueError, match="need a power_law fit"):
        power_law_spectrum(
            replace(power_law_fit(1.0), model=FitModel.CONSTANT), [10.0], n_point=2
        )
    with pytest.raises(NotImplementedError, match="angular"):
        power_law_spectrum(
            replace(power_law_fit(1.0), separation_unit=u.pc), [10.0], n_point=2
        )


def test_power_spectrum_rejects_bad_input() -> None:
    result = noiseless(power_law_c_ell(3.0, 3000), 2)
    with pytest.raises(ValueError, match="needs a covariance"):
        power_spectrum(replace(result, cov=None))
    with pytest.raises(NotImplementedError, match="angular"):
        power_spectrum(replace(result, separation=result.separation.value * u.pc))
    with pytest.raises(ValueError, match="no usable separation bins"):
        power_spectrum(result, use=np.zeros(24, dtype=bool))
    with pytest.raises(ValueError, match="24 usable separation bins for 32 bands"):
        power_spectrum(result, bands=30)
    with pytest.raises(ValueError, match="20 regions are too few"):
        power_spectrum(replace(result, n_regions=20))
    with pytest.raises(ValueError, match="at least one band"):
        power_spectrum(result, bands=0)
    with pytest.raises(ValueError, match="too small a range"):
        power_spectrum(result, use=np.arange(24) == 23)
    for edges in ([0, 10], [10, 5], [2.5, 10], [10]):
        with pytest.raises(ValueError, match="band edges"):
            power_spectrum(result, bands=edges)


@pytest.mark.slow
@pytest.mark.parametrize(("n_point", "max_sep"), [(2, 140.0), (3, 80.0)])
def test_recovers_spectrum_of_full_sky_mocks(
    n_point: Literal[2, 3], max_sep: float
) -> None:
    rng = np.random.default_rng(1)
    n_sources, n_ell, n_mocks, alpha, sigma = 2000, 2000, 30, 3.0, 0.1
    lon = rng.uniform(0, 360, n_sources)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, n_sources)))
    c_ell = power_law_c_ell(alpha, n_ell)
    c_ell /= np.sum((2 * np.arange(n_ell) + 1) * c_ell) / (4 * np.pi)
    # Sources drawn from their exact covariance: no pixels or interpolation.
    grid = np.concatenate(([0.0], np.geomspace(1e-4, np.pi, 4000)))
    xyz = unit_vectors(lon, lat)
    separation = np.array([angsep(row, xyz) for row in xyz])
    sf = np.interp(separation, grid, sf_from_spectrum(grid, c_ell, 2))
    chol = np.linalg.cholesky(1 - sf / 2 + 1e-8 * np.eye(n_sources))
    coords = SkyCoord(lon * u.deg, lat * u.deg)
    ratios = []
    for _ in range(n_mocks):
        noise = sigma * rng.normal(size=n_sources)
        result = structure_function(
            chol @ rng.normal(size=n_sources) + noise,
            np.full(n_sources, sigma),
            coords,
            n_point=n_point,
            bins=20,
            min_sep=2 * u.deg,
            max_sep=max_sep * u.deg,
            jk_regions=100,
            rng=0,
            progress=False,
        )
        spectrum = power_spectrum(result, bands=np.array([6, 12, 24, 48]))
        ratios.append(spectrum.power / (c_ell[1] * spectrum.ell**-alpha))
    mean = np.mean(ratios, axis=0)
    error = np.std(ratios, axis=0) / np.sqrt(n_mocks)
    assert np.all(error < 0.25)
    assert np.all(np.abs(mean - 1) < 4 * error)

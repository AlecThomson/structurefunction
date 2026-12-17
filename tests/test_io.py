from __future__ import annotations

import typing
from dataclasses import replace
from importlib import resources

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from structurefunction import (
    compare_models,
    fit_sf,
    power_spectrum,
    structure_function_from_table,
    types,
)
from structurefunction.cli import cli, get_parser
from structurefunction.io import (
    read_ps,
    read_sf,
    sf_from_arrays,
    sf_from_table,
    write,
)
from structurefunction.plotting import plot_acf, plot_sf

if typing.TYPE_CHECKING:
    from enum import StrEnum
    from pathlib import Path


def mao2010() -> Table:
    path = resources.files("structurefunction.data") / "mao2010_ngp.ecsv"
    with resources.as_file(path) as p:
        return Table.read(p)


def test_result_round_trips_through_ecsv(tmp_path: Path) -> None:
    res = structure_function_from_table(
        mao2010(), "rm", "rm_err", bins=6, jk_regions=20, rng=0
    )
    out = tmp_path / "sf.ecsv"
    write(res, out)
    back = read_sf(out)
    assert back.sf_unit == (u.rad / u.m**2) ** 2
    np.testing.assert_allclose(back.sf, res.sf)
    assert back.cov is not None
    assert res.cov is not None
    np.testing.assert_allclose(back.cov, res.cov)
    np.testing.assert_array_equal(back.reliable, res.reliable)
    assert back.region_size == res.region_size
    assert res.acf is not None
    assert back.acf is not None
    assert back.acf_err is not None
    assert back.acf_cov is not None
    assert res.acf_err is not None
    assert res.acf_cov is not None
    np.testing.assert_allclose(back.acf, res.acf)
    np.testing.assert_allclose(back.acf_err, res.acf_err)
    np.testing.assert_allclose(back.acf_cov, res.acf_cov)


@pytest.mark.parametrize("suffix", ["ecsv", "fits"])
def test_power_spectrum_round_trips(tmp_path: Path, suffix: str) -> None:
    res = structure_function_from_table(
        mao2010(), "rm", "rm_err", bins=12, jk_regions=40, rng=0
    )
    spectrum = power_spectrum(res, bands=4)
    out = tmp_path / f"ps.{suffix}"
    write(spectrum, out)
    back = read_ps(out)
    assert back.power_unit == (u.rad / u.m**2) ** 2 * u.sr
    np.testing.assert_allclose(back.power, spectrum.power)
    np.testing.assert_allclose(back.power_err, spectrum.power_err)
    np.testing.assert_allclose(back.cov, spectrum.cov)
    np.testing.assert_allclose(back.ell, spectrum.ell)
    np.testing.assert_array_equal(back.ell_edges, spectrum.ell_edges)
    assert back.band_slope == pytest.approx(spectrum.band_slope)
    assert back.chi2 == pytest.approx(spectrum.chi2)
    assert (back.n_data, back.n_point) == (spectrum.n_data, spectrum.n_point)


def test_arrays_behave_like_our_own_result(tmp_path: Path) -> None:
    res = structure_function_from_table(
        mao2010(), "rm", "rm_err", bins=12, jk_regions=40, rng=0
    )
    good = res.reliable
    assert res.cov is not None
    assert res.sf_unit is not None
    wrapped = sf_from_arrays(
        res.separation[good],
        res.sf[good] * res.sf_unit,
        res.cov[np.ix_(good, good)] * res.sf_unit**2,
        n_regions=res.n_regions,
    )
    ours = fit_sf(res, model="power_law", sampler="map", rng=0)
    theirs = fit_sf(wrapped, model="power_law", sampler="map", rng=0)
    np.testing.assert_allclose(theirs.map, ours.map)
    np.testing.assert_allclose(theirs.upper, ours.upper)
    np.testing.assert_allclose(
        power_spectrum(wrapped, bands=4).power, power_spectrum(res, bands=4).power
    )
    table, _ = compare_models(wrapped, progress=False)
    assert len(table) == 4
    plot_sf(wrapped)
    write(wrapped, tmp_path / "sf.ecsv")
    back = read_sf(tmp_path / "sf.ecsv")
    np.testing.assert_allclose(back.sf, wrapped.sf)
    assert np.all(np.isnan(back.bin_edges.value))


def test_sf_from_arrays_checks_its_input() -> None:
    r, sf, cov = np.arange(1, 4) * u.pc, np.ones(3), np.eye(3)
    edges = np.arange(4) * u.pc
    wrapped = sf_from_arrays(r, sf, cov, n_regions=20, bin_edges=edges)
    assert wrapped.bin_edges is edges
    with pytest.raises(ValueError, match="3 bins need 4 edges"):
        sf_from_arrays(r, sf, cov, n_regions=20, bin_edges=r)
    with pytest.raises(ValueError, match="n_point"):
        sf_from_arrays(r, sf, cov, n_regions=20, n_point=4)
    with pytest.raises(ValueError, match="3 separations but sf"):
        sf_from_arrays(r, sf, np.ones(3), n_regions=20)


def test_table_without_acf_reads_as_none(tmp_path: Path) -> None:
    res = structure_function_from_table(
        mao2010(), "rm", "rm_err", bins=6, jk_regions=20, rng=0
    )
    out = tmp_path / "sf.ecsv"
    write(res, out)
    table = Table.read(out)
    table.remove_columns(["acf", "acf_err", "acf_cov"])
    back = sf_from_table(table)
    assert back.acf is None
    assert back.acf_err is None
    assert back.acf_cov is None


def test_cli_writes_table(tmp_path: Path) -> None:
    src = tmp_path / "in.ecsv"
    mao2010().write(src)
    out = tmp_path / "out.ecsv"
    args = get_parser().parse_args(
        [
            "sf",
            str(src),
            str(out),
            "rm",
            "--error",
            "rm_err",
            "--bins",
            "5",
            "--jk-regions",
            "16",
            "--seed",
            "1",
        ]
    )
    cli(args)
    t = Table.read(out)
    assert len(t) == 5
    assert t.meta["NPOINT"] == 2


def test_cli_plots_acf(tmp_path: Path) -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    src = tmp_path / "in.ecsv"
    mao2010().write(src)
    png = tmp_path / "acf.png"
    args = get_parser().parse_args(
        [
            "sf",
            str(src),
            str(tmp_path / "out.ecsv"),
            "rm",
            "--error",
            "rm_err",
            "--bins",
            "5",
            "--jk-regions",
            "16",
            "--plot-acf",
            str(png),
            "--seed",
            "1",
        ]
    )
    cli(args)
    assert png.stat().st_size > 0


def test_cli_acf_plot_needs_two_points(tmp_path: Path) -> None:
    src = tmp_path / "in.ecsv"
    mao2010().write(src)
    args = get_parser().parse_args(
        [
            "sf",
            str(src),
            str(tmp_path / "out.ecsv"),
            "rm",
            "--n-point",
            "3",
            "--plot-acf",
            str(tmp_path / "acf.png"),
        ]
    )
    with pytest.raises(ValueError, match="n_point=2"):
        cli(args)


@pytest.mark.parametrize(
    "flags",
    [
        ["--bins", "0"],
        ["--jk-regions", "0"],
        ["--jk-regions", "many"],
        ["--error-method", "magic"],
    ],
)
def test_cli_rejects_invalid_options(tmp_path: Path, flags: list[str]) -> None:
    args = get_parser().parse_args(
        ["sf", "in.ecsv", str(tmp_path / "o.ecsv"), "rm", *flags]
    )
    with pytest.raises(ValueError, match="validation error"):
        cli(args)


@pytest.mark.parametrize("command", ["sf", "skymap"])
def test_cli_requires_the_value_column(command: str) -> None:
    with pytest.raises(SystemExit):
        get_parser().parse_args([command, "in.ecsv", "out.ecsv"])


def test_plot_acf_needs_an_acf() -> None:
    res = structure_function_from_table(
        mao2010(), "rm", "rm_err", bins=6, jk_regions=20, rng=0, progress=False
    )
    with pytest.raises(ValueError, match="2-point"):
        plot_acf(replace(res, acf=None, acf_err=None, acf_cov=None))


@pytest.mark.parametrize(
    ("enum", "alias"),
    [
        (types.ErrorMethod, types.ErrorMethodLike),
        (types.CrossRegionWeight, types.CrossRegionWeightLike),
        (types.StencilMode, types.StencilModeLike),
        (types.FitModel, types.FitModelLike),
        (types.Sampler, types.SamplerLike),
        (types.Likelihood, types.LikelihoodLike),
        (types.RAErrorConvention, types.RAErrorConventionLike),
    ],
)
def test_string_aliases_match_enums(
    enum: type[StrEnum], alias: typing.TypeAliasType
) -> None:
    literal = next(a for a in typing.get_args(alias.__value__) if a is not enum)
    assert set(typing.get_args(literal)) == {m.value for m in enum}


def test_bare_command_prints_help() -> None:
    import os
    import subprocess
    import sys

    # Python 3.14 colours argparse help unless told not to.
    env = {k: v for k, v in os.environ.items() if k != "FORCE_COLOR"}
    env["NO_COLOR"] = "1"
    run = subprocess.run(
        [sys.executable, "-m", "structurefunction"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert run.returncode == 0
    assert "usage: structurefunction" in run.stdout

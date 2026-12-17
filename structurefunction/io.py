"""Convert results to and from astropy tables, files and plain arrays.

``to_table`` and ``write`` accept any result type. ECSV keeps everything;
FITS works too (header keys are kept short for it).
"""

from __future__ import annotations

from functools import singledispatch
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.table import QTable, Table

from structurefunction import units
from structurefunction.results import SFResult
from structurefunction.skymap import SkyMapResult
from structurefunction.spectrum import PSResult
from structurefunction.types import ErrorMethod, ErrorMethodLike, FloatArray, Taper

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import ArrayLike


@singledispatch
def to_table(result: object) -> QTable:
    """One row per bin (``SFResult``), band (``PSResult``) or cell (``SkyMapResult``).

    Raises:
        TypeError: For anything else.
    """
    msg = f"cannot convert {type(result).__name__} to a table"
    raise TypeError(msg)


def write(
    result: SFResult | PSResult | SkyMapResult,
    path: str | Path,
    overwrite: bool = False,
) -> None:
    """Write a result to any astropy table format (ECSV recommended)."""
    to_table(result).write(path, overwrite=overwrite)


def _column_values(table: QTable, name: str) -> FloatArray:
    column = table[name]
    return np.asarray(getattr(column, "value", column), dtype=np.float64)


def _optional_column(table: QTable, name: str) -> FloatArray | None:
    return _column_values(table, name) if name in table.colnames else None


@to_table.register
def _sf_to_table(result: SFResult) -> QTable:
    def with_unit(values: FloatArray) -> FloatArray | u.Quantity:
        return values if result.sf_unit is None else u.Quantity(values, result.sf_unit)

    table = QTable()
    table["separation"] = result.separation
    table["bin_lo"] = result.bin_edges[:-1]
    table["bin_hi"] = result.bin_edges[1:]
    table["sf"] = with_unit(result.sf)
    table["sf_err"] = with_unit(result.sf_err)
    table["noise_bias"] = with_unit(result.noise_bias)
    table["count"] = result.count
    table["weight"] = result.weight
    table["reliable"] = result.reliable
    if result.cov is not None:
        table["cov"] = result.cov
    if result.acf is not None and result.acf_err is not None:
        table["acf"] = result.acf
        table["acf_err"] = result.acf_err
    if result.acf_cov is not None:
        table["acf_cov"] = result.acf_cov
    table.meta.update(
        NPOINT=result.n_point,
        NREGIONS=result.n_regions,
        ERRMETH=str(result.error_method),
        MINCOUNT=result.min_count,
        SATURATE=result.saturation,
        SFUNIT="" if result.sf_unit is None else str(result.sf_unit),
        REGSIZE=(
            float("nan")
            if result.region_size is None
            else float(result.region_size.value)
        ),
        REGUNIT="" if result.region_size is None else str(result.region_size.unit),
    )
    return table


def sf_from_table(table: Table) -> SFResult:
    """Rebuild a structure function from :func:`to_table` output."""
    qtable = QTable(table)
    meta = qtable.meta
    lo, hi = qtable["bin_lo"], qtable["bin_hi"]
    region_size = (
        u.Quantity(meta["REGSIZE"], u.Unit(meta["REGUNIT"]))
        if meta["REGUNIT"]
        else None
    )
    return SFResult(
        sf=_column_values(qtable, "sf"),
        sf_err=_column_values(qtable, "sf_err"),
        noise_bias=_column_values(qtable, "noise_bias"),
        saturation=float(meta["SATURATE"]),
        sf_unit=u.Unit(meta["SFUNIT"]) if meta["SFUNIT"] else None,
        cov=np.asarray(qtable["cov"]) if "cov" in qtable.colnames else None,
        acf=_optional_column(qtable, "acf"),
        acf_err=_optional_column(qtable, "acf_err"),
        acf_cov=_optional_column(qtable, "acf_cov"),
        separation=qtable["separation"],
        bin_edges=u.Quantity(np.append(lo.value, hi.value[-1]), lo.unit),
        count=_column_values(qtable, "count"),
        weight=_column_values(qtable, "weight"),
        n_point=int(meta["NPOINT"]),
        n_regions=int(meta["NREGIONS"]),
        error_method=ErrorMethod(meta["ERRMETH"]),
        min_count=int(meta["MINCOUNT"]),
        reliable=np.asarray(qtable["reliable"], dtype=bool),
        region_size=region_size,
    )


def read_sf(path: str | Path) -> SFResult:
    """Read a structure function written by :func:`write`."""
    return sf_from_table(Table.read(path))


def sf_from_arrays(
    separation: u.Quantity,
    sf: ArrayLike | u.Quantity,
    cov: ArrayLike | u.Quantity,
    n_regions: int,
    n_point: int = 2,
    bin_edges: u.Quantity | None = None,
    error_method: ErrorMethodLike = ErrorMethod.JACKKNIFE,
) -> SFResult:
    """Wrap a structure function computed by another code, e.g. TreeCorr.

    The result can be fitted, plotted, written and turned into a power
    spectrum. Fields that cannot be known from the arguments are NaN or
    ``None``, and every bin is taken to be reliable.

    The measurement-error term must already be subtracted from ``sf``; see
    :func:`structurefunction.spectrum.power_spectrum_from_arrays`.

    Args:
        separation: Mean separation of each bin, with units.
        sf: Structure function ``<(f_1 - f_2)^2>`` (no factor of 1/2) or
            ``<(f_+ - 2 f_0 + f_-)^2>`` per bin.
        cov: Covariance matrix of ``sf``, with units if ``sf`` has them.
        n_regions: Number of jackknife or bootstrap regions (patches) used to
            estimate ``cov``. If it is known exactly, any number will do, but
            fit with ``likelihood="gaussian"``.
        n_point: Stencil size, 2 or 3.
        bin_edges: Separation bin edges, one more than there are bins.
        error_method: How ``cov`` was estimated.

    Raises:
        TypeError: If ``separation`` has no unit, or only one of ``sf`` and
            ``cov`` has.
        ValueError: On mismatched shapes, non-finite values or a bad ``n_point``.
    """
    if n_point not in {2, 3}:
        msg = f"n_point must be 2 or 3, got {n_point}"
        raise ValueError(msg)
    values, covariance, unit = units.split_structure_function(separation, sf, cov)
    n_bins = values.size
    unknown = np.full(n_bins, np.nan)
    if bin_edges is None:
        bin_edges = u.Quantity(np.full(n_bins + 1, np.nan), separation.unit)
    elif bin_edges.shape != (n_bins + 1,):
        msg = f"{n_bins} bins need {n_bins + 1} edges, got shape {bin_edges.shape}"
        raise ValueError(msg)
    return SFResult(
        sf=values,
        sf_err=np.sqrt(np.diag(covariance)),
        noise_bias=unknown,
        saturation=float("nan"),
        sf_unit=unit,
        cov=covariance,
        acf=None,
        acf_err=None,
        acf_cov=None,
        separation=separation,
        bin_edges=bin_edges,
        count=unknown,
        weight=unknown,
        n_point=n_point,
        n_regions=n_regions,
        error_method=ErrorMethod(error_method),
        min_count=0,
        reliable=np.ones(n_bins, dtype=bool),
        region_size=None,
    )


@to_table.register
def _ps_to_table(result: PSResult) -> QTable:
    def with_unit(values: FloatArray) -> FloatArray | u.Quantity:
        unit = result.power_unit
        return values if unit is None else u.Quantity(values, unit)

    table = QTable()
    table["ell"] = result.ell
    table["ell_lo"] = result.ell_edges[:-1]
    table["ell_hi"] = result.ell_edges[1:]
    table["power"] = with_unit(result.power)
    table["power_err"] = with_unit(result.power_err)
    table["cov"] = result.cov
    table.meta.update(
        NPOINT=result.n_point,
        NDATA=result.n_data,
        CHI2=result.chi2,
        SLOPE=result.band_slope,
        PSUNIT="" if result.power_unit is None else str(result.power_unit),
    )
    return table


def ps_from_table(table: Table) -> PSResult:
    """Rebuild a power spectrum from :func:`to_table` output."""
    qtable = QTable(table)
    meta = qtable.meta
    edges = np.append(qtable["ell_lo"], qtable["ell_hi"][-1])
    return PSResult(
        power=_column_values(qtable, "power"),
        power_err=_column_values(qtable, "power_err"),
        cov=_column_values(qtable, "cov"),
        ell=_column_values(qtable, "ell"),
        ell_edges=np.asarray(edges, dtype=np.intp),
        power_unit=u.Unit(meta["PSUNIT"]) if meta["PSUNIT"] else None,
        band_slope=float(meta["SLOPE"]),
        chi2=float(meta["CHI2"]),
        n_data=int(meta["NDATA"]),
        n_point=int(meta["NPOINT"]),
    )


def read_ps(path: str | Path) -> PSResult:
    """Read a power spectrum written by :func:`write`."""
    return ps_from_table(Table.read(path))


@to_table.register
def _skymap_to_table(result: SkyMapResult) -> QTable:
    table = QTable()
    table["pixel"] = result.pixels
    table["n_eff"] = result.n_eff

    def with_unit(values: FloatArray) -> FloatArray | u.Quantity:
        return values if result.sf_unit is None else u.Quantity(values, result.sf_unit)

    table["sf"] = with_unit(result.sf)
    table["sf_err"] = with_unit(result.sf_err)
    table["count"] = result.count
    table["separation"] = u.Quantity(result.separation, result.bin_edges.unit)
    table["chi2"] = result.chi2
    for index, name in enumerate(result.param_names):
        table[name] = result.params[:, index]
        table[f"{name}_lower"] = result.params_lower[:, index]
        table[f"{name}_upper"] = result.params_upper[:, index]
    # Bin edges as (identical) vector columns keep the table valid in FITS.
    unit = result.bin_edges.unit
    edges = result.bin_edges.to_value(unit)
    table["bin_lo"] = u.Quantity(np.broadcast_to(edges[:-1], result.sf.shape), unit)
    table["bin_hi"] = u.Quantity(np.broadcast_to(edges[1:], result.sf.shape), unit)
    table.meta.update(
        NSIDE=result.nside,
        ORDER=result.order,
        NPOINT=result.n_point,
        TAPER=str(result.taper),
        RADIUS=float(result.radius.to_value(u.deg)),
        SFUNIT="" if result.sf_unit is None else str(result.sf_unit),
    )
    return table


def skymap_from_table(table: Table) -> SkyMapResult:
    """Rebuild a sky map from :func:`to_table` output."""
    qtable = QTable(table)
    meta = qtable.meta
    names = tuple(
        column.removesuffix("_lower")
        for column in qtable.colnames
        if column.endswith("_lower")
    )

    def stacked(suffix: str) -> FloatArray:
        if not names:
            return np.empty((len(qtable), 0))
        return np.column_stack([_column_values(qtable, f"{n}{suffix}") for n in names])

    lo, hi = qtable["bin_lo"][0], qtable["bin_hi"][0]
    return SkyMapResult(
        nside=int(meta["NSIDE"]),
        order=meta["ORDER"],
        pixels=np.asarray(qtable["pixel"], dtype=np.intp),
        n_eff=_column_values(qtable, "n_eff"),
        sf=_column_values(qtable, "sf"),
        sf_err=_column_values(qtable, "sf_err"),
        count=_column_values(qtable, "count"),
        bin_edges=u.Quantity(np.append(lo.value, hi.value[-1]), lo.unit),
        separation=_column_values(qtable, "separation"),
        sf_unit=u.Unit(meta["SFUNIT"]) if meta["SFUNIT"] else None,
        param_names=names,
        params=stacked(""),
        params_lower=stacked("_lower"),
        params_upper=stacked("_upper"),
        chi2=_column_values(qtable, "chi2"),
        n_point=int(meta["NPOINT"]),
        taper=Taper(meta["TAPER"]),
        radius=u.Quantity(meta["RADIUS"], u.deg),
    )


def read_skymap(path: str | Path) -> SkyMapResult:
    """Read a sky map written by :func:`write`."""
    return skymap_from_table(Table.read(path))

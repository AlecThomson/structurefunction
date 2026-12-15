"""Command-line interface.

``structurefunction sf``: one structure function from a table.
``structurefunction skymap``: apodised structure functions on a HEALPix grid.

Flags are generated from the option models below (and :class:`StencilOptions`)
with ``capn_crunch``, which also validates them.
"""

from __future__ import annotations

import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Annotated, Literal, Self

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from capn_crunch import BaseOptions, add_options_to_parser, create_options_from_parser
from pydantic import AfterValidator, BeforeValidator, Field, model_validator

from structurefunction.core import structure_function_from_table
from structurefunction.io import write
from structurefunction.options import StencilOptions
from structurefunction.skymap import SkyMapResult, structure_function_skymap
from structurefunction.types import (
    ErrorMethod,
    ErrorMethodLike,
    FitModel,
    FitModelLike,
    Taper,
    TaperLike,
)


def _error_method(value: ErrorMethodLike) -> ErrorMethod:
    return ErrorMethod(value)


def _taper(value: TaperLike) -> Taper:
    return Taper(value)


def _none_string(value: object) -> object:
    return None if value == "none" else value


def _fit_model(value: FitModelLike | None) -> FitModel | None:
    return None if value is None else FitModel(value)


class InputOptions(BaseOptions):
    """Input and output shared by every command."""

    table: Path
    """Input table (ECSV, FITS, ...)."""
    output: Path
    """Output table (ECSV or FITS)."""
    value: str = "rm"
    """Value column."""
    error: str | None = None
    """1-sigma error column."""
    lon: str = "ra"
    """Longitude column (deg if unitless)."""
    lat: str = "dec"
    """Latitude column (deg if unitless)."""
    frame: str = "icrs"
    """Frame of lon/lat."""
    n_point: Literal[2, 3] = 2
    """Stencil size."""
    seed: int | None = None
    """Random seed for the regions and bootstrap."""
    plot: Path | None = None
    """Save a quick-look plot."""
    overwrite: bool = False
    """Overwrite the output table."""
    quiet: bool = False
    """Only report warnings and errors."""


class SFCommandOptions(InputOptions):
    """Options for ``structurefunction sf``."""

    bins: Annotated[int, Field(gt=0)] = 10
    """Number of log bins."""
    jk_regions: Annotated[int, Field(ge=1)] | Literal["auto"] = "auto"
    """Number of jackknife regions, or 'auto'."""
    error_method: Annotated[ErrorMethodLike, AfterValidator(_error_method)] = (
        ErrorMethod.JACKKNIFE
    )
    """Resampling scheme: jackknife, bootstrap or none."""
    plot_acf: Path | None = None
    """Save a plot of the autocorrelation function (2-point only)."""

    @model_validator(mode="after")
    def _acf_needs_two_points(self) -> Self:
        if self.plot_acf is not None and self.n_point != 2:
            msg = "plot_acf needs n_point=2"
            raise ValueError(msg)
        return self


class SkyMapCommandOptions(InputOptions):
    """Options for ``structurefunction skymap``."""

    nside: Annotated[int, Field(ge=1)] | Literal["auto"] = "auto"
    """HEALPix nside, or 'auto' for three pixels per taper FWHM."""
    radius_deg: Annotated[float, Field(gt=0.0, le=180.0)] = 5.0
    """Taper scale in degrees."""
    taper: Annotated[TaperLike, AfterValidator(_taper)] = Taper.COSINE
    """Taper shape: cosine or gaussian."""
    bins: Annotated[int, Field(gt=0)] = 8
    """Number of log bins."""
    min_sep_deg: Annotated[float, Field(gt=0.0)] | None = None
    """Lower bin edge in degrees."""
    max_sep_deg: Annotated[float, Field(gt=0.0)] | None = None
    """Upper bin edge in degrees."""
    jk_regions: Annotated[int, Field(ge=1)] = 16
    """Jackknife regions per cell."""
    min_sources: Annotated[float, Field(ge=0.0)] = 30.0
    """Smallest effective number of sources for a cell to be computed."""
    fit_model: Annotated[
        FitModelLike | None,
        BeforeValidator(_none_string),
        AfterValidator(_fit_model),
    ] = FitModel.BROKEN_POWER_LAW
    """Model fitted per cell, or 'none'."""
    plot_quantity: str | None = None
    """Quantity for --plot (default: the first fitted slope, else the SF)."""
    plot_bin: Annotated[int, Field(ge=0)] | None = None
    """Bin for per-bin quantities."""


def get_parser(parser: ArgumentParser | None = None) -> ArgumentParser:
    """Build (or extend) the argument parser."""
    if parser is None:
        parser = ArgumentParser(
            prog="structurefunction", description="Structure functions of sky data."
        )
    sub = parser.add_subparsers(dest="command")
    sf = sub.add_parser("sf", help="One structure function for the whole table")
    add_options_to_parser(sf, SFCommandOptions)
    add_options_to_parser(sf, StencilOptions)
    sky = sub.add_parser("skymap", help="Apodised structure functions per HEALPix cell")
    add_options_to_parser(sky, SkyMapCommandOptions)
    add_options_to_parser(sky, StencilOptions)
    return parser


def _column(table: Table, name: str) -> u.Quantity:
    col = table[name]
    return u.Quantity(col) if getattr(col, "unit", None) is not None else col


def _skymap_plot_choice(
    sky: SkyMapResult, quantity: str | None, bin_index: int | None
) -> tuple[str, int | None]:
    """Quantity (and bin) to plot: the first fitted slope, else the middle-bin SF."""
    if quantity is None:
        slopes = [name for name in sky.param_names if name.startswith("slope")]
        quantity = slopes[0] if slopes else "sf"
    if quantity in {"sf", "sf_err", "count", "separation"} and bin_index is None:
        bin_index = (sky.bin_edges.size - 1) // 2
    return quantity, bin_index


def _run_sf(opts: SFCommandOptions, stencil: StencilOptions) -> None:
    table = Table.read(opts.table)
    res = structure_function_from_table(
        table=table,
        value=opts.value,
        error=opts.error,
        lon=opts.lon,
        lat=opts.lat,
        frame=opts.frame,
        n_point=opts.n_point,
        bins=opts.bins,
        jk_regions=opts.jk_regions,
        error_method=opts.error_method,
        stencil=stencil,
        rng=opts.seed,
        progress=not opts.quiet,
    )
    write(res, opts.output, overwrite=opts.overwrite)
    if opts.plot is not None:
        from structurefunction.plotting import plot_sf

        plot_sf(res).savefig(opts.plot)
    if opts.plot_acf is not None:
        from structurefunction.plotting import plot_acf

        plot_acf(res).savefig(opts.plot_acf)


def _run_skymap(opts: SkyMapCommandOptions, stencil: StencilOptions) -> None:
    table = Table.read(opts.table)

    def angle(name: str) -> u.Quantity:
        c = _column(table, name)
        return c if isinstance(c, u.Quantity) else u.Quantity(c, u.deg)

    sky = structure_function_skymap(
        values=_column(table, opts.value),
        errors=None if opts.error is None else _column(table, opts.error),
        coords=SkyCoord(angle(opts.lon), angle(opts.lat), frame=opts.frame),
        nside=opts.nside,
        radius=opts.radius_deg * u.deg,
        bins=opts.bins,
        min_sep=None if opts.min_sep_deg is None else opts.min_sep_deg * u.deg,
        max_sep=None if opts.max_sep_deg is None else opts.max_sep_deg * u.deg,
        taper=opts.taper,
        n_point=opts.n_point,
        jk_regions=opts.jk_regions,
        min_sources=opts.min_sources,
        fit_model=opts.fit_model,
        stencil=stencil,
        rng=opts.seed,
        progress=not opts.quiet,
    )
    write(sky, opts.output, overwrite=opts.overwrite)
    if opts.plot is not None:
        from structurefunction.plotting import plot_skymap

        quantity, bin_index = _skymap_plot_choice(
            sky, opts.plot_quantity, opts.plot_bin
        )
        plot_skymap(sky, quantity, bin_index).savefig(opts.plot)


def cli(args: Namespace | None = None) -> None:
    """Run the command-line interface.

    Raises:
        pydantic.ValidationError: If the options are invalid.
    """
    if args is None:
        parser = get_parser()
        args = parser.parse_args()
        if args.command is None:
            parser.print_help()
            return
    stencil = create_options_from_parser(args, StencilOptions)
    opts: SFCommandOptions | SkyMapCommandOptions
    if args.command == "sf":
        opts = create_options_from_parser(args, SFCommandOptions)
    else:
        opts = create_options_from_parser(args, SkyMapCommandOptions)
    logging.basicConfig(
        level=logging.WARNING if opts.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if isinstance(opts, SFCommandOptions):
        _run_sf(opts, stencil)
    else:
        _run_skymap(opts, stencil)


if __name__ == "__main__":
    cli()

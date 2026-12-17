"""Legendre sums linking angular power spectra to structure functions.

With ``q_l(t) = 1 - P_l(cos t)``, a homogeneous field on the sphere has

    SF2(t) = sum_l (2 l + 1) / (2 pi) C_l q_l(t)
    SF3(t) = sum_l (2 l + 1) / (2 pi) C_l [4 q_l(t) - q_l(2 t)].

Both follow from the correlation function ``C(t) = sum_l (2 l + 1) / (4 pi) C_l
P_l(cos t)``, by expanding the squares: ``SF2 = 2 C(0) - 2 C(t)`` and
``SF3 = 6 C(0) - 8 C(t) + 2 C(2 t)``. Other implementations of ``C(t)``:

* CAMB, ``cl2corr`` (temperature; its input includes ``l (l + 1) / 2 pi``):
  https://github.com/cmbant/CAMB/blob/1.6.0/camb/correlations.py#L103
* CCL, ``ccl_tracer_corr_legendre``:
  https://github.com/LSSTDESC/CCL/blob/v3.2.1/src/ccl_correlation.c#L300
"""

from __future__ import annotations

import math

import numba
import numpy as np

from structurefunction.types import FloatArray, IntArray


@numba.njit(cache=True, parallel=True)
def legendre_band_sums(
    separation: FloatArray, shape: FloatArray, edges: IntArray, n_point: int
) -> FloatArray:
    """Structure function produced by each band of multipoles.

    ``q_l`` is stepped directly, through its increments, because
    ``1 - P_l(cos t)`` loses all precision at small separations. This is the
    recurrence of SciPy's ``eval_legendre_l`` (``d`` there is ``-step`` here),
    https://github.com/scipy/scipy/blob/v1.18.1/scipy/special/orthogonal_eval.pxd#L335,
    which rearranges DLMF 18.9.1 (https://dlmf.nist.gov/18.9.E1).

    Args:
        separation: Separations in radians.
        shape: ``C_l`` at every multipole from 0 to ``edges[-1] - 1``.
        edges: Band ``b`` holds ``edges[b] <= l < edges[b + 1]``; ``edges[0] >= 1``.
        n_point: Stencil size, 2 or 3.

    Returns:
        Array of shape ``(separation, band)``.
    """
    n_bands = edges.size - 1
    out = np.zeros((separation.size, n_bands))
    for row in numba.prange(separation.size):
        # 1 - cos(t) at the separation and at twice it.
        versine = 2.0 * math.sin(0.5 * separation[row]) ** 2
        versine_2 = 2.0 * math.sin(separation[row]) ** 2
        q, step = versine, versine
        q_2, step_2 = versine_2, versine_2
        ell = 1
        for band in range(n_bands):
            total = 0.0
            while ell < edges[band + 1]:
                if ell >= edges[band]:
                    term = q if n_point == 2 else 4.0 * q - q_2
                    total += (2 * ell + 1) * shape[ell] * term
                step = (ell * step + (2 * ell + 1) * versine * (1.0 - q)) / (ell + 1)
                step_2 = (ell * step_2 + (2 * ell + 1) * versine_2 * (1.0 - q_2)) / (
                    ell + 1
                )
                q += step
                q_2 += step_2
                ell += 1
            out[row, band] = total / (2.0 * math.pi)
    return out

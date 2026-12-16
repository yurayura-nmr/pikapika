"""Two-site CPMG models. Equations and references: docs/models.md.

All functions take `inv_tcp` = 1/tcp = 2 * nu_CPMG (1/s). `dw` is given at the base
field and scaled by `field_ratio` = B0 / base B0.
"""
from __future__ import annotations

import numpy as np

try:  # optional speed-up
    from ._fast import richards_kernel, richards_rows
except ImportError:  # numba is not installed
    richards_kernel = richards_rows = None


def const(inv_tcp, field_ratio, r20):
    return np.broadcast_to(r20, np.shape(inv_tcp)).astype(float)


def meiboom(inv_tcp, field_ratio, kex, pdw, r20):
    """Luz-Meiboom fast exchange. pdw = pa*pb*dw^2 at the base field."""
    x = 0.5 * kex / np.asarray(inv_tcp, float)
    return r20 + pdw * np.square(field_ratio) / kex * (1 - np.tanh(x) / x)


def _richards_numpy(inv_tcp, field_ratio, dw, kex, papb, r20):
    """Carver-Richards two-site exchange (reference)."""
    inv_tcp = np.asarray(inv_tcp, float)
    dwf = dw * np.asarray(field_ratio, float)
    psi = kex**2 - dwf**2
    zeta = 2 * dwf * kex * np.sqrt(1 - 4 * papb)  # sign does not affect the result
    norm = np.hypot(psi, zeta)
    ratio = (kex**2 + dwf**2) / norm
    d_plus, d_minus = 0.5 * (ratio + 1), 0.5 * (ratio - 1)
    # the smaller of (norm +- psi)/2 by division: subtracting two nearly equal numbers loses precision
    big = 0.5 * (norm + np.abs(psi))
    small = zeta**2 / (4 * big)
    eta_plus = np.sqrt(np.where(psi >= 0, big, small)) / inv_tcp
    eta_minus = np.sqrt(np.where(psi >= 0, small, big)) / inv_tcp
    large = eta_plus > 700  # cosh would overflow
    arg = d_plus * np.cosh(np.where(large, 0, eta_plus)) - d_minus * np.cos(eta_minus)
    acosh = np.where(large, eta_plus + np.log(d_plus), np.arccosh(np.maximum(arg, 1)))
    return r20 + 0.5 * (kex - inv_tcp * acosh)


def richards_many(inv_tcp, field_ratio, dw, kex, papb, r20):
    """Carver-Richards for many parameter sets at once: (rows, points) data, parameters as (rows, 1)."""
    if richards_rows is None:
        return _richards_numpy(inv_tcp, field_ratio, dw, kex, papb, r20)
    x, ratio, base = (np.ascontiguousarray(a, float) for a in np.broadcast_arrays(inv_tcp, field_ratio, r20))
    return richards_rows(x, ratio, base, dw[:, 0], kex[:, 0], papb[:, 0])


def _flat(a) -> bool:
    return isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype == np.float64 and a.flags.c_contiguous and a.flags.writeable


def _points(x, ratio, r20):
    """Flat contiguous arrays of the three per-point arguments of a kernel, and the shape of the result."""
    # what the fit engine passes is already flat: skip the broadcasting, it costs a fifth of a small call
    if _flat(x) and _flat(ratio) and _flat(r20) and x.shape == ratio.shape == r20.shape:
        return x, ratio, r20, x.shape
    arrays = np.broadcast_arrays(*(np.asarray(a, float) for a in (x, ratio, r20)))
    return *(np.ascontiguousarray(a.ravel()) for a in arrays), arrays[0].shape


def richards(inv_tcp, field_ratio, dw, kex, papb, r20):
    """Carver-Richards two-site exchange. Uses the compiled kernel if numba is installed, else numpy."""
    if richards_kernel is None:
        return _richards_numpy(inv_tcp, field_ratio, dw, kex, papb, r20)
    x, ratio, base, shape = _points(inv_tcp, field_ratio, r20)
    return richards_kernel(x, ratio, base, float(dw), float(kex), float(papb)).reshape(shape)


# FUNCTION name -> (model, parameter names before R20, in argument order).
# Match by name: input formats order the Meiboom parameters differently.
MODELS = {
    "CPMG_CONST": (const, ()),
    "CPMG_MEIBOOM": (meiboom, ("KEX", "PDW")),
    "CPMG_RICHARDS": (richards, ("DW", "KEX", "PAPB")),
}

# Hard limits applied during fitting.
BOUNDS = {
    "CPMG_CONST": {"R20": (0.01, 100.0)},
    "CPMG_MEIBOOM": {"KEX": (0.1, 12000.0), "PDW": (1e-30, 3.6e7), "R20": (0.1, 100.0)},
    "CPMG_RICHARDS": {
        "DW": (1.0, 12000.0),
        "KEX": (1.0, 12000.0),
        "PAPB": (0.001, 0.249),
        "R20": (0.1, 100.0),
    },
}

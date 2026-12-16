"""Two-state R1rho: the Miloushev-Palmer 2005 approximation and the numerical Bloch-McConnell treatment.

dw is in rad/s at the base field, kex in 1/s; offsets and spin-lock strengths w1 are in Hz; tau in s.
Conventions and equations: docs/models.md.
"""
from __future__ import annotations

import numpy as np

try:  # optional speed-up
    from ._fast import r1rho_kernel
except ImportError:  # numba is not installed
    r1rho_kernel = None


def _exchange(w1, kex, pb, dw, offset_mean, offset_a, offset_b, sin2theta):
    """Rex of the general two-site expression of Miloushev and Palmer (2005), before its sin^2(theta) factor.

    Offsets (rad/s) are those of state A, state B and the population average from the carrier; each gives
    an effective field squared, omega^2 = offset^2 + w1^2.
    """
    pa = 1 - pb
    eff_mean, eff_a, eff_b = (offset**2 + w1**2 for offset in (offset_mean, offset_a, offset_b))
    numerator = pa * pb * dw**2 * kex
    correction = 1 + 2 * kex**2 * (pa * eff_a + pb * eff_b) / (eff_a * eff_b + eff_mean * kex**2)
    return numerator / (eff_a * eff_b / eff_mean + kex**2 - sin2theta * pa * pb * dw**2 * correction)


def palmer05_on(w1, field, tau, dw, kex, pb, r20):
    w1 = np.asarray(w1, float) * 2 * np.pi
    shift = dw * np.asarray(field, float)
    average = -pb * kex**2 * shift / (kex**2 + shift**2)  # average-offset approximation
    return r20 + _exchange(w1, kex, pb, shift, average, 0.0, shift, 1.0)


def palmer05_off(offset, field, w1, tau, dw, kex, pb, r20, r1):
    offset = np.asarray(offset, float) * 2 * np.pi
    w1 = np.asarray(w1, float) * 2 * np.pi
    shift = dw * np.asarray(field, float)
    carrier = offset - pb * shift  # from the average resonance
    offset_a, offset_b = -pb * shift - carrier, (1 - pb) * shift - carrier
    sin2theta = np.sin(np.arctan2(w1, -carrier)) ** 2
    rex = _exchange(w1, kex, pb, shift, carrier, offset_a, offset_b, sin2theta)
    return r1 * (1 - sin2theta) + (r20 + rex) * sin2theta


def _matrix(w_sl, field, w1, tau, dw, kex, pb, r20, r1):
    """-ln(remaining spin-locked magnetization)/tau; basis Mx_a Mx_b My_a My_b Mz_a Mz_b.

    Uses the compiled kernel if numba is installed, else the numpy reference.
    """
    arrays = np.broadcast_arrays(w_sl, field, w1, tau, r20, r1)
    if r1rho_kernel is None:
        return _matrix_numpy(*arrays, dw, kex, pb)
    flat = [np.ascontiguousarray(a, float).ravel() for a in arrays]
    return r1rho_kernel(*flat, float(dw), float(kex), float(pb)).reshape(arrays[0].shape)


def _matrix_numpy(w_sl, field, w1, tau, r20, r1, dw, kex, pb):
    pa = 1 - pb
    kab, kba = kex * pb, kex * pa
    dwf = dw * field
    w_a = -pb * kex**2 * dwf / (kex**2 + dwf**2)
    d_a, d_b = w_a - w_sl, dwf + w_a - w_sl
    tilt = np.pi / 2 + np.arctan(w_sl / w1)
    n = len(w1)
    m = np.zeros((n, 6, 6))
    for a, rate in ((0, r20), (2, r20), (4, r1)):  # relaxation and exchange within x, y, z
        m[:, a, a], m[:, a + 1, a + 1] = -rate - kab, -rate - kba
        m[:, a, a + 1], m[:, a + 1, a] = kba, kab
    for s, d in ((0, d_a), (1, d_b)):  # precession and spin lock per state
        m[:, s, s + 2], m[:, s + 2, s] = -d, d
        m[:, s + 2, s + 4], m[:, s + 4, s + 2] = -w1, w1
    start = np.zeros((n, 6))
    start[:, 0], start[:, 1] = pa * np.sin(tilt), pb * np.sin(tilt)
    start[:, 4], start[:, 5] = pa * np.cos(tilt), pb * np.cos(tilt)
    values, vectors = np.linalg.eig(m)
    weights = np.linalg.solve(vectors, start[..., None].astype(complex))[..., 0]
    end = np.einsum("nij,nj->ni", vectors, np.exp(values * tau[:, None]) * weights).real
    left = (np.sin(tilt) * end[:, 0] + np.cos(tilt) * end[:, 4]) / pa
    return -np.log(np.maximum(left, 1e-300)) / tau


def matrix_on(w1, field, tau, dw, kex, pb, r20):
    w1 = np.asarray(w1, float) * 2 * np.pi
    return _matrix(0.0, field, w1, tau, dw, kex, pb, r20, 0.0)


def matrix_off(offset, field, w1, tau, dw, kex, pb, r20, r1):
    offset = np.asarray(offset, float) * 2 * np.pi
    w1 = np.asarray(w1, float) * 2 * np.pi
    return _matrix(offset, field, w1, tau, dw, kex, pb, r20, r1)

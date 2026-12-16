"""Optional compiled kernels (Numba). The numpy versions in cpmg.py are the reference."""
import numpy as np
from numba import njit


@njit(cache=True)
def richards_kernel(inv_tcp, ratio, r20, dw, kex, papb):
    """Same arithmetic as cpmg._richards_numpy, one point at a time."""
    out = np.empty(inv_tcp.size)
    root = np.sqrt(1 - 4 * papb)
    for i in range(inv_tcp.size):
        dwf = dw * ratio[i]
        psi = kex**2 - dwf**2
        zeta = 2 * dwf * kex * root
        norm = np.hypot(psi, zeta)
        share = (kex**2 + dwf**2) / norm
        d_plus = 0.5 * (share + 1)
        d_minus = 0.5 * (share - 1)
        big = 0.5 * (norm + abs(psi))  # the smaller one by division, as in cpmg._richards_numpy
        small = zeta**2 / (4 * big)
        eta_plus = np.sqrt(big if psi >= 0 else small) / inv_tcp[i]
        eta_minus = np.sqrt(small if psi >= 0 else big) / inv_tcp[i]
        if eta_plus > 700:  # cosh would overflow
            value = eta_plus + np.log(d_plus)
        else:
            value = np.arccosh(max(d_plus * np.cosh(eta_plus) - d_minus * np.cos(eta_minus), 1.0))
        out[i] = r20[i] + 0.5 * (kex - inv_tcp[i] * value)
    return out


@njit(cache=True)
def richards_rows(inv_tcp, ratio, r20, dw, kex, papb):
    """richards_kernel for many parameter sets: (rows, points) arrays and one value per row."""
    out = np.empty_like(inv_tcp)
    for row in range(inv_tcp.shape[0]):
        out[row] = richards_kernel(inv_tcp[row], ratio[row], r20[row], dw[row], kex[row], papb[row])
    return out


@njit(cache=True)
def _matmul6(a, b, out):
    for i in range(6):
        for j in range(6):
            s = 0.0
            for k in range(6):
                s += a[i, k] * b[k, j]
            out[i, j] = s


@njit(cache=True)
def r1rho_kernel(w_sl, field, w1, tau, r20, r1, dw, kex, pb):
    """Same model as r1rho._matrix_numpy; the matrix exponential by scaling, Taylor series and squaring."""
    out = np.empty(w1.size)
    m = np.zeros((6, 6))
    power, term, total = np.empty((6, 6)), np.empty((6, 6)), np.empty((6, 6))
    pa = 1 - pb
    kab, kba = kex * pb, kex * pa
    for p in range(w1.size):
        dwf = dw * field[p]
        w_a = -pb * kex**2 * dwf / (kex**2 + dwf**2)
        d_a, d_b = w_a - w_sl[p], dwf + w_a - w_sl[p]
        m[:] = 0.0
        for a, rate in ((0, r20[p]), (2, r20[p]), (4, r1[p])):
            m[a, a], m[a + 1, a + 1] = -rate - kab, -rate - kba
            m[a, a + 1], m[a + 1, a] = kba, kab
        for s, d in ((0, d_a), (1, d_b)):
            m[s, s + 2], m[s + 2, s] = -d, d
            m[s + 2, s + 4], m[s + 4, s + 2] = -w1[p], w1[p]
        norm = 0.0
        for i in range(6):
            norm = max(norm, np.sum(np.abs(m[i])) * tau[p])
        squarings = int(np.ceil(np.log2(norm / 0.5))) if 0.5 < norm < 1e12 else 0
        step = tau[p] / 2.0**squarings
        total[:] = 0.0
        term[:] = 0.0
        for i in range(6):
            total[i, i] = term[i, i] = 1.0
        for order in range(1, 13):
            _matmul6(term, m, power)
            term[:] = power * (step / order)
            total += term
        for _ in range(squarings):
            _matmul6(total, total, power)
            total[:] = power
        tilt = np.pi / 2 + np.arctan(w_sl[p] / w1[p])
        s_t, c_t = np.sin(tilt), np.cos(tilt)
        x = total[0, 0] * pa * s_t + total[0, 1] * pb * s_t + total[0, 4] * pa * c_t + total[0, 5] * pb * c_t
        z = total[4, 0] * pa * s_t + total[4, 1] * pb * s_t + total[4, 4] * pa * c_t + total[4, 5] * pb * c_t
        out[p] = -np.log(max((s_t * x + c_t * z) / pa, 1e-300)) / tau[p]
    return out

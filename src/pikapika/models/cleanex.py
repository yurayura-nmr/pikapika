"""CLEANEX-PM amide-water exchange build-up."""
import numpy as np


def cleanex(tm, k, r1a, r1b):
    """I(tm) = k / (r1a - r1b + k) * (exp(-r1b*tm) - exp(-(r1a + k)*tm)), tm in s, rates in 1/s.

    If k < r1b, the triple (k, r1b - k, r1a + k) gives exactly the same curve, so the data
    alone cannot choose between the two.
    """
    tm = np.asarray(tm, float)
    d = r1a - r1b + k
    # -expm1(-d*tm)/d stays accurate as d -> 0, where its limit is tm
    safe = np.where(d == 0, 1.0, d)
    ratio = np.where(d == 0, tm, -np.expm1(-d * tm) / safe)
    return k * np.exp(-r1b * tm) * ratio

"""Weighted least-squares fit of a single curve, from one starting point."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class CurveFit:
    params: np.ndarray
    errors: np.ndarray | None  # 1 sigma from the covariance; None if it is singular
    chi2: float
    success: bool


def fit_curve(model, x, y, sigma, p0, bounds=(-np.inf, np.inf)) -> CurveFit:
    """Fit y = model(x, *params). Errors assume `sigma` is the true noise level."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    res = least_squares(
        lambda p: (model(x, *p) - y) / sigma, p0, bounds=bounds, x_scale="jac",
        ftol=1e-12, xtol=1e-12, gtol=1e-12,
    )
    _, s, vt = np.linalg.svd(res.jac, full_matrices=False)
    errors = None
    if len(s) == len(res.x) and s[-1] > s[0] * 1e-10:
        errors = np.sqrt(np.sum((vt.T / s) ** 2, axis=1))
    return CurveFit(res.x, errors, float(np.sum(res.fun**2)), bool(res.success))

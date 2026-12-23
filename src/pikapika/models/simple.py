"""Simple curves of one variable x: relaxation delays, gradient strengths and the like. Equations: docs/models.md."""
from __future__ import annotations

import numpy as np


def _exp(v):
    return np.exp(np.clip(v, -700.0, 700.0))  # stay finite when a trial step overshoots


def const(x, c):
    return np.full_like(np.asarray(x, float), c)


def linear(x, a, b):
    return a + b * np.asarray(x, float)


def parabola(x, a, b, c):
    """a + b x + c x^2. Give x relative to a reference (for example T - 298 K): then a is the value at the reference, b the
    slope there and 2c the curvature, and the three parameters hardly depend on each other."""
    x = np.asarray(x, float)
    return a + b * x + c * x * x


def exp2(x, a, b):
    return a * _exp(b * np.asarray(x, float))


def exp3(x, a, b, c):
    return a * _exp(b * np.asarray(x, float)) + c


def gauss(x, a, b):
    return a * _exp(-b * np.square(x, dtype=float))


def gauss2(x, a, b, c, d):
    return gauss(x, a, b) + gauss(x, c, d)


# FUNCTION name -> (model, parameter names in argument order)
MODELS = {
    "CONST": (const, ("C",)),
    "LINEAR": (linear, ("A", "B")),
    "PARABOLA": (parabola, ("A", "B", "C")),
    "EXP2": (exp2, ("A", "B")),
    "EXP3": (exp3, ("A", "B", "C")),
    "GAUSS": (gauss, ("A", "B")),
    "GAUSS2": (gauss2, ("A", "B", "C", "D")),
}

_AMPLITUDE, _RATE = (-1e9, 1e9), (-1e6, 1e6)
# Hard limits applied during fitting.
BOUNDS = {
    name: {p: _RATE if p in ("B", "D") else _AMPLITUDE for p in params} for name, (_, params) in MODELS.items()
}
BOUNDS["LINEAR"] = {"A": _AMPLITUDE, "B": _RATE}
BOUNDS["PARABOLA"] = {"A": _AMPLITUDE, "B": _RATE, "C": _RATE}

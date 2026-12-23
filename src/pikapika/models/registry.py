"""All models by their FUNCTION name in an input file.

A model is called as model(*data columns, *shared parameters, *per-index parameters). Shared parameters belong to a
whole set. Per-index ones (R20, R1, a peak's shift change, a series' starting intensity) are chosen by each data
point's condition index: `digits` says how many leading index digits name the parameter (None = all).
CPMG data columns are (inv_tcp, field_ratio).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import cpmg, r1rho, simple, titration
from .cleanex import cleanex


@dataclass(frozen=True)
class Spec:
    model: Callable
    shared: tuple[str, ...]
    bounds: dict  # hard limits by parameter name
    per_index: tuple[tuple[str, int | None], ...] = ()


def _specs() -> dict[str, Spec]:
    out = {}
    for name, (model, shared) in cpmg.MODELS.items():
        out[name] = Spec(model, shared, cpmg.BOUNDS[name], (("R20", None),))
    for name, (model, shared) in simple.MODELS.items():
        out[name] = Spec(model, shared, simple.BOUNDS[name])
    for name, (model, shared) in titration.MODELS.items():
        out[name] = Spec(model, shared, titration.BOUNDS[name], (("DD", 1),))

    out["CLEANEX"] = Spec(cleanex, ("K", "R1A", "R1B"), {"K": (0.0, 2500.0), "R1A": (0.0, 100.0), "R1B": (0.0, 100.0)})
    exchange = {"DW": (-1e5, 1e5), "KEX": (1.0, 8e4), "PB": (0.001, 0.5), "R20": (0.1, 100.0), "R1": (0.01, 100.0)}
    shared = ("DW", "KEX", "PB")
    r20, r1 = ("R20", 1), ("R1", 1)
    out["R1RHO_PALMER05_ON"] = Spec(r1rho.palmer05_on, shared, exchange, (r20,))
    out["R1RHO_PALMER05_OFF"] = Spec(r1rho.palmer05_off, shared, exchange, (r20, r1))
    out["R1RHO_MATRIX_ON"] = Spec(r1rho.matrix_on, shared, exchange, (r20,))
    out["R1RHO_MATRIX_OFF"] = Spec(r1rho.matrix_off, shared, exchange, (r20, r1))
    return out


MODELS = _specs()
# what people see; the keys are the words an input file uses
TITLES = {
    "CPMG_CONST": "CPMG, no exchange",
    "CPMG_MEIBOOM": "CPMG, two states, fast exchange (Luz-Meiboom)",
    "CPMG_RICHARDS": "CPMG, two states (Carver-Richards)",
    "CONST": "Constant",
    "LINEAR": "Straight line",
    "PARABOLA": "Parabola",
    "EXP2": "Exponential",
    "EXP3": "Exponential with offset",
    "GAUSS": "Gaussian",
    "GAUSS2": "Sum of two Gaussians",
    "TITR_CLASSIC2": "Titration, fast exchange",
    "CLEANEX": "CLEANEX-PM water exchange",
    "R1RHO_PALMER05_ON": "R1rho on resonance (Miloushev-Palmer)",
    "R1RHO_PALMER05_OFF": "R1rho off resonance (Miloushev-Palmer)",
    "R1RHO_MATRIX_ON": "R1rho on resonance (Bloch-McConnell)",
    "R1RHO_MATRIX_OFF": "R1rho off resonance (Bloch-McConnell)",
}
# CPMG: the per-index parameter only shifts the curve, so its derivative is exact
ADDITIVE = frozenset(cpmg.MODELS)
# smallest size a parameter is assumed to have when choosing the derivative step (default 1e-3)
FLOORS = titration.FLOORS


def parameter_names(function: str, points) -> list[list[str]]:
    """For each per-index parameter of the function, the name used by every point."""
    return [[name + "_" + "_".join(p.index[:digits]) for p in points] for name, digits in MODELS[function].per_index]


def values_for(function: str, params: dict, points):
    """Shared and per-index parameter values of a set for these points, from {name as written: value}."""
    spec = MODELS[function]
    per = {n for n, _ in spec.per_index}
    upper = {k.upper(): v for k, v in params.items()}
    # shared names may carry a condition suffix, e.g. KEX_0
    by_base = {k.split("_")[0]: v for k, v in upper.items() if k.split("_")[0] not in per}
    shared = [by_base[n] for n in spec.shared]
    per_index = [np.array([upper[n] for n in row]) for row in parameter_names(function, points)]
    return shared, per_index


def evaluate(function: str, columns, shared, per_index=()):
    return MODELS[function].model(*columns, *shared, *per_index)

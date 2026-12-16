"""What to draw for a fitted data set: points per series and the model curve through them. No plotting library."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..io.inputfile import InputFile, Point
from ..models.registry import evaluate, values_for
from ..schemas.fit import FitResult


@dataclass
class Series:
    label: str
    x: np.ndarray
    y: np.ndarray
    err: np.ndarray | None  # None: the input has no errors
    residual: np.ndarray  # (data - model) / error, or data - model without errors
    curve_x: np.ndarray
    curve_y: np.ndarray


@dataclass(frozen=True)
class Axes:
    x_label: str
    y_label: str
    x: object  # point -> abscissa
    group: object  # point -> key of the series it belongs to
    label: object  # point -> legend text ("" if there is only ever one series)


def _first(p: Point) -> float:
    return p.columns[0]


def _field(p: Point) -> str:
    return f"field x{p.columns[1]:.3g}"


def _join(*parts: str) -> str:
    return ", ".join(part for part in parts if part)




def axes_for(function: str, fields: bool = True, base_mhz: float | None = None) -> Axes:
    """`fields`: the input has more than one static field, so legends should name it. `base_mhz`: the
    spectrometer frequency of field ratio 1 (the input does not hold it), to name fields in MHz."""
    named = (lambda p: f"{p.columns[1] * base_mhz:.0f} MHz") if base_mhz else _field
    field = named if fields else (lambda p: "")
    if function.startswith("CPMG"):
        return Axes("CPMG frequency (Hz)", "R2eff (1/s)", lambda p: p.columns[0] / 2,
                    lambda p: (p.columns[1], p.index), field)
    if function.startswith("R1RHO"):
        y = "R1rho (1/s)"
        if function.endswith("_ON"):
            return Axes("spin-lock strength (Hz)", y, _first, lambda p: (p.columns[1], p.index), field)
        return Axes("offset (Hz)", y, _first, lambda p: (p.columns[1], p.columns[2], p.index),
                    lambda p: _join(field(p), f"w1 {p.columns[2]:g} Hz"))
    if function == "TITR_CLASSIC2":
        return Axes("ligand / protein", "shift change (ppm)", lambda p: p.columns[0] / p.columns[1],
                    lambda p: p.index, lambda p: f"nucleus {p.columns[2]:g}")
    x_label, y_label = {"CLEANEX": ("mixing time (s)", "I / I0")}.get(
        function, ("x", "y"))
    return Axes(x_label, y_label, _first, lambda p: (), lambda p: "")


def series_of(doc: InputFile, result: FitResult, name: str, samples: int = 200,
              base_mhz: float | None = None) -> list[Series]:
    """The series of one data set, in the order they first appear in the input."""
    fields = doc.function.startswith(("CPMG", "R1RHO")) and len(
        {p.columns[1] for points in doc.sets.values() for p in points}) > 1
    axes = axes_for(doc.function, fields, base_mhz)
    params = result.sets[name].params
    groups: dict = {}
    for point in doc.sets[name]:
        groups.setdefault(axes.group(point), []).append(point)

    def model(points, columns):
        shared, per_index = values_for(doc.function, params, points)
        return evaluate(doc.function, columns, shared, per_index)

    out = []
    for points in groups.values():
        points = sorted(points, key=axes.x)
        columns = [np.array(c) for c in zip(*(p.columns for p in points), strict=True)]
        x = np.array([axes.x(p) for p in points])
        y = np.array([p.y for p in points])
        err = np.array([p.err for p in points]) if doc.weighted else None
        residual = y - model(points, columns)
        if err is not None:
            residual = residual / err
        # the curve: every data column interpolated against the abscissa (titrations change both concentrations)
        unique, first = np.unique(x, return_index=True)
        grid = np.linspace(unique[0], unique[-1], samples)
        dense = [np.interp(grid, unique, c[first]) for c in columns]
        curve = model([points[0]] * samples, dense)
        out.append(Series(axes.label(points[0]), x, y, err, residual, grid,
                          np.broadcast_to(curve, grid.shape).copy()))
    return out


SERIES_PER_PANEL = 3  # more colors cannot all be told apart


def panel_size(function: str) -> int:
    return SERIES_PER_PANEL


def panels(function: str, series: list[Series]) -> list[list[Series]]:
    size = panel_size(function)
    return [series[i:i + size] for i in range(0, len(series), size)]

"""A rough first peak list from one 2D plane, for when there is none yet.

The rule is plain and everything it used is returned: the noise is 1.4826 times the median absolute deviation of all
points (peaks hardly change it), the threshold is `sigma` times the noise, and a peak is a point above the threshold
that is the highest of its 3 x 3 neighbours. Its position is refined by a parabola through the maximum and its two
neighbours along each axis. Only positive peaks are picked. Overlapped or weak peaks, noise spikes and artefacts will
be wrong: a picker trades noise peaks against missed weak ones, and the threshold is a decision, not a fact. Look at the
picks before the fit.

The peaks are not assigned. They are named "?001", "?002", ... in order of decreasing intensity: the "?" says that the
name is a placeholder, and renaming a peak in the list later is all that is needed to assign it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spectra import Axis, read_nv


@dataclass(frozen=True)
class Pick:
    name: str
    x_ppm: float  # direct dimension
    y_ppm: float
    height: float


def noise_of(data: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(data - np.median(data))))


def _refine(left: float, centre: float, right: float) -> float:
    """Offset (-0.5..0.5 points) of the top of the parabola through three equidistant points."""
    denominator = left - 2 * centre + right
    return 0.0 if denominator == 0 else float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))


def pick(data: np.ndarray, x: Axis, y: Axis, sigma: float = 8.0) -> tuple[list[Pick], dict]:
    """Positive peaks of data[y, x] above sigma x noise, strongest first, and what was used."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive number")
    noise = noise_of(data)
    if not np.isfinite(noise):
        raise ValueError("the plane contains values that are not numbers (nan or inf)")
    if noise == 0:
        raise ValueError("the plane has no noise (a constant background): there is nothing to compare a peak with")
    threshold = sigma * noise
    padded = np.pad(data, 1, constant_values=-np.inf)
    rows, cols = data.shape
    top = np.ones(data.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                neighbour = padded[1 + dy:1 + dy + rows, 1 + dx:1 + dx + cols]
                # ties: the neighbour before this point (in reading order) wins, so a flat top gives one peak
                top &= data > neighbour if (dy, dx) < (0, 0) else data >= neighbour
    found = np.argwhere(top & (data >= threshold))
    found = found[np.argsort(-data[found[:, 0], found[:, 1]], kind="stable")]
    picks = []
    for n, (r, c) in enumerate(found, 1):
        dx = _refine(data[r, c - 1], data[r, c], data[r, c + 1]) if 0 < c < cols - 1 else 0.0
        dy = _refine(data[r - 1, c], data[r, c], data[r + 1, c]) if 0 < r < rows - 1 else 0.0
        picks.append(Pick(f"?{n:03d}", float(x.ppm(c + dx)), float(y.ppm(r + dy)), float(data[r, c])))
    return picks, {"noise": noise, "threshold": threshold, "sigma": sigma, "peaks": len(picks)}


def pick_file(plane: Path, sigma: float = 8.0) -> tuple[list[Pick], dict, Axis, Axis]:
    data, x, y = read_nv(plane)
    picks, info = pick(data, x, y, sigma)
    return picks, info, x, y


def xpk_text(picks: list[Pick], plane_name: str, x: Axis, y: Axis) -> str:
    """An NMRView peak list that extract reads: labels "?001.HN" and "?001.N" (see the module text), plane x = 1H."""
    head = ("label dataset sw sf\nHN 15N\n"
            f"{plane_name}\n{x.sw:.3f} {y.sw:.3f}\n{x.sf:.4f} {y.sf:.4f}\n"
            " HN.L  HN.P  HN.W  HN.B  HN.E  HN.J  HN.U  15N.L  15N.P  15N.W  15N.B  15N.E  15N.J  15N.U  vol  int  stat  comment  flag0\n")
    rows = "".join(
        f"{i}  {{{p.name}.HN}}  {p.x_ppm:.4f}  0.05  0.05  ++  0.0  {{}}  {{{p.name}.N}}  {p.y_ppm:.4f}  0.5  0.5  ?  0.0  {{?}}  "
        f"{p.height:.6g} {p.height:.6g} 0 {{?}} 0\n" for i, p in enumerate(picks))
    return head + rows


def write_xpk(path: Path, picks: list[Pick], plane: Path, x: Axis, y: Axis) -> None:
    Path(path).write_text(xpk_text(picks, Path(plane).name, x, y), encoding="utf-8")


def grid(data: np.ndarray, x: Axis, y: Axis, rows: int = 160, cols: int = 320) -> dict:
    """The plane thinned to at most rows x cols for drawing contours: each cell keeps the highest (and lowest) value
    of the points it covers, so weak peaks do not disappear. ppm limits are those of the first and last cell centre."""
    fy, fx = -(-data.shape[0] // rows), -(-data.shape[1] // cols)
    ny, nx = -(-data.shape[0] // fy), -(-data.shape[1] // fx)
    padded = np.full((ny * fy, nx * fx), np.nan)
    padded[:data.shape[0], :data.shape[1]] = data
    cells = padded.reshape(ny, fy, nx, fx)
    high, low = np.nanmax(cells, axis=(1, 3)), np.nanmin(cells, axis=(1, 3))
    values = np.where(np.abs(high) >= np.abs(low), high, low)

    def centre(n: int, f: int, size: int) -> float:  # point index of a cell's centre
        return min(n * f + (f - 1) / 2, size - 1)

    return {"values": np.round(values, 3).tolist(),
            "x_ppm": [float(x.ppm(centre(0, fx, x.size))), float(x.ppm(centre(nx - 1, fx, x.size)))],
            "y_ppm": [float(y.ppm(centre(0, fy, y.size))), float(y.ppm(centre(ny - 1, fy, y.size)))]}

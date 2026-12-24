"""Where a CPMG data point came from: the peak in the spectrum plane whose intensity gave it.

A spectra folder holds the planes (NMRView .nv), the peak list and the list file `list.in` (see extract.py); the
peaks are integrated when it is opened. R2eff = -ln(I / I0) / T with I0 the mean of the reference planes (T = 0). A
data point is matched to a plane by residue, 1/tcp and that value. For CLEANEX-PM it is matched by residue and mixing
time.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

_NV_MAGIC = 874032077


@dataclass(frozen=True)
class Axis:
    size: int
    block: int
    sf: float  # MHz
    sw: float  # Hz
    ref_point: float
    ref_ppm: float

    def ppm(self, point):
        return self.ref_ppm - (np.asarray(point) - self.ref_point) * self.sw / (self.size * self.sf)

    def point(self, ppm: float) -> int:
        return round(self.ref_point - (ppm - self.ref_ppm) * self.size * self.sf / self.sw)


def read_nv(path: Path) -> tuple[np.ndarray, Axis, Axis]:
    """A 2D NMRView file as data[y, x] (x: direct dimension) and its axes."""
    raw = Path(path).read_bytes()
    if len(raw) < 2048 or struct.unpack_from("<i", raw)[0] != _NV_MAGIC:
        raise ValueError(f"{Path(path).name} is not a little-endian NMRView file")
    header, ndim = struct.unpack_from("<i", raw, 12)[0], struct.unpack_from("<i", raw, 24)[0]
    if ndim != 2:
        raise ValueError(f"{Path(path).name}: only 2D planes are supported")
    axes = []
    for d in range(2):
        size, block = struct.unpack_from("<2i", raw, 1024 + 128 * d)
        axes.append(Axis(size, block, *struct.unpack_from("<4f", raw, 1024 + 128 * d + 24)))
    x, y = axes
    nx, ny = -(-x.size // x.block), -(-y.size // y.block)  # blocks, x fastest within and between blocks
    if header + 4 * nx * ny * x.block * y.block > len(raw):
        raise ValueError(f"{Path(path).name} is incomplete: the file ends before the data do (copy or download interrupted?)")
    blocks = np.frombuffer(raw, "<f4", count=nx * ny * x.block * y.block, offset=header)
    data = blocks.reshape(ny, nx, y.block, x.block).transpose(0, 2, 1, 3).reshape(ny * y.block, nx * x.block)
    return data[: y.size, : x.size], x, y


@dataclass
class Plane:
    file: Path
    delay: float  # s; 0: reference
    inv_tcp: float
    peaks: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # label -> ppm x, ppm y, intensity


@lru_cache(maxsize=64)
def _load(path: str):
    data, x, y = read_nv(Path(path))
    noise = float(np.median(np.abs(data - np.median(data))) * 1.4826)
    return data, x, y, noise


def _residue(name: str) -> str:
    return re.sub(r"[-_ ]", ".", name).upper()


def _label(set_name: str, peaks) -> str:
    """The peak of a data set: the same name ("4-HN" and "4.HN"), else the one residue number it begins with.

    So a peak list that labels its peaks only by residue number ("4") serves the sets "4-HN" as well.
    """
    name = _residue(set_name)
    if name in peaks:
        return name
    number = re.match(r"\d+", name)
    same = [k for k in peaks if number and (m := re.match(r"\d+", k)) and m.group() == number.group()
            and (name == number.group() or k == number.group())]
    return same[0] if len(same) == 1 else name


class Spectra:
    """The planes of one or more folders (for example one per static field)."""

    def __init__(self, folders):
        # planes of one folder, half width of the integration box
        self.groups: list[tuple[list[Plane], int]] = []
        self.keep = None  # whatever must stay alive with the spectra (a temporary folder of uploaded planes)
        for path in map(Path, folders):
            listing = path / "list.in" if path.is_dir() else path
            if not listing.is_file():
                raise FileNotFoundError(f"no list file: {listing.resolve()}")
            from .extract import load

            series = load(listing)
            self.groups.append((series.planes, series.box))

    def why_not(self, set_name: str, inv_tcp: float, value: float, series=(), mixing: bool = False) -> str:
        """In words, why no spectrum was found for this data point (for the message in the page)."""
        if not self.groups or not any(planes for planes, _ in self.groups):
            return "no planes are loaded"
        for planes, _ in self.groups:
            missing = [p.file.name for p in planes if not Path(p.file).is_file()]
            if missing:
                return f"the plane file {missing[0]} is not there any more (the page keeps uploaded planes only while they are in use): load the planes again"
        labels = [list(planes[0].peaks) for planes, _ in self.groups if planes]
        label = _label(set_name, planes[0].peaks if planes else {})
        if not any(label in names for names in labels):
            known = ", ".join(labels[0][:4]) if labels and labels[0] else "none"
            return f"the peak list of the loaded planes has no peak called {label} (it has {known} ...): is the input made from these planes?"
        if mixing:
            return f"no plane with this mixing time ({inv_tcp:g} s) and a reference plane was found for {label}"
        curve = list(series) or [(inv_tcp, value)]
        worst = []
        for planes, _ in self.groups:
            refs = [p for p in planes if p.delay == 0 and label in p.peaks]
            if not refs:
                worst.append("no reference plane (T = 0) has this peak")
                continue
            i0 = np.mean([p.peaks[label][2] for p in refs])
            values = [(p, -np.log(p.peaks[label][2] / i0) / p.delay)
                      for p in planes if p.delay and label in p.peaks and p.peaks[label][2] > 0]
            near = [min((abs(r - y) for p, r in values if abs(p.inv_tcp - nu) < 0.5), default=np.inf) for nu, y in curve]
            finite = [d for d in near if np.isfinite(d)]
            if not finite:
                worst.append("no plane has the 1/tcp of this point")
            else:
                worst.append(f"the planes give R2,eff that differ from the input by {np.median(finite):.3g} s-1 (median), more than "
                             f"allowed ({0.05 + 2e-3 * abs(value):.3g})")
        return f"{label}: " + "; ".join(worst) + ". The input is probably not made from these planes (or the peak list changed since)."

    def reference_file(self) -> Path | None:
        """The first reference plane (T = 0, or mixing time 0) of the first field."""
        planes = self.groups[0][0] if self.groups else []
        return next((p.file for p in planes if p.delay == 0), None)

    def find(self, set_name: str, inv_tcp: float, value: float, series=()):
        """(plane, reference plane, box half width) whose intensities give this R2eff, or None.

        `series` is (1/tcp, R2eff) of all points of the same set and field. A folder is used only if the curve as a
        whole agrees with it, so that one field's planes are never shown for another; then small differences (a peak
        picked again after the input was written) do not lose a point.
        """
        curve = list(series) or [(inv_tcp, value)]
        best, best_fit = None, 0.05 + 2e-3 * abs(value)  # largest median difference still taken as the same data
        for planes, box in self.groups:
            label = _label(set_name, planes[0].peaks if planes else {})
            refs = [p for p in planes if p.delay == 0 and label in p.peaks]
            if not refs:
                continue
            i0 = np.mean([p.peaks[label][2] for p in refs])
            values = [(p, -np.log(p.peaks[label][2] / i0) / p.delay)
                      for p in planes if p.delay and label in p.peaks and p.peaks[label][2] > 0]

            def nearest(nu, y, values=values):
                same = [(abs(r - y), k) for k, (p, r) in enumerate(values) if abs(p.inv_tcp - nu) < 0.5]
                return min(same) if same else (np.inf, -1)

            fit = np.median([nearest(nu, y)[0] for nu, y in curve])
            deviation, k = nearest(inv_tcp, value)
            if fit <= best_fit and deviation <= 0.5:
                best, best_fit = (values[k][0], refs[0], box), fit
        return best

    def remeasure(self, set_name: str, inv_tcp: float, value: float, x_ppm: float, y_ppm: float, series=(),
                  mixing: bool = False) -> dict:
        """Measure the point's peak at another position of its plane: the old and the new intensity and data value.

        The data value is I / I0 for CLEANEX-PM and R2eff = -ln(I / I0) / T otherwise, I0 being the mean of the reference
        planes. Nothing is changed.
        """
        from .extract import _box_sum

        found = self.find_mixing(set_name, inv_tcp, value) if mixing else self.find(set_name, inv_tcp, value, series)
        if found is None:
            raise ValueError("no spectrum for this point")
        plane, _, box = found
        planes = next(group for group, _ in self.groups if plane in group)
        label = _label(set_name, plane.peaks)
        data, x, y, _ = _load(str(plane.file))
        new = _box_sum(data, x, y, x_ppm, y_ppm, box)
        if new is None:
            raise ValueError("that position is outside the spectrum")
        i0 = float(np.mean([p.peaks[label][2] for p in planes if p.delay == 0 and label in p.peaks]))
        old = plane.peaks[label][2]

        def as_value(intensity: float) -> float | None:
            if i0 <= 0 or intensity <= 0:
                return None
            return intensity / i0 if mixing else float(-np.log(intensity / i0) / plane.delay)

        return {"file": plane.file.name, "label": label, "x_ppm": x_ppm, "y_ppm": y_ppm, "intensity_old": old,
                "intensity_new": new, "value_old": as_value(old), "value_new": as_value(new)}

    def matches(self, set_names) -> tuple[list[str], list[str]]:
        """Which data sets have a peak in the peak list, and which do not."""
        known = [planes[0].peaks for planes, _ in self.groups if planes]
        found = [n for n in set_names if any(_label(n, peaks) in peaks for peaks in known)]
        return found, [n for n in set_names if n not in found]

    def find_mixing(self, set_name: str, mixing: float, value: float | None = None):
        """(plane, reference plane, box half width) of this residue's spectrum at this mixing time (s), or None.

        The reference is the plane listed with mixing time 0; without one, the plane of the shortest mixing time. If
        several planes have this mixing time, the one whose I / I0 (I0: mean of the references) is closest to `value`.
        """
        for planes, box in self.groups:
            label = _label(set_name, planes[0].peaks if planes else {})
            marked = [p for p in planes if p.inv_tcp == 0 and label in p.peaks]
            here = [p for p in marked if abs(p.delay - mixing) <= 1e-4 + 1e-3 * abs(mixing)]
            if here and (others := [p for p in marked if p not in here[:1]]):
                references = [p for p in others if p.delay == 0]
                if len(here) > 1 and value is not None and references:  # recorded more than once: the closest one
                    i0 = np.mean([p.peaks[label][2] for p in references])
                    here.sort(key=lambda p: abs(p.peaks[label][2] / i0 - value))
                reference = references[0] if references else min(others, key=lambda p: p.delay)
                return here[0], reference, box
        return None

    def peak(self, set_name: str, inv_tcp: float, value: float, series=(), window=(0.25, 2.0),
             mixing: bool = False) -> dict | None:
        """The region around the peak in the point's plane and in the reference plane, for drawing.

        With `mixing` (CLEANEX-PM) `inv_tcp` is the mixing time and `value` the point's I / I0.
        """
        found = self.find_mixing(set_name, inv_tcp, value) if mixing else self.find(set_name, inv_tcp, value, series)
        if found is None:
            return None
        plane, reference, box = found
        label = _label(set_name, plane.peaks)
        intensity = plane.peaks[label][2]
        views = []
        for p in (plane, reference):
            data, x, y, noise = _load(str(p.file))
            cx, cy = x.point(p.peaks[label][0]), y.point(p.peaks[label][1])
            hx = max(round(window[0] * x.size * x.sf / x.sw), 4)
            hy = max(round(window[1] * y.size * y.sf / y.sw), 4)
            x0, x1 = max(cx - hx, 0), min(cx + hx + 1, x.size)
            y0, y1 = max(cy - hy, 0), min(cy + hy + 1, y.size)
            others = [
                {"label": name, "col": x.point(a) - x0, "row": y.point(b) - y0}
                for name, (a, b, _) in p.peaks.items()
                if name != label and x0 <= x.point(a) < x1 and y0 <= y.point(b) < y1
            ]
            views.append({
                "file": p.file.name,
                "values": [[round(float(v)) for v in row] for row in data[y0:y1, x0:x1]],
                "noise": noise,
                "col": cx - x0, "row": cy - y0, "box": box,
                "x_ppm": [float(x.ppm(x0)), float(x.ppm(x1 - 1))],
                "y_ppm": [float(y.ppm(y0)), float(y.ppm(y1 - 1))],
                "snr": float(data[cy, cx] / noise) if noise else None,
                "others": others,
            })
        return {"label": label, "delay": plane.delay, "inv_tcp": plane.inv_tcp, "intensity": intensity,
                "plane": views[0], "reference": views[1]}

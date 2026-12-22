"""From spectra to a CPMG input file: peak list + planes -> intensities -> R2eff and errors -> pika.in.

The peak list is an NMRView .xpk file (peaks are picked elsewhere) and the planes are NMRView .nv files. Which plane
was recorded how is read from a text file with these lines ("#" starts a comment; other keywords are ignored):

    FIELD    70.957              # 15N frequency, MHz (default: read from the planes)
    BOXSIZE  1                   # half width of the box that is summed, points: 1 is 3x3 (default)
    TOLERANCE 0  0               # Hz, 1H and 15N: how far the maximum is looked for in each plane (default 0: not)
    PEAKLIST test.xpk                    # or "PEAKLIST auto 8": pick the first reference plane (see picking.py)
    SPECTRUM r2_1.nv  0     0    # file, relaxation delay T (s; 0: reference), 1/tcp (1/s)
    SPECTRUM r2_2.nv  0.03  67

For CLEANEX-PM the planes are listed by mixing time instead (s; 0: the reference), and only the hover display uses them:

    MIXING   cleanex_0.nv   0
    MIXING   cleanex_1.nv   0.0251

For CLEANEX-PM the planes are listed with MIXING lines (see above) and the data are I / I0 at each mixing time, I0
being the mean of the reference planes (mixing time 0); the error is sigma / I0, with sigma found in the same two ways.

R2eff = -ln(I / I0) / T, with I0 the mean of the reference planes. Its error is sigma / (I T), where sigma is either
taken per residue from planes recorded twice, sigma^2 = mean of (difference)^2 / 2, or from boxes placed on empty
parts of the spectrum (a second peak list): the standard deviation of their sums, plane by plane.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spectra import Plane, read_nv


def read_xpk(path: Path) -> list[tuple[str, dict[str, float], list[float]]]:
    """Peaks of an NMRView list: (label, {dimension name: ppm}, sf of the dimensions in the same order)."""
    lines = Path(path).read_text(errors="replace").splitlines()
    head = next((i for i, ln in enumerate(lines) if ".P " in ln + " " and ".L " in ln + " "), None)
    if head is None or head < 5:
        raise ValueError(f"{Path(path).name} is not an NMRView peak list")
    sf = [float(v) for v in re.findall(r"\d+\.?\d*", lines[4])]
    columns = lines[head].split()
    dims = [c[:-2] for c in columns if c.endswith(".P")]
    peaks = []
    for line in lines[head + 1:]:
        tokens = re.findall(r"\{[^}]*\}|\S+", line)
        if len(tokens) <= len(columns) // 2:
            continue
        row = dict(zip(columns, tokens[1:], strict=False))  # the first token is the peak number
        label = row[f"{dims[0]}.L"].strip("{}").strip() or f"peak{tokens[0]}"
        peaks.append((label.split()[0], {d: float(row[f"{d}.P"]) for d in dims}, sf))
    return peaks


@dataclass
class Series:
    """One static field: the planes with every peak's intensity."""

    field: float
    box: int
    planes: list[Plane]
    noise: list[float] | None  # per plane, from empty boxes
    picked: tuple | None = None  # (picks, info, reference plane, x axis, y axis) when the peak list was picked, not given
    listing: Path | None = None  # the list file it was read from


def _box_sum(data, x, y, a: float, b: float, box: int) -> float | None:
    col, row = x.point(a), y.point(b)
    if not (box <= col < x.size - box and box <= row < y.size - box):
        return None
    return float(data[row - box:row + box + 1, col - box:col + box + 1].sum(dtype=float))


def _positions(peaks, x):
    """(label, ppm along x, ppm along y): x is the dimension whose frequency is that of the plane's direct one."""
    out = []
    for label, ppm, sf in peaks:
        names = list(ppm)
        first = int(np.argmin([abs(v - x.sf) for v in sf[:len(names)]]))
        out.append((label, ppm[names[first]], ppm[names[1 - first]]))
    return out


def _maximum(data, x, y, a: float, b: float, reach: tuple[int, int]) -> tuple[float, float]:
    """ppm of the highest point within `reach` points (x, y) of the listed position."""
    col, row = x.point(a), y.point(b)
    x0, y0 = max(col - reach[0], 0), max(row - reach[1], 0)
    window = data[y0:max(row + reach[1] + 1, 0), x0:max(col + reach[0] + 1, 0)]
    if not window.size:
        return a, b
    dy, dx = np.unravel_index(np.argmax(window), window.shape)
    return float(x.ppm(x0 + dx)), float(y.ppm(y0 + dy))


def load(listing: Path, noise_peaks: Path | None = None, confine: bool = False,
         repicked: dict | None = None) -> Series:
    """Read a listing file (see the module text) and integrate every peak in every plane.

    With `confine`, the files it names are looked for in its own folder only, whatever path is written.
    `repicked` is {(plane file name, peak label in capitals): (ppm x, ppm y)}: those peaks are measured there, in that
    plane only, instead of at the listed position.
    """
    listing = Path(listing)
    field, box, peak_file, spectra, tolerance, auto = 0.0, 1, None, [], (0.0, 0.0), None
    def beside(name: str) -> Path:
        return listing.parent / (re.split(r"[/\\]", name)[-1] if confine else name)

    for line in listing.read_text(errors="replace").splitlines():
        text = line.split("#")[0].strip()
        words = text.split()
        if not words:
            continue
        key = words[0].upper()
        if key == "FIELD":
            field = float(words[1])
        elif key == "BOXSIZE":
            box = int(words[1])
        elif key == "TOLERANCE":
            tolerance = (float(words[1]), float(words[2]))
        elif key == "PEAKLIST":
            argument = text.split(None, 1)[1]
            if argument.split()[0].lower() == "auto":  # no list yet: pick the reference plane
                auto = float(argument.split()[1]) if len(argument.split()) > 1 else 8.0
                peak_file = Path("picked peaks")
            else:
                peak_file = beside(argument)  # names may contain spaces
        elif key == "MIXING":
            if len(words) < 3:
                raise ValueError(f"{listing.name}: a MIXING line needs a file and the mixing time")
            name, mixing = text.split(None, 1)[1].rsplit(None, 1)
            spectra.append((beside(name), float(mixing), 0.0))
        elif key == "SPECTRUM":
            if len(words) < 4:
                raise ValueError(f"{listing.name}: a SPECTRUM line needs a file, T and 1/tcp")
            name, delay, inv_tcp = text.split(None, 1)[1].rsplit(None, 2)
            spectra.append((beside(name), float(delay), float(inv_tcp)))
    if not (peak_file and spectra):
        raise ValueError(f"{listing.name} needs PEAKLIST and SPECTRUM lines (MIXING lines for CLEANEX-PM)")
    if not field:  # the 15N frequency of the planes
        field = round(read_nv(spectra[0][0])[2].sf, 3)
    picked = None
    if auto is not None:
        from .picking import pick_file

        reference = next((f for f, delay, _ in spectra if delay == 0), None)
        if reference is None:
            raise ValueError(f"{listing.name}: PEAKLIST auto picks the reference plane, but none (T = 0) is listed")
        found, info, px, py = pick_file(reference, auto)
        if not found:
            raise ValueError(f"no peak above {auto:g} x noise in {reference.name}: try a lower sigma (PEAKLIST auto 5)")
        picked = (found, info, reference, px, py)
        peaks = [(f"{p.name}.HN", {"HN": p.x_ppm, "15N": p.y_ppm}, [px.sf, py.sf]) for p in found]
    else:
        peaks = read_xpk(peak_file)
    empty = read_xpk(noise_peaks) if noise_peaks else []
    planes, noise = [], []
    for file, delay, inv_tcp in spectra:
        data, x, y = read_nv(file)
        plane = Plane(file, delay, inv_tcp)
        reach = (int(tolerance[0] * x.size / x.sw), int(tolerance[1] * y.size / y.sw))  # Hz -> points
        for label, a, b in _positions(peaks, x):
            if (file.name, label.upper()) in (repicked or {}):
                a, b = repicked[file.name, label.upper()]
            elif any(reach):
                a, b = _maximum(data, x, y, a, b, reach)
            value = _box_sum(data, x, y, a, b, box)
            if value is not None:
                if label.upper() in plane.peaks:
                    raise ValueError(f"{peak_file.name} has two peaks labelled {label}")
                plane.peaks[label.upper()] = (a, b, value)
        planes.append(plane)
        if empty:
            sums = [s for _, a, b in _positions(empty, x) if (s := _box_sum(data, x, y, a, b, box)) is not None]
            if len(sums) < 5:
                raise ValueError("at least 5 empty boxes inside the spectrum are needed to estimate the noise")
            noise.append(float(np.std(sums, ddof=1)))
    return Series(field, box, planes, noise or None, picked, listing.resolve())


def rates(series: Series) -> tuple[dict[str, list[tuple[float, float, float]]], dict[str, str]]:
    """Per residue: (1/tcp, R2eff, error) of every plane; and what was left out, with the reason."""
    references = [p for p in series.planes if p.delay == 0]
    measured = [(k, p) for k, p in enumerate(series.planes) if p.delay > 0]
    if not references:
        raise ValueError("no reference plane (T = 0) is listed")
    groups: dict[tuple[float, float], list[Plane]] = {}
    for _, p in measured:
        groups.setdefault((p.delay, p.inv_tcp), []).append(p)
    repeated = [g for g in groups.values() if len(g) > 1]
    if series.noise is None and not repeated:
        raise ValueError("no plane was recorded twice: give a list of empty boxes to estimate the noise (--noise)")
    out, skipped = {}, {}
    for label in series.planes[0].peaks:
        if any(label not in p.peaks for p in series.planes):
            skipped[label] = "outside the spectrum in some plane"
            continue
        i0 = float(np.mean([p.peaks[label][2] for p in references]))
        sigma = None
        if series.noise is None:
            squares = [(p.peaks[label][2] - np.mean([q.peaks[label][2] for q in g])) ** 2 for g in repeated for p in g]
            sigma = float(np.sqrt(sum(squares) / sum(len(g) - 1 for g in repeated)))
        values = []
        for k, p in measured:
            intensity = p.peaks[label][2]
            s = series.noise[k] if sigma is None else sigma
            if i0 <= 0 or intensity <= 0 or s <= 0:
                skipped[label] = "an intensity is zero or negative (some points are left out)"
                continue
            values.append((p.inv_tcp, float(-np.log(intensity / i0) / p.delay), float(s / (intensity * p.delay))))
        if values:
            out[label] = sorted(values, key=lambda v: v[0])
        else:
            skipped[label] = "no usable intensity"
    return out, skipped


def is_mixing(series: Series) -> bool:
    """True for a CLEANEX-PM series: its planes are listed by mixing time, none has a 1/tcp."""
    return all(p.inv_tcp == 0 for p in series.planes)


def mixing_rates(series: Series) -> tuple[dict[str, list[tuple[float, float, float]]], dict[str, str]]:
    """Per residue: (mixing time, I / I0, error) of every plane; and what was left out, with the reason."""
    references = [p for p in series.planes if p.delay == 0]
    measured = [(k, p) for k, p in enumerate(series.planes) if p.delay > 0]
    if not references:
        raise ValueError("no reference plane (mixing time 0) is listed")
    groups: dict[float, list[Plane]] = {}
    for _, p in measured:
        groups.setdefault(p.delay, []).append(p)
    repeated = [g for g in groups.values() if len(g) > 1]
    if series.noise is None and not repeated:
        raise ValueError("no mixing time was recorded twice: give a list of empty boxes to estimate the noise (--noise)")
    out, skipped = {}, {}
    for label in series.planes[0].peaks:
        if any(label not in p.peaks for p in series.planes):
            skipped[label] = "outside the spectrum in some plane"
            continue
        i0 = float(np.mean([p.peaks[label][2] for p in references]))
        if i0 <= 0:
            skipped[label] = "the reference intensity is zero or negative"
            continue
        sigma = None
        if series.noise is None:
            squares = [(p.peaks[label][2] - np.mean([q.peaks[label][2] for q in g])) ** 2 for g in repeated for p in g]
            sigma = float(np.sqrt(sum(squares) / sum(len(g) - 1 for g in repeated)))
        values = []
        for k, p in measured:
            s = series.noise[k] if sigma is None else sigma
            if s > 0:
                values.append((p.delay, float(p.peaks[label][2] / i0), float(s / i0)))
        if values:
            out[label] = sorted(values)
        else:
            skipped[label] = "no usable intensity"
    return out, skipped


def write_cleanex_input(series: Series, temperature: float = 298.0) -> tuple[str, dict]:
    """The pika.in text for CLEANEX-PM and a report. The point at mixing time 0 (I / I0 = 0) is written as well."""
    rates_, skipped = mixing_rates(series)
    if not rates_:
        raise ValueError("no residue has usable intensities")
    names = sorted(rates_, key=lambda n: (int(m[0]) if (m := re.match(r"\d+", n)) else 0, n))
    lines = ["# written by pikapika extract; CLEANEX-PM, I / I0 with I0 the mean of the reference planes",
             "FUNCTION CLEANEX", "", "METHOD ONE", "METHOD RANDOM 50", "METHOD MCMIN 50 0.01",
             "METHOD MCMIN 50 0.001", "METHOD MCMIN 50 0.0001", ""]
    for name in names:
        values = rates_[name]
        error = float(np.mean([e for _, _, e in values]))
        lines += [f"SET {name.replace('.', '-')}", "PAR K 0.1 200 10", "PAR R1A 0.1 30 3", "FIXED R1B_0 0"]
        lines += [f" DATA {tm:.6g} {series.field:.3f} 0 {y:.5f} {e:.5f}" for tm, y, e in [(0.0, 0.0, error), *values]]
    report = {"residues": len(names), "fields": [
        {"field": series.field, "residues": len(rates_), "left_out": skipped,
         "error_from": "empty boxes" if series.noise else "repeated planes"}]}
    return "\n".join(lines) + "\n", report


_RANGES = {"KEX_0": "5 4000 10", "PAPB": "0.005 0.2", "DW": "10 4000", "PDW": "1000 10000000"}
_MODELS = {"CPMG_RICHARDS": ("DW", "PAPB"), "CPMG_MEIBOOM": ("PDW",)}


def write_input(fields: list[Series], model: str = "CPMG_RICHARDS", shared: bool = False,
                temperature: float = 298.0) -> tuple[str, dict]:
    """The pika.in text and a report: residues written and left out, per field."""
    if all(is_mixing(s) for s in fields):
        if len(fields) != 1:
            raise ValueError("CLEANEX-PM: one list of planes is expected")
        return write_cleanex_input(fields[0], temperature)
    if any(is_mixing(s) for s in fields):
        raise ValueError("the planes of the fields must all be CPMG (SPECTRUM lines) or all CLEANEX-PM (MIXING lines)")
    if model not in _MODELS:
        raise ValueError(f"model must be one of {', '.join(_MODELS)}")
    fields = sorted(fields, key=lambda s: s.field)
    results = [rates(s) for s in fields]
    names = sorted({n for r, _ in results for n in r}, key=lambda n: (int(m[0]) if (m := re.match(r"\d+", n)) else 0, n))
    if not names:
        raise ValueError("no residue has usable intensities")
    lines = [f"# written by pikapika extract; fields (15N MHz): {' '.join(f'{s.field:g}' for s in fields)}",
             f"FUNCTION {model}", "", "METHOD ONE", "METHOD RANDOM 50", "METHOD MCMIN 50 0.01",
             "METHOD MCMIN 50 0.001", "METHOD MCMIN 50 0.0001", ""]
    sharing = ["KEX_0"] + (["PAPB"] if "PAPB" in _MODELS[model] else [])
    if shared:
        lines += [f"GPAR {p} {_RANGES[p]}" for p in sharing] + [""]
    for name in names:
        lines.append(f"SET {name.replace('.', '-')}")
        for p in ("KEX_0", *_MODELS[model]):
            lines.append(f"PAR {p} {p}" if shared and p in sharing else f"PAR {p} {_RANGES[p]}")
        present = [(i, s, r[name]) for i, (s, (r, _)) in enumerate(zip(fields, results, strict=True)) if name in r]
        for i, _, values in present:
            low = min(v[1] for v in values)
            lines.append(f"PAR R20_0_{i} {max(low - 5, 0):.2f} {low + 1:.2f}")
        for i, s, values in present:
            ratio = s.field / fields[0].field
            lines += [f" DATA {nu:8.2f} {temperature:.1f} {ratio:.5f}  0{i}  {y:.5f} {e:.5f}" for nu, y, e in values]
    report = {"residues": len(names), "fields": [
        {"field": s.field, "residues": len(r), "left_out": skipped,
         "error_from": "empty boxes" if s.noise else "repeated planes"}
        for s, (r, skipped) in zip(fields, results, strict=True)]}
    return "\n".join(lines) + "\n", report

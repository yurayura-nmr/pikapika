"""Put a fitted value of every residue on a structure: R_ex of a CPMG fit (or any fitted parameter) in the B-factor column.

R_ex is taken from the fitted curve, not from the data: the difference of the model R2,eff at the lowest and the highest
CPMG frequency of the residue's own data, in one static field. The fit averages over all points, so this is less noisy
than the difference of two measured values. It is not the extrapolation to zero and infinite frequency; it is the
dispersion the experiment covers, so a residue with no data at low frequency shows less.

A residue whose curve is not clearly better than a flat line gets 0 (no value): the fitted curve of such a residue is
noise and would colour the structure. "Clearly better" is an F-test of the fit against one flat R2,eff per field
(default p <= 0.01). With alpha = 1 every residue is kept.

The numbers go into the B-factor column of a copy of the PDB file (0 = no value), with a PyMOL script and a ChimeraX
script that colour by it. Residues are matched by the number at the start of the data set name ("408-HN" -> 408).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .io.inputfile import InputFile
from .models.registry import evaluate, values_for
from .schemas.fit import FitResult


@dataclass
class Residue:
    name: str  # data set
    number: int  # residue number in the structure (after the offset)
    value: float | None  # None: no value (not significant, or not computable)
    p_value: float | None
    note: str = ""


def residue_number(name: str) -> int | None:
    """The number at the start of a data set name: "408-HN", "L67-HN" and "67" give 408, 67 and 67."""
    found = re.match(r"^\D{0,3}?(\d+)", name)
    return int(found.group(1)) if found else None


def _groups(points) -> dict:
    """Points by (field ratio, index): one dispersion curve each."""
    out: dict = {}
    for point in points:
        out.setdefault((point.columns[1], point.index), []).append(point)
    return out


def _model(doc: InputFile, params: dict, points) -> np.ndarray:
    columns = [np.array(c) for c in zip(*(p.columns for p in points), strict=True)]
    shared, per_index = values_for(doc.function, params, points)
    return np.asarray(evaluate(doc.function, columns, shared, per_index), dtype=float)


def rex_of_fit(doc: InputFile, result: FitResult, name: str, field: float | None = None) -> tuple[float, float]:
    """(R_ex, field ratio): model R2,eff at the lowest minus at the highest CPMG frequency of the data, in one field.

    `field`: the field ratio to use (1 for the first field); default the highest field in the data of this residue,
    where the dispersion is largest."""
    if not doc.function.startswith("CPMG"):
        raise ValueError("R_ex is defined here for CPMG fits; map a fitted parameter (for example KEX) instead")
    groups = _groups(doc.sets[name])
    ratios = sorted({key[0] for key in groups})
    if field is None:
        field = ratios[-1]
    elif not any(math.isclose(field, r, rel_tol=1e-6) for r in ratios):
        raise ValueError(f"{name}: no data in field ratio {field:g} (there are {', '.join(f'{r:g}' for r in ratios)})")
    key = next(k for k in groups if math.isclose(k[0], field, rel_tol=1e-6))
    points = sorted(groups[key], key=lambda p: p.columns[0])
    low, high = points[0], points[-1]
    if low.columns[0] == high.columns[0]:
        raise ValueError(f"{name}: one CPMG frequency only")
    r_low, r_high = _model(doc, result.sets[name].params, [low, high])
    return float(r_low - r_high), float(key[0])


def p_against_flat(doc: InputFile, result: FitResult, name: str) -> float | None:
    """p-value of the fit against one flat R2,eff per curve (F-test); None if there are too few points to say.

    Parameters shared with other sets count once for each set that uses them, which is cautious."""
    from scipy import stats

    points = doc.sets[name]
    groups = _groups(points)
    chi2_flat = 0.0
    for group in groups.values():
        y = np.array([p.y for p in group])
        w = 1.0 / np.array([p.err for p in group]) ** 2
        chi2_flat += float(np.sum(w * (y - np.sum(w * y) / np.sum(w)) ** 2))
    p_flat = len(groups)
    used = set(doc.set_params[name].values())
    p_model = sum(1 for i in used if not doc.params[i].fixed)
    dof = len(points) - p_model
    chi2 = result.sets[name].chi2
    if p_model <= p_flat or dof <= 0 or chi2 <= 0:
        return None
    gain = max(chi2_flat - chi2, 0.0)
    f = (gain / (p_model - p_flat)) / (chi2 / dof)
    return float(stats.f.sf(f, p_model - p_flat, dof))


def _parameter(params: dict, wanted: str) -> float | None:
    """A fitted parameter by name; shared ones may carry a suffix (KEX -> KEX_0)."""
    upper = {k.upper(): v for k, v in params.items()}
    wanted = wanted.upper()
    if wanted in upper:
        return upper[wanted]
    matches = [v for k, v in upper.items() if k.split("_")[0] == wanted]
    return matches[0] if len(matches) == 1 else None


MERGED = re.compile(r"[+&,/;]")  # "A116+I218": one peak for two residues


def residues(doc: InputFile, result: FitResult, quantity: str = "rex", field: float | None = None,
             alpha: float = 0.01, offset: int = 0, minimum: float | None = None) -> list[Residue]:
    """One entry per data set: the value to show (None where there is none), its p-value and a note.

    A name that holds several residues (overlapped peaks, "A116+I218") gets no value: the dispersion cannot be assigned
    to one of them, and colouring only the first would mislead. `minimum`: values below it are not shown."""
    out = []
    for name in doc.sets:
        number = residue_number(name)
        if MERGED.search(name):
            out.append(Residue(name, (number or 0) + offset, None, None,
                               "several residues in the name (overlapped peaks): not shown"))
            continue
        if number is None or name not in result.sets:
            out.append(Residue(name, 0, None, None, "no residue number in the name" if number is None else "not fitted"))
            continue
        p = p_against_flat(doc, result, name) if doc.function.startswith("CPMG") else None
        try:
            if quantity.lower() == "rex":
                value = max(rex_of_fit(doc, result, name, field)[0], 0.0)
            else:
                value = _parameter(result.sets[name].params, quantity)
                if value is None:
                    raise ValueError(f"no parameter {quantity.upper()} in the fit of {name}")
        except ValueError as exc:
            if quantity.lower() != "rex" and "no parameter" in str(exc):
                raise
            out.append(Residue(name, number + offset, None, p, str(exc)))
            continue
        if doc.function.startswith("CPMG") and alpha < 1 and (p is None or p > alpha):
            out.append(Residue(name, number + offset, None, p,
                               "not tested (too few points)" if p is None else f"no dispersion (p = {p:.2g})"))
        elif minimum is not None and value < minimum:
            out.append(Residue(name, number + offset, None, p, f"below the minimum ({value:.3g} < {minimum:g})"))
        else:
            out.append(Residue(name, number + offset, float(value), p))
    return out


def _decimals(largest: float) -> int:
    """Digits after the point that fit the 6-character B-factor column."""
    for decimals, limit in ((2, 1000.0), (1, 10000.0), (0, 1_000_000.0)):
        if largest < limit:
            return decimals
    raise ValueError(f"the value {largest:g} does not fit the B-factor column of a PDB file; map a smaller quantity")


def write_pdb(pdb_text: str, entries: list[Residue], chains: str | None = None) -> tuple[str, dict]:
    """A copy of the PDB text with the B-factor of every atom set to its residue's value (0 where there is none).

    `chains`: letters of the chains that get values (default all). Returns the text and a report: residues of the
    structure with a value, data sets whose number is not in the structure, and residues of the structure without data."""
    values: dict[int, float] = {}
    for entry in entries:
        if entry.value is not None:
            values[entry.number] = entry.value
    decimals = _decimals(max(values.values(), default=0.0))
    lines, seen, shown = [], set(), set()
    for line in pdb_text.splitlines(keepends=True):
        if line.startswith("ATOM  ") and len(line) >= 54:
            number, chain = int(line[22:26]), line[21]
            seen.add(number)
            value = values.get(number, 0.0) if chains is None or chain in chains else 0.0
            if value:
                shown.add(number)
            body = line.rstrip("\r\n")
            body = body.ljust(66)
            line = body[:60] + f"{value:6.{decimals}f}" + body[66:] + "\n"
        lines.append(line)
    report = {"residues_with_value": sorted(shown),
              "not_in_structure": sorted(n for n in values if n not in seen),
              "without_data": sorted(seen - set(values)), "residues_in_structure": len(seen)}
    return "".join(lines), report


def pymol_script(pdb_name: str, largest: float, label: str, lowest: float = 0.0) -> str:
    return (f"# {label}: the B-factor of every atom is the value of its residue; 0 = no value\n"
            f"load {pdb_name}, structure\n"
            "hide everything\nshow cartoon, structure\n"
            f"spectrum b, yellow_red, selection=(structure and b>0), minimum={lowest:.6g}, maximum={largest:.6g}\n"
            "color grey70, (structure and b=0)\n"
            "bg_color white\nset cartoon_fancy_helices, 1\n")


def chimerax_script(pdb_name: str, largest: float, label: str, lowest: float = 0.0) -> str:
    return (f"# {label}: the B-factor of every atom is the value of its residue; 0 = no value\n"
            f"open {pdb_name}\n"
            "hide atoms\ncartoon\n"
            f"color byattribute bfactor palette yellow:red range {lowest:.6g},{largest:.6g} target c\n"
            "color @@bfactor=0 lightgray target c\n"
            "set bgColor white\n")


def table(entries: list[Residue], label: str) -> str:
    rows = [f"set,residue,{label},p_against_flat,note"]
    for e in entries:
        rows.append(f"{e.name},{e.number},{'' if e.value is None else f'{e.value:.6g}'},"
                    f"{'' if e.p_value is None else f'{e.p_value:.3g}'},{e.note}")
    return "\n".join(rows) + "\n"


def build(doc: InputFile, result: FitResult, pdb_text: str, stem: str, quantity: str = "rex", field: float | None = None,
          alpha: float = 0.01, offset: int = 0, chains: str | None = None, largest: float | None = None,
          smallest: float | None = None) -> dict:
    """All files for one structure: {"pdb": text, "pml": ..., "cxc": ..., "csv": ..., "report": {...}} (names by `stem`)."""
    entries = residues(doc, result, quantity, field, alpha, offset, smallest)
    label = "Rex (1/s)" if quantity.lower() == "rex" else quantity.upper()
    text, report = write_pdb(pdb_text, entries, chains)
    shown = [e.value for e in entries if e.value is not None]
    top = largest if largest else (max(shown) if shown else 1.0)
    bottom = smallest or 0.0
    if top <= bottom:
        raise ValueError(f"the top of the colour scale ({top:g}) must be above the bottom ({bottom:g})")
    pdb_name = f"{stem}.pdb"
    if quantity.lower() == "rex":
        used = {rex_of_fit(doc, result, e.name, field)[1] for e in entries if e.number and e.name in result.sets and e.value is not None}
        report["field_ratio"] = sorted(used)
    report.update({"quantity": label, "largest": top, "smallest": bottom, "alpha": alpha,
                   "no_value": [{"set": e.name, "why": e.note} for e in entries if e.value is None]})
    values = [{"number": e.number, "set": e.name, "value": e.value, "p": e.p_value} for e in entries if e.value is not None]
    return {"pdb": text, "pml": pymol_script(pdb_name, top, label, bottom), "cxc": chimerax_script(pdb_name, top, label, bottom),
            "csv": table(entries, label), "report": report, "values": values}


EXTENSIONS = {"pdb": ".pdb", "pml": ".pml", "cxc": ".cxc", "csv": ".csv"}


def write_files(doc: InputFile, result: FitResult, pdb_path, prefix, overwrite: bool = False, **options) -> dict:
    """build() from a PDB file, written next to `prefix` (PREFIX.pdb, .pml, .cxc, .csv). Returns the report, with the paths."""
    from pathlib import Path

    prefix = Path(prefix)
    targets = {key: prefix.with_name(prefix.name + ext) for key, ext in EXTENSIONS.items()}
    if not prefix.parent.is_dir():
        raise FileNotFoundError(f"no folder {prefix.parent}")
    if Path(pdb_path).resolve() in {t.resolve() for t in targets.values()}:
        raise ValueError("the output would overwrite the structure that is being read: choose another prefix")
    existing = [t.name for t in targets.values() if t.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{', '.join(existing)} exists; choose another prefix or allow overwriting")
    made = build(doc, result, Path(pdb_path).read_text(encoding="latin-1"), prefix.name, **options)
    for key, target in targets.items():
        target.write_text(made[key], encoding="latin-1" if key == "pdb" else "utf-8")
    return {**made["report"], "written": [str(t) for t in targets.values()]}

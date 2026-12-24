"""Reader and writer for the pikapika input format (`pika.in`).

`InputFile` keeps the original lines, so writing it back is byte-identical.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Point:
    columns: tuple[float, ...]  # the data columns a model gets; CPMG: (1/tcp = 2 nu_CPMG, B0 / base B0)
    index: str  # condition index, selects per-index parameters such as R20 ("0", "00", ...)
    y: float
    err: float

    @property
    def inv_tcp(self) -> float:
        return self.columns[0]

    @property
    def field_ratio(self) -> float:
        return self.columns[1]

    @property
    def r20_name(self) -> str:
        return "R20_" + "_".join(self.index)


# Functions other than CPMG: DATA x... [index] y [err], as (number of x columns, has an index)
_LAYOUT = {
    **dict.fromkeys(("CONST", "LINEAR", "PARABOLA", "EXP2", "EXP3", "GAUSS", "GAUSS2", "CLEANEX"), (1, False)),
    "TITR_CLASSIC2": (4, True),
    **dict.fromkeys(("R1RHO_PALMER05_ON", "R1RHO_MATRIX_ON"), (3, True)),
    **dict.fromkeys(("R1RHO_PALMER05_OFF", "R1RHO_MATRIX_OFF"), (4, True)),
}


@dataclass
class Param:
    label: str  # global name, or "set:name" for a local parameter
    low: float  # sampling range for random starts
    high: float
    init: float
    fixed: bool = False
    restrained: bool = False  # REST/GREST: low/high are also hard limits


@dataclass
class InputFile:
    lines: list[str]
    function: str = ""
    sets: dict[str, list[Point]] = field(default_factory=dict)
    params: list[Param] = field(default_factory=list)
    # set name -> parameter name as written in the set -> index into params
    set_params: dict[str, dict[str, int]] = field(default_factory=dict)
    weighted: bool = True  # False: the file has no errors, every point has err = 1

    def dumps(self) -> bytes:
        return "".join(self.lines).encode("latin-1")


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


def _param(label: str, key: str, values: list[str]) -> Param:
    """values = value | low high [grid [initial]]; the initial value defaults to low."""
    low = float(values[0])
    high = float(values[1]) if len(values) > 1 else low
    init = float(values[3]) if len(values) > 3 else low
    low, high = min(low, high), max(low, high)
    return Param(label, low, high, init, key.endswith("FIXED"), key.endswith("REST"))


# parameters an input may write under another name: the number of sites is called bmol
_ALIASES = {"TITR_CLASSIC2": ("TITR_CLASSIC2", {"BMOL": "N"})}


def _new_name(name: str, taken: dict) -> str:
    """A repeated SET block is a set of its own : name it name#2, name#3, ..."""
    number, out = 1, name
    while out in taken:
        number += 1
        out = f"{name}#{number}"
    return out


def _own_name(function: str, renamed: dict, name: str) -> str:
    """The parsed input's name for a parameter as the file writes it."""
    if function.startswith("R1RHO"):  # rates with two index digits (field, temperature): only the field is used
        name = re.sub(r"^(R20|R1)_(\d)_\d$", r"\1_\2", name, flags=re.IGNORECASE)
    return renamed.get(name.upper(), name)


def parse_input(raw: bytes) -> InputFile:
    doc = InputFile(raw.decode("latin-1").splitlines(keepends=True))
    current: list[Point] | None = None
    set_name = ""
    global_ids: dict[str, int] = {}
    renamed: dict[str, str] = {}  # parameter names of an aliased FUNCTION
    for line in doc.lines:
        tok = line.split()
        if tok and tok[0].upper() == "#SET":  # a set switched off: its lines up to the next SET are ignored
            current = None
            continue
        # "#" starts a comment only at the start of a word: set names like "1-HT#" exist
        cut = next((i for i, t in enumerate(tok) if t.startswith("#")), len(tok))
        tok = tok[:cut]
        if not tok:
            continue
        key = tok[0].upper()
        if key == "FUNCTION":
            doc.function, renamed = _ALIASES.get(tok[1].upper(), (tok[1].upper(), {}))
        elif key == "SET":
            set_name = _new_name(tok[1], doc.sets)
            current = doc.sets[set_name] = []
            doc.set_params[set_name] = {}
        elif key in {"GPAR", "GFIXED", "GREST"}:
            global_ids[tok[1]] = len(doc.params)
            doc.params.append(_param(tok[1], key, tok[2:]))
        elif key in {"PAR", "FIXED", "REST"} and current is not None:
            tok[1] = _own_name(doc.function, renamed, tok[1])
            if tok[1] in doc.set_params[set_name] and doc.function.startswith("R1RHO"):
                raise NotImplementedError(
                    f"set {set_name}: {tok[1]} appears twice (one value per temperature is not supported)")
            if len(tok) == 3 and not _is_number(tok[2]):  # tie to a global (PAR or REST)
                if tok[2] not in global_ids:
                    raise ValueError(f"set {set_name}: global parameter {tok[2]!r} is not defined")
                doc.set_params[set_name][tok[1]] = global_ids[tok[2]]
            else:
                doc.set_params[set_name][tok[1]] = len(doc.params)
                doc.params.append(_param(f"{set_name}:{tok[1]}", key, tok[2:]))
        elif key == "DATA" and current is not None and doc.function in _LAYOUT:
            count, indexed = _LAYOUT[doc.function]
            if doc.function == "CLEANEX" and len(tok) >= 5:  # also tm x index y [err]; x does not enter the curve
                tok = [tok[0], tok[1], *tok[4:]]
            if doc.function.startswith("R1RHO"):  # DATA w1 offset temperature field tau index y err
                if len(tok) != 9:
                    raise ValueError(f"set {set_name}: wrong number of values on a DATA line: {line.strip()!r}")
                _, w1, offset, _, ratio, tau, *tail = tok
                x = [offset, ratio, w1] if doc.function.endswith("_OFF") else [w1, ratio]
                tok = [tok[0], *x, tau, *tail]
            rest = tok[1 + count + indexed:]  # y [err]
            if len(rest) not in (1, 2):
                raise ValueError(f"set {set_name}: wrong number of values on a DATA line: {line.strip()!r}")
            doc.weighted &= len(rest) == 2
            index = tok[1 + count] if indexed else "0"
            columns = tuple(float(v) for v in tok[1:1 + count])
            current.append(_point(set_name, line, columns, index, float(rest[0]), float(rest[1]) if len(rest) == 2 else 1.0))
        elif key == "DATA" and current is not None:
            # CPMG: DATA 1/tcp [other conditions...] field_ratio index y err
            columns = (float(tok[1]), float(tok[-4]))
            current.append(_point(set_name, line, columns, tok[-3], float(tok[-2]), float(tok[-1])))
    return doc


def _point(set_name: str, line: str, columns: tuple, index: str, y: float, err: float) -> Point:
    """A data point; a value that is not a number or an error that is not positive would give a chi2 of nan or inf."""
    if not all(math.isfinite(v) for v in (*columns, y, err)):
        raise ValueError(f"set {set_name}: a value on a DATA line is not a finite number: {line.strip()!r}")
    if err <= 0:
        raise ValueError(f"set {set_name}: the error on a DATA line must be positive (it is the weight of the point): "
                         f"{line.strip()!r}")
    return Point(columns, index, y, err)


def _param_line(keyword: str, name: str, p: Param) -> str:
    """A PAR / GPAR line that reads back as p."""
    kind = "FIXED" if p.fixed else "REST" if p.restrained else "PAR"
    word = "G" + ("PAR" if kind == "PAR" else kind) if keyword == "G" else kind
    values = [p.low] if p.fixed and p.low == p.high else [p.low, p.high]
    if p.init != p.low:
        values = [p.low, p.high, 0, p.init]
    return f"{word} {name} " + " ".join(f"{v:.10g}" for v in values) + "\n"


def rewrite(doc: InputFile, changed: InputFile) -> bytes:
    """The text of doc with the data sets and the sharing of parameters that `changed` has.

    `changed` is doc with sets left out or parameters shared differently. Other lines stay as they are.
    """
    used = {p.label for p in changed.params}
    before = {name: {key: doc.params[i] for key, i in ids.items()} for name, ids in doc.set_params.items()}
    after = {name: {key: changed.params[i] for key, i in ids.items()} for name, ids in changed.set_params.items()}
    defined = {line.split()[1] for line in doc.lines if line.split()[:1] in (["GPAR"], ["GFIXED"], ["GREST"])}
    new = {p.label: p for p in changed.params if p.label not in defined and ":" not in p.label}
    new_lines = [_param_line("G", label, p) for label, p in new.items()]
    was_by_label = {p.label: p for p in doc.params}
    now_by_label = {p.label: p for p in changed.params if ":" not in p.label and p.label in was_by_label}

    out: list[str] = []
    seen: dict[str, bool] = {}
    name, kept = "", True
    renamed = next((_ALIASES[t[1].upper()][1] for t in map(str.split, doc.lines)
                    if len(t) > 1 and t[0].upper() == "FUNCTION" and t[1].upper() in _ALIASES), {})
    for line in doc.lines:
        tok = line.split()
        key = tok[0].upper() if tok else ""
        if key == "SET":
            name = _new_name(tok[1], seen)
            seen[name] = True
            kept = name in changed.sets
            out += new_lines
            new_lines = []
        elif key == "#SET":  # a switched-off set and its lines stay as they are
            name, kept = "", True
        elif key in {"GPAR", "GFIXED", "GREST"} and tok[1] not in used:
            continue
        elif key in {"GPAR", "GFIXED", "GREST"} and tok[1] in now_by_label and now_by_label[tok[1]] != was_by_label[tok[1]]:
            line = _param_line("G", tok[1], now_by_label[tok[1]])  # a global parameter whose range or kind changed
        elif key in {"PAR", "FIXED", "REST"} and kept and name and _own_name(doc.function, renamed, tok[1]) in after[name]:
            mine = _own_name(doc.function, renamed, tok[1])  # the name in the parsed input; the file keeps its own
            old, now = before[name][mine], after[name][mine]
            if old != now:
                local = now.label == f"{name}:{mine}"
                line = _param_line("", tok[1], now) if local else f"PAR {tok[1]} {now.label}\n"
        if kept or key not in {"SET", "PAR", "FIXED", "REST", "DATA"}:
            out.append(line)
    return "".join(out).encode("latin-1")


def read_input(path: Path) -> InputFile:
    return parse_input(Path(path).read_bytes())

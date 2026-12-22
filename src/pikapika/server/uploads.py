"""Spectra chosen in the web page: kept in a temporary folder and turned into an input file.

Only the files the browser sent are read. Names are reduced to their last part, also the ones written inside a list
file, so nothing outside the temporary folder can be named.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from ..extract import load, write_input
from ..spectra import Spectra

MAX_TOTAL = 500_000_000
GROUPS = ("0", "1", "noise")  # field 1, field 2, the list of empty boxes


class Uploads:
    def __init__(self):
        self.folder = tempfile.TemporaryDirectory()  # removed when the object is
        self.size = 0

    def add(self, group: str, name: str, content: bytes) -> None:
        name = re.split(r"[/\\]", name)[-1]
        if group not in GROUPS or name in {"", ".", ".."} or not re.fullmatch(r"[^:*?\"<>|\x00-\x1f]{1,200}", name):
            raise ValueError(f"cannot take a file called {name!r}")
        self.size += len(content)
        if self.size > MAX_TOTAL:
            raise ValueError("the files are too large together")
        folder = Path(self.folder.name) / group
        folder.mkdir(exist_ok=True)
        (folder / name).write_bytes(content)

    def _listing(self, folder: Path) -> Path:
        found = [p for p in sorted(folder.iterdir())
                 if p.stat().st_size < 1_000_000 and re.search(rb"^\s*(SPECTRUM|MIXING)\s", p.read_bytes(), re.MULTILINE)]
        if len(found) != 1:
            names = ", ".join(p.name for p in found) or "none"
            raise ValueError(f"each field needs one list file with SPECTRUM lines (list.in); found: {names}")
        return found[0]

    def attach(self) -> Spectra:
        """The planes of field 1 for drawing only, no input file is made."""
        folder = Path(self.folder.name) / "0"
        if not folder.is_dir():
            raise ValueError("no files were chosen")
        try:
            series = load(self._listing(folder), confine=True)
        except FileNotFoundError as exc:
            raise ValueError(f"the list file names {Path(exc.filename).name}, which was not among the chosen files") from None
        spectra = Spectra([])
        spectra.groups = [(series.planes, series.box)]
        spectra.keep = self.folder  # the planes stay on disk as long as the spectra are used
        return spectra

    def extract(self, shared: bool = False, repicked: dict | None = None) -> tuple[str, dict, Spectra]:
        """The input file, the report and the planes for drawing. `repicked`: see extract.load."""
        root = Path(self.folder.name)
        noise = sorted((root / "noise").iterdir()) if (root / "noise").is_dir() else []
        fields = [root / g for g in GROUPS[:2] if (root / g).is_dir()]
        if not fields:
            raise ValueError("no files were chosen")
        try:
            series = [load(self._listing(f), noise[0] if noise else None, confine=True, repicked=repicked) for f in fields]
        except FileNotFoundError as exc:
            raise ValueError(f"the list file names {Path(exc.filename).name}, which was not among the chosen files") from None
        text, report = write_input(series, shared=shared)
        if repicked:  # kept in the file, so that the result can be reproduced
            notes = "".join(f"# re-picked: {label} in {name} at {a:.4f} {b:.3f} ppm\n"
                            for (name, label), (a, b) in repicked.items())
            first, _, rest = text.partition("\n")
            text = first + "\n" + notes + rest
        spectra = Spectra([])
        spectra.groups = [(s.planes, s.box) for s in series]
        spectra.keep = self.folder  # the planes stay on disk as long as the spectra are used
        return text, report, spectra

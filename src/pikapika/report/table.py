"""The result as a table: one row per data set."""
from __future__ import annotations

import csv
from pathlib import Path

from ..schemas.fit import FitResult


def save_csv(result: FitResult, path: Path) -> None:
    names = list(dict.fromkeys(k for s in result.sets.values() for k in s.params))
    header = ["set", "chi2", "n_points"]
    for name in names:
        header += [name] + ([f"{name}_err"] if result.monte_carlo else [])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(header)
        for set_name, s in result.sets.items():
            row = [set_name, f"{s.chi2:.8g}", s.n_points]
            for name in names:
                row.append(f"{s.params[name]:.8g}" if name in s.params else "")
                if result.monte_carlo:
                    row.append(f"{s.se[name]:.4g}" if s.se and name in s.se else "")
            out.writerow(row)

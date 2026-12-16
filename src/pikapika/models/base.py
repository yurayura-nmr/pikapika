"""Model interface: every CPMG model maps parameters + conditions to R2eff."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class CPMGModel(Protocol):
    name: str
    param_names: tuple[str, ...]

    def r2eff(self, params: dict[str, float], nu_cpmg: np.ndarray, field_ratio: float) -> np.ndarray:
        """R2eff (1/s) at each CPMG frequency. field_ratio = B0 / base B0."""
        ...

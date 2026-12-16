"""Binding titrations. b0 is the total ligand and a0 the total protein concentration. Equations: docs/models.md.

The bound fraction is written as 2ab / (z + sqrt(z^2 - 4ab)), which is (z - sqrt(...))/2 without the loss of
precision when binding is weak.
"""
from __future__ import annotations

import numpy as np


def _smaller_root(z, product):
    """Smaller root of t^2 - z t + product = 0."""
    return 2 * product / (z + np.sqrt(np.maximum(z * z - 4 * product, 0.0)))


def fast(b0, a0, nucleus, field, kd, n, dd):
    """Shift change in fast exchange: dd times the bound fraction of protein with n sites. Concentrations in M.

    The nucleus and field columns of the data are not used: each nucleus has its own dd.
    """
    ratio = n * b0 / a0
    return dd * _smaller_root(kd / a0 + ratio + 1, ratio)


# FUNCTION name -> (model, parameter names in argument order); there is also a shift change per nucleus
MODELS = {"TITR_CLASSIC2": (fast, ("KD", "N"))}
FAST = frozenset(MODELS)

# Hard limits applied during fitting.
BOUNDS = {"TITR_CLASSIC2": {"KD": (1e-10, 1.0), "N": (1.0, 5.0), "DD": (-5.0, 5.0)}}
# smallest size a parameter is assumed to have when choosing the derivative step (default 1e-3)
FLOORS = {"TITR_CLASSIC2": {"KD": 1e-9}}

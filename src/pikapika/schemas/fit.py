"""JSON result of a fit."""
from __future__ import annotations

from pydantic import BaseModel


class SetFit(BaseModel):
    params: dict[str, float]
    chi2: float
    n_points: int
    se: dict[str, float] | None = None  # Monte Carlo standard errors


class ClusterFit(BaseModel):
    """Data sets coupled through shared free parameters; fitted independently of the rest."""

    sets: list[str]
    chi2: float
    n_starts: int
    n_reached_best: int  # starts ending within the tolerance of the best chi2
    improved_by_hopping: float  # chi2 gained after the multi-start stage


class FitResult(BaseModel):
    function: str
    seed: int
    chi2: float
    n_points: int
    n_free: int
    sets: dict[str, SetFit]
    clusters: list[ClusterFit]
    monte_carlo: int = 0  # repeats behind `se`

"""Monte Carlo parameter errors.

Add Gaussian noise (each point's error) to the best-fit curve, refit from the best fit, repeat. The error of a
parameter is the standard deviation over the repeats. Refits are local and run to convergence: stopping early would
make the errors too small. Data without errors get the noise level of their own residuals.
"""
from __future__ import annotations

import numpy as np

from ..io.inputfile import InputFile
from ..schemas.fit import FitResult
from . import engine


def _best(doc: InputFile, prob, result: FitResult) -> np.ndarray:
    theta = prob.init.copy()
    for name, keys in doc.set_params.items():
        if name in result.sets:
            for key, i in keys.items():
                theta[i] = result.sets[name].params[key]
    return theta


def _noise(doc: InputFile, prob, theta: np.ndarray) -> list[float]:
    """Noise per set in units of its err: 1 if the data have errors, else from the residuals of the cluster."""
    sigma = {}
    for sets in prob.clusters():
        value = 1.0
        if not doc.weighted:
            chi2 = sum(float(np.sum(s.residuals(theta) ** 2)) for s in sets)
            free = {i for s in sets for i in s.ids if not prob.fixed[i]}
            value = np.sqrt(chi2 / max(sum(len(s.y) for s in sets) - len(free), 1))
        sigma.update({s.name: value for s in sets})
    return [sigma[s.name] for s in prob.sets]


def _repeat(prob, theta: np.ndarray, noise: list[float], seed: int, k: int) -> np.ndarray:
    rng = np.random.default_rng([seed, k])  # one stream per repeat: same result for any jobs
    out = theta.copy()
    data = [s.y for s in prob.sets]
    try:
        for s, level in zip(prob.sets, noise, strict=True):
            s.y = s.residuals(theta) * s.err + s.y + rng.normal(0.0, level * s.err)
        for sets in prob.clusters():
            ids = sorted({i for s in sets for i in s.ids})
            solution, _ = prob.solve(sets, theta, ids, max_nfev=5000)
            out[ids] = solution[ids]
    finally:
        for s, y in zip(prob.sets, data, strict=True):
            s.y = y
    return out


def _repeat_in_worker(args):
    return _repeat(engine._worker, *args)


def monte_carlo(doc: InputFile, result: FitResult, n: int = 100, *, seed: int = 0,
                jobs: int = 1) -> FitResult:
    """Return a copy of `result` with `se` filled in for every set."""
    if n < 2:
        raise ValueError("Monte Carlo needs at least 2 repeats")
    prob = engine._Problem(doc)
    theta = _best(doc, prob, result)
    noise = _noise(doc, prob, theta)
    tasks = [(theta, noise, seed, k) for k in range(n)]
    if jobs > 1:
        with engine.pool(doc, jobs) as workers:
            repeats = list(workers.map(_repeat_in_worker, tasks, chunksize=max(1, n // (4 * jobs))))
    else:
        repeats = [_repeat(prob, *t) for t in tasks]
    spread = np.std(repeats, axis=0, ddof=1)
    sets = {
        name: s.model_copy(update={"se": {k: float(spread[i]) for k, i in doc.set_params[name].items()}})
        for name, s in result.sets.items()
    }
    return result.model_copy(update={"sets": sets, "monte_carlo": n})

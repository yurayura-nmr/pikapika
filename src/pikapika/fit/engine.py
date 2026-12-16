"""Global least-squares fitting with a search for the global minimum.

The chi2 surface of global fits is rugged, so one local minimization is not enough.
Per cluster (sets coupled by shared free parameters):

1. Screening: draw shared parameters from their ranges and, with those held fixed,
   solve every set's own parameters separately (several starts each). Because the sets
   are independent once the shared values are fixed, this searches the local space
   additively instead of multiplicatively.
2. Polish: minimize all parameters jointly from the best candidates.
3. Hopping: kick the best solution at shrinking scales, and re-search the parameters of
   single sets from random values, keeping every improvement.

`n_reached_best` reports how many independent starts agree on the answer.
"""
from __future__ import annotations

import contextlib
import os
import pickle
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..io.inputfile import InputFile
from ..models.registry import ADDITIVE, FLOORS, MODELS, evaluate, parameter_names
from ..models.titration import FAST
from ..schemas.fit import ClusterFit, FitResult, SetFit
from . import batch


class _Set:
    def __init__(self, doc: InputFile, name: str, scale: float):
        self.name = name
        points = doc.sets[name]
        ids = {k.upper(): i for k, i in doc.set_params[name].items()}
        self.function = doc.function
        spec = MODELS[doc.function]
        per = {n for n, _ in spec.per_index}
        by_base = {k.split("_")[0]: i for k, i in ids.items() if k.split("_")[0] not in per}
        for n in spec.shared:  # e.g. KEX_0 and KEX_1 in one set, one per condition
            if len({i for k, i in ids.items() if k.split("_")[0] == n}) > 1:
                raise NotImplementedError(
                    f"set {name}: more than one {n} in a data set (one per condition) is not supported yet")
        self.head = [by_base[n] for n in spec.shared]
        names = parameter_names(doc.function, points)
        self.per_point = np.array([[ids[n] for n in row] for row in names], int).reshape(len(names), len(points))
        self.columns = [np.array(c) for c in zip(*(p.columns for p in points), strict=True)]
        self.y = np.array([p.y for p in points])
        self.err = np.array([p.err for p in points]) * scale
        self.ids = sorted(set(self.head) | set(self.per_point.ravel().tolist()))
        self.head_ids = set(self.head)

    def residuals(self, theta: np.ndarray) -> np.ndarray:
        head = [theta[i] for i in self.head]
        calc = evaluate(self.function, self.columns, head, theta[self.per_point])
        return (calc - self.y) / self.err

    def linear(self, theta: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For shift changes `ids`, which scale their points: residuals = base + columns @ theta[ids].

        Each point has one shift change, so the columns do not overlap.
        """
        head = [theta[i] for i in self.head]
        mine = self.per_point[0][:, None] == ids[None, :]
        values = theta[self.per_point]
        hit = mine.any(axis=1)
        values[0, hit] = 0.0
        without = evaluate(self.function, self.columns, head, values)
        values[0, hit] = 1.0
        shape = evaluate(self.function, self.columns, head, values) - without
        return (without - self.y) / self.err, mine * (shape / self.err)[:, None]


class _Problem:
    def __init__(self, doc: InputFile):
        if doc.function not in MODELS:
            raise NotImplementedError(f"{doc.function} is not implemented yet")
        # without errors the residuals are measured against the size of the data, or the optimizer, whose stopping
        # tests assume residuals of order 1, would give up at once; chi2 is scaled back for the report
        self.scale = 1.0
        if not doc.weighted:
            y = np.array([p.y for pts in doc.sets.values() for p in pts])
            self.scale = float(np.sqrt(np.mean(y**2))) * 1e-3 or 1.0
        self.sets = [_Set(doc, n, self.scale) for n, pts in doc.sets.items() if pts]
        self.additive = doc.function in ADDITIVE
        n = len(doc.params)
        self.lb, self.ub = np.full(n, -np.inf), np.full(n, np.inf)
        self.floor = np.full(n, 1e-3)  # smallest parameter size assumed for the derivative step
        spec = MODELS[doc.function]
        for s in self.sets:
            for base, i in zip(spec.shared, s.head, strict=True):
                self.lb[i], self.ub[i] = spec.bounds[base]
                self.floor[i] = FLOORS.get(doc.function, {}).get(base, 1e-3)
            for (base, _), ids in zip(spec.per_index, s.per_point, strict=True):
                self.lb[ids], self.ub[ids] = spec.bounds[base]
        for i, p in enumerate(doc.params):
            if p.restrained:
                self.lb[i], self.ub[i] = p.low, p.high
        self.fixed = np.array([p.fixed for p in doc.params])
        self.init = np.array([p.init for p in doc.params])
        self.init = np.where(self.fixed, self.init, np.clip(self.init, self.lb, self.ub))
        low = np.clip([p.low for p in doc.params], self.lb, self.ub)
        high = np.clip([p.high for p in doc.params], self.lb, self.ub)
        self.low, self.high = low, high
        users = np.zeros(n, int)
        for s in self.sets:
            users[s.ids] += 1
        self.shared = (users > 1) & ~self.fixed
        # Fast-exchange titration: each set's shift changes need no search, since the curve is proportional to them
        # and the best value follows from Kd and N (variable projection). CPMG's R20 is linear too, but solving it
        # this way was tried and gained nothing.
        self.direct: set[int] = set()
        if doc.function in FAST:
            head = {i for s in self.sets for i in s.head}
            self.direct = {i for s in self.sets for i in set(s.per_point.ravel().tolist())
                           if users[i] == 1 and not self.fixed[i] and i not in head}

    def clusters(self) -> list[list[_Set]]:
        """Connected components of sets linked by shared free parameters."""
        groups: list[tuple[set[int], list[_Set]]] = []
        for s in self.sets:
            keys, members = {i for i in s.ids if self.shared[i]}, [s]
            for g in [g for g in groups if g[0] & keys]:
                keys |= g[0]
                members = g[1] + members
                groups.remove(g)
            groups.append((keys, members))
        return [g[1] for g in groups]

    def random(self, theta, ids, rng) -> np.ndarray:
        """Copy of theta with `ids` drawn from their ranges (single values are kept)."""
        out = theta.copy()
        ids = [i for i in ids if not self.fixed[i] and self.high[i] > self.low[i]]
        out[ids] = rng.uniform(self.low[ids], self.high[ids])
        return out

    def solve(self, sets, theta, ids, max_nfev=200) -> tuple[np.ndarray, float]:
        """Minimize chi2 of `sets` over the free parameters `ids`.

        The optimizer sees only the parameters that need a search; the others (self.direct) are solved for exactly
        each time it asks for the residuals.
        """
        ids = [i for i in ids if not self.fixed[i]]
        direct = {i for i in ids if i in self.direct}
        mine = [np.array([i for i in s.ids if i in direct], int) for s in sets]
        ids = np.array([i for i in ids if i not in direct], int)
        work = theta.copy()
        sizes = np.cumsum([0] + [len(s.y) for s in sets])
        projections: list[np.ndarray] = []  # per set, orthonormal columns of the parameters not at a limit
        solved_at = None

        def fun(v):
            nonlocal solved_at
            work[ids] = v
            projections.clear()
            out = []
            for s, own in zip(sets, mine, strict=True):
                if not len(own):
                    projections.append(None)
                    out.append(s.residuals(work))
                    continue
                base, columns = s.linear(work, own)
                norm = np.einsum("ij,ij->j", columns, columns)
                seen = norm > 0  # a parameter no point depends on keeps its value
                best = np.where(seen, -(base @ columns) / np.where(seen, norm, 1.0), work[own])
                work[own] = np.clip(best, self.lb[own], self.ub[own])
                projections.append(columns[:, seen & (work[own] == best)] / np.sqrt(norm[seen & (work[own] == best)]))
                out.append(base + columns @ work[own])
            solved_at = work[ids].copy()
            return np.concatenate(out)

        if not len(ids):
            return work, float(np.sum(fun(work[ids]) ** 2))
        column = {i: c for c, i in enumerate(ids.tolist())}

        def jac(v):
            # each set depends on few parameters, so differentiate set by set
            if direct and not np.array_equal(v, solved_at):
                fun(v)
            work[ids] = v
            out = np.zeros((sizes[-1], len(ids)))
            for s, a, b in zip(sets, sizes[:-1], sizes[1:], strict=True):
                base = s.residuals(work)
                for i in s.ids:
                    if i not in column:
                        continue
                    if self.additive and i not in s.head_ids:  # R20 only shifts the curve: exact derivative
                        out[a:b, column[i]] = (s.per_point[0] == i) / s.err
                        continue
                    old = work[i]
                    step = 1e-7 * max(abs(old), self.floor[i])
                    if old + step > self.ub[i]:
                        step = -step
                    work[i] = old + step
                    out[a:b, column[i]] = (s.residuals(work) - base) / step
                    work[i] = old
            # what the directly solved parameters can absorb does not count (Kaufman's form of variable projection)
            for q, a, b in zip(projections if direct else (), sizes[:-1], sizes[1:], strict=False):
                if q is not None:
                    out[a:b] -= q @ (q.T @ out[a:b])
            return out

        # imported here: slow to load, and not needed for independent sets
        from scipy.optimize import least_squares

        start = np.clip(theta[ids], self.lb[ids], self.ub[ids])
        res = least_squares(
            fun, start, jac, bounds=(self.lb[ids], self.ub[ids]), x_scale="jac",
            max_nfev=max_nfev,
        )
        if direct:
            fun(res.x)  # the directly solved parameters belong to the last point tried, not always to the best one
        work[ids] = res.x
        return work, float(2 * res.cost)

    def solve_each_set(self, sets, theta, rng, tries) -> np.ndarray:
        """With shared parameters held fixed, improve each set's own parameters."""
        theta = theta.copy()
        for s in sets:
            own = [i for i in s.ids if not self.shared[i] and not self.fixed[i]]
            if all(i in self.direct for i in own):  # solved exactly: nothing to search
                theta[own] = self.solve([s], theta, own)[0][own]
                continue
            best, best_chi2 = self.solve([s], theta, own, max_nfev=60)
            for _ in range(tries):
                trial, chi2 = self.solve([s], self.random(theta, own, rng), own, max_nfev=60)
                if chi2 < best_chi2:
                    best, best_chi2 = trial, chi2
            theta[own] = best[own]
        return theta


def _same(a: float, b: float) -> bool:
    return a <= b + max(1e-4 * b, 1e-3)


def _search(prob: _Problem, sets, theta0, rng, starts, polish, hops, adaptive):
    ids = sorted({i for s in sets for i in s.ids})
    shared = [i for i in ids if prob.shared[i]]

    def chi2_of(theta):
        return float(sum(np.sum(s.residuals(theta) ** 2) for s in sets))

    candidates: list[tuple] = []
    finals: list[tuple] = []
    polished: dict[int, tuple] = {}  # candidates already run to convergence

    def stage(last, keep):
        """Take the starts up to `last` and run the best `keep` of them (all, for a single set) to convergence."""
        if not shared:  # a single set: plain multi-start
            for k in range(len(finals), last):
                guess = theta0 if k == 0 else prob.random(theta0, ids, rng)
                finals.append(prob.solve(sets, guess, ids))
            return
        for k in range(len(candidates), last):
            guess = theta0 if k == 0 else prob.random(theta0, ids, rng)
            guess = prob.solve_each_set(sets, guess, rng, tries=3)
            candidates.append((chi2_of(guess), k, guess))
        chosen = sorted(candidates, key=lambda c: c[:2])[:keep]
        for _, k, guess in chosen:
            if k not in polished:
                polished[k] = prob.solve(sets, guess, ids)
        finals[:] = [polished[k] for _, k, _ in chosen]

    limit = hops  # misses in a row that end the hopping
    if adaptive and starts > batch.FIRST[0]:
        stage(batch.FIRST[0], min(batch.FIRST[1], polish))
        low = min(f[1] for f in finals)
        # enough starts must end at the same chi2: all polished ones, or as many among the plain starts
        if sum(_same(f[1], low) for f in finals) >= min(batch.FIRST[1], polish):
            limit = min(batch.FIRST[2], hops)
        else:
            stage(starts, polish)
    else:
        stage(starts, polish)
    best, best_chi2 = min(finals, key=lambda f: f[1])
    reached = sum(_same(f[1], best_chi2) for f in finals)
    after_starts = best_chi2

    for scale in (0.3, 0.1, 0.01):
        misses = 0
        while misses < limit:
            kicked = best.copy()
            kicked[ids] *= 1 + scale * rng.standard_normal(len(ids))
            kicked = np.where(prob.fixed, best, np.clip(kicked, prob.lb, prob.ub))
            trial, chi2 = prob.solve(sets, kicked, ids)
            if not _same(best_chi2, chi2):  # clearly lower
                best, best_chi2, misses, limit = trial, chi2, 0, hops  # not easy data after all
            else:
                misses += 1
    if shared:
        rescued = prob.solve_each_set(sets, best, rng, tries=10)
        trial, chi2 = prob.solve(sets, rescued, ids)
        if chi2 < best_chi2:
            best, best_chi2 = trial, chi2
    info = ClusterFit(
        sets=[s.name for s in sets],
        chi2=best_chi2,
        n_starts=len(finals),
        n_reached_best=reached,
        improved_by_hopping=max(after_starts - best_chi2, 0.0),
    )
    return best, info


_worker: _Problem | None = None  # each worker process builds its own copy of the problem once


def _start_worker(path: str):
    global _worker
    with open(path, "rb") as handle:
        _worker = _Problem(pickle.load(handle))


@contextlib.contextmanager
def pool(doc: InputFile, jobs: int):
    """Worker processes holding `doc`. One BLAS thread each: the matrices are tiny.

    The input goes through a temporary file: handed over as an argument, Windows starts the processes one at a
    time, each waiting for the one before to boot.
    """
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "input.pickle"
        path.write_bytes(pickle.dumps(doc))
        with ProcessPoolExecutor(jobs, initializer=_start_worker, initargs=(str(path),)) as workers:
            yield workers


def _fit_cluster(prob: _Problem, number: int, starts, polish, hops, seed, adaptive):
    sets = prob.clusters()[number]
    rng = np.random.default_rng([seed, number])  # one stream per cluster: same result for any jobs
    best, info = _search(prob, sets, prob.init.copy(), rng, starts, polish, hops, adaptive)
    ids = sorted({i for s in sets for i in s.ids})
    return ids, best[ids], info


def _fit_in_worker(args):
    return _fit_cluster(_worker, *args)


def fit(doc: InputFile, *, starts: int = 30, polish: int = 8, hops: int = 5,
        seed: int = 0, jobs: int = 1, side_by_side: bool = True, adaptive: bool = True) -> FitResult:
    prob = _Problem(doc)
    clusters = prob.clusters()
    # independent sets are solved together (see batch.py); coupled ones one cluster at a time
    together = (batch.fit_single_sets(prob, clusters, starts, polish, hops, seed, adaptive)
                if side_by_side and batch.supported(doc.function) else {})
    tasks = [(c, starts, polish, hops, seed, adaptive) for c in range(len(clusters)) if c not in together]
    if jobs > 1 and len(tasks) > 1:
        with pool(doc, jobs) as workers:
            rest = list(workers.map(_fit_in_worker, tasks))
    else:
        rest = [_fit_cluster(prob, *t) for t in tasks]
    together.update(zip((t[0] for t in tasks), rest, strict=True))
    done = [together[c] for c in range(len(clusters))]
    theta = prob.init.copy()
    clusters = []
    for ids, values, info in done:
        theta[ids] = values
        info.chi2 *= prob.scale**2
        info.improved_by_hopping *= prob.scale**2
        clusters.append(info)
    out = {
        s.name: SetFit(
            params={k: float(theta[i]) for k, i in doc.set_params[s.name].items()},
            chi2=float(np.sum(s.residuals(theta) ** 2)) * prob.scale**2,
            n_points=len(s.y),
        )
        for s in prob.sets
    }
    used = sorted({i for s in prob.sets for i in s.ids})
    return FitResult(
        function=doc.function,
        seed=seed,
        chi2=sum(s.chi2 for s in out.values()),
        n_points=sum(s.n_points for s in out.values()),
        n_free=int(sum(not prob.fixed[i] for i in used)),
        sets=out,
        clusters=clusters,
    )

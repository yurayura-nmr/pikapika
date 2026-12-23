"""Independent data sets solved side by side.

When a set shares no free parameter with another, its fit is a small problem, and a file holds many of them. Here all
of them, with all their random starts, form one batch: each Levenberg-Marquardt step is a handful of NumPy array
operations over (problems, points), so the cost of Python is paid once per step and not once per problem. Bounds are
handled by holding a parameter that sits at a limit with the gradient pointing outwards, and clipping the step.

The search is that of the engine for a single set: many random starts, then random kicks of the best solution.
Sets with the same layout (number of points, parameters) are batched together.
"""
from __future__ import annotations

import numpy as np

from ..models import cpmg
from ..models.registry import ADDITIVE, MODELS
from ..schemas.fit import ClusterFit

# functions that accept (problems, points) arrays with one parameter value per problem
_ARRAY_FORM = {name: MODELS[name].model for name in (
    "CONST", "LINEAR", "PARABOLA", "EXP2", "EXP3", "GAUSS", "GAUSS2", "CPMG_CONST", "CPMG_MEIBOOM", "CLEANEX",
    "TITR_CLASSIC2")}
_ARRAY_FORM["CPMG_RICHARDS"] = cpmg.richards_many


def supported(function: str) -> bool:
    return function in _ARRAY_FORM


class _Group:
    """Sets with the same layout, as arrays of shape (sets, ...)."""

    def __init__(self, prob, members):
        first = members[0][1]
        self.numbers = [n for n, _ in members]
        self.sets = [s for _, s in members]
        self.ids = np.array([s.ids for s in self.sets])  # (sets, local parameters): indices into theta
        local = {p: k for k, p in enumerate(first.ids)}
        self.head = [local[i] for i in first.head]
        self.pattern = [[local[i] for i in row] for row in first.per_point.tolist()]
        self.free = np.flatnonzero(~prob.fixed[first.ids])
        # parameters that only shift some points (CPMG R20): their derivative needs no extra model call
        self.shifts = {}
        if first.function in ADDITIVE:
            for k in set(self.pattern[0]) - set(self.head):
                self.shifts[k] = np.array([p == k for p in self.pattern[0]], float)
        self.columns = [np.array([s.columns[c] for s in self.sets]) for c in range(len(first.columns))]
        self.y = np.array([s.y for s in self.sets])
        self.weight = 1.0 / np.array([s.err for s in self.sets])
        self.model = _ARRAY_FORM[first.function]
        self.lb, self.ub = prob.lb[self.ids], prob.ub[self.ids]
        self.floor = prob.floor[self.ids]

    @staticmethod
    def layout(prob, s):
        local = {p: k for k, p in enumerate(s.ids)}
        return (len(s.y), len(s.ids), tuple(prob.fixed[s.ids].tolist()), tuple(local[i] for i in s.head),
                tuple(tuple(local[i] for i in row) for row in s.per_point.tolist()))

    def residuals(self, x: np.ndarray, which: np.ndarray) -> np.ndarray:
        """x: (problems, local parameters); which: the set of each problem."""
        columns = [c[which] for c in self.columns]
        head = [x[:, [k]] for k in self.head]
        per_point = [x[:, row] for row in self.pattern]
        with np.errstate(all="ignore"):
            out = (self.model(*columns, *head, *per_point) - self.y[which]) * self.weight[which]
        return np.where(np.isfinite(out), out, 1e100)

    def solve(self, x: np.ndarray, which: np.ndarray, max_iter: int = 200) -> tuple[np.ndarray, np.ndarray]:
        """Minimize every problem from its row of x. Returns the parameters and chi2 of each."""
        x = x.copy()
        free = self.free
        r = self.residuals(x, which)
        with np.errstate(over="ignore"):
            cost = np.sum(r * r, axis=1)
        if not len(free):
            return x, cost
        n = len(free)
        lam = np.full(len(x), 1e-2)
        scale = np.zeros((len(x), n))
        active = np.arange(len(x))
        for _ in range(max_iter):
            if not len(active):
                break
            v, w, base = x[active], which[active], r[active]
            lb, ub = self.lb[w][:, free], self.ub[w][:, free]
            jac = np.empty((len(active), base.shape[1], n))
            for c, k in enumerate(free):
                if k in self.shifts:
                    jac[:, :, c] = self.shifts[k] * self.weight[w]
                    continue
                step = 1e-7 * np.maximum(np.abs(v[:, k]), self.floor[w, k])
                step = np.where(v[:, k] + step > self.ub[w, k], -step, step)
                trial = v.copy()
                trial[:, k] += step
                jac[:, :, c] = (self.residuals(trial, w) - base) / step[:, None]
            jac = np.where(np.abs(jac) < 1e100, jac, 0.0)
            gradient = np.einsum("bmi,bm->bi", jac, base)
            normal = np.einsum("bmi,bmj->bij", jac, jac)
            scale[active] = np.maximum(scale[active], np.einsum("bii->bi", normal))
            held = ((v[:, free] <= lb) & (gradient > 0)) | ((v[:, free] >= ub) & (gradient < 0))
            gradient[held] = 0
            normal[held[:, :, None] | held[:, None, :]] = 0
            diagonal = np.einsum("bii->bi", normal)  # a view: writing changes `normal`
            diagonal += lam[active, None] * np.where(scale[active] > 0, scale[active], 1.0) + held
            step = -np.linalg.solve(normal, gradient[:, :, None])[:, :, 0]
            trial = v.copy()
            trial[:, free] = np.clip(v[:, free] + np.where(np.isfinite(step), step, 0.0), lb, ub)
            new = self.residuals(trial, w)
            with np.errstate(over="ignore"):
                new_cost = np.sum(new * new, axis=1)
            better = new_cost < cost[active]
            gain = np.where(better, cost[active] - new_cost, np.inf)
            moved = np.abs(trial - v).max(axis=1) / (np.abs(v).max(axis=1) + 1e-30)
            winners = active[better]
            x[winners], r[winners], cost[winners] = trial[better], new[better], new_cost[better]
            lam[active] = np.where(better, np.maximum(lam[active] / 3, 1e-12), lam[active] * 4)
            done = (gain <= 1e-10 * cost[active] + 1e-15) | (better & (moved < 1e-10)) | (lam[active] > 1e10)
            active = active[~done]
        return x, cost


# steps of the first run. With 30, a slow valley holding the best solution of one set was dropped.
_SCREEN = 80


def _same(a, b):
    return a <= b + np.maximum(1e-4 * b, 1e-3)


# Adaptive search: (starts, polished, misses in a row) tried first. Only data on which every polished start ends at
# the same chi2 stops there; anything else gets the full search.
FIRST = (10, 3, 2)


def _search(prob, group: _Group, starts: int, polish: int, hops: int, seed: int, adaptive: bool):
    count = len(group.sets)
    rngs = [np.random.default_rng([seed, n]) for n in group.numbers]  # one stream per set
    theta0 = prob.init
    guesses = np.empty((count, starts, group.ids.shape[1]))
    for i, (s, rng) in enumerate(zip(group.sets, rngs, strict=True)):
        for k in range(starts):
            guess = theta0 if k == 0 else prob.random(theta0, s.ids, rng)
            guesses[i, k] = guess[s.ids]
    screened, screen_cost = np.empty_like(guesses), np.empty((count, starts))
    best, best_cost = np.empty((count, group.ids.shape[1])), np.empty(count)
    reached, tried = np.zeros(count, int), np.zeros(count, int)

    def stage(sets, first, last, keep_count):
        """Screen starts [first, last) of `sets`, then run the best keep_count of [0, last) to convergence."""
        n = len(sets)
        w = np.repeat(sets, last - first)
        x, cost = group.solve(guesses[sets, first:last].reshape(len(w), -1), w, max_iter=_SCREEN)
        screened[sets, first:last] = x.reshape(n, last - first, -1)
        screen_cost[sets, first:last] = cost.reshape(n, last - first)
        keep = np.argsort(screen_cost[sets, :last], axis=1, kind="stable")[:, :keep_count]
        w = np.repeat(sets, keep.shape[1])
        x, cost = group.solve(screened[np.asarray(sets)[:, None], keep].reshape(len(w), -1), w)
        x, cost = x.reshape(n, keep.shape[1], -1), cost.reshape(n, keep.shape[1])
        pick = cost.argmin(axis=1)
        best[sets], best_cost[sets] = x[np.arange(n), pick], cost[np.arange(n), pick]
        reached[sets] = _same(cost, best_cost[sets][:, None]).sum(axis=1)
        tried[sets] = keep.shape[1]

    everyone = np.arange(count)
    limit = np.full(count, hops)  # misses in a row that end the hopping
    if adaptive and starts > FIRST[0]:
        stage(everyone, 0, FIRST[0], min(FIRST[1], polish))
        agreed = reached == tried
        limit[agreed] = min(FIRST[2], hops)
        if not agreed.all():
            stage(everyone[~agreed], FIRST[0], starts, polish)
    else:
        stage(everyone, 0, starts, polish)
    after_starts = best_cost.copy()

    free = group.free
    for size in (0.3, 0.1, 0.01):
        open_sets = np.arange(count)
        while len(open_sets) and len(free) and hops:
            sizes = limit[open_sets]
            w = np.repeat(open_sets, sizes)
            kicks = best[w]
            ends = np.cumsum(sizes)
            for i, a, b in zip(open_sets, ends - sizes, ends, strict=True):
                noise = rngs[i].standard_normal((b - a, len(free)))
                kicks[a:b, free] *= 1 + size * noise
            kicks = np.clip(kicks, group.lb[w], group.ub[w])
            held = np.setdiff1d(np.arange(kicks.shape[1]), free)
            kicks[:, held] = best[w][:, held]
            trial, chi2 = group.solve(kicks, w)
            j = np.array([a + chi2[a:b].argmin() for a, b in zip(ends - sizes, ends, strict=True)])
            found, low = trial[j], chi2[j]
            improved = ~_same(best_cost[open_sets], low)  # clearly lower
            best[open_sets[improved]], best_cost[open_sets[improved]] = found[improved], low[improved]
            open_sets = open_sets[improved]
            limit[open_sets] = hops  # something was missed: not easy data after all

    for i, s in enumerate(group.sets):
        info = ClusterFit(sets=[s.name], chi2=float(best_cost[i]), n_starts=int(tried[i]), n_reached_best=int(reached[i]),
                          improved_by_hopping=float(max(after_starts[i] - best_cost[i], 0.0)))
        yield group.numbers[i], (s.ids, best[i], info)


def fit_single_sets(prob, clusters, starts: int, polish: int, hops: int, seed: int,
                    adaptive: bool = True) -> dict:
    """{cluster number: (parameter ids, values, info)} for every cluster that is one set with something to fit."""
    layouts: dict[tuple, list] = {}
    for number, members in enumerate(clusters):
        if len(members) == 1 and members[0].ids:
            layouts.setdefault(_Group.layout(prob, members[0]), []).append((number, members[0]))
    done = {}
    for members in layouts.values():
        done.update(_search(prob, _Group(prob, members), starts, polish, hops, seed, adaptive))
    return done


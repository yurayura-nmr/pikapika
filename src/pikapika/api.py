"""What the command line, the web page and the agent server share: describe an input, fit it, explain the result."""
from __future__ import annotations

import re
from dataclasses import replace

from .fit.engine import fit
from .fit.errors import monte_carlo
from .io.inputfile import InputFile, Param
from .models.registry import MODELS, TITLES
from .report.curves import axes_for, panels, series_of
from .schemas.fit import FitResult


def list_models() -> list[dict]:
    return [
        {"function": name, "title": TITLES[name], "shared_parameters": list(spec.shared),
         "per_condition_parameters": [n for n, _ in spec.per_index],
         "hard_limits": {k: list(v) for k, v in spec.bounds.items()}}
        for name, spec in MODELS.items()
    ]


# two-state CPMG models that can stand in for each other on the same data
SWAPPABLE = ("CPMG_MEIBOOM", "CPMG_RICHARDS", "CPMG_CONST")
# (low, high, start) for parameters the input does not have
_NEW = {"KEX": (100.0, 5000.0, 1000.0), "PDW": (1e3, 1e7, 1e5), "DW": (100.0, 5000.0, 1000.0),
        "PAPB": (0.005, 0.2, 0.05)}


def models_for(doc: InputFile) -> list[str]:
    return list(SWAPPABLE) if doc.function in SWAPPABLE else [doc.function]


def convert(doc: InputFile, function: str) -> InputFile:
    """The same data under another two-state CPMG model.

    R20 and kex keep their definitions and sharing. The population product (PAPB) is shared by the same sets that
    share kex; the shift difference (DW, or PDW for Meiboom) belongs to each set.
    """
    if function == doc.function:
        return doc
    if function not in models_for(doc):
        raise ValueError(f"cannot fit {doc.function} data with {function}")
    params: list[Param] = []
    moved: dict[object, int] = {}

    def add(key, param) -> int:
        if key not in moved:
            moved[key] = len(params)
            params.append(param)
        return moved[key]

    def new(label, name) -> Param:
        low, high, init = _NEW[name]
        return Param(label, low, high, init)

    shared = MODELS[function].shared
    set_params = {}
    for name, ids in doc.set_params.items():
        old = {k.upper().split("_")[0]: (k, i) for k, i in ids.items() if not k.upper().startswith("R20")}
        out = {k: add(i, doc.params[i]) for k, i in ids.items() if k.upper().startswith("R20")}
        kex_key, kex = old.get("KEX", ("KEX", None))
        if "KEX" in shared:
            out[kex_key] = (add(kex, doc.params[kex]) if kex is not None
                            else add((name, "KEX"), new(f"{name}:KEX", "KEX")))
        if "PAPB" in shared:
            together = kex is not None and not doc.params[kex].label.startswith(f"{name}:")
            key = ("PAPB", kex) if together else (name, "PAPB")
            out["PAPB"] = add(key, new("PAPB" if together else f"{name}:PAPB", "PAPB"))
        for base in ("DW", "PDW"):
            if base in shared:
                out[base] = add((name, base), new(f"{name}:{base}", base))
        set_params[name] = out
    return replace(doc, function=function, params=params, set_params=set_params)


_FIXED = re.compile(r"fixed=(-?\d+\.?\d*(?:[eE][-+]?\d+)?)")


def _fixed_value(choice: str) -> float | None:
    """The value of a choice "fixed=0.5", else None."""
    found = _FIXED.fullmatch(choice)
    return float(found[1]) if found else None


def _canonical(choice: str) -> str:
    value = _fixed_value(choice)
    return choice if value is None else f"fixed={value:.10g}"


def _free(doc: InputFile, key: str, param: Param) -> Param:
    """The parameter as a free one: a fixed one gets the model's limits as its range and starts at its old value."""
    if not param.fixed:
        return param
    limits = MODELS[doc.function].bounds.get(key.upper().split("_")[0], (-1e6, 1e6))
    return replace(param, fixed=False, low=limits[0], high=limits[1], init=min(max(param.low, limits[0]), limits[1]))


def _choice(name: str, key: str, param: Param) -> str:
    """How a set's parameter is shared: "local", "fixed=value", "global", a group letter, or the input's own name."""
    label = param.label
    if label.startswith(f"{name}:"):
        return f"fixed={param.low:.10g}" if param.fixed else "local"
    if label.upper() in {key.upper(), key.upper().split("_")[0]}:
        return "global"
    group = re.fullmatch(re.escape(key) + "_([A-Z]{1,2})", label)
    return group[1] if group else label


_RANGE = re.compile(r"(-?\d+\.?\d*(?:[eE][-+]?\d+)?),(-?\d+\.?\d*(?:[eE][-+]?\d+)?),(rest|free)")


def _range_text(p: Param) -> str:
    """"low,high,rest" (the fit stays inside) or "low,high,free" (only the random starts begin there)."""
    return f"{p.low:.10g},{p.high:.10g},{'rest' if p.restrained else 'free'}"


def sharing(doc: InputFile) -> dict:
    """For every set and parameter, how it is shared and its range, and the parameter names in the order they appear."""
    sets = {name: {key: _choice(name, key, doc.params[i]) for key, i in ids.items()}
            for name, ids in doc.set_params.items()}
    ranges = {name: {key: _range_text(doc.params[i]) for key, i in ids.items() if not doc.params[i].fixed}
              for name, ids in doc.set_params.items()}
    columns = list(dict.fromkeys(key for ids in sets.values() for key in ids))
    spec = MODELS.get(doc.function)
    bounds = {key: list(spec.bounds[key.upper().split("_")[0]]) for key in columns
              if spec and key.upper().split("_")[0] in spec.bounds}  # the model's own limits, the widest range
    return {"columns": columns, "sets": sets, "ranges": ranges, "bounds": bounds}


def share(doc: InputFile, changes: dict) -> InputFile:
    """The input with the sharing and the ranges of parameters changed (see _share and _limits)."""
    ranges = {k: v for k, v in changes.items() if k.endswith("#range")}
    shared = _share(doc, {k: v for k, v in changes.items() if k not in ranges})
    return _limits(shared, ranges) if ranges else shared


def _limits(doc: InputFile, ranges: dict) -> InputFile:
    """ranges: {"K#range": {"low,high,rest": [set names]}}. "rest": the fit cannot leave low..high; "free": low..high
    is only where the random starts begin. A parameter shared by several sets changes for all of them. Fixed
    parameters are left alone."""
    params = list(doc.params)
    for key_range, choices in ranges.items():
        key = key_range[:-len("#range")]
        for text, names in choices.items():
            found = _RANGE.fullmatch(text)
            if not found:
                raise ValueError(f"not a range: {text!r}")
            low, high = sorted((float(found[1]), float(found[2])))
            if low == high:
                raise ValueError(f"the range of {key} is empty: {text!r}")
            for name in names:
                if name not in doc.sets:
                    raise ValueError(f"no data set named {name}")
                index = doc.set_params[name].get(key)
                if index is not None and not params[index].fixed:
                    old = params[index]
                    params[index] = replace(old, low=low, high=high, restrained=found[3] == "rest",
                                            init=min(max(old.init, low), high))
    return replace(doc, params=params)


def _share(doc: InputFile, changes: dict) -> InputFile:
    """The input with some parameters shared differently.

    changes: {parameter: {choice: [set names]}}, where the choice is "local" (the set has its own), "fixed=value" (its
    own, kept at that value), "global" or a group name. Sets with the same parameter and the same choice share one
    value; each parameter has its own groups. What is not named stays as in the input. Parameters a set does not have
    are ignored.
    """
    wanted: dict[tuple[str, str], str] = {}  # (set, parameter) -> choice, only where it differs from the input
    shown = sharing(doc)["sets"]
    for key, choices in changes.items():
        for choice, names in choices.items():
            if not re.fullmatch(r"[^\s#:]{1,40}", choice):
                raise ValueError(f"not a group name: {choice!r}")
            if choice.startswith("fixed=") and _fixed_value(choice) is None:
                raise ValueError(f"not a number to fix at: {choice!r}")
            choice = _canonical(choice)
            for name in names:
                if name not in doc.sets:
                    raise ValueError(f"no data set named {name}")
                if shown[name].get(key, choice) != choice:
                    wanted[name, key] = choice
    if not wanted:
        return doc

    # changed sets join the input's parameter for that choice, or get a new one together
    existing: dict[tuple[str, str], int] = {}
    for name, ids in doc.set_params.items():
        for key, index in ids.items():
            if (name, key) not in wanted and shown[name][key] != "local" and _fixed_value(shown[name][key]) is None:
                existing.setdefault((key, shown[name][key]), index)
    together: dict[tuple[str, str], list[Param]] = {}
    for (name, key), choice in wanted.items():
        if choice != "local" and _fixed_value(choice) is None and (key, choice) not in existing:
            together.setdefault((key, choice), []).append(doc.params[doc.set_params[name][key]])
    taken = {p.label for p in doc.params}
    created = {}
    for (key, choice), found in together.items():
        label = key if choice == "global" else f"{key}_{choice}" if re.fullmatch("[A-Z]{1,2}", choice) else choice
        while label in taken:
            label += "_"
        taken.add(label)
        free = [_free(doc, key, p) for p in found]
        first = next((q for p, q in zip(found, free, strict=True) if not p.fixed), free[0])
        created[key, choice] = replace(first, label=label, low=min(p.low for p in free), high=max(p.high for p in free))

    params: list[Param] = []
    moved: dict[object, int] = {}

    def add(where, param) -> int:
        if where not in moved:
            moved[where] = len(params)
            params.append(param)
        return moved[where]

    set_params: dict[str, dict[str, int]] = {}
    for name, ids in doc.set_params.items():
        set_params[name] = out = {}
        for key, index in ids.items():
            choice = wanted.get((name, key))
            if choice is None:
                out[key] = add(index, doc.params[index])
            elif choice == "local":
                out[key] = add((name, key), replace(_free(doc, key, doc.params[index]), label=f"{name}:{key}"))
            elif (value := _fixed_value(choice)) is not None:
                out[key] = add((name, key), Param(f"{name}:{key}", value, value, value, fixed=True))
            elif (key, choice) in existing:
                out[key] = add(existing[key, choice], doc.params[existing[key, choice]])
            else:
                out[key] = add((key, choice), created[key, choice])
    return replace(doc, params=params, set_params=set_params)


def exclude(doc: InputFile, names) -> InputFile:
    """The input without these data sets. Parameters only they used go too, so they do not count as free."""
    unknown = sorted(set(names) - set(doc.sets))
    if unknown:
        raise ValueError(f"no data set named {', '.join(unknown)}")
    if not names:
        return doc
    sets = {n: points for n, points in doc.sets.items() if n not in set(names)}
    used = sorted({i for n in sets for i in doc.set_params[n].values()})
    new = {old: k for k, old in enumerate(used)}
    set_params = {n: {key: new[i] for key, i in doc.set_params[n].items()} for n in sets}
    return replace(doc, sets=sets, set_params=set_params, params=[doc.params[i] for i in used])


def describe(doc: InputFile) -> dict:
    used = [i for ids in doc.set_params.values() for i in set(ids.values())]
    return {
        "function": doc.function,
        "supported": doc.function in MODELS,
        "models": models_for(doc),
        "titles": {m: TITLES.get(m, m) for m in [doc.function, *models_for(doc)]},
        "sets": [{"name": n, "points": len(p)} for n, p in doc.sets.items()],
        "n_points": sum(len(p) for p in doc.sets.values()),
        "n_parameters": len(doc.params),
        "n_fixed": sum(p.fixed for p in doc.params),
        "shared_parameters": sorted({doc.params[i].label for i in used if used.count(i) > 1}),
        "has_errors": doc.weighted,
    }


def run_fit(doc: InputFile, *, starts: int = 30, seed: int = 0, jobs: int = 1, mc: int = 0) -> FitResult:
    if doc.function not in MODELS:
        raise NotImplementedError(f"FUNCTION {doc.function or '(none)'} is not supported")
    if not any(doc.sets.values()):
        raise ValueError("the input has no data")
    result = fit(doc, starts=starts, seed=seed, jobs=jobs)
    return monte_carlo(doc, result, mc, seed=seed, jobs=jobs) if mc else result


def _limit_hit(value: float, low: float, high: float) -> float | None:
    """The limit the value is within 0.1% of (limits of zero: within a tiny fraction of the range)."""
    return next((lim for lim in (low, high) if abs(value - lim) <= (1e-3 * abs(lim) or 1e-7 * (high - low))), None)


def warnings(doc: InputFile, result: FitResult) -> list[str]:
    """Things to look at before trusting the numbers."""
    out = []
    spec = MODELS[doc.function]
    at_limit: dict[tuple[str, float], list[str]] = {}
    at_own: dict[tuple[str, float, float, float], list[str]] = {}  # at a range the user set with REST
    for name, s in result.sets.items():
        for key, value in s.params.items():
            index = doc.set_params[name][key]
            if doc.params[index].fixed:
                continue
            limits = spec.bounds.get(key.upper().split("_")[0])
            own = doc.params[index].restrained
            if own:
                limits = (doc.params[index].low, doc.params[index].high)
            hit = _limit_hit(value, *limits) if limits else None
            if hit is None:
                continue
            if own:
                at_own.setdefault((key, hit, *limits), []).append(name)
            else:
                at_limit.setdefault((key, hit), []).append(name)
    for (key, value), sets in at_limit.items():
        where = sets[0] if len(sets) == 1 else f"{len(sets)} sets"
        out.append(f"{key} = {value:.4g} sits at its limit ({where}): the data may not determine it. Consider fixing it "
                   f"(for example at {value:.4g}) or restraining it: FIXED or REST in the input file, or the sharing "
                   "table of the web page")
    for (key, value, low, high), sets in at_own.items():
        where = sets[0] if len(sets) == 1 else f"{len(sets)} sets"
        out.append(f"{key} = {value:.4g} sits at the edge of the range you set ({low:.4g} to {high:.4g}, {where}): "
                   "the data want a value outside it, or do not determine it. Consider fixing it "
                   f"(for example at {value:.4g}): FIXED in the input file, or the sharing table of the web page")
    for cluster in result.clusters:
        if cluster.n_starts > 1 and cluster.n_reached_best == 1:
            which = cluster.sets[0] if len(cluster.sets) == 1 else f"the group of {len(cluster.sets)} sets"
            out.append(f"only 1 of {cluster.n_starts} starts reached the best fit for {which}: "
                       "try more starts or another seed")
    dof = result.n_points - result.n_free
    if dof <= 0:
        out.append("as many free parameters as data points or more: errors and chi2 mean little")
    elif doc.weighted and result.chi2 / dof > 2:
        out.append(f"reduced chi2 is {result.chi2 / dof:.3g}: the model does not explain the data within the errors")
    if not doc.weighted:
        out.append("the input has no errors: chi2 is the plain sum of squares")
    return out


def summary(doc: InputFile, result: FitResult) -> dict:
    dof = result.n_points - result.n_free
    return {
        "function": result.function,
        "chi2": result.chi2,
        "n_points": result.n_points,
        "n_parameters": result.n_free,
        "dof": dof,
        "reduced_chi2": result.chi2 / dof if dof > 0 else None,
        "monte_carlo": result.monte_carlo,
        "warnings": warnings(doc, result),
        "sets": [{"name": n, "chi2": s.chi2, "points": s.n_points, "params": s.params, "se": s.se}
                 for n, s in result.sets.items()],
    }


def compare(first: FitResult, second: FitResult) -> dict:
    """Two fits of the same points: chi2, parameters, information criteria and, for nested models, an F-test.

    chi2 is taken as -2 ln(likelihood) up to a constant (Gaussian errors), so AIC = chi2 + 2k, BIC = chi2 + k ln n and
    AICc adds 2k(k+1)/(n-k-1). The F-test asks whether the extra parameters of the larger model earn their keep; it is
    valid only when the smaller model is a special case of the larger one (for example shared parameters against
    separate ones). AIC and BIC do not need that.
    """
    import math

    from scipy import stats

    if first.n_points != second.n_points:
        raise ValueError(f"the fits use {first.n_points} and {second.n_points} points: compare fits of the same data")

    def row(r: FitResult) -> dict:
        n, k = r.n_points, r.n_free
        aic = r.chi2 + 2 * k
        return {"function": r.function, "chi2": r.chi2, "n_points": n, "n_parameters": k, "dof": n - k,
                "aic": aic, "aicc": aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else None,
                "bic": r.chi2 + k * math.log(n)}

    rows = [row(first), row(second)]
    out: dict = {"fits": rows}
    for name in ("aic", "aicc", "bic"):
        values = [r[name] for r in rows]
        if None not in values:
            out[f"lowest_{name}"] = "first" if values[0] <= values[1] else "second"
    small, large = sorted(range(2), key=lambda i: (rows[i]["n_parameters"], -rows[i]["chi2"]))
    extra = rows[large]["n_parameters"] - rows[small]["n_parameters"]
    if extra > 0 and rows[large]["dof"] > 0:
        gain = rows[small]["chi2"] - rows[large]["chi2"]
        f = (gain / extra) / (rows[large]["chi2"] / rows[large]["dof"])
        out["f_test"] = {"simpler": ("first", "second")[small], "larger": ("first", "second")[large],
                         "extra_parameters": extra, "chi2_gain": gain, "F": f,
                         "p_value": float(stats.f.sf(f, extra, rows[large]["dof"])),
                         "note": "valid only if the simpler model is a special case of the larger one"}
    else:
        out["f_test"] = None
    return out


def set_detail(doc: InputFile, result: FitResult, name: str, samples: int = 200,
               base_mhz: float | None = None) -> dict:
    """Data, residuals and model curve of one set, grouped into plot panels."""
    if name not in result.sets:
        raise KeyError(f"no data set named {name!r}")

    def numbers(a):
        return None if a is None else [float(v) for v in a]

    series = series_of(doc, result, name, samples, base_mhz)
    axes = axes_for(doc.function)
    return {
        "name": name,
        "x_label": axes.x_label,
        "y_label": axes.y_label,
        "params": result.sets[name].params,
        "se": result.sets[name].se,
        "chi2": result.sets[name].chi2,
        "panels": [
            [{"label": s.label, "x": numbers(s.x), "y": numbers(s.y), "err": numbers(s.err),
              "residual": numbers(s.residual), "curve_x": numbers(s.curve_x), "curve_y": numbers(s.curve_y)}
             for s in panel]
            for panel in panels(doc.function, series)
        ],
    }

"""Agent tools over the Model Context Protocol: JSON-RPC 2.0, one message per line on stdin/stdout.

Standard library only. Files are read and written on this machine with the user's rights; an existing file is not
overwritten unless the call says so. Nothing is sent anywhere.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

from .. import __version__, api
from ..io.inputfile import read_input
from ..schemas.fit import FitResult

PROTOCOL = "2025-06-18"
_PATH = {"type": "string", "description": "path of a pika.in file"}


def _schema(required: list[str], **properties) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


TOOLS = {
    "list_models": ("Models pikapika can fit, with their parameters and hard limits.", _schema([])),
    "inspect_input": ("Read an input file without fitting: model, data sets, parameter counts.",
                      _schema(["input"], input=_PATH)),
    "get_sharing": (("How each parameter of each data set is shared: local (its own value), global, a group letter, or "
                     "fixed=value, with its range (low,high,rest: the fit stays inside; free: only the random starts "
                     "begin there). Read this before changing the sharing in a fit."),
                    _schema(["input"], input=_PATH)),
    "fit": (("Global fit of an input file. Returns chi2, parameters per data set and warnings to check before trusting "
             "them. Save with result_path to look at single sets or plot later without fitting again."),
            _schema(["input"], input=_PATH,
                    starts={"type": "integer", "minimum": 1, "default": 30, "description": "random starts"},
                    seed={"type": "integer", "default": 0},
                    exclude={"type": "array", "items": {"type": "string"}, "description": "data sets to leave out"},
                    model={"type": "string",
                           "description": "fit the same CPMG data with another two-state model (see inspect_input: models)"},
                    sharing={"type": "object",
                             "description": ("change how parameters are shared: {parameter: {choice: [data sets]}}, e.g. "
                                             "{\"KEX_0\": {\"A\": [\"45-HN\", \"48-HN\"], \"local\": [\"70-HN\"]}}. The choice is "
                                             "local, global, a group letter, or fixed=value. Sets with the same choice share "
                                             "one value; what is not named stays as in the input. A range is set with the key "
                                             "\"PARAMETER#range\": {\"low,high,rest\": [data sets]} (rest: the fit must stay "
                                             "inside; free: only the random starts begin there). Parameter names: get_sharing."),
                             "additionalProperties": {"type": "object", "additionalProperties": {
                                 "type": "array", "items": {"type": "string"}}}},
                    monte_carlo={"type": "integer", "minimum": 0, "default": 0,
                                 "description": "repeats for parameter errors (0: none)"},
                    jobs={"type": "integer", "minimum": 1, "default": 1, "description": "parallel processes"},
                    result_path={"type": "string", "description": "write the full result (JSON) here"},
                    csv_path={"type": "string", "description": "write the parameter table here"},
                    plots_path={"type": "string", "description": "write plots here (.pdf or .png)"},
                    max_sets={"type": "integer", "minimum": 0, "default": 40,
                              "description": "data sets listed in the answer"},
                    overwrite={"type": "boolean", "default": False})),
    "compare": (("Compare two saved fits of the same data (for example shared against separate parameters): chi2, number "
                 "of parameters, AIC, AICc, BIC and, when one fit has more parameters, an F-test of whether they are "
                 "justified (valid only if the simpler model is a special case of the larger). Lower chi2 alone is not "
                 "evidence: a model with more parameters always fits at least as well."),
                _schema(["first", "second"], first={"type": "string", "description": "result_path of one fit"},
                        second={"type": "string", "description": "result_path of the other fit"})),
    "map_structure": (("Put a fitted value of every residue on a structure: writes PREFIX.pdb (the B-factor of each residue is "
                       "its value, 0 = none), PREFIX.pml (PyMOL) and PREFIX.cxc (ChimeraX) scripts that colour by it, and "
                       "PREFIX.csv. quantity rex (default) is Rex taken from the FITTED curve (model R2eff at the lowest "
                       "minus the highest CPMG frequency, in one field); or a fitted parameter such as KEX, DW, PAPB. "
                       "Residues whose fit is not better than a flat line (F-test, p > alpha) get no value, so noise does "
                       "not colour the structure. Residues are matched by the number at the start of the data set name; "
                       "use offset if the structure is numbered differently. A name with several residues (A116+I218, "
                       "overlapped peaks) gets no value. Check the returned lists of residues without value or not in "
                       "the structure."),
                      _schema(["input", "pdb", "output_prefix"], input=_PATH,
                              pdb={"type": "string", "description": "path of the structure (.pdb)"},
                              output_prefix={"type": "string", "description": "path without extension for the four files"},
                              result_path={"type": "string", "description": "a saved fit of this input (default: fit now)"},
                              quantity={"type": "string", "default": "rex"},
                              field={"type": "number", "description": "field ratio to take Rex from (default: the highest)"},
                              alpha={"type": "number", "default": 0.01, "description": "p-value limit against a flat line; 1 keeps all"},
                              offset={"type": "integer", "default": 0, "description": "added to the residue numbers of the data sets"},
                              chains={"type": "string", "description": "letters of the chains to colour (default all)"},
                              max_value={"type": "number", "description": "top of the colour scale (default the largest value); set it when one large value makes the others look alike"},
                              min_value={"type": "number", "description": "residues below this value get no value; also the bottom of the scale (default 0)"},
                              starts={"type": "integer", "minimum": 1, "default": 30},
                              overwrite={"type": "boolean", "default": False})),
    "get_set": ("One data set of a saved result: parameters, and each point with its residual.",
                _schema(["input", "result_path", "set"], input=_PATH,
                        result_path={"type": "string"}, set={"type": "string"})),
    "plot": ("Plot a saved result: data, fitted curves and residuals.",
             _schema(["input", "result_path", "output"], input=_PATH, result_path={"type": "string"},
                     output={"type": "string", "description": ".pdf, or .png (one file per page)"},
                     max_pages={"type": "integer", "minimum": 1},
                     style={"type": "string", "enum": ["analysis", "publication"], "default": "analysis",
                            "description": "publication: data, error bars and curves only"},
                     ylim={"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                           "description": "publication only: y range of every panel"},
                     overwrite={"type": "boolean", "default": False})),
}


def _target(path: str, overwrite: bool, suffixes: tuple[str, ...]) -> Path:
    out = Path(path)
    if out.suffix.lower() not in suffixes:
        raise ValueError(f"{out.name}: expected a {' or '.join(suffixes)} file")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass overwrite=true to replace it")
    if not out.parent.is_dir():
        raise FileNotFoundError(f"no folder {out.parent}")
    return out


def _check_sharing(sharing) -> dict:
    """sharing must be {parameter: {choice: [data sets]}}; say so in words when it is not."""
    ok = isinstance(sharing, dict) and all(
        isinstance(choices, dict) and all(isinstance(names, list) and all(isinstance(n, str) for n in names)
                                          for names in choices.values()) for choices in sharing.values())
    if not ok:
        raise ValueError('sharing must look like {"KEX_0": {"A": ["45-HN", "48-HN"], "local": ["70-HN"]}}: '
                         "parameter, then choice, then a list of data set names")
    return sharing


def _load(input_path: str, result_path: str):
    doc = read_input(input_path)
    result = FitResult.model_validate_json(Path(result_path).read_text(encoding="utf-8"))
    if result.function != doc.function or set(result.sets) - set(doc.sets):
        raise ValueError(f"{result_path} is not a result for {input_path}")
    return doc, result


def list_models():
    return {"models": api.list_models()}


def inspect_input(input):
    return api.describe(read_input(input))


def fit(input, starts=30, seed=0, monte_carlo=0, jobs=1, result_path=None, csv_path=None, plots_path=None,
        max_sets=40, overwrite=False, exclude=(), model=None, sharing=None):
    # check the outputs before spending time on the fit
    result_file = result_path and _target(result_path, overwrite, (".json",))
    csv_file = csv_path and _target(csv_path, overwrite, (".csv",))
    plots_file = plots_path and _target(plots_path, overwrite, (".pdf", ".png"))
    doc = read_input(input)
    if model:
        doc = api.convert(doc, model.upper())
    if sharing:
        doc = api.share(doc, _check_sharing(sharing))
    doc = api.exclude(doc, exclude)
    if plots_file and not overwrite:
        from ..report.plots import plot_files, refuse_existing

        refuse_existing(plot_files(doc, plots_file))
    result = api.run_fit(doc, starts=starts, seed=seed, jobs=jobs, mc=monte_carlo)
    out = api.summary(doc, result)
    written = []
    if result_file:
        result_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        written.append(str(result_file))
    if csv_file:
        from ..report.table import save_csv

        save_csv(result, csv_file)
        written.append(str(csv_file))
    if plots_file:
        from ..report.plots import save_plots

        written += [str(p) for p in save_plots(doc, result, plots_file, overwrite=overwrite)]
    omitted = len(out["sets"]) - max_sets
    out["sets"] = out["sets"][:max_sets]
    if omitted > 0:
        out["sets_not_listed"] = omitted
    out["written"] = written
    return out


def get_sharing(input):
    return api.sharing(read_input(input))


def compare(first, second):
    results = [FitResult.model_validate_json(Path(p).read_text(encoding="utf-8")) for p in (first, second)]
    return api.compare(*results)


def get_set(input, result_path, set):
    doc, result = _load(input, result_path)
    detail = api.set_detail(doc, result, set, samples=2)
    for panel in detail["panels"]:
        for series in panel:
            del series["curve_x"], series["curve_y"]
    return detail


def map_structure(input, pdb, output_prefix, result_path=None, quantity="rex", field=None, alpha=0.01, offset=0,
                  chains=None, max_value=None, min_value=None, starts=30, overwrite=False):
    from ..structure import write_files

    doc, result = _load(input, result_path) if result_path else (None, None)
    if doc is None:
        doc = read_input(input)
        result = api.run_fit(doc, starts=starts)
    return write_files(doc, result, pdb, output_prefix, overwrite, quantity=quantity, field=field, alpha=alpha,
                       offset=offset, chains=chains, largest=max_value, smallest=min_value)


def plot(input, result_path, output, max_pages=None, overwrite=False, style="analysis", ylim=None):
    target = _target(output, overwrite, (".pdf", ".png"))
    doc, result = _load(input, result_path)
    from ..report.plots import save_plots

    return {"written": [str(p) for p in save_plots(doc, result, target, max_pages=max_pages,
                                                overwrite=overwrite, style=style, ylim=ylim)]}


_FUNCTIONS = {f.__name__: f for f in (list_models, inspect_input, get_sharing, fit, compare, map_structure, get_set, plot)}


def call(name: str, arguments: dict) -> dict:
    """Run a tool; failures come back as results the agent can read."""
    try:
        if name not in _FUNCTIONS:
            raise KeyError(f"no tool {name!r}")
        allowed = TOOLS[name][1]["properties"]
        unknown = set(arguments) - set(allowed)
        if unknown:
            raise TypeError(f"unknown argument(s): {', '.join(sorted(unknown))}")
        with contextlib.redirect_stdout(sys.stderr):  # stdout carries the protocol
            value = _FUNCTIONS[name](**arguments)
        return {"content": [{"type": "text", "text": json.dumps(value, allow_nan=False, default=float)}],
                "isError": False}
    except Exception as exc:  # noqa: BLE001 - whatever went wrong, tell the agent
        return {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}


def handle(message: dict) -> dict | None:
    """The response to one request, or None for a notification."""
    method, request_id = message.get("method"), message.get("id")
    if request_id is None:
        return None
    params = message.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                  "serverInfo": {"name": "pikapika", "version": __version__}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{"name": n, "description": d, "inputSchema": s} for n, (d, s) in TOOLS.items()]}
    elif method == "tools/call":
        result = call(params.get("name", ""), params.get("arguments") or {})
    else:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def serve(stdin=None, stdout=None) -> None:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        if not line.strip():
            continue
        try:
            response = handle(json.loads(line))
        except (json.JSONDecodeError, AttributeError):
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not a JSON-RPC message"}}
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()

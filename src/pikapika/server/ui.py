"""A web page for fitting, served from this machine only. Standard library, no internet access.

The browser sends the input file's bytes; the server never opens paths named by the page. Requests must carry the
token printed at startup and name this host, so other web pages cannot drive the server.
"""
from __future__ import annotations

import json
import os
import secrets
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .. import api
from ..io.inputfile import parse_input, rewrite

MAX_UPLOAD = 20_000_000
STALE = ("this tab does not belong to the pikapika that is running: "
         "open the address printed in the terminal (after \"pikapika is at\")")


class Server(ThreadingHTTPServer):
    # on Windows, address reuse lets a second server take a port that is in use, and requests go to either one
    allow_reuse_address = os.name != "nt"


class State:
    """One fit at a time; the last one stays available."""

    def __init__(self, token: str, spectra=None, start=None):
        self.token = token
        self.start_input = start  # (name, text) of an input file given on the command line, opened by the page
        self.spectra = spectra  # given on the command line only: the page cannot name folders
        self.lock = threading.Lock()
        self.status, self.message, self.name = "idle", "", ""
        self.started = self.elapsed = 0.0
        self.doc = self.result = None
        self.uploads = None  # spectra sent by the page
        self.made, self.shared, self.repicked = False, False, {}  # input made from the uploads; re-picked peaks

    def upload(self, group: str, name: str, content: bytes, first: bool) -> None:
        from .uploads import Uploads

        with self.lock:
            if first or self.uploads is None:
                self.uploads = Uploads()
            self.uploads.add(group, name, content)

    def extract(self, shared: bool) -> dict:
        with self.lock:
            if self.status == "running":
                raise RuntimeError("wait until the fit has finished")
            if self.uploads is None:
                raise ValueError("no files were chosen")
            text, report, self.spectra = self.uploads.extract(shared)
            self.made, self.shared, self.repicked = True, shared, {}
        return {"input": text, **report}

    def repick(self, set_name: str, inv_tcp: float, y: float, mixing: bool, x_ppm: float, y_ppm: float,
               apply: bool) -> dict:
        """Measure a point's peak at another position; with `apply`, make that the position for its plane."""
        with self.lock:
            if self.status == "running":
                raise RuntimeError("wait until the fit has finished")
            if self.spectra is None:
                raise ValueError("no spectra are loaded")
            points = self.doc.sets.get(set_name, []) if self.doc else []
            this = next((p for p in points if abs(p.inv_tcp - inv_tcp) < 1e-6 and abs(p.y - y) < 1e-9), None)
            if this is None:
                raise ValueError("no such data point")
            series = () if mixing else [(p.inv_tcp, p.y) for p in points if p.field_ratio == this.field_ratio]
            found = self.spectra.remeasure(set_name, inv_tcp, y, x_ppm, y_ppm, series, mixing)
            found["can_apply"] = self.made
            if not apply:
                return found
            if not self.made:
                raise ValueError("a point can only be replaced when the input was made from the planes in this page")
            if found["value_new"] is None:
                raise ValueError("the intensity there is zero or negative")
            self.repicked[found["file"], found["label"]] = (x_ppm, y_ppm)
            text, report, self.spectra = self.uploads.extract(self.shared, self.repicked)
        return {**found, "input": text, **report}

    def _reference(self):
        """The reference plane: of the spectra in use, else of the planes the page has sent."""
        with self.lock:
            spectra = self.spectra
            if spectra is None and self.uploads is not None:
                spectra = self.uploads.attach()
            reference = spectra.reference_file() if spectra is not None else None
        if reference is None:
            raise ValueError("no reference plane is loaded: choose the planes in step 3 first")
        return reference

    def picks(self, sigma: float) -> dict:
        """The reference plane thinned for drawing, with the peaks the picker finds in it."""
        from ..picking import grid, pick
        from ..spectra import read_nv

        reference = self._reference()
        if not 1 <= sigma <= 1000:
            raise ValueError("sigma must be between 1 and 1000")
        data, x, y = read_nv(reference)
        found, info = pick(data, x, y, sigma)
        return {"file": reference.name, **info, **grid(data, x, y),
                "picks": [{"name": p.name, "x": p.x_ppm, "y": p.y_ppm, "height": p.height} for p in found]}

    def picks_file(self, sigma: float) -> tuple[bytes, str]:
        from ..picking import pick, xpk_text
        from ..spectra import read_nv

        reference = self._reference()
        data, x, y = read_nv(reference)
        found, _ = pick(data, x, y, sigma)
        return xpk_text(found, reference.name, x, y).encode(), f"{reference.stem}_picked.xpk"

    def attach(self, set_names) -> dict:
        """Use the uploaded planes for the hover display of the input that is being fitted."""
        with self.lock:
            if self.uploads is None:
                raise ValueError("no files were chosen")
            spectra = self.uploads.attach()
            self.spectra = spectra
            self.made = False  # the input is the user's own, not made from these planes
        found, missing = spectra.matches(list(set_names))
        planes, _ = spectra.groups[0]
        return {"planes": len(planes), "peaks": len(planes[0].peaks) if planes else 0, "found": found,
                "missing": missing}

    def start(self, name: str, raw: bytes, options: dict, model: str = "", skip=(), changes=None) -> None:
        with self.lock:
            if self.status == "running":
                raise RuntimeError("a fit is already running")
            doc = parse_input(raw)
            if model:
                doc = api.convert(doc, model.upper())
            doc = api.exclude(api.share(doc, changes or {}), skip)
            if not any(doc.sets.values()):
                raise ValueError("no data left to fit")
            if not api.describe(doc)["supported"]:
                raise ValueError(f"FUNCTION {doc.function or '(none)'} is not supported")
            self.status, self.message, self.name = "running", "", name
            self.started, self.doc, self.result = time.monotonic(), None, None
        threading.Thread(target=self._run, args=(doc, options), daemon=True).start()

    def _run(self, doc, options) -> None:
        try:
            result = api.run_fit(doc, **options)
        except Exception as exc:  # noqa: BLE001 - shown on the page
            traceback.print_exc()
            with self.lock:
                self.status, self.message = "error", f"{type(exc).__name__}: {exc}"
            return
        with self.lock:
            self.doc, self.result = doc, result
            self.status, self.elapsed = "done", time.monotonic() - self.started

    def report(self) -> dict:
        with self.lock:
            elapsed = time.monotonic() - self.started if self.status == "running" else self.elapsed
            return {"status": self.status, "message": self.message, "name": self.name, "seconds": elapsed,
                    "spectra": self.spectra is not None}


def _mhz(query: dict) -> float | None:
    """The optional spectrometer frequency of field ratio 1, for MHz labels."""
    value = float(query["mhz"]) if query.get("mhz") else None
    if value is not None and not 1 <= value <= 2000:
        raise ValueError("the field must be between 1 and 2000 MHz")
    return value


def _download(state: State, kind: str, ylim: tuple[float, float] | None = None,
              base_mhz: float | None = None) -> tuple[bytes, str]:
    stem = Path(state.name).stem or "fit"
    if kind == "json":
        return state.result.model_dump_json(indent=2).encode(), f"{stem}.json"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (f"{stem}_figures.pdf" if kind == "figures" else f"{stem}.{kind}")
        if kind == "csv":
            from ..report.table import save_csv

            save_csv(state.result, path)
        elif kind == "pdf":
            from ..report.plots import save_plots

            save_plots(state.doc, state.result, path, base_mhz=base_mhz)
        elif kind == "figures":
            from ..report.plots import save_plots

            save_plots(state.doc, state.result, path, style="publication", ylim=ylim, base_mhz=base_mhz)
        else:
            raise ValueError(f"unknown download {kind!r}")
        return path.read_bytes(), path.name


def _made(state: State, pdb: bytes, query: dict, stem: str) -> dict:
    from ..structure import build

    if state.result is None:
        raise ValueError("no result yet: fit first")
    field = query.get("field", "")
    return build(state.doc, state.result, pdb.decode("latin-1"), stem, query.get("quantity", "rex") or "rex",
                 float(field) if field else None, float(query.get("alpha", "0.01") or 0.01),
                 int(query.get("offset", "0") or 0), query.get("chains") or None,
                 float(query["max"]) if query.get("max") else None, float(query["min"]) if query.get("min") else None)


def _structure_view(state: State, pdb: bytes, query: dict) -> dict:
    """What the page's 3D viewer needs: the PDB with the values as B-factors, the scale, and which data set is where."""
    made = _made(state, pdb, query, "view")
    report = made["report"]
    return {"pdb": made["pdb"], "label": report["quantity"], "min": report["smallest"], "max": report["largest"],
            "residues": made["values"], "no_value": report["no_value"], "not_in_structure": report["not_in_structure"]}


def _structure(state: State, pdb: bytes, query: dict) -> tuple[bytes, str]:
    """A zip with the structure coloured by a fitted value: PDB with B-factors, PyMOL and ChimeraX scripts, a table."""
    import io
    import zipfile

    stem = (Path(state.name).stem or "fit") + "_structure"
    made = _made(state, pdb, query, stem)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for key, ext in (("pdb", ".pdb"), ("pml", ".pml"), ("cxc", ".cxc"), ("csv", ".csv")):
            archive.writestr(stem + ext, made[key].encode("latin-1" if key == "pdb" else "utf-8"))
        report = made["report"]
        archive.writestr(stem + "_readme.txt", (
            f"{report['quantity']} on the structure: {len(report['residues_with_value'])} of "
            f"{report['residues_in_structure']} residues have a value (colour scale {report['smallest']:.4g} to {report['largest']:.4g}).\n"
            "Open the .pml in PyMOL or the .cxc in ChimeraX, with the .pdb in the same folder. 0 in the B-factor column "
            "means no value.\nResidues without a value, and why:\n" +
            "".join(f"  {item['set']}: {item['why']}\n" for item in report["no_value"]) +
            ("Data sets whose residue is not in the structure (check the offset): " +
             ", ".join(map(str, report["not_in_structure"])) + "\n" if report["not_in_structure"] else "")))
    return out.getvalue(), stem + ".zip"


def _peak(state: State, query: dict):
    """The peak behind a data point; a ValueError says in words why there is none."""
    name, nu, y = query.get("set", ""), float(query.get("inv_tcp", "nan")), float(query.get("y", "nan"))
    points = state.doc.sets.get(name, [])
    if state.spectra is None:
        raise ValueError("no spectra are loaded for this input: open it with `pikapika ui pika.in` (made by extract), "
                         "name the folder with --spectra, or choose the planes in step 3")
    mixing = state.doc.function == "CLEANEX"  # by residue and mixing time
    if mixing:
        this = next((p for p in points if abs(p.columns[0] - nu) < 1e-9 and abs(p.y - y) < 1e-9), None)
    else:
        this = next((p for p in points if abs(p.inv_tcp - nu) < 1e-6 and abs(p.y - y) < 1e-9), None)
    if this is None:
        raise ValueError("this point is not in the fitted input")
    series = () if mixing else [(p.inv_tcp, p.y) for p in points if p.field_ratio == this.field_ratio]
    try:
        found = (state.spectra.peak(name, nu, y, mixing=True) if mixing
                 else state.spectra.peak(name, this.inv_tcp, this.y, series))
    except FileNotFoundError as exc:
        raise ValueError(f"the plane file {Path(exc.filename).name} is not there any more: load the planes again") from None
    if found is None:
        raise ValueError(state.spectra.why_not(name, nu if mixing else this.inv_tcp, y if mixing else this.y, series, mixing))
    return found


class Handler(BaseHTTPRequestHandler):
    state: State  # set by make_server

    def log_message(self, *args):  # keep the terminal quiet
        pass

    def _send(self, body: bytes, kind: str = "application/json", status: int = 200, name: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if name:
            safe = "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in name)
            self.send_header("Content-Disposition", f'attachment; filename="{safe}"')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, status: int = 200):
        self._send(json.dumps(value).encode(), status=status)

    def _allowed(self, need_token: bool = True) -> bool:
        port = self.server.server_address[1]
        if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return False
        return not need_token or secrets.compare_digest(self.headers.get("X-Token", ""), self.state.token)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/favicon.ico":  # browsers ask without the token; there is no icon
            return self._send(b"", "image/x-icon", 204)
        if url.path == "/":
            if not self._allowed(need_token=False):
                return self._json({"error": "forbidden"}, 403)
            page = resources.files(__package__).joinpath("ui.html").read_bytes()
            return self._send(page, "text/html; charset=utf-8")
        if not self._allowed():
            return self._json({"error": STALE}, 403)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        state = self.state
        try:
            if url.path == "/api/status":
                return self._json(state.report())
            if url.path == "/api/start":
                name, text = state.start_input or ("", "")
                return self._json({"name": name, "input": text})
            if url.path == "/api/viewer/status":
                from .. import viewer

                return self._json({"installed": viewer.available(), "version": viewer.VERSION, "licence": viewer.LICENCE,
                                   "host": "cdn.jsdelivr.net", "size": "1.3 MB", "file": str(viewer.path())})
            if url.path == "/api/viewer.js":
                from .. import viewer

                code = viewer.read()
                if code is None:
                    return self._json({"error": "the 3D viewer is not installed"}, 404)
                return self._send(code, "text/javascript; charset=utf-8")
            if url.path == "/api/picks":
                if query.get("download") == "1":
                    body, name = state.picks_file(float(query.get("sigma", "8")))
                    return self._send(body, "application/octet-stream", name=name)
                return self._json(state.picks(float(query.get("sigma", "8"))))
            if state.result is None:
                return self._json({"error": "no result yet"}, 404)
            if url.path == "/api/peak":
                return self._json(_peak(state, query))
            if url.path == "/api/result":
                return self._json(api.summary(state.doc, state.result))
            if url.path == "/api/set":
                return self._json(api.set_detail(state.doc, state.result, query.get("name", ""),
                                                 base_mhz=_mhz(query)))
            if url.path == "/api/download":
                low, high = query.get("ymin", ""), query.get("ymax", "")
                if bool(low) != bool(high):
                    raise ValueError("give both y limits or neither")
                body, name = _download(state, query.get("kind", ""), (float(low), float(high)) if low else None,
                                       _mhz(query))
                return self._send(body, "application/octet-stream", name=name)
        except ImportError:
            return self._json({"error": "PDF plots need matplotlib"}, 400)
        except (KeyError, ValueError) as exc:
            return self._json({"error": str(exc)}, 400)
        return self._json({"error": "not found"}, 404)

    def _extract(self, query: dict):
        try:
            return self._json(self.state.extract(query.get("shared") == "1"))
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001 - files that cannot be read as described
            return self._json({"error": str(exc)}, 400)

    def _repick(self, query: dict):
        try:
            return self._json(self.state.repick(
                query.get("set", ""), float(query.get("inv_tcp", "nan")), float(query.get("y", "nan")),
                query.get("mixing") == "1", float(query.get("x_ppm", "nan")), float(query.get("y_ppm", "nan")),
                query.get("apply") == "1"))
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001 - shown on the page
            return self._json({"error": str(exc)}, 400)

    def _attach(self, query: dict, names):
        try:
            return self._json(self.state.attach(names))
        except Exception as exc:  # noqa: BLE001 - files that cannot be read as described
            return self._json({"error": str(exc)}, 400)

    def do_POST(self):
        url = urlsplit(self.path)
        if not self._allowed():
            return self._json({"error": STALE}, 403)
        if url.path not in {"/api/fit", "/api/inspect", "/api/input", "/api/upload", "/api/extract", "/api/attach", "/api/repick", "/api/structure", "/api/structure/view",
                        "/api/viewer/install"}:
            return self._json({"error": "not found"}, 404)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/api/extract":
                return self._extract(query)
            if url.path == "/api/repick":
                return self._repick(query)
            if url.path == "/api/attach":
                return self._attach(query, parse_qs(url.query).get("set", []))
            if url.path == "/api/viewer/install":  # the only request of pikapika that goes to the internet, and only on a click
                from .. import viewer

                try:
                    viewer.install()
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 502)
                return self._json({"installed": True})
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_UPLOAD:
                raise ValueError("the file is empty or too large")
            if url.path == "/api/structure/view":
                try:
                    return self._json(_structure_view(self.state, self.rfile.read(size), query))
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 400)
            if url.path == "/api/structure":
                try:
                    body, name = _structure(self.state, self.rfile.read(size), query)
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 400)
                return self._send(body, "application/zip", name=name)
            if url.path == "/api/upload":
                self.state.upload(query.get("group", ""), query.get("name", ""), self.rfile.read(size),
                                  query.get("first") == "1")
                return self._json({"ok": True})
            if url.path == "/api/inspect":
                doc = parse_input(self.rfile.read(size))
                info = api.describe(doc)
                if info["supported"]:  # who shares what, as the chosen model sees it
                    info["sharing"] = api.sharing(api.convert(doc, query.get("model", "").upper() or doc.function))
                return self._json(info)
            skip, changes = parse_qs(url.query).get("skip", []), json.loads(query.get("changes", "{}"))
            if url.path == "/api/input":  # the input file with these choices written into it
                doc = parse_input(self.rfile.read(size))
                changed = api.exclude(api.share(doc, changes), skip)
                return self._send(rewrite(doc, changed), "application/octet-stream", name="input.in")
            options = {key: int(query.get(key, default)) for key, default in
                       (("starts", 30), ("seed", 0), ("jobs", 1), ("mc", 0))}
            if not (1 <= options["starts"] <= 10_000 and 1 <= options["jobs"] <= 64 and 0 <= options["mc"] <= 10_000):
                raise ValueError("starts, jobs or Monte Carlo repeats out of range")
            self.state.start(query.get("name", "input.in"), self.rfile.read(size), options, query.get("model", ""),
                             skip, changes)
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001 - a file the parser cannot read
            return self._json({"error": f"cannot read the input: {exc}"}, 400)
        return self._json({"started": True})


def make_server(port: int = 8765, token: str | None = None, spectra=(), start=None) -> ThreadingHTTPServer:
    if spectra:
        from ..spectra import Spectra

        spectra = Spectra(spectra)
    state = State(token or secrets.token_urlsafe(24), spectra or None, start)
    handler = type("BoundHandler", (Handler,), {"state": state})
    try:
        return Server(("127.0.0.1", port), handler)
    except OSError:  # the port is taken
        return Server(("127.0.0.1", 0), handler)


def serve(port: int = 8765, open_browser: bool = True, spectra=(), start=None) -> None:
    server = make_server(port, spectra=spectra, start=start)
    url = f"http://127.0.0.1:{server.server_address[1]}/#{server.RequestHandlerClass.state.token}"
    print(f"pikapika is at {url}\nCtrl+C to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

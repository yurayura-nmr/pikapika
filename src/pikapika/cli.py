import argparse
from pathlib import Path


def _extract(args) -> None:
    from .extract import load, write_input

    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; choose another name or add --overwrite")
    try:
        series = [load(f, args.noise) for f in args.listing]
        text, report = write_input(series, args.model.upper(), args.shared, args.temperature)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"extract: {exc}") from None
    where = [_relative(s.listing, args.output.resolve().parent) for s in series if s.listing]
    text = "".join(f"# spectra: {w}\n" for w in where) + text  # `pikapika ui pika.in` finds the planes again from this
    args.output.write_text(text, newline="\n")
    print(f"{args.output}: {report['residues']} residues")
    for s in series:
        if s.picked:  # keep what was picked, so it can be looked at and corrected
            from .picking import write_xpk

            picks, info, reference, px, py = s.picked
            kept = args.output.with_name(args.output.stem + f"_{reference.stem}_picked.xpk")
            write_xpk(kept, picks, reference, px, py)
            print(f"  peaks picked in {reference.name}: {len(picks)} above {info['threshold']:.4g} "
                  f"({info['sigma']:g} x noise); unassigned (?001 ...), rough, written to {kept.name}")
    for f in report["fields"]:
        print(f"  field {f['field']:g} MHz: {f['residues']} residues, errors from {f['error_from']}")
        for name, reason in f["left_out"].items():
            print(f"    {name}: {reason}")


def _structure(args) -> None:
    from .fit.engine import fit
    from .io.inputfile import read_input
    from .schemas.fit import FitResult
    from .structure import write_files

    try:
        doc = read_input(args.input)
        result = (FitResult.model_validate_json(args.result.read_text(encoding="utf-8")) if args.result
                  else fit(doc, starts=args.starts, seed=args.seed))
        r = write_files(doc, result, args.pdb, args.output, args.overwrite, quantity=args.quantity, field=args.field,
                        alpha=args.alpha, offset=args.offset, chains=args.chains, largest=args.largest,
                        smallest=args.smallest)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"structure: {exc}") from None
    print(f"{r['quantity']}: {len(r['residues_with_value'])} of {r['residues_in_structure']} residues of the structure have a value "
          f"(largest {r['largest']:.4g}); colour scale {r['smallest']:.4g} to {r['largest']:.4g}")
    if r.get("field_ratio"):
        print("taken from field ratio " + ", ".join(f"{x:g}" for x in r["field_ratio"]))
    for item in r["no_value"]:
        print(f"  no value: {item['set']}: {item['why']}")
    if r["not_in_structure"]:
        print("  data sets whose residue is not in the structure (check --offset): " + ", ".join(map(str, r["not_in_structure"])))
    print("wrote " + ", ".join(Path(w).name for w in r["written"]))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pikapika")
    p.add_argument("--version", action="store_true")
    sub = p.add_subparsers(dest="command")
    f = sub.add_parser("fit", help="fit a pika.in file")
    f.add_argument("input", type=Path)
    f.add_argument("--model", help="fit with another two-state CPMG model, e.g. CPMG_RICHARDS")
    f.add_argument("--exclude", metavar="NAMES", help="data sets to leave out, comma separated")
    f.add_argument("--starts", type=int, default=30, help="random starts per cluster")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--json", type=Path, help="write the full result here")
    f.add_argument("--mc", type=int, default=0, metavar="N", help="Monte Carlo errors from N repeats")
    f.add_argument("--jobs", type=int, default=1, help="parallel processes for independent clusters and repeats (physical cores or fewer)")
    f.add_argument("--plots", type=Path, metavar="FILE", help="plot data and fitted curves (.pdf or .png)")
    f.add_argument("--figures", type=Path, metavar="FILE",
                   help="figures for publication (.pdf or .png): data, error bars and curves only")
    f.add_argument("--ylim", type=float, nargs=2, metavar=("MIN", "MAX"), help="y range of every panel of --figures")
    f.add_argument("--csv", type=Path, help="write the parameters as a table")
    g = sub.add_parser("plot", help="plot a saved result without fitting again")
    g.add_argument("input", type=Path)
    g.add_argument("result", type=Path, help="the file written by fit --json")
    g.add_argument("-o", "--output", type=Path, required=True, help=".pdf or .png")
    g.add_argument("--publication", action="store_true",
                   help="figures for publication: data, error bars and curves only")
    g.add_argument("--ylim", type=float, nargs=2, metavar=("MIN", "MAX"),
                   help="y range of every panel, with --publication")
    e = sub.add_parser("extract", help="make a CPMG or CLEANEX-PM pika.in from a peak list and spectra")
    e.add_argument("listing", type=Path, nargs="+",
                   help="text file with PEAKLIST (.xpk) and SPECTRUM (.nv file, T, 1/tcp) lines (CPMG) or MIXING (.nv file, mixing time) lines (CLEANEX-PM); one per field")
    e.add_argument("-o", "--output", type=Path, required=True, help="the input file to write")
    e.add_argument("--noise", type=Path, metavar="XPK",
                   help="empty boxes for the noise estimate (default: from planes recorded twice)")
    e.add_argument("--model", default="CPMG_RICHARDS", help="CPMG_RICHARDS (default) or CPMG_MEIBOOM")
    e.add_argument("--shared", action="store_true", help="one kex (and pa*pb) for all residues")
    e.add_argument("--temperature", type=float, default=298.0, help="K, written to the file")
    e.add_argument("--overwrite", action="store_true", help="replace the output file if it exists")
    k = sub.add_parser("pick", help="rough first peak list from a reference plane (unassigned peaks ?001, ?002, ...)")
    k.add_argument("plane", type=Path, help="2D NMRView plane (.nv), for example the reference plane (T = 0)")
    k.add_argument("-o", "--output", type=Path, required=True, help="the peak list (.xpk) to write")
    k.add_argument("--sigma", type=float, default=8.0, help="threshold in units of the noise (default 8)")
    k.add_argument("--overwrite", action="store_true", help="replace the output file if it exists")
    u = sub.add_parser("ui", help="open the web page for fitting (this machine only)")
    u.add_argument("input", type=Path, nargs="?",
                   help="an input file to open at once; if `extract` wrote it, its spectra are found again for the hover display")
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-browser", action="store_true")
    u.add_argument("--spectra", type=Path, action="append", default=[], metavar="FOLDER",
                   help="folder with planes (.nv) and list.in, or a list file; "
                        "hovering a CPMG point shows its peak; repeat per field")
    t = sub.add_parser("structure", help="colour a structure by Rex of a CPMG fit (or another fitted value): PDB with B-factors, PyMOL and ChimeraX scripts")
    t.add_argument("input", type=Path, help="the input file to fit (or already fitted: see --result)")
    t.add_argument("pdb", type=Path, help="the structure (.pdb)")
    t.add_argument("-o", "--output", type=Path, required=True, metavar="PREFIX",
                   help="writes PREFIX.pdb, PREFIX.pml (PyMOL), PREFIX.cxc (ChimeraX) and PREFIX.csv")
    t.add_argument("--result", type=Path, help="a result written by fit --json (default: fit now)")
    t.add_argument("--quantity", default="rex", help="rex (default; from the fitted curve) or a fitted parameter such as KEX, DW, PAPB")
    t.add_argument("--field", type=float, help="field ratio of the data to take Rex from (default: the highest field)")
    t.add_argument("--alpha", type=float, default=0.01,
                   help="residues whose fit is not better than a flat line with this p-value get no value (default 0.01; 1 keeps all)")
    t.add_argument("--offset", type=int, default=0, help="added to the residue numbers of the data sets to match the structure")
    t.add_argument("--chains", help="letters of the chains to colour (default all)")
    t.add_argument("--max", type=float, dest="largest", help="value at the top of the colour scale (default the largest), so that one large value does not make the rest look alike")
    t.add_argument("--min", type=float, dest="smallest", help="residues below this value get no value; it is also the bottom of the colour scale (default 0)")
    t.add_argument("--starts", type=int, default=30)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--overwrite", action="store_true")
    v = sub.add_parser("viewer", help="the optional 3D viewer of the web page (NGL): show where it is, or download it once")
    v.add_argument("--install", action="store_true", help="download NGL once (about 1.3 MB) and keep it")
    sub.add_parser("mcp", help="serve the agent tools over stdin/stdout (Model Context Protocol)")
    args = p.parse_args(argv)
    if args.command == "extract":
        _extract(args)
        return
    if args.command == "pick":
        _pick(args)
        return
    if args.command == "structure":
        _structure(args)
        return
    if args.command == "viewer":
        from . import viewer

        if args.install:
            try:
                print(f"NGL {viewer.VERSION} saved at {viewer.install()}")
            except ValueError as exc:
                raise SystemExit(f"viewer: {exc}") from None
        else:
            print(f"NGL {viewer.VERSION} ({viewer.LICENCE}): {'installed' if viewer.available() else 'not installed'}; "
                  f"file: {viewer.path()}\nTo download it once: pikapika viewer --install")
        return
    if args.version:
        from . import __version__

        print(__version__)
    if args.command == "fit":
        from .fit.engine import fit
        from .io.inputfile import read_input

        try:
            doc = read_input(args.input)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"fit: {exc}") from None
        if args.exclude:
            from .api import exclude

            doc = exclude(doc, [n.strip() for n in args.exclude.split(",") if n.strip()])
        if args.model:
            from .api import convert

            doc = convert(doc, args.model.upper())
        res = fit(doc, starts=args.starts, seed=args.seed, jobs=args.jobs)
        if args.mc:
            from .fit.errors import monte_carlo

            res = monte_carlo(doc, res, args.mc, seed=args.seed, jobs=args.jobs)
        for name, s in res.sets.items():
            values = "  ".join(
                f"{k}={v:.6g}" + (f"+-{s.se[k]:.2g}" if s.se else "") for k, v in s.params.items())
            print(f"{name:12s} chi2={s.chi2:10.4g}  {values}")
        dof = res.n_points - res.n_free
        print(f"total chi2={res.chi2:.6g}  DoF={dof}" + (f"  chi2/DoF={res.chi2 / dof:.6g}" if dof > 0 else ""))
        if dof <= 0:
            print("warning: as many free parameters as data points or more: chi2 means little")
        if not doc.weighted:
            print("the input has no errors: chi2 is the plain sum of squares")
        if args.json:
            args.json.write_text(res.model_dump_json(indent=2), encoding="utf-8")
        if args.csv:
            from .report.table import save_csv

            save_csv(res, args.csv)
        if args.plots:
            _plot(doc, res, args.plots)
        if args.figures:
            _plot(doc, res, args.figures, "publication", args.ylim)
    if args.command == "ui":
        from .server.ui import serve

        spectra, start = list(args.spectra), None
        if args.input:
            if not args.input.is_file():
                p.error(f"no such file: {args.input}")
            for listing in recorded_spectra(args.input):
                if not listing.is_file():
                    print(f"note: the planes of {args.input.name} were listed in {listing}, which is not there (any more); "
                          "hovering will not show spectra. Use --spectra FOLDER to name them.")
                elif listing not in [_listing_of(s) for s in spectra]:  # not given twice
                    spectra.append(listing)
            start = (args.input.name, args.input.read_bytes().decode("utf-8", errors="replace"))
        serve(args.port, open_browser=not args.no_browser, spectra=spectra, start=start)
    if args.command == "mcp":
        from .server.mcp import serve

        serve()
    if args.command == "plot":
        from .io.inputfile import read_input
        from .schemas.fit import FitResult

        doc = read_input(args.input)
        res = FitResult.model_validate_json(args.result.read_text(encoding="utf-8"))
        from .api import convert, models_for

        if res.function in models_for(doc):
            doc = convert(doc, res.function)
        missing = set(res.sets) - set(doc.sets)
        if res.function != doc.function or missing:
            p.error(f"{args.result.name} is not a result for {args.input.name}")
        _plot(doc, res, args.output, "publication" if args.publication else "analysis", args.ylim)


def _relative(path: Path, folder: Path) -> str:
    """The path as seen from `folder`, or the full path when there is no such way (another drive)."""
    import os

    try:
        return os.path.relpath(path, folder)
    except ValueError:
        return str(path)


def _listing_of(spectra: Path) -> Path:
    path = Path(spectra).resolve()
    return path / "list.in" if path.is_dir() else path


def recorded_spectra(input_file: Path) -> list[Path]:
    """The list files named in "# spectra: ..." lines at the top of an input written by `extract`."""
    found = []
    for line in input_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("#"):
            break
        if line.startswith("# spectra:"):
            found.append((input_file.resolve().parent / line.split(":", 1)[1].strip()).resolve())
    return found


def _pick(args) -> None:
    from .picking import pick_file, write_xpk

    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; use --overwrite to replace it")
    try:
        picks, info, x, y = pick_file(args.plane, args.sigma)
    except ValueError as error:
        raise SystemExit(f"pick: {error}") from None
    write_xpk(args.output, picks, args.plane, x, y)
    print(f"{len(picks)} peaks above {info['threshold']:.4g} ({args.sigma:g} x noise {info['noise']:.4g}) -> {args.output}")
    print("These are unassigned (?001 ...) and rough: look at them in the plane before fitting.")


def _plot(doc, res, path: Path, style: str = "analysis", ylim=None) -> None:
    try:
        from .report.plots import save_plots
    except ImportError:
        raise SystemExit("plotting needs matplotlib: pip install pikapika[plot]") from None
    for written in save_plots(doc, res, path, style=style, ylim=ylim):
        print(f"wrote {written}")

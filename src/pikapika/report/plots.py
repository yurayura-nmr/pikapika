"""Fitted curves over the data, several sets per page (PDF or PNG). Needs matplotlib.

Two styles. "analysis": residuals, parameters and chi2 with every panel. "publication": for figures in a paper:
data, error bars and curves only, black and blue, one scale for all dispersion panels (so that large
exchange contributions stand out), or a y range you give.
"""
from __future__ import annotations

from math import ceil
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from ..io.inputfile import InputFile
from ..models.registry import MODELS, TITLES
from ..schemas.fit import FitResult
from .curves import axes_for, panel_size, panels, series_of

# three series per panel at most: more colors cannot all be told apart
_STYLE = (("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"))
_INK, _MUTED, _GRID = "#191919", "#666666", "#e5e5e5"
_COLUMNS, _ROWS = 3, 2
STYLES = ("analysis", "publication")
_GRIDS = {"analysis": (3, 2), "publication": (4, 6)}  # columns, rows per page
_PUB_COLORS = ("black", "blue", "darkorange")
# Times-like text that stays editable in drawing programs
_PUB_RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.unicode_minus": True}


# parameter keys as symbols (mathtext); the files keep the keys
_SYMBOLS = {"KEX": r"k_{ex}", "PB": r"p_B", "PAPB": r"p_Ap_B", "DW": r"\Delta\omega", "PDW": r"p_Ap_B\Delta\omega^2",
            "R20": r"R_2^0", "R1": r"R_1", "K": r"k", "R1A": r"R_{1,A}", "R1B": r"R_{1,B}", "KD": r"K_d",
            "DD": r"\Delta\delta", "N": r"n"}
_PER = {"R20": "field", "R1": "field", "DD": "nucleus"}


def _symbol(key: str, keys) -> str:
    """The index is named only if there is more than one of its kind among `keys`."""
    base, _, index = key.partition("_")
    text = f"${_SYMBOLS[base.upper()]}$" if base.upper() in _SYMBOLS else base
    if index.isdigit() and any(k != key and k.startswith(base + "_") for k in keys):
        text += f" ({_PER.get(base.upper(), 'no.')} {int(index) + 1})"
    return text


def _panels(doc: InputFile, result: FitResult, base_mhz=None):
    """(set name, title suffix, series) for every panel."""
    for name in result.sets:
        chunks = panels(doc.function, series_of(doc, result, name, base_mhz=base_mhz))
        for k, chunk in enumerate(chunks):
            yield name, f" ({k + 1}/{len(chunks)})" if len(chunks) > 1 else "", chunk


def _summary(doc: InputFile, result: FitResult, name: str) -> str:
    """Shared parameters of a set, three per line."""
    s = result.sets[name]
    spec = MODELS[doc.function]
    per = {n for n, _ in spec.per_index}
    items = []
    for key, value in s.params.items():
        if key.upper().split("_")[0] in per:
            continue
        error = f" ± {s.se[key]:.2g}" if s.se and s.se[key] else ""
        items.append(f"{_symbol(key, s.params)} = {value:.4g}{error}")
    return "\n".join("   ".join(items[i:i + 3]) for i in range(0, len(items), 3))


def _draw(cell, figure, doc, result, name, suffix, series):
    axes = axes_for(doc.function)
    grid = cell.subgridspec(2, 1, height_ratios=(3.2, 1), hspace=0.06)
    main = figure.add_subplot(grid[0])
    low = figure.add_subplot(grid[1], sharex=main)
    for s, (color, marker) in zip(series, _STYLE, strict=False):
        main.plot(s.curve_x, s.curve_y, color=color, linewidth=1.6, zorder=2)
        main.errorbar(s.x, s.y, yerr=s.err, fmt=marker, color=color, markersize=4.5, markeredgecolor="white",
                      markeredgewidth=0.6, elinewidth=1, capsize=0, label=s.label or None, zorder=3)
        low.plot(s.x, s.residual, marker, color=color, markersize=3.5)
    low.axhline(0, color=_MUTED, linewidth=0.8)
    for ax in (main, low):
        ax.grid(color=_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=_MUTED, labelsize=7, length=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(_GRID)
    main.tick_params(labelbottom=False)
    fit = result.sets[name]
    main.set_title(f"{name}{suffix}    $\\chi^2$ {fit.chi2:.4g} ({fit.n_points} points)", fontsize=9,
                   color=_INK, loc="left", pad=22)
    main.text(0, 1.02, _summary(doc, result, name), transform=main.transAxes, fontsize=6.5, color=_MUTED,
              va="bottom", linespacing=1.3)
    main.set_ylabel(_publication_labels(doc.function)[1] or axes.y_label, fontsize=7, color=_MUTED)
    low.set_ylabel("resid / err" if doc.weighted else "resid", fontsize=7, color=_MUTED)
    low.set_xlabel(axes.x_label, fontsize=7, color=_MUTED)
    if series[0].label and (len(series) > 1 or suffix):
        main.legend(fontsize=6.5, frameon=False, labelcolor=_INK, handletextpad=0.3)


def _publication_labels(function: str) -> tuple[str | None, str | None]:
    """Axis labels with proper symbols; None keeps the plain label."""
    if function.startswith("CPMG"):
        return r"$1/\tau_{\mathrm{CP}}$ (s$^{-1}$)", r"$R_2^{\mathrm{eff}}$ (s$^{-1}$)"
    if function.startswith("R1RHO"):
        return None, r"$R_{1\rho}$ (s$^{-1}$)"
    if function in ("EXP2", "EXP3"):
        return "delay (s)", "intensity"
    if function == "TITR_CLASSIC2":
        return "molar ratio", "CSD (ppm)"
    if function == "CLEANEX":
        return "mixing time (ms)", "$I$ / $I_0$"
    return None, None



def _draw_publication(cell, figure, function, name, suffix, series, limits, ylim):
    axes = axes_for(function)
    ax = figure.add_subplot(cell)
    dispersion = function.startswith("CPMG")
    for s, color in zip(series, _PUB_COLORS, strict=False):
        # dispersion: 1/tcp; CLEANEX mixing times read better in ms
        scale = 2 if dispersion else 1000 if function == "CLEANEX" else 1
        x, curve_x = scale * s.x, scale * s.curve_x
        ax.plot(curve_x, s.curve_y, color=color, linewidth=0.8, zorder=2)
        ax.errorbar(x, s.y, yerr=s.err, fmt="o", color=color, markersize=2.4, markeredgewidth=0, elinewidth=0.6,
                    capsize=1.8, capthick=0.6, label=s.label or None, zorder=3)
    if limits:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
    if ylim:
        ax.set_ylim(*ylim)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        axis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(labelsize=7, length=2.5, width=0.7, pad=1.5)
    ax.tick_params(which="minor", length=1.4, width=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
    ax.set_title(f"{name}{suffix}", loc="left", fontsize=8, fontweight="bold", fontfamily="DejaVu Sans", pad=3)
    x_label, y_label = _publication_labels(function)
    ax.set_xlabel(x_label or axes.x_label, fontsize=8, labelpad=1)
    ax.set_ylabel(y_label or axes.y_label, fontsize=8, labelpad=1.5)
    # fields, and the nuclei of a titration, are told apart by color: say which in the figure caption
    if not function.startswith(("CPMG", "R1RHO", "TITR")) and len(series) > 1:
        ax.legend(fontsize=6, frameon=False, handletextpad=0.2)


def _shared_limits(function: str, panel_list):
    """For dispersion curves: one x and y range for every panel, y from zero, so that residues compare by eye."""
    if not function.startswith(("CPMG", "R1RHO")):
        return None
    scale = 2 if function.startswith("CPMG") else 1
    every = [s for _, _, chunk in panel_list for s in chunk]
    x = [scale * v for s in every for v in s.x]
    high = max(max((s.y + (0 if s.err is None else s.err)).max(), s.curve_y.max()) for s in every)
    low = min(min((s.y - (0 if s.err is None else s.err)).min(), s.curve_y.min()) for s in every)
    top = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, high * 1.04)[-1]
    left = 0 if min(x) >= 0 else 1.04 * min(x)
    return (left, 1.02 * max(x)), (min(0.0, 1.04 * low), top)


def _publication_pages(doc: InputFile, result: FitResult, ylim=None, base_mhz=None):
    panel_list = list(_panels(doc, result, base_mhz))
    columns, rows = _GRIDS["publication"]
    limits = _shared_limits(doc.function, panel_list)
    for first in range(0, len(panel_list), columns * rows):
        figure = Figure(figsize=(8.27, 11.69), facecolor="white")  # A4
        grid = figure.add_gridspec(rows, columns, left=0.075, right=0.975, top=0.965, bottom=0.05,
                                   wspace=0.42, hspace=0.55)
        for k, panel in enumerate(panel_list[first:first + columns * rows]):
            _draw_publication(grid[k // columns, k % columns], figure, doc.function, *panel, limits, ylim)
        yield figure


def plot_files(doc: InputFile, path: Path, max_pages: int | None = None,
               style: str = "analysis") -> list[Path]:
    """Every file save_plots would write, known before fitting: PDF one file, PNG one per page."""
    path = Path(path)
    if path.suffix.lower() != ".png":
        return [path]
    axes = axes_for(doc.function)
    size = panel_size(doc.function)
    panel_count = sum(ceil(len({axes.group(p) for p in points}) / size) for points in doc.sets.values())
    columns, rows = _GRIDS[style]
    pages = ceil(panel_count / (columns * rows))
    return [path if k == 0 else path.with_name(f"{path.stem}_{k + 1}{path.suffix}")
            for k in range(pages if max_pages is None else min(pages, max_pages))]


def _pages(doc: InputFile, result: FitResult, base_mhz=None):
    panels = list(_panels(doc, result, base_mhz))
    per_page = _COLUMNS * _ROWS
    pages = (len(panels) + per_page - 1) // per_page
    for page in range(pages):
        figure = Figure(figsize=(11.7, 8.3), facecolor="white")
        grid = figure.add_gridspec(_ROWS, _COLUMNS, left=0.06, right=0.985, top=0.88, bottom=0.07,
                                   wspace=0.28, hspace=0.42)
        for k, panel in enumerate(panels[page * per_page:(page + 1) * per_page]):
            _draw(grid[k // _COLUMNS, k % _COLUMNS], figure, doc, result, *panel)
        errors = f"   errors: Monte Carlo, {result.monte_carlo} repeats" if result.monte_carlo else ""
        figure.suptitle(f"{TITLES[doc.function]}   total $\\chi^2$ {result.chi2:.6g}{errors}   page {page + 1}/{pages}",
                        fontsize=9, color=_MUTED, x=0.06, ha="left")
        yield figure


def refuse_existing(files) -> None:
    taken = [str(f) for f in files if f.exists()]
    if taken:
        raise FileExistsError(f"{', '.join(taken)} exists; pass overwrite=true to replace")


def save_plots(doc: InputFile, result: FitResult, path: Path, max_pages: int | None = None,
               overwrite: bool = True, style: str = "analysis",
               ylim: tuple[float, float] | None = None, base_mhz: float | None = None) -> list[Path]:
    """Write plots to `path` (.pdf: one file; .png: one file per page). Returns the files written.

    With overwrite=False nothing is written if any of the files exists. `ylim` (publication style only) is the y range
    of every panel; points outside it are not shown.
    `base_mhz`: spectrometer frequency of field ratio 1, to label fields in MHz.
    """
    path = Path(path)
    kind = path.suffix.lower()
    if kind not in {".pdf", ".png"}:
        raise ValueError(f"plots must be .pdf or .png, not {path.name!r}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {style!r}")
    if ylim is not None:
        if style != "publication":
            raise ValueError("a y range can be given for publication figures only")
        ylim = (float(ylim[0]), float(ylim[1]))
        if not ylim[0] < ylim[1]:
            raise ValueError(f"the y range needs a lower limit below the upper one, not {ylim[0]:g} {ylim[1]:g}")
    if not overwrite:
        refuse_existing(plot_files(doc, path, max_pages, style))
    path.parent.mkdir(parents=True, exist_ok=True)
    publication = style == "publication"
    with rc_context(_PUB_RC if publication else {}):
        pages = (_publication_pages(doc, result, ylim, base_mhz) if publication
                 else _pages(doc, result, base_mhz))
        return _write(doc, path, max_pages, style, pages)


def _write(doc, path, max_pages, style, pages):
    kind = path.suffix.lower()
    if kind == ".pdf":
        with PdfPages(path) as pdf:
            for k, figure in enumerate(pages):
                if k == max_pages:
                    break
                pdf.savefig(figure)
        return [path]
    names = plot_files(doc, path, max_pages, style)
    for name, figure in zip(names, pages, strict=False):  # max_pages cuts the list short
        figure.savefig(name, dpi=300 if style == "publication" else 150)
    return names

import numpy as np
import pytest

from pikapika.fit.engine import fit
from pikapika.io.inputfile import parse_input, rewrite
from pikapika.models.cpmg import richards
from pikapika.models.titration import fast

TRUE = {"KEX": 1500.0, "PAPB": 0.04, "DW": (300.0, 900.0), "R20": (8.0, 11.0)}


def synthetic_input() -> bytes:
    """Noise-free two-field global data for two residues."""
    lines = ["FUNCTION CPMG_RICHARDS", "GPAR KEX 100 4000 5", "GPAR PAPB 0.01 0.15 5"]
    for n, dw in enumerate(TRUE["DW"]):
        lines += [f"SET {n}-HN", "PAR DW 100 2500 3", "PAR KEX KEX", "PAR PAPB PAPB",
                  "PAR R20_0 5 20 3", "PAR R20_1 5 20 3"]
        for idx, ratio in enumerate((1.0, 1.4)):
            for x in np.arange(100.0, 2001.0, 100.0):
                y = richards(x, ratio, dw, TRUE["KEX"], TRUE["PAPB"], TRUE["R20"][idx])
                lines.append(f" DATA {x} {ratio} {idx} {float(y):.8f} 0.2")
    return ("\n".join(lines) + "\n").encode()


def test_recovers_global_parameters():
    res = fit(parse_input(synthetic_input()), starts=8, polish=4, hops=2)
    assert len(res.clusters) == 1 and res.n_free == 8
    assert res.chi2 < 1e-6
    p = res.sets["1-HN"].params
    assert np.allclose([p["KEX"], p["PAPB"], p["DW"]], [1500.0, 0.04, 900.0], rtol=1e-3)


def test_easy_data_stop_early_with_the_same_fit():
    doc = parse_input(synthetic_input())
    quick, full = fit(doc), fit(doc, adaptive=False)
    assert quick.chi2 < 1e-6 and full.chi2 < 1e-6
    assert quick.clusters[0].n_starts < full.clusters[0].n_starts


def test_fast_titration_solves_the_shift_changes_directly():
    """Kd and N are shared; each shift change follows from them, kept inside its range or at its fixed value."""
    ligand = np.array([0.0, 1e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3])
    lines = ["FUNCTION TITR_classic2", "GPAR KD 1e-6 1e-3 3", "GPAR N 1 3 3"]
    shifts = (("PAR DD_0 0.0", 0.2), ("REST DD_0 -0.05 0.05", -0.15), ("FIXED DD_0 0.3", 0.3))
    for n, (declare, dd) in enumerate(shifts):
        lines += [f"SET {n}", "PAR KD KD", "PAR N N", declare]
        for b0 in ligand:
            lines.append(f"DATA {b0} 5e-4 15 70.9 0 {float(fast(b0, 5e-4, 15, 70.9, 5e-5, 1.5, dd)):.8f} 0.001")
    res = fit(parse_input(("\n".join(lines) + "\n").encode()), starts=3, polish=2, hops=1)
    assert res.sets["1"].params["DD_0"] == -0.05  # held at the edge of its range
    assert res.sets["2"].params["DD_0"] == 0.3
    free = fit(parse_input(("\n".join(lines).replace("REST DD_0 -0.05 0.05", "PAR DD_0 0.0") + "\n").encode()),
               starts=3, polish=2, hops=1)
    assert free.chi2 < 1e-6
    p = free.sets["1"].params
    assert np.allclose([p["KD"], p["N"], p["DD_0"]], [5e-5, 1.5, -0.15], rtol=1e-4)


def test_titration_reads_bmol_as_the_number_of_sites():
    text = b"""FUNCTION TITR_classic2
GPAR Kd 1e-9 1e-3
SET 20-HN
PAR Dd_0 0.05
PAR Kd Kd
FIXED bmol 1
"""
    for b0 in (0.0, 2e-5, 4e-5, 8e-5):
        y = float(fast(b0, 4e-5, 1, 600.3, 5e-6, 1.0, 0.2))
        text += f" DATA {b0} 4e-5 1 600.3 00 {y:.8f} 0.01\n".encode()
    doc = parse_input(text)
    assert doc.function == "TITR_CLASSIC2" and doc.weighted
    p = fit(doc, starts=3).sets["20-HN"].params
    assert p["N"] == 1.0 and np.allclose([p["Kd"], p["Dd_0"]], [5e-6, 0.2], rtol=1e-3)


def test_two_values_of_a_shared_parameter_in_one_set_are_refused():
    text = synthetic_input().replace(b"PAR KEX KEX", b"PAR KEX_0 KEX\nPAR KEX_1 100 4000 5")
    with pytest.raises(NotImplementedError, match="one per condition"):
        fit(parse_input(text), starts=2)


def test_lines_of_a_switched_off_set_are_ignored():
    """Everything is skipped from "#SET" to the next SET; it is not part of the set before."""
    plain = synthetic_input()
    off = plain + b"#SET 9-HN\nPAR DW 1 2\nPAR KEX KEX\n DATA 100 1.0 0 99.0 0.2\n"
    a, b = parse_input(plain), parse_input(off)
    assert b.sets == a.sets and b.set_params == a.set_params and b.params == a.params
    assert b.dumps() == off
    assert rewrite(b, b) == off


def test_both_cleanex_data_layouts_are_read():
    head = b"FUNCTION CLEANEX\nSET 4-HN\nPAR K 0.1 50 10\nFIXED R1A_0 7.3\nFIXED R1B_0 0\n"
    long = parse_input(head + b" DATA 0.0251 76.01 0 0.14439 0.03\n")
    short = parse_input(head + b" DATA 0.0251 0.14439 0.03\n")
    point, = long.sets["4-HN"]
    assert (point.columns, point.y, point.err) == ((0.0251,), 0.14439, 0.03)
    assert long.sets == short.sets and long.weighted and short.weighted


def test_publication_axis_labels():
    pytest.importorskip("matplotlib")
    from pikapika.report.plots import _publication_labels

    assert _publication_labels("TITR_CLASSIC2") == ("molar ratio", "CSD (ppm)")
    assert _publication_labels("EXP2") == ("delay (s)", "intensity")
    assert _publication_labels("CLEANEX") == ("mixing time (ms)", "$I$ / $I_0$")

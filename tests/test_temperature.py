import numpy as np
import pytest

from pikapika import api
from pikapika.fit.engine import fit
from pikapika.io.inputfile import parse_input
from pikapika.models.simple import parabola

TEMPERATURES = [278.0, 283.0, 288.0, 293.0, 298.0, 303.0, 308.0, 313.0]


def _input(function, residues, error=True):
    """Shifts of residues against T - 298 K: {name: (A, B, C)}, with a little noise; one SET each."""
    rng = np.random.default_rng(4)
    lines = [f"FUNCTION {function}"]
    for name, (a, b, c) in residues.items():
        lines += [f"SET {name}", "PAR A -50 50", "PAR B -1 1"] + (["PAR C -0.1 0.1"] if function == "PARABOLA" else [])
        for t in TEMPERATURES:
            y = float(parabola(t - 298.0, a, b, c)) + rng.normal(0, 0.002)
            lines.append(f"DATA {t - 298.0:g} {y:.6f}" + (" 0.002" if error else ""))
    return ("\n".join(lines) + "\n").encode()


def test_parabola_recovers_slope_and_curvature():
    truth = {"5-HN": (8.20, -0.0085, 3.0e-5), "6-HN": (7.60, -0.0040, -2.0e-5)}
    result = fit(parse_input(_input("PARABOLA", truth)))
    for name, (a, b, c) in truth.items():
        p = result.sets[name].params
        assert p["A"] == pytest.approx(a, abs=0.003)
        assert p["B"] == pytest.approx(b, abs=0.0002)
        assert p["C"] == pytest.approx(c, abs=0.00002)
    assert result.chi2 / (result.n_points - result.n_free) < 3  # errors of the right size: a sound fit


def test_unweighted_fit_needs_no_errors():
    result = fit(parse_input(_input("PARABOLA", {"5-HN": (8.20, -0.0085, 3.0e-5)}, error=False)))
    assert result.sets["5-HN"].params["B"] == pytest.approx(-0.0085, abs=0.0003)


def test_curvature_is_only_justified_where_it_exists():
    """The same series as a line and as a parabola: the F-test keeps the parabola for the curved one only."""
    for truth, curved in (((8.20, -0.0085, 6.0e-4), True), ((8.20, -0.0085, 0.0), False)):
        line = fit(parse_input(_input("LINEAR", {"5-HN": truth})))
        curve = fit(parse_input(_input("PARABOLA", {"5-HN": truth})))
        test = api.compare(line, curve)["f_test"]
        assert test["larger"] == "second" and test["extra_parameters"] == 1
        assert (test["p_value"] < 0.01) is curved

import numpy as np

from pikapika.fit.engine import fit
from pikapika.fit.errors import monte_carlo
from pikapika.io.inputfile import parse_input


def decays(function="EXP2", offset=0.0):
    rng = np.random.default_rng(0)
    lines = [f"FUNCTION {function}"]
    for name, rate in (("5-HN", 1.2), ("6-HN", 2.5)):
        lines += [f"SET {name}", "PAR A 0.5 1 10", "PAR B -3 1 10"] + (["PAR C -0.2 0.2"] if offset else [])
        for x in (0.08, 0.15, 0.25, 0.4, 0.6, 0.9, 1.4, 2.2, 3.3):
            y = np.exp(-rate * x) + offset + rng.normal(0.0, 0.002)
            lines.append(f" DATA {x} {y:.6f} 0.002")
    return parse_input(("\n".join(lines) + "\n").encode())


def test_decay_rates_and_errors():
    doc = decays()
    res = fit(doc, starts=5, hops=1)
    assert res.n_free == 4 and len(res.clusters) == 2
    assert np.allclose([-res.sets["5-HN"].params["B"], -res.sets["6-HN"].params["B"]], [1.2, 2.5], rtol=0.02)
    se = monte_carlo(doc, res, 50).sets["5-HN"].se["B"]
    assert 0.001 < se < 0.02


def test_offset():
    res = fit(decays("EXP3", offset=0.1), starts=5, hops=1)
    p = res.sets["5-HN"].params
    assert np.allclose([p["A"], -p["B"], p["C"]], [1.0, 1.2, 0.1], rtol=0.05)


def test_repeated_set_blocks_stay_separate():
    block = "SET 7-HN\nPAR K 0.1 50\nPAR R1A 5 50\nPAR R1B 0 1\n DATA 0.01 0.1 0.001\n DATA 0.1 0.3 0.001\n"
    doc = parse_input(("FUNCTION CLEANEX\n" + block + block).encode())
    assert list(doc.sets) == ["7-HN", "7-HN#2"] and [len(v) for v in doc.sets.values()] == [2, 2]
    assert len(doc.params) == 6


def test_titration_without_errors():
    """Fast exchange, two nuclei with their own shift change and one shared Kd, no error column."""
    kd, n = 5e-5, 1.0
    lines = ["FUNCTION TITR_classic2", "GREST Kd 1e-9 1e-3", "GREST N 1 2", "SET Asp", "PAR Dd_0 -0.01",
             "PAR Dd_1 -0.1", "PAR N N", "PAR Kd Kd"]
    rng = np.random.default_rng(0)
    for index, dd in (("00", -0.03), ("11", -0.4)):
        for b0, a0 in ((0.0, 6e-4), (6e-5, 5.9e-4), (1.5e-4, 5.8e-4), (2.8e-4, 5.6e-4), (5.3e-4, 5.3e-4),
                       (7.5e-4, 5e-4), (1.2e-3, 4.5e-4)):
            ratio = n * b0 / a0
            z = kd / a0 + ratio + 1
            y = dd * 0.5 * (z - np.sqrt(z * z - 4 * ratio)) + rng.normal(0.0, 1e-4)
            lines.append(f"DATA {b0:.8g} {a0:.8g} 1 700.1 {index} {y:.6f}")
    doc = parse_input(("\n".join(lines) + "\n").encode())
    assert not doc.weighted
    res = fit(doc, starts=10, hops=2)
    p = res.sets["Asp"].params
    assert np.isclose(p["Kd"], kd, rtol=0.3) and np.isclose(p["Dd_1"], -0.4, rtol=0.05)
    assert res.chi2 < 14 * (3e-4) ** 2  # reported as the sum of squares in the units of the data
    se = monte_carlo(doc, res, 30).sets["Asp"].se
    assert 0 < se["Kd"] < p["Kd"] and 2e-5 < se["Dd_0"] < 1e-2

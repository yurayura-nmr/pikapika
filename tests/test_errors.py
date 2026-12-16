import numpy as np
import pytest
from test_fit import synthetic_input

from pikapika.fit.engine import fit
from pikapika.fit.errors import monte_carlo
from pikapika.io.inputfile import parse_input
from pikapika.models import cpmg


def noisy():
    doc = parse_input(synthetic_input())
    rng = np.random.default_rng(1)
    for points in doc.sets.values():
        for p in points:
            p.y += rng.normal(0.0, p.err)
    return doc


def local_doc(n=3):
    """Independent residues (no shared parameter): one cluster each."""
    lines = ["FUNCTION CPMG_RICHARDS"]
    for k in range(n):
        lines += [f"SET {k}-HN", "PAR DW 100 2500", "PAR KEX 100 4000", "PAR PAPB 0.01 0.15",
                  "PAR R20_0 10"]
        for x in np.arange(100.0, 2001.0, 100.0):
            y = cpmg.richards(x, 1.0, 400.0 + 100 * k, 1200.0, 0.05, 10.0)
            lines.append(f" DATA {x} 1.0 0 {float(y):.8f} 0.2")
    return parse_input(("\n".join(lines) + "\n").encode())


def test_richards_kernel_matches_numpy():
    if cpmg.richards_kernel is None:
        pytest.skip("numba not installed")
    rng = np.random.default_rng(0)
    x = rng.uniform(20.0, 4000.0, 200)
    ratio = rng.choice([1.0, 1.36], 200)
    r20 = rng.uniform(1.0, 30.0, 200)
    # atol: at the second case the formula itself is only good to about 1e-9 s-1, and the last bits differ between CPUs
    for dw, kex, papb in [(500.0, 1000.0, 0.05), (9000.0, 5.0, 0.249), (1.0, 12000.0, 0.001)]:
        assert np.allclose(cpmg.richards(x, ratio, dw, kex, papb, r20),
                           cpmg._richards_numpy(x, ratio, dw, kex, papb, r20), rtol=1e-12, atol=1e-8)


def test_jobs_do_not_change_the_fit():
    doc = local_doc()
    one = fit(doc, starts=4, hops=1)
    two = fit(doc, starts=4, hops=1, jobs=2)
    assert len(one.clusters) == 3
    assert one.model_dump() == two.model_dump()


def test_monte_carlo_errors():
    doc = noisy()
    res = fit(doc, starts=8, polish=4, hops=2)
    before = [p.y for p in doc.sets["1-HN"]]
    out = monte_carlo(doc, res, 20)
    assert out.monte_carlo == 20 and res.sets["1-HN"].se is None
    assert [p.y for p in doc.sets["1-HN"]] == before  # the data are left alone
    se = out.sets["1-HN"].se
    assert 0 < se["KEX"] < 0.3 * res.sets["1-HN"].params["KEX"]
    assert se["KEX"] == out.sets["0-HN"].se["KEX"]  # shared parameter
    assert monte_carlo(doc, res, 20, jobs=2).sets["1-HN"].se == se

import numpy as np
import pytest

from pikapika.fit import batch, engine
from pikapika.io.inputfile import parse_input
from pikapika.models.registry import MODELS


@pytest.mark.parametrize("function", sorted(batch._ARRAY_FORM))
def test_array_form_equals_one_row_at_a_time(function):
    spec = MODELS[function]
    rng = np.random.default_rng(0)
    rows, points = 4, 6
    titration = function.startswith("TITR")
    n_columns = 4 if titration else 2 if function.startswith("CPMG") else 1
    columns = [rng.uniform(0.01, 0.1, (rows, points)) for _ in range(n_columns)]
    if function.startswith("CPMG"):
        columns = [rng.uniform(50, 2000, (rows, points)), rng.choice([1.0, 1.36], (rows, points))]
    typical = {"DW": 500.0, "KEX": 1500.0, "PDW": 1e5, "PAPB": 0.02, "R20": 10.0, "KD": 1.0, "N": 1.0}
    values = [rng.uniform(0.8, 1.2, (rows, 1)) * typical.get(name, 2.0) for name in spec.shared]
    per_point = [rng.uniform(5, 15, (rows, points)) for _ in spec.per_index]
    together = batch._ARRAY_FORM[function](*columns, *values, *per_point)
    for row in range(rows):
        one = spec.model(*(c[row] for c in columns), *(float(v[row, 0]) for v in values), *(p[row] for p in per_point))
        np.testing.assert_allclose(together[row], one, rtol=1e-10)


def test_same_result_as_one_set_at_a_time():
    x = np.linspace(0, 1, 8)
    lines = ["FUNCTION EXP2\n"]
    rng = np.random.default_rng(1)
    for name, (a, b) in {"1-N": (5.0, -2.0), "2-N": (3.0, -6.0), "3-N": (8.0, -0.5)}.items():
        lines += [f"SET {name}\n", "PAR A 0 20\n", "PAR B -20 0\n"]
        lines += [f"DATA {t:.4f} {a * np.exp(b * t) + 0.05 * rng.standard_normal():.5f} 0.05\n" for t in x]
    doc = parse_input("".join(lines).encode())
    together = engine.fit(doc, seed=3)
    one_by_one = engine.fit(doc, seed=3, side_by_side=False)
    for name in doc.sets:
        assert together.sets[name].chi2 == pytest.approx(one_by_one.sets[name].chi2, rel=1e-6)
        assert together.sets[name].params == pytest.approx(one_by_one.sets[name].params, rel=1e-4)
    assert [c.sets for c in together.clusters] == [["1-N"], ["2-N"], ["3-N"]]

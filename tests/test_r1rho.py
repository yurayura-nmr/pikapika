import numpy as np
import pytest

from pikapika.io.inputfile import parse_input, rewrite
from pikapika.models import r1rho


def test_compiled_matrix_matches_the_eigenvalue_reference():
    if r1rho.r1rho_kernel is None:
        pytest.skip("numba is not installed")
    rng = np.random.default_rng(1)
    for _ in range(40):
        n = 30
        offset, w1 = rng.uniform(-3000, 3000, n), rng.uniform(25, 2000, n)
        field, tau = rng.uniform(1.0, 1.6, n), rng.uniform(0.01, 0.1, n)
        r20, r1 = rng.uniform(1, 30, n), rng.uniform(0.5, 4, n)
        dw, kex, pb = rng.uniform(-5000, 5000), 10 ** rng.uniform(1, 4.5), rng.uniform(0.005, 0.4)
        args = (offset * 2 * np.pi, field, w1 * 2 * np.pi, tau, r20, r1)
        fast = r1rho._matrix(*args[:4], dw, kex, pb, r20, r1)
        np.testing.assert_allclose(fast, r1rho._matrix_numpy(*args, dw, kex, pb), rtol=1e-7, atol=1e-7)


def test_matrix_and_palmer_agree_for_a_small_minor_state():
    w1 = np.linspace(100, 2000, 20)
    args = (w1, 1.0, 0.05, 600.0, 3000.0, 0.02, 10.0)
    np.testing.assert_allclose(r1rho.matrix_on(*args), r1rho.palmer05_on(*args), rtol=0.02)


@pytest.mark.parametrize("function, columns", [
    ("R1RHO_MATRIX_ON", (500.0, 1.2, 0.05)),
    ("R1RHO_MATRIX_OFF", (-800.0, 1.2, 500.0, 0.05)),
])
def test_data_line_columns(function, columns):
    """DATA w1 offset temperature field tau index y err."""
    offset = -800 if function.endswith("_OFF") else 0
    text = f"FUNCTION {function}\nSET a\nDATA 500 {offset} 298.0 1.2 0.05 000 14.2 0.3\n"
    point = parse_input(text.encode()).sets["a"][0]
    assert (point.columns, point.y, point.err, point.index[0]) == (columns, 14.2, 0.3, "0")


def test_two_digit_rate_names():
    text = "FUNCTION R1RHO_MATRIX_ON\nSET a\nPAR R20_0_0 1 20 3\nDATA 500 0 298.0 1.0 0.05 000 14.2 0.3\n"
    doc = parse_input(text.encode())
    assert list(doc.set_params["a"]) == ["R20_0"]
    assert rewrite(doc, doc).decode() == text

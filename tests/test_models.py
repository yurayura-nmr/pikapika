import numpy as np

from pikapika.io.inputfile import parse_input
from pikapika.models.cpmg import meiboom, richards

NU = np.array([100.0, 500.0, 2000.0])


def test_richards_without_shift_difference_is_flat():
    assert np.allclose(richards(NU, 1.0, 0.0, 1000.0, 0.05, 10.0), 10.0)


def test_richards_approaches_meiboom_in_fast_exchange():
    dw, kex, papb = 200.0, 20000.0, 0.09
    full = richards(NU, 1.0, dw, kex, papb, 10.0)
    fast = meiboom(NU, 1.0, kex, papb * dw**2, 10.0)
    assert np.allclose(full, fast, rtol=1e-3)


def test_richards_overflow_branch_is_finite():
    assert np.isfinite(richards(np.array([1.0]), 1.0, 500.0, 5000.0, 0.05, 10.0)).all()


def test_input_roundtrip_and_columns():
    raw = b"FUNCTION CPMG_CONST\r\nSET 1-HN\r\n DATA 50.0 298.0 1.4 10 9.5 0.1\r\n"
    doc = parse_input(raw)
    point = doc.sets["1-HN"][0]
    assert doc.dumps() == raw
    assert (point.inv_tcp, point.field_ratio, point.r20_name) == (50.0, 1.4, "R20_1_0")

"""The example inputs of the published data read, and the quick ones give the chi2 listed in examples/README.md."""
from pathlib import Path

import pytest

from pikapika.fit.engine import fit
from pikapika.io.inputfile import read_input

EXAMPLES = Path(__file__).parent.parent / "examples"
QUICK = {
    "ubiquitin_R2_decays.in": 1164.499,
    "NBR1_titration.in": 884.016,
    "cyclic_diUb_Luz-Meiboom.in": 7426.438,
    "ubiquitin_R1rho_each_residue.in": 51.833,
    "ubiquitin_R1rho_shared_exchange.in": 55.124,
}


def test_every_example_reads():
    files = sorted(EXAMPLES.glob("*.in"))
    assert len(files) == 10
    for path in files:
        doc = read_input(path)
        assert doc.function and doc.sets


@pytest.mark.parametrize("name, chi2", QUICK.items())
def test_example_fit(name, chi2):
    result = fit(read_input(EXAMPLES / name))
    assert result.chi2 == pytest.approx(chi2, rel=2e-4)

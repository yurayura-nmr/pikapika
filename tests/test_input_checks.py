import numpy as np
import pytest
from test_spectra import _nv

from pikapika.cli import main
from pikapika.io.inputfile import parse_input
from pikapika.picking import pick
from pikapika.spectra import read_nv

LINE = "FUNCTION LINEAR\nSET r1\nPAR A -10 10\nPAR B -1 1\nDATA 0 1.0 0.01\nDATA 5 {y} {err}\nDATA 10 1.4 0.01\n"


def test_a_good_input_still_reads():
    assert len(parse_input(LINE.format(y="1.2", err="0.01").encode()).sets["r1"]) == 3


@pytest.mark.parametrize("y, err, word", [("1.2", "0", "positive"), ("1.2", "-1", "positive"),
                                          ("nan", "0.01", "finite"), ("1.2", "inf", "finite")])
def test_a_bad_value_is_refused_with_its_line(y, err, word):
    with pytest.raises(ValueError, match=word) as caught:
        parse_input(LINE.format(y=y, err=err).encode())
    assert "r1" in str(caught.value) and "DATA 5" in str(caught.value)


def test_fit_of_a_missing_file_says_so_without_a_traceback(tmp_path):
    with pytest.raises(SystemExit, match=r"fit: .*nothere\.in"):
        main(["fit", str(tmp_path / "nothere.in")])


def test_fit_with_as_many_parameters_as_points_warns(tmp_path, capsys):
    path = tmp_path / "two.in"
    path.write_text("FUNCTION LINEAR\nSET r1\nPAR A -10 10\nPAR B -1 1\nDATA 0 1.0 0.01\nDATA 5 1.2 0.01\n")
    main(["fit", str(path)])
    out = capsys.readouterr().out
    assert "DoF=0" in out and "chi2/DoF" not in out and "warning" in out


def test_picker_refuses_a_threshold_or_data_that_are_not_numbers(tmp_path):
    _nv(tmp_path / "a.nv", np.random.default_rng(0).normal(0, 10, (32, 64)).astype("f4"), block=(8, 4))
    data, x, y = read_nv(tmp_path / "a.nv")
    for sigma in (float("nan"), float("inf"), 0.0):
        with pytest.raises(ValueError, match="sigma"):
            pick(data, x, y, sigma)
    data = data.copy()
    data[0, 0] = np.nan
    with pytest.raises(ValueError, match="not numbers"):
        pick(data, x, y)


def test_a_cut_off_plane_says_it_is_incomplete(tmp_path):
    _nv(tmp_path / "a.nv", np.zeros((32, 64), "f4"), block=(8, 4))
    raw = (tmp_path / "a.nv").read_bytes()
    (tmp_path / "cut.nv").write_bytes(raw[: len(raw) // 2])
    with pytest.raises(ValueError, match="incomplete"):
        read_nv(tmp_path / "cut.nv")

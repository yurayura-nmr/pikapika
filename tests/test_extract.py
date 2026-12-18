import numpy as np
import pytest
from test_spectra import _nv

from pikapika.cli import main
from pikapika.extract import load
from pikapika.io.inputfile import parse_input, read_input
from pikapika.spectra import Spectra

XPK = """label dataset sw sf
HN 15N
plane.nv
3500.000 2400.000
700.0000 70.0000
 HN.L  HN.P  HN.W  HN.B  HN.E  HN.J  HN.U  15N.L  15N.P  15N.W  15N.B  15N.E  15N.J  15N.U  vol  int  stat  comment  flag0
"""


def _xpk(path, peaks):
    row = "{i}  {{{label}.HN}}  {x:.4f}  0.05  0.05  ++  0.0  {{}}  {{{label}.N}}  {y:.4f}  0.05  0.05  ?  0.0  {{?}}  1.0 1.0 0 {{?}} 0\n"
    path.write_text(XPK + "".join(row.format(i=i, label=n, x=x, y=y) for i, (n, x, y) in enumerate(peaks)))


def _project(folder, heights):
    """Planes with one peak of the given height each; the peak sits on point (x 10, y 8)."""
    x, y = 8.0, 118.0  # ppm of the reference points written by _nv
    rows = []
    for k, (height, delay, nu) in enumerate(heights):
        data = np.zeros((16, 32))
        data[8, 10] = height
        _nv(folder / f"p{k}.nv", data)
        rows.append(f"SPECTRUM p{k}.nv {delay} {nu}")
    _xpk(folder / "peaks.xpk", [("7", x, y)])
    (folder / "list.in").write_text("\n".join(["FIELD 70.0", "PEAKLIST peaks.xpk", *rows]))
    return folder / "list.in"


def test_rates_and_errors_from_repeated_planes(tmp_path, capsys):
    listing = _project(tmp_path, [(1000, 0, 0), (400, 0.03, 100), (410, 0.03, 100), (700, 0.03, 200)])
    out = tmp_path / "pika.in"
    main(["extract", str(listing), "-o", str(out)])
    points = read_input(out).sets["7-HN"]
    sigma = 10 / np.sqrt(2)
    np.testing.assert_allclose([p.y for p in points], [-np.log(v / 1000) / 0.03 for v in (400, 410, 700)], atol=1e-5)
    np.testing.assert_allclose([p.err for p in points], [sigma / (v * 0.03) for v in (400, 410, 700)], atol=1e-5)
    with pytest.raises(SystemExit, match="exists"):
        main(["extract", str(listing), "-o", str(out)])
    # the listing itself serves the peak viewer
    assert Spectra([listing]).peak("7-HN", 200, points[-1].y)["plane"]["file"] == "p3.nv"


def test_errors_from_empty_boxes(tmp_path):
    listing = _project(tmp_path, [(1000, 0, 0), (400, 0.03, 100)])
    out = tmp_path / "pika.in"
    with pytest.raises(SystemExit, match="--noise"):
        main(["extract", str(listing), "-o", str(out)])
    # boxes on the noise-free planes have zero spread, so give the planes a known pattern first
    for k, height in enumerate((1000, 400)):
        data = np.zeros((16, 32))
        data[8, 10] = height
        data[3, 3:26:5] = [1, -1, 2, -2, 0]
        _nv(tmp_path / f"p{k}.nv", data)
    empty = [(str(i), 8.0 - (col - 10) * 3500 / (32 * 700), 118.0 - (3 - 8) * 2400 / (16 * 70))
             for i, col in enumerate(range(3, 26, 5))]
    _xpk(tmp_path / "empty.xpk", empty)
    main(["extract", str(listing), "-o", str(out), "--noise", str(tmp_path / "empty.xpk"), "--shared"])
    doc = read_input(out)
    sigma = np.std([1, -1, 2, -2, 0], ddof=1)
    assert doc.sets["7-HN"][0].err == pytest.approx(sigma / (400 * 0.03), abs=1e-5)
    assert [p.label for p in doc.params][:2] == ["KEX_0", "PAPB"]


def test_tolerance_follows_a_moved_peak(tmp_path):
    listing = _project(tmp_path, [(1000, 0, 0), (400, 0.03, 100), (400, 0.03, 100)])
    moved = np.zeros((16, 32))
    moved[8, 13] = 400  # three points along 1H, 3 * 3500 / 32 = 328 Hz
    _nv(tmp_path / "p1.nv", moved)
    fixed = load(listing)
    assert fixed.planes[1].peaks["7.HN"][2] == 0
    listing.write_text(listing.read_text() + "\nTOLERANCE 350 0\n")
    followed = load(listing)
    assert followed.planes[1].peaks["7.HN"][2] == 400 and followed.planes[0].peaks["7.HN"][2] == 1000


def test_field_is_read_from_the_planes_when_not_given(tmp_path):
    from pikapika.extract import load

    listing = _project(tmp_path, [(1000, 0, 0), (400, 0.03, 100), (410, 0.03, 100)])
    listing.write_text(listing.read_text().replace("FIELD 70.0\n", "").replace("FIELD 70.0", ""))
    assert load(listing).field == 70.0  # the 15N frequency written in the planes


def test_cleanex_input_from_planes(tmp_path):
    from pikapika.extract import load, write_input

    rows = []
    for k, (height, tm) in enumerate(((1000, 0), (100, 0.02), (130, 0.02), (400, 0.05), (990, 0), (600, 0.1))):
        data = np.zeros((16, 32))
        data[8, 10] = height
        _nv(tmp_path / f"p{k}.nv", data)
        rows.append(f"MIXING p{k}.nv {tm}")
    _xpk(tmp_path / "peaks.xpk", [("7", 8.0, 118.0)])
    (tmp_path / "list.in").write_text("\n".join(["PEAKLIST peaks.xpk", *rows]))
    text, report = write_input([load(tmp_path / "list.in")])
    assert report["fields"][0]["error_from"] == "repeated planes"
    doc = parse_input(text.encode())
    points = doc.sets["7-HN"]
    i0, sigma = 995.0, 30 / np.sqrt(2)
    assert doc.function == "CLEANEX" and points[0].y == 0
    np.testing.assert_allclose([p.y for p in points[1:]], [v / i0 for v in (100, 130, 400, 600)], atol=1e-5)
    np.testing.assert_allclose([p.err for p in points[1:]], sigma / i0, atol=1e-5)

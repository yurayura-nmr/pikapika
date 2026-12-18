import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest
from test_extract import _project

from pikapika import api
from pikapika.io.inputfile import parse_input, rewrite
from pikapika.server.ui import make_server
from pikapika.server.uploads import Uploads


@pytest.fixture
def server():
    server = make_server(0, token="t")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _call(url, data=None, method=None):
    request = urllib.request.Request(url, data, {"X-Token": "t"}, method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        return json.loads(error.read())


def test_page_route_from_spectra_to_peak(server, tmp_path):
    _project(tmp_path, [(1000, 0, 0), (400, 0.03, 100), (410, 0.03, 100), (700, 0.03, 200)])
    for i, path in enumerate(sorted(tmp_path.iterdir())):
        query = urllib.parse.urlencode({"group": "0", "name": path.name, "first": int(i == 0)})
        assert _call(f"{server}/api/upload?{query}", path.read_bytes()) == {"ok": True}
    made = _call(server + "/api/extract", method="POST")
    assert made["residues"] == 1 and "SET 7-HN" in made["input"]
    assert _call(server + "/api/fit?starts=3", made["input"].encode()) == {"started": True}
    for _ in range(200):
        if _call(server + "/api/status")["status"] != "running":
            break
        threading.Event().wait(0.05)
    y = -np.log(0.7) / 0.03
    found = _call(f"{server}/api/peak?set=7-HN&inv_tcp=200&y={y:.5f}")
    assert found["plane"]["file"] == "p3.nv"


def test_uploads_cannot_name_other_folders(tmp_path):
    uploads = Uploads()
    for name in ("..", "a:b", ""):
        with pytest.raises(ValueError, match="cannot take"):
            uploads.add("0", name, b"x")
    with pytest.raises(ValueError, match="cannot take"):
        uploads.add("elsewhere", "list.in", b"x")
    listing = _project(tmp_path, [(1000, 0, 0), (400, 0.03, 100), (410, 0.03, 100)])
    # a list file that points outside is read as naming its own folder
    outside = listing.read_text().replace("SPECTRUM p0.nv", f"SPECTRUM {tmp_path / 'p0.nv'}")
    uploads.add("0", "list.in", outside.encode())
    for name in ("peaks.xpk", "p1.nv", "p2.nv"):
        uploads.add("0", name, (tmp_path / name).read_bytes())
    with pytest.raises(ValueError, match=r"p0\.nv, which was not among"):
        uploads.extract()


_TWO_SHARED = b"""# comment stays
FUNCTION CPMG_RICHARDS
GPAR KEX_0 100 5000
GPAR PAPB 0.005 0.2
""" + b"".join(b"""SET %d
PAR KEX_0 KEX_0
PAR PAPB PAPB
PAR DW 10 5000
PAR R20_0_0 1 40
 DATA 100 298 1.0 00 20.0 0.5
""" % i for i in (1, 2, 3, 4))


def _labels(doc):
    return {n: {k: doc.params[i].label for k, i in ids.items()} for n, ids in doc.set_params.items()}


def test_sharing_is_written_back_as_fitted():
    doc = parse_input(_TWO_SHARED)
    assert api.sharing(doc)["sets"]["1"] == {"KEX_0": "global", "PAPB": "global", "DW": "local", "R20_0_0": "local"}
    changes = {"KEX_0": {"A": ["1", "2"], "local": ["4"]}, "PAPB": {"global": ["1"], "B": ["3"]},
               "R20_0_0": {"C": ["1", "2"]}, "NOT_THERE": {"A": ["1"]}}
    new = api.share(doc, changes)
    label = _labels(new)
    assert label["1"]["KEX_0"] == label["2"]["KEX_0"] == "KEX_0_A" and label["3"]["KEX_0"] == "KEX_0"
    assert label["4"]["KEX_0"] == "4:KEX_0" and label["1"]["PAPB"] == "PAPB" and label["3"]["PAPB"] == "PAPB_B"
    assert label["1"]["R20_0_0"] == label["2"]["R20_0_0"] == "R20_0_0_C"
    written = rewrite(doc, api.exclude(new, ["2"]))
    again = parse_input(written)
    assert written.startswith(b"# comment stays") and list(again.sets) == ["1", "3", "4"]
    for name, ids in again.set_params.items():
        assert {k: again.params[i] for k, i in ids.items()} == {k: new.params[i] for k, i in
                                                                 new.set_params[name].items()}
    assert api.sharing(again)["sets"]["1"]["KEX_0"] == "A"
    assert api.share(doc, {"KEX_0": {"global": ["1"]}}) is doc and rewrite(doc, doc) == _TWO_SHARED
    # joining a value the input already shares
    back = api.share(new, {"KEX_0": {"global": ["4"]}})
    assert back.set_params["4"]["KEX_0"] == back.set_params["3"]["KEX_0"]
    with pytest.raises(ValueError, match="not a group name"):
        api.share(doc, {"KEX_0": {"a b": ["1"]}})


def test_fit_with_changed_sharing_over_http(server):
    changes = urllib.parse.quote(json.dumps({"KEX_0": {"A": ["1", "2"]}}))
    assert _call(server + "/api/inspect", _TWO_SHARED)["sharing"]["columns"] == ["KEX_0", "PAPB", "DW", "R20_0_0"]
    assert _call(f"{server}/api/fit?starts=3&changes={changes}", _TWO_SHARED) == {"started": True}
    for _ in range(200):
        if _call(server + "/api/status")["status"] != "running":
            break
        threading.Event().wait(0.05)
    result = _call(server + "/api/result")
    sets = {s["name"]: s["params"] for s in result["sets"]}
    # one point per set: many values fit exactly, so check what is tied together, not that the groups differ
    assert sets["1"]["KEX_0"] == sets["2"]["KEX_0"] and sets["3"]["KEX_0"] == sets["4"]["KEX_0"]
    assert result["dof"] == 4 - 11  # 11 free: two KEX_0 (A and global), one PAPB, four DW, four R20


def test_cleanex_point_shows_the_spectrum_of_its_mixing_time(tmp_path):
    from test_spectra import _nv

    from pikapika.spectra import read_nv

    folder = tmp_path / "spect"
    folder.mkdir()
    for number, height in enumerate((1000.0, 150.0, 350.0)):
        data = np.zeros((16, 32))
        data[8, 10] = height
        _nv(folder / f"c{number}.nv", data)
    _, x, y = read_nv(folder / "c0.nv")
    (folder / "peaks.xpk").write_text(
        "label dataset sw sf\nHN 15N\nplane.nv\n3500.000 2400.000\n700.0000 70.0000\n"
        " HN.L  HN.P  HN.W  15N.L  15N.P  15N.W\n"
        f"0  {{4.HN}}  {float(x.ppm(10)):.4f}  0.05  {{4.N}}  {float(y.ppm(8)):.4f}  0.05\n")
    (folder / "list.in").write_text(
        "BOXSIZE 0\nPEAKLIST peaks.xpk\nMIXING c0.nv 0\nMIXING c1.nv 0.0251\nMIXING c2.nv 0.1002\n")
    server = make_server(0, token="t", spectra=[folder])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        text = ("FUNCTION CLEANEX\nMETHOD ONE\nSET 4-HN\nPAR K 0.1 50 10\nPAR R1A 0.1 10 1\nPAR R1B 0.1 10 1\n"
                "DATA 0 76.0 0 0 0.03\nDATA 0.0251 76.0 0 0.144 0.03\nDATA 0.1002 76.0 0 0.355 0.03\n")
        assert _call(f"{base}/api/fit?starts=2", text.encode()) == {"started": True}
        for _ in range(200):
            if _call(base + "/api/status")["status"] != "running":
                break
            threading.Event().wait(0.05)
        found = _call(f"{base}/api/peak?set=4-HN&inv_tcp=0.1002&y=0.355&mixing=1")
        assert found["plane"]["file"] == "c2.nv" and found["reference"]["file"] == "c0.nv"
    finally:
        server.shutdown()
        server.server_close()


def test_planes_described_in_the_page_are_attached_for_hover(server, tmp_path):
    """What the plane table sends: planes, peak list and a generated list file; then the residue check."""
    from test_spectra import _nv

    from pikapika.spectra import read_nv

    for number, height in enumerate((1000.0, 150.0)):
        data = np.zeros((16, 32))
        data[8, 10] = height
        _nv(tmp_path / f"c{number}.nv", data)
    _, x, y = read_nv(tmp_path / "c0.nv")
    (tmp_path / "peaks.xpk").write_text(
        "label dataset sw sf\nHN 15N\nplane.nv\n3500.000 2400.000\n700.0000 70.0000\n"
        " HN.L  HN.P  HN.W  15N.L  15N.P  15N.W\n"
        f"0  {{4}}  {float(x.ppm(10)):.4f}  0.05  {{4}}  {float(y.ppm(8)):.4f}  0.05\n")
    (tmp_path / "list.in").write_text("BOXSIZE 1\nPEAKLIST peaks.xpk\nMIXING c0.nv 0\nMIXING c1.nv 0.0251\n")
    for i, name in enumerate(("c0.nv", "c1.nv", "peaks.xpk", "list.in")):
        query = urllib.parse.urlencode({"group": "0", "name": name, "first": int(i == 0)})
        assert _call(f"{server}/api/upload?{query}", (tmp_path / name).read_bytes()) == {"ok": True}
    report = _call(server + "/api/attach?set=4-HN&set=9-HN", method="POST")
    assert report["planes"] == 2 and report["peaks"] == 1
    assert report["found"] == ["4-HN"] and report["missing"] == ["9-HN"]
    assert _call(server + "/api/attach?set=4-HN", method="POST")["found"] == ["4-HN"]


def _fitted(server, tmp_path, note="") -> dict:
    """CLEANEX planes with a second peak that is stronger in later planes; the page route up to a finished fit."""
    from test_spectra import _nv

    from pikapika.spectra import read_nv

    rows = []
    for number, (tm, first, second) in enumerate(((0, 1000, 800), (0.05, 300, 100), (0.05, 330, 100), (0.1, 450, 500))):
        data = np.zeros((16, 64))
        data[8, 10], data[8, 30] = first, second
        _nv(tmp_path / f"c{number}.nv", data, block=(8, 4))
        rows.append(f"MIXING c{number}.nv {tm}")
    _, x, y = read_nv(tmp_path / "c0.nv")
    (tmp_path / "peaks.xpk").write_text(
        "label dataset sw sf\nHN 15N\nplane.nv\n3500.000 2400.000\n700.0000 70.0000\n"
        " HN.L  HN.P  HN.W  15N.L  15N.P  15N.W\n"
        f"0  {{4.HN}}  {float(x.ppm(10)):.4f}  0.05  {{4.N}}  {float(y.ppm(8)):.4f}  0.05\n")
    (tmp_path / "list.in").write_text("\n".join(["BOXSIZE 0", "PEAKLIST peaks.xpk", *rows]))
    for i, name in enumerate(["list.in", "peaks.xpk", *(f"c{n}.nv" for n in range(4))]):
        query = urllib.parse.urlencode({"group": "0", "name": name, "first": int(i == 0)})
        assert _call(f"{server}/api/upload?{query}", (tmp_path / name).read_bytes()) == {"ok": True}
    made = _call(server + "/api/extract", method="POST")
    assert _call(f"{server}/api/fit?starts=2", made["input"].encode()) == {"started": True}
    for _ in range(200):
        if _call(server + "/api/status")["status"] != "running":
            break
        threading.Event().wait(0.05)
    return {"input": made["input"], "x_other": float(x.ppm(30)), "y_peak": float(y.ppm(8))}


def test_a_point_can_be_measured_again_at_another_position(server, tmp_path):
    from pikapika.io.inputfile import parse_input

    run = _fitted(server, tmp_path)
    point = parse_input(run["input"].encode()).sets["4-HN"][-1]  # mixing time 0.1: plane c3, I / I0 = 450 / 1000
    assert point.y == pytest.approx(0.45)
    query = urllib.parse.urlencode({"set": "4-HN", "inv_tcp": point.inv_tcp, "y": point.y, "mixing": 1,
                                    "x_ppm": run["x_other"], "y_ppm": run["y_peak"], "apply": 0})
    shown = _call(f"{server}/api/repick?{query}", method="POST")
    assert shown["file"] == "c3.nv" and shown["intensity_old"] == 450 and shown["intensity_new"] == 500
    assert shown["value_old"] == pytest.approx(0.45) and shown["value_new"] == pytest.approx(0.5) and shown["can_apply"]
    done = _call(f"{server}/api/repick?{query.replace('apply=0', 'apply=1')}", method="POST")
    assert "# re-picked: 4.HN in c3.nv" in done["input"]
    points = parse_input(done["input"].encode()).sets["4-HN"]
    assert [round(p.y, 4) for p in points if p.inv_tcp == 0.1] == [0.5]
    assert [round(p.y, 4) for p in points if p.inv_tcp == 0.05] == [0.3, 0.33]  # the others are as before
    nowhere = urllib.parse.urlencode({"set": "4-HN", "inv_tcp": 0.1, "y": 0.45, "mixing": 1, "x_ppm": 99.0,
                                      "y_ppm": 99.0, "apply": 0})
    assert "outside" in _call(f"{server}/api/repick?{nowhere}", method="POST")["error"]

import numpy as np
import pytest
from test_spectra import _nv

from pikapika.cli import main
from pikapika.extract import read_xpk
from pikapika.picking import noise_of, pick, pick_file
from pikapika.spectra import read_nv


def _plane(path, peaks, seed=0, noise=10.0, shape=(32, 64)):
    """Gaussian peaks (row, col, height) on noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    data = rng.normal(0, noise, shape)
    for r, c, h in peaks:
        data = data + h * np.exp(-((xx - c) ** 2 + (yy - r) ** 2) / 4.0)
    _nv(path, data.astype("f4"), block=(8, 4))
    return data


PEAKS = [(8, 12, 1000.0), (20, 30, 500.0), (14, 50, 300.0)]


def test_finds_the_peaks_strongest_first_and_not_the_noise(tmp_path):
    _plane(tmp_path / "ref.nv", PEAKS)
    picks, info, x, y = pick_file(tmp_path / "ref.nv", sigma=8)
    assert [p.name for p in picks] == ["?001", "?002", "?003"]
    for found, (r, c, h) in zip(picks, PEAKS, strict=True):
        assert found.x_ppm == pytest.approx(float(x.ppm(c)), abs=0.5 * x.sw / (x.size * x.sf) * 2)
        assert found.y_ppm == pytest.approx(float(y.ppm(r)), abs=y.sw / (y.size * y.sf) * 1.0)
        assert found.height == pytest.approx(h, rel=0.1)
    assert info["peaks"] == 3 and info["threshold"] == pytest.approx(8 * info["noise"])


def test_lower_threshold_picks_more_and_negative_peaks_are_ignored(tmp_path):
    _plane(tmp_path / "ref.nv", PEAKS + [(26, 5, -900.0)])
    data, x, y = read_nv(tmp_path / "ref.nv")
    strict, _ = pick(data, x, y, sigma=8)
    assert len(strict) == 3  # the negative one is not picked
    loose, _ = pick(data, x, y, sigma=2)
    assert len(loose) > len(strict)


def test_position_is_refined_between_points(tmp_path):
    shape = (32, 64)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    data = 1000 * np.exp(-((xx - 12.3) ** 2 + (yy - 8.0) ** 2) / 4.0) + np.random.default_rng(1).normal(0, 1, shape)
    _nv(tmp_path / "ref.nv", data.astype("f4"), block=(8, 4))
    (found,), _, x, _ = pick_file(tmp_path / "ref.nv", 8)
    assert found.x_ppm == pytest.approx(float(x.ppm(12.3)), abs=0.1 * x.sw / (x.size * x.sf))


def test_a_flat_top_is_one_peak_and_a_constant_plane_is_refused():
    from pikapika.spectra import Axis

    axis = Axis(8, 4, 700.0, 3500.0, 4.0, 8.0)
    flat = np.zeros((8, 8))
    flat[3:5, 3:5] = 100.0
    flat += np.random.default_rng(0).normal(0, 0.1, flat.shape)
    flat[3:5, 3:5] = 100.0
    assert len(pick(flat, axis, axis, 8)[0]) == 1
    with pytest.raises(ValueError, match="no noise"):
        pick(np.ones((8, 8)), axis, axis)


def test_command_writes_a_list_that_extract_reads_back(tmp_path, capsys):
    _plane(tmp_path / "ref.nv", PEAKS)
    out = tmp_path / "peaks.xpk"
    main(["pick", str(tmp_path / "ref.nv"), "-o", str(out)])
    assert "3 peaks" in capsys.readouterr().out
    peaks = read_xpk(out)
    assert [p[0] for p in peaks] == ["?001.HN", "?002.HN", "?003.HN"]
    assert set(peaks[0][1]) == {"HN", "15N"}
    with pytest.raises(SystemExit, match="exists"):
        main(["pick", str(tmp_path / "ref.nv"), "-o", str(out)])
    main(["pick", str(tmp_path / "ref.nv"), "-o", str(out), "--overwrite", "--sigma", "20"])


def test_noise_is_robust_to_peaks(tmp_path):
    data = _plane(tmp_path / "ref.nv", PEAKS)
    assert noise_of(data) == pytest.approx(10.0, rel=0.1)


def _planes(folder, heights=(1000.0, 400.0, 410.0, 700.0)):
    """Reference plane and three more, one peak each at the same place, on noise; a list file with PEAKLIST auto."""
    rows = []
    for k, (height, delay, nu) in enumerate(zip(heights, (0, 0.03, 0.03, 0.03), (0, 100, 100, 200), strict=True)):
        _plane(folder / f"p{k}.nv", [(8, 12, height)], seed=k)
        rows.append(f"SPECTRUM p{k}.nv {delay} {nu}")
    return rows


def test_extract_with_an_automatic_peak_list(tmp_path, capsys):
    from pikapika.io.inputfile import read_input

    rows = _planes(tmp_path)
    (tmp_path / "list.in").write_text("\n".join(["FIELD 70.0", "PEAKLIST auto 8", *rows]))
    out = tmp_path / "pika.in"
    main(["extract", str(tmp_path / "list.in"), "-o", str(out)])
    text = capsys.readouterr().out
    assert "1 residues" in text and "unassigned" in text
    assert list(read_input(out).sets) == ["?001-HN"]
    kept = tmp_path / "pika_p0_picked.xpk"  # the picks are kept for a look
    assert [p[0] for p in read_xpk(kept)] == ["?001.HN"]
    rates = [p.y for p in read_input(out).sets["?001-HN"]]
    assert rates == pytest.approx([-np.log(v / 1000) / 0.03 for v in (405, 405, 700)], rel=0.1)


def test_automatic_list_needs_a_reference_plane_and_a_peak(tmp_path):
    from pikapika.extract import load

    rows = _planes(tmp_path)
    (tmp_path / "none.in").write_text("\n".join(["PEAKLIST auto", *rows[1:]]))
    with pytest.raises(ValueError, match="reference plane"):
        load(tmp_path / "none.in")
    (tmp_path / "high.in").write_text("\n".join(["PEAKLIST auto 1000", *rows]))
    with pytest.raises(ValueError, match="lower sigma"):
        load(tmp_path / "high.in")


def test_the_page_can_ask_for_the_picks_of_the_reference_plane(tmp_path):
    import json
    import threading
    import urllib.error
    import urllib.request

    from pikapika.server.ui import make_server

    rows = _planes(tmp_path)
    (tmp_path / "list.in").write_text("\n".join(["FIELD 70.0", "PEAKLIST auto 8", *rows]))
    server = make_server(0, token="secret", spectra=[tmp_path])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        request = urllib.request.Request(base + path, headers={"X-Token": "secret"})
        with urllib.request.urlopen(request) as reply:
            return reply.read()

    try:
        found = json.loads(get("/api/picks?sigma=8"))
        assert found["file"] == "p0.nv" and found["peaks"] == 1 and found["picks"][0]["name"] == "?001"
        rows_, cols_ = len(found["values"]), len(found["values"][0])
        assert rows_ <= 160 and cols_ <= 320 and max(max(r) for r in found["values"]) > 900  # the peak survives thinning
        assert get("/api/picks?sigma=8&download=1").startswith(b"label dataset")
        with pytest.raises(urllib.error.HTTPError) as error:
            get("/api/picks?sigma=0")
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_the_thinned_grid_keeps_weak_peaks_and_stays_small():
    from pikapika.picking import grid
    from pikapika.spectra import Axis

    data = np.zeros((1000, 2000))
    data[501, 1003] = 7.0
    data[10, 10] = -9.0
    axis_x, axis_y = Axis(2000, 4, 700.0, 7000.0, 0.0, 12.0), Axis(1000, 4, 70.0, 2400.0, 0.0, 130.0)
    thin = grid(data, axis_x, axis_y)
    values = np.array(thin["values"])
    assert values.shape[0] <= 160 and values.shape[1] <= 320
    assert values.max() == 7.0 and values.min() == -9.0
    assert thin["x_ppm"][0] > thin["x_ppm"][1]


def test_extract_records_the_planes_and_ui_finds_them_again(tmp_path):
    import json
    import threading
    import urllib.request

    from pikapika.cli import recorded_spectra
    from pikapika.server.ui import make_server

    data = tmp_path / "data"
    data.mkdir()
    rows = _planes(data)
    (data / "list.in").write_text("\n".join(["FIELD 70.0", "PEAKLIST auto 8", *rows]))
    out = tmp_path / "work" / "pika.in"
    out.parent.mkdir()
    main(["extract", str(data / "list.in"), "-o", str(out)])
    first = out.read_text().splitlines()[0]
    assert first.startswith("# spectra: ") and "data" in first
    assert recorded_spectra(out) == [(data / "list.in").resolve()]  # relative in the file, found again from anywhere
    server = make_server(0, token="secret", spectra=recorded_spectra(out), start=(out.name, out.read_text()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/api/start", headers={"X-Token": "secret"})
        begun = json.loads(urllib.request.urlopen(request).read())
        assert begun["name"] == "pika.in" and "SET ?001-HN" in begun["input"]
        assert server.RequestHandlerClass.state.spectra.reference_file().name == "p0.nv"
    finally:
        server.shutdown()
        server.server_close()
    (tmp_path / "plain.in").write_text("FUNCTION CPMG_RICHARDS\n")
    assert recorded_spectra(tmp_path / "plain.in") == []  # an input from elsewhere names no planes


def test_uploaded_planes_outlive_a_new_upload_and_a_missing_spectrum_is_explained(tmp_path):
    from pikapika.io.inputfile import parse_input
    from pikapika.server.ui import State, _peak

    state = State("t")
    rows = _planes(tmp_path)
    for f in sorted(tmp_path.glob("p*.nv")):
        state.upload("0", f.name, f.read_bytes(), first=f.name == "p0.nv")
    state.upload("0", "list.in", "\n".join(["PEAKLIST auto 8", *rows]).encode(), first=False)
    made = state.extract(False)
    spectra = state.spectra
    state.upload("0", "p0.nv", (tmp_path / "p0.nv").read_bytes(), first=True)  # a new upload replaces the old folder ...
    assert all(p.file.is_file() for p in spectra.groups[0][0])  # ... but the planes in use stay
    state.doc = parse_input(made["input"].encode())
    state.spectra = spectra
    point = state.doc.sets["?001-HN"][0]
    found = _peak(state, {"set": "?001-HN", "inv_tcp": str(point.inv_tcp), "y": str(point.y)})
    assert found["plane"]["file"].startswith("p")
    assert "differ" in spectra.why_not("?001-HN", 100.0, 99.0, [(100.0, 99.0)])
    assert "no peak called" in spectra.why_not("5-HN", 100.0, 1.0)
    with pytest.raises(ValueError, match="not in the fitted input"):
        _peak(state, {"set": "?001-HN", "inv_tcp": "100", "y": "99.0"})
    state.spectra = None
    with pytest.raises(ValueError, match="no spectra are loaded"):
        _peak(state, {"set": "?001-HN", "inv_tcp": "100", "y": "99.0"})

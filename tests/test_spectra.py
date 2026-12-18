import struct

import numpy as np

from pikapika.spectra import Spectra, read_nv


def _folder(folder, x_ppm, y_ppm, rows):
    """A peak list with residue 7 at this position, and a list file naming the planes (file, T, 1/tcp)."""
    (folder / "peaks.xpk").write_text(
        "label dataset sw sf\nHN 15N\nplane.nv\n3500.000 2400.000\n700.0000 70.0000\n"
        " HN.L  HN.P  HN.W  15N.L  15N.P  15N.W\n"
        f"0  {{7.HN}}  {x_ppm:.4f}  0.05  {{7.N}}  {y_ppm:.4f}  0.05\n")
    lines = ["FIELD 70.0", "BOXSIZE 0", "PEAKLIST peaks.xpk", *(f"SPECTRUM {n} {d} {nu}" for n, d, nu in rows)]
    (folder / "list.in").write_text("\n".join(lines))


def _nv(path, data, block=(8, 4)):
    ny, nx = data.shape
    head = bytearray(2048)
    struct.pack_into("<7i", head, 0, 874032077, 0, 0, 2048, 0, block[0] * block[1], 2)
    for d, (size, b, sf, sw, ref, ppm) in enumerate(((nx, block[0], 700.0, 3500.0, 10, 8.0),
                                                     (ny, block[1], 70.0, 2400.0, 8, 118.0))):
        struct.pack_into("<2i", head, 1024 + 128 * d, size, b)
        struct.pack_into("<4f", head, 1024 + 128 * d + 24, sf, sw, ref, ppm)
    bx, by = block
    blocks = data.reshape(ny // by, by, nx // bx, bx).transpose(0, 2, 1, 3)
    path.write_bytes(bytes(head) + blocks.astype("<f4").tobytes())


def test_two_folders_each_serve_their_own_field(tmp_path):
    curves = {"low": [(100, 30.0), (200, 25.0)], "high": [(100, 30.04), (200, 25.04)]}  # deliberately close
    for name, curve in curves.items():
        (tmp_path / name).mkdir()
        rows = []
        for number, (nu, r2) in enumerate([(0, 0.0), *curve]):
            delay = 0.03 if number else 0.0
            data = np.zeros((16, 32))
            data[8, 10] = 1000 * np.exp(-r2 * 0.03)
            _nv(tmp_path / name / f"p{number}.nv", data)
            rows.append((f"p{number}.nv", delay, nu))
        _folder(tmp_path / name, 8.0, 118.0, rows)
    for order in (("low", "high"), ("high", "low")):
        spectra = Spectra([tmp_path / name for name in order])
        for name, curve in curves.items():
            found = spectra.find("7-HN", 200, curve[1][1], curve)
            assert found[0].file.parent.name == name


def test_reads_tiles_and_matches_a_point_to_its_plane(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (16, 32))
    rows = []
    for number, (delay, inv_tcp, height) in enumerate(((0, 0, 1000.0), (0.03, 100, 400.0), (0.03, 200, 700.0))):
        data = base.copy()
        data[8, 10] += height
        _nv(tmp_path / f"p{number}.nv", data)
        read, x, y = read_nv(tmp_path / f"p{number}.nv")
        np.testing.assert_allclose(read, data, rtol=1e-6)
        assert x.point(float(x.ppm(10))) == 10
        rows.append((f"p{number}.nv", delay, inv_tcp))
    _folder(tmp_path, float(x.ppm(10)), float(y.ppm(8)), rows)
    spectra = Spectra([tmp_path])
    r2 = -np.log(700.0 / 1000.0) / 0.03
    found = spectra.peak("7-HN", 200, r2)
    assert found["plane"]["file"] == "p2.nv" and found["reference"]["file"] == "p0.nv"
    view = found["plane"]
    assert view["values"][view["row"]][view["col"]] > 600 and view["snr"] > 100
    assert spectra.peak("7-HN", 200, r2 + 1) is None and spectra.peak("9-HN", 200, r2) is None
    curve = [(100, -np.log(0.4) / 0.03), (200, r2)]
    assert spectra.peak("7-HN", 200, r2 + 0.02, curve) is not None  # re-picked peak: the curve still fits
    other_field = [(nu, y + 8) for nu, y in curve]
    assert spectra.peak("7-HN", 200, r2, other_field) is None


def test_cleanex_planes_are_matched_by_residue_and_mixing_time(tmp_path):
    rows = []
    for number, (tm, height) in enumerate(((0, 1000.0), (0.0251, 150.0), (0.1002, 350.0))):
        data = np.zeros((16, 32))
        data[8, 10] = height
        _nv(tmp_path / f"c{number}.nv", data)
        rows.append(f"MIXING c{number}.nv {tm}")
    _, x, y = read_nv(tmp_path / "c0.nv")
    (tmp_path / "peaks.xpk").write_text(
        "label dataset sw sf\nHN 15N\nplane.nv\n3500.000 2400.000\n700.0000 70.0000\n"
        " HN.L  HN.P  HN.W  15N.L  15N.P  15N.W\n"
        f"0  {{4.HN}}  {float(x.ppm(10)):.4f}  0.05  {{4.N}}  {float(y.ppm(8)):.4f}  0.05\n")
    (tmp_path / "list.in").write_text("\n".join(["BOXSIZE 0", "PEAKLIST peaks.xpk", *rows]))
    spectra = Spectra([tmp_path])
    found = spectra.peak("4-HN", 0.1002, 0.0, mixing=True)
    assert found["plane"]["file"] == "c2.nv" and found["reference"]["file"] == "c0.nv"
    assert found["delay"] == 0.1002 and found["intensity"] == 350.0
    assert spectra.peak("4-HN", 0.05, 0.0, mixing=True) is None
    assert spectra.peak("9-HN", 0.1002, 0.0, mixing=True) is None


def test_cleanex_bare_residue_labels_and_repeated_planes(tmp_path):
    """Peak labelled "4" only, set called 4-HN; mixing time 0.05 recorded twice, two references."""
    rows = []
    for number, (tm, height) in enumerate(((0, 1000.0), (0.05, 300.0), (0.05, 340.0), (0, 1020.0))):
        data = np.zeros((16, 32))
        data[8, 10] = height
        _nv(tmp_path / f"c{number}.nv", data)
        rows.append(f"MIXING c{number}.nv {tm}")
    _, x, y = read_nv(tmp_path / "c0.nv")
    (tmp_path / "peaks.xpk").write_text(
        "label dataset sw sf\nHN 15N\nplane.nv\n3500.000 2400.000\n700.0000 70.0000\n"
        " HN.L  HN.P  HN.W  15N.L  15N.P  15N.W\n"
        f"0  {{4}}  {float(x.ppm(10)):.4f}  0.05  {{4}}  {float(y.ppm(8)):.4f}  0.05\n")
    (tmp_path / "list.in").write_text("\n".join(["BOXSIZE 0", "PEAKLIST peaks.xpk", *rows]))
    spectra = Spectra([tmp_path])
    ratio = 340.0 / 1010.0  # I / I0 with I0 the mean of the two references
    assert spectra.peak("4-HN", 0.05, ratio, mixing=True)["plane"]["file"] == "c2.nv"
    assert spectra.peak("4-HN", 0.05, 300.0 / 1010.0, mixing=True)["plane"]["file"] == "c1.nv"
    assert spectra.peak("4-HN", 0.05, 0.3, mixing=True)["reference"]["file"] == "c0.nv"
    assert spectra.peak("14-HN", 0.05, ratio, mixing=True) is None

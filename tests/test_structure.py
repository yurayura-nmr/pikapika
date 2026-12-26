from dataclasses import replace
from pathlib import Path

import pytest

from pikapika.cli import main
from pikapika.fit.engine import fit
from pikapika.io.inputfile import read_input
from pikapika.structure import (
    Residue,
    build,
    p_against_flat,
    residue_number,
    residues,
    rex_of_fit,
    write_pdb,
)

EXAMPLE = Path(__file__).parent.parent / "examples" / "p62_CPMG_residue_by_residue.in"


@pytest.fixture(scope="module")
def fitted():
    doc = read_input(EXAMPLE)
    return doc, fit(doc, starts=10, seed=0)


def _pdb(numbers, chains="A"):
    rows, n = [], 0
    for chain in chains:
        for number in numbers:
            for atom, element in (("N", "N"), ("CA", "C")):
                n += 1
                rows.append(f"ATOM  {n:5d} {atom:<4s} GLY {chain}{number:4d}    {1.0:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00 20.00"
                            f"           {element}  ")
    return "\n".join(rows) + "\nTER\nEND\n"


def test_residue_numbers_come_from_the_start_of_the_name():
    assert [residue_number(n) for n in ("408-HN", "L67-HN", "67", "HN")] == [408, 67, 67, None]


def test_rex_of_the_fit_is_close_to_the_data_where_there_is_dispersion(fitted):
    doc, result = fitted
    name = "430-HN"  # a strong dispersion
    rex, field = rex_of_fit(doc, result, name)
    points = sorted((p for p in doc.sets[name] if p.columns[1] == field), key=lambda p: p.columns[0])
    assert rex == pytest.approx(points[0].y - points[-1].y, rel=0.15)
    assert rex > 3


def test_a_field_that_is_not_in_the_data_is_an_error(fitted):
    doc, result = fitted
    with pytest.raises(ValueError, match="no data in field ratio"):
        rex_of_fit(doc, result, "424-HN", field=7.0)


@pytest.fixture(scope="module")
def with_a_flat_residue():
    """The p62 data with the points of 424-HN replaced by a flat line with a little noise."""
    doc = read_input(EXAMPLE)
    noise = [0.03, -0.02, 0.01, -0.03, 0.02, -0.01, 0.0, 0.02]
    doc.sets["424-HN"] = [replace(p, y=10.0 + noise[i % len(noise)]) for i, p in enumerate(doc.sets["424-HN"])]
    return doc, fit(doc, starts=10, seed=0)


def test_flat_residues_get_no_value_and_curved_ones_do(with_a_flat_residue):
    doc, result = with_a_flat_residue
    entries = {e.name: e for e in residues(doc, result)}
    assert entries["430-HN"].value is not None and entries["430-HN"].p_value < 0.01
    assert entries["424-HN"].value is None and "no dispersion" in entries["424-HN"].note
    assert residues(doc, result, alpha=1.0)[doc_index(doc, "424-HN")].value is not None  # alpha = 1 keeps everything


def doc_index(doc, name):
    return list(doc.sets).index(name)


def test_p_value_is_small_for_curvature_and_large_for_noise(with_a_flat_residue):
    doc, result = with_a_flat_residue
    assert p_against_flat(doc, result, "430-HN") < 1e-10
    assert p_against_flat(doc, result, "424-HN") > 0.05


def test_pdb_gets_the_value_in_the_b_factor_column_of_every_atom_and_nothing_else_changes(fitted):
    doc, result = fitted
    entries = residues(doc, result, alpha=1.0)
    text, report = write_pdb(_pdb([424, 427, 500]), entries)
    wanted = {e.number: e.value for e in entries}
    for line in text.splitlines():
        if line.startswith("ATOM"):
            number = int(line[22:26])
            assert float(line[60:66]) == pytest.approx(wanted.get(number, 0.0), abs=0.006)
            assert line[66:].strip() in {"N", "C"}
    assert report["not_in_structure"] and 500 not in report["not_in_structure"]
    assert 500 in report["without_data"] and report["residues_in_structure"] == 3


def test_offset_and_chains(fitted):
    doc, result = fitted
    entries = residues(doc, result, alpha=1.0, offset=100)
    text, _ = write_pdb(_pdb([524], "AB"), entries, chains="B")
    values = {line[21]: float(line[60:66]) for line in text.splitlines() if line.startswith("ATOM")}
    assert values["A"] == 0.0 and values["B"] > 0


def test_a_value_that_does_not_fit_the_column_is_refused():
    with pytest.raises(ValueError, match="B-factor"):
        write_pdb(_pdb([424]), [Residue("424-HN", 424, 5e7, None)])


def test_another_quantity_and_an_unknown_one(fitted):
    doc, result = fitted
    kex = {e.name: e.value for e in residues(doc, result, "KEX", alpha=1.0)}
    params = result.sets["424-HN"].params
    assert kex["424-HN"] == pytest.approx(next(v for k, v in params.items() if k.split("_")[0] == "KEX"))
    with pytest.raises(ValueError, match="no parameter"):
        residues(doc, result, "NOPE")


def test_rex_is_only_for_cpmg(tmp_path):
    path = tmp_path / "t.in"
    path.write_text("FUNCTION LINEAR\nSET r1\nPAR A -10 10\nPAR B -1 1\nDATA 0 1.0 0.01\nDATA 5 1.2 0.01\nDATA 10 1.4 0.01\n")
    doc = read_input(path)
    result = fit(doc, starts=3)
    entries = residues(doc, result, "rex")
    assert entries[0].value is None and "CPMG" in entries[0].note


def test_build_makes_all_files(fitted):
    doc, result = fitted
    made = build(doc, result, _pdb([424]), "out")
    assert set(made) == {"pdb", "pml", "cxc", "csv", "report", "values"}
    assert "load out.pdb" in made["pml"] and "open out.pdb" in made["cxc"]
    assert made["csv"].splitlines()[0].startswith("set,residue,Rex")
    assert made["report"]["field_ratio"]


def test_command_line(tmp_path, capsys, fitted):
    pdb = tmp_path / "s.pdb"
    pdb.write_text(_pdb(list(range(402, 439))))
    main(["structure", str(EXAMPLE), str(pdb), "-o", str(tmp_path / "rex"), "--starts", "10"])
    out = capsys.readouterr().out
    assert "residues of the structure have a value" in out
    assert {p.suffix for p in tmp_path.glob("rex.*")} == {".pdb", ".pml", ".cxc", ".csv"}
    with pytest.raises(SystemExit, match="exists"):
        main(["structure", str(EXAMPLE), str(pdb), "-o", str(tmp_path / "rex")])
    with pytest.raises(SystemExit, match="structure: "):
        main(["structure", str(EXAMPLE), str(tmp_path / "missing.pdb"), "-o", str(tmp_path / "x")])


def test_agent_tool(tmp_path):
    from test_servers import _call

    pdb = tmp_path / "s.pdb"
    pdb.write_text(_pdb(list(range(402, 439))))
    arguments = {"input": str(EXAMPLE), "pdb": str(pdb), "output_prefix": str(tmp_path / "rex"), "starts": 5}
    failed, out = _call("map_structure", **arguments)
    assert not failed and len(out["written"]) == 4 and out["residues_with_value"] and out["quantity"] == "Rex (1/s)"
    failed, text = _call("map_structure", **arguments)
    assert failed and "exists" in text
    assert not _call("map_structure", overwrite=True, **arguments)[0]
    failed, text = _call("map_structure", **{**arguments, "output_prefix": str(tmp_path / "other"), "quantity": "nope"})
    assert failed and "no parameter" in text
    failed, text = _call("map_structure", **{**arguments, "output_prefix": str(pdb.with_suffix(""))})
    assert failed and "overwrite the structure" in text


def test_web_page_endpoint(tmp_path):
    import io
    import json
    import threading
    import time
    import urllib.error
    import urllib.request
    import zipfile

    from pikapika.server.ui import make_server

    server = make_server(0, token="secret")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, data=None):
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers={"X-Token": "secret"})) as reply:
            return reply.read()

    try:
        with pytest.raises(urllib.error.HTTPError) as error:
            call("/api/structure", _pdb([424]).encode())
        assert error.value.code == 400 and b"fit first" in error.value.read()
        call("/api/fit?name=p62.in&starts=5", EXAMPLE.read_bytes())
        while json.loads(call("/api/status"))["status"] == "running":
            time.sleep(0.05)
        body = call("/api/structure?quantity=rex&alpha=1&offset=0", _pdb(list(range(402, 439))).encode())
        archive = zipfile.ZipFile(io.BytesIO(body))
        assert sorted(n.rsplit(".", 1)[-1] for n in archive.namelist()) == ["csv", "cxc", "pdb", "pml", "txt"]
        assert any("Rex" in archive.read(n).decode() for n in archive.namelist() if n.endswith("readme.txt"))
        with pytest.raises(urllib.error.HTTPError) as error:
            call("/api/structure?quantity=nope", _pdb([424]).encode())
        assert error.value.code == 400 and b"no parameter" in error.value.read()
    finally:
        server.shutdown()
        server.server_close()


def test_a_name_with_several_residues_gets_no_value(fitted):
    doc, result = fitted
    old, new = "430-HN", "A430+I433-HN"
    doc2 = replace(doc, sets={(new if k == old else k): v for k, v in doc.sets.items()},
                   set_params={(new if k == old else k): v for k, v in doc.set_params.items()})
    result2 = result.model_copy(update={"sets": {(new if k == old else k): v for k, v in result.sets.items()}})
    entries = {e.name: e for e in residues(doc2, result2, alpha=1.0)}
    assert entries[new].value is None and "several residues" in entries[new].note
    _, report = write_pdb(_pdb([430, 433]), list(entries.values()))
    assert 430 not in report["residues_with_value"]  # (433 has data of its own in this input)


def test_minimum_and_maximum_of_the_scale(fitted):
    doc, result = fitted
    entries = {e.name: e for e in residues(doc, result, alpha=1.0, minimum=2.0)}
    assert entries["430-HN"].value > 2.0 and entries["424-HN"].value is None
    assert "below the minimum" in entries["424-HN"].note
    made = build(doc, result, _pdb([430]), "out", alpha=1.0, largest=2.5, smallest=1.0)
    assert "minimum=1, maximum=2.5" in made["pml"] and "range 1,2.5" in made["cxc"]
    assert made["report"]["smallest"] == 1.0 and made["report"]["largest"] == 2.5
    with pytest.raises(ValueError, match="must be above"):
        build(doc, result, _pdb([430]), "out", largest=1.0, smallest=3.0)


def test_command_line_and_agent_tool_take_the_scale(tmp_path):
    from test_servers import _call

    pdb = tmp_path / "s.pdb"
    pdb.write_text(_pdb(list(range(402, 439))))
    main(["structure", str(EXAMPLE), str(pdb), "-o", str(tmp_path / "a"), "--starts", "5", "--min", "2", "--max", "4"])
    assert "maximum=4" in (tmp_path / "a.pml").read_text() and "minimum=2" in (tmp_path / "a.pml").read_text()
    failed, out = _call("map_structure", input=str(EXAMPLE), pdb=str(pdb), output_prefix=str(tmp_path / "b"), starts=5,
                        min_value=2.0, max_value=4.0)
    assert not failed and out["largest"] == 4.0 and out["smallest"] == 2.0

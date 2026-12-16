import pytest
from test_report import _input

from pikapika import api
from pikapika.io.inputfile import parse_input


def test_describe_fit_and_detail():
    doc = parse_input(_input())
    info = api.describe(doc)
    assert info["supported"] and info["n_points"] == 10 and info["has_errors"]
    result = api.run_fit(doc, starts=3)
    out = api.summary(doc, result)
    assert out["dof"] == 6 and out["sets"][0]["name"] == "5-HN"
    detail = api.set_detail(doc, result, "5-HN")
    assert [s["label"] for s in detail["panels"][0]] == ["field x1", "field x1.4"]
    named = api.set_detail(doc, result, "5-HN", base_mhz=500)  # the input holds ratios only
    assert [s["label"] for s in named["panels"][0]] == ["500 MHz", "700 MHz"]


def test_warns_about_a_parameter_at_its_limit():
    raw = _input().replace(b"PAR R20_0 5 20 10 10", b"REST R20_0 12 20 10 15")  # truth is 10
    doc = parse_input(raw)
    notes = api.warnings(doc, api.run_fit(doc, starts=3))
    assert any(n.startswith("R20_0 = 12 sits at its limit") for n in notes), notes


def test_same_data_under_another_model():
    doc = parse_input(_input())  # Meiboom, shared KEX
    richards = api.convert(doc, "CPMG_RICHARDS")
    assert [p.label for p in richards.params if ":" not in p.label] == ["KEX", "PAPB"]  # the global ones
    assert set(richards.set_params["5-HN"]) == {"KEX", "DW", "PAPB", "R20_0", "R20_1"}
    assert doc.function == "CPMG_MEIBOOM" and richards.sets == doc.sets
    assert api.run_fit(richards, starts=3).n_free == 5
    flat = api.convert(richards, "CPMG_CONST")
    assert set(flat.set_params["5-HN"]) == {"R20_0", "R20_1"}
    assert set(api.convert(flat, "CPMG_MEIBOOM").set_params["5-HN"]) == {"KEX", "PDW", "R20_0", "R20_1"}


def test_excluding_a_data_set_drops_its_parameters():
    raw = _input()
    block = raw[raw.index(b"SET 5-HN"):]
    doc = parse_input(raw + block.replace(b"SET 5-HN", b"SET 6-HN"))
    less = api.exclude(doc, ["6-HN"])
    assert list(less.sets) == ["5-HN"] and len(less.params) == len(parse_input(raw).params)
    assert api.run_fit(less, starts=3).n_free == 4 and len(doc.sets) == 2
    with pytest.raises(ValueError, match="no data set named 9-HN"):
        api.exclude(doc, ["9-HN"])

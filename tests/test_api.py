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
    assert any(n.startswith("R20_0 = 12 sits at the edge of the range you set (12 to 20") for n in notes), notes
    assert not any("restraining" in n for n in notes) and any("Consider fixing" in n for n in notes), notes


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


CLEANEX = """FUNCTION CLEANEX
SET 4-HN
PAR K 0.1 50 10
FIXED R1A_0 7.3
FIXED R1B_0 0
DATA 0 76 0 0 0.03
DATA 0.0251 76 0 0.14 0.03
DATA 0.1002 76 0 0.35 0.03
SET 8-HN
PAR K 0.1 50 10
FIXED R1A_0 11
FIXED R1B_0 0
DATA 0 76 0 0 0.03
DATA 0.0251 76 0 0.16 0.03
DATA 0.1002 76 0 0.42 0.03
"""


def test_a_parameter_can_be_fixed_and_freed_again():
    from pikapika.io.inputfile import rewrite

    doc = parse_input(CLEANEX.encode())
    shown = api.sharing(doc)["sets"]
    assert shown["4-HN"] == {"K": "local", "R1A_0": "fixed=7.3", "R1B_0": "fixed=0"}
    fixed = api.share(doc, {"K": {"fixed=12.5": ["4-HN", "8-HN"]}, "R1A_0": {"fixed=7.3": ["8-HN"]}})
    assert api.sharing(fixed)["sets"]["8-HN"] == {"K": "fixed=12.5", "R1A_0": "fixed=7.3", "R1B_0": "fixed=0"}
    text = rewrite(doc, fixed).decode()
    assert "FIXED K 12.5" in text and "FIXED R1A_0 7.3" in text and "PAR\tK" not in text.replace(" ", "\t")
    assert api.sharing(parse_input(text.encode()))["sets"] == api.sharing(fixed)["sets"]
    freed = api.share(fixed, {"K": {"local": ["4-HN"]}, "R1B_0": {"local": ["4-HN"]}})
    assert api.sharing(freed)["sets"]["4-HN"] == {"K": "local", "R1A_0": "fixed=7.3", "R1B_0": "local"}
    k = freed.params[freed.set_params["4-HN"]["R1B_0"]]
    assert not k.fixed and (k.low, k.high) == (0.0, 100.0)  # the model's limits
    assert api.share(doc, {"K": {"fixed=0.5": ["4-HN"]}}) != doc
    with pytest.raises(ValueError, match="number to fix"):
        api.share(doc, {"K": {"fixed=abc": ["4-HN"]}})
    result = api.run_fit(api.share(doc, {"K": {"local": ["4-HN", "8-HN"]}}), starts=3)
    assert set(result.sets["4-HN"].params) == {"K", "R1A_0", "R1B_0"}


def test_fixing_a_shared_parameter_for_all_leaves_one_value_each():
    doc = parse_input(CLEANEX.encode())
    shared = api.share(doc, {"R1A_0": {"global": ["4-HN", "8-HN"]}})
    assert api.sharing(shared)["sets"]["4-HN"]["R1A_0"] == "global"
    again = api.share(shared, {"R1A_0": {"fixed=9": ["4-HN", "8-HN"]}})
    assert api.sharing(again)["sets"]["8-HN"]["R1A_0"] == "fixed=9"


def test_a_parameter_can_be_restrained_to_a_range():
    from pikapika.io.inputfile import rewrite

    doc = parse_input(CLEANEX.encode())
    assert api.sharing(doc)["ranges"]["4-HN"] == {"K": "0.1,50,free"}  # fixed parameters have no range
    assert api.sharing(doc)["bounds"]["K"] == [0.0, 2500.0]  # the model's own limits
    held = api.share(doc, {"K#range": {"1,30,rest": ["4-HN"]}})
    assert api.sharing(held)["ranges"]["4-HN"]["K"] == "1,30,rest"
    assert api.sharing(held)["ranges"]["8-HN"]["K"] == "0.1,50,free"
    assert held.params[held.set_params["4-HN"]["K"]].restrained
    text = rewrite(doc, held).decode()
    assert "REST K 1 30 0 10" in text or "REST K 1 30" in text
    assert api.sharing(parse_input(text.encode()))["ranges"] == api.sharing(held)["ranges"]
    back = api.share(held, {"K#range": {"0.1,50,free": ["4-HN"]}})
    assert api.sharing(back)["ranges"]["4-HN"]["K"] == "0.1,50,free"
    for bad in ("1,1,rest", "a,b,rest", "1,2,hard"):
        with pytest.raises(ValueError):
            api.share(doc, {"K#range": {bad: ["4-HN"]}})
    # a restrained fit stays inside the range, even where the data want more
    inside = api.run_fit(api.share(doc, {"K#range": {"1,3,rest": ["4-HN", "8-HN"]}}), starts=3)
    assert all(1 - 1e-6 <= s.params["K"] <= 3 + 1e-6 for s in inside.sets.values())
    # at the edge of its own range, the note names that range and does not suggest restraining
    notes = api.warnings(api.share(doc, {"K#range": {"1,3,rest": ["4-HN", "8-HN"]}}), inside)
    own = [n for n in notes if n.startswith("K = ") and "range you set (1 to 3" in n]
    assert own and "restraining" not in own[0] and "Consider fixing it" in own[0], notes


def test_a_global_parameter_keeps_its_line_when_its_range_changes():
    from pikapika.io.inputfile import rewrite

    text = CLEANEX.replace("FIXED R1A_0 7.3", "PAR R1A_0 R1A_0").replace("FIXED R1A_0 11", "PAR R1A_0 R1A_0")
    text = text.replace("SET 4-HN", "GPAR R1A_0 0.1 30 0 3\nSET 4-HN", 1)
    doc = parse_input(text.encode())
    assert api.sharing(doc)["sets"]["4-HN"]["R1A_0"] == "global"
    held = api.share(doc, {"R1A_0#range": {"2,20,rest": ["8-HN"]}})  # one member changes the shared parameter
    out = rewrite(doc, held).decode()
    assert "GREST R1A_0 2 20" in out and "GPAR R1A_0" not in out
    assert api.sharing(parse_input(out.encode()))["ranges"]["4-HN"]["R1A_0"] == "2,20,rest"

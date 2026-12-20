import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from test_report import _input

from pikapika.server import mcp
from pikapika.server.ui import make_server


def _call(name, **arguments):
    reply = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": name, "arguments": arguments}})["result"]
    text = reply["content"][0]["text"]
    return reply["isError"], text if reply["isError"] else json.loads(text)


def test_agent_tools(tmp_path):
    source, saved = tmp_path / "pika.in", tmp_path / "r.json"
    source.write_bytes(_input())
    listed = mcp.handle({"jsonrpc": "2.0", "id": 0, "method": "tools/list"})["result"]["tools"]
    assert {t["name"] for t in listed} == {"list_models", "inspect_input", "get_sharing", "fit", "get_set", "plot"}
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    failed, out = _call("get_sharing", input=str(source))
    assert not failed and out["columns"] and "5-HN" in out["sets"] and out["sets"]["5-HN"]["PDW"] == "local"
    failed, out = _call("fit", input=str(source), starts=3, result_path=str(saved))
    assert not failed and out["sets"][0]["name"] == "5-HN" and saved.exists()
    failed, out = _call("get_set", input=str(source), result_path=str(saved), set="5-HN")
    assert not failed and len(out["panels"][0]) == 2 and "curve_x" not in out["panels"][0][0]
    failed, text = _call("fit", input=str(source), result_path=str(saved))  # does not overwrite silently
    assert failed and "exists" in text
    failed, text = _call("fit", input=str(source), nonsense=1)
    assert failed and "nonsense" in text


def test_fit_can_change_the_model_and_the_sharing(tmp_path):
    source = tmp_path / "pika.in"
    source.write_bytes(_input())
    failed, free = _call("fit", input=str(source), starts=3)
    assert not failed and free["function"] == "CPMG_MEIBOOM"
    failed, out = _call("fit", input=str(source), starts=3, model="cpmg_richards")  # same data, another model
    assert not failed and out["function"] == "CPMG_RICHARDS"
    failed, out = _call("fit", input=str(source), starts=3, sharing={"PDW": {"fixed=200000": ["5-HN"]}})
    assert not failed and out["sets"][0]["params"]["PDW"] == pytest.approx(2e5) and out["dof"] == free["dof"] + 1
    failed, out = _call("fit", input=str(source), starts=3, sharing={"R20_0#range": {"8,12,rest": ["5-HN"]}})
    assert not failed and 8 <= out["sets"][0]["params"]["R20_0"] <= 12
    failed, text = _call("fit", input=str(source), sharing={"PDW": {"fixed=1": ["no-such-set"]}})
    assert failed and "no-such-set" in text
    failed, text = _call("fit", input=str(source), model="CPMG_NOPE")
    assert failed and "CPMG_NOPE" in text
    failed, text = _call("fit", input=str(source), sharing={"PDW": ["5-HN"]})  # wrong shape is refused, in words
    assert failed and "parameter, then choice" in text


def test_web_page_requires_token_and_fits(tmp_path):
    server = make_server(0, token="secret")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path, token="secret", data=None, host=None):
        headers = {"X-Token": token, **({"Host": host} if host else {})}
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers=headers)) as reply:
            return reply.read()

    try:
        assert "<title>pika²</title>".encode() in get("/", token="")
        for bad in ({"token": "wrong"}, {"host": "evil.example"}):
            with pytest.raises(urllib.error.HTTPError) as error:
                get("/api/status", **bad)
            assert error.value.code == 403
        info = json.loads(get("/api/inspect", data=_input()))
        assert info["function"] == "CPMG_MEIBOOM" and info["shared_parameters"] == []
        get("/api/fit?name=x.in&starts=3", data=_input())
        for _ in range(200):
            status = json.loads(get("/api/status"))
            if status["status"] != "running":
                break
            time.sleep(0.05)
        assert status["status"] == "done", status
        assert json.loads(get("/api/result"))["sets"][0]["name"] == "5-HN"
        assert json.loads(get("/api/set?name=5-HN"))["x_label"] == "CPMG frequency (Hz)"
        assert get("/api/download?kind=csv").startswith(b"set,chi2")
    finally:
        server.shutdown()
        server.server_close()


def test_no_png_page_is_overwritten_silently(tmp_path):
    pytest.importorskip("matplotlib")
    source, saved = tmp_path / "pika.in", tmp_path / "r.json"
    raw = _input()
    block = raw[raw.index(b"SET 5-HN"):]
    source.write_bytes(raw + b"".join(block.replace(b"5-HN", f"{n}-HN".encode()) for n in range(6, 12)))  # 2 pages
    keep = tmp_path / "two_2.png"
    keep.write_bytes(b"mine")
    wanted = str(tmp_path / "two.png")
    failed, text = _call("fit", input=str(source), starts=2, result_path=str(saved), plots_path=wanted)
    assert failed and "two_2.png" in text
    assert keep.read_bytes() == b"mine" and not saved.exists() and not (tmp_path / "two.png").exists()
    assert not _call("fit", input=str(source), starts=2, result_path=str(saved))[0]
    failed, text = _call("plot", input=str(source), result_path=str(saved), output=wanted)
    assert failed and keep.read_bytes() == b"mine" and not (tmp_path / "two.png").exists()
    assert not _call("plot", input=str(source), result_path=str(saved), output=wanted, max_pages=1)[0]
    failed, out = _call("plot", input=str(source), result_path=str(saved), output=wanted, overwrite=True)
    assert not failed and len(out["written"]) == 2 and keep.read_bytes() != b"mine"

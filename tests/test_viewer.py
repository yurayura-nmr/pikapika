import hashlib
import io
import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from test_structure import EXAMPLE, _pdb

from pikapika import viewer
from pikapika.cli import main
from pikapika.server.ui import make_server

FAKE = b"/* not NGL, a stand-in for the test */ window.NGL = {};"


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PIKAPIKA_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("PIKAPIKA_NGL", raising=False)
    return tmp_path / "cache"


def test_nothing_is_installed_by_default(cache):
    assert viewer.read() is None and not viewer.available()
    assert viewer.path().parent == cache


def test_a_file_with_the_wrong_hash_is_refused(cache):
    cache.mkdir()
    viewer.path().write_bytes(FAKE)
    with pytest.raises(ValueError, match="SHA-256"):
        viewer.read()
    assert not viewer.available()


def test_install_checks_the_hash_before_keeping_anything(cache, monkeypatch):
    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Reply(FAKE))
    with pytest.raises(ValueError, match="SHA-256"):
        viewer.install()
    assert not viewer.path().exists()
    monkeypatch.setattr(viewer, "SHA256", hashlib.sha256(FAKE).hexdigest())
    assert viewer.install() == viewer.path() and viewer.read() == FAKE and viewer.available()
    assert [p.name for p in cache.iterdir()] == [viewer.path().name]  # no temporary file left


def test_install_without_internet_says_where_to_put_the_file(cache, monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(ValueError, match="Without internet"):
        viewer.install()


def test_viewer_command(cache, capsys):
    main(["viewer"])
    assert "not installed" in capsys.readouterr().out


def test_page_endpoints(cache, monkeypatch):
    server = make_server(0, token="secret")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, data=None):
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers={"X-Token": "secret"})) as reply:
            return reply.read()

    try:
        assert json.loads(call("/api/viewer/status"))["installed"] is False
        with pytest.raises(urllib.error.HTTPError) as error:
            call("/api/viewer.js")
        assert error.value.code == 404
        monkeypatch.setattr(viewer, "SHA256", hashlib.sha256(FAKE).hexdigest())
        cache.mkdir()
        viewer.path().write_bytes(FAKE)
        assert json.loads(call("/api/viewer/status"))["installed"] is True and call("/api/viewer.js") == FAKE
        with pytest.raises(urllib.error.HTTPError) as error:
            call("/api/structure/view", _pdb([424]).encode())
        assert error.value.code == 400 and b"fit first" in error.value.read()
        call("/api/fit?name=p62.in&starts=5", EXAMPLE.read_bytes())
        while json.loads(call("/api/status"))["status"] == "running":
            time.sleep(0.05)
        view = json.loads(call("/api/structure/view?alpha=1", _pdb(list(range(402, 439))).encode()))
        assert view["label"] == "Rex (1/s)" and view["residues"] and view["max"] > view["min"] == 0
        assert {"number", "set", "value"} <= set(view["residues"][0]) and view["pdb"].startswith("ATOM")
    finally:
        server.shutdown()
        server.server_close()

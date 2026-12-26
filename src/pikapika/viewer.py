"""The optional 3D viewer of the web page: NGL (MIT licence), fetched once on request, not part of pikapika.

pikapika does not ship the viewer and needs nothing from it. When you ask for a 3D view, the page offers to download one
file, NGL 2.5.0 (about 1.3 MB) from the jsDelivr CDN, checks it against the SHA-256 pinned below, and keeps it in the
cache folder of the user. After that it works offline. A file that does not match is refused and not kept.

To use a copy you got elsewhere (no internet on the computer), put it at the path shown by `pikapika viewer` or name it
in the environment variable PIKAPIKA_NGL; it must be the same file (the hash is checked every time it is served).
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

VERSION = "2.5.0"
URL = f"https://cdn.jsdelivr.net/npm/ngl@{VERSION}/dist/ngl.js"
SHA256 = "ceab08a04b246cd4ba799749fce0a822c370e34b7366a3c090530ea5e8d48507"
LICENCE = "MIT, https://github.com/nglviewer/ngl"


def cache_folder() -> Path:
    if os.environ.get("PIKAPIKA_CACHE"):
        return Path(os.environ["PIKAPIKA_CACHE"])
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "pikapika"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "pikapika"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pikapika"


def path() -> Path:
    return Path(os.environ["PIKAPIKA_NGL"]) if os.environ.get("PIKAPIKA_NGL") else cache_folder() / f"ngl-{VERSION}.js"


def _check(data: bytes, where: str) -> bytes:
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"{where} is not NGL {VERSION} (its SHA-256 does not match the one pikapika expects): not used")
    return data


def read() -> bytes | None:
    """The viewer, checked against the pinned hash; None if it is not there. A file that does not match is an error."""
    target = path()
    return _check(target.read_bytes(), str(target)) if target.is_file() else None


def available() -> bool:
    try:
        return read() is not None
    except (OSError, ValueError):
        return False


def install(timeout: float = 60.0) -> Path:
    """Download the viewer, check it and keep it. Needs internet once."""
    target = path()
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "pikapika"}), timeout=timeout) as reply:
            data = _check(reply.read(), URL)
    except OSError as exc:
        raise ValueError(f"cannot download the viewer from {URL}: {exc}. Without internet, put NGL {VERSION} at {target}") from None
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        handle.write(data)
    Path(handle.name).replace(target)
    return target

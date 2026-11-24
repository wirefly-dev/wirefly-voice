"""The repository installs as a BlueNode pack (Manage palette › Install from git), with its dependencies."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bluenode.registry import default_registry
from bluenode.server import create_app

REPO = Path(__file__).resolve().parent.parent
TYPES = {"voice-microphone", "voice-speech-to-text", "voice-text-to-speech", "voice-activity"}

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(os.environ.get("BLUENODE_OFFLINE") == "1", reason="needs PyPI"),
]


@pytest.fixture
def as_on_a_server(monkeypatch):
    """A BlueNode server does not have this repository on its path (pytest puts it there for the tests)."""
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p or ".").resolve() != REPO])
    for name in [m for m in sys.modules if m.split(".")[0] in ("bluenode_voice", "voice_nodes")]:
        monkeypatch.delitem(sys.modules, name)


def test_installs_as_a_pack(tmp_path, as_on_a_server) -> None:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    project = tmp_path / "project"
    project.mkdir()
    before = list(sys.path)
    try:
        with TestClient(create_app(project, registry=default_registry())) as client:
            r = client.post("/api/palette/install/git/preview", json={"url": str(REPO)})
            assert r.status_code == 200, r.text
            p = r.json()
            assert p["commit"] == head
            assert p["ok"], [(f["file"], f["problems"]) for f in p["files"] if not f["ok"]]
            assert p["requirements"] == ["faster-whisper>=1.1", "numpy>=2", "sounddevice>=0.5"]
            assert p["package"] == "bluenode_voice"
            assert sorted(f["file"] for f in p["files"]) == ["voice_nodes.py"]
            assert client.post("/api/palette/install/git", json={"token": p["token"]}).status_code == 200
            types = {t["type"]: t for t in client.get("/api/node-types").json()}
            assert TYPES <= set(types)
            assert {types[t]["category"] for t in TYPES} == {"voice"}
            assert all(types[t]["source"] == "pack" for t in TYPES)
    finally:
        sys.path[:] = before


def test_node_file_imports_without_desktop_extra(as_on_a_server, monkeypatch) -> None:
    """On a server (Docker) there is no pywebview nor dbus-fast, and the pack's dependencies may be missing."""
    for name in ("webview", "dbus_fast", "numpy", "sounddevice", "faster_whisper"):
        monkeypatch.setitem(sys.modules, name, None)
    sys.path.append(str(REPO))
    import voice_nodes

    assert {c.type for c in voice_nodes.NODES} == TYPES

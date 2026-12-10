"""The test flows (examples/tests) pass in a real Wirefly, with the real microphone, speaker, espeak-ng and Whisper.

Each check is a small flow: an inject, the node(s) under test, a Function comparing the result with what is
expected (status "as expected" when it matches) and a Light on the Tests page; the Summary tab counts them.
Open them yourself: install the pack in a project, copy examples/tests into it, open the Tests page.

Needs a microphone and a speaker (the test says "Bonjour tout le monde" aloud), espeak-ng on Linux, and
Whisper tiny and base (75 and 145 MB, downloaded the first time). Skipped with WIREFLY_NO_AUDIO=1 or when they are missing.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import sys
from pathlib import Path

import pytest
import uvicorn
from wirefly.registry import default_registry
from wirefly.server import create_app

from voice_nodes import NODES

PROJECT = Path(__file__).resolve().parent.parent / "examples" / "tests"
TIMEOUT = 180.0  # seconds: the first run downloads Whisper tiny


def _missing() -> str | None:
    if os.environ.get("WIREFLY_NO_AUDIO") == "1":
        return "WIREFLY_NO_AUDIO=1"
    if sys.platform.startswith("linux") and not (shutil.which("espeak-ng") or shutil.which("espeak")):
        return "needs espeak-ng"
    try:
        import sounddevice as sd

        sd.query_devices(kind="input")
        sd.query_devices(kind="output")
    except Exception as exc:  # noqa: BLE001 — no PortAudio, or no device, whatever the error
        return f"needs a microphone and a speaker ({exc})"
    return None


pytestmark = [
    pytest.mark.audio,
    pytest.mark.skipif(_missing() is not None, reason=str(_missing())),
]


async def test_every_check_of_the_test_flows_passes(tmp_path: Path) -> None:
    project = tmp_path / "tests"
    shutil.copytree(PROJECT, project)  # the app saves the project: keep the repository's copy as it is
    registry = default_registry()
    registry.register_all(NODES, source="pack")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)

    app = create_app(project, registry=registry)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            assert not serving.done(), serving.exception()
            await asyncio.sleep(0.05)
        rt = app.state.runtime
        checks = sorted(n.id for n in rt.nodes.values() if n.type == "function" and n.id.endswith("-check"))
        assert len(checks) >= 20, checks

        def done(c: str) -> bool:
            return (rt.statuses.get(c) or {}).get("color") in ("green", "red")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + TIMEOUT
        while loop.time() < deadline and not all(done(c) for c in checks):
            await asyncio.sleep(0.2)
        failed = {c: rt.statuses.get(c) for c in checks if (rt.statuses.get(c) or {}).get("text") != "as expected"}
        assert not failed, "checks not as expected:\n" + "\n".join(f"  {c}: {s}" for c, s in failed.items())
        await asyncio.sleep(0.3)  # the Summary tab counted every check through the link channel
        assert (rt.statuses.get("summary-count") or {}).get("color") == "green", rt.statuses.get("summary-count")
    finally:
        server.should_exit = True
        await serving

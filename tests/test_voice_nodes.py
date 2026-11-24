from __future__ import annotations

import io
import json
import sys
import types
import wave
from array import array
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

import voice_nodes
from bluenode.testing import NodeHarness
from bluenode_voice import audio
from voice_nodes import NODES, Microphone, SpeechToText, TextToSpeech, VoiceActivity

CLASSES = [Microphone, SpeechToText, TextToSpeech, VoiceActivity]
RATE = 16000


def wav_bytes(samples: list[int], rate: int = RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(array("h", samples).tobytes())
    return out.getvalue()


def ms(n: int) -> int:
    return RATE * n // 1000


needs_numpy = pytest.mark.skipif(
    __import__("importlib.util").util.find_spec("numpy") is None, reason="needs the voice extra"
)


def mock_http(monkeypatch: pytest.MonkeyPatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    real = httpx.AsyncClient
    monkeypatch.setattr(voice_nodes.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(record), **kw))
    return seen


# ------------------------------------------------------------------------- metadata


@pytest.mark.parametrize("cls", CLASSES, ids=lambda cls: cls.type)
def test_voice_node_metadata_and_schema(cls: type) -> None:
    assert cls.category == "voice"
    assert cls.type.startswith("voice-")
    assert cls.Config().name == ""
    properties = cls.Config.model_json_schema()["properties"]
    assert all(prop.get("title") and "default" in prop for prop in properties.values())
    assert cls in NODES


def test_api_keys_are_secrets() -> None:
    for cls in (SpeechToText, TextToSpeech):
        assert cls.Config.model_json_schema()["properties"]["api_key"]["format"] == "password"


@pytest.mark.parametrize(("field", "value"), [("duration", 0), ("duration", 3601), ("duration", "soon"), ("sample_rate", 8000)])
def test_microphone_config_bounds(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Microphone.Config.model_validate({field: value})


@pytest.mark.parametrize("threshold_db", [-101, 1, "loud"])
def test_voice_activity_invalid_thresholds(threshold_db: object) -> None:
    with pytest.raises(ValidationError):
        VoiceActivity.Config.model_validate({"threshold_db": threshold_db})


def test_import_error_names_its_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reached only with the pack loaded (its dependencies installed): the real cause, not a Retry that is not shown."""
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # import fails
    with pytest.raises(RuntimeError) as err:
        audio.voice_import("faster_whisper")
    message = str(err.value)
    assert message.startswith("faster_whisper cannot be imported: import of faster_whisper halted")
    assert message.endswith("(reinstall the voice pack from Manage palette)")
    assert "Retry" not in message


# ------------------------------------------------------------------- voice activity


@needs_numpy
async def test_voice_activity_speech_segment() -> None:
    samples = [0] * ms(30) + [20000] * ms(300) + [0] * ms(30)
    h = NodeHarness(VoiceActivity, {"min_speech_ms": 100})
    await h.start()
    await h.input({"payload": wav_bytes(samples)})
    [(output, msg)] = h.sent
    assert (output, msg["voice"], msg["mime"]) == (0, "speech", "audio/wav")
    assert (msg["start_ms"], msg["segment_ms"]) == (30, 300)
    pcm, rate = audio.pcm_from_wav(msg["payload"])
    assert (rate, len(pcm), int(pcm[0])) == (RATE, ms(300), 20000)
    await h.stop()


@needs_numpy
async def test_voice_activity_short_pause_keeps_one_segment() -> None:
    word = [20000] * ms(300)
    samples = word + [0] * ms(120) + word  # a pause between two words
    h = NodeHarness(VoiceActivity, {"min_silence_ms": 300})
    await h.start()
    await h.input({"payload": wav_bytes(samples)})
    assert [msg["segment_ms"] for _, msg in h.sent] == [720]
    await h.stop()


@needs_numpy
async def test_voice_activity_long_pause_splits_and_drops_clicks() -> None:
    samples = [20000] * ms(300) + [0] * ms(600) + [20000] * ms(30) + [0] * ms(600) + [20000] * ms(300)
    h = NodeHarness(VoiceActivity, {"min_silence_ms": 300, "min_speech_ms": 200, "emit_segment": False})
    payload = wav_bytes(samples)
    await h.start()
    await h.input({"payload": payload})
    assert [(msg["start_ms"], msg["segment_ms"]) for _, msg in h.sent] == [(0, 300), (1530, 300)]
    assert all(msg["payload"] == payload and "mime" not in msg for _, msg in h.sent)
    await h.stop()


@needs_numpy
async def test_voice_activity_silence() -> None:
    h = NodeHarness(VoiceActivity, {"threshold_db": -20})
    await h.start()
    await h.input({"payload": wav_bytes([0] * 1600)})
    assert h.sent == [(1, {"payload": wav_bytes([0] * 1600), "voice": "silence"})]
    await h.stop()


@needs_numpy
def test_pcm_rejects_stereo() -> None:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(b"\0" * 8)
    with pytest.raises(ValueError, match="mono"):
        audio.pcm_from_wav(out.getvalue())


# ------------------------------------------------------------------------ microphone


@needs_numpy
@pytest.mark.parametrize(("device", "expected"), [("", None), ("3", 3), (" USB ", "USB")])
async def test_microphone_device(monkeypatch: pytest.MonkeyPatch, device: str, expected: object) -> None:
    import numpy as np

    calls: list[dict] = []
    fake = types.ModuleType("sounddevice")
    fake.rec = lambda frames, **kw: calls.append({"frames": frames, **kw}) or np.zeros((frames, 1), np.int16)
    fake.wait = lambda: None
    fake.stop = lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    h = NodeHarness(Microphone, {"duration": 0.5, "device": device})
    await h.start()
    await h.input({"payload": True})
    assert calls[0]["device"] == expected and calls[0]["frames"] == ms(500)
    [(_, msg)] = h.sent
    assert msg["mime"] == "audio/wav" and len(audio.pcm_from_wav(msg["payload"])[0]) == ms(500)
    await h.stop()


# -------------------------------------------------------------------- speech to text


@needs_numpy
async def test_speech_to_text_loads_the_local_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []

    class Model:
        def __init__(self, name: str, **_: object) -> None:
            loaded.append(name)

        def transcribe(self, audio, language: str | None = None):
            assert str(audio.dtype) == "float32" and len(audio) == 160
            return [types.SimpleNamespace(text=" Bonjour"), types.SimpleNamespace(text=" toi")], types.SimpleNamespace(language="fr")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    h = NodeHarness(SpeechToText, {"model": "tiny"})
    await h.start()
    await h.input({"payload": wav_bytes([0] * 160)})
    await h.input({"payload": wav_bytes([0] * 160)})
    assert loaded == ["tiny"]
    assert h.sent[0][1] | {"payload": None} == {"payload": None, "text": "Bonjour toi", "language": "fr", "mime": "text/plain"}
    await h.stop()


async def test_speech_to_text_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, json={"text": " Salut "}))
    h = NodeHarness(SpeechToText, {"provider": "remote", "api_key": "k", "model": "whisper-1", "language": "fr"})
    await h.start()
    await h.input({"payload": wav_bytes([0] * 160)})
    assert str(seen[0].url) == "https://api.openai.com/v1/audio/transcriptions"
    assert seen[0].headers["authorization"] == "Bearer k"
    assert (h.sent[0][1]["text"], h.sent[0][1]["language"]) == ("Salut", "fr")
    await h.stop()


async def test_speech_to_text_requires_remote_key() -> None:
    h = NodeHarness(SpeechToText, {"provider": "remote"})
    await h.start()
    with pytest.raises(ValueError, match="API key is required"):
        await h.input({"payload": wav_bytes([0] * 160)})
    await h.stop()


@needs_numpy
def test_whisper_audio_resamples_to_16k() -> None:
    samples = audio.whisper_audio(wav_bytes([16384] * 48000, rate=48000))
    assert str(samples.dtype) == "float32" and len(samples) == 16000 and abs(float(samples[-1]) - 0.5) < 1e-6


# -------------------------------------------------------------------- text to speech


@pytest.mark.parametrize(
    ("platform", "voice_", "language", "rate", "expected"),
    [
        ("linux", "", "", 175, ["/usr/bin/espeak-ng", "-w", "o.wav", "-s", "175", "--stdin"]),
        ("linux", "", "fr", 150, ["/usr/bin/espeak-ng", "-w", "o.wav", "-s", "150", "--stdin", "-v", "fr"]),
        ("darwin", "Thomas", "", 200, ["say", "-o", "o.wav", "--file-format=WAVE", "--data-format=LEI16@22050", "-r", "200", "-f", "-", "-v", "Thomas"]),
    ],
)
def test_local_tts_command(monkeypatch: pytest.MonkeyPatch, platform, voice_, language, rate, expected) -> None:
    monkeypatch.setattr(audio.sys, "platform", platform)
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert audio.local_tts_command(voice_, language, rate, "o.wav") == (expected, {})


def test_local_tts_command_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio.sys, "platform", "win32")
    cmd, env = audio.local_tts_command("Hortense", "", 500, "o.wav")
    assert cmd[0] == "powershell" and "$env:BN_OUT" in cmd[-1]
    assert env == {"BN_VOICE": "Hortense", "BN_RATE": "10", "BN_OUT": "o.wav"}


def test_local_tts_without_espeak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    with pytest.raises(audio.DesktopError, match="espeak-ng"):
        audio.local_tts_command("", "", 175, "o.wav")


async def test_text_to_speech_local(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bytes] = []

    async def fake_run(*cmd: str, stdin: bytes, **_: object):
        seen.append(stdin)
        Path(cmd[cmd.index("-w") + 1]).write_bytes(wav_bytes([1, 2, 3]))
        return 0, b"", b""

    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(voice_nodes, "run", fake_run)
    h = NodeHarness(TextToSpeech, {"mode": "bytes"})
    await h.start()
    await h.input({"payload": "-- Bonjour"})
    assert seen == ["-- Bonjour".encode()]
    assert h.sent == [(0, {"payload": wav_bytes([1, 2, 3]), "mime": "audio/wav"})]
    await h.stop()


async def test_text_to_speech_local_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_run(*cmd: str, **_: object):
        return 1, b"", b"no such voice"

    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(voice_nodes, "run", fake_run)
    h = NodeHarness(TextToSpeech, {"mode": "bytes", "voice": "xx"})
    await h.start()
    with pytest.raises(audio.DesktopError, match="no such voice"):
        await h.input({"payload": "Bonjour"})
    await h.stop()


async def test_text_to_speech_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, content=wav_bytes([5])))
    h = NodeHarness(TextToSpeech, {"provider": "remote", "api_key": "k", "mode": "bytes"})
    await h.start()
    await h.input({"payload": "Hello", "topic": "t"})
    body = json.loads(seen[0].content)
    assert body == {"model": "tts-1", "voice": "alloy", "input": "Hello", "response_format": "wav"}
    assert h.sent == [(0, {"payload": wav_bytes([5]), "mime": "audio/wav", "topic": "t"})]
    await h.stop()


async def test_text_to_speech_requires_remote_key() -> None:
    h = NodeHarness(TextToSpeech, {"provider": "remote"})
    await h.start()
    with pytest.raises(ValueError, match="API key is required"):
        await h.input({"payload": "Hello"})
    await h.stop()


@pytest.mark.parametrize("payload", [None, "", "   "])
async def test_text_to_speech_empty(payload: object) -> None:
    h = NodeHarness(TextToSpeech, {})
    await h.start()
    with pytest.raises(ValueError, match="empty"):
        await h.input({"payload": payload})
    await h.stop()

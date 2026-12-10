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
from wirefly.testing import NodeHarness

import voice_nodes
from voice_nodes import (
    NODES,
    Microphone,
    SpeechToText,
    TextToSpeech,
    VoiceActivity,
    WakeWord,
)
from wirefly_voice import audio

CLASSES = [Microphone, SpeechToText, TextToSpeech, VoiceActivity, WakeWord]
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
    __import__("importlib.util").util.find_spec("numpy") is None,
    reason="needs the voice extra",
)


def mock_http(monkeypatch: pytest.MonkeyPatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        voice_nodes.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(record), **kw),
    )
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


@pytest.mark.parametrize(
    ("field", "value"),
    [("duration", 0), ("duration", 3601), ("duration", "soon"), ("sample_rate", 8000)],
)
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
    h = NodeHarness(
        VoiceActivity,
        {"min_silence_ms": 300, "min_speech_ms": 200, "emit_segment": False},
    )
    payload = wav_bytes(samples)
    await h.start()
    await h.input({"payload": payload})
    assert [(msg["start_ms"], msg["segment_ms"]) for _, msg in h.sent] == [
        (0, 300),
        (1530, 300),
    ]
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


class FakeSoundDevice(types.ModuleType):
    """sounddevice with streams only: rec(), play(), wait() and stop() share one stream, the nodes must not use them."""

    def __init__(self, level: int = 7) -> None:
        super().__init__("sounddevice")
        self.level = level
        self.inputs: list[dict] = []
        self.outputs: list[dict] = []
        self.on_read = lambda stream: None  # called before each read, from the recording thread
        self.on_write = lambda stream: None  # called before each write, from the playing thread
        self.on_open = lambda stream: None  # called by start(), from the opening thread (block it: a stuck server)
        self.available = 1 << 20  # frames a stream can take or give at once (0: a stalled device)
        test = self

        class InputStream:
            def __init__(self, **kw: object) -> None:
                self.kw, self.read_frames, self.closed = kw, 0, False
                test.inputs.append({"stream": self, **kw})

            def start(self) -> None:
                test.on_open(self)

            @property
            def read_available(self) -> int:
                return test.available

            def read(self, frames: int):
                import numpy as np

                test.on_read(self)
                self.read_frames += frames
                return np.full((frames, 1), test.level, np.int16), False

            def close(self) -> None:
                self.closed = True

        class OutputStream:
            def __init__(self, **kw: object) -> None:
                self.kw, self.written, self.stopped, self.closed = kw, [], False, False
                test.outputs.append({"stream": self, **kw})

            def start(self) -> None:
                test.on_open(self)

            @property
            def write_available(self) -> int:
                return test.available

            def write(self, samples) -> None:
                assert samples.ndim == 2 and samples.shape[1] == 1
                test.on_write(self)
                self.written.append(len(samples))

            def stop(self) -> None:
                self.stopped = True

            def close(self) -> None:
                self.closed = True

        self.InputStream, self.OutputStream = InputStream, OutputStream


@pytest.fixture
def sd(monkeypatch: pytest.MonkeyPatch) -> FakeSoundDevice:
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake


@needs_numpy
@pytest.mark.parametrize(("device", "expected"), [("", None), ("3", 3), (" USB ", "USB")])
async def test_microphone_device(sd: FakeSoundDevice, device: str, expected: object) -> None:
    h = NodeHarness(Microphone, {"duration": 0.5, "device": device})
    await h.start()
    await h.input({"payload": True, "topic": "t"})
    [rec] = sd.inputs
    assert rec["device"] == expected and rec["samplerate"] == RATE and rec["channels"] == 1 and rec["dtype"] == "int16"
    assert rec["stream"].read_frames == ms(500) and rec["stream"].closed
    [(port, msg)] = h.sent
    pcm, rate = audio.pcm_from_wav(msg["payload"])
    assert port == 0 and rate == RATE and len(pcm) == ms(500) and set(pcm.tolist()) == {7}
    assert {k: msg[k] for k in ("mime", "duration", "sample_rate", "topic")} == {
        "mime": "audio/wav",
        "duration": 0.5,
        "sample_rate": RATE,
        "topic": "t",
    }
    await h.stop()


@needs_numpy
async def test_microphone_48k(sd: FakeSoundDevice) -> None:
    h = NodeHarness(Microphone, {"duration": 0.25, "sample_rate": 48000})
    await h.start()
    await h.input({})
    pcm, rate = audio.pcm_from_wav(h.sent[0][1]["payload"])
    assert rate == 48000 and len(pcm) == 12000 and sd.inputs[0]["samplerate"] == 48000
    await h.stop()


@needs_numpy
async def test_two_microphones_record_at_once_on_streams_of_their_own(
    sd: FakeSoundDevice,
) -> None:
    """sounddevice's rec() would stop the first recording when the second starts (zeros, no error)."""
    import asyncio

    nodes = [NodeHarness(Microphone, {"duration": 1}) for _ in range(2)]
    for h in nodes:
        await h.start()
    await asyncio.gather(*(h.input({}) for h in nodes))
    assert len(sd.inputs) == 2 and sd.inputs[0]["stream"] is not sd.inputs[1]["stream"]
    for h in nodes:
        pcm, _ = audio.pcm_from_wav(h.sent[0][1]["payload"])
        assert len(pcm) == RATE and set(pcm.tolist()) == {7}
        await h.stop()


@needs_numpy
async def test_microphone_stop_cuts_the_recording_and_sends_nothing(
    sd: FakeSoundDevice,
) -> None:
    import asyncio

    h = NodeHarness(Microphone, {"duration": 60})
    await h.start()
    reading = asyncio.Event()
    loop = asyncio.get_running_loop()
    sd.on_read = lambda stream: loop.call_soon_threadsafe(reading.set)
    task = asyncio.create_task(h.input({}))
    await reading.wait()
    await h.stop()
    await asyncio.wait_for(task, 2)  # within one chunk (0.1 s), not 60 s
    assert h.sent == [] and sd.inputs[0]["stream"].closed
    assert sd.inputs[0]["stream"].read_frames < 60 * RATE


@needs_numpy
async def test_microphone_without_portaudio(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> object:
        raise RuntimeError("sounddevice cannot load: PortAudio library not found (install PortAudio)")

    monkeypatch.setattr(
        audio,
        "voice_import",
        lambda name: broken(name) if name == "sounddevice" else __import__(name),
    )
    h = NodeHarness(Microphone, {"duration": 0.1})
    await h.start()
    with pytest.raises(RuntimeError, match="install PortAudio"):
        await h.input({})
    assert h.sent == []
    await h.stop()


# -------------------------------------------------------------------- speech to text


@needs_numpy
async def test_speech_to_text_loads_the_local_model_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    class Model:
        def __init__(self, name: str, **_: object) -> None:
            loaded.append(name)

        def transcribe(self, audio, language: str | None = None):
            assert str(audio.dtype) == "float32" and len(audio) == 160
            return [
                types.SimpleNamespace(text=" Bonjour"),
                types.SimpleNamespace(text=" toi"),
            ], types.SimpleNamespace(language="fr")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    h = NodeHarness(SpeechToText, {"model": "tiny"})
    await h.start()
    await h.input({"payload": wav_bytes([0] * 160)})
    await h.input({"payload": wav_bytes([0] * 160)})
    assert loaded == ["tiny"]
    assert h.sent[0][1] | {"payload": None} == {
        "payload": None,
        "text": "Bonjour toi",
        "language": "fr",
        "mime": "text/plain",
    }
    await h.stop()


def test_nodes_share_a_whisper_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """One copy per model in the process, freed when the last node using it stops or changes model."""
    loaded: list[str] = []

    class Model:
        def __init__(self, name: str, device: str, compute_type: str) -> None:
            loaded.append(f"{name}@{device}")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    models = audio.WhisperModels()
    a, b = object(), object()
    first = models.get(a, "base", "cpu")
    assert models.get(b, "base", "cpu") is first and models.get(a, "base", "cpu") is first
    assert loaded == ["base@cpu"]
    models.release(a)
    assert models.get(b, "base", "cpu") is first  # b still uses it
    models.get(b, "small", "cpu")  # b changes model: base has no user left
    models.release(b)
    assert models.get(a, "base", "cpu") is not first
    assert loaded == ["base@cpu", "small@cpu", "base@cpu"]


async def test_speech_to_text_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, json={"text": " Salut "}))
    h = NodeHarness(
        SpeechToText,
        {"provider": "remote", "api_key": "k", "model": "whisper-1", "language": "fr"},
    )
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
        (
            "linux",
            "",
            "",
            175,
            ["/usr/bin/espeak-ng", "-w", "o.wav", "-s", "175", "--stdin"],
        ),
        (
            "linux",
            "",
            "fr",
            150,
            ["/usr/bin/espeak-ng", "-w", "o.wav", "-s", "150", "--stdin", "-v", "fr"],
        ),
        (
            "darwin",
            "Thomas",
            "",
            200,
            [
                "say",
                "-o",
                "o.wav",
                "--file-format=WAVE",
                "--data-format=LEI16@22050",
                "-r",
                "200",
                "-f",
                "-",
                "-v",
                "Thomas",
            ],
        ),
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


async def test_text_to_speech_system(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bytes] = []

    async def fake_run(*cmd: str, stdin: bytes, **_: object):
        seen.append(stdin)
        Path(cmd[cmd.index("-w") + 1]).write_bytes(wav_bytes([1, 2, 3]))
        return 0, b"", b""

    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(voice_nodes, "run", fake_run)
    h = NodeHarness(TextToSpeech, {"provider": "system", "mode": "bytes"})
    await h.start()
    await h.input({"payload": "-- Bonjour"})
    assert seen == [b"-- Bonjour"]
    assert h.sent == [(0, {"payload": wav_bytes([1, 2, 3]), "mime": "audio/wav"})]
    await h.stop()


async def test_text_to_speech_system_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_run(*cmd: str, **_: object):
        return 1, b"", b"no such voice"

    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(voice_nodes, "run", fake_run)
    h = NodeHarness(TextToSpeech, {"provider": "system", "mode": "bytes", "voice": "xx"})
    await h.start()
    with pytest.raises(audio.DesktopError, match="no such voice"):
        await h.input({"payload": "Bonjour"})
    await h.stop()


def speaks(monkeypatch: pytest.MonkeyPatch, samples: int) -> None:
    """The system voice writes `samples` samples of WAV at 16 kHz (nodes with provider "system")."""

    async def fake_run(*cmd: str, **_: object):
        Path(cmd[cmd.index("-w") + 1]).write_bytes(wav_bytes([100] * samples))
        return 0, b"", b""

    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(voice_nodes, "run", fake_run)


@needs_numpy
@pytest.mark.parametrize("mode", ["play", "bytes-and-play"])
async def test_text_to_speech_plays_on_a_stream_of_its_own(
    monkeypatch: pytest.MonkeyPatch, sd: FakeSoundDevice, mode: str
) -> None:
    speaks(monkeypatch, 4000)
    h = NodeHarness(TextToSpeech, {"provider": "system", "mode": mode})
    await h.start()
    await h.input({"payload": "Bonjour", "topic": "t"})
    [out] = sd.outputs
    assert out["samplerate"] == RATE and out["channels"] == 1 and out["dtype"] == "float32"
    assert sum(out["stream"].written) == 4000 and out["stream"].stopped and out["stream"].closed  # played to the end
    [(_, msg)] = h.sent
    if mode == "play":
        assert msg == {
            "payload": "Bonjour",
            "topic": "t",
        }  # the message passes on, without audio
    else:
        assert msg["payload"] == wav_bytes([100] * 4000) and msg["mime"] == "audio/wav"
    await h.stop()


@needs_numpy
async def test_text_to_speech_stop_ends_the_playback(monkeypatch: pytest.MonkeyPatch, sd: FakeSoundDevice) -> None:
    import asyncio

    speaks(monkeypatch, 60 * RATE)
    h = NodeHarness(TextToSpeech, {"provider": "system", "mode": "play"})
    await h.start()
    playing = asyncio.Event()
    loop = asyncio.get_running_loop()
    sd.on_write = lambda stream: loop.call_soon_threadsafe(playing.set)
    task = asyncio.create_task(h.input({"payload": "long"}))
    await playing.wait()
    await h.stop()
    await asyncio.wait_for(task, 2)
    out = sd.outputs[0]["stream"]
    assert h.sent == [] and out.closed and not out.stopped and sum(out.written) < 60 * RATE  # cut, not drained


@needs_numpy
async def test_speaking_while_recording(monkeypatch: pytest.MonkeyPatch, sd: FakeSoundDevice) -> None:
    """sounddevice's play() would stop a recording in progress (and could crash PortAudio from two threads)."""
    import asyncio

    speaks(monkeypatch, 8000)
    mic, tts = (
        NodeHarness(Microphone, {"duration": 1}),
        NodeHarness(TextToSpeech, {"provider": "system", "mode": "play"}),
    )
    await mic.start()
    await tts.start()
    await asyncio.gather(mic.input({}), tts.input({"payload": "Bonjour"}))
    pcm, _ = audio.pcm_from_wav(mic.sent[0][1]["payload"])
    assert len(pcm) == RATE and set(pcm.tolist()) == {7}
    assert sum(sd.outputs[0]["stream"].written) == 8000
    await mic.stop()
    await tts.stop()


@needs_numpy
def test_an_audio_output_that_never_opens_is_an_error_not_a_hang(
    monkeypatch: pytest.MonkeyPatch, sd: FakeSoundDevice
) -> None:
    import threading
    import time

    monkeypatch.setattr(audio, "OPEN_TIMEOUT", 0.2)
    stuck = threading.Event()
    sd.on_open = lambda stream: stuck.wait(5)  # PortAudio waiting for a sound server that does not answer
    t = time.monotonic()
    with pytest.raises(audio.DesktopError, match="audio output does not answer after 0.2 s"):
        audio.play_wav(wav_bytes([1] * 100), threading.Event())
    with pytest.raises(
        audio.DesktopError,
        match="microphone does not answer: an earlier stream is still opening",
    ):
        audio.record_pcm(100, RATE, None, threading.Event())
    assert time.monotonic() - t < 2
    stuck.set()  # it answers at last: the late stream is closed, the next ones open again
    for _ in range(100):
        if sd.outputs[0]["stream"].closed:
            break
        time.sleep(0.01)
    assert sd.outputs[0]["stream"].closed
    sd.on_open = lambda stream: None
    assert len(audio.record_pcm(100, RATE, None, threading.Event())) == 100


@needs_numpy
@pytest.mark.parametrize("what", ["play", "record"])
def test_a_stalled_device_is_an_error(monkeypatch: pytest.MonkeyPatch, sd: FakeSoundDevice, what: str) -> None:
    import threading

    monkeypatch.setattr(audio, "STALL_TIMEOUT", 0.2)
    sd.available = 0
    with pytest.raises(audio.DesktopError, match="stopped for 0.2 s"):
        if what == "play":
            audio.play_wav(wav_bytes([1] * 100), threading.Event())
        else:
            audio.record_pcm(100, RATE, None, threading.Event())
    streams = sd.outputs if what == "play" else sd.inputs
    assert streams[0]["stream"].closed


@needs_numpy
def test_stop_while_the_device_is_stalled(monkeypatch: pytest.MonkeyPatch, sd: FakeSoundDevice) -> None:
    import threading

    sd.available = 0
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    audio.play_wav(wav_bytes([1] * 100), stop)  # returns once stopped, no error
    out = sd.outputs[0]["stream"]
    assert out.written == [] and out.closed and not out.stopped


@needs_numpy
def test_writes_only_what_the_device_takes(sd: FakeSoundDevice) -> None:
    import threading

    sd.available = 300
    audio.play_wav(wav_bytes([1] * 1000), threading.Event())
    assert sd.outputs[0]["stream"].written == [300, 300, 300, 100]


async def test_text_to_speech_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, content=wav_bytes([5])))
    h = NodeHarness(TextToSpeech, {"provider": "remote", "api_key": "k", "mode": "bytes"})
    await h.start()
    await h.input({"payload": "Hello", "topic": "t"})
    body = json.loads(seen[0].content)
    assert body == {
        "model": "tts-1",
        "voice": "alloy",
        "input": "Hello",
        "response_format": "wav",
    }
    assert h.sent == [
        (
            0,
            {
                "payload": wav_bytes([5]),
                "mime": "audio/wav",
                "topic": "t",
                "voice": "alloy",
            },
        )
    ]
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

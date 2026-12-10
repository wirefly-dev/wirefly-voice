"""Audio helpers of the Wirefly voice pack: WAV bytes, voice activity, local speech commands.

Audio travels between nodes as mono 16-bit PCM WAV bytes (`msg.mime == "audio/wav"`).
numpy, sounddevice, faster-whisper and piper-tts come from the pack's requirements (wirefly-pack.toml), imported on first use, so
the node file loads (and the palette lists the nodes) even before they are installed.
"""

from __future__ import annotations

import io
import shutil
import sys
import threading
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from wirefly.desktop.system import DesktopError
from wirefly.node import Msg


def voice_import(name: str) -> Any:
    """Import one of the pack's dependencies (wirefly-pack.toml), with a useful error when it (or PortAudio) is missing."""
    try:
        return __import__(name)
    except ImportError as exc:
        # the pack loads only once its dependencies are installed: an import error here is a broken
        # install (a native library that does not load…), so give its real cause
        raise RuntimeError(f"{name} cannot be imported: {exc} (reinstall the voice pack from Manage palette)") from exc
    except OSError as exc:  # sounddevice: the PortAudio library is missing
        raise RuntimeError(f"{name} cannot load: {exc} (install PortAudio)") from exc


def bytes_payload(msg: Msg) -> tuple[bytes, str]:
    payload = msg.get("payload")
    filename = msg.get("filename")
    if isinstance(payload, bytes | bytearray):
        return bytes(payload), str(msg.get("mime", ""))
    if isinstance(filename, str) and filename:
        return Path(filename).read_bytes(), str(msg.get("mime", ""))
    raise ValueError("send WAV audio as payload bytes or set msg.filename")


def wav_bytes(pcm: Any, sample_rate: int) -> bytes:
    """Mono 16-bit WAV from int16 samples, or floats in [-1, 1]."""
    np = voice_import("numpy")
    samples = np.asarray(pcm)
    if samples.dtype != np.int16:
        samples = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.astype("<i2").tobytes())
    return out.getvalue()


def pcm_from_wav(data: bytes) -> tuple[Any, int]:
    """(int16 numpy samples, sample rate) of mono 16-bit WAV bytes."""
    np = voice_import("numpy")
    with wave.open(io.BytesIO(data), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if channels != 1 or width != 2:
        raise ValueError("audio must be mono, 16-bit WAV")
    return np.frombuffer(raw, dtype="<i2").astype(np.int16), rate


WHISPER_RATE = 16000


class WhisperModels:
    """The Whisper models loaded in this process: nodes that use the same one share it (a model is 75 MB to 3 GB).

    A model is loaded by the first node that asks for it and freed when the last one releases it (on stop).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self._users: dict[str, set[int]] = {}

    def get(self, owner: object, name: str, device: str) -> Any:
        """The model `name` on `device`, for `owner` (a node): in a worker thread, it may download and load it."""
        key = f"{name}@{device}"
        with self._lock:
            self._release(id(owner), keep=key)
            if key not in self._models:
                whisper = voice_import("faster_whisper")
                self._models[key] = whisper.WhisperModel(name, device=device, compute_type="int8")
            self._users.setdefault(key, set()).add(id(owner))
            return self._models[key]

    def release(self, owner: object) -> None:
        with self._lock:
            self._release(id(owner))

    def _release(self, owner: int, keep: str = "") -> None:
        for key, users in list(self._users.items()):
            if key != keep and owner in users:
                users.discard(owner)
                if not users:
                    del self._users[key], self._models[key]


whisper_models = WhisperModels()


def whisper_audio(data: bytes) -> Any:
    """WAV bytes as the float32 16 kHz samples Whisper takes (no decoding through PyAV)."""
    np = voice_import("numpy")
    pcm, rate = pcm_from_wav(data)
    samples = pcm.astype(np.float32) / 32768.0
    if rate != WHISPER_RATE and len(samples):
        times = np.arange(0, len(samples) * WHISPER_RATE // rate) * (rate / WHISPER_RATE)
        samples = np.interp(times, np.arange(len(samples)), samples).astype(np.float32)
    return samples


# sounddevice's rec(), play() and wait() share one stream for the whole process: a second call stops the
# first (a recording ends early, filled with zeros) and calls from two threads can crash PortAudio. Each
# recording and each playback here has a stream of its own; opening and closing them take turns.
#
# A sound server that never answers (an output device gone, a stuck PipeWire) blocks PortAudio's open, read
# and write calls for good. Opening runs in a daemon thread given OPEN_TIMEOUT seconds, and reads and writes
# only take what the device is ready for: a stuck device is an error after a few seconds, never a hung node
# (nor a Wirefly that cannot stop).
_streams = threading.Lock()
CHUNK_S = 0.1  # a stop is noticed within this many seconds
OPEN_TIMEOUT = 10.0  # seconds for the sound server to open a stream
STALL_TIMEOUT = 5.0  # seconds a started stream may go without taking or giving any audio
POLL_S = 0.005


def _open(factory: Callable[[], Any], what: str) -> Any:
    """factory() then start(), in a daemon thread: DesktopError if the sound server does not answer in time."""
    if not _streams.acquire(timeout=OPEN_TIMEOUT):
        raise DesktopError(f"the {what} does not answer: an earlier stream is still opening (check the sound settings)")
    result: dict[str, Any] = {}
    abandoned = threading.Event()

    def opening() -> None:
        try:
            stream = factory()
            stream.start()
            if abandoned.is_set():  # it answered too late: nobody will use it
                stream.close()
            else:
                result["stream"] = stream
        except BaseException as exc:  # noqa: BLE001 - handed over to the caller
            result["error"] = exc
        finally:
            _streams.release()

    thread = threading.Thread(target=opening, name=f"open the {what}", daemon=True)
    thread.start()
    thread.join(OPEN_TIMEOUT)
    if thread.is_alive():
        abandoned.set()
        raise DesktopError(
            f"the {what} does not answer after {OPEN_TIMEOUT:g} s: check the sound settings (is the device there?)"
        )
    if "error" in result:
        raise result["error"]
    return result["stream"]


def _close(stream: Any, drain: bool) -> None:
    """stop() (lets the last buffers play) if `drain`, then close(); a stuck device is left behind, not waited for."""

    def closing() -> None:
        with _streams:
            try:
                if drain:
                    stream.stop()
            finally:
                stream.close()

    thread = threading.Thread(target=closing, name="close an audio stream", daemon=True)
    thread.start()
    thread.join(OPEN_TIMEOUT)


def _ready(stream: Any, attr: str, stop: threading.Event, what: str) -> int:
    """Frames the stream can take or give now (`attr`: write_available / read_available); 0 once `stop` is set."""
    deadline = time.monotonic() + STALL_TIMEOUT
    while not stop.is_set():
        frames = getattr(stream, attr)
        if frames > 0:
            return frames
        if time.monotonic() > deadline:
            raise DesktopError(f"the {what} stopped for {STALL_TIMEOUT:g} s: check the sound settings")
        time.sleep(POLL_S)
    return 0


def record_pcm(frames: int, rate: int, device: str | int | None, stop: threading.Event) -> Any:
    """`frames` int16 samples from the microphone (fewer if `stop` is set first), on a stream of its own."""
    np = voice_import("numpy")
    sd = voice_import("sounddevice")
    stream = _open(
        lambda: sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device),
        "microphone",
    )
    chunks = []
    try:
        left, step = frames, max(1, int(rate * CHUNK_S))
        while left > 0:
            ready = _ready(stream, "read_available", stop, "microphone")
            if not ready:
                break
            data, _overflowed = stream.read(min(step, left, ready))
            chunks.append(np.asarray(data).reshape(-1).copy())
            left -= len(chunks[-1])
    finally:
        _close(stream, drain=False)
    return np.concatenate(chunks) if chunks else np.zeros(0, np.int16)


def listen_pcm(rate: int, device: str | int | None, stop: threading.Event, frames: int) -> Iterator[Any]:
    """The microphone, without end (until `stop` is set): int16 chunks of `frames` samples, on a stream of its own."""
    np = voice_import("numpy")
    sd = voice_import("sounddevice")
    stream = _open(
        lambda: sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device),
        "microphone",
    )
    try:
        held = np.zeros(0, np.int16)
        while True:
            ready = _ready(stream, "read_available", stop, "microphone")
            if not ready:
                return
            data, _overflowed = stream.read(min(ready, frames))
            held = np.concatenate([held, np.asarray(data).reshape(-1)])
            while len(held) >= frames:
                yield held[:frames].copy()
                held = held[frames:]
    finally:
        _close(stream, drain=False)


def play_wav(data: bytes, stop: threading.Event) -> None:
    """Plays mono 16-bit WAV bytes to the end (or until `stop` is set), on a stream of its own."""
    np = voice_import("numpy")
    sd = voice_import("sounddevice")
    pcm, rate = pcm_from_wav(data)
    samples = pcm.astype(np.float32) / 32768.0
    stream = _open(
        lambda: sd.OutputStream(samplerate=rate, channels=1, dtype="float32"),
        "audio output",
    )
    try:
        pos, step = 0, max(1, int(rate * CHUNK_S))
        while pos < len(samples):
            ready = _ready(stream, "write_available", stop, "audio output")
            if not ready:
                break
            n = min(step, ready, len(samples) - pos)
            stream.write(samples[pos : pos + n].reshape(-1, 1))
            pos += n
    finally:
        _close(stream, drain=not stop.is_set())


def speech_segments(
    pcm: Any,
    rate: int,
    frame_ms: int,
    threshold_db: float,
    min_speech_ms: int,
    min_silence_ms: int,
) -> list[tuple[int, int]]:
    """(start, end) sample ranges where the level stays above the threshold.

    Pauses shorter than `min_silence_ms` (between words) do not end a segment;
    segments shorter than `min_speech_ms` (clicks) are dropped.
    """
    np = voice_import("numpy")
    if len(pcm) == 0:
        return []
    frame = max(1, rate * frame_ms // 1000)
    starts = np.arange(0, len(pcm), frame)
    squares = pcm.astype(np.float64) ** 2
    counts = np.diff(np.append(starts, len(pcm)))
    rms = np.sqrt(np.add.reduceat(squares, starts) / counts) / 32768.0
    speech = rms >= 10 ** (threshold_db / 20)

    edges = np.diff(np.concatenate(([0], speech.astype(np.int8), [0])))
    runs = list(
        zip(
            np.flatnonzero(edges == 1).tolist(),
            np.flatnonzero(edges == -1).tolist(),
            strict=True,
        )
    )
    merged: list[list[int]] = []
    for start, end in runs:  # frame indices, end excluded
        if merged and (start - merged[-1][1]) * frame_ms < min_silence_ms:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    segments = []
    for start, end in merged:
        s, e = start * frame, min(end * frame, len(pcm))
        if (e - s) * 1000 // rate >= min_speech_ms:
            segments.append((s, e))
    return segments


def local_tts_command(voice: str, language: str, rate: int, out: str) -> tuple[list[str], dict[str, str]]:
    """Command that reads text on stdin and writes it spoken to the WAV file `out`."""
    if sys.platform == "darwin":
        cmd = [
            "say",
            "-o",
            out,
            "--file-format=WAVE",
            "--data-format=LEI16@22050",
            "-r",
            str(rate),
            "-f",
            "-",
        ]
        return cmd + (["-v", voice] if voice else []), {}
    if sys.platform == "win32":
        script = (
            "[Console]::InputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "if ($env:BN_VOICE) { $s.SelectVoice($env:BN_VOICE) }; $s.Rate = [int]$env:BN_RATE; "
            "$s.SetOutputToWaveFile($env:BN_OUT); $s.Speak([Console]::In.ReadToEnd()); $s.Dispose()"
        )
        sapi_rate = max(-10, min(10, round((rate - 175) / 25)))  # SAPI rates go from -10 to 10, 0 ≈ 175 wpm
        env = {"BN_VOICE": voice, "BN_RATE": str(sapi_rate), "BN_OUT": out}
        return ["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak is None:
        raise DesktopError("local text to speech needs espeak-ng (or espeak) installed")
    cmd = [espeak, "-w", out, "-s", str(rate), "--stdin"]
    return cmd + (["-v", voice or language] if voice or language else []), {}

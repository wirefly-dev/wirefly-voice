"""Audio helpers of the BlueNode voice pack: WAV bytes, voice activity, local speech commands.

Audio travels between nodes as mono 16-bit PCM WAV bytes (`msg.mime == "audio/wav"`).
numpy, sounddevice and faster-whisper come from the pack's requirements.txt, imported on first use, so
the node file loads (and the palette lists the nodes) even before they are installed.
"""

from __future__ import annotations

import io
import shutil
import sys
import wave
from pathlib import Path
from typing import Any

from bluenode.desktop.system import DesktopError
from bluenode.node import Msg


def voice_import(name: str) -> Any:
    """Import one of the pack's dependencies (requirements.txt), with a useful error when it (or PortAudio) is missing."""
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


def whisper_audio(data: bytes) -> Any:
    """WAV bytes as the float32 16 kHz samples Whisper takes (no decoding through PyAV)."""
    np = voice_import("numpy")
    pcm, rate = pcm_from_wav(data)
    samples = pcm.astype(np.float32) / 32768.0
    if rate != WHISPER_RATE and len(samples):
        times = np.arange(0, len(samples) * WHISPER_RATE // rate) * (rate / WHISPER_RATE)
        samples = np.interp(times, np.arange(len(samples)), samples).astype(np.float32)
    return samples


def play_wav(data: bytes) -> None:
    np = voice_import("numpy")
    sd = voice_import("sounddevice")
    pcm, rate = pcm_from_wav(data)
    sd.play(pcm.astype(np.float32) / 32768.0, rate, blocking=True)


def speech_segments(
    pcm: Any, rate: int, frame_ms: int, threshold_db: float, min_speech_ms: int, min_silence_ms: int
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
    runs = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True))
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
        cmd = ["say", "-o", out, "--file-format=WAVE", "--data-format=LEI16@22050", "-r", str(rate), "-f", "-"]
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

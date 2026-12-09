"""Wirefly voice pack: microphone, speech to text, text to speech, voice activity.

Install it from Manage palette › Install › From git; Wirefly installs faster-whisper, numpy and sounddevice
(listed in wirefly-pack.toml). PortAudio (microphone, playback) and, on Linux, espeak-ng (local text to speech) are
system libraries to install yourself.
"""

from __future__ import annotations

import asyncio
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import Field

from wirefly.desktop.system import DesktopError, run
from wirefly.node import Msg, Node, SendFn
from wirefly_voice.audio import (
    bytes_payload,
    local_tts_command,
    pcm_from_wav,
    play_wav,
    record_pcm,
    speech_segments,
    voice_import,
    wav_bytes,
    whisper_audio,
)


class Microphone(Node):
    """Records audio from the computer microphone.

    ### Inputs
    - **Input** — starts a recording of the configured duration.

    ### Outputs
    - **Output** — `payload` is mono 16-bit PCM WAV bytes, with `mime` set to `audio/wav`,
      `duration` in seconds and `sample_rate` set.

    ### Settings
    - **Duration** — length of each recording, in seconds.
    - **Sample rate** — 16000 is what speech recognition expects.
    - **Device** — input device name (or part of it) or index; empty for the system default.
    """

    type = "voice-microphone"
    label = "Microphone"
    category = "voice"
    icon = "mic"
    inputs = 1
    outputs = 1

    class Config(Node.Config):
        duration: float = Field(default=5, ge=0.1, le=3600, title="Duration")
        sample_rate: Literal[16000, 24000, 44100, 48000] = Field(default=16000, title="Sample rate")
        device: str = Field(default="", title="Device")

    async def on_start(self) -> None:
        self._halt = threading.Event()
        self.status("grey", "ready")

    async def on_message(self, msg: Msg, send: SendFn) -> None:
        device: str | int | None = self.config.device.strip() or None
        if isinstance(device, str) and device.isdigit():
            device = int(device)

        rate = self.config.sample_rate

        def record() -> bytes:
            return wav_bytes(record_pcm(int(self.config.duration * rate), rate, device, self._halt), rate)

        self.status("yellow", "recording")
        data = await asyncio.to_thread(record)
        if self._halt.is_set():
            return  # stopped (redeploy): the recording is cut, nothing is sent
        self.status("green", f"{self.config.duration:g}s")
        await send(
            {
                **msg,
                "payload": data,
                "mime": "audio/wav",
                "duration": self.config.duration,
                "sample_rate": self.config.sample_rate,
            }
        )

    async def on_stop(self) -> None:
        self._halt.set()  # ends this node's recordings in progress, not the others'


class SpeechToText(Node):
    """Transcribes spoken audio, locally with Whisper or through an OpenAI-compatible API.

    ### Inputs
    - **Input** — WAV bytes in `payload` (as the Microphone sends them), or a file path in `filename`.

    ### Outputs
    - **Output** — `payload` and `text` are the transcription, `language` the spoken language.

    ### Settings
    - **Provider** — *local* runs faster-whisper on this computer (the model is downloaded the first
      time, then kept loaded); *remote* posts to `<base URL>/audio/transcriptions`.
    - **Model** — Whisper size for local (`tiny`, `base`, `small`, `medium`, `large-v3`…), model name for remote
      (`whisper-1`, `gpt-4o-transcribe`…).
    - **Language** — ISO code such as `fr`; empty to detect it.
    - **Local device** — *cuda* (or *auto*) runs on an NVIDIA GPU, which needs the CUDA 12 cuBLAS and cuDNN libraries.
    - **API key** — remote only; kept out of the flow files, in the project's `secrets.yaml`.
    """

    type = "voice-speech-to-text"
    label = "Speech to text"
    category = "voice"
    icon = "audio-lines"
    inputs = 1
    outputs = 1

    class Config(Node.Config):
        provider: Literal["local", "remote"] = Field(default="local", title="Provider")
        model: str = Field(default="small", title="Model")
        language: str = Field(default="", title="Language")
        device: Literal["cpu", "cuda", "auto"] = Field(default="cpu", title="Local device")
        base_url: str = Field(default="https://api.openai.com/v1", title="Remote base URL")
        api_key: str = Field(default="", title="API key", max_length=2000, json_schema_extra={"format": "password"})
        timeout: float = Field(default=60, ge=1, le=600, title="Timeout")

    async def on_start(self) -> None:
        self._whisper: tuple[str, Any] | None = None
        self.status("grey", "ready")

    async def on_stop(self) -> None:
        self._whisper = None  # frees the model memory

    def _model(self) -> Any:
        """The local Whisper model, loaded on first use (in a worker thread) and kept."""
        key = f"{self.config.model}@{self.config.device}"
        if self._whisper is None or self._whisper[0] != key:
            whisper = voice_import("faster_whisper")
            model = whisper.WhisperModel(self.config.model, device=self.config.device, compute_type="int8")
            self._whisper = (key, model)
        return self._whisper[1]

    async def on_message(self, msg: Msg, send: SendFn) -> None:
        data, mime = bytes_payload(msg)

        if self.config.provider == "local":

            def transcribe() -> tuple[str, str]:
                model = self._model()
                audio = whisper_audio(data)
                segments, info = model.transcribe(audio, language=self.config.language or None)
                return "".join(segment.text for segment in segments).strip(), info.language

            self.status("yellow", "transcribing")
            text, language = await asyncio.to_thread(transcribe)
        else:
            if not self.config.api_key:
                raise ValueError("API key is required for the remote provider")
            self.status("yellow", "transcribing")
            url = f"{self.config.base_url.rstrip('/')}/audio/transcriptions"
            form = {"model": self.config.model, **({"language": self.config.language} if self.config.language else {})}
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                response = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self.config.api_key}"},
                    data=form,
                    files={"file": ("audio.wav", data, mime or "audio/wav")},
                )
                response.raise_for_status()
                result = response.json()
            text = str(result.get("text", "")).strip()
            language = str(result.get("language") or self.config.language)

        self.status("green", f"{len(text)} characters")
        await send({**msg, "payload": text, "text": text, "language": language, "mime": "text/plain"})


class TextToSpeech(Node):
    """Speaks text, with the system voice or through an OpenAI-compatible API.

    ### Inputs
    - **Input** — the text to say in `payload`.

    ### Outputs
    - **Output** — with *Output* set to keep the audio, `payload` is WAV bytes (`mime` is `audio/wav`);
      otherwise the message passes through once the text has been said.

    ### Settings
    - **Provider** — *local* uses the system voice (espeak-ng on Linux, `say` on macOS, System.Speech on
      Windows); *remote* posts to `<base URL>/audio/speech`.
    - **Output** — play the audio on this computer, send it on, or both.
    - **Voice** — local: a system voice name (espeak-ng `fr`, macOS `Thomas`…); remote: `alloy`, `nova`… Empty for the default.
    - **Language** — local, without a voice: espeak-ng picks a voice for this language (`fr`, `en-gb`…).
    - **Local speech rate** — words per minute.
    - **API key** — remote only; kept out of the flow files, in the project's `secrets.yaml`.
    """

    type = "voice-text-to-speech"
    label = "Text to speech"
    category = "voice"
    icon = "volume-2"
    inputs = 1
    outputs = 1

    class Config(Node.Config):
        provider: Literal["local", "remote"] = Field(default="local", title="Provider")
        mode: Literal["bytes", "play", "bytes-and-play"] = Field(default="bytes-and-play", title="Output")
        model: str = Field(default="tts-1", title="Remote model")
        voice: str = Field(default="", title="Voice")
        language: str = Field(default="", title="Language")
        rate: int = Field(default=175, ge=50, le=500, title="Local speech rate")
        base_url: str = Field(default="https://api.openai.com/v1", title="Remote base URL")
        api_key: str = Field(default="", title="API key", max_length=2000, json_schema_extra={"format": "password"})
        timeout: float = Field(default=60, ge=1, le=600, title="Timeout")

    async def on_start(self) -> None:
        self._halt = threading.Event()
        self.status("grey", "ready")

    async def on_stop(self) -> None:
        self._halt.set()  # ends this node's playback in progress

    async def _local(self, text: str) -> bytes:
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "speech.wav")
            cmd, env = local_tts_command(self.config.voice, self.config.language, self.config.rate, out)
            code, _, err = await run(*cmd, stdin=text.encode(), timeout=self.config.timeout, env=env)
            if code != 0:
                raise DesktopError(f"{Path(cmd[0]).name} failed: {err.decode(errors='replace').strip()}")
            return Path(out).read_bytes()

    async def on_message(self, msg: Msg, send: SendFn) -> None:
        payload = msg.get("payload")
        text = "" if payload is None else str(payload)
        if not text.strip():
            raise ValueError("payload is empty")

        self.status("yellow", "speaking")
        if self.config.provider == "local":
            data = await self._local(text)
        else:
            if not self.config.api_key:
                raise ValueError("API key is required for the remote provider")
            url = f"{self.config.base_url.rstrip('/')}/audio/speech"
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                response = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self.config.api_key}"},
                    json={
                        "model": self.config.model,
                        "voice": self.config.voice or "alloy",
                        "input": text,
                        "response_format": "wav",
                    },
                )
                response.raise_for_status()
                data = response.content

        if self.config.mode in ("play", "bytes-and-play"):
            await asyncio.to_thread(play_wav, data, self._halt)
            if self._halt.is_set():
                return  # stopped while speaking (redeploy): nothing is sent
        self.status("green", f"{len(text)} characters")
        out = {**msg}
        if self.config.mode in ("bytes", "bytes-and-play"):
            out.update(payload=data, mime="audio/wav")
        await send(out)


class VoiceActivity(Node):
    """Finds the parts of a recording where someone speaks.

    ### Inputs
    - **Input** — mono 16-bit WAV bytes in `payload`, or a file path in `filename`.

    ### Outputs
    - **speech** — one message per spoken segment: `payload` is its WAV audio (or unchanged when
      *Emit audio segment* is off), `start_ms` and `segment_ms` place it in the recording.
    - **silence** — the input message, when nobody speaks in it.

    ### Settings
    - **Threshold** — level, in dBFS, above which a frame counts as speech.
    - **Minimum speech** — shorter sounds (clicks, knocks) are ignored, in ms.
    - **Minimum silence** — shorter pauses (between words) do not split a segment, in ms.
    - **Frame** — analysis window, in ms.
    """

    type = "voice-activity"
    label = "Voice activity"
    category = "voice"
    icon = "mic-vocal"
    inputs = 1
    outputs = 2
    output_labels = ["speech", "silence"]

    class Config(Node.Config):
        threshold_db: float = Field(default=-40, ge=-100, le=0, title="Threshold")
        min_speech_ms: int = Field(default=200, ge=10, le=60000, title="Minimum speech")
        min_silence_ms: int = Field(default=300, ge=0, le=60000, title="Minimum silence")
        frame_ms: Literal[10, 20, 30] = Field(default=30, title="Frame")
        emit_segment: bool = Field(default=True, title="Emit audio segment")

    async def on_start(self) -> None:
        self.status("grey", "ready")

    async def on_message(self, msg: Msg, send: SendFn) -> None:
        data, _ = bytes_payload(msg)
        c = self.config

        def analyse() -> tuple[int, list[tuple[int, int, bytes]]]:
            pcm, rate = pcm_from_wav(data)
            found = speech_segments(pcm, rate, c.frame_ms, c.threshold_db, c.min_speech_ms, c.min_silence_ms)
            return rate, [(s, e, wav_bytes(pcm[s:e], rate) if c.emit_segment else b"") for s, e in found]

        rate, segments = await asyncio.to_thread(analyse)  # long recordings must not block the other flows

        if not segments:
            self.status("grey", "silence")
            await send({**msg, "voice": "silence"}, 1)
            return
        self.status("green", f"{len(segments)} segment{'s' if len(segments) != 1 else ''}")
        for start, end, wav in segments:
            out = {**msg, "voice": "speech", "start_ms": start * 1000 // rate, "segment_ms": (end - start) * 1000 // rate}
            if c.emit_segment:
                out.update(payload=wav, mime="audio/wav")
            await send(out, 0)


NODES = [Microphone, SpeechToText, TextToSpeech, VoiceActivity]

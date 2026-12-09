"""Wirefly voice pack: microphone, speech to text, text to speech, voice activity.

Install it from Manage palette › Install › From git; Wirefly installs faster-whisper, piper-tts, numpy and
sounddevice (listed in wirefly-pack.toml). PortAudio (microphone, playback) and, on Linux, espeak-ng (the system
voice; Piper does not need it) are system libraries to install yourself.
"""

from __future__ import annotations

import asyncio
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import Field, model_validator

from wirefly.desktop.system import DesktopError, run
from wirefly.node import Msg, Node, SendFn
from wirefly_voice import piper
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
    """Speaks text: with Piper, a neural voice on this computer, the system voice, or an OpenAI-compatible API.

    ### Inputs
    - **Input** — the text to say in `payload`; `voice` (optional) names another voice for this message.

    ### Outputs
    - **Output** — with *Output* set to keep the audio, `payload` is WAV bytes (`mime` is `audio/wav`) and
      `voice` the voice that spoke; otherwise the message passes through once the text has been said.

    ### Settings
    - **Provider** — *piper* (default): a natural-sounding neural voice that runs on this computer, offline once
      the voice is downloaded; *system*: the system voice (espeak-ng on Linux, `say` on macOS, System.Speech on
      Windows), robotic but nothing to download; *remote*: posts to `<base URL>/audio/speech`.
    - **Output** — play the audio on this computer, send it on, or both.
    - **Voice** — empty for the voice of **Language**. Piper: a voice name of the list, any voice of the
      [Piper catalogue](https://huggingface.co/rhasspy/piper-voices), or the path of a `.onnx` voice file;
      system: a system voice name (espeak-ng `fr`, macOS `Thomas`…); remote: `alloy`, `nova`…
    - **Language** — without a voice: `fr`, `en`, `en-gb`, `de`, `es`, `it`, `nl`, `pt`… Piper speaks it with
      the voice marked *default* for it in the list below (English when empty); espeak-ng picks a voice for it.
    - **Speech rate** — words per minute; for Piper, 175 is the voice's own pace (350 says it twice as fast).
    - **API key** — remote only; kept out of the flow files, in the project's `secrets.yaml`.

    ### Piper voices
    A voice is downloaded the first time it speaks (60 to 115 MB, from Hugging Face), then kept in the cache
    folder (`~/.cache/wirefly-voice/piper` on Linux, or `$WIREFLY_VOICE_CACHE`): the status shows the download.
    The voices of the list allow any use, commercial included; their licence is the one of their recordings:

{voices}

    Other voices of the catalogue may not allow commercial use: read their model card before using one.
    """

    type = "voice-text-to-speech"
    label = "Text to speech"
    category = "voice"
    icon = "volume-2"
    inputs = 1
    outputs = 1

    class Config(Node.Config):
        provider: Literal["piper", "system", "remote"] = Field(default="piper", title="Provider")
        mode: Literal["bytes", "play", "bytes-and-play"] = Field(default="bytes-and-play", title="Output")
        model: str = Field(default="tts-1", title="Remote model")
        voice: str = Field(default="", title="Voice", examples=list(piper.VOICES))
        language: str = Field(default="", title="Language")
        rate: int = Field(default=175, ge=50, le=500, title="Speech rate")
        base_url: str = Field(default="https://api.openai.com/v1", title="Remote base URL")
        api_key: str = Field(default="", title="API key", max_length=2000, json_schema_extra={"format": "password"})
        timeout: float = Field(default=60, ge=1, le=600, title="Timeout")

        @model_validator(mode="before")
        @classmethod
        def _local_is_system(cls, data: Any) -> Any:
            """Flows made before Piper: provider `local` was the system voice."""
            if isinstance(data, dict) and data.get("provider") == "local":
                return {**data, "provider": "system"}
            return data

    async def on_start(self) -> None:
        self._halt = threading.Event()
        self.status("grey", "ready")

    async def on_stop(self) -> None:
        self._halt.set()  # ends this node's playback in progress

    async def _system(self, text: str, voice: str) -> bytes:
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "speech.wav")
            cmd, env = local_tts_command(voice, self.config.language, self.config.rate, out)
            code, _, err = await run(*cmd, stdin=text.encode(), timeout=self.config.timeout, env=env)
            if code != 0:
                raise DesktopError(f"{Path(cmd[0]).name} failed: {err.decode(errors='replace').strip()}")
            return Path(out).read_bytes()

    async def _piper(self, text: str, voice: str) -> bytes:
        if not voice.endswith(".onnx") and not piper.is_downloaded(voice):
            piper.model_path(voice)  # a name that cannot be a voice fails here, before any download
            self.status("yellow", f"downloading the voice {voice}")
            await asyncio.to_thread(piper.download, voice)
            self.status("yellow", "speaking")
        model = await asyncio.to_thread(piper.load, piper.model_path(voice))
        return await asyncio.to_thread(piper.synthesize, model, text, self.config.rate)

    async def on_message(self, msg: Msg, send: SendFn) -> None:
        payload = msg.get("payload")
        text = "" if payload is None else str(payload)
        if not text.strip():
            raise ValueError("payload is empty")
        voice = str(msg.get("voice") or self.config.voice).strip()

        self.status("yellow", "speaking")
        if self.config.provider == "piper":
            voice = piper.voice_name(voice, self.config.language)
            data = await self._piper(text, voice)
        elif self.config.provider == "system":
            data = await self._system(text, voice)
        else:
            if not self.config.api_key:
                raise ValueError("API key is required for the remote provider")
            voice = voice or "alloy"
            url = f"{self.config.base_url.rstrip('/')}/audio/speech"
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                response = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self.config.api_key}"},
                    json={"model": self.config.model, "voice": voice, "input": text, "response_format": "wav"},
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
            if voice:
                out["voice"] = voice
        await send(out)


TextToSpeech.__doc__ = (TextToSpeech.__doc__ or "").replace(
    "{voices}",
    "\n".join(
        f"    - `{key}` — {what}, {licence}" + (" (default)" if key in piper.DEFAULTS.values() else "")
        for key, (licence, what) in piper.VOICES.items()
    ),
)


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

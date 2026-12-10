"""Piper, the neural voice of the Text to speech node: voices, their download, synthesis.

A Piper voice is an ONNX model (60 to 115 MB) named `<language>_<REGION>-<name>-<quality>`, such as
`fr_FR-siwis-medium`. It is downloaded from Hugging Face (rhasspy/piper-voices) the first time it speaks,
kept in the cache folder, then loaded once per process.

VOICES lists voices whose licence allows any use, commercial included (their dataset's licence, from their
model card); any other voice of the catalogue (https://huggingface.co/rhasspy/piper-voices) can be named too,
or the path of a `.onnx` file of your own.
"""

from __future__ import annotations

import io
import os
import re
import sys
import threading
import wave
from pathlib import Path
from typing import Any

import httpx

from wirefly_voice.audio import voice_import

BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
NAME_RE = re.compile(
    r"^(?P<family>[a-z]{2,3})_(?P<region>[A-Z]{2})-(?P<name>[^-/\\]+)-(?P<quality>x_low|low|medium|high)$"
)
NATURAL_RATE = 175  # words per minute that leave a voice at its own pace (the node's default rate)

# key: (licence, what it sounds like)
VOICES: dict[str, tuple[str, str]] = {
    "fr_FR-siwis-medium": ("CC-BY-4.0", "French, female"),
    "fr_FR-upmc-medium": ("CC-BY-SA-4.0", "French, female (Jessica)"),
    "fr_FR-tom-medium": ("AGPL-3.0", "French, male"),
    "fr_FR-mls-medium": ("CC-BY-4.0", "French, many speakers (the first)"),
    "en_US-ljspeech-medium": ("public domain", "US English, female"),
    "en_US-ljspeech-high": (
        "public domain",
        "US English, female, high quality (114 MB)",
    ),
    "en_US-joe-medium": ("CC0-1.0", "US English, male"),
    "en_US-kristin-medium": ("public domain", "US English, female"),
    "en_US-john-medium": ("public domain", "US English, male"),
    "en_US-norman-medium": ("public domain", "US English, male"),
    "en_US-kathleen-medium": ("CC0-1.0", "US English, female"),
    "en_US-sam-medium": ("Apache-2.0", "US English"),
    "en_GB-cori-high": (
        "public domain",
        "British English, female, high quality (114 MB)",
    ),
    "en_GB-alba-medium": ("CC-BY-4.0", "British English (Scottish), female"),
    "en_GB-northern_english_male-medium": (
        "CC-BY-SA-4.0",
        "British English (northern), male",
    ),
    "de_DE-thorsten-medium": ("CC0-1.0", "German, male"),
    "de_DE-kerstin-medium": ("CC0-1.0", "German, female"),
    "es_ES-davefx-medium": ("CC0-1.0", "Spanish (Spain), male"),
    "es_MX-ald-medium": ("Unlicense", "Spanish (Mexico), male"),
    "it_IT-paola-medium": ("CC0-1.0", "Italian, female"),
    "it_IT-serena-medium": ("CC-BY-4.0", "Italian, female"),
    "nl_NL-pim-medium": ("CC0-1.0", "Dutch, male"),
    "nl_BE-nathalie-medium": ("CC0-1.0", "Dutch (Flemish), female"),
    "pt_BR-faber-medium": ("CC0-1.0", "Brazilian Portuguese, male"),
    "pt_PT-tugão-medium": ("CC0-1.0", "European Portuguese, male"),
}

# the voice of a language when the node names none: language as `fr`, `fr-FR`, `fr_FR`, `en-gb`…
DEFAULTS: dict[str, str] = {
    "fr": "fr_FR-siwis-medium",
    "en": "en_US-ljspeech-medium",
    "en_us": "en_US-ljspeech-medium",
    "en_gb": "en_GB-alba-medium",
    "de": "de_DE-thorsten-medium",
    "es": "es_ES-davefx-medium",
    "es_mx": "es_MX-ald-medium",
    "it": "it_IT-paola-medium",
    "nl": "nl_NL-pim-medium",
    "nl_be": "nl_BE-nathalie-medium",
    "pt": "pt_BR-faber-medium",
    "pt_pt": "pt_PT-tugão-medium",
}
DEFAULT_VOICE = DEFAULTS["en"]

_lock = threading.Lock()  # one download at a time, and one load of each model
_loaded: dict[str, Any] = {}  # model path -> PiperVoice


def cache_dir() -> Path:
    """Where downloaded voices are kept: $WIREFLY_VOICE_CACHE, or the user's cache folder."""
    if os.environ.get("WIREFLY_VOICE_CACHE"):
        return Path(os.environ["WIREFLY_VOICE_CACHE"])
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "wirefly-voice" / "piper"


def voice_name(voice: str, language: str) -> str:
    """The Piper voice to use: `voice` if given, else the default voice of `language` (English without one)."""
    voice = voice.strip()
    if voice:
        return voice
    lang = language.strip().replace("-", "_").lower()
    if not lang:
        return DEFAULT_VOICE
    if lang in DEFAULTS:
        return DEFAULTS[lang]
    if lang.split("_")[0] in DEFAULTS:
        return DEFAULTS[lang.split("_")[0]]
    raise ValueError(f"no Piper voice for language {language!r}: name one in Voice (see the node's help)")


def model_path(voice: str) -> Path:
    """The model of a voice: a `.onnx` file given by its path, or a catalogue voice in the cache folder."""
    if voice.endswith(".onnx"):
        path = Path(voice).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Piper voice file not found: {path}")
        return path
    if not NAME_RE.match(voice):
        raise ValueError(
            f"{voice!r} is not a Piper voice: give a name like fr_FR-siwis-medium, or the path of a .onnx file"
        )
    return cache_dir() / f"{voice}.onnx"


def is_downloaded(voice: str) -> bool:
    path = model_path(voice)
    return path.is_file() and Path(f"{path}.json").is_file()


def _url(voice: str, extension: str) -> str:
    m = NAME_RE.match(voice)
    assert m is not None
    code = f"{m['family']}_{m['region']}"
    return f"{BASE_URL}/{m['family']}/{code}/{m['name']}/{m['quality']}/{voice}{extension}"


def _fetch(client: httpx.Client, url: str, path: Path) -> None:
    """Downloads to `<path>.part`, then renames: a cut download never looks complete."""
    part = path.with_name(path.name + ".part")
    try:
        with client.stream("GET", url) as response:
            if response.status_code == 404:
                raise ValueError(
                    f"no Piper voice {path.name.split('.onnx')[0]!r} in the catalogue (rhasspy/piper-voices)"
                )
            response.raise_for_status()
            expected = int(response.headers.get("Content-Length") or 0)
            with part.open("wb") as out:
                for chunk in response.iter_bytes(1 << 20):
                    out.write(chunk)
        if expected and part.stat().st_size != expected:
            raise OSError(f"download of {path.name} cut short ({part.stat().st_size} of {expected} bytes)")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def download(voice: str, timeout: float = 30, client: httpx.Client | None = None) -> Path:
    """Downloads a catalogue voice (model and its config) unless it is already there; returns the model path.

    `timeout`: seconds without receiving anything before giving up (a stalled download fails, never hangs).
    """
    path = model_path(voice)
    if voice.endswith(".onnx"):
        return path
    with _lock:
        if not is_downloaded(voice):
            path.parent.mkdir(parents=True, exist_ok=True)
            own = client is None
            http = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(timeout, connect=15))
            try:
                _fetch(http, _url(voice, ".onnx.json"), Path(f"{path}.json"))
                _fetch(http, _url(voice, ".onnx"), path)
            finally:
                if own:
                    http.close()
    return path


def load(path: Path) -> Any:
    """The PiperVoice of a model file, loaded once per process."""
    key = str(path)
    with _lock:
        if key not in _loaded:
            piper = voice_import("piper_tts")
            _loaded[key] = piper.PiperVoice.load(path)
        return _loaded[key]


def synthesize(voice: Any, text: str, rate: int) -> bytes:
    """WAV bytes of `text` said by a loaded voice; `rate` in words per minute, 175 being the voice's own pace."""
    piper = voice_import("piper_tts")
    config = piper.SynthesisConfig(length_scale=NATURAL_RATE / rate)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        voice.synthesize_wav(text, wav, syn_config=config)
    return out.getvalue()

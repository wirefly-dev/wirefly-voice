"""Piper voices: which voice speaks, their download, the Text to speech node with provider piper."""

from __future__ import annotations

import io
import os
import threading
import wave
from pathlib import Path

import httpx
import pytest
from wirefly.testing import NodeHarness

import voice_nodes
from voice_nodes import TextToSpeech
from wirefly_voice import piper

# ---------------------------------------------------------------- which voice


@pytest.mark.parametrize(
    "voice, language, expected",
    [
        (
            "fr_FR-tom-medium",
            "en",
            "fr_FR-tom-medium",
        ),  # a voice wins over the language
        ("  fr_FR-tom-medium ", "", "fr_FR-tom-medium"),
        ("", "", "en_US-ljspeech-medium"),
        ("", "fr", "fr_FR-siwis-medium"),
        ("", "fr-FR", "fr_FR-siwis-medium"),
        ("", "fr_CA", "fr_FR-siwis-medium"),  # no Canadian voice: the language's
        ("", "FR", "fr_FR-siwis-medium"),
        ("", "en-gb", "en_GB-alba-medium"),
        ("", "en_GB", "en_GB-alba-medium"),
        ("", "en-us", "en_US-ljspeech-medium"),
        ("", "pt-PT", "pt_PT-tugão-medium"),
        ("", "pt", "pt_BR-faber-medium"),
        ("", "de", "de_DE-thorsten-medium"),
    ],
)
def test_voice_name(voice: str, language: str, expected: str) -> None:
    assert piper.voice_name(voice, language) == expected


def test_voice_name_unknown_language() -> None:
    with pytest.raises(ValueError, match="no Piper voice for language 'xx'"):
        piper.voice_name("", "xx")


def test_listed_voices_are_named_right_and_allow_any_use() -> None:
    for key, (licence, what) in piper.VOICES.items():
        assert piper.NAME_RE.match(key), key
        assert "NC" not in licence and "reserved" not in licence.lower() and what, key
    assert set(piper.DEFAULTS.values()) <= set(piper.VOICES)
    assert piper.DEFAULT_VOICE in piper.VOICES


def test_help_lists_every_voice_and_its_licence() -> None:
    doc = TextToSpeech.__doc__ or ""
    for key, (licence, _) in piper.VOICES.items():
        assert f"`{key}`" in doc and licence in doc
    assert "{voices}" not in doc
    assert TextToSpeech.Config.model_json_schema()["properties"]["voice"]["examples"] == list(piper.VOICES)


# ---------------------------------------------------------------- where it is


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("WIREFLY_VOICE_CACHE", str(tmp_path / "voices"))
    return tmp_path / "voices"


def test_model_path_in_the_cache(cache: Path) -> None:
    assert piper.model_path("fr_FR-siwis-medium") == cache / "fr_FR-siwis-medium.onnx"
    assert not piper.is_downloaded("fr_FR-siwis-medium")


@pytest.mark.parametrize(
    "platform, env, expected",
    [
        ("linux", {"XDG_CACHE_HOME": "/xdg"}, "/xdg/wirefly-voice/piper"),
        ("darwin", {}, "~/Library/Caches/wirefly-voice/piper"),
        ("win32", {"LOCALAPPDATA": "C:/Local"}, "C:/Local/wirefly-voice/piper"),
    ],
)
def test_cache_dir(monkeypatch: pytest.MonkeyPatch, platform: str, env: dict, expected: str) -> None:
    monkeypatch.delenv("WIREFLY_VOICE_CACHE", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(piper.sys, "platform", platform)
    assert piper.cache_dir() == Path(expected).expanduser()


def test_a_voice_file_of_your_own(tmp_path: Path) -> None:
    own = tmp_path / "my-voice.onnx"
    own.write_bytes(b"model")
    assert piper.model_path(str(own)) == own
    assert piper.download(str(own)) == own  # nothing to download
    with pytest.raises(FileNotFoundError, match="not found"):
        piper.model_path(str(tmp_path / "missing.onnx"))


@pytest.mark.parametrize(
    "name",
    [
        "en",
        "fr_FR-siwis",
        "fr-siwis-medium",
        "fr_FR-../../x-medium",
        "fr_FR-a/b-medium",
        "fr_FR-siwis-best",
    ],
)
def test_names_that_are_not_voices(cache: Path, name: str) -> None:
    with pytest.raises(ValueError, match="is not a Piper voice"):
        piper.model_path(name)


@pytest.mark.parametrize(
    "voice, url",
    [
        ("fr_FR-siwis-medium", "fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx"),
        (
            "en_GB-northern_english_male-medium",
            "en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx",
        ),
        ("pt_PT-tugão-medium", "pt/pt_PT/tugão/medium/pt_PT-tugão-medium.onnx"),
    ],
)
def test_catalogue_url(voice: str, url: str) -> None:
    assert piper._url(voice, ".onnx") == f"{piper.BASE_URL}/{url}"


# ---------------------------------------------------------------- download


def catalogue(files: dict[str, bytes], seen: list[str], short: bool = False) -> httpx.Client:
    """A Hugging Face that serves `files` (by file name), 404 otherwise; `short`: announces more than it sends."""

    def handle(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        seen.append(name)
        if name not in files:
            return httpx.Response(404)
        headers = {"Content-Length": str(len(files[name]) + (10 if short else 0))}
        return httpx.Response(200, headers=headers, content=files[name])

    return httpx.Client(transport=httpx.MockTransport(handle))


VOICE = "fr_FR-siwis-medium"
FILES = {f"{VOICE}.onnx": b"model" * 100, f"{VOICE}.onnx.json": b"{}"}


def test_download_once(cache: Path) -> None:
    seen: list[str] = []
    assert piper.download(VOICE, client=catalogue(FILES, seen)) == cache / f"{VOICE}.onnx"
    assert (cache / f"{VOICE}.onnx").read_bytes() == FILES[f"{VOICE}.onnx"]
    assert (cache / f"{VOICE}.onnx.json").read_bytes() == b"{}"
    assert piper.is_downloaded(VOICE)
    piper.download(VOICE, client=catalogue(FILES, seen))
    assert seen == [f"{VOICE}.onnx.json", f"{VOICE}.onnx"]  # not again
    assert sorted(p.name for p in cache.iterdir()) == [
        f"{VOICE}.onnx",
        f"{VOICE}.onnx.json",
    ]


def test_download_of_a_voice_not_in_the_catalogue(cache: Path) -> None:
    with pytest.raises(ValueError, match="no Piper voice 'fr_FR-nobody-medium' in the catalogue"):
        piper.download("fr_FR-nobody-medium", client=catalogue(FILES, []))
    assert list(cache.iterdir()) == []


def test_a_cut_download_leaves_nothing(cache: Path) -> None:
    with pytest.raises(OSError, match="cut short"):
        piper.download(VOICE, client=catalogue(FILES, [], short=True))
    assert list(cache.iterdir()) == []
    assert not piper.is_downloaded(VOICE)


def test_two_nodes_download_a_voice_once(cache: Path) -> None:
    seen: list[str] = []
    client = catalogue(FILES, seen)
    threads = [threading.Thread(target=piper.download, args=(VOICE,), kwargs={"client": client}) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == [f"{VOICE}.onnx.json", f"{VOICE}.onnx"]


# ---------------------------------------------------------------- the node


class FakePiper:
    """piper.download / load / synthesize, recorded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, downloaded: bool = False) -> None:
        self.calls: list[tuple] = []
        self.downloaded = downloaded
        monkeypatch.setattr(piper, "is_downloaded", lambda voice: self.downloaded)
        monkeypatch.setattr(piper, "download", self.download)
        monkeypatch.setattr(piper, "load", lambda path: ("model", path.name))
        monkeypatch.setattr(piper, "synthesize", self.synthesize)

    def download(self, voice: str) -> Path:
        self.calls.append(("download", voice))
        self.downloaded = True
        return Path(voice)

    def synthesize(self, model: tuple, text: str, rate: int) -> bytes:
        self.calls.append(("say", model[1], text, rate))
        return b"RIFF" + text.encode()


async def test_piper_is_the_default_and_downloads_the_voice_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakePiper(monkeypatch)
    h = NodeHarness(TextToSpeech, {"mode": "bytes", "language": "fr"})
    statuses: list[str] = []
    monkeypatch.setattr(h.node, "status", lambda color, text: statuses.append(text))
    await h.start()
    await h.input({"payload": "Bonjour", "topic": "t"})
    assert fake.calls == [
        ("download", "fr_FR-siwis-medium"),
        ("say", "fr_FR-siwis-medium.onnx", "Bonjour", 175),
    ]
    assert h.sent == [
        (
            0,
            {
                "payload": b"RIFFBonjour",
                "mime": "audio/wav",
                "topic": "t",
                "voice": "fr_FR-siwis-medium",
            },
        )
    ]
    assert "downloading the voice fr_FR-siwis-medium" in statuses and statuses[-1] == "7 characters"
    await h.input({"payload": "Encore"})
    assert [c[0] for c in fake.calls] == ["download", "say", "say"]  # downloaded once
    await h.stop()


async def test_piper_voice_and_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakePiper(monkeypatch, downloaded=True)
    h = NodeHarness(
        TextToSpeech,
        {"mode": "bytes", "voice": "fr_FR-tom-medium", "language": "en", "rate": 350},
    )
    await h.start()
    await h.input({"payload": "Salut"})
    await h.input({"payload": "Hello", "voice": "en_GB-cori-high"})  # msg.voice for this message
    assert fake.calls == [
        ("say", "fr_FR-tom-medium.onnx", "Salut", 350),
        ("say", "en_GB-cori-high.onnx", "Hello", 350),
    ]
    assert [m["voice"] for _, m in h.sent] == ["fr_FR-tom-medium", "en_GB-cori-high"]
    await h.stop()


async def test_piper_refuses_a_name_that_is_no_voice_before_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakePiper(monkeypatch)
    h = NodeHarness(TextToSpeech, {"mode": "bytes", "voice": "Thomas"})  # a macOS voice name
    await h.start()
    with pytest.raises(ValueError, match="'Thomas' is not a Piper voice"):
        await h.input({"payload": "Bonjour"})
    assert fake.calls == [] and h.sent == []
    await h.stop()


async def test_piper_unknown_language(monkeypatch: pytest.MonkeyPatch) -> None:
    FakePiper(monkeypatch)
    h = NodeHarness(TextToSpeech, {"mode": "bytes", "language": "tlh"})
    await h.start()
    with pytest.raises(ValueError, match="no Piper voice for language 'tlh'"):
        await h.input({"payload": "nuqneH"})
    await h.stop()


async def test_msg_voice_on_the_system_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple] = []

    async def fake_run(*cmd: str, **_: object):
        seen.append(cmd)
        Path(cmd[cmd.index("-w") + 1]).write_bytes(b"RIFF")
        return 0, b"", b""

    monkeypatch.setattr(voice_nodes.local_tts_command.__globals__["sys"], "platform", "linux")
    monkeypatch.setattr(
        voice_nodes.local_tts_command.__globals__["shutil"],
        "which",
        lambda name: f"/usr/bin/{name}",
    )
    monkeypatch.setattr(voice_nodes, "run", fake_run)
    h = NodeHarness(TextToSpeech, {"provider": "system", "mode": "bytes"})
    await h.start()
    await h.input({"payload": "Hallo", "voice": "de"})
    assert seen[0][-2:] == ("-v", "de") and h.sent[0][1]["voice"] == "de"
    await h.stop()


def test_flows_made_before_piper_keep_the_system_voice() -> None:
    assert TextToSpeech.Config.model_validate({"provider": "local"}).provider == "system"
    assert TextToSpeech.Config.model_validate({}).provider == "piper"


# ---------------------------------------------------------------- for real (downloads 63 MB the first time)


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("WIREFLY_OFFLINE") == "1", reason="needs Hugging Face")
def test_piper_speaks_for_real() -> None:
    voice = piper.load(piper.download("fr_FR-siwis-medium"))

    def info(data: bytes) -> tuple[int, int, int, float]:
        with wave.open(io.BytesIO(data), "rb") as w:
            return (
                w.getnchannels(),
                w.getsampwidth(),
                w.getframerate(),
                w.getnframes() / w.getframerate(),
            )

    text = "Bonjour tout le monde, il fait beau aujourd'hui."
    channels, width, rate, normal = info(piper.synthesize(voice, text, 175))
    assert (channels, width, rate) == (1, 2, 22050) and 1.5 < normal < 6
    fast = info(piper.synthesize(voice, text, 350))[3]
    assert fast < normal * 0.7

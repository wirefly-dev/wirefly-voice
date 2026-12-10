"""Wake word: the detector with pretend ears (the audio says which words it holds), the node, and Whisper for real."""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

np = pytest.importorskip("numpy")

from test_voice_nodes import FakeSoundDevice
from wirefly.testing import NodeHarness

import voice_nodes
from voice_nodes import WakeWord
from wirefly_voice import wake
from wirefly_voice.audio import wav_bytes
from wirefly_voice.wake import (
    CHUNK,
    COMMAND,
    END_SILENCE,
    MAX_UTTERANCE,
    PRE_ROLL,
    RATE,
    WAKE,
    Heard,
)

# Pretend speech: each utterance is a constant level, and the level says what was said.
SAID = {
    0.30: ("Ok Wirefly, allume la lumière.", Heard("ok wirefly", "Ok wirefly", 0.8)),
    0.35: ("Ok Wirefly.", Heard("ok wirefly", "Ok wirefly", 0.7)),
    0.40: ("Ferme les volets.", Heard("ok wirefly", "ok wirefly", 0.2)),
    0.45: ("Hey maison, quelle heure est-il ?", Heard("hey maison", "Hey maison", 0.9)),
    0.50: (
        "",
        Heard("ok wirefly", "ok wirefly", 0.1),
    ),  # a noise the VAD took for speech
}


class Ears:
    """What Whisper would say about the pretend speech; it counts what it was asked."""

    def __init__(self) -> None:
        self.scored: list[float] = []
        self.transcribed: list[tuple[float, str | None]] = []

    @staticmethod
    def level(samples: np.ndarray) -> float:
        return round(float(np.abs(samples).max()), 2)

    def score(self, samples: np.ndarray) -> Heard:
        self.scored.append(self.level(samples))
        return SAID[self.level(samples)][1]

    def transcribe(self, samples: np.ndarray, prefix: str | None) -> tuple[str, str]:
        self.transcribed.append((self.level(samples), prefix))
        text = SAID[self.level(samples)][0]
        if prefix and text.lower().startswith(prefix.lower()):
            text = prefix + text[len(prefix) :]  # Whisper writes the forced beginning as given
        return text, "fr"


def loud(chunk: np.ndarray) -> bool:
    return float(np.abs(chunk).max()) > 0.1


def audio(*parts: tuple[float, float]) -> np.ndarray:
    """(level, seconds) parts: level 0 is silence."""
    return np.concatenate([np.full(int(seconds * RATE), level, np.float32) for level, seconds in parts])


def detector(**kw: object) -> tuple[wake.Detector, Ears]:
    ears = Ears()
    return wake.Detector(ears, loud, **kw), ears


def run(d: wake.Detector, samples: np.ndarray) -> list[tuple[int, dict]]:
    return d.feed(samples) + d.finish()


# ------------------------------------------------------------------------- words


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ok, Wirefly !", "okwirefly"),
        ("Hé Maison", "hemaison"),
        ("Wi-Fi fly", "wififly"),
        ("…", ""),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert wake.normalize(text) == expected


def test_wake_words_setting() -> None:
    assert wake.parse_wake_words(" ok wirefly, hey maison ,, ") == [
        "ok wirefly",
        "hey maison",
    ]
    with pytest.raises(ValueError, match="at least one wake word"):
        wake.parse_wake_words(" , !")


@pytest.mark.parametrize(
    ("text", "said", "expected"),
    [
        ("Ok wirefly, allume la lumière.", "Ok wirefly", "allume la lumière"),
        ("ok wire-fly ferme les volets", "ok wirefly", "ferme les volets"),
        ("Ok Wirefly !", "Ok wirefly", ""),
        (
            "Ok, why fly? Turn on the light.",
            "ok wirefly",
            "Turn on the light",
        ),  # spelled another way
        ("", "ok wirefly", ""),
    ],
)
def test_after_wake(text: str, said: str, expected: str) -> None:
    assert wake.after_wake(text, said) == expected


# ---------------------------------------------------------------------- detector


def test_wake_word_and_command_in_one_breath() -> None:
    d, ears = detector()
    events = run(d, audio((0, 0.5), (0.30, 1.5), (0, 1)))
    assert [output for output, _ in events] == [WAKE, COMMAND]
    (_, woke), (_, command) = events
    said = "Ok wirefly, allume la lumière."
    at = pytest.approx(0.5 - PRE_ROLL * CHUNK / RATE, abs=0.1)
    assert woke == {
        "payload": "ok wirefly",
        "wake": "ok wirefly",
        "text": said,
        "score": 0.8,
        "language": "fr",
        "at": at,
    }
    assert command == {
        "payload": "allume la lumière",
        "command": "allume la lumière",
        "wake": "ok wirefly",
        "text": said,
        "language": "fr",
    }
    assert ears.transcribed == [(0.30, "Ok wirefly")]  # with the wake word as its forced beginning


def test_the_command_after_a_pause() -> None:
    d, ears = detector(timeout=3)
    events = run(d, audio((0.35, 1), (0, 2), (0.40, 1.2), (0, 1)))
    assert [(o, f["payload"]) for o, f in events] == [
        (WAKE, "ok wirefly"),
        (COMMAND, "Ferme les volets"),
    ]
    assert events[1][1]["text"] == "Ferme les volets."
    assert ears.scored == [0.35]  # the command is not searched for a wake word
    assert ears.transcribed == [
        (0.35, "Ok wirefly"),
        (0.40, None),
    ]  # nor spelled like one


def test_nothing_said_in_time_is_an_empty_command() -> None:
    d, _ = detector(timeout=2)
    events = d.feed(audio((0.35, 1), (0, 1.9)))
    assert [o for o, _ in events] == [WAKE] and d.waiting
    events = d.feed(audio((0, 0.4)))  # 2 s after the wake word: given up, without waiting for the end
    assert [(o, f["payload"], f["wake"]) for o, f in events] == [(COMMAND, "", "ok wirefly")]
    assert d.waiting is None
    assert d.feed(audio((0.40, 1), (0, 1))) == []  # too late: an ordinary sentence


def test_a_command_started_in_time_is_waited_for() -> None:
    d, _ = detector(timeout=1)
    events = run(d, audio((0.35, 1), (0, 0.9), (0.40, 3), (0, 1)))  # it starts in time and ends long after
    assert [(o, f["payload"]) for o, f in events] == [
        (WAKE, "ok wirefly"),
        (COMMAND, "Ferme les volets"),
    ]


def test_a_sentence_without_the_wake_word_sends_nothing() -> None:
    d, ears = detector()
    assert run(d, audio((0.40, 1.5), (0, 1), (0.40, 1), (0, 1))) == []
    assert ears.scored == [0.40, 0.40] and ears.transcribed == []
    assert (d.best, d.missed) == (0.2, 0.2)


def test_match_decides() -> None:
    d, _ = detector(min_score=0.85)
    assert run(d, audio((0.30, 1), (0, 1))) == []  # 0.8
    d, _ = detector(min_score=0.85)
    assert [o for o, _ in run(d, audio((0.45, 1), (0, 1)))] == [WAKE, COMMAND]  # 0.9


def test_without_a_command() -> None:
    d, ears = detector(command=False)
    events = run(d, audio((0.30, 1), (0, 1), (0.40, 1), (0, 1)))
    assert [(o, f["payload"], f["text"]) for o, f in events] == [(WAKE, "ok wirefly", "Ok wirefly, allume la lumière.")]
    assert d.waiting is None and ears.transcribed == [(0.30, "Ok wirefly")]


def test_several_wake_words() -> None:
    d, _ = detector()
    events = run(d, audio((0.45, 1.5), (0, 1)))
    assert [(o, f["payload"]) for o, f in events] == [
        (WAKE, "hey maison"),
        (COMMAND, "quelle heure est-il"),
    ]


def test_clicks_are_not_utterances() -> None:
    d, ears = detector()
    click = (0.30, 0.1)  # one chunk or two
    assert run(d, audio(click, (0, 1), click, (0, 1))) == []
    assert ears.scored == []


def test_a_noise_while_waiting_keeps_waiting() -> None:
    d, _ = detector(timeout=3)
    events = run(d, audio((0.35, 1), (0, 1), (0.50, 0.5), (0, 0.7), (0.40, 1), (0, 1)))
    assert [(o, f["payload"]) for o, f in events] == [
        (WAKE, "ok wirefly"),
        (COMMAND, "Ferme les volets"),
    ]


def test_the_end_of_the_audio_ends_the_utterance_and_the_wait() -> None:
    d, _ = detector()
    events = d.feed(audio((0.35, 1)))  # still speaking
    assert events == [] and d.speaking
    assert [(o, f["payload"]) for o, f in d.finish()] == [
        (WAKE, "ok wirefly"),
        (COMMAND, ""),
    ]


def test_any_chunk_size_gives_the_same_events() -> None:
    samples = audio((0, 0.3), (0.35, 1), (0, 1), (0.40, 1), (0, 1))
    whole, _ = detector()
    expected = run(whole, samples)
    pieces, _ = detector()
    events = [e for at in range(0, len(samples), 1000) for e in pieces.feed(samples[at : at + 1000])] + pieces.finish()
    assert events == expected and len(expected) == 2


def test_the_utterance_keeps_a_little_before_the_speech() -> None:
    seen: list[int] = []

    class Measure(Ears):
        def score(self, samples: np.ndarray) -> Heard:
            seen.append(len(samples))
            return super().score(samples[samples > 0.1])

    d = wake.Detector(Measure(), loud, command=False)
    run(d, audio((0, CHUNK * 5 / RATE), (0.35, CHUNK * 10 / RATE), (0, 1)))
    assert seen == [CHUNK * (PRE_ROLL + 10 + END_SILENCE)]


def test_an_utterance_that_does_not_end_is_cut() -> None:
    d, ears = detector(command=False)
    d.feed(audio((0.40, (MAX_UTTERANCE + 5) * CHUNK / RATE)))
    assert ears.scored == [0.40]


# -------------------------------------------------------------------------- node


@pytest.fixture
def ears(monkeypatch: pytest.MonkeyPatch) -> Ears:
    """The node's Whisper and VAD replaced by the pretend ones."""
    pretend = Ears()
    monkeypatch.setattr(voice_nodes.wake, "WhisperWake", lambda model, wakes, language: pretend)
    monkeypatch.setattr(voice_nodes.wake, "silero", lambda: loud)
    monkeypatch.setattr(WakeWord, "_model", lambda self: None)
    return pretend


def wav(*parts: tuple[float, float]) -> bytes:
    return wav_bytes(audio(*parts), RATE)


def test_wake_word_metadata() -> None:
    assert (WakeWord.type, WakeWord.outputs, WakeWord.output_labels) == (
        "voice-wake-word",
        2,
        ["wake", "command"],
    )
    assert WakeWord in voice_nodes.NODES
    config = WakeWord.Config()
    assert (
        config.wake_words,
        config.command,
        config.model,
        config.match,
        config.listen,
    ) == ("ok wirefly", True, "base", 0.5, True)


async def test_no_wake_word_fails_the_deploy() -> None:
    h = NodeHarness(WakeWord, {"wake_words": " , ", "listen": False})
    with pytest.raises(ValueError, match="at least one wake word"):
        await h.start()


async def test_a_recording_is_searched(ears: Ears) -> None:
    h = NodeHarness(WakeWord, {"listen": False})
    await h.start()
    assert h.status == {"color": "grey", "text": "not listening"}
    await h.input({"payload": wav((0, 0.5), (0.30, 1.5), (0, 1)), "topic": "kitchen"})
    assert [(o, m["payload"], m["topic"]) for o, m in h.sent] == [
        (WAKE, "ok wirefly", "kitchen"),
        (COMMAND, "allume la lumière", "kitchen"),
    ]
    assert h.status == {"color": "green", "text": "command: allume la lumière"}
    await h.stop()


async def test_a_recording_without_the_wake_word(ears: Ears) -> None:
    h = NodeHarness(WakeWord, {"listen": False})
    await h.start()
    await h.input({"payload": wav((0.40, 1), (0, 1))})
    assert h.sent == []
    assert h.status == {
        "color": "grey",
        "text": "no wake word in the recording (best score 0.2)",
    }
    await h.stop()


@pytest.mark.parametrize("payload", ["hello", 3, None, {"start": True}])
async def test_what_is_not_audio_nor_start_stop(ears: Ears, payload: object) -> None:
    h = NodeHarness(WakeWord, {"listen": False})
    await h.start()
    with pytest.raises(ValueError, match="send start, stop, or WAV audio"):
        await h.input({"payload": payload})
    await h.stop()


async def wait_for(check, seconds: float = 5) -> None:
    for _ in range(int(seconds / 0.02)):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out")


@pytest.fixture
def sd(monkeypatch: pytest.MonkeyPatch) -> FakeSoundDevice:
    fake = FakeSoundDevice(level=int(0.30 * 32768) + 1)  # someone says "Ok Wirefly, allume la lumière" without end
    fake.available = CHUNK
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake


async def test_start_and_stop_the_microphone(ears: Ears, sd: FakeSoundDevice) -> None:
    h = NodeHarness(WakeWord, {"listen": False, "microphone": "2"})
    await h.start()
    await h.input({"payload": " Start "})
    await wait_for(lambda: h.sent)
    [stream] = sd.inputs
    assert (
        stream["samplerate"],
        stream["channels"],
        stream["dtype"],
        stream["device"],
    ) == (RATE, 1, "int16", 2)
    assert h.sent[0][0] == WAKE and h.sent[0][1]["payload"] == "ok wirefly" and "_msgid" in h.sent[0][1]
    await h.input({"payload": "start"})  # already listening: one microphone
    await h.input({"payload": "stop"})
    await wait_for(lambda: stream["stream"].closed)
    assert h.status == {"color": "grey", "text": "not listening"}
    assert len(sd.inputs) == 1 and not h.rt.errors
    await h.stop()


async def test_listens_on_start_and_stops_with_the_flow(ears: Ears, sd: FakeSoundDevice) -> None:
    h = NodeHarness(WakeWord, {"command": False})
    await h.start()
    await wait_for(lambda: h.sent)
    assert {o for o, _ in h.sent} == {WAKE}
    await h.stop()
    await wait_for(lambda: sd.inputs[0]["stream"].closed)


async def test_a_microphone_that_fails_shows_it(ears: Ears, sd: FakeSoundDevice) -> None:
    def broken(stream: object) -> None:
        raise OSError("no input device")

    sd.on_open = broken
    h = NodeHarness(WakeWord, {})
    await h.start()
    await wait_for(lambda: h.rt.errors)
    [(_, error, _)] = h.rt.errors
    assert str(error) == "no input device"
    assert h.status == {"color": "red", "text": "the microphone stopped"}
    await h.stop()


async def test_a_model_that_does_not_load_can_be_started_again(
    ears: Ears, sd: FakeSoundDevice, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(self: WakeWord) -> None:
        raise RuntimeError("cannot download the model")

    monkeypatch.setattr(WakeWord, "_model", offline)
    h = NodeHarness(WakeWord, {})
    await h.start()
    await wait_for(lambda: h.rt.errors)
    assert str(h.rt.errors[0][1]) == "cannot download the model"
    assert h.status == {"color": "red", "text": "the microphone stopped"} and sd.inputs == []
    monkeypatch.setattr(WakeWord, "_model", lambda self: None)
    await h.input({"payload": "start"})  # not stuck "listening"
    await wait_for(lambda: h.sent)
    await h.stop()


# ---------------------------------------------------------------- Whisper for real


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("WIREFLY_OFFLINE") == "1", reason="needs Hugging Face")
async def test_wake_word_for_real() -> None:
    """Piper says it, Whisper hears it (downloads a voice and the base model the first time)."""
    from wirefly_voice import piper
    from wirefly_voice.audio import pcm_from_wav

    voice = piper.load(piper.download("en_US-ljspeech-medium"))

    def say(text: str) -> np.ndarray:
        pcm, _rate = pcm_from_wav(piper.synthesize(voice, text, 175))
        return pcm

    pause = np.zeros(22050, np.int16)
    recording = wav_bytes(
        np.concatenate(
            [
                pause,
                say("Hey Wirefly, turn on the kitchen light."),
                pause,
                say("The wire is too short."),
                pause,
            ]
        ),
        22050,
    )
    h = NodeHarness(WakeWord, {"wake_words": "hey wirefly", "language": "en", "listen": False})
    await h.start()
    await h.input({"payload": recording})
    assert [o for o, _ in h.sent] == [WAKE, COMMAND]
    assert h.sent[0][1]["score"] > 0.7
    assert "kitchen light" in h.sent[1][1]["command"].lower()
    await h.stop()

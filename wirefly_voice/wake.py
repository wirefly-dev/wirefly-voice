"""Wake word detection of the Wirefly voice pack: audio in, "wake" and "command" events out.

Audio goes through in chunks of 96 ms (float32 samples at 16 kHz, as Whisper takes them). A voice activity
detector (Silero, the one faster-whisper ships) cuts it into utterances. For each utterance Whisper says how
likely it is that it starts with a wake word: the words are aligned with the audio and each one gets the
probability Whisper gives it there, compared with the probability of the words Whisper hears there itself (so
that a muffled microphone lowers both, not the score). This does not depend on how Whisper would spell the
words (a French voice saying "Wirefly" is transcribed "ouïflé"). Then the utterance is transcribed with the
wake word as its forced beginning: what follows it is the command. A wake
word said alone waits for the command in the next utterance, if it starts within the command timeout.

The Detector knows nothing of microphones, nodes or Whisper: the Wake word node feeds it the microphone or a
recording and gives it a WhisperWake; tests give it whatever they like.
"""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Protocol

RATE = 16000
CHUNK = 512 * 3  # samples (96 ms): the VAD model takes windows of 512 samples
PRE_ROLL = 3  # chunks kept before speech starts: the first syllable is often quiet
END_SILENCE = 6  # chunks of silence (~0.6 s) that end an utterance
MIN_SPEECH = 3  # chunks of speech (~0.3 s) for an utterance to count: shorter is a knock, a click
MAX_UTTERANCE = int(15 * RATE / CHUNK)  # chunks: an utterance that does not end is cut after 15 s
SPEECH_PROBABILITY = 0.5
SCALE = 10.0  # score = 1 + margin / SCALE: the margin is in mean log-probability per word, 0 when Whisper hears the wake word itself

WAKE, COMMAND = 0, 1  # the Wake word node's outputs

Event = tuple[int, dict[str, Any]]  # (output, message fields)


def normalize(text: str) -> str:
    """Lower-case letters and digits only, accents dropped: how two spellings are compared."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if c.isascii() and c.isalnum())


def parse_wake_words(words: str) -> list[str]:
    """The wake words of the setting: comma-separated, at least one with letters or digits."""
    found = [w.strip() for w in words.split(",") if normalize(w)]
    if not found:
        raise ValueError("set at least one wake word (several are separated by commas)")
    return found


_EDGES = " \t\n,.;:!?¿¡…-–—'\"«»“”"


def clean_command(text: str) -> str:
    """The command without the punctuation and spaces around it."""
    return text.strip(_EDGES)


def after_wake(text: str, said: str) -> str:
    """What `text` says after the wake word `said` at its start (spelled, spaced or punctuated another way)."""
    target = normalize(said)
    if normalize(text).startswith(target):
        seen = ""
        for at, char in enumerate(text):
            seen += normalize(char)
            if len(seen) >= len(target):
                return clean_command(text[at + 1 :])
    # Whisper wrote the wake word another way: the words closest to it end it
    tokens = [(m.end(), normalize(m.group())) for m in re.finditer(r"\S+", text)]
    tokens = [(end, word) for end, word in tokens if word]
    best: tuple[float, int] | None = None
    for i in range(min(len(tokens), 3)):  # the wake word is at the start: a word or two before it at most
        heard = ""
        for j in range(i, min(len(tokens), i + len(said.split()) + 2)):
            heard += tokens[j][1]
            score = SequenceMatcher(None, heard, target, autojunk=False).ratio()
            if best is None or score > best[0]:
                best = (score, tokens[j][0])
    return clean_command(text[best[1] :]) if best else ""


@dataclass(frozen=True)
class Heard:
    wake: str  # the wake word as configured
    said: str  # how it was spelled for Whisper (its capitalisation)
    score: float  # 0 to 1


class Ears(Protocol):
    def score(self, samples: Any) -> Heard: ...
    def transcribe(self, samples: Any, prefix: str | None) -> tuple[str, str]: ...


def silero() -> Callable[[Any], bool]:
    """Whether a chunk holds speech, by the Silero model that faster-whisper ships (nothing to download)."""
    from faster_whisper.vad import get_vad_model

    model = get_vad_model()
    return lambda chunk: float(model(chunk).max()) >= SPEECH_PROBABILITY


class WhisperWake:
    """A faster-whisper model listening for the wake words: how sure it is, and what was said."""

    def __init__(self, model: Any, wakes: list[str], language: str = "") -> None:
        self.model, self.wakes, self.language = model, wakes, language
        self._tokenizers: dict[str, Any] = {}

    def _tokenizer(self, language: str) -> Any:
        if language not in self._tokenizers:
            from faster_whisper.tokenizer import Tokenizer

            self._tokenizers[language] = Tokenizer(self.model.hf_tokenizer, True, task="transcribe", language=language)
        return self._tokenizers[language]

    def score(self, samples: Any) -> Heard:
        """How much likelier the wake word is than what Whisper hears there itself (0 to 1)."""
        import numpy as np

        extractor = self.model.feature_extractor
        features = extractor(samples)
        frames = min(features.shape[-1], extractor.nb_max_frames)
        padded = np.zeros((features.shape[0], extractor.nb_max_frames), features.dtype)
        padded[:, :frames] = features[:, :frames]
        encoded = self.model.encode(padded)
        language = self.language or self.model.model.detect_language(encoded)[0][0][0].strip("<|>")
        tokenizer = self._tokenizer(language)
        start = [*tokenizer.sot_sequence, tokenizer.no_timestamps]

        def words(text: str) -> list[float]:
            """The mean log-probability of each word of `text`, aligned with the start of the utterance."""
            ids = tokenizer.encode(" " + text.strip())
            [result] = self.model.model.align(encoded, start, [ids], [frames])
            found: list[list[float]] = []
            for token, prob in zip(ids, result.text_token_probs, strict=True):
                if not found or tokenizer.decode([token]).startswith(" "):
                    found.append([])
                found[-1].append(float(np.log(max(prob, 1e-12))))
            return [sum(word) / len(word) for word in found]

        heard, _ = self._free(samples, language)
        best = Heard(self.wakes[0], self.wakes[0], 0.0)
        if not normalize(heard):
            return best  # Whisper hears no words: no wake word either
        for wake in self.wakes:
            for said in dict.fromkeys([wake, wake.capitalize(), wake.title()]):
                wake_words = words(said)
                own = words(heard)[: len(wake_words)]  # as many of the words Whisper hears there
                margin = sum(wake_words) / len(wake_words) - sum(own) / len(own)
                score = round(min(1.0, max(0.0, 1 + margin / SCALE)), 2)
                if score > best.score:
                    best = Heard(wake, said, score)
        return best

    def _free(self, samples: Any, language: str | None) -> tuple[str, str]:
        segments, info = self.model.transcribe(
            samples,
            language=language or None,
            beam_size=1,
            without_timestamps=True,
            condition_on_previous_text=False,
        )
        return "".join(segment.text for segment in segments).strip(), info.language

    def transcribe(self, samples: Any, prefix: str | None) -> tuple[str, str]:
        segments, info = self.model.transcribe(
            samples,
            language=self.language or None,
            prefix=prefix,
            without_timestamps=True,
            condition_on_previous_text=False,
        )
        return "".join(segment.text for segment in segments).strip(), info.language


class Detector:
    """Feed it audio, get the wake and command events: one detector per microphone or recording."""

    def __init__(
        self,
        ears: Ears,
        is_speech: Callable[[Any], bool],
        *,
        command: bool = True,
        timeout: float = 5.0,
        min_score: float = 0.5,
    ) -> None:
        import numpy as np

        self._np = np
        self._ears, self._is_speech = ears, is_speech
        self.command, self.timeout, self.min_score = command, timeout, min_score
        self._pending = np.zeros(0, np.float32)  # samples short of a chunk
        self._pos = 0  # samples analysed so far: the detector's clock
        self._before: deque[Any] = deque(maxlen=PRE_ROLL)
        self._utterance: list[Any] | None = None  # chunks of the utterance being said
        self._start = 0  # sample where it starts
        self._speech = self._silent = 0  # its chunks of speech, its trailing chunks of silence
        self.waiting: dict[str, Any] | None = None  # the wake word heard, while the command is awaited
        self.best = 0.0  # the best score of the utterances without a wake word, to tune Match
        self.missed: float | None = None  # the score of the last of them, None once shown

    @property
    def speaking(self) -> bool:
        return self._utterance is not None

    def feed(self, samples: Any) -> list[Event]:
        """float32 16 kHz samples, any length: the events of the utterances they end."""
        np = self._np
        data = np.concatenate([self._pending, np.asarray(samples, np.float32).reshape(-1)])
        events: list[Event] = []
        whole = len(data) // CHUNK * CHUNK
        for at in range(0, whole, CHUNK):
            events += self._chunk(data[at : at + CHUNK])
        self._pending = data[whole:]
        return events

    def finish(self) -> list[Event]:
        """End of the audio: the utterance in progress is complete, a command still awaited is empty."""
        events = self._end_utterance() if self.speaking else []
        if self.waiting is not None:
            events.append(self._command("", None))
        self._pending = self._np.zeros(0, self._np.float32)
        return events

    # ---- inside

    def _chunk(self, chunk: Any) -> list[Event]:
        start = self._pos
        self._pos += CHUNK
        speech = self._is_speech(chunk)
        events: list[Event] = []
        if self._utterance is None:
            if speech:
                self._utterance = [*self._before, chunk]
                self._start = start - CHUNK * len(self._before)
                self._speech, self._silent = 1, 0
            else:
                self._before.append(chunk)
        else:
            self._utterance.append(chunk)
            if speech:
                self._speech += 1
                self._silent = 0
            else:
                self._silent += 1
            if self._silent >= END_SILENCE or len(self._utterance) >= MAX_UTTERANCE:
                events += self._end_utterance()
        if self.waiting is not None and not self.speaking and self._pos / RATE - self.waiting["end"] > self.timeout:
            events.append(self._command("", None))  # nothing said in time
        return events

    def _end_utterance(self) -> list[Event]:
        chunks, self._utterance = self._utterance or [], None
        self._before.clear()
        if self._speech < MIN_SPEECH:
            return []
        samples = self._np.concatenate(chunks)
        start = self._start / RATE
        end = (
            self._start + CHUNK * (len(chunks) - self._silent)
        ) / RATE  # the end of the speech, not of the silence after

        if self.waiting is not None and start - self.waiting["end"] <= self.timeout:
            text, language = self._ears.transcribe(samples, None)
            if not normalize(text):
                return []  # a noise that the VAD took for speech: still waiting
            return [self._command(clean_command(text), {"text": text, "language": language})]

        heard = self._ears.score(samples)
        if heard.score < self.min_score:
            self.best = max(self.best, heard.score)
            self.missed = heard.score
            return []
        text, language = self._ears.transcribe(samples, heard.said)
        fields = {
            "payload": heard.wake,
            "wake": heard.wake,
            "text": text,
            "score": heard.score,
            "language": language,
            "at": round(start, 2),
        }
        events: list[Event] = [(WAKE, fields)]
        if self.command:
            self.waiting = {**fields, "end": end}
            if command := after_wake(text, heard.said):
                events.append(self._command(command, None))
        return events

    def _command(self, command: str, heard: dict[str, Any] | None) -> Event:
        """The command event; `heard` is the utterance of the command when it is not the wake word's."""
        wake, self.waiting = self.waiting or {}, None
        said = heard or wake
        return COMMAND, {
            "payload": command,
            "command": command,
            "wake": wake.get("wake"),
            "text": said.get("text", ""),
            "language": said.get("language", ""),
        }

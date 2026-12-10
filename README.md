# Wirefly — Voice

Voice nodes for Wirefly: record the microphone, keep the parts where someone speaks, turn speech into text
and text into speech, listen for a wake word ("Ok Wirefly, turn on the light"). Everything can run on your computer (Whisper, and Piper's natural voices or the system
voice); an OpenAI-compatible API can do the speech to text and the text to speech instead.

## Install

In Wirefly: **Manage palette** › **Install** › *From git*, give this repository's address,
`https://github.com/wirefly-dev/wirefly-voice` (a path to a local clone works too), then **Preview**. Wirefly
reads `wirefly-pack.toml` and shows every check it made: the Wirefly version it needs (0.8 or later), the node
file, the Python packages it installs (faster-whisper, piper-tts, numpy, sounddevice and what they need, about
410 MB the first time), and whether the system libraries below are found. Read the code, then **Install**. The nodes
appear in the palette's **Voice** category.

Two system libraries are yours to install, pip cannot:

- **PortAudio**, for the microphone and for playing audio: `sudo pacman -S portaudio` (Arch),
  `sudo apt install libportaudio2` (Debian, Ubuntu, Raspberry Pi OS). Included on macOS and Windows.
- **espeak-ng**, on Linux only, for the system voice (Text to speech, provider *system*): `sudo pacman -S
  espeak-ng`, `sudo apt install espeak-ng`. macOS uses `say`, Windows its own voices. Piper, the default
  voice, does not need it.

## Nodes

| Node | What it does |
|------|--------------|
| **Microphone** | records the microphone for N seconds; `payload` is mono 16-bit WAV bytes |
| **Voice activity** | splits a recording into spoken segments (output 1), or says nobody spoke (output 2) |
| **Speech to text** | transcribes WAV audio with Whisper on this computer, or a remote API |
| **Text to speech** | says `payload` with a Piper voice, the system voice or a remote API; plays it, sends the WAV on, or both |
| **Wake word** | listens to the microphone for words of your choice, then sends the command said after them |

- **Whisper** downloads its model the first time a Speech to text node uses it (`small` is about 500 MB,
  `tiny` 75 MB), then keeps it loaded. It runs on the CPU; **Local device** *cuda* runs on an NVIDIA GPU and
  needs the CUDA 12 cuBLAS and cuDNN libraries.
- **Piper** (the default voice of Text to speech) is a neural voice that runs on this computer. Choose it
  in **Voice** (a list of voices that allow any use, commercial included: the node's help gives each one's
  licence), or leave it empty for the voice of **Language** (`fr` → `fr_FR-siwis-medium`, `en` →
  `en_US-ljspeech-medium`…). Any voice of the [Piper catalogue](https://huggingface.co/rhasspy/piper-voices)
  works too, or the path of a `.onnx` voice file; `msg.voice` changes it for one message. A voice is
  downloaded the first time it speaks (60 to 115 MB), into `~/.cache/wirefly-voice/piper` (or
  `$WIREFLY_VOICE_CACHE`). Flows made before Piper, with *Provider* local, keep the system voice.
- **Wake word** listens without end and runs Whisper (`base` by default, 145 MB) on what sounds like
  speech, on this computer: nothing is sent on until it hears the wake word. Choose any words, in any
  language, nothing to train (two or three syllables are best); several are separated by commas. Whisper
  aligns the wake words with each utterance and scores them against what it hears there itself: **Match** sets how sure it must be (the
  status shows the score of what was not taken, to tune it). The command follows the wake word, in the same
  breath or after a pause shorter than **Command timeout**: output 1 sends when the wake word is heard,
  output 2 the command. `start` and `stop` turn the microphone on and off; WAV audio is searched instead.
  Nodes that use the same Whisper model share it.
- **Remote**: *Provider* remote posts to `<base URL>/audio/transcriptions` or `<base URL>/audio/speech`
  (OpenAI or any compatible server). The API key is kept out of the flow files, in the project's
  `secrets.yaml`.

## Example flow

`examples/voice.yaml` is a flow tab: an inject records 5 seconds, Voice activity keeps the spoken parts and
Speech to text shows what you said in a Debug node; another inject makes Wirefly say hello; a third starts
listening for "Ok Wirefly" and shows the command said after it.

After installing the pack, copy the file into the project's `flows/` folder and restart Wirefly:

```bash
cp examples/voice.yaml <project>/flows/
```

## Test flows

`examples/tests` is a Wirefly project that checks the nodes for real, with your microphone, speaker, Piper
(its French and US English default voices, 63 MB each), the system voice and Whisper tiny and base (75 and
145 MB), downloaded the first time. Each check is a small flow: an inject, the
nodes under test, a Function comparing the result with what is expected, and a light on the **Tests** page;
**All tests** turns green when the 35 checks pass. The Wake word checks search recordings
made with Piper, not the microphone. The speaker says "Bonjour tout le monde" once; the
microphone checks fail on a muted microphone (it records only zeros), and say so when the sound server does
not answer.

The **Try it** page is for a person: **Record 5 s** and speak (French) to read what you said, **Say** to hear
the voice, **Repeat after me** to hear what you said (Whisper small, 500 MB). The **Say:** buttons compare
the French voices: siwis, upmc, tom (each downloaded the first time it speaks) and the system voice.
**Listen for the wake word** turns the microphone on: say "Ok Wirefly" or "Hey maison" and a command, the page
shows what was heard and the command is said back.

After installing the pack, copy the project's files into yours (they replace its flows: use an empty project)
and restart Wirefly:

```bash
cp -r examples/tests/{flows,dashboard.yaml,wirefly.yaml} <project>/
```

## Troubleshooting

- **`sounddevice cannot load … (install PortAudio)`**: install PortAudio (see above).
- **The nodes are missing from the palette after an install**: the Python packages are still installing,
  or their install failed: **Manage palette** › **Packs** says why, with **Retry**.
- **`… cannot be imported: …`**: a Python package is installed but does not load (the message says why);
  remove the pack and install it again.
- **`local text to speech needs espeak-ng`**: install espeak-ng, or use Piper (provider *piper*).
- **`'…' is not a Piper voice`**: **Voice** holds a system voice name (`fr`, `Thomas`) while the provider is
  Piper: empty it, pick a voice of the list, or set the provider to *system*.
- **`the audio output does not answer` / `the microphone stopped`**: the sound server did not open or feed the
  device within a few seconds (a device gone, a stuck PipeWire): check the sound settings, then try again.
- **Nothing is recorded**: set **Device** to your microphone's name (or part of it) or its index.
- **The wake word is not heard**: set **Language**, lower **Match** a little (the status gives the score of
  what you said), or try the `small` model; a word Whisper does not know is best said clearly.

## Development

```bash
uv sync                 # Wirefly (../wirefly/backend, editable), faster-whisper, piper-tts, numpy, sounddevice, pytest
uv run wirefly pack check   # the checks Manage palette runs before installing: https://wirefly.dev/nodes/pack-checks/
uv run ruff check . && uv run ruff format --check .   # lint, as the CI
uv run pytest           # WIREFLY_OFFLINE=1 skips the install-as-a-pack test (it needs PyPI),
                        # WIREFLY_NO_AUDIO=1 the test flows (they need a microphone, a speaker, espeak-ng),
                        # WIREFLY_OFFLINE=1 also the Piper test that downloads a voice
```

CI (`.github/workflows/ci.yml`) runs ruff, `wirefly pack check --head` and the tests against the newest Wirefly
release on every push and every Monday; Actions › CI › Run workflow tests another Wirefly tag or branch.

The pack is what `wirefly-pack.toml` names: the node file at the root (`voice_nodes.py`), the package
`wirefly_voice/` (audio, Piper and wake word helpers, no node) and the Python dependencies. `pyproject.toml` and `tests/` are
for development only.

## License

GPL-3.0-or-later (see `LICENSE`): the pack uses Piper (piper-tts, GPL-3.0-or-later). Each Piper voice has
the licence of its recordings, given in the node's help. Wirefly itself is
Apache-2.0: the pack is installed next to it, not into it.

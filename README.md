# Wirefly — Voice

Voice nodes for Wirefly: record the microphone, keep the parts where someone speaks, turn speech into text
and text into speech. Everything can run on your computer (Whisper, the system voice); an OpenAI-compatible
API can do the speech to text and the text to speech instead.

## Install

In Wirefly: **Manage palette** › **Install** › *From git*, give this repository's address,
`https://github.com/wirefly-dev/wirefly-voice` (a path to a local clone works too), then **Preview**. Wirefly
reads `wirefly-pack.toml` and shows every check it made: the Wirefly version it needs (0.7 or later), the node
file, the Python packages it installs (faster-whisper, numpy, sounddevice and what they need, about 375 MB the
first time), and whether the system libraries below are found. Read the code, then **Install**. The nodes
appear in the palette's **Voice** category.

Two system libraries are yours to install, pip cannot:

- **PortAudio**, for the microphone and for playing audio: `sudo pacman -S portaudio` (Arch),
  `sudo apt install libportaudio2` (Debian, Ubuntu, Raspberry Pi OS). Included on macOS and Windows.
- **espeak-ng**, on Linux only, for local text to speech: `sudo pacman -S espeak-ng`,
  `sudo apt install espeak-ng`. macOS uses `say`, Windows its own voices.

## Nodes

| Node | What it does |
|------|--------------|
| **Microphone** | records the microphone for N seconds; `payload` is mono 16-bit WAV bytes |
| **Voice activity** | splits a recording into spoken segments (output 1), or says nobody spoke (output 2) |
| **Speech to text** | transcribes WAV audio with Whisper on this computer, or a remote API |
| **Text to speech** | says `payload` with the system voice or a remote API; plays it, sends the WAV on, or both |

- **Whisper** downloads its model the first time a Speech to text node uses it (`small` is about 500 MB,
  `tiny` 75 MB), then keeps it loaded. It runs on the CPU; **Local device** *cuda* runs on an NVIDIA GPU and
  needs the CUDA 12 cuBLAS and cuDNN libraries.
- **Remote**: *Provider* remote posts to `<base URL>/audio/transcriptions` or `<base URL>/audio/speech`
  (OpenAI or any compatible server). The API key is kept out of the flow files, in the project's
  `secrets.yaml`.

## Example flow

`examples/voice.yaml` is a flow tab: an inject records 5 seconds, Voice activity keeps the spoken parts and
Speech to text shows what you said in a Debug node; another inject makes Wirefly say hello.

After installing the pack, copy the file into the project's `flows/` folder and restart Wirefly:

```bash
cp examples/voice.yaml <project>/flows/
```

## Test flows

`examples/tests` is a Wirefly project that checks the nodes for real, with your microphone, speaker, the
system voice and Whisper tiny (75 MB, downloaded the first time). Each check is a small flow: an inject, the
nodes under test, a Function comparing the result with what is expected, and a light on the **Tests** page;
**All tests** turns green when the 22 checks pass. The speaker says "Bonjour tout le monde" once; the
microphone checks fail on a muted microphone (it records only zeros).

The **Try it** page is for a person: **Record 5 s** and speak (French) to read what you said, **Say** to hear
the voice, **Repeat after me** to hear what you said in the system voice (Whisper small, 500 MB).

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
- **`local text to speech needs espeak-ng`**: install espeak-ng, or use the remote provider.
- **Nothing is recorded**: set **Device** to your microphone's name (or part of it) or its index.

## Development

```bash
uv sync                 # Wirefly (../wirefly/backend, editable), faster-whisper, numpy, sounddevice, pytest
uv run pytest           # WIREFLY_OFFLINE=1 skips the install-as-a-pack test (it needs PyPI),
                        # WIREFLY_NO_AUDIO=1 the test flows (they need a microphone, a speaker, espeak-ng)
```

The pack is what `wirefly-pack.toml` names: the node file at the root (`voice_nodes.py`), the package
`wirefly_voice/` (audio helpers, no node) and the Python dependencies. `pyproject.toml` and `tests/` are
for development only.

## License

GPL-3.0-or-later (see `LICENSE`), so that the pack can use GPL voices such as Piper. Wirefly itself is
Apache-2.0: the pack is installed next to it, not into it.

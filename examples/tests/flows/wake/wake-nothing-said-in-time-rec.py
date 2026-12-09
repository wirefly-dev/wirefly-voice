import io
import wave


def pcm(data):
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getframerate(), w.readframes(w.getnframes())


def on_message(msg, send):
    """Strings spoken sentences together, with pauses: the recording the Wake word node searches.

    In: the script, {"say": [sentences], "voice": Piper voice, "pause": seconds}; each sentence goes to
    Text to speech (output 2) and comes back here as WAV bytes. Out (output 1): the whole recording.
    """
    if isinstance(msg["payload"], dict):
        script = msg["payload"]
        return [None, {**msg, "payload": script["say"][0], "then": script["say"][1:], "voice": script["voice"], "pause": script.get("pause", 1.0)}]
    rate, said = pcm(msg["payload"])
    silence = b"\0\0" * int(rate * msg["pause"])
    recorded = msg.get("recorded", silence) + said + silence
    if msg["then"]:
        return [None, {**msg, "payload": msg["then"][0], "then": msg["then"][1:], "recorded": recorded}]
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(recorded)
    rest = {k: v for k, v in msg.items() if k not in ("then", "recorded", "pause", "voice")}
    return {**rest, "payload": out.getvalue(), "mime": "audio/wav"}

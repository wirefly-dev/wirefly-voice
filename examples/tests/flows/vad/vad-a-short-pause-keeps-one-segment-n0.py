import io
import math
import struct
import wave

RATE = 16000


def wav(parts, channels=1):
    """WAV bytes from (milliseconds, loud) parts: a 440 Hz tone at about -6 dBFS, or digital silence."""
    frames = bytearray()
    for ms, loud in parts:
        for i in range(RATE * ms // 1000):
            value = int(16000 * math.sin(2 * math.pi * 440 * i / RATE)) if loud else 0
            frames += struct.pack("<h", value) * channels
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames))
    return out.getvalue()


def on_message(msg, send):
    msg["payload"] = wav([(200, False), (400, True), (150, False), (400, True), (200, False)])
    msg["mime"] = "audio/wav"
    return msg

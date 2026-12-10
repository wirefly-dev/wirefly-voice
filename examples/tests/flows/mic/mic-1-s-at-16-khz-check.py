import asyncio
import io
import wave

LABEL = 'Microphone · 1 s at 16 kHz'
SETTLE = 0.3  # seconds to wait after the first message, for the ones that follow


def wav_info(data):
    """(channels, sample width, sample rate, frames) of WAV bytes."""
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def verdict(msgs):
    errors = [m["error"]["message"] for m in msgs if "error" in m]  # the microphone or the speaker failed
    if errors:
        return False, errors
    import struct

    def recorded(m, rate, seconds):
        ch, width, r, n = wav_info(m["payload"])
        with wave.open(io.BytesIO(m["payload"]), "rb") as w:
            raw = w.readframes(n)
        tail = struct.unpack(f"<{len(raw) // 2}h", raw)[-n // 4:]  # a cut recording ends in digital zeros
        ok = (ch, width, r) == (1, 2, rate) and abs(n - rate * seconds) <= rate * 0.01 and any(tail)
        return ok, (ch, width, r, n, "sound at the end" if any(tail) else "zeros at the end")
    m = msgs[0]
    ok, shown = recorded(m, 16000, 1)
    return ok and len(msgs) == 1 and m["mime"] == "audio/wav" and m["sample_rate"] == 16000 and m["duration"] == 1, shown


async def decide(send):
    await asyncio.sleep(SETTLE)
    msgs = context.get("msgs")
    try:
        ok, shown = verdict(msgs)
    except Exception as exc:  # a message of the wrong shape fails the check
        ok, shown = False, f"{type(exc).__name__}: {exc}"
    ok = bool(ok)
    node.status("green" if ok else "red", "as expected" if ok else f"got {shown!r}"[:120])
    await send({"payload": shown, "ok": ok, "topic": LABEL})


def on_message(msg, send):
    msgs = context.get("msgs", []) + [msg]
    context.set("msgs", msgs)
    if len(msgs) == 1:
        context.set("task", asyncio.ensure_future(decide(send)))

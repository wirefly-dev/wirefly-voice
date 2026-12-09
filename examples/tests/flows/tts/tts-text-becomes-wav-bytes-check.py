import asyncio
import io
import wave

LABEL = 'Text to speech · Text becomes WAV bytes'
SETTLE = 0.3  # seconds to wait after the first message, for the ones that follow


def wav_info(data):
    """(channels, sample width, sample rate, frames) of WAV bytes."""
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def verdict(msgs):
    m = msgs[0]
    ch, width, rate, n = wav_info(m["payload"])
    shown = (m.get("mime"), ch, width, rate, round(n / rate, 2), m.get("topic"))
    return len(msgs) == 1 and shown[:3] == ("audio/wav", 1, 2) and n / rate > 0.5 and m["topic"] == "greeting", shown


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

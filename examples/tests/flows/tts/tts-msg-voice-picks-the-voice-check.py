import asyncio
import io
import wave

LABEL = 'Text to speech · msg.voice picks the voice'
SETTLE = 0.3  # seconds to wait after the first message, for the ones that follow


def wav_info(data):
    """(channels, sample width, sample rate, frames) of WAV bytes."""
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def verdict(msgs):
    m = msgs[0]
    return len(msgs) == 1 and m.get("voice") == "fr_FR-siwis-medium" and wav_info(m["payload"])[3] > 0, m.get("voice")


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

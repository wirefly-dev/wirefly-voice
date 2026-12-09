import asyncio
import io
import wave

LABEL = 'Voice activity · Speech is found'
SETTLE = 0.5  # seconds to wait after the first message, for the ones that follow


def wav_info(data):
    """(channels, sample width, sample rate, frames) of WAV bytes."""
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def verdict(msgs):
    ok = msgs and all(m["_out"] == 0 and m["voice"] == "speech" and m["segment_ms"] >= 200 and wav_info(m["payload"])[0] == 1 for m in msgs)
    return ok, [(m["_out"], m.get("voice"), m.get("start_ms"), m.get("segment_ms")) for m in msgs]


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

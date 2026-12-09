import asyncio

LABEL = 'Wake word · The command after a pause'
SETTLE = 0.5  # seconds to wait after the first message, for the ones that follow


def verdict(msgs):
    errors = [m["error"]["message"] for m in msgs if "error" in m]
    if errors:
        return False, errors[0]
    wakes = [m for m in msgs if "score" in m]  # output 1
    commands = [m for m in msgs if "command" in m]  # output 2
    shown = [m["payload"] for m in wakes + commands]
    return len(wakes) == 1 and len(commands) == 1 and "volets" in commands[0]["command"].lower() and commands[0]["text"] != wakes[0]["text"], shown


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

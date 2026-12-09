TOTAL = 22


def on_message(msg, send):
    """Counts the results of the checks (one per Light of the Tests page)."""
    results = context.get("results", {})
    results[msg["topic"]] = bool(msg.get("ok"))
    context.set("results", results)
    failed = sorted(k for k, ok in results.items() if not ok)
    passed = sum(results.values())
    ok = passed == TOTAL
    text = f"{passed}/{TOTAL} passed"
    if failed:
        text += " — failed: " + ", ".join(failed)
    elif len(results) < TOTAL:
        text += f" — {TOTAL - len(results)} waiting"
    node.status("green" if ok else ("red" if failed else "blue"), text[:120])
    return {"payload": text, "ok": ok, "topic": "All tests"}

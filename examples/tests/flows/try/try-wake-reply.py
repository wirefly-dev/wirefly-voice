def on_message(msg, send):
    """Says the command back (the microphone hears it too, but it holds no wake word)."""
    msg["payload"] = f"Tu as dit : {msg['command']}" if msg["command"] else "Je n'ai rien entendu."
    return msg

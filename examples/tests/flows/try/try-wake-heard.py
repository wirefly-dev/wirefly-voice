def on_message(msg, send):
    msg["payload"] = f"{msg['wake']} (score {msg['score']:g}) — heard: {msg['text']}"
    return msg

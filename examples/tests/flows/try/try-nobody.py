def on_message(msg, send):
    msg["payload"] = "(nobody spoke)"
    return msg

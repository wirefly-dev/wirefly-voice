def on_message(msg, send):
    msg["voice"] = "fr_FR-siwis-medium"  # this message, not the node's English
    return msg

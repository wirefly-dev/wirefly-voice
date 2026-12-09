def on_message(msg, send):
    msg["_out"] = 1  # which output of the node under test sent it
    return msg

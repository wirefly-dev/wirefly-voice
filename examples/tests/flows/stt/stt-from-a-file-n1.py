import os
import tempfile


def on_message(msg, send):
    """Writes the WAV to a file and sends its path instead of the bytes."""
    path = os.path.join(tempfile.gettempdir(), "wirefly-voice-test.wav")
    with open(path, "wb") as f:
        f.write(msg["payload"])
    msg["filename"] = path
    msg["payload"] = None
    return msg

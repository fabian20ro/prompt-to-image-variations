"""Wire examples for LM Studio, independent of production parsing."""
import json


def completion(*parts):
    return [b": heartbeat", b"", *(
        b"data: " + json.dumps({"choices": [{"text": part}]}).encode()
        for part in parts
    ), b"data: [DONE]"]

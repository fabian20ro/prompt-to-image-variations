"""Native LM Studio chat events, including non-answer output."""
import json


def completion(*parts):
    def data(event):
        return b"data: " + json.dumps(event).encode()

    reasoning = {"type": "reasoning", "content": "private reasoning"}
    message = {"type": "message", "content": "".join(parts)}
    return [
        b": heartbeat", b"", b"event: chat.start", data({"type": "chat.start"}),
        data({"type": "reasoning.delta", "content": reasoning["content"]}),
        *(data({"type": "message.delta", "content": part}) for part in parts),
        data({"type": "message.end"}),
        b"event: chat.end",
        data({"type": "chat.end", "result": {
            "output": [reasoning, message], "stats": {"total_output_tokens": 123},
        }}),
    ]

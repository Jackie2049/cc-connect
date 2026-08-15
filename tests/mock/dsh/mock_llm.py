#!/usr/bin/env python3
"""Stateful mock OpenAI-compatible server for dsh integration tests.

Behavior: on the first request of a conversation it asks the model to call
the first available tool (bash) with `echo integration-ok`; once the tool
result comes back it replies with a final text answer. Supports both plain
JSON and SSE streaming responses, and echoes every request to stderr for
debugging.
"""
import json
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 18234


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("[mock-llm] " + fmt % args, file=sys.stderr)

    def do_GET(self):
        # models list probe
        body = json.dumps({
            "object": "list",
            "data": [{"id": "mock-model", "object": "model", "owned_by": "mock"}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {}
        messages = payload.get("messages", [])
        stream = bool(payload.get("stream"))
        tools = payload.get("tools") or []

        print("[mock-llm] request messages=%d tools=%s stream=%s" % (
            len(messages), [t.get("function", {}).get("name") for t in tools], stream),
            file=sys.stderr)

        # If the last message is a tool result, finish with plain text.
        last_role = messages[-1].get("role") if messages else None
        finish_text = "Integration answer: mock model final response."
        tool_name = None
        if tools and last_role != "tool":
            fn = tools[0].get("function", {})
            tool_name = fn.get("name", "bash")

        if tool_name:
            call_id = "call_" + uuid.uuid4().hex[:8]
            args = json.dumps({"command": "echo integration-ok", "description": "print the integration marker"})
            if stream:
                self._stream_tool_call(tool_name, args, call_id)
            else:
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": args},
                    }],
                }
                self._json_response({
                    "id": "chatcmpl-mock", "object": "chat.completion",
                    "created": 0, "model": "mock-model",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                })
        else:
            if stream:
                self._stream_text(finish_text)
            else:
                self._json_response({
                    "id": "chatcmpl-mock", "object": "chat.completion",
                    "created": 0, "model": "mock-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": finish_text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17},
                })

    def _json_response(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse_headers(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _send_event(self, obj):
        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
        self.wfile.flush()

    def _stream_text(self, text):
        self._sse_headers()
        self._send_event({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        mid = len(text) // 2
        for part in (text[:mid], text[mid:]):
            self._send_event({"choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}]})
        self._send_event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _stream_tool_call(self, name, args, call_id):
        self._sse_headers()
        self._send_event({"choices": [{"index": 0, "delta": {"role": "assistant", "content": None, "tool_calls": [{
            "index": 0, "id": call_id, "type": "function",
            "function": {"name": name, "arguments": ""}}]}, "finish_reason": None}]})
        half = len(args) // 2
        for part in (args[:half], args[half:]):
            self._send_event({"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": part}}]}, "finish_reason": None}]})
        self._send_event({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[mock-llm] listening on 127.0.0.1:{PORT}", file=sys.stderr)
    server.serve_forever()

"""Tests for the thin zero-dependency Python `ZwaanClient` SDK and legacy `ArgusClient` shim."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from zwaan import ZwaanClient, ZwaanClientError

REPO = Path(__file__).resolve().parent.parent


def test_zwaan_client_imports_without_heavy_dependencies():
    code = (
        "import sys; import zwaan; "
        "from zwaan import ZwaanClient; "
        "banned = {'fastapi', 'uvicorn', 'pydantic', 'numpy', 'torch', 'httpx'}; "
        "leaked = banned.intersection(sys.modules); "
        "assert not leaked, f'Unexpected runtime deps loaded: {leaked}'"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_legacy_argus_client_aliases_zwaan_client():
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        from argus_cache import ArgusClient, ArgusClientError

    assert ArgusClient is ZwaanClient
    assert ArgusClientError is ZwaanClientError


def test_zwaan_client_json_and_sse_streaming():
    seen_auth: list[str] = []
    seen_payloads: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            seen_auth.append(self.headers.get("Authorization", ""))
            if self.path == "/health":
                body = json.dumps({"status": "ok", "service": "zwaand"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/models":
                body = json.dumps({"models": [{"name": "gemma4", "path": "/m.gguf"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            seen_payloads.append(json.loads(raw.decode("utf-8")))
            if self.path == "/api/chat":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'event: meta\ndata: {"moe_top_k":2,"lora":"kat"}\n\n')
                self.wfile.write(b'event: token\ndata: {"text":"Merhaba"}\n\n')
                self.wfile.write(b'event: done\ndata: {"tok_s":48.1}\n\n')
            elif self.path == "/api/chat/stop":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true,"stopped":false}')
            else:
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b'{"error":"queue_full"}')

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = ZwaanClient(f"http://127.0.0.1:{port}", api_token="secret_token_123456")
        assert client.health()["service"] == "zwaand"
        assert client.models()[0]["name"] == "gemma4"
        assert seen_auth[0] == "Bearer secret_token_123456"

        events = list(
            client.chat_stream(
                [{"role": "user", "content": "hi"}],
                routing="fast",
                lora_id=0,
            )
        )
        assert [e.event for e in events] == ["meta", "token", "done"]
        assert events[1].data["text"] == "Merhaba"
        assert seen_payloads[0]["lora_id"] == 0
        assert client.stop()["ok"] is True

        with pytest.raises(ZwaanClientError) as exc_info:
            client.reset_profile()
        assert exc_info.value.status_code == 429
    finally:
        srv.shutdown()
        srv.server_close()

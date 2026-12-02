"""Tests for VoC dynamic-K router, Gemma 4 launch flags, and bare Ollama-style WebUI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi.testclient import TestClient

from argus_cache.adapters.llama_server import (
    llama_server_command,
    plan_mmproj_cpu_fallback,
)
from argus_cache.voc import VoCGate, build_layer_k_profile
from argus_cache.webui.server import create_app


def _make_linear_voc(tmp_path: Path) -> Path:
    w = np.zeros(8, dtype=np.float32)
    w[0] = 10.0
    np.savez(tmp_path / "voc_gate_q40.npz", linear_w=w, linear_b=np.array([-5.0], dtype=np.float32))
    (tmp_path / "voc_calibration_q40.json").write_text(
        json.dumps({"tau_k4": -2.0, "tau_k8": 1.0, "use_logit": True}),
        encoding="utf-8",
    )
    return tmp_path


def test_voc_gate_linear_routing_and_layer_profile(tmp_path):
    vdir = _make_linear_voc(tmp_path)
    gate = VoCGate.from_dir(vdir)

    assert gate.is_linear is True
    assert gate.n_params == 9

    easy_h = np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    hard_h = np.array([2.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)

    assert gate.route(gate.predict(easy_h), think_k=4) == (2, False)
    assert gate.route(gate.predict(hard_h), think_k=4) == (4, True)
    assert gate.route(gate.predict(hard_h), think_k=8) == (8, True)

    profile = build_layer_k_profile(30, edge_k=4, mid_k=8)
    assert len(profile) == 30
    assert profile[0] == 4 and profile[15] == 8 and profile[-1] == 4


def test_llama_server_command_supports_kat_lora_voc_and_cpu_mmproj():
    cmd = llama_server_command(
        model_path="/models/gemma-4-26B_q4_0-it.gguf",
        port=8080,
        num_ctx=32768,
        lora_paths=["/models/gemma4_kat_v1.gguf"],
        mmproj="/models/mmproj-gemma-4-26B-BF16.gguf",
        no_mmproj_offload=True,
        embeddings=True,
        pooling="last",
        no_warmup=True,
        batch_size=512,
        ubatch_size=512,
        kv_offload=False,
    )
    assert cmd[cmd.index("--lora") + 1] == "/models/gemma4_kat_v1.gguf"
    assert cmd[cmd.index("--mmproj") + 1] == "/models/mmproj-gemma-4-26B-BF16.gguf"
    assert "--no-mmproj-offload" in cmd
    assert "--embeddings" in cmd
    assert cmd[cmd.index("--pooling") + 1] == "last"
    assert "--no-warmup" in cmd
    assert cmd[cmd.index("-b") + 1] == "512"
    assert "-nkvo" in cmd


def test_plan_mmproj_cpu_fallback_protects_4gb_gpu(tmp_path):
    from tests.test_adapters import _write_gguf_with_kv

    gguf = tmp_path / "gemma4-26b.gguf"
    swa = [True, True, True, True, True, False]
    tensors = [("token_embd.weight", 0), ("blk.0.attn_q.weight", 1800 * 1048576)]
    off = 3200 * 1048576
    for il in range(6):
        tensors.append((f"blk.{il}.ffn_gate_exps.weight", off))
        off += 450 * 1048576
    _write_gguf_with_kv(
        gguf,
        kv_entries=[
            ("general.architecture", 8, "gemma4"),
            ("gemma4.block_count", 4, 6),
            ("gemma4.attention.head_count_kv", 9, (4, [8, 8, 8, 8, 8, 2])),
            ("gemma4.attention.sliding_window_pattern", 9, (7, swa)),
            ("gemma4.attention.sliding_window", 4, 1024),
            ("gemma4.attention.key_length", 4, 512),
            ("gemma4.attention.value_length", 4, 512),
        ],
        tensors=tensors,
        file_size_mib=off // 1048576 + 10,
    )
    big_mmproj = tmp_path / "mmproj-gemma-4-26B-BF16.gguf"
    with big_mmproj.open("wb") as f:
        f.truncate(1200 * 1048576)

    # On 4 GB VRAM (3800 MiB free), offloading a 1.2 GiB BF16 mmproj would OOM -> keep in RAM.
    assert plan_mmproj_cpu_fallback(str(gguf), str(big_mmproj), free_vram_mib=3800.0, num_ctx=32768) is True
    # On 16 GB VRAM, it fits easily on GPU.
    assert plan_mmproj_cpu_fallback(str(gguf), str(big_mmproj), free_vram_mib=15000.0, num_ctx=32768) is False


def test_bare_webui_serves_page_health_and_auto_voc_stream(tmp_path, monkeypatch):
    vdir = _make_linear_voc(tmp_path)
    app = create_app(upstream_url="http://127.0.0.1:18999/v1", voc_dir=vdir)
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "ARGUS" in r_idx.text
    assert "routing-select" in r_idx.text

    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    # Mock upstream httpx.AsyncClient to test single-pass VoC preserve_kv + SSE streaming.
    sent_requests: List[Dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any = None, lines: List[str] | None = None):
            self.status_code = status_code
            self._payload = payload
            self._lines = lines or []

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, json: Any = None, **kwargs):
            sent_requests.append({"url": url, "json": json})
            if url.endswith("/apply-template"):
                return _FakeResp(200, {"prompt": "<|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"})
            if url.endswith("/embeddings"):
                return _FakeResp(200, [{"embedding": [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}])
            return _FakeResp(404, {})

        def stream(self, method: str, url: str, json: Any = None, **kwargs):
            sent_requests.append({"url": url, "json": json})
            lines = [
                'data: {"choices":[{"delta":{"content":"Merhaba!"}}]}',
                'data: {"choices":[{"delta":{}}],"timings":{"predicted_per_second":41.2,"prompt_per_second":310.0,"prompt_n":1,"cache_n":15,"predicted_n":2}}',
                "data: [DONE]",
            ]
            return _FakeResp(200, lines=lines)

    import argus_cache.webui.server as srv_mod

    monkeypatch.setattr(srv_mod.httpx, "AsyncClient", _FakeClient)

    r_chat = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "routing": "auto", "think_k": 4},
    )
    assert r_chat.status_code == 200
    body = r_chat.text
    assert "event: meta" in body
    assert '"moe_top_k": 2' in body
    assert '"kv_preserved": true' in body
    assert "Merhaba!" in body
    assert '"cached_n": 15' in body

    # Verify /apply-template received chat_template_kwargs (not ignored extra_context)
    tpl_req = next(r for r in sent_requests if r["url"].endswith("/apply-template"))
    assert tpl_req["json"]["chat_template_kwargs"] == {"enable_thinking": False}

    # Verify /embeddings received preserve_kv=True and moe_top_k=2
    emb_req = next(r for r in sent_requests if r["url"].endswith("/embeddings"))
    assert emb_req["json"]["preserve_kv"] is True
    assert emb_req["json"]["moe_top_k"] == 2

    # Verify /v1/chat/completions received moe_top_k=2 and enable_thinking=False
    cmpl_req = next(r for r in sent_requests if r["url"].endswith("/chat/completions"))
    assert cmpl_req["json"]["moe_top_k"] == 2
    assert cmpl_req["json"]["chat_template_kwargs"]["enable_thinking"] is False

    # Static assets serve cleanly
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_voc_gate_dim_mismatch_raises_and_webui_falls_back(tmp_path, monkeypatch):
    import pytest

    vdir = _make_linear_voc(tmp_path)  # dim=8
    gate = VoCGate.from_dir(vdir)
    with pytest.raises(ValueError, match="hidden dim mismatch"):
        gate.predict(np.ones(16, dtype=np.float32))

    # WebUI should fall back gracefully when a non-Gemma model returns a different embedding dim.
    app = create_app(upstream_url="http://127.0.0.1:18999/v1", voc_dir=vdir)
    client = TestClient(app)

    class _DimMismatchResp:
        def __init__(self, status_code: int, payload: Any = None, lines: List[str] | None = None):
            self.status_code = status_code
            self._payload = payload
            self._lines = lines or []

        def json(self):
            return self._payload

        def raise_for_status(self):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _DimMismatchClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, json: Any = None, **kwargs):
            if url.endswith("/apply-template"):
                return _DimMismatchResp(200, {"prompt": "hi"})
            if url.endswith("/embeddings"):
                return _DimMismatchResp(200, [{"embedding": [1.0] * 16}])
            return _DimMismatchResp(404, {})

        def stream(self, method: str, url: str, json: Any = None, **kwargs):
            return _DimMismatchResp(
                200,
                lines=['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"],
            )

    import argus_cache.webui.server as srv_mod

    monkeypatch.setattr(srv_mod.httpx, "AsyncClient", _DimMismatchClient)
    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}], "routing": "auto"})
    assert r.status_code == 200
    assert '"voc_fallback": true' in r.text
    assert '"moe_top_k": 0' in r.text
    assert "ok" in r.text

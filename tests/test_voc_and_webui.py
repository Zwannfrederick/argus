"""Tests for VoC dynamic-K router, Gemma 4 launch flags, and bare Ollama-style WebUI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi.testclient import TestClient

from argus_cache.adapters.llama_server import (
    discover_local_loras,
    llama_server_command,
    plan_mmproj_cpu_fallback,
    plan_multi_lora_scales,
    verify_lora_compatibility,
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

        async def get(self, url: str, **kwargs):
            if url.endswith("/lora-adapters"):
                return _FakeResp(200, [{"id": 0, "path": "/loras/gemma4_kat_v1.gguf", "scale": 1.0}])
            return _FakeResp(404, {})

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
    assert '"lora": "gemma4_kat_v1"' in body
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

        async def get(self, url: str, **kwargs):
            return _DimMismatchResp(200, [])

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


def _write_shaped_gguf(
    path: Path,
    kv_entries: List[tuple[str, int, Any]],
    tensors: List[tuple[str, tuple[int, ...], int]],
    total_bytes: int = 128 * 1024,
) -> None:
    import struct

    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries)))
    for k, vt, val in kv_entries:
        buf.extend(_s(k))
        buf.extend(struct.pack("<I", vt))
        if vt == 8:
            buf.extend(_s(str(val)))
        elif vt == 4:
            buf.extend(struct.pack("<I", int(val)))
        else:
            raise ValueError(f"unsupported vt={vt}")
    for name, dims, off in tensors:
        buf.extend(_s(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", 0, int(off)))
    if len(buf) < total_bytes:
        buf.extend(b"\x00" * (total_bytes - len(buf)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def test_verify_lora_compatibility_checks_arch_tensors_and_dims(tmp_path):
    base = tmp_path / "gemma4_26b.gguf"
    _write_shaped_gguf(
        base,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "model"), ("gemma4.block_count", 4, 30)],
        [("blk.0.attn_q.weight", (2816, 4096), 0), ("blk.0.ffn_gate.weight", (2816, 2112), 4096)],
    )

    good = tmp_path / "gemma4_kat_v1.gguf"
    _write_shaped_gguf(
        good,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")],
        [("blk.0.attn_q.weight.lora_a", (2816, 16), 0), ("blk.0.attn_q.weight.lora_b", (16, 4096), 4096)],
    )
    ok, reason = verify_lora_compatibility(good, base)
    assert ok is True and reason == "ok"

    # Same architecture ("gemma4") but wrong hidden dim (e.g. E4B 2560 vs 26B 2816) MUST fail!
    wrong_dim = tmp_path / "gemma4_e4b_lora.gguf"
    _write_shaped_gguf(
        wrong_dim,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")],
        [("blk.0.attn_q.weight.lora_a", (2560, 16), 0), ("blk.0.attn_q.weight.lora_b", (16, 4096), 4096)],
    )
    ok_d, reason_d = verify_lora_compatibility(wrong_dim, base)
    assert ok_d is False and "input dim mismatch" in reason_d

    # Missing base tensor MUST fail!
    missing_t = tmp_path / "gemma4_missing_layer.gguf"
    _write_shaped_gguf(
        missing_t,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")],
        [("blk.99.attn_q.weight.lora_a", (2816, 16), 0), ("blk.99.attn_q.weight.lora_b", (16, 4096), 4096)],
    )
    ok_m, reason_m = verify_lora_compatibility(missing_t, base)
    assert ok_m is False and "missing base tensor" in reason_m

    # Different architecture MUST fail!
    wrong_arch = tmp_path / "qwen_lora.gguf"
    _write_shaped_gguf(
        wrong_arch,
        [("general.architecture", 8, "qwen35moe"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")],
        [("blk.0.attn_q.weight.lora_a", (2816, 16), 0), ("blk.0.attn_q.weight.lora_b", (16, 4096), 4096)],
    )
    ok_a, reason_a = verify_lora_compatibility(wrong_arch, base)
    assert ok_a is False and "architecture mismatch" in reason_a

    # Base model itself is not a LoRA!
    ok_b, _ = verify_lora_compatibility(base, base)
    assert ok_b is False


def test_discover_and_plan_multi_lora_precedence_and_vram_cap(tmp_path, monkeypatch):
    monkeypatch.delenv("ARGUS_LORA_DIRS", raising=False)
    base = tmp_path / "base" / "gemma4_26b.gguf"
    _write_shaped_gguf(
        base,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "model"), ("gemma4.block_count", 4, 30)],
        [("blk.0.attn_q.weight", (2816, 4096), 0)],
        total_bytes=2 * 1024 * 1024,
    )

    def _mk_lora(rel: str, size_bytes: int = 256 * 1024) -> Path:
        p = tmp_path / rel
        _write_shaped_gguf(
            p,
            [("general.architecture", 8, "gemma4"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")],
            [("blk.0.attn_q.weight.lora_a", (2816, 16), 0), ("blk.0.attn_q.weight.lora_b", (16, 4096), 4096)],
            total_bytes=size_bytes,
        )
        return p

    rel_kat = _mk_lora("release/gemma4_kat_v1.gguf")
    _mk_lora("results/gemma4_kat_v1.gguf")  # duplicate stem; release/ must win
    res_hermes = _mk_lora("results/gemma4_hermes_v1.gguf")
    _mk_lora("results/gemma4_pc_vision_v1.gguf")
    _mk_lora("results/gemma4_coder_v1.gguf")
    _mk_lora("results/gemma4_fifth_v1.gguf")  # 5th adapter must be capped by max_adapters=4

    found = discover_local_loras(
        extra_dirs=[tmp_path / "release", tmp_path / "results"],
        base_model_path=base,
        max_adapters=4,
    )
    assert len(found) == 4
    assert found[0]["name"] == "gemma4_kat_v1"
    assert Path(found[0]["path"]) == rel_kat.resolve()
    assert len({item["name"] for item in found}) == 4

    # Auto-plan: KAT active (1.0), others standby (0.0), max 4
    planned = plan_multi_lora_scales(
        base,
        free_vram_mib=3800.0,
        extra_dirs=[tmp_path / "release", tmp_path / "results"],
        max_adapters=4,
    )
    assert len(planned) == 4
    assert planned[0] == (str(rel_kat.resolve()), 1.0)
    assert all(scale == 0.0 for _, scale in planned[1:])

    # Explicit config precedence MUST beat auto-discovery
    cfg_plan = plan_multi_lora_scales(
        base,
        free_vram_mib=3800.0,
        configured_lora_scales=[[str(res_hermes), 1.0], [str(rel_kat), 0.0]],
        extra_dirs=[tmp_path / "release", tmp_path / "results"],
    )
    assert cfg_plan == [(str(res_hermes.resolve()), 1.0), (str(rel_kat.resolve()), 0.0)]

    # Command builder emits --lora-scaled cleanly and falls back on colon paths
    cmd = llama_server_command(model_path=str(base), port=8080, lora_scales=cfg_plan)
    scaled_args = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--lora-scaled"]
    assert len(scaled_args) == 2
    assert scaled_args[0].endswith(":1") and scaled_args[1].endswith(":0")
    cmd_colon = llama_server_command(
        model_path=str(base), port=8080, lora_scales=[("/tmp/a:b/lora.gguf", 0.0)]
    )
    assert "--lora-init-without-apply" in cmd_colon


def test_webui_multi_lora_cassette_switch_and_per_request_isolation(tmp_path, monkeypatch):
    vdir = _make_linear_voc(tmp_path)
    app = create_app(upstream_url="http://127.0.0.1:18999/v1", voc_dir=vdir)
    client = TestClient(app)

    state = {
        "loras": [
            {"id": 0, "path": "/loras/gemma4_kat_v1.gguf", "scale": 1.0},
            {"id": 1, "path": "/loras/gemma4_hermes_v1.gguf", "scale": 0.0},
        ],
        "posted_chat": [],
    }

    class _Resp:
        def __init__(self, code: int, payload: Any = None, lines: List[str] | None = None):
            self.status_code = code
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

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, **kwargs):
            if url.endswith("/lora-adapters"):
                return _Resp(200, list(state["loras"]))
            return _Resp(404, {})

        async def post(self, url: str, json: Any = None, **kwargs):
            if url.endswith("/lora-adapters"):
                scale_map = {int(x["id"]): float(x["scale"]) for x in (json or [])}
                for item in state["loras"]:
                    item["scale"] = scale_map.get(int(item["id"]), 0.0)
                return _Resp(200, {"success": True})
            return _Resp(404, {})

        def stream(self, method: str, url: str, json: Any = None, **kwargs):
            state["posted_chat"].append(json)
            return _Resp(200, lines=['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"])

    import argus_cache.webui.server as srv_mod

    monkeypatch.setattr(srv_mod.httpx, "AsyncClient", _Client)

    # 1. Switch global cassette to Hermes (id=1)
    sw = client.post("/api/loras", json={"adapters": [{"id": 1, "scale": 1.0}]})
    assert sw.status_code == 200
    body_sw = sw.json()
    assert body_sw["ok"] is True
    assert body_sw["adapters"][1]["name"] == "gemma4_hermes_v1"
    assert body_sw["adapters"][1]["scale"] == 1.0
    assert body_sw["adapters"][0]["scale"] == 0.0

    # 2. Per-request lora_id=0 isolates request to KAT without mutating global Hermes
    r_iso = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "routing": "fast", "lora_id": 0},
    )
    assert r_iso.status_code == 200
    assert '"lora": "gemma4_kat_v1"' in r_iso.text
    assert state["posted_chat"][-1]["lora"] == [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}]
    assert state["loras"][1]["scale"] == 1.0  # global cassette untouched!

    # 3. Switch to Base ([])
    sw_base = client.post("/api/loras", json={"adapters": []})
    assert sw_base.status_code == 200
    assert all(a["scale"] == 0.0 for a in sw_base.json()["adapters"])


def test_webui_model_switch_preserves_auto_load_mode_and_vram_profile(tmp_path, monkeypatch):
    import argus_cache.webui.server as srv_mod

    cfg_file = tmp_path / "config.json"
    model_file = tmp_path / "gemma4.gguf"
    _write_shaped_gguf(
        model_file,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "model"), ("gemma4.block_count", 4, 2)],
        [("blk.0.attn_q.weight", (64, 64), 0)],
    )
    monkeypatch.setattr(srv_mod, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(srv_mod, "_read_vram_summary", lambda allow_wake=True: {"used_mib": 400, "total_mib": 4096})
    monkeypatch.setattr(srv_mod, "_restart_llm_backend", lambda port: None)

    class _OkResp:
        status_code = 200

        def json(self):
            return {"argus": {"p3_ready": True}}

    class _OkClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, **kwargs):
            return _OkResp()

    monkeypatch.setattr(srv_mod.httpx, "AsyncClient", _OkClient)

    app = create_app(upstream_url="http://127.0.0.1:18999/v1", voc_dir=tmp_path)
    client = TestClient(app)

    bad = client.post(
        "/api/models/switch",
        json={"model_path": str(model_file), "vram_profile": "invalid_mode"},
    )
    assert bad.status_code == 400

    ok = client.post(
        "/api/models/switch",
        json={"model_path": str(model_file), "vram_profile": "decode"},
    )
    assert ok.status_code == 200
    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved["load_mode"] == "auto"
    assert saved["vram_profile"] == "decode"

    rst = client.post("/api/profile/reset")
    assert rst.status_code == 200
    assert rst.json()["ok"] is True
    assert client.get("/static/markdown.js").status_code == 200


def test_dynamic_nvidia_pci_d3cold_skips_nvidia_smi_on_non_default_slot(tmp_path, monkeypatch):
    import argus_cache.webui.server as srv_mod

    pci_dev = tmp_path / "0000:65:00.0"
    (pci_dev / "power").mkdir(parents=True)
    (pci_dev / "vendor").write_text("0x10de\n", encoding="utf-8")
    (pci_dev / "class").write_text("0x030200\n", encoding="utf-8")
    (pci_dev / "power" / "runtime_status").write_text("suspended\n", encoding="utf-8")

    monkeypatch.setattr(srv_mod, "_PCI_DEVICES_DIR", tmp_path)

    def _forbid_run(*args, **kwargs):
        raise AssertionError("nvidia-smi must not run when discovered NVIDIA GPU is suspended")

    monkeypatch.setattr(srv_mod.subprocess, "run", _forbid_run)
    assert srv_mod._read_vram_summary(allow_wake=False) == {}


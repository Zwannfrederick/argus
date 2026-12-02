"""Verification suite for ARGUS v1.0 revamp (Phases 1 & 3):
slot persistence, Vision KV prefix stability, dynamic compaction, FTS5 BM25,
OCR fallback, read-only Python data sandbox, OS-native Hermes tools, honest search
fallback, OOM-proof -nkvo auto-tiering, and Hyprland Quick-Ask context builder.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from argus_cache.adapters.llama_server import (
    estimate_kv_offload_needed,
    llama_server_command,
)
from argus_cache.webui.compaction import should_auto_compact
from argus_cache.webui.doc_markdown import convert_file_to_markdown, html_to_markdown, query_sections
from argus_cache.webui.hermes_os import execute_os_context_tool
from argus_cache.webui.hermes_pc import PC_TOOL_NAMES, build_hermes_pc_schemas
from argus_cache.webui.permissions import PermissionBroker
from argus_cache.webui.research_tools import run_scientific_python
from argus_cache.webui.server import create_studio_app
from argus_cache.webui.slot_cache import (
    SlotCacheManager,
    compute_base_prefix_key,
    compute_model_fingerprint,
)
from argus_cache.webui.store import StudioStore
from argus_cache.webui.studio_models import match_mmproj_for_model, read_vram_summary
from argus_cache.webui.tools import ToolRunner
from argus_cache.webui.web_search import _parse_ddg_lite


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parent.parent / rel_path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 1. Slot Cache Manager ────────────────────────────────────────────────────


def test_slot_cache_lifecycle_quota_and_501_fallback(tmp_path):
    calls: List[tuple[str, str]] = []

    class FakeResp:
        def __init__(self, code: int, payload: Dict[str, Any]):
            self.status_code = code
            self._payload = payload
            self.content = json.dumps(payload).encode()

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, fail_code: int = 200):
            self.fail_code = fail_code

        async def post(self, url, *, params=None, json=None, timeout=None):
            action = (params or {}).get("action", "")
            fname = (json or {}).get("filename", "")
            calls.append((action, fname))
            if self.fail_code != 200:
                return FakeResp(self.fail_code, {})
            if action == "save":
                (tmp_path / fname).write_bytes(b"X" * 8192)
                return FakeResp(200, {"n_saved": 1500})
            if action == "restore":
                return FakeResp(200, {"n_restored": 1500})
            return FakeResp(404, {})

    async def _run():
        mgr = SlotCacheManager(slots_dir=tmp_path, max_bytes=64 * 1024 * 1024)
        fp = compute_model_fingerprint("/models/Inkling-2.gguf", 32768, True)
        bkey = compute_base_prefix_key("assistant", True, "auto", "auto", "mem")
        client = FakeClient()

        # First session is cold
        ev1 = await mgr.prepare_session(client, "http://127.0.0.1:8080/v1", session_id="s1", model_fp=fp, base_key=bkey, has_prior_msgs=False)
        assert ev1["status"] == "cold"

        # Save s1 -> seeds base prefix AND saves s1
        sv1 = await mgr.save_session(client, "http://127.0.0.1:8080/v1", session_id="s1", model_fp=fp, n_tokens=1500, base_key=bkey)
        assert sv1["status"] == "saved"
        assert (tmp_path / mgr.base_filename(bkey, fp)).is_file()
        assert (tmp_path / mgr.session_filename("s1", fp)).is_file()

        # Same session again -> hot (zero HTTP calls)
        before_calls = len(calls)
        ev_hot = await mgr.prepare_session(client, "http://127.0.0.1:8080/v1", session_id="s1", model_fp=fp, base_key=bkey, has_prior_msgs=True)
        assert ev_hot["status"] == "hot"
        assert len(calls) == before_calls

        # Brand new session s2 -> restores warm base prefix WITHOUT redundantly overwriting s1!
        calls_before_switch = len(calls)
        ev2 = await mgr.prepare_session(client, "http://127.0.0.1:8080/v1", session_id="s2", model_fp=fp, base_key=bkey, has_prior_msgs=False)
        assert ev2["status"] == "base_restored"
        assert calls[calls_before_switch:] == [("restore", mgr.base_filename(bkey, fp))]

        # Returning to s1 -> restores s1 session slot!
        ev3 = await mgr.prepare_session(client, "http://127.0.0.1:8080/v1", session_id="s1", model_fp=fp, base_key=bkey, has_prior_msgs=True)
        assert ev3["status"] == "session_restored"

        # Deleting s1 removes its slot file
        assert mgr.delete_session_slots("s1") == 1
        assert not (tmp_path / mgr.session_filename("s1", fp)).is_file()

        # Corrupt slot (500 on restore) gets auto-deleted
        bad_file = tmp_path / mgr.session_filename("s_bad", fp)
        bad_file.write_bytes(b"corrupt" * 1024)
        mgr_err = SlotCacheManager(slots_dir=tmp_path)
        await mgr_err.prepare_session(FakeClient(fail_code=500), "http://127.0.0.1:8080/v1", session_id="s_bad", model_fp=fp, base_key=bkey, has_prior_msgs=True)
        assert not bad_file.is_file()

        # 501 disables slot caching cleanly
        mgr_501 = SlotCacheManager(slots_dir=tmp_path)
        await mgr_501.save_session(FakeClient(fail_code=501), "http://127.0.0.1:8080/v1", session_id="s3", model_fp=fp, n_tokens=500)
        assert mgr_501.supported is False

    asyncio.run(_run())


# ── 2. Dynamic Context-Aware Compaction ──────────────────────────────────────


def test_dynamic_auto_compact_respects_context_length():
    # 18 short messages (~500 tokens total): triggers legacy threshold (ctx=None),
    # but does NOT prematurely compact on a 64K context window!
    sess = {
        "auto_compact": 1,
        "compacted_until_msg_id": 0,
        "messages": [
            {"id": i + 1, "role": "user" if i % 2 == 0 else "assistant", "content": f"Kısa mesaj #{i}"}
            for i in range(18)
        ],
    }
    assert should_auto_compact(sess) is True
    assert should_auto_compact(sess, context_length=65536) is False

    # Huge payload exceeding 72% of 32K (~23.5K tokens ~94K chars) DOES trigger!
    big_sess = {
        "auto_compact": 1,
        "compacted_until_msg_id": 0,
        "messages": [
            {"id": i + 1, "role": "user" if i % 2 == 0 else "assistant", "content": "X" * 12000}
            for i in range(10)
        ],
    }
    assert should_auto_compact(big_sess, context_length=32768) is True


# ── 3. Studio Models: D3cold Guard & Generalized mmproj Matcher ───────────────


def test_studio_read_vram_summary_respects_d3cold_sleep(tmp_path, monkeypatch):
    from argus_cache.webui import studio_models

    power_file = tmp_path / "runtime_status"
    power_file.write_text("suspended\n")
    monkeypatch.setattr(studio_models, "_DGPU_RUNTIME_STATUS", power_file)
    monkeypatch.setattr(
        studio_models.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("nvidia-smi must not wake sleeping dGPU")),
    )
    assert read_vram_summary(allow_wake=False) == {}


def test_generalized_mmproj_matcher_finds_nested_and_token_overlap(tmp_path):
    sub = tmp_path / "mmproj-custom"
    sub.mkdir()
    mm_q8 = sub / "mmproj-Llama-4-Scout-Q8_0.gguf"
    mm_f16 = sub / "mmproj-Llama-4-Scout-F16.gguf"
    mm_q8.write_bytes(b"q8")
    mm_f16.write_bytes(b"f16")

    model = tmp_path / "Llama-4-Scout-17B-Q4_K_M.gguf"
    model.write_bytes(b"m")
    matched = match_mmproj_for_model(model)
    assert matched == str(mm_q8)


# ── 4. SQLite FTS5 BM25 + Turkish Folding + Study Progress Persistence ──────


def test_store_fts5_bm25_turkish_and_cross_session_search(tmp_path):
    store = StudioStore(tmp_path / "studio")
    s1 = store.create_session(title="GPU Notları")
    s2 = store.create_session(title="Felsefe Dersleri")
    store.add_message(s1["id"], role="user", content="Öğrenme oranı ve şişirme sorunu için çözüm bulduk.")
    store.add_message(s1["id"], role="assistant", content="CUDA çekirdek hızlandırması uygulandı.")
    store.add_message(s2["id"], role="user", content="İdeal gaz yasası ve yüksek basınç davranışı.")

    # ASCII-folded query finds Turkish diacritics
    hits = store.search_messages(s1["id"], query="ogrenme sisirme")
    assert len(hits) == 1
    assert "Öğrenme oranı" in hits[0]["content"]

    # Cross-session search finds across both sessions
    all_hits = store.search_all_sessions("basinc")
    assert len(all_hits) == 1
    assert all_hits[0]["session_title"] == "Felsefe Dersleri"

    # Study progress persists through REST API
    app = create_studio_app(storage_dir=tmp_path / "studio2", upstream_url="http://127.0.0.1:9/v1")
    client = TestClient(app)
    created = client.post("/api/sessions", json={"title": "Etüt"}).json()
    prog = {"quiz_answers": {"q1": 2}, "deck_mastery": {"c1": "known"}}
    patched = client.patch(f"/api/sessions/{created['id']}", json={"study_progress": prog}).json()
    assert patched["study_progress"] == prog
    fetched = client.get(f"/api/sessions/{created['id']}").json()
    assert fetched["study_progress"] == prog


# ── 5. Doc Markdown: BM25, Main-Article Extraction & Scanned PDF OCR ────────


def test_doc_markdown_bm25_and_article_extraction_and_ocr_fallback(tmp_path, monkeypatch):
    # BM25 ranks rare high-IDF section above repeated boilerplate
    sections = [
        {"index": 1, "title": "Giriş", "content": "Sistem genel özeti ve veri veri veri veri."},
        {"index": 2, "title": "Ölçümler", "content": "Şifreleme protokolü ve çekirdek gecikmesi 1.2 ms."},
    ]
    res = query_sections(sections, query="sifreleme cekirdek")
    assert "Ölçümler" in res

    # HTML article extraction skips sidebar/nav noise
    big_article = "Bu makale önemli bilimsel deney sonuçlarını ve uzun analizleri içerir. " * 10
    raw_html = (
        f"<html><body><nav>Menü Link 1 Menü Link 2</nav>"
        f"<article><h1>Ana Makale</h1><p>{big_article}</p></article>"
        f"<footer>Telif 2026</footer></body></html>"
    )
    md = html_to_markdown(raw_html)
    assert "Ana Makale" in md
    assert "Menü Link 1" not in md

    # Scanned PDF OCR fallback triggers when pdftotext returns empty text
    fake_pdf = tmp_path / "scanned.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    from argus_cache.webui import doc_markdown

    monkeypatch.setattr(doc_markdown.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    def _fake_run(cmd, **kw):
        class R:
            returncode = 0
            stdout = ""
            stderr = ""

        if "pdftotext" in cmd[0]:
            R.stdout = "   "  # scanned PDF -> empty text layer
            return R()
        if "pdftoppm" in cmd[0]:
            prefix = Path(cmd[-1])
            Path(f"{prefix}-1.png").write_bytes(b"PNG")
            return R()
        if "tesseract" in cmd[0]:
            R.stdout = "Taranmış belgeden OCR ile okunan formül E=mc2"
            return R()
        return R()

    monkeypatch.setattr(doc_markdown.subprocess, "run", _fake_run)
    conv = convert_file_to_markdown(fake_pdf)
    assert conv.fmt == "pdf"
    assert "E=mc2" in conv.markdown


# ── 6. Python Sandbox Read-Only Session File Analysis ───────────────────────


def test_python_sandbox_reads_session_files_while_blocking_os_and_open():
    csv_text = "sehir,sicaklik\nAnkara,12\nIzmir,22\nIstanbul,18\n"
    out = run_scientific_python(
        "import csv, statistics\n"
        "assert 'veriler.csv' in list_session_files()\n"
        "rows = list(csv.DictReader(read_session_file('veriler.csv').splitlines()))\n"
        "round(statistics.mean(float(r['sicaklik']) for r in rows), 2)\n",
        session_files={"veriler.csv": csv_text},
    )
    assert out.startswith("✓")
    assert "17.33" in out

    # Security boundary remains 100% intact even with session_files enabled
    blocked_open = run_scientific_python("open('/etc/passwd').read()", session_files={"veriler.csv": csv_text})
    assert "Güvenlik sınırı" in blocked_open
    blocked_os = run_scientific_python("import os\nos.listdir('.')", session_files={"veriler.csv": csv_text})
    assert "Güvenlik sınırı" in blocked_os


# ── 7. Hermes OS-Native Fast Tool (<50ms, Zero Vision) ─────────────────────


def test_hermes_os_context_tool_active_and_media(monkeypatch):
    from argus_cache.webui import hermes_os

    assert "pc_system_context" in PC_TOOL_NAMES
    schema_names = [s["function"]["name"] for s in build_hermes_pc_schemas(vision_enabled=True)]
    assert "pc_system_context" in schema_names

    monkeypatch.setattr(
        hermes_os,
        "hypr_json",
        lambda args: {"class": "kitty", "title": "vim main.py", "workspace": {"id": 2}, "pid": 4242},
    )
    monkeypatch.setattr(
        hermes_os,
        "read_clipboard",
        lambda primary=False, max_chars=4000: "NullPointerException" if primary else "copied snippet",
    )
    res = execute_os_context_tool({"action": "active"})
    assert "kitty" in res and "vim main.py" in res
    assert "NullPointerException" in res
    assert "copied snippet" in res


# ── 8. Web Search: DDG Lite Parser & Transparent Wikipedia Fallback Warning ─


def test_web_search_ddg_lite_and_transparent_wikipedia_notice(tmp_path, monkeypatch):
    lite_html = (
        '<a class="result-link" href="https://example.org/arch">Arch Wiki</a>'
        '<td class="result-snippet">Hızlı paket yönetimi rehberi</td>'
    )
    parsed = _parse_ddg_lite(lite_html, 5)
    assert len(parsed) == 1
    assert parsed[0]["source"] == "ddg_lite"
    assert parsed[0]["url"] == "https://example.org/arch"

    from argus_cache.webui import tools as tools_mod

    async def _fake_wiki_only(query: str, max_results: int = 5):
        return [{
            "title": "Termodinamik (TR Wikipedia)",
            "url": "https://tr.wikipedia.org/wiki/Termodinamik",
            "snippet": "Isı ve enerji bilimi",
            "domain": "tr.wikipedia.org",
            "source": "wikipedia_fallback",
        }]

    monkeypatch.setattr(tools_mod, "web_search", _fake_wiki_only)
    store = StudioStore(tmp_path / "studio")
    sess = store.create_session()
    runner = ToolRunner(
        store=store,
        broker=PermissionBroker(store.notes_dir),
        session_id=sess["id"],
        workspace_dir="",
        emit_event=lambda _e, _d: None,
    )
    out = asyncio.run(runner.execute("web_search", json.dumps({"query": "dolar kuru bugün"})))
    assert "UYARI:" in out
    assert "YALNIZCA Wikipedia" in out


# ── 9. OOM-Proof Auto -nkvo & Honest Engine Status ──────────────────────────


def test_oom_proof_nkvo_and_slot_flags(tmp_path):
    from tests.test_adapters import _write_fake_gguf

    gguf = tmp_path / "qwen35moe.gguf"
    _write_fake_gguf(gguf, has_mtp=False)

    # At tight VRAM (1800 MiB) with 131K ctx, full GPU KV overflows -> auto -nkvo!
    assert estimate_kv_offload_needed(str(gguf), free_vram_mib=1800.0, num_ctx=131072) is True
    # At roomy VRAM (12000 MiB) with 32K ctx, KV fits comfortably on GPU -> no -nkvo
    assert estimate_kv_offload_needed(str(gguf), free_vram_mib=12000.0, num_ctx=32768) is False

    cmd = llama_server_command(
        model_path=str(gguf),
        port=8080,
        kv_offload=False,
        slot_save_path="/tmp/argus_slots",
        sleep_idle_seconds=600,
        metrics=True,
    )
    assert "-nkvo" in cmd
    assert cmd[cmd.index("--slot-save-path") + 1] == "/tmp/argus_slots"
    assert cmd[cmd.index("--sleep-idle-seconds") + 1] == "600"
    assert "--metrics" in cmd


# ── 10. Hyprland Quick-Ask Context Prompt Builder ───────────────────────────


def test_quick_ask_context_prompt_deduplicates_clipboard():
    qa = _load_script_module("argus_quick_ask", "scripts/argus_quick_ask.py")
    p = qa.build_context_prompt(
        "Bu hatayı açıkla",
        {
            "window_class": "kitty",
            "window_title": "pytest",
            "selected_text": "AssertionError: boom",
            "clipboard_preview": "AssertionError: boom",
        },
    )
    assert "kitty — pytest" in p
    assert p.count("AssertionError: boom") == 1


def test_multi_round_vision_preserves_kv_prefix_for_first_three_images(tmp_path, monkeypatch):
    """Multi-round Vision must NOT mutate round-1/2 tool image messages in-place (prevents KV prefix thrash)."""
    import httpx as httpx_mod
    from argus_cache.webui import agent_loop

    img1 = tmp_path / "shot1.png"
    img2 = tmp_path / "shot2.png"
    img1.write_bytes(b"PNG1")
    img2.write_bytes(b"PNG2")
    monkeypatch.setattr(agent_loop, "encode_image_data_url", lambda p, **kw: f"data:image/jpeg;base64,{Path(p).stem}")

    seen_messages: List[List[Dict[str, Any]]] = []
    call_no = {"n": 0}

    class FakeResp:
        def __init__(self, lines):
            self._lines = lines

        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class FakeClient:
        def __init__(self, **kw):
            pass

        def stream(self, method, url, *, json=None, **kw):
            import copy
            seen_messages.append(copy.deepcopy(json["messages"]))
            call_no["n"] += 1
            n = call_no["n"]
            if n == 1:
                tc = {"index": 0, "id": "c1", "function": {"name": "pc_capture_screen", "arguments": "{}"}}
                return FakeResp([f'data: {{"choices":[{{"delta":{{"tool_calls":[{json_dumps(tc)}]}}}}]}}', "data: [DONE]"])
            if n == 2:
                tc = {"index": 0, "id": "c2", "function": {"name": "pc_click", "arguments": '{"x":500,"y":500}'}}
                return FakeResp([f'data: {{"choices":[{{"delta":{{"tool_calls":[{json_dumps(tc)}]}}}}]}}', "data: [DONE]"])
            return FakeResp(['data: {"choices":[{"delta":{"content":"Tamam, gördüm."}}]}', "data: [DONE]"])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    json_dumps = json.dumps
    monkeypatch.setattr(httpx_mod, "AsyncClient", FakeClient)

    store = StudioStore(tmp_path / "studio")
    sess = store.create_session(title="Vision KV")
    mgr = agent_loop.StreamManager(PermissionBroker(store.notes_dir))

    class FakeRunner:
        pc_state: Dict[str, Any] = {}
        citations: List[Dict[str, str]] = []
        verified_urls: set = set()
        python_verified = False
        emit_event = staticmethod(lambda _e, _d: None)

        def __init__(self):
            self.pc_state = {}
            self.step = 0

        async def execute(self, name, raw_args):
            self.step += 1
            self.pc_state["fresh_snap_for_vision"] = str(img1 if self.step == 1 else img2)
            return f"ok step {self.step}"

    async def _drain():
        out = []
        async for chunk in agent_loop.run_agent_stream(
            store=store,
            stream_mgr=mgr,
            runner=FakeRunner(),
            upstream_url="http://127.0.0.1:9/v1",
            session_id=sess["id"],
            clean_title="Vision KV",
            mode="assistant",
            temperature=0.5,
            enable_thinking=False,
            llm_messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "bak"}],
            tool_schemas=[],
            auto_compacted_info=None,
            needs_ai_title=False,
            user_prompt_for_title="bak",
            vision_enabled=True,
        ):
            out.append(chunk)
        return "".join(out)

    asyncio.run(_drain())
    assert len(seen_messages) == 3
    # Round 2 sees shot1 image; Round 3 MUST keep Round 2's prefix byte-identical (shot1 NOT stripped!)
    assert seen_messages[2][: len(seen_messages[1])] == seen_messages[1]


def test_studio_model_switch_non_systemd_never_kills_studio_port(tmp_path, monkeypatch):
    from argus_cache.webui import studio_models

    events: List[Any] = []
    monkeypatch.setattr(studio_models, "_systemd_llm_managed", lambda: False)
    monkeypatch.setattr(studio_models, "_stop_backend_only", lambda port: events.append(("stop_backend_only", port)))
    monkeypatch.setattr(studio_models, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(
        studio_models.subprocess,
        "Popen",
        lambda cmd, **kw: events.append(("spawn", Path(cmd[1]).name)),
    )

    studio_models._restart_llm_backend(8080)
    assert events == [("stop_backend_only", 8080), ("spawn", "argus_systemd_llm.py")]

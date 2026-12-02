"""Regression & feature tests for ARGUS Studio upgrades:
KV-prefix stability, Vision image upload, Persistent Memory, Truncate, Model Catalog,
pc_scroll, and security hardening (AST sandbox, SSRF redirects, sensitive paths, RFC 5987).
"""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from argus_cache.webui.permissions import is_sensitive_path
from argus_cache.webui.research_tools import run_scientific_python
from argus_cache.webui.server import build_chat_llm_messages, create_studio_app
from argus_cache.webui.store import StudioStore
from argus_cache.webui.studio_models import encode_image_data_url, match_mmproj_for_model
from argus_cache.webui.tools import build_tool_schemas


def test_kv_prefix_preserved_via_prompt_suffix_on_turn_2(tmp_path):
    """Turn 1's workspace/attachment prompt_suffix must replay identically on Turn 2."""
    store = StudioStore(tmp_path / "studio")
    sess = store.create_session(title="KV Test", mode="assistant", workspace_dir="/tmp/proj")
    suffix = "<calisma_klasoru>/tmp/proj</calisma_klasoru>\n\n<ekli_belge>PDF özeti</ekli_belge>"
    store.add_message(sess["id"], role="user", content="Bunu özetle", prompt_suffix=suffix)
    store.add_message(sess["id"], role="assistant", content="Özet hazır.")

    loaded = store.get_session(sess["id"])
    t1_msgs = build_chat_llm_messages(
        loaded,
        mode="assistant",
        user_message="Bunu özetle",
        prior_msgs=[],
        ws_dir="/tmp/proj",
        prompt_suffix=suffix,
    )
    t2_msgs = build_chat_llm_messages(
        loaded,
        mode="assistant",
        user_message="İkinci soru",
        prior_msgs=loaded["messages"],
        ws_dir="/tmp/proj",
        prompt_suffix="",
    )
    # Turn 1 user message in t1_msgs MUST be byte-identical to Turn 1 replayed in t2_msgs
    assert t1_msgs[0] == t2_msgs[0]
    assert t1_msgs[1]["content"] == t2_msgs[1]["content"]
    assert "<ekli_belge>PDF özeti</ekli_belge>" in t2_msgs[1]["content"]


def test_persistent_memory_api_and_system_prompt_injection(tmp_path):
    app = create_studio_app(storage_dir=tmp_path / "studio", upstream_url="http://127.0.0.1:9/v1")
    client = TestClient(app)

    r_put = client.put("/api/memory", json={"markdown": "# Hafıza\n- WhatsApp = ZapZap\n- Favori dil: Rust"})
    assert r_put.status_code == 200
    assert "ZapZap" in r_put.json()["markdown"]

    r_get = client.get("/api/memory")
    assert r_get.status_code == 200
    assert "Favori dil: Rust" in r_get.json()["markdown"]

    msgs = build_chat_llm_messages(
        {},
        mode="assistant",
        user_message="wp'yi aç",
        prior_msgs=[],
        user_memory=r_get.json()["markdown"],
    )
    assert "<kullanici_ve_pc_hafizasi>" in msgs[0]["content"]
    assert "WhatsApp = ZapZap" in msgs[0]["content"]


def test_image_upload_downscale_and_session_truncate(tmp_path):
    from PIL import Image

    app = create_studio_app(storage_dir=tmp_path / "studio", upstream_url="http://127.0.0.1:9/v1")
    client = TestClient(app)
    sess = client.post("/api/sessions", json={"title": "Vision & Truncate"}).json()

    buf = BytesIO()
    Image.new("RGB", (1600, 1200), (20, 180, 120)).save(buf, format="PNG")
    buf.seek(0)
    up = client.post(
        "/api/upload-image",
        data={"session_id": sess["id"]},
        files={"file": ("ekran.png", buf.getvalue(), "image/png")},
    )
    assert up.status_code == 200
    meta = up.json()
    assert meta["is_image"] is True
    assert meta["url"].startswith("/images/img_")

    # Verify static serving and PIL downscaling helper
    served = client.get(meta["url"])
    assert served.status_code == 200
    disk_img = tmp_path / "studio" / "images" / Path(meta["url"]).name
    data_url = encode_image_data_url(disk_img, max_dim=512, jpeg_quality=80)
    assert data_url is not None and data_url.startswith("data:image/jpeg;base64,")
    grid_url = encode_image_data_url(disk_img, max_dim=512, jpeg_quality=80, coord_grid=True)
    assert grid_url is not None and grid_url.startswith("data:image/jpeg;base64,") and grid_url != data_url

    # Test truncate endpoint for Edit/Regenerate
    store: StudioStore = app.state.store
    m1 = store.add_message(sess["id"], role="user", content="Birinci")
    m2 = store.add_message(sess["id"], role="assistant", content="Yanıt 1")
    store.add_message(sess["id"], role="user", content="İkinci")
    tr = client.post(f"/api/sessions/{sess['id']}/truncate", json={"from_msg_id": m2})
    assert tr.status_code == 200
    assert tr.json()["deleted"] == 2
    remaining = tr.json()["session"]["messages"]
    assert [m["id"] for m in remaining] == [m1]


def test_models_endpoint_and_mmproj_q8_ranking(tmp_path):
    (tmp_path / "Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf").write_bytes(b"0")
    (tmp_path / "mmproj-Inkling-2-Mini-BF16.gguf").write_bytes(b"0" * 100)
    (tmp_path / "mmproj-Inkling-2-Mini-Q8_0.gguf").write_bytes(b"0" * 50)
    matched = match_mmproj_for_model(tmp_path / "Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf")
    assert matched is not None and matched.endswith("mmproj-Inkling-2-Mini-Q8_0.gguf")

    app = create_studio_app(storage_dir=tmp_path / "studio", upstream_url="http://127.0.0.1:9/v1")
    client = TestClient(app)
    r = client.get("/api/models")
    assert r.status_code == 200
    assert "models" in r.json()


def test_security_hardening_sandbox_paths_permissions_and_turkish_download(tmp_path):
    # 1. Hardened Python AST sandbox blocks os, pathlib, importlib, getattr
    for bad_code in [
        "import os\nprint(os.getcwd())",
        "from pathlib import Path\nprint(Path('/etc/passwd').read_text())",
        "x = getattr((1), '__class__')",
        "__import__('os').system('id')",
    ]:
        res = run_scientific_python(bad_code)
        assert "Güvenlik sınırı" in res

    # Safe math still passes
    ok_res = run_scientific_python("import math\nprint(math.factorial(5))")
    assert "120" in ok_res

    # 2. Sensitive paths blocked
    for p in ["/tmp/.env.local", "/home/u/.npmrc", "/home/u/.git-credentials", "/home/u/.ssh/id_ecdsa", "/proc/self/environ"]:
        assert is_sensitive_path(Path(p)) is True

    # 3. enable_web=False respected even when web_mode="auto", and pc_scroll + save_user_memory schemas exist
    no_web_schemas = build_tool_schemas(
        enable_web=False, web_mode="auto", pc_mode="auto", has_docs=False, has_workspace=False, prefix_stable=True
    )
    names = {s["function"]["name"] for s in no_web_schemas}
    assert "web_search" not in names and "read_webpage" not in names
    assert "pc_scroll" in names
    assert "save_user_memory" in names

    # 4. Invalid permission decision on an active pending request returns HTTP 400 (not 500)
    app = create_studio_app(storage_dir=tmp_path / "studio", upstream_url="http://127.0.0.1:9/v1")
    client = TestClient(app)
    from argus_cache.webui.permissions import PendingPermission
    app.state.broker._pending["req_active"] = PendingPermission(
        req_id="req_active",
        session_id="s1",
        operation="write",
        target_path="/tmp/a.txt",
        summary="test",
        event=asyncio.Event(),
    )
    r_bad_perm = client.post("/api/permissions/req_active", json={"decision": "hack"})
    assert r_bad_perm.status_code == 400

    # 5. Turkish filename download uses RFC 5987 without UnicodeEncodeError
    sess = client.post("/api/sessions", json={"title": "TR"}).json()
    up = client.post(
        "/api/upload",
        data={"session_id": sess["id"]},
        files={"file": ("Çalışma_Notları_Şüğ.txt", "Merhaba dünya".encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 200
    dl = client.get(f"/api/docs/{up.json()['id']}?download=1")
    assert dl.status_code == 200
    assert "filename*=UTF-8''" in dl.headers.get("content-disposition", "")


def test_ssrf_redirect_to_loopback_blocked(monkeypatch):
    import httpx
    from argus_cache.webui import web_search

    class FakeRedirectResp:
        status_code = 302
        is_redirect = True
        url = "https://example.com/start"
        headers = {"location": "http://127.0.0.1:8080/health"}
        text = ""

        def raise_for_status(self):
            return None

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs.get("follow_redirects") is False

        async def get(self, url, **kwargs):
            return FakeRedirectResp()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(web_search, "_assert_safe_public_url", lambda u: (_ for _ in ()).throw(ValueError("loopback blocked")) if "127.0.0.1" in u else None)
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)

    with pytest.raises(ValueError, match="loopback blocked"):
        asyncio.run(web_search.read_webpage("https://example.com/start"))


def test_pure_vision_hermes_zero_ocr_settle_norm_click_and_scroll_cap(tmp_path):
    """Pure Vision mode runs 0 Tesseract calls, settles cold launches, clicks 0..1000 norm coords, and caps scroll loops."""
    from unittest.mock import patch
    from PIL import Image, ImageDraw
    from argus_cache.webui import hermes_pc
    from argus_cache.webui.permissions import PermissionBroker
    from argus_cache.webui.tools import ToolRunner

    v_schemas = hermes_pc.build_hermes_pc_schemas(vision_enabled=True)
    click_s = next(s for s in v_schemas if s["function"]["name"] == "pc_click")
    assert set(click_s["function"]["parameters"]["required"]) == {"x", "y"}
    assert "text" not in click_s["function"]["parameters"]["properties"]

    store = StudioStore(tmp_path / "studio")
    sess = store.create_session(title="Pure Vision Hermes")
    emitted = []
    runner = ToolRunner(
        store=store,
        broker=PermissionBroker(store.notes_dir),
        session_id=sess["id"],
        workspace_dir="",
        emit_event=lambda ev, d: emitted.append((ev, d)),
        pc_mode="background",
        vision_enabled=True,
    )

    zap_win = {
        "address": "0xabc",
        "stable_id": "18000014",
        "class": "com.rtosta.zapzap",
        "title": "ZapZap",
        "workspace_id": 3,
        "background": True,
        "at": [26, 66],
        "size": [1868, 988],
    }

    def _draw_rich(path: Path, accent: tuple[int, int, int]) -> None:
        im = Image.new("RGB", (1868, 988), (22, 26, 24))
        dr = ImageDraw.Draw(im)
        for i in range(6):
            dr.rectangle([720, 140 + i * 110, 1780, 220 + i * 110], fill=accent)
        im.save(path)

    grim_step = 0

    class ProcOk:
        returncode = 0
        stdout = ""

    def fake_subproc(cmd, **kwargs):
        nonlocal grim_step
        if cmd and "grim" in str(cmd[0]):
            grim_step += 1
            out = Path(cmd[-1])
            if grim_step == 1:
                # Cold launch frame 1: blank loading canvas (right_std == 0)
                Image.new("RGB", (1868, 988), (245, 245, 245)).save(out)
            elif grim_step == 2:
                # Cold launch frame 2: loaded UI
                _draw_rich(out, (40, 150, 110))
            elif grim_step == 3:
                # Post-click frame: loaded chat
                _draw_rich(out, (190, 210, 200))
            else:
                # Scroll frames: identical to frame 3 (unchanged end-of-chat)
                _draw_rich(out, (190, 210, 200))
            return ProcOk()
        raise AssertionError(f"Unexpected subprocess in pure Vision mode: {cmd}")

    clicked = []
    scroll_calls = []

    def fake_focus(_wui, app_name, *, background=True, pc_state=None):
        pc_state["target_window"] = dict(zap_win)
        return {"action": "launched_in_background", "app": app_name}

    from contextlib import nullcontext
    with (
        patch.object(hermes_pc, "focus_or_launch_smart", side_effect=fake_focus),
        patch.object(hermes_pc, "list_clients_full", return_value=[zap_win]),
        patch.object(hermes_pc, "remove_stale_headless_monitors"),
        patch.object(hermes_pc, "transient_target_focus", side_effect=lambda *_a, **_k: nullcontext(zap_win)),
        patch.object(hermes_pc, "fast_read_screen_text", side_effect=AssertionError("OCR must never run in Vision mode")),
        patch.object(hermes_pc, "fast_detect_elements", side_effect=AssertionError("OCR detect must never run in Vision mode")),
        patch.object(hermes_pc, "fast_click", side_effect=lambda _w, x, y, b="left", d=False: clicked.append((x, y)) or {"ok": True}),
        patch.object(hermes_pc.wayland_ui, "scroll_at", side_effect=lambda x, y, direction="up", clicks=8: scroll_calls.append((x, y, direction, clicks)) or {"ok": True}),
        patch("argus_cache.webui.hermes_pc.asyncio.sleep", return_value=None),
        patch("subprocess.run", side_effect=fake_subproc),
    ):
        # 1. Cold launch settles blank frame -> emits ONLY 1 screenshot to UI and attaches fresh_snap_for_vision
        out_focus = asyncio.run(runner.execute("pc_focus_or_launch", '{"app_name": "zapzap"}'))
        assert "Uygulama hazır" in out_focus
        assert runner.pc_state.get("fresh_snap_for_vision")
        shot_events = [d for ev, d in emitted if ev == "pc_screenshot"]
        assert len(shot_events) == 1
        assert grim_step == 2  # Polled past blank frame 1

        # 2. Normalized 0..1000 click (145, 306) maps to (26 + round(1868*0.145), 66 + round(988*0.306)) = (297, 368)
        out_click = asyncio.run(runner.execute("pc_click", '{"x": 145, "y": 306}'))
        assert "norm(145,306)" in out_click
        assert clicked == [(297, 368)]
        assert len([d for ev, d in emitted if ev == "pc_screenshot"]) == 2

        # 3. Scroll detects unchanged frame and hard-caps at MAX_CONSEC_SCROLLS (2)
        s1 = asyncio.run(runner.execute("pc_scroll", '{"direction": "up", "region": "main"}'))
        assert "Ekran değişmedi" in s1
        s2 = asyncio.run(runner.execute("pc_scroll", '{"direction": "up", "region": "main"}'))
        assert "Ekran değişmedi" in s2
        s3 = asyncio.run(runner.execute("pc_scroll", '{"direction": "up", "region": "main"}'))
        assert "Ardışık kaydırma sınırına (2) ulaşıldı" in s3
        assert len(scroll_calls) == 2  # 3rd scroll never fired!

        # 4. Clicking resets consecutive scroll counter
        asyncio.run(runner.execute("pc_click", '{"x": 130, "y": 230}'))
        assert runner.pc_state["consec_scrolls"] == 0


def test_legacy_ocr_click_stale_cache_emits_single_screenshot(tmp_path):
    """When OCR fallback refreshes a stale screenshot before clicking, UI receives only 1 post-click screenshot."""
    from unittest.mock import patch
    from PIL import Image
    from argus_cache.webui import hermes_pc, hermes_vision
    from argus_cache.webui.permissions import PermissionBroker
    from argus_cache.webui.tools import ToolRunner

    store = StudioStore(tmp_path / "studio")
    sess = store.create_session(title="Legacy OCR")
    emitted = []
    runner = ToolRunner(
        store=store,
        broker=PermissionBroker(store.notes_dir),
        session_id=sess["id"],
        workspace_dir="",
        emit_event=lambda ev, d: emitted.append((ev, d)),
        pc_mode="background",
        vision_enabled=False,
    )
    runner.pc_state["last_snap_ts"] = 0.0  # Force stale cache
    fake_tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t100\t200\t120\t24\t95.0\tNotlar\n"
    )

    class ProcOk:
        returncode = 0
        stdout = fake_tsv

    def fake_subproc(cmd, **kwargs):
        if cmd and "grim" in str(cmd[0]):
            Image.new("RGB", (1280, 720), (25, 28, 26)).save(Path(cmd[-1]))
        return ProcOk()

    with (
        patch.object(hermes_pc, "remove_stale_headless_monitors"),
        patch.object(hermes_pc, "transient_target_focus"),
        patch.object(hermes_pc, "fast_click", return_value={"ok": True}),
        patch.object(hermes_vision, "_best_single_lang", return_value="tur"),
        patch.object(hermes_vision.os.path, "exists", return_value=True),
        patch("argus_cache.webui.hermes_pc.asyncio.sleep", return_value=None),
        patch("subprocess.run", side_effect=fake_subproc),
    ):
        hermes_vision._cached_ocr_lines.cache_clear()
        out = asyncio.run(runner.execute("pc_click", '{"text": "Notlar"}'))

    assert "Tıklandı: 'Notlar'" in out
    assert len([d for ev, d in emitted if ev == "pc_screenshot"]) == 1

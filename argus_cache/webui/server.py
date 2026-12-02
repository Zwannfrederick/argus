"""FastAPI + SSE server for ARGUS Studio WebUI (port 8090)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from argus_cache.adapters.llama_server import (
    ARGUS_LLAMA_SERVER,
    ARGUS_NEXT_LLAMA_SERVER,
    NEXT_GEN_ARCHITECTURES,
    binary_has_libargus,
    inspect_gguf_layout,
    resolve_llama_server_binary,
)
from argus_cache.webui import DEFAULT_STUDIO_PORT
from argus_cache.webui.agent_loop import StreamManager, run_agent_stream
from argus_cache.webui.compaction import (
    compact_session_context,
    get_uncompacted_messages,
    should_auto_compact,
)
from argus_cache.webui.doc_markdown import build_prompt_attachment_block, convert_file_to_markdown
from argus_cache.webui.hermes_vision import find_matching_window
from argus_cache.webui.permissions import PermissionBroker
from argus_cache.webui.prompts import (
    STALE_SCREEN_LABEL,
    _DEFAULT_PC_MEMORY,
    _MODE_PROMPTS,
    build_chat_llm_messages,
    build_turn_prompt_suffix,
)
from argus_cache.webui.slot_cache import (
    SlotCacheManager,
    compute_base_prefix_key,
    compute_model_fingerprint,
)
from argus_cache.webui.store import StudioStore, is_untitled_name
from argus_cache.webui.studio_models import (
    encode_image_data_url,
    list_local_models,
    read_ram_summary,
    read_vram_summary,
    switch_active_model,
)
from argus_cache.webui.tools import ToolRunner, build_tool_schemas

RUNTIME_DIR = Path.home() / ".argus_runtime"
STUDIO_DIR = RUNTIME_DIR / "studio"
STATIC_DIR = Path(__file__).parent / "static"
_REPO_ROOT = Path(__file__).resolve().parents[2]

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})


def _detect_engine_info(backend_ok: bool) -> Dict[str, Any]:
    active_bin = ""
    pid_file = RUNTIME_DIR / "backend.pid"
    if backend_ok and pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            active_bin = os.readlink(f"/proc/{pid}/exe")
        except (OSError, ValueError):
            active_bin = ""
    if not active_bin:
        cfg_model = ""
        cfg_bin = None
        cfg_path = RUNTIME_DIR / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    cfg_model = str(cfg.get("llama_server_model") or "")
                    cfg_bin = cfg.get("llama_server_bin")
            except (OSError, json.JSONDecodeError):
                pass
        arch = str(inspect_gguf_layout(cfg_model).get("architecture") or "") if cfg_model and os.path.isfile(cfg_model) else ""
        if arch in NEXT_GEN_ARCHITECTURES and os.path.isfile(ARGUS_NEXT_LLAMA_SERVER):
            active_bin = ARGUS_NEXT_LLAMA_SERVER
        else:
            active_bin = resolve_llama_server_binary(cfg_bin)

    libargus = binary_has_libargus(active_bin)
    if active_bin and os.path.abspath(active_bin) == os.path.abspath(ARGUS_NEXT_LLAMA_SERVER):
        label = "ARGUS-next + libargus" if libargus else "llama.cpp-next (stock)"
    elif active_bin and os.path.abspath(active_bin) == os.path.abspath(ARGUS_LLAMA_SERVER):
        label = "ARGUS + libargus"
    else:
        label = Path(active_bin).name if active_bin else "unknown"
    return {"label": label, "libargus_active": libargus, "binary": active_bin}


def _build_workspace_bookmarks(default_ws: str = "") -> List[Dict[str, str]]:
    candidates: List[tuple[str, Path]] = []
    if default_ws:
        candidates.append(("Varsayılan", Path(default_ws).expanduser()))
    agent_mem = Path.home() / "agent-memory"
    if agent_mem.is_dir():
        candidates.append(("Agent Memory", agent_mem))
    if _REPO_ROOT.is_dir():
        candidates.append((_REPO_ROOT.name, _REPO_ROOT))
    for dname in ("Masaüstü", "Desktop", "Belgeler", "Documents"):
        p = Path.home() / dname
        if p.is_dir():
            candidates.append((dname, p))
            break
    seen: set[str] = set()
    out: List[Dict[str, str]] = []
    for label, path in candidates:
        res = str(path.resolve(strict=False))
        if res not in seen and path.is_dir():
            seen.add(res)
            out.append({"label": label, "path": res})
    return out


class SessionCreateReq(BaseModel):
    title: str = "Yeni Sohbet"
    mode: str = "assistant"
    workspace_dir: str = ""


class SessionPatchReq(BaseModel):
    title: Optional[str] = None
    mode: Optional[str] = None
    workspace_dir: Optional[str] = None
    canvas_title: Optional[str] = None
    canvas_md: Optional[str] = None
    auto_compact: Optional[bool] = None
    research_state_md: Optional[str] = None
    study_progress: Optional[Dict[str, Any]] = None


class CompactReq(BaseModel):
    keep_recent: int = 4


class PermissionDecisionReq(BaseModel):
    decision: str  # "allow_once" | "allow_dir" | "deny"


class ChatStreamReq(BaseModel):
    session_id: str
    message: str
    attachment_ids: List[str] = []
    image_ids: List[str] = []
    mode: str = "assistant"
    enable_web: bool = True
    web_mode: str = "auto"  # "auto" | "always" | "off"
    pc_mode: str = "auto"  # "auto" | "background" | "foreground" | "always" | "off"
    enable_thinking: bool = False
    workspace_dir: str = ""
    temperature: float = 0.6


class ModelSwitchReq(BaseModel):
    model_path: str
    enable_vision: bool = True
    num_ctx: Optional[int] = None


class MemoryUpdateReq(BaseModel):
    markdown: str


class TruncateReq(BaseModel):
    from_msg_id: int


def create_studio_app(
    *,
    storage_dir: Path = STUDIO_DIR,
    upstream_url: str = "http://127.0.0.1:8080/v1",
) -> FastAPI:
    app = FastAPI(title="ARGUS Studio WebUI", version="1.2.0")
    store = StudioStore(storage_dir)
    if store.base_dir == STUDIO_DIR.expanduser().resolve(strict=False) and not store.memory_path.is_file():
        store.save_memory(_DEFAULT_PC_MEMORY)
    broker = PermissionBroker(store.notes_dir)
    stream_mgr = StreamManager(broker)
    pc_states: Dict[str, Dict[str, Any]] = {}
    slots_dir = (
        RUNTIME_DIR / "slots"
        if store.base_dir == STUDIO_DIR.expanduser().resolve(strict=False)
        else store.base_dir / "slots"
    )
    slot_cache = SlotCacheManager(slots_dir=slots_dir)
    app.state.store = store
    app.state.broker = broker
    app.state.stream_mgr = stream_mgr
    app.state.pc_states = pc_states
    app.state.slot_cache = slot_cache
    app.state.upstream_url = upstream_url.rstrip("/")
    status_cache: Dict[str, Any] = {"ts": 0.0, "data": None}
    uploaded_images: Dict[str, Dict[str, Any]] = {}

    async def _probe_backend_status(*, bypass_cache: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        if (
            not bypass_cache
            and status_cache["data"] is not None
            and status_cache["data"].get("backend_ok")
            and (now - status_cache["ts"]) < 6.0
        ):
            cached = dict(status_cache["data"])
            cached["busy"] = stream_mgr.is_active()
            cached["slot_cache"] = slot_cache.summary()
            return cached

        up_base = app.state.upstream_url[:-3] if app.state.upstream_url.endswith("/v1") else app.state.upstream_url
        backend_ok = False
        model_name = "Yüklü değil"
        model_path = ""
        ctx_len = None
        vision_enabled = False
        argus_telemetry: Optional[Dict[str, Any]] = None
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                if hasattr(client, "get"):
                    hr = await client.get(f"{up_base}/health")
                    backend_ok = hr.status_code == 200
                    pr = await client.get(f"{up_base}/props")
                    if pr.status_code == 200:
                        pdata = pr.json()
                        model_path = str(pdata.get("model_path") or pdata.get("model_alias", "") or "")
                        model_name = Path(model_path).stem if model_path else "llama-server"
                        ctx_len = pdata.get("default_generation_settings", {}).get("n_ctx")
                        vision_enabled = bool((pdata.get("modalities") or {}).get("vision"))
                        if isinstance(pdata.get("argus"), dict):
                            argus_telemetry = pdata["argus"]
        except (httpx.HTTPError, AttributeError):
            pass

        default_ws = ""
        cfg_path = RUNTIME_DIR / "config.json"
        if cfg_path.is_file():
            try:
                default_ws = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("workspace", ""))
            except (OSError, json.JSONDecodeError):
                pass

        vram = await asyncio.to_thread(read_vram_summary, allow_wake=backend_ok) if backend_ok else {}
        ram = read_ram_summary()
        engine = await asyncio.to_thread(_detect_engine_info, backend_ok)
        result = {
            "backend_ok": backend_ok,
            "model_name": model_name,
            "model_path": model_path,
            "context_length": ctx_len,
            "vision_enabled": vision_enabled,
            "engine": engine,
            "argus_telemetry": argus_telemetry,
            "slot_cache": slot_cache.summary(),
            "vram": vram,
            "ram": ram,
            "notes_dir": str(store.notes_dir),
            "default_workspace": default_ws,
            "workspace_bookmarks": _build_workspace_bookmarks(default_ws),
            "busy": stream_mgr.is_active(),
        }
        if backend_ok:
            status_cache["ts"] = now
            status_cache["data"] = result
        else:
            status_cache["data"] = None
        return result

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "argus-studio",
            "upstream": app.state.upstream_url,
            "busy": stream_mgr.is_active(),
        }

    @app.get("/api/status")
    async def api_status() -> Dict[str, Any]:
        return await _probe_backend_status()

    @app.get("/api/models")
    async def api_list_models() -> Dict[str, Any]:
        models = await asyncio.to_thread(list_local_models)
        st = await _probe_backend_status()
        return {
            "models": models,
            "backend_ok": st["backend_ok"],
            "active_model_name": st["model_name"],
            "vision_enabled": st["vision_enabled"],
            "context_length": st["context_length"],
        }

    @app.post("/api/models/switch")
    async def api_switch_model(req: ModelSwitchReq) -> Dict[str, Any]:
        await stream_mgr.stop_all()
        status_cache["data"] = None
        try:
            res = await switch_active_model(
                model_path=req.model_path,
                upstream_url=app.state.upstream_url,
                enable_vision=req.enable_vision,
                num_ctx=req.num_ctx,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model değiştirme hatası: {exc}") from exc
        status_cache["data"] = None
        return res

    @app.get("/api/memory")
    async def api_get_memory() -> Dict[str, Any]:
        return {"markdown": store.get_memory(), "path": str(store.memory_path)}

    @app.put("/api/memory")
    async def api_put_memory(req: MemoryUpdateReq) -> Dict[str, Any]:
        saved = store.save_memory(req.markdown)
        return {"markdown": saved, "path": str(store.memory_path)}

    @app.get("/api/sessions")
    async def list_sessions() -> Dict[str, Any]:
        return {"sessions": store.list_sessions()}

    @app.post("/api/sessions")
    async def create_session(req: SessionCreateReq) -> Dict[str, Any]:
        return store.create_session(title=req.title, mode=req.mode, workspace_dir=req.workspace_dir)

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> Dict[str, Any]:
        sess = store.get_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Oturum bulunamadı")
        return sess

    @app.patch("/api/sessions/{session_id}")
    async def patch_session(session_id: str, req: SessionPatchReq) -> Dict[str, Any]:
        patched_title: Optional[str] = None
        patched_custom: Optional[bool] = None
        if req.title is not None:
            untitled = is_untitled_name(req.title)
            patched_title = "Yeni Sohbet" if untitled else req.title.strip()
            patched_custom = not untitled
        sess = store.update_session(
            session_id,
            title=patched_title,
            custom_title=patched_custom,
            mode=req.mode,
            workspace_dir=req.workspace_dir,
            canvas_title=req.canvas_title,
            canvas_md=req.canvas_md,
            auto_compact=req.auto_compact,
            research_state_md=req.research_state_md,
            study_progress=req.study_progress,
        )
        if not sess:
            raise HTTPException(status_code=404, detail="Oturum bulunamadı")
        return sess

    @app.post("/api/sessions/{session_id}/compact")
    async def manual_compact_session(session_id: str, req: Optional[CompactReq] = None) -> Dict[str, Any]:
        if not store.get_session(session_id):
            raise HTTPException(status_code=404, detail="Oturum bulunamadı")
        effective_req = req or CompactReq()
        return await compact_session_context(
            store,
            session_id,
            upstream_url=app.state.upstream_url,
            keep_recent=max(0, effective_req.keep_recent),
            force=True,
        )

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> Dict[str, bool]:
        await stream_mgr.stop_session(session_id)
        broker.clear_session(session_id)
        pc_states.pop(session_id, None)
        slot_cache.delete_session_slots(session_id)
        store.delete_session(session_id)
        return {"ok": True}

    @app.post("/api/sessions/{session_id}/truncate")
    async def truncate_session_messages(session_id: str, req: TruncateReq) -> Dict[str, Any]:
        if not store.get_session(session_id):
            raise HTTPException(status_code=404, detail="Oturum bulunamadı")
        await stream_mgr.stop_session(session_id)
        slot_cache.delete_session_slots(session_id)
        deleted = store.delete_messages_from(session_id, req.from_msg_id)
        return {"ok": True, "deleted": deleted, "session": store.get_session(session_id)}

    @app.post("/api/sessions/{session_id}/stop")
    async def stop_session_stream(session_id: str) -> Dict[str, Any]:
        stopped = await stream_mgr.stop_session(session_id)
        return {"ok": True, "stopped": stopped}

    @app.post("/api/chat/stop")
    async def stop_all_streams() -> Dict[str, Any]:
        stopped_count = await stream_mgr.stop_all()
        return {"ok": True, "stopped_count": stopped_count}

    @app.post("/api/upload")
    async def upload_document(
        session_id: str = Form(...),
        file: UploadFile = File(...),
    ) -> Dict[str, Any]:
        if not store.get_session(session_id):
            raise HTTPException(status_code=404, detail="Oturum bulunamadı")
        filename = file.filename or "belge.txt"
        suffix = Path(filename).suffix
        raw_bytes = await file.read()
        if len(raw_bytes) > 64 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Dosya boyutu 64 MB sınırını aşıyor.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            converted = await asyncio.to_thread(convert_file_to_markdown, tmp_path, display_name=filename)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Markdown dönüşüm hatası: {exc}") from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        saved = store.save_document(
            session_id=session_id,
            filename=filename,
            fmt=converted.fmt,
            markdown=converted.markdown,
            sections=[s.to_dict() for s in converted.sections],
            page_count=converted.page_count,
        )
        saved["outline"] = converted.outline(20)
        saved["preview_md"] = converted.markdown[:2_000]
        return saved

    @app.post("/api/upload-image")
    async def upload_image(
        session_id: str = Form(...),
        file: UploadFile = File(...),
    ) -> Dict[str, Any]:
        if not store.get_session(session_id):
            raise HTTPException(status_code=404, detail="Oturum bulunamadı")
        filename = Path(file.filename or "gorsel.png").name
        suffix = Path(filename).suffix.lower() or ".png"
        if suffix not in _IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Desteklenmeyen görsel formatı: {suffix}")
        raw_bytes = await file.read()
        if len(raw_bytes) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Görsel boyutu 20 MB sınırını aşıyor.")
        img_id = f"img_{secrets.token_hex(6)}"
        disk_name = f"{img_id}{suffix}"
        disk_path = store.images_dir / disk_name
        await asyncio.to_thread(disk_path.write_bytes, raw_bytes)
        meta = {
            "id": img_id,
            "session_id": session_id,
            "filename": filename,
            "url": f"/images/{disk_name}",
            "path": str(disk_path),
            "is_image": True,
            "bytes": len(raw_bytes),
        }
        uploaded_images[img_id] = meta
        return {k: v for k, v in meta.items() if k != "path"}

    @app.get("/api/docs/{doc_id}")
    async def get_document(doc_id: str, download: int = 0):
        doc = store.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Belge bulunamadı")
        md_path = Path(doc["md_path"])
        if not md_path.is_file():
            raise HTTPException(status_code=404, detail="Markdown dosyası bulunamadı")
        if download:
            stem = Path(doc["filename"]).stem
            ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "belge"
            utf8_name = quote(f"{stem}.md", safe="")
            return PlainTextResponse(
                md_path.read_text(encoding="utf-8", errors="replace"),
                media_type="text/markdown; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{ascii_stem}.md"; filename*=UTF-8\'\'{utf8_name}'
                },
            )
        return {
            "id": doc["id"],
            "filename": doc["filename"],
            "fmt": doc["fmt"],
            "page_count": doc["page_count"],
            "est_tokens": doc["est_tokens"],
            "markdown": md_path.read_text(encoding="utf-8", errors="replace"),
            "sections": doc["sections"],
        }

    @app.post("/api/permissions/{req_id}")
    async def resolve_permission(req_id: str, body: PermissionDecisionReq) -> Dict[str, Any]:
        try:
            resolved = broker.resolve(req_id, body.decision)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not resolved:
            raise HTTPException(status_code=404, detail="Bekleyen izin isteği bulunamadı veya zaman aşımına uğradı.")
        return resolved

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamReq) -> StreamingResponse:
        sess = store.get_session(req.session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Oturum bulunamadı")

        ws_dir = req.workspace_dir.strip() if req.workspace_dir is not None else sess.get("workspace_dir", "")
        mode = req.mode if req.mode in _MODE_PROMPTS else "assistant"
        store.update_session(req.session_id, mode=mode, workspace_dir=ws_dir)

        attached_meta: List[Dict[str, Any]] = []
        attachment_blocks: List[str] = []
        for doc_id in req.attachment_ids:
            doc = store.get_document(doc_id)
            if doc:
                attached_meta.append({
                    "id": doc["id"],
                    "filename": doc["filename"],
                    "fmt": doc["fmt"],
                    "page_count": doc["page_count"],
                    "est_tokens": doc["est_tokens"],
                })
                attachment_blocks.append(build_prompt_attachment_block(doc, req.message))

        cached_st = status_cache["data"] or {}
        vision_enabled = bool(cached_st.get("vision_enabled"))
        active_model_name = str(cached_st.get("model_name") or "")
        active_model_path = str(cached_st.get("model_path") or "")
        active_ctx_len = cached_st.get("context_length")
        if req.image_ids or req.pc_mode != "off":
            backend_status = await _probe_backend_status()
            vision_enabled = bool(backend_status.get("vision_enabled"))
            active_model_name = str(backend_status.get("model_name") or active_model_name)
            active_model_path = str(backend_status.get("model_path") or active_model_path)
            active_ctx_len = backend_status.get("context_length") or active_ctx_len

        image_data_urls: List[str] = []
        for img_id in req.image_ids:
            img_meta = uploaded_images.get(img_id)
            if not img_meta and re.fullmatch(r"img_[0-9a-f]{12}", img_id):
                found = next(iter(store.images_dir.glob(f"{img_id}.*")), None)
                if found and found.is_file():
                    img_meta = {"id": img_id, "filename": found.name, "url": f"/images/{found.name}", "path": str(found)}
            if img_meta and Path(img_meta["path"]).is_file():
                attached_meta.append({
                    "id": img_meta["id"],
                    "filename": img_meta["filename"],
                    "url": img_meta["url"],
                    "is_image": True,
                })
                if vision_enabled:
                    data_url = await asyncio.to_thread(encode_image_data_url, img_meta["path"], max_dim=1024, jpeg_quality=84)
                    if data_url:
                        image_data_urls.append(data_url)

        first_user_trunc = ""
        if sess.get("messages") and sess["messages"][0].get("role") == "user":
            first_user_trunc = re.sub(r"\s+", " ", sess["messages"][0]["content"].strip())[:48]
        needs_ai_title = bool(req.message.strip()) and (not bool(sess.get("custom_title"))) and (
            is_untitled_name(sess["title"]) or (bool(first_user_trunc) and sess["title"] == first_user_trunc)
        )
        clean_title = sess["title"]

        auto_compacted_info: Optional[Dict[str, Any]] = None
        if should_auto_compact(sess, context_length=active_ctx_len):
            c_res = await compact_session_context(
                store,
                req.session_id,
                upstream_url=app.state.upstream_url,
            )
            if c_res.get("compacted") and c_res.get("session"):
                sess = c_res["session"]
                auto_compacted_info = {
                    "compacted_count": c_res["compacted_count"],
                    "compacted_until_msg_id": c_res["compacted_until_msg_id"],
                    "compacted_summary": c_res["compacted_summary"],
                }

        uncompacted = get_uncompacted_messages(sess)
        prior_msgs = uncompacted[-64:]

        prompt_suffix = build_turn_prompt_suffix(
            sess,
            mode=mode,
            ws_dir=ws_dir,
            attachment_blocks=attachment_blocks,
        )
        if req.image_ids and not vision_enabled:
            warn_img = "[SİSTEM NOTU: Kullanıcı görsel ekledi ancak şu an yüklü modelde Vision (mmproj) aktif değil.]"
            prompt_suffix = f"{prompt_suffix}\n\n{warn_img}".strip()

        store.add_message(
            req.session_id,
            role="user",
            content=req.message,
            prompt_suffix=prompt_suffix,
            attachments=attached_meta,
        )

        user_memory_text = store.get_memory()
        llm_messages = build_chat_llm_messages(
            sess,
            mode=mode,
            user_message=req.message,
            prior_msgs=prior_msgs,
            ws_dir=ws_dir,
            attachment_blocks=attachment_blocks,
            user_memory=user_memory_text,
            prompt_suffix=prompt_suffix,
            image_data_urls=image_data_urls or None,
        )

        exec_pc_mode = "foreground" if req.pc_mode == "foreground" else "background"
        sess_pc_state = pc_states.setdefault(req.session_id, {})
        if not sess_pc_state.get("target_window"):
            for pm in reversed(sess.get("messages") or []):
                for pev in reversed(pm.get("tool_events") or []):
                    if pev.get("name") == "pc_focus_or_launch":
                        try:
                            pargs = json.loads(pev.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            pargs = {}
                        app_hint = str(pargs.get("app_name") or pargs.get("app") or "").strip()
                        if app_hint:
                            recovered = await asyncio.to_thread(find_matching_window, app_hint, app_hint)
                            if recovered:
                                sess_pc_state["target_window"] = {
                                    **recovered,
                                    "headless_monitor": "",
                                    "background": exec_pc_mode != "foreground",
                                }
                        break
                if sess_pc_state.get("target_window"):
                    break

        runner = ToolRunner(
            store=store,
            broker=broker,
            session_id=req.session_id,
            workspace_dir=ws_dir,
            emit_event=lambda _ev, _data: None,
            pc_mode=exec_pc_mode,
            vision_enabled=vision_enabled,
            pc_state=sess_pc_state,
        )
        has_docs = bool(attached_meta) or bool(sess.get("documents"))
        has_history = bool(sess.get("compacted_until_msg_id"))
        tool_schemas = build_tool_schemas(
            enable_web=req.enable_web,
            web_mode=req.web_mode,
            pc_mode=req.pc_mode,
            has_docs=has_docs,
            has_workspace=bool(ws_dir),
            has_canvas=bool(sess.get("canvas_md")),
            has_history=has_history,
            mode=mode,
            prompt=req.message,
            prefix_stable=True,
            vision_enabled=vision_enabled,
        )

        slot_model_fp = (
            compute_model_fingerprint(active_model_path, active_ctx_len, vision_enabled)
            if active_model_path
            else ""
        )
        slot_base_key = compute_base_prefix_key(
            mode,
            vision_enabled,
            req.web_mode if req.enable_web else "off",
            req.pc_mode,
            user_memory_text,
        )

        return StreamingResponse(
            run_agent_stream(
                store=store,
                stream_mgr=stream_mgr,
                runner=runner,
                upstream_url=app.state.upstream_url,
                session_id=req.session_id,
                clean_title=clean_title,
                mode=mode,
                temperature=req.temperature,
                enable_thinking=req.enable_thinking,
                llm_messages=llm_messages,
                tool_schemas=tool_schemas,
                auto_compacted_info=auto_compacted_info,
                needs_ai_title=needs_ai_title,
                user_prompt_for_title=req.message,
                vision_enabled=vision_enabled,
                model_name=active_model_name,
                slot_cache=slot_cache,
                slot_model_fp=slot_model_fp,
                slot_base_key=slot_base_key,
                has_prior_msgs=bool(prior_msgs),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/screenshots", StaticFiles(directory=str(store.screenshots_dir)), name="screenshots")
    app.mount("/images", StaticFiles(directory=str(store.images_dir)), name="images")
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index_page():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    return app


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description="ARGUS Studio WebUI Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_STUDIO_PORT)
    parser.add_argument("--upstream", type=str, default="http://127.0.0.1:8080/v1")
    args = parser.parse_args()
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    (RUNTIME_DIR / "gateway.pid").write_text(str(os.getpid()), encoding="utf-8")
    app = create_studio_app(upstream_url=args.upstream)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

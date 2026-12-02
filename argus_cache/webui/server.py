"""Minimal Ollama-style bare chat WebUI & adaptive VoC/LoRA proxy for ARGUS (:8090)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from argus_cache import __version__
from argus_cache.adapters.llama_server import (
    VRAM_PROFILES,
    inspect_gguf_layout,
    match_mmproj_for_model,
    plan_multi_lora_scales,
)
from argus_cache.voc import VoCGate, build_layer_k_profile, find_voc_dir, probe_voc_async
from argus_cache.webui import DEFAULT_WEBUI_PORT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = Path.home() / ".argus_runtime"
CONFIG_FILE = RUNTIME_DIR / "config.json"
BACKEND_PID_FILE = RUNTIME_DIR / "backend.pid"
STATIC_DIR = Path(__file__).parent / "static"
MODELS_DIR = PROJECT_ROOT / "scratch" / "models"
_PCI_DEVICES_DIR = Path("/sys/bus/pci/devices")
_EXCLUDED_PREFIXES = ("mmproj-", "mtp-", "dspark-", "dflash-")
_MIN_MODEL_BYTES = 100 * 1024 * 1024


def _read_config() -> Dict[str, Any]:
    if not CONFIG_FILE.is_file():
        return {}
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_ram_summary() -> Dict[str, float]:
    try:
        info: Dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable"):
                info[parts[0].rstrip(":")] = int(parts[1])
        total_gib = info.get("MemTotal", 0) / (1024 * 1024)
        avail_gib = info.get("MemAvailable", 0) / (1024 * 1024)
        return {"total_gib": round(total_gib, 1), "used_gib": round(max(0.0, total_gib - avail_gib), 1)}
    except OSError:
        return {}


def _nvidia_runtime_status_paths(pci_dir: Optional[Path] = None) -> List[Path]:
    root = _PCI_DEVICES_DIR if pci_dir is None else pci_dir
    paths: List[Path] = []
    if not root.is_dir():
        return paths
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return paths
    for dev in entries:
        try:
            vendor = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
            if vendor != "0x10de":
                continue
            pci_class = (dev / "class").read_text(encoding="utf-8").strip().lower()
            if not (pci_class.startswith("0x0300") or pci_class.startswith("0x0302")):
                continue
            status_path = dev / "power" / "runtime_status"
            if status_path.is_file():
                paths.append(status_path)
        except OSError:
            continue
    return paths


def _read_vram_summary(*, allow_wake: bool = True) -> Dict[str, int]:
    if not allow_wake:
        status_paths = _nvidia_runtime_status_paths()
        if status_paths:
            any_active = False
            for sp in status_paths:
                try:
                    if sp.read_text(encoding="utf-8").strip() == "active":
                        any_active = True
                        break
                except OSError:
                    continue
            if not any_active:
                return {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if r.returncode == 0 and r.stdout.strip():
            used, total = [int(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")[:2]]
            return {"used_mib": used, "total_mib": total}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {}


def list_local_models(models_dir: Path = MODELS_DIR) -> List[Dict[str, Any]]:
    cfg = _read_config()
    active_model = str(cfg.get("llama_server_model") or "")
    scan_dirs: List[Path] = [models_dir, Path.home() / "models"]
    for extra in cfg.get("model_dirs") or []:
        if isinstance(extra, str) and extra.strip():
            scan_dirs.append(Path(extra).expanduser())

    seen: set[Path] = set()
    items: List[Dict[str, Any]] = []
    for d in scan_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.gguf")):
            low = p.name.lower()
            if low.startswith(_EXCLUDED_PREFIXES):
                continue
            try:
                rp = p.resolve()
                sz = p.stat().st_size
            except OSError:
                continue
            if sz < _MIN_MODEL_BYTES or rp in seen:
                continue
            seen.add(rp)
            layout = inspect_gguf_layout(str(rp))
            if layout.get("is_lora"):
                continue
            is_active = bool(active_model) and Path(active_model).resolve(strict=False) == rp
            items.append({
                "name": p.stem,
                "path": str(rp),
                "size_gib": round(sz / (1024**3), 2),
                "architecture": str(layout.get("architecture") or "unknown"),
                "n_layers": int(layout.get("block_count") or 0),
                "is_moe": bool(layout.get("moe_layers_mib")),
                "has_vision": bool(match_mmproj_for_model(rp)),
                "active": is_active,
            })
    items.sort(key=lambda m: (not m["active"], m["name"].lower()))
    return items


def _restart_llm_backend(port: int) -> None:
    try:
        r = subprocess.run(["systemctl", "--user", "cat", "argus-llm.service"], capture_output=True, timeout=3)
        if r.returncode == 0:
            subprocess.run(["systemctl", "--user", "restart", "argus-llm.service"], check=True, timeout=30)
            return
    except (OSError, subprocess.SubprocessError):
        pass

    if BACKEND_PID_FILE.is_file():
        try:
            pid = int(BACKEND_PID_FILE.read_text(encoding="utf-8").strip())
            if pid != os.getpid():
                os.kill(pid, signal.SIGTERM)
                for _ in range(60):
                    time.sleep(0.1)
                    os.kill(pid, 0)
        except (ValueError, OSError):
            pass
        BACKEND_PID_FILE.unlink(missing_ok=True)
    else:
        subprocess.run(["fuser", "-k", "-TERM", f"{int(port)}/tcp"], capture_output=True, timeout=5)
        time.sleep(0.5)

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNTIME_DIR / "llama-server.log", "ab") as log_fp:
        subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "argus_systemd_llm.py")],
            stdout=subprocess.DEVNULL,
            stderr=log_fp,
            start_new_session=True,
        )


def _sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _enrich_loras(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        p = str(item.get("path") or "")
        entry = dict(item)
        entry["name"] = Path(p).stem if p else f"lora-{item.get('id', len(out))}"
        out.append(entry)
    return out


class ChatReq(BaseModel):
    messages: List[Dict[str, Any]]
    routing: str = "auto"  # auto | fast | balanced | deep | hourglass
    think_k: int = 4       # 4 or 8 when VoC triggers thinking
    temperature: float = 0.6
    max_tokens: int = 2048
    enable_thinking: Optional[bool] = None
    lora_id: Optional[int] = None  # -1 = Base (all 0.0), >=0 = specific cassette id, None = global active


class ModelSwitchReq(BaseModel):
    model_path: str
    enable_vision: bool = True
    num_ctx: Optional[int] = None
    vram_profile: Optional[str] = None


class LoraScaleReq(BaseModel):
    adapters: List[Dict[str, Any]]


def create_app(
    *,
    upstream_url: str = "http://127.0.0.1:8080/v1",
    voc_dir: Optional[str | Path] = None,
) -> FastAPI:
    app = FastAPI(title="ARGUS Chat", version=__version__)
    up_v1 = upstream_url.rstrip("/")
    up_base = up_v1[:-3] if up_v1.endswith("/v1") else up_v1
    app.state.upstream_v1 = up_v1
    app.state.upstream_base = up_base

    resolved_voc = Path(voc_dir).expanduser() if voc_dir else find_voc_dir()
    voc_gate: Optional[VoCGate] = None
    if resolved_voc is not None:
        try:
            voc_gate = VoCGate.from_dir(resolved_voc)
        except (OSError, ValueError, KeyError):
            voc_gate = None
    app.state.voc_gate = voc_gate

    active_task: Dict[str, Optional[asyncio.Task[Any]]] = {"current": None}
    cancel_event = asyncio.Event()
    slot_lock = asyncio.Lock()

    async def _stop_active() -> bool:
        task = active_task["current"]
        cancel_event.set()
        if task and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=1.5)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
            return True
        return False

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        busy = bool(active_task["current"] and not active_task["current"].done())
        return {"status": "ok", "service": "argus-webui", "upstream": up_v1, "busy": busy}

    @app.get("/api/status")
    async def api_status() -> Dict[str, Any]:
        backend_ok = False
        model_name = "Yüklü değil"
        model_path = ""
        n_ctx = None
        n_layers = 0
        vision_enabled = False
        argus_tel: Optional[Dict[str, Any]] = None
        loras: List[Dict[str, Any]] = []
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                hr = await client.get(f"{up_base}/health")
                backend_ok = hr.status_code == 200
                if backend_ok:
                    pr = await client.get(f"{up_base}/props")
                    if pr.status_code == 200:
                        pdata = pr.json()
                        model_path = str(pdata.get("model_path") or pdata.get("model_alias") or "")
                        model_name = Path(model_path).stem if model_path else "llama-server"
                        n_ctx = (pdata.get("default_generation_settings") or {}).get("n_ctx")
                        vision_enabled = bool((pdata.get("modalities") or {}).get("vision"))
                        if isinstance(pdata.get("argus"), dict):
                            argus_tel = pdata["argus"]
                        if model_path and os.path.isfile(model_path):
                            n_layers = int(inspect_gguf_layout(model_path).get("block_count") or 0)
                    lr = await client.get(f"{up_base}/lora-adapters")
                    if lr.status_code == 200 and isinstance(lr.json(), list):
                        loras = _enrich_loras(lr.json())
        except (httpx.HTTPError, ValueError):
            pass

        vram = await asyncio.to_thread(_read_vram_summary, allow_wake=backend_ok) if backend_ok else {}
        ram = _read_ram_summary()
        cfg = _read_config()
        return {
            "backend_ok": backend_ok,
            "model_name": model_name,
            "model_path": model_path,
            "context_length": n_ctx,
            "n_layers": n_layers,
            "vision_enabled": vision_enabled,
            "vram_profile": str(cfg.get("vram_profile") or "balanced"),
            "argus": argus_tel,
            "loras": loras,
            "voc": voc_gate.info() if voc_gate else None,
            "vram": vram,
            "ram": ram,
            "busy": bool(active_task["current"] and not active_task["current"].done()),
        }

    @app.post("/api/profile/reset")
    async def api_profile_reset() -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{up_base}/props", params={"reset_profile": "1"})
                if r.status_code == 200:
                    data = r.json()
                    return {"ok": True, "argus": data.get("argus") if isinstance(data, dict) else None}
                raise HTTPException(status_code=502, detail=f"Backend HTTP {r.status_code}")
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Profiler sıfırlanamadı: {exc}") from exc

    @app.get("/api/models")
    async def api_models() -> Dict[str, Any]:
        return {"models": await asyncio.to_thread(list_local_models)}

    @app.post("/api/models/switch")
    async def api_switch_model(req: ModelSwitchReq) -> Dict[str, Any]:
        await _stop_active()
        mp = Path(req.model_path).expanduser().resolve()
        if not mp.is_file() or mp.suffix.lower() != ".gguf":
            raise HTTPException(status_code=400, detail=f"Geçersiz GGUF dosyası: {req.model_path}")
        cfg = _read_config()
        cfg["llama_server_model"] = str(mp)
        mmproj = match_mmproj_for_model(mp) if req.enable_vision else None
        if mmproj:
            cfg["mmproj"] = mmproj
        else:
            cfg.pop("mmproj", None)
        if req.num_ctx and int(req.num_ctx) >= 4096:
            cfg["num_ctx"] = int(req.num_ctx)
        if req.vram_profile is not None:
            if req.vram_profile not in VRAM_PROFILES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Geçersiz vram_profile: {req.vram_profile!r} (izin verilen: {', '.join(VRAM_PROFILES)})",
                )
            cfg["vram_profile"] = req.vram_profile
        vram_now = await asyncio.to_thread(_read_vram_summary, allow_wake=True)
        free_mib = (
            float(vram_now["total_mib"] - vram_now["used_mib"])
            if vram_now.get("total_mib")
            else None
        )
        planned = plan_multi_lora_scales(
            mp,
            free_vram_mib=free_mib,
            num_ctx=int(cfg.get("num_ctx") or 32768),
            kv_cache_type=str(cfg.get("kv_cache_type") or "q4_0"),
            configured_lora_scales=cfg.get("lora_scales"),
            configured_lora_paths=cfg.get("lora_paths"),
            extra_dirs=cfg.get("lora_dirs"),
            max_adapters=int(cfg.get("lora_max_adapters") or 4),
        )
        if planned:
            cfg["lora_scales"] = [[p, s] for p, s in planned]
            cfg.pop("lora_paths", None)
            cfg["embeddings"] = True
            cfg["pooling"] = "last"
        else:
            cfg.pop("lora_scales", None)
            cfg.pop("lora_paths", None)
        cfg.setdefault("llama_server_port", 8080)
        cfg.setdefault("kv_cache_type", "q4_0")
        cfg.setdefault("flash_attn", "on")
        cfg.setdefault("load_mode", "auto")
        cfg["spec_type"] = None

        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CONFIG_FILE.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fp:
            fp.write(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        tmp.replace(CONFIG_FILE)

        await asyncio.to_thread(_restart_llm_backend, int(cfg.get("llama_server_port") or 8080))
        deadline = time.monotonic() + 120.0
        ready = False
        async with httpx.AsyncClient(timeout=2.0) as client:
            while time.monotonic() < deadline:
                await asyncio.sleep(0.8)
                try:
                    if (await client.get(f"{up_base}/health")).status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    continue
        return {"ok": ready, "model_name": mp.stem, "mmproj": mmproj}

    @app.get("/api/loras")
    async def api_get_loras() -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{up_base}/lora-adapters")
                if r.status_code == 200:
                    return {"adapters": _enrich_loras(r.json())}
        except httpx.HTTPError:
            pass
        return {"adapters": []}

    @app.post("/api/loras")
    async def api_set_loras(req: LoraScaleReq) -> Dict[str, Any]:
        await _stop_active()
        async with slot_lock:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    r = await client.post(f"{up_base}/lora-adapters", json=req.adapters)
                    r.raise_for_status()
                    lr = await client.get(f"{up_base}/lora-adapters")
                    adapters = _enrich_loras(lr.json()) if lr.status_code == 200 else req.adapters
                    return {"ok": True, "adapters": adapters}
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"LoRA güncellenemedi: {exc}") from exc

    @app.post("/api/chat/stop")
    async def api_chat_stop() -> Dict[str, Any]:
        stopped = await _stop_active()
        return {"ok": True, "stopped": stopped}

    @app.post("/api/chat")
    async def api_chat(req: ChatReq) -> StreamingResponse:
        await _stop_active()
        cancel_event.clear()

        async def _stream() -> AsyncIterator[str]:
            async with slot_lock:
                active_task["current"] = asyncio.current_task()
                timeout = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)
                chosen_k = 0
                layer_profile: Optional[List[int]] = None
                enable_thinking = bool(req.enable_thinking) if req.enable_thinking is not None else False
                meta: Dict[str, Any] = {"routing": req.routing}

                try:
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        # Snapshot active cassette label for provenance (non-fatal if unsupported)
                        active_lora_label = ""
                        per_req_lora: Optional[List[Dict[str, Any]]] = None
                        try:
                            lr = await client.get(f"{up_base}/lora-adapters", timeout=1.5)
                            if lr.status_code == 200:
                                loaded = _enrich_loras(lr.json())
                                if req.lora_id is not None:
                                    if req.lora_id < 0:
                                        per_req_lora = [{"id": int(a["id"]), "scale": 0.0} for a in loaded]
                                        active_lora_label = "Base"
                                    else:
                                        per_req_lora = [
                                            {"id": int(a["id"]), "scale": 1.0 if int(a["id"]) == int(req.lora_id) else 0.0}
                                            for a in loaded
                                        ]
                                        hit = next((a["name"] for a in loaded if int(a["id"]) == int(req.lora_id)), None)
                                        active_lora_label = hit or f"lora-{req.lora_id}"
                                elif loaded:
                                    active_names = [a["name"] for a in loaded if float(a.get("scale") or 0.0) > 0.0]
                                    active_lora_label = "+".join(active_names) if active_names else "Base"
                        except (httpx.HTTPError, ValueError):
                            pass
                        if active_lora_label:
                            meta["lora"] = active_lora_label

                        if req.routing == "auto" and voc_gate is not None:
                            try:
                                dec = await probe_voc_async(
                                    client,
                                    up_base,
                                    voc_gate,
                                    req.messages,
                                    think_k=4 if req.think_k == 4 else 8,
                                    preserve_kv=True,
                                    lora=per_req_lora,
                                )
                                chosen_k = dec.moe_top_k
                                enable_thinking = dec.enable_thinking
                                meta.update(dec.to_dict())
                            except (httpx.HTTPError, ValueError):
                                # Fallback cleanly if server lacks --embeddings or loaded model dim differs
                                chosen_k = 0
                                enable_thinking = False
                                meta.update({"moe_top_k": chosen_k, "enable_thinking": enable_thinking, "voc_fallback": True})
                        elif req.routing == "fast":
                            chosen_k = 2
                            enable_thinking = False
                            meta.update({"moe_top_k": 2, "enable_thinking": False})
                        elif req.routing == "balanced":
                            chosen_k = 4
                            enable_thinking = True if req.enable_thinking is None else bool(req.enable_thinking)
                            meta.update({"moe_top_k": 4, "enable_thinking": enable_thinking})
                        elif req.routing == "deep":
                            chosen_k = 8
                            enable_thinking = True if req.enable_thinking is None else bool(req.enable_thinking)
                            meta.update({"moe_top_k": 8, "enable_thinking": enable_thinking})
                        elif req.routing == "hourglass":
                            n_layers = 30
                            try:
                                pr = await client.get(f"{up_base}/props", timeout=1.5)
                                if pr.status_code == 200:
                                    mpath = str(pr.json().get("model_path") or "")
                                    if mpath and os.path.isfile(mpath):
                                        n_layers = int(inspect_gguf_layout(mpath).get("block_count") or 30)
                            except httpx.HTTPError:
                                pass
                            layer_profile = build_layer_k_profile(n_layers, edge_k=4, mid_k=8)
                            enable_thinking = True if req.enable_thinking is None else bool(req.enable_thinking)
                            meta.update({"moe_top_k": 0, "moe_top_k_layers": f"4/8/{n_layers}L", "enable_thinking": enable_thinking})
                        else:
                            meta.update({"moe_top_k": chosen_k, "enable_thinking": enable_thinking})

                        yield _sse("meta", meta)

                        payload: Dict[str, Any] = {
                            "messages": req.messages,
                            "stream": True,
                            "temperature": req.temperature,
                            "max_tokens": req.max_tokens,
                            "chat_template_kwargs": {"enable_thinking": enable_thinking},
                            "timings_per_token": False,
                        }
                        if chosen_k > 0:
                            payload["moe_top_k"] = chosen_k
                        if layer_profile:
                            payload["moe_top_k_layers"] = layer_profile
                        if per_req_lora is not None:
                            payload["lora"] = per_req_lora

                        timings: Dict[str, Any] = {}
                        async with client.stream("POST", f"{up_v1}/chat/completions", json=payload) as resp:
                            if resp.status_code != 200:
                                body = (await resp.aread()).decode("utf-8", "replace")[:400]
                                yield _sse("error", {"message": f"Backend HTTP {resp.status_code}: {body}"})
                                return
                            async for line in resp.aiter_lines():
                                if cancel_event.is_set():
                                    break
                                if not line or not line.startswith("data: "):
                                    continue
                                raw = line[6:].strip()
                                if raw == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(raw)
                                except json.JSONDecodeError:
                                    continue
                                if isinstance(chunk.get("timings"), dict):
                                    timings = chunk["timings"]
                                choices = chunk.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta") or {}
                                r_tok = delta.get("reasoning_content") or ""
                                c_tok = delta.get("content") or ""
                                if r_tok:
                                    yield _sse("thinking", {"text": r_tok})
                                if c_tok:
                                    yield _sse("token", {"text": c_tok})

                        yield _sse("done", {
                            "tok_s": round(float(timings.get("predicted_per_second") or 0.0), 1),
                            "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 1),
                            "prompt_n": int(timings.get("prompt_n") or 0),
                            "cached_n": int(timings.get("cache_n") or 0),
                            "predicted_n": int(timings.get("predicted_n") or 0),
                        })
                except asyncio.CancelledError:
                    yield _sse("done", {"cancelled": True})
                except Exception as exc:
                    yield _sse("error", {"message": str(exc)})
                finally:
                    if active_task["current"] is asyncio.current_task():
                        active_task["current"] = None

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index_page():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    return app


create_studio_app = create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="ARGUS Minimal Chat WebUI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_WEBUI_PORT)
    parser.add_argument("--upstream", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--voc-dir", type=str, default=None)
    args = parser.parse_args()
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    (RUNTIME_DIR / "gateway.pid").write_text(str(os.getpid()), encoding="utf-8")
    app = create_app(upstream_url=args.upstream, voc_dir=args.voc_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

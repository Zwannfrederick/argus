"""Local GGUF model catalog, runtime model switcher, and Vision image encoder for ARGUS Studio."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from argus_cache.adapters.llama_server import (
    ARGUS_LLAMA_SERVER,
    ARGUS_NEXT_LLAMA_SERVER,
    NEXT_GEN_ARCHITECTURES,
    inspect_gguf_layout,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "scratch" / "models"
RUNTIME_DIR = Path.home() / ".argus_runtime"
CONFIG_FILE = RUNTIME_DIR / "config.json"
BACKEND_PID_FILE = RUNTIME_DIR / "backend.pid"
_DGPU_RUNTIME_STATUS = Path("/sys/bus/pci/devices/0000:01:00.0/power/runtime_status")

_EXCLUDED_PREFIXES = ("mmproj-", "mtp-", "dspark-", "dflash-")
_MIN_CHAT_MODEL_BYTES = 100 * 1024 * 1024  # Skip tiny 15M smoke-test GGUFs in catalog
_GENERIC_MODEL_TOKENS = frozenset({
    "mmproj", "gguf", "q4", "q5", "q6", "q8", "k", "m", "s", "l", "f16", "bf16", "f32",
    "instruct", "chat", "it", "ud", "i1", "v1", "v2", "v3", "unbound", "uncensored", "heretic",
})


def _model_tokens(filename: str) -> set[str]:
    import re

    stem = Path(filename).stem.lower()
    return {t for t in re.split(r"[^a-z0-9]+", stem) if len(t) >= 2 and t not in _GENERIC_MODEL_TOKENS}


def match_mmproj_for_model(model_path: str | Path) -> Optional[str]:
    """Find a sibling mmproj GGUF matching a vision-capable model, preferring Q8_0 > F16 > BF16."""
    mp = Path(model_path)
    parent = mp.parent
    if not parent.is_dir():
        return None
    low = mp.name.lower()
    candidates = sorted(p for p in parent.glob("mmproj*.gguf") if p.is_file())
    # Also scan immediate mmproj-* subdirectories (e.g. scratch/models/mmproj-qwen36/*.gguf)
    for sub in sorted(parent.glob("mmproj*")):
        if sub.is_dir():
            candidates.extend(sorted(p for p in sub.glob("*.gguf") if p.is_file()))
    if not candidates:
        return None

    matched: List[Path] = []
    if "inkling-2-mini" in low or "inkling2" in low:
        matched = [p for p in candidates if "inkling" in p.name.lower()]
    elif "gemma-4-26b" in low:
        matched = [p for p in candidates if "gemma-4-26b" in p.name.lower()]
    elif "gemma-4-e4b" in low:
        matched = [p for p in candidates if "gemma-4-e4b" in p.name.lower()]
    elif "ui-mate-9b" in low:
        matched = [p for p in candidates if "ui-mate-9b" in p.name.lower()]
    else:
        m_toks = _model_tokens(mp.name)
        if m_toks:
            scored = []
            for cand in candidates:
                c_toks = _model_tokens(cand.name) | _model_tokens(cand.parent.name if cand.parent != parent else "")
                overlap = len(m_toks & c_toks)
                if overlap >= 2 or (overlap == 1 and len(m_toks) == 1):
                    scored.append((overlap, cand))
            if scored:
                best_score = max(sc for sc, _ in scored)
                matched = [c for sc, c in scored if sc == best_score]

    if not matched:
        return None

    def _rank(p: Path) -> tuple[int, int]:
        n = p.name.lower()
        # On 4 GB VRAM, Q8_0 mmproj saves ~280 MiB vs BF16 with negligible quality delta.
        if "q8_0" in n:
            return (0, p.stat().st_size)
        if "f16" in n and "bf16" not in n:
            return (1, p.stat().st_size)
        if "bf16" in n:
            return (2, p.stat().st_size)
        return (3, p.stat().st_size)

    matched.sort(key=_rank)
    return str(matched[0])


def read_runtime_config(config_path: Path = CONFIG_FILE) -> Dict[str, Any]:
    if not config_path.is_file():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def list_local_models(
    models_dir: Path = MODELS_DIR,
    *,
    config_path: Path = CONFIG_FILE,
) -> List[Dict[str, Any]]:
    """Return local GGUF chat models with architecture, size, vision mmproj match, and active flag."""
    cfg = read_runtime_config(config_path)
    active_model = str(cfg.get("llama_server_model") or "")
    active_mmproj = str(cfg.get("mmproj") or "")

    scan_dirs: List[Path] = [models_dir]
    if models_dir == MODELS_DIR:
        scan_dirs.append(Path.home() / "models")
        for extra in cfg.get("model_dirs") or []:
            if isinstance(extra, str) and extra.strip():
                scan_dirs.append(Path(extra).expanduser())

    seen_resolved: set[Path] = set()
    paths: List[Path] = []
    for d in scan_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.gguf")):
            low = p.name.lower()
            if low.startswith(_EXCLUDED_PREFIXES):
                continue
            try:
                sz = p.stat().st_size
                rp = p.resolve()
            except OSError:
                continue
            if sz < _MIN_CHAT_MODEL_BYTES or rp in seen_resolved:
                continue
            seen_resolved.add(rp)
            paths.append(p)

    # Also include currently configured model even if it lives outside configured model dirs
    if active_model and Path(active_model).is_file():
        ap = Path(active_model).resolve()
        if ap not in seen_resolved:
            seen_resolved.add(ap)
            paths.insert(0, ap)

    next_ready = os.path.isfile(ARGUS_NEXT_LLAMA_SERVER) and os.access(ARGUS_NEXT_LLAMA_SERVER, os.X_OK)
    v050_ready = os.path.isfile(ARGUS_LLAMA_SERVER) and os.access(ARGUS_LLAMA_SERVER, os.X_OK)

    catalog: List[Dict[str, Any]] = []
    for p in paths:
        p_str = str(p)
        layout = inspect_gguf_layout(p_str)
        arch = str(layout.get("architecture") or "unknown")
        mmproj = match_mmproj_for_model(p)
        needs_next = arch in NEXT_GEN_ARCHITECTURES
        engine_ready = next_ready if needs_next else (v050_ready or next_ready)
        is_active = bool(active_model) and Path(active_model).resolve() == p.resolve()
        catalog.append({
            "path": p_str,
            "name": p.stem,
            "filename": p.name,
            "size_gib": round(p.stat().st_size / (1024**3), 2),
            "architecture": arch,
            "is_moe": bool(layout.get("moe_layers_mib")),
            "loop_count": int(layout.get("loop_count", 1)),
            "mmproj": mmproj,
            "has_vision": bool(mmproj),
            "vision_active": bool(is_active and active_mmproj),
            "engine": "ARGUS-next" if needs_next else "ARGUS CUDA",
            "engine_ready": engine_ready,
            "active": is_active,
        })

    catalog.sort(key=lambda m: (not m["active"], not m["has_vision"], m["name"].lower()))
    return catalog


def _systemd_llm_managed() -> bool:
    try:
        r = subprocess.run(
            ["systemctl", "--user", "cat", "argus-llm.service"],
            capture_output=True,
            timeout=3,
        )
        return r.returncode == 0
    except OSError:
        return False


def _stop_backend_only(port: int) -> None:
    """Stop ONLY the llama-server backend process without killing Studio (:8090)."""
    import signal

    stopped_pid = False
    if BACKEND_PID_FILE.is_file():
        try:
            pid = int(BACKEND_PID_FILE.read_text(encoding="utf-8").strip())
            if pid != os.getpid():
                os.kill(pid, signal.SIGTERM)
                stopped_pid = True
                for _ in range(60):
                    time.sleep(0.1)
                    try:
                        os.kill(pid, 0)
                    except OSError:
                        break
        except (ValueError, OSError):
            pass
        try:
            BACKEND_PID_FILE.unlink(missing_ok=True)
        except OSError:
            pass
    if not stopped_pid:
        try:
            subprocess.run(["fuser", "-k", "-TERM", f"{int(port)}/tcp"], capture_output=True, timeout=5)
            time.sleep(0.6)
        except (OSError, subprocess.SubprocessError):
            pass


def _restart_llm_backend(port: int) -> None:
    if _systemd_llm_managed():
        subprocess.run(["systemctl", "--user", "restart", "argus-llm.service"], check=True, timeout=30)
        return
    # Non-systemd fallback: stop ONLY llama-server (never kill Studio :8090!) and spawn fresh backend.
    _stop_backend_only(port)
    env = dict(os.environ)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNTIME_DIR / "llama-server.log", "ab") as err_fp:
        subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "argus_systemd_llm.py")],
            stdout=subprocess.DEVNULL,
            stderr=err_fp,
            start_new_session=True,
            env=env,
        )


async def switch_active_model(
    *,
    model_path: str,
    upstream_url: str,
    enable_vision: bool = True,
    num_ctx: Optional[int] = None,
    config_path: Path = CONFIG_FILE,
    wait_ready_s: float = 120.0,
) -> Dict[str, Any]:
    """Atomically update config.json, restart llama-server, and wait until /health returns 200."""
    mp = Path(model_path).expanduser().resolve()
    if not mp.is_file() or mp.suffix.lower() != ".gguf":
        raise ValueError(f"Geçerli bir GGUF dosyası bulunamadı: {model_path}")

    layout = inspect_gguf_layout(str(mp))
    arch = str(layout.get("architecture") or "")
    if arch in NEXT_GEN_ARCHITECTURES and not (
        os.path.isfile(ARGUS_NEXT_LLAMA_SERVER) and os.access(ARGUS_NEXT_LLAMA_SERVER, os.X_OK)
    ):
        raise RuntimeError("Bu model mimarisi için ARGUS-next CUDA motoru (scratch/llama.cpp-next) henüz derlenmedi.")

    cfg = read_runtime_config(config_path)
    cfg["llama_server_model"] = str(mp)
    mmproj = match_mmproj_for_model(mp) if enable_vision else None
    if mmproj:
        cfg["mmproj"] = mmproj
    else:
        cfg.pop("mmproj", None)
    if num_ctx is not None and int(num_ctx) >= 4096:
        cfg["num_ctx"] = int(num_ctx)
    elif arch in NEXT_GEN_ARCHITECTURES and int(cfg.get("num_ctx") or 0) > 65536:
        cfg["num_ctx"] = 32768
    if arch in NEXT_GEN_ARCHITECTURES:
        # Sparse 128-expert CPU-MoE inkling2_loop runs fastest without speculative draft overhead
        cfg["spec_type"] = None
    elif not cfg.get("spec_type"):
        cfg["spec_type"] = "ngram-mod"
    cfg.setdefault("llama_server_port", 8080)
    cfg.setdefault("kv_cache_type", "q4_0")
    cfg.setdefault("flash_attn", "on")
    cfg.setdefault("load_mode", "mmap")
    cfg.setdefault("mmap_policy", "normal")

    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg = config_path.with_suffix(".json.tmp")
    tmp_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_cfg.replace(config_path)

    port = int(cfg.get("llama_server_port") or 8080)
    await asyncio.to_thread(_restart_llm_backend, port)

    up_base = upstream_url[:-3] if upstream_url.endswith("/v1") else upstream_url
    deadline = time.monotonic() + wait_ready_s
    ready = False
    vision_ok = False
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            await asyncio.sleep(0.8)
            try:
                hr = await client.get(f"{up_base}/health")
                if hr.status_code == 200:
                    ready = True
                    pr = await client.get(f"{up_base}/props")
                    if pr.status_code == 200:
                        vision_ok = bool((pr.json().get("modalities") or {}).get("vision"))
                    break
            except httpx.HTTPError:
                continue

    return {
        "ok": ready,
        "model_name": mp.stem,
        "model_path": str(mp),
        "mmproj": mmproj,
        "vision_enabled": vision_ok,
        "num_ctx": cfg.get("num_ctx"),
    }


def encode_image_data_url(
    image_path: str | Path,
    *,
    max_dim: int = 1024,
    jpeg_quality: int = 82,
    coord_grid: bool = False,
) -> Optional[str]:
    """Load an image file, downscale cleanly with PIL, optionally overlay a subtle 0..1000 ruler, and return a data URL."""
    p = Path(image_path)
    if not p.is_file():
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont

        with Image.open(p) as im:
            im = im.convert("RGBA" if coord_grid else "RGB")
            w, h = im.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            if coord_grid:
                w, h = im.size
                ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                dr = ImageDraw.Draw(ov)
                try:
                    font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 11)
                except OSError:
                    font = ImageFont.load_default()
                for step in range(50, 1000, 50):
                    x = int(round(w * step / 1000.0))
                    y = int(round(h * step / 1000.0))
                    if step % 100 == 0:
                        dr.line([(x, 0), (x, h)], fill=(0, 235, 255, 42), width=1)
                        dr.line([(0, y), (w, y)], fill=(0, 235, 255, 42), width=1)
                        lbl = str(step)
                        dr.rectangle([x - 13, 0, x + 14, 13], fill=(0, 0, 0, 215))
                        dr.text((x - 11, 0), lbl, fill=(0, 255, 255, 255), font=font)
                        dr.rectangle([0, y - 7, 26, y + 7], fill=(0, 0, 0, 215))
                        dr.text((2, y - 6), lbl, fill=(0, 255, 255, 255), font=font)
                        dr.rectangle([w - 27, y - 7, w, y + 7], fill=(0, 0, 0, 215))
                        dr.text((w - 25, y - 6), lbl, fill=(0, 255, 255, 255), font=font)
                    else:
                        dr.line([(x, 0), (x, 7)], fill=(255, 220, 0, 190), width=1)
                        dr.line([(0, y), (9, y)], fill=(255, 220, 0, 190), width=1)
                im = Image.alpha_composite(im, ov).convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        try:
            raw = p.read_bytes()
            ext = p.suffix.lower().lstrip(".") or "png"
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
            return f"data:image/{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        except OSError:
            return None


def read_ram_summary() -> Dict[str, float]:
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


def read_vram_summary(*, allow_wake: bool = True) -> Dict[str, int]:
    if not allow_wake:
        try:
            if _DGPU_RUNTIME_STATUS.is_file() and _DGPU_RUNTIME_STATUS.read_text(encoding="utf-8").strip() != "active":
                return {}
        except OSError:
            pass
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

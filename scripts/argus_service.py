#!/usr/bin/env python3
"""ARGUS AI service manager (Start / Stop / Status / Chat / Web).

Supports 4 rigorous operational states:
- OFF      (Processes stopped)
- STARTING (Gateway / llama-server booting, health probes in flight)
- READY    (Gateway online + Backend healthy + Model loaded + ARGUS data plane ready)
- ERROR    (Process failure, upstream unreachable, or memory abort)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argus_cache.adapters.llama_server import (  # noqa: E402
    ARGUS_LLAMA_SERVER,
    ARGUS_NEXT_LLAMA_SERVER,
    DEFAULT_LLAMA_SERVER_CTX,
    DEFAULT_SERVER_LLAMA_KV_TYPE,
    LLAMA_KV_CACHE_TYPES,
    NEXT_GEN_ARCHITECTURES,
    VRAM_PROFILES,
    binary_has_libargus,
    estimate_kv_offload_needed,
    estimate_lora_vram_mib,
    inspect_gguf_layout,
    llama_server_command,
    plan_mmproj_cpu_fallback,
    plan_moe_placement,
    plan_multi_lora_scales,
    plan_vram_budget,
    resolve_llama_server_binary,
    sanitize_spec_type,
)

RUNTIME_DIR = Path.home() / ".argus_runtime"
SLOTS_DIR = RUNTIME_DIR / "slots"
PID_FILE = RUNTIME_DIR / "gateway.pid"
BACKEND_PID_FILE = RUNTIME_DIR / "backend.pid"
LOG_FILE = RUNTIME_DIR / "gateway.log"
STATE_FILE = RUNTIME_DIR / "state.json"
CONFIG_FILE = RUNTIME_DIR / "config.json"

DEFAULT_GATEWAY_PORT = 8090
DEFAULT_UPSTREAM_URL = "http://127.0.0.1:8080/v1"
_DGPU_RUNTIME_STATUS = Path("/sys/bus/pci/devices/0000:01:00.0/power/runtime_status")


def ensure_runtime_dir() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    SLOTS_DIR.mkdir(parents=True, exist_ok=True)


def get_stored_pid(pid_file: Path = PID_FILE) -> Optional[int]:
    if not pid_file.exists():
        return None
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, OSError):
        try:
            pid_file.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def check_gateway_health(port: int = DEFAULT_GATEWAY_PORT) -> Tuple[bool, Optional[Dict[str, Any]]]:
    try:
        with httpx.Client(timeout=1.0) as client:
            resp = client.get(f"http://127.0.0.1:{port}/health")
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get("status") == "ok" and "upstream" in data:
                    return True, data
    except Exception:
        pass
    return False, None


def check_backend_health(upstream_url: str = DEFAULT_UPSTREAM_URL) -> Tuple[bool, str]:
    try:
        models_url = f"{upstream_url.rstrip('/')}/models"
        with httpx.Client(timeout=1.0) as client:
            if client.get(models_url).status_code == 200:
                return True, "llama-server / OpenAI API (Healthy)"
    except Exception:
        pass

    return False, "Unreachable"


def get_vram_metrics(*, allow_wake: bool = True) -> Dict[str, Any]:
    if not allow_wake:
        try:
            if _DGPU_RUNTIME_STATUS.is_file() and _DGPU_RUNTIME_STATUS.read_text().strip() != "active":
                return {"available": False, "gpu_name": "GPU (uyku)", "used_mib": 0, "total_mib": 0, "free_mib": 0, "utilization_pct": 0}
        except OSError:
            pass
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,name", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.0,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().split(",")]
            if len(parts) >= 4:
                used_mib = float(parts[0])
                free_mib = float(parts[1])
                total_mib = float(parts[2])
                name = parts[3]
                pct = round((used_mib / total_mib) * 100, 1) if total_mib > 0 else 0.0
                return {
                    "available": True,
                    "gpu_name": name,
                    "used_mib": round(used_mib, 1),
                    "total_mib": round(total_mib, 1),
                    "free_mib": round(free_mib, 1),
                    "utilization_pct": pct,
                }
    except Exception:
        pass
    return {
        "available": False,
        "gpu_name": "CPU",
        "used_mib": 0,
        "total_mib": 0,
        "free_mib": 0,
        "utilization_pct": 0,
    }


def get_detailed_status(port: int = DEFAULT_GATEWAY_PORT, upstream_url: str = DEFAULT_UPSTREAM_URL) -> Dict[str, Any]:
    gateway_pid = get_stored_pid(PID_FILE)
    gateway_ok, _ = check_gateway_health(port)
    backend_ok, backend_msg = check_backend_health(upstream_url)
    vram = get_vram_metrics(allow_wake=(gateway_ok or backend_ok))

    if not gateway_pid and not gateway_ok:
        state, status_text, css_class, error_msg = "OFF", "ARGUS ● OFF", "offline", None
    elif gateway_ok and backend_ok:
        state, status_text, css_class, error_msg = "READY", "ARGUS ● READY", "ready", None
    elif gateway_ok and not backend_ok:
        state, status_text, css_class = "STARTING", "ARGUS ◐ STARTING", "starting"
        error_msg = "Gateway online, waiting for LLM Backend / Model load"
    elif gateway_pid and not gateway_ok:
        state, status_text, css_class = "STARTING", "ARGUS ◐ STARTING", "starting"
        error_msg = "Gateway daemon initializing..."
    else:
        state, status_text, css_class = "ERROR", "ARGUS ! ERROR", "error"
        error_msg = "Process failure or port conflict"

    active_upstream = upstream_url

    model_name = "unknown"
    context_length = None
    argus_telemetry: Optional[Dict[str, Any]] = None

    if "llama-server" in backend_msg:
        try:
            with httpx.Client(timeout=0.4) as c:
                r = c.get(active_upstream.replace("/v1", "") + "/props")
                if r.status_code == 200:
                    pdata = r.json()
                    mpath = pdata.get("model_path") or pdata.get("model_alias", "")
                    mname = Path(mpath).name if mpath else "llama-server model"
                    ftype = pdata.get("model_ftype", "")
                    model_name = f"{mname} ({ftype})" if ftype else mname
                    context_length = pdata.get("default_generation_settings", {}).get("n_ctx")
                    if isinstance(pdata.get("argus"), dict):
                        argus_telemetry = pdata["argus"]
        except (httpx.HTTPError, ValueError, OSError):
            pass

    cfg_data: Dict[str, Any] = {}
    try:
        raw_cfg = json.loads(CONFIG_FILE.read_text())
        if isinstance(raw_cfg, dict):
            cfg_data = raw_cfg
    except (OSError, ValueError):
        pass
    effective_kv_type = cfg_data.get("kv_cache_type") or DEFAULT_SERVER_LLAMA_KV_TYPE

    # Determine the actual binary powering the backend (live /proc/<pid>/exe if running, else planned).
    active_bin = ""
    backend_pid = get_stored_pid(BACKEND_PID_FILE)
    if backend_ok and backend_pid:
        try:
            active_bin = os.readlink(f"/proc/{backend_pid}/exe")
        except OSError:
            active_bin = ""
    if not active_bin:
        cfg_model = str(cfg_data.get("llama_server_model") or "")
        cfg_arch = str(inspect_gguf_layout(cfg_model).get("architecture") or "") if cfg_model and os.path.isfile(cfg_model) else ""
        if cfg_arch in NEXT_GEN_ARCHITECTURES and os.path.isfile(ARGUS_NEXT_LLAMA_SERVER):
            active_bin = ARGUS_NEXT_LLAMA_SERVER
        else:
            active_bin = resolve_llama_server_binary(cfg_data.get("llama_server_bin"))

    libargus_active = binary_has_libargus(active_bin)
    if os.path.abspath(active_bin) == os.path.abspath(ARGUS_NEXT_LLAMA_SERVER):
        engine_name = "ARGUS-next CUDA + libargus" if libargus_active else "llama.cpp-next CUDA (stock)"
    elif os.path.abspath(active_bin) == os.path.abspath(ARGUS_LLAMA_SERVER):
        engine_name = "ARGUS CUDA + libargus"
    else:
        engine_name = Path(active_bin).name if active_bin else "unknown"

    return {
        "state": state,
        "status_text": status_text,
        "css_class": css_class,
        "gateway_pid": gateway_pid,
        "gateway_ok": gateway_ok,
        "backend_ok": backend_ok,
        "backend_type": backend_msg,
        "engine": engine_name,
        "libargus_active": libargus_active or bool((argus_telemetry or {}).get("enabled")),
        "argus_telemetry": argus_telemetry,
        "gateway_url": f"http://127.0.0.1:{port}",
        "upstream_url": active_upstream,
        "model_name": model_name,
        "kv_cache_type": effective_kv_type,
        "kv_managed_by": "ARGUS (libargus)" if libargus_active else "llama.cpp stock",
        "context_length": context_length,
        "vram": vram,
        "error_message": error_msg,
    }


_CONFIG_DEFAULTS = {
    "llama_server_model": None,
    "llama_server_port": 8080,
    "num_ctx": DEFAULT_LLAMA_SERVER_CTX,
    "kv_cache_type": DEFAULT_SERVER_LLAMA_KV_TYPE,
    "kv_offload": "auto",
    "spec_type": None,
    "spec_draft_n_max": 4,
    "draft_model": None,
    "flash_attn": "on",
    "load_mode": None,
    "spec_draft_p_min": None,
    "n_cpu_moe": None,
    "tensor_overrides": None,
    "threads": None,
    "threads_batch": None,
    "batch_size": None,
    "cache_ram": None,
    "mmproj": None,
    "no_mmproj_offload": "auto",
    "lora_paths": None,
    "embeddings": False,
    "pooling": "last",
    "no_warmup": True,
    "p3_min_tokens": None,
    "p3_buffers": "auto",
    "vram_profile": "balanced",
    "vram_reserve_mib": None,
    "no_host": None,
    "mmap_policy": None,
    "slot_cache_enabled": True,
    "slot_save_path": None,
    "sleep_idle_seconds": 0,
    "metrics": True,
    "webui": False,
    "nice_level": 5,
}

def apply_config(args, config_path: Path = None):
    """Fill unset arguments from the persisted config, then from defaults."""
    path = CONFIG_FILE if config_path is None else config_path
    config = {}
    try:
        config = json.loads(path.read_text())
        if not isinstance(config, dict):
            config = {}
    except (OSError, json.JSONDecodeError):
        config = {}

    kv_type = getattr(args, "kv_cache_type", None) or config.get("kv_cache_type")
    if kv_type is not None and kv_type not in LLAMA_KV_CACHE_TYPES:
        raise ValueError(
            f"kv_cache_type must be one of {', '.join(LLAMA_KV_CACHE_TYPES)}; "
            f"got {kv_type!r} (from {path})"
        )
    vram_profile = getattr(args, "vram_profile", None) or config.get("vram_profile")
    if vram_profile is not None and vram_profile not in VRAM_PROFILES:
        raise ValueError(
            f"vram_profile must be one of {', '.join(VRAM_PROFILES)}; "
            f"got {vram_profile!r} (from {path})"
        )

    for key, fallback in _CONFIG_DEFAULTS.items():
        if getattr(args, key, None) is None:
            setattr(args, key, config.get(key, fallback))
    return args


def _llama_server_answering(port: int) -> bool:
    try:
        with httpx.Client(timeout=1.0) as client:
            return client.get(f"http://127.0.0.1:{port}/health").status_code == 200
    except httpx.HTTPError:
        return False


def _default_cpu_threads() -> Tuple[int, int]:
    logical = os.cpu_count() or 4
    phys = max(2, logical // 2)
    batch = min(logical, max(phys, phys + max(1, (logical - phys) // 2)))
    return phys, batch


def plan_llama_server_launch(args) -> Tuple[List[str], Dict[str, str], Optional[str], str]:
    """argv, environment, load mode and a one-line summary for llama-server.

    Shared by ``argus_ctl.sh start`` and the systemd launcher so the two cannot
    drift apart (they had: the RAM reserve only reached one of them).
    """
    explicit_bin = getattr(args, "llama_server_bin", None)
    binary = resolve_llama_server_binary(explicit_bin)
    layout = inspect_gguf_layout(args.llama_server_model) if args.llama_server_model else {}
    arch = str(layout.get("architecture") or "")
    is_next_gen_arch = arch in NEXT_GEN_ARCHITECTURES
    if (
        not explicit_bin
        and args.llama_server_model
        and os.path.isfile(ARGUS_NEXT_LLAMA_SERVER)
        and os.access(ARGUS_NEXT_LLAMA_SERVER, os.X_OK)
        and is_next_gen_arch
    ):
        binary = ARGUS_NEXT_LLAMA_SERVER
    is_argus_bin = os.path.abspath(binary) == os.path.abspath(ARGUS_LLAMA_SERVER)
    is_next_bin = os.path.abspath(binary) == os.path.abspath(ARGUS_NEXT_LLAMA_SERVER)
    is_local_cuda_bin = is_argus_bin or is_next_bin
    has_libargus = is_argus_bin or (is_next_bin and binary_has_libargus(binary))

    raw_spec = getattr(args, "spec_type", None)
    spec_type = sanitize_spec_type(raw_spec, args.llama_server_model)
    spec_draft_n_max = getattr(args, "spec_draft_n_max", 4)
    draft_model = getattr(args, "draft_model", None)
    flash_attn = getattr(args, "flash_attn", "on")
    raw_load_mode = getattr(args, "load_mode", None)
    load_mode = raw_load_mode
    if load_mode is None or load_mode == "auto":
        load_mode = "mmap" if is_local_cuda_bin else None
    spec_draft_p_min = getattr(args, "spec_draft_p_min", None)
    webui = bool(getattr(args, "webui", False)) and is_local_cuda_bin

    phys_t, batch_t = _default_cpu_threads()
    threads = getattr(args, "threads", None) or phys_t
    threads_batch = getattr(args, "threads_batch", None) or batch_t

    mmproj = getattr(args, "mmproj", None)
    raw_no_mmproj_offload = getattr(args, "no_mmproj_offload", "auto")
    vram = get_vram_metrics()
    if raw_no_mmproj_offload in (True, "true", "on", 1):
        no_mmproj_offload = True
    elif raw_no_mmproj_offload in (False, "false", "off", 0):
        no_mmproj_offload = False
    else:
        no_mmproj_offload = bool(
            mmproj
            and vram["available"]
            and plan_mmproj_cpu_fallback(
                args.llama_server_model or "",
                mmproj,
                free_vram_mib=vram["free_mib"],
                num_ctx=args.num_ctx,
                kv_cache_type=args.kv_cache_type,
                prefer_p3_prefill=has_libargus and not is_next_gen_arch,
            )
        )

    mmproj_vram_mib = 0.0
    if mmproj and not no_mmproj_offload and os.path.isfile(mmproj):
        try:
            mmproj_vram_mib = (os.path.getsize(mmproj) / 1048576.0) + 96.0
        except OSError:
            mmproj_vram_mib = 0.0

    # inkling2 / inkling2_loop: (1) PR #32807 copies all 128 experts of shared loop-core
    # layers onto CUDA during graph_reserve when op-offload is on (~7.5 GiB OOM on 4 GB GPUs),
    # so disable op-offload; (2) explicit FP32 kq_b relative-bias tensor + permute copy takes
    # 2 * n_head * n_ctx * ubatch * 4 bytes (6.1 GiB at 64K/-ub 512), so cap -ub safely;
    # (3) 48-virtual-layer CUDA Graph instantiation needs ~350 MiB extra headroom beyond reserve.
    ubatch_size: Optional[int] = None
    no_op_offload = False
    kq_b_vram_mib = 0.0
    if is_next_gen_arch:
        no_op_offload = True
        if args.num_ctx <= 32768 and not mmproj:
            ubatch_size = 128
        elif args.num_ctx <= 65536:
            ubatch_size = 64
        else:
            ubatch_size = 32
        kq_b_vram_mib = (2.0 * 24.0 * float(args.num_ctx) * float(ubatch_size) * 4.0) / (1024.0 * 1024.0) + 350.0

    cfg_lora_scales = getattr(args, "lora_scales", None)
    cfg_lora_paths = list(getattr(args, "lora_paths", None) or [])
    cfg_lora_dirs = list(getattr(args, "lora_dirs", None) or [])
    lora_max = int(getattr(args, "lora_max_adapters", 4) or 4)
    lora_init_without_apply = bool(getattr(args, "lora_init_without_apply", False))
    lora_auto_discover = getattr(args, "lora_auto_discover", True)
    if args.llama_server_model and (cfg_lora_scales or cfg_lora_paths or lora_auto_discover):
        planned_lora_scales = plan_multi_lora_scales(
            args.llama_server_model,
            free_vram_mib=vram["free_mib"] if vram["available"] else None,
            num_ctx=args.num_ctx,
            kv_cache_type=args.kv_cache_type,
            configured_lora_scales=cfg_lora_scales,
            configured_lora_paths=cfg_lora_paths or None,
            extra_dirs=cfg_lora_dirs or None,
            max_adapters=lora_max,
        )
    else:
        planned_lora_scales = []
    lora_vram_mib = estimate_lora_vram_mib([p for p, _ in planned_lora_scales])

    n_cpu_moe = getattr(args, "n_cpu_moe", None)
    tensor_overrides: List[str] = list(getattr(args, "tensor_overrides", None) or [])
    extra_vram = mmproj_vram_mib + kq_b_vram_mib + lora_vram_mib
    vram_profile = str(getattr(args, "vram_profile", None) or "balanced")
    raw_reserve = getattr(args, "vram_reserve_mib", None)
    vram_reserve = float(raw_reserve) if raw_reserve is not None else None
    raw_p3_bufs = getattr(args, "p3_buffers", "auto")
    explicit_p3_bufs = int(raw_p3_bufs) if str(raw_p3_bufs).strip() in ("1", "2") else None
    raw_no_host = getattr(args, "no_host", None)
    explicit_no_host = None if raw_no_host is None else bool(raw_no_host)
    raw_kv_offload = getattr(args, "kv_offload", "auto")
    if raw_kv_offload in (False, "false", "off", "host", 0):
        explicit_kv_offload: Optional[bool] = False
    elif raw_kv_offload in (True, "true", "on", "gpu", 1):
        explicit_kv_offload = True
    else:
        explicit_kv_offload = None

    budget_plan = None
    if vram["available"] and args.llama_server_model and os.path.isfile(args.llama_server_model):
        budget_plan = plan_vram_budget(
            args.llama_server_model,
            free_vram_mib=vram["free_mib"],
            num_ctx=args.num_ctx,
            kv_cache_type=args.kv_cache_type,
            profile=vram_profile,
            vram_reserve_mib=vram_reserve,
            kv_offload=explicit_kv_offload,
            prefer_p3_prefill=has_libargus and not is_next_gen_arch,
            extra_vram_mib=extra_vram,
            explicit_p3_buffers=explicit_p3_bufs,
            explicit_load_mode=raw_load_mode if is_local_cuda_bin else None,
            explicit_no_host=explicit_no_host,
        )

    if n_cpu_moe is None and not tensor_overrides and budget_plan is not None:
        n_cpu_moe = budget_plan.n_cpu_moe
        tensor_overrides = list(budget_plan.tensor_overrides)
    elif n_cpu_moe is None and not tensor_overrides and vram["available"] and args.llama_server_model:
        n_cpu_moe, tensor_overrides = plan_moe_placement(
            args.llama_server_model,
            free_vram_mib=vram["free_mib"],
            num_ctx=args.num_ctx,
            kv_cache_type=args.kv_cache_type,
            prefer_p3_prefill=has_libargus and not is_next_gen_arch,
            extra_vram_mib=extra_vram,
        )

    if explicit_kv_offload is not None:
        kv_offload = explicit_kv_offload
    elif budget_plan is not None and has_libargus:
        kv_offload = budget_plan.kv_offload
    else:
        kv_offload = not (
            has_libargus
            and vram["available"]
            and bool(args.llama_server_model)
            and estimate_kv_offload_needed(
                args.llama_server_model,
                free_vram_mib=vram["free_mib"],
                num_ctx=args.num_ctx,
                kv_cache_type=args.kv_cache_type,
                prefer_p3_prefill=has_libargus and not is_next_gen_arch,
                extra_vram_mib=extra_vram,
            )
        )

    effective_no_host = bool(explicit_no_host) if explicit_no_host is not None else False
    effective_p3_bufs = explicit_p3_bufs
    if budget_plan is not None and is_local_cuda_bin:
        if raw_load_mode is None or raw_load_mode == "auto":
            load_mode = budget_plan.load_mode
        if explicit_no_host is None:
            effective_no_host = budget_plan.no_host
        if effective_p3_bufs is None:
            effective_p3_bufs = budget_plan.p3_buffers

    raw_cache_ram = getattr(args, "cache_ram", None)
    effective_cache_ram = raw_cache_ram if raw_cache_ram is not None else (1536 if is_local_cuda_bin else None)
    slot_cache_enabled = getattr(args, "slot_cache_enabled", True)
    raw_slot_path = getattr(args, "slot_save_path", None)
    slot_save_path = (str(raw_slot_path) if raw_slot_path else str(SLOTS_DIR)) if (slot_cache_enabled and is_local_cuda_bin) else None
    sleep_idle_raw = getattr(args, "sleep_idle_seconds", 0) or 0
    sleep_idle_seconds = int(sleep_idle_raw) if (is_local_cuda_bin and int(sleep_idle_raw) > 0) else None
    enable_metrics = bool(getattr(args, "metrics", True)) and is_local_cuda_bin
    embeddings = bool(getattr(args, "embeddings", False))
    pooling = str(getattr(args, "pooling", "last") or "last") if embeddings else None
    no_warmup = bool(getattr(args, "no_warmup", False)) and is_local_cuda_bin
    batch_size = getattr(args, "batch_size", None)

    cmd = llama_server_command(
        model_path=args.llama_server_model,
        port=args.llama_server_port,
        num_ctx=args.num_ctx,
        kv_cache_type=args.kv_cache_type,
        binary=binary,
        spec_type=spec_type,
        spec_draft_n_max=spec_draft_n_max,
        draft_model=draft_model,
        flash_attn=flash_attn,
        load_mode=load_mode,
        spec_draft_p_min=spec_draft_p_min,
        n_cpu_moe=n_cpu_moe,
        threads=threads,
        threads_batch=threads_batch,
        batch_size=batch_size,
        webui=webui,
        cache_ram=effective_cache_ram,
        mmproj=mmproj,
        no_mmproj_offload=no_mmproj_offload,
        lora_paths=None if planned_lora_scales else (cfg_lora_paths or None),
        lora_scales=planned_lora_scales or None,
        lora_init_without_apply=lora_init_without_apply,
        embeddings=embeddings,
        pooling=pooling,
        no_warmup=no_warmup,
        tensor_overrides=tensor_overrides or None,
        ubatch_size=ubatch_size,
        no_op_offload=no_op_offload,
        no_host=effective_no_host,
        kv_offload=kv_offload,
        slot_save_path=slot_save_path,
        sleep_idle_seconds=sleep_idle_seconds,
        metrics=enable_metrics,
    )

    env = dict(os.environ)
    if is_local_cuda_bin:
        bin_dir = str(Path(binary).parent)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:/opt/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
        # one prefill pass per request instead of one per checkpoint split (measured -31..-44 %)
        env.setdefault("ARGUS_P3_COALESCE", "1")
    if has_libargus:
        env.setdefault("ARGUS_AUTO", "1")
        env.setdefault("ARGUS_KV_VRAM_MARGIN", "268435456")
        env.setdefault("ARGUS_P3_LOG", "1")
        if effective_p3_bufs in (1, 2):
            env.setdefault("ARGUS_P3_BUFFERS", str(effective_p3_bufs))
        p3_min = getattr(args, "p3_min_tokens", None)
        if p3_min is not None and str(p3_min).strip():
            env["ARGUS_P3_MIN_TOKENS"] = str(p3_min).strip()
        mmap_pol = getattr(args, "mmap_policy", None)
        env["ARGUS_MMAP_POLICY"] = str(mmap_pol).strip() if (mmap_pol is not None and str(mmap_pol).strip()) else "normal"
        env.setdefault("ARGUS_DYNAMIC_RAM", "1")
        ram_res = getattr(args, "ram_reserve", None)
        if ram_res is not None and str(ram_res).strip():
            env["ARGUS_RAM_RESERVE_MIB"] = str(ram_res).strip()

    if tensor_overrides:
        moe_desc = "loop-core-gpu"
    else:
        moe_desc = f"ncmoe={n_cpu_moe}" if n_cpu_moe is not None else "cpu-moe"
    spec_desc = f", spec={spec_type}" if spec_type else ""
    lm_desc = f", load={load_mode}{'+repack' if effective_no_host else ''}" if load_mode else ""
    p3_desc = f", p3buf={effective_p3_bufs}" if (has_libargus and effective_p3_bufs in (1, 2)) else ""
    kv_tier_desc = " [tiered/-nkvo]" if not kv_offload else ""
    if is_next_bin:
        engine_label = "ARGUS-next CUDA+libargus" if has_libargus else "ARGUS-next CUDA"
    elif is_argus_bin:
        engine_label = "ARGUS CUDA"
    else:
        engine_label = "stock"
    summary = (
        f"{engine_label}, ctx {args.num_ctx:,}, KV {args.kv_cache_type}{kv_tier_desc}, "
        f"{moe_desc}, t={threads}/{threads_batch}{spec_desc}{lm_desc}{p3_desc}"
    )
    return cmd, env, load_mode, summary


def warm_model_page_cache(model_path: str) -> None:
    """Read the GGUF into page cache at idle IO and CPU priority, detached.

    With mmap the experts stay on disk until first touch, so the first request
    after boot paid the SATA read: a 14-token prefill took 9.7 s cold against
    0.4 s warm. BFQ honours the idle class, so this only spends disk time
    nobody else wants; the pages are ordinary clean cache the kernel can drop.
    ``setsid -f`` detaches the reader so it is never our zombie.
    """
    try:
        subprocess.run(
            ["setsid", "-f", "ionice", "-c3", "nice", "-n19", "cat", model_path],
            stdout=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"ARGUS warm-up skipped: {exc}", file=sys.stderr)


def _ensure_slot_dir_from_cmd(cmd: List[str]) -> None:
    if "--slot-save-path" in cmd:
        idx = cmd.index("--slot-save-path")
        if idx + 1 < len(cmd) and cmd[idx + 1]:
            Path(cmd[idx + 1]).mkdir(parents=True, exist_ok=True)


def _start_llama_server(args) -> None:
    """Launch ARGUS llama-server with anti-freeze VRAM/CPU scheduling."""
    cmd, env, load_mode, summary = plan_llama_server_launch(args)
    _ensure_slot_dir_from_cmd(cmd)
    print(f"🔄 Starting llama-server [{summary}]...")
    if load_mode == "mmap":
        warm_model_page_cache(args.llama_server_model)

    nice_level = int(getattr(args, "nice_level", 5) or 0)

    def _preexec() -> None:
        if nice_level > 0 and hasattr(os, "nice"):
            try:
                os.nice(nice_level)
            except OSError:
                pass

    with open(RUNTIME_DIR / "llama-server.log", "a") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
            preexec_fn=_preexec if os.name == "posix" else None,
        )
    BACKEND_PID_FILE.write_text(str(proc.pid))

    timeout_s = int(getattr(args, "llama_server_timeout", 300) or 300)
    health = f"http://127.0.0.1:{args.llama_server_port}/health"
    for _ in range(timeout_s):
        if proc.poll() is not None:
            print(f"   ❌ llama-server exited during load; see {RUNTIME_DIR / 'llama-server.log'}")
            return
        try:
            with httpx.Client(timeout=1.0) as client:
                if client.get(health).status_code == 200:
                    if load_mode == "none" and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        try:
                            mfd = os.open(args.llama_server_model, os.O_RDONLY)
                            try:
                                os.posix_fadvise(mfd, 0, 0, os.POSIX_FADV_DONTNEED)
                            finally:
                                os.close(mfd)
                        except OSError:
                            pass
                    print("   ✅ llama-server ready.")
                    return
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    print(f"   ⚠️  llama-server did not answer within {timeout_s}s.")


SYSTEMD_UNITS = ("argus-studio.service", "argus-llm.service", "argus.target")


def _systemd_managed() -> bool:
    """Whether the stack is installed as systemd user units.

    Then start/stop must go through systemctl: killing the PIDs of a unit makes
    systemd see a dead service and start it again.
    """
    try:
        return subprocess.run(
            ["systemctl", "--user", "cat", "argus.target"], capture_output=True, timeout=5
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _wait_ready(args, timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _llama_server_answering(args.llama_server_port) and get_detailed_status(args.port, args.upstream)["gateway_ok"]:
            break
        time.sleep(1.0)
    print(f"✅ Service State: {get_detailed_status(args.port, args.upstream)['status_text']}")
    print(f"   ARGUS Studio WebUI: http://127.0.0.1:{args.port}")


def cmd_start(args) -> None:
    ensure_runtime_dir()
    apply_config(args)
    info = get_detailed_status(args.port, args.upstream)

    if info["state"] == "READY":
        print(f"⚠️  ARGUS Studio is already running and READY (Port: {args.port}).")
        return
    if _systemd_managed():
        print("🚀 Starting ARGUS via systemd (argus.target)...")
        subprocess.run(["systemctl", "--user", "start", "argus.target"], check=False)
        _wait_ready(args)
        return

    backend_ok, _ = check_backend_health(args.upstream)
    if getattr(args, "llama_server_model", None):
        if not _llama_server_answering(args.llama_server_port):
            _start_llama_server(args)
        backend_ok, _ = check_backend_health(args.upstream)


    print(f"🚀 Starting ARGUS Studio WebUI on port {args.port}...")
    cmd = [
        sys.executable,
        "-m",
        "argus_cache.webui.server",
        "--port",
        str(args.port),
        "--upstream",
        args.upstream,
    ]
    with open(LOG_FILE, "w") as log_fp:
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)
    PID_FILE.write_text(str(proc.pid))

    for _ in range(40):
        time.sleep(0.1)
        if get_detailed_status(args.port, args.upstream)["gateway_ok"]:
            break

    final_st = get_detailed_status(args.port, args.upstream)
    print(f"✅ Service State: {final_st['status_text']}")
    print(f"   ARGUS Studio WebUI: http://127.0.0.1:{args.port}")
    print(f"   LLM OpenAI API:     http://127.0.0.1:{args.llama_server_port}")
    print("   Terminal Chat:      ./scripts/argus_ctl.sh chat")


def cmd_stop(args) -> None:
    if _systemd_managed():
        subprocess.run(["systemctl", "--user", "stop", *SYSTEMD_UNITS], check=False)
        print("✅ ARGUS stopped (systemd units down; they stay down until started again).")
        return
    pid = get_stored_pid(PID_FILE)
    print(f"🛑 Stopping ARGUS Gateway (PID: {pid or 'all'})...")

    backend_pid = get_stored_pid(BACKEND_PID_FILE)
    backend_port = int(getattr(args, "llama_server_port", None) or 8080)
    if backend_pid:
        try:
            os.kill(backend_pid, signal.SIGTERM)
            for _ in range(80):
                time.sleep(0.1)
                os.kill(backend_pid, 0)
        except OSError:
            pass
        BACKEND_PID_FILE.unlink(missing_ok=True)
    elif _llama_server_answering(backend_port):
        subprocess.run(["fuser", "-k", "-TERM", f"{backend_port}/tcp"], capture_output=True)
        for _ in range(80):
            if not _llama_server_answering(backend_port):
                break
            time.sleep(0.1)

    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(15):
                time.sleep(0.1)
                os.kill(pid, 0)
        except OSError:
            pass

    PID_FILE.unlink(missing_ok=True)
    subprocess.run(["fuser", "-k", f"{args.port}/tcp"], capture_output=True)
    time.sleep(0.2)
    print("✅ ARGUS Gateway stopped (Offline). VRAM & RAM released.")


def cmd_restart(args) -> None:
    if _systemd_managed():
        apply_config(args)
        subprocess.run(["systemctl", "--user", "restart", "argus-llm.service", "argus-studio.service"], check=False)
        _wait_ready(args)
        return
    cmd_stop(args)
    time.sleep(0.5)
    cmd_start(args)


def cmd_status(args) -> None:
    info = get_detailed_status(args.port, args.upstream)

    if getattr(args, "json", False):
        print(json.dumps(info, indent=2))
        return

    print("\n" + "=" * 60)
    print("                ARGUS AI TELEMETRY & STATUS")
    print("=" * 60)
    print(f"  Operational State:  {info['status_text']}")
    print(f"  Gateway URL:        {info['gateway_url']} ({'🟢 OK' if info['gateway_ok'] else '🔴 Down'})")
    print(f"  LLM Backend:        {info['upstream_url']} ({'🟢 OK' if info['backend_ok'] else '🟡 ' + info['backend_type']})")
    print(f"  Active Model:       {info['model_name']}")
    print(f"  Engine:             {info['engine']}")
    print(f"  KV Cache Type:      {info['kv_cache_type']} ({info['kv_managed_by']})")
    ctx = info["context_length"]
    print(f"  Context Length:     {ctx:,}" if ctx else "  Context Length:     (no model loaded)")
    at = info.get("argus_telemetry") or {}
    if at.get("enabled"):
        segs = []
        if at.get("ram_total_layers"):
            loop_tag = " [loop-core]" if at.get("ram_loop_prioritized") else ""
            segs.append(f"RAM {at.get('ram_pinned_layers', 0)}/{at['ram_total_layers']}L{loop_tag}")
        if at.get("kv_total_cells"):
            segs.append(f"KV mirror {at.get('kv_mirror_cells', 0)}/{at['kv_total_cells']} ({at.get('kv_mirror_mib', 0):.0f} MiB)")
        if at.get("p3_ready"):
            segs.append(f"P3 calls={at.get('p3_calls', 0)}")
        if at.get("ram_reclaimed_mib"):
            segs.append(f"reclaimed {at['ram_reclaimed_mib']:.0f} MiB")
        if segs:
            print(f"  libargus Runtime:   {' | '.join(segs)}")

    v = info["vram"]
    if v["available"]:
        print(f"  GPU Hardware:       {v['gpu_name']}")
        print(f"  VRAM Allocation:    {v['used_mib']} / {v['total_mib']} MiB ({v['utilization_pct']}%, free {v['free_mib']} MiB)")
    else:
        print("  GPU Hardware:       CPU Mode")

    if info["error_message"]:
        print(f"  Notice:             ⚠️  {info['error_message']}")
    print("=" * 60 + "\n")


def _ensure_backend_for_interactive(args) -> str:
    apply_config(args)
    base_url = args.upstream.rstrip("/")
    if not check_backend_health(base_url)[0]:
        print("🔄 Backend kapalı, ARGUS otomatik başlatılıyor...")
        cmd_start(args)
    return base_url


def cmd_web(args) -> int:
    apply_config(args)
    if not get_detailed_status(args.port, args.upstream)["gateway_ok"]:
        print("🔄 ARGUS Studio kapalı, otomatik başlatılıyor...")
        cmd_start(args)
    ui_url = f"http://127.0.0.1:{args.port}"
    print(f"🌐 ARGUS Studio WebUI: {ui_url}")
    subprocess.Popen(["xdg-open", ui_url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def cmd_chat(args) -> int:
    """Interactive streaming terminal chat with optional single-pass VoC dynamic-K routing."""
    from argus_cache.chat_cli import run_terminal_chat

    base_url = _ensure_backend_for_interactive(args)
    return run_terminal_chat(
        base_url,
        prompt=getattr(args, "prompt", None),
        system=getattr(args, "system", None),
        temp=getattr(args, "temp", 0.6),
        think=bool(getattr(args, "think", False)),
        voc=bool(getattr(args, "voc", False)),
        voc_dir=getattr(args, "voc_dir", None),
        moe_top_k=int(getattr(args, "moe_top_k", 0) or 0),
        think_k=int(getattr(args, "think_k", 4) or 4),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ARGUS AI service controller")
    parser.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT, help=f"Studio port (default: {DEFAULT_GATEWAY_PORT})")
    parser.add_argument("--upstream", type=str, default=DEFAULT_UPSTREAM_URL, help="Upstream OpenAI API endpoint")
    parser.add_argument("--json", action="store_true", help="Output status in JSON format")

    subparsers = parser.add_subparsers(dest="action", required=True)
    start_parser = subparsers.add_parser("start", help="Start ARGUS Gateway and tuned llama-server")
    start_parser.add_argument("--llama-server-model", type=str, default=None)
    start_parser.add_argument("--llama-server-port", type=int, default=None)
    start_parser.add_argument("--llama-server-bin", type=str, default=None)
    start_parser.add_argument("--llama-server-timeout", type=int, default=300)
    start_parser.add_argument("--num-ctx", type=int, default=None)
    start_parser.add_argument("--kv-cache-type", type=str, default=None)
    start_parser.add_argument("--n-cpu-moe", type=int, default=None, help="CPU MoE layer count (-ncmoe); auto-planned if omitted")
    start_parser.add_argument("--threads", type=int, default=None)
    start_parser.add_argument("--threads-batch", type=int, default=None)
    start_parser.add_argument("--spec-type", type=str, default=None)
    start_parser.add_argument("--spec-draft-n-max", type=int, default=None)
    start_parser.add_argument("--draft-model", type=str, default=None)
    start_parser.add_argument("--flash-attn", type=str, choices=["on", "off", "auto"], default=None)
    start_parser.add_argument("--load-mode", type=str, choices=["auto", "none", "mmap", "mlock", "mmap+mlock"], default=None)
    start_parser.add_argument("--cache-ram", type=int, default=None, help="Prompt cache RAM limit in MiB (default: 1536 for ARGUS)")
    start_parser.add_argument("--p3-min-tokens", type=str, default=None, help="ARGUS_P3_MIN_TOKENS ('auto' or integer e.g. 64, 128, 256, 512)")
    start_parser.add_argument("--mmap-policy", type=str, choices=["random", "normal", "sequential"], default=None)
    start_parser.add_argument("--spec-draft-p-min", type=float, default=None)
    start_parser.add_argument("--no-webui", dest="webui", action="store_false", default=None)


    chat_parser = subparsers.add_parser("chat", help="Interactive terminal chat with the loaded ARGUS model")
    chat_parser.add_argument("--think", action="store_true", help="Enable extended thinking mode")
    chat_parser.add_argument("--voc", action="store_true", help="Enable single-pass VoC dynamic-K routing")
    chat_parser.add_argument("--voc-dir", type=str, default=None, help="Directory with voc_gate_q40.npz")
    chat_parser.add_argument("--k", dest="moe_top_k", type=int, default=0, help="Fixed moe_top_k override (e.g. 2/4/8)")
    chat_parser.add_argument("--think-k", type=int, default=4, choices=[4, 8], help="Active experts when VoC enables thinking")
    chat_parser.add_argument("--temp", type=float, default=0.6)
    chat_parser.add_argument("--system", type=str, default=None)
    chat_parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt")

    subparsers.add_parser("web", help="Open the embedded ARGUS WebUI in the default browser")
    subparsers.add_parser("stop", help="Stop ARGUS Gateway & backend")
    status_parser = subparsers.add_parser("status", help="Get operational status and telemetry")
    status_parser.add_argument("--json", action="store_true")
    subparsers.add_parser("restart", help="Restart ARGUS service")

    args = parser.parse_args()
    actions = {
        "start": cmd_start,
        "stop": cmd_stop,
        "status": cmd_status,
        "chat": cmd_chat,
        "web": cmd_web,
        "restart": cmd_restart,
    }
    rc = actions[args.action](args)
    if isinstance(rc, int) and rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()

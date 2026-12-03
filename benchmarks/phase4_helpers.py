"""Shared telemetry, GGUF metadata, safety-gate, and server lifecycle helpers for ARGUS Phase 4."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import statistics
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

ROOT = Path(__file__).resolve().parents[1]
SERVER_BIN = ROOT / "scratch/llama.cpp-next/build-cuda/bin/llama-server"

MODELS: Dict[str, Dict[str, Any]] = {
    "gemma4": {
        "name": "Gemma 4 26B Q4_0",
        "path": ROOT / "scratch/models/gemma-4-26B_q4_0-it.gguf",
        "ncmoe_default": 30,
        "n_layers": 30,
        "n_experts": 128,
        "default_k": 8,
        "ks": [8, 4, 2],
        "extra_args": [],
    },
    "qwen36": {
        "name": "Qwen 3.6 35B Q4_K_S",
        "path": ROOT / "scratch/models/Qwen3.6-35B-A3B-uncensored-heretic.i1-Q4_K_S.gguf",
        "ncmoe_default": 40,
        "n_layers": 40,
        "n_experts": 256,
        "default_k": 8,
        "ks": [8, 4, 2],
        "extra_args": [],
    },
}


# ---------------------------------------------------------------------------
# Minimal pure-stdlib GGUF v2/v3 reader for exact n_ctx_train & expert bytes
# ---------------------------------------------------------------------------

_GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    # type_id: (block_size, type_size_bytes)
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}


def read_gguf_expert_and_ctx_info(gguf_path: Path) -> Dict[str, Any]:
    """Read exact GGUF header metadata + blk.0 expert tensor sizes (zero external deps)."""
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{gguf_path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def _read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8", errors="replace")

        def _skip_val(vtype: int) -> Any:
            if vtype == 0:
                return struct.unpack("<B", f.read(1))[0]
            if vtype == 1:
                return struct.unpack("<b", f.read(1))[0]
            if vtype == 2:
                return struct.unpack("<H", f.read(2))[0]
            if vtype == 3:
                return struct.unpack("<h", f.read(2))[0]
            if vtype == 4:
                return struct.unpack("<I", f.read(4))[0]
            if vtype == 5:
                return struct.unpack("<i", f.read(4))[0]
            if vtype == 6:
                return struct.unpack("<f", f.read(4))[0]
            if vtype == 7:
                return struct.unpack("<?", f.read(1))[0]
            if vtype == 8:
                return _read_str()
            if vtype == 9:
                etype, elen = struct.unpack("<IQ", f.read(12))
                if etype in (0, 1, 7):
                    f.seek(elen, os.SEEK_CUR)
                elif etype in (2, 3):
                    f.seek(elen * 2, os.SEEK_CUR)
                elif etype in (4, 5, 6):
                    f.seek(elen * 4, os.SEEK_CUR)
                elif etype in (10, 11, 12):
                    f.seek(elen * 8, os.SEEK_CUR)
                else:
                    for _ in range(elen):
                        _skip_val(etype)
                return f"<array[{elen}]>"
            if vtype == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if vtype == 11:
                return struct.unpack("<q", f.read(8))[0]
            if vtype == 12:
                return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unknown GGUF value type {vtype}")

        kv: Dict[str, Any] = {}
        wanted_suffixes = (
            "general.architecture",
            "context_length",
            "block_count",
            "expert_count",
            "expert_used_count",
            "embedding_length",
            "expert_feed_forward_length",
        )
        for _ in range(n_kv):
            k = _read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _skip_val(vtype)
            if any(k.endswith(s) for s in wanted_suffixes):
                kv[k] = val

        arch = str(kv.get("general.architecture", "unknown"))
        n_ctx_train = int(kv.get(f"{arch}.context_length", 0))
        n_layers = int(kv.get(f"{arch}.block_count", 0))
        n_experts = int(kv.get(f"{arch}.expert_count", 0))
        n_expert_used = int(kv.get(f"{arch}.expert_used_count", 0))

        # Parse tensor infos to compute EXACT bytes per expert across all layers
        total_expert_bytes = 0
        blk0_expert_bytes = 0
        blk0_tensors: List[Dict[str, Any]] = []
        for _ in range(n_tensors):
            tname = _read_str()
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ttype, _offset = struct.unpack("<IQ", f.read(12))
            if "_exps.weight" in tname and ttype in _GGML_TYPE_INFO:
                bs, ts = _GGML_TYPE_INFO[ttype]
                ne0 = dims[0]
                nrows = 1
                for d in dims[1:]:
                    nrows *= d
                nbytes = (ne0 // bs) * ts * nrows
                total_expert_bytes += nbytes
                if tname.startswith("blk.0."):
                    blk0_expert_bytes += nbytes
                    blk0_tensors.append(
                        {"name": tname, "dims": list(dims), "ggml_type": ttype, "nbytes": nbytes}
                    )

        per_expert_bytes = (
            blk0_expert_bytes / max(1, n_experts)
            if blk0_expert_bytes > 0
            else total_expert_bytes / max(1, n_layers * max(1, n_experts))
        )
        return {
            "path": str(gguf_path),
            "file_size_gib": round(gguf_path.stat().st_size / (1024**3), 3),
            "gguf_version": version,
            "architecture": arch,
            "n_ctx_train": n_ctx_train,
            "n_layers": n_layers,
            "n_experts": n_experts,
            "n_expert_used": n_expert_used,
            "total_expert_gib": round(total_expert_bytes / (1024**3), 3),
            "blk0_all_experts_mib": round(blk0_expert_bytes / (1024**2), 2),
            "expert_bytes": int(round(per_expert_bytes)),
            "expert_mib": round(per_expert_bytes / (1024**2), 4),
            "blk0_tensors": blk0_tensors,
        }


# ---------------------------------------------------------------------------
# Hardware, GPU, RAM, PSI, and Desktop Jitter Samplers
# ---------------------------------------------------------------------------


def git_info() -> Dict[str, Any]:
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    return {"git_sha": sha, "git_dirty": dirty}


def sample_gpu() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.free,memory.total,"
                "temperature.gpu,clocks.sm,power.draw,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "driver": parts[1],
            "vram_used_mib": float(parts[2]),
            "vram_free_mib": float(parts[3]),
            "vram_total_mib": float(parts[4]),
            "temp_c": float(parts[5]),
            "sm_clock_mhz": float(parts[6]),
            "power_w": float(parts[7]) if parts[7] not in ("N/A", "[N/A]") else None,
            "throttle_mask": parts[8],
        }
    except Exception as exc:
        return {"error": str(exc)}


def sample_meminfo() -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            k = parts[0][:-1]
            if k in ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "Cached", "Active(file)"):
                out[k] = round(int(parts[1]) / 1024.0, 1)
    if "SwapTotal" in out and "SwapFree" in out:
        out["SwapUsed"] = round(out["SwapTotal"] - out["SwapFree"], 1)
    return out


def sample_proc_stats(pid: int) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            for key in ("VmRSS", "VmSwap", "VmHWM"):
                if line.startswith(f"{key}:"):
                    res[f"{key}_mib"] = round(int(line.split()[1]) / 1024.0, 1)
        stat_txt = Path(f"/proc/{pid}/stat").read_text()
        rparen = stat_txt.rfind(")")
        fields = stat_txt[rparen + 2 :].split()
        res["minflt"] = int(fields[7])
        res["majflt"] = int(fields[9])
    except OSError:
        pass
    return res


def sample_psi() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for kind in ("cpu", "memory", "io"):
        p = Path(f"/proc/pressure/{kind}")
        if not p.exists():
            continue
        entry: Dict[str, Any] = {}
        for line in p.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            scope = parts[0]
            kv = {}
            for tok in parts[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = float(v) if "." in v else int(v)
            entry[scope] = kv
        out[kind] = entry
    return out


def sample_cpu_iowait_raw() -> Tuple[int, int]:
    """Return (iowait_ticks, total_ticks) from /proc/stat."""
    line = Path("/proc/stat").read_text().splitlines()[0]
    nums = [int(x) for x in line.split()[1:]]
    return nums[4], sum(nums)


def psi_delta(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for kind in ("cpu", "memory", "io"):
        if kind not in before or kind not in after:
            continue
        out[kind] = {}
        for scope in ("some", "full"):
            if scope in before[kind] and scope in after[kind]:
                dt_us = after[kind][scope].get("total", 0) - before[kind][scope].get("total", 0)
                out[kind][scope] = {
                    "delta_ms": round(max(0, dt_us) / 1000.0, 2),
                    "after_avg10": after[kind][scope].get("avg10", 0.0),
                }
    return out


class BackgroundMonitor:
    """Samples GPU VRAM/temp/clock/power, MemAvailable, VmSwap, and optional 10ms wakeup jitter."""

    def __init__(self, pid: Optional[int] = None, interval_s: float = 0.25, jitter_probe: bool = False):
        self.pid = pid
        self.interval_s = interval_s
        self.jitter_probe = jitter_probe
        self._stop = threading.Event()
        self._t_mon: Optional[threading.Thread] = None
        self._t_jit: Optional[threading.Thread] = None
        self.gpu_samples: List[Dict[str, Any]] = []
        self.mem_avail_min_mib: float = 1e9
        self.swap_start_mib: float = sample_meminfo().get("SwapUsed", 0.0)
        self.swap_max_delta_mib: float = 0.0
        self.vm_rss_peak_mib: float = 0.0
        self.vm_swap_peak_mib: float = 0.0
        self.jitter_ms: List[float] = []
        self.iowait_start = sample_cpu_iowait_raw()
        self.psi_start = sample_psi()
        self.resource_tripped: Optional[str] = None

    def start(self) -> None:
        self._t_mon = threading.Thread(target=self._run_mon, daemon=True)
        self._t_mon.start()
        if self.jitter_probe:
            self._t_jit = threading.Thread(target=self._run_jitter, daemon=True)
            self._t_jit.start()

    def _run_mon(self) -> None:
        while not self._stop.is_set():
            g = sample_gpu()
            if "vram_used_mib" in g:
                self.gpu_samples.append(g)
            m = sample_meminfo()
            avail = m.get("MemAvailable", 1e9)
            if avail < self.mem_avail_min_mib:
                self.mem_avail_min_mib = avail
            sdelta = max(0.0, m.get("SwapUsed", 0.0) - self.swap_start_mib)
            if sdelta > self.swap_max_delta_mib:
                self.swap_max_delta_mib = sdelta
            if self.pid is not None:
                ps = sample_proc_stats(self.pid)
                self.vm_rss_peak_mib = max(self.vm_rss_peak_mib, float(ps.get("VmRSS_mib", 0.0)))
                self.vm_swap_peak_mib = max(self.vm_swap_peak_mib, float(ps.get("VmSwap_mib", 0.0)))
            if avail < 2048.0:
                self.resource_tripped = f"MemAvailable dropped to {avail:.0f} MiB (< 2048 MiB)"
            elif sdelta > 64.0:
                self.resource_tripped = f"System SwapUsed delta {sdelta:.1f} MiB (> 64 MiB)"
            self._stop.wait(self.interval_s)

    def _run_jitter(self) -> None:
        target_s = 0.010
        while not self._stop.is_set():
            t0 = time.monotonic()
            time.sleep(target_s)
            dt_ms = (time.monotonic() - t0 - target_s) * 1000.0
            self.jitter_ms.append(max(0.0, dt_ms))

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._t_mon:
            self._t_mon.join(timeout=3.0)
        if self._t_jit:
            self._t_jit.join(timeout=3.0)
        iow1, tot1 = sample_cpu_iowait_raw()
        diow = max(0, iow1 - self.iowait_start[0])
        dtot = max(1, tot1 - self.iowait_start[1])
        iowait_pct = round(100.0 * diow / dtot, 2)
        psi_end = sample_psi()

        vram_vals = [g["vram_used_mib"] for g in self.gpu_samples]
        temp_vals = [g["temp_c"] for g in self.gpu_samples]
        clk_vals = [g["sm_clock_mhz"] for g in self.gpu_samples]
        pwr_vals = [g["power_w"] for g in self.gpu_samples if g.get("power_w") is not None]

        thermal_warn = False
        if temp_vals and clk_vals:
            if max(temp_vals) > 78.0 or (clk_vals[0] > 0 and min(clk_vals) < clk_vals[0] * 0.85):
                thermal_warn = True

        out: Dict[str, Any] = {
            "gpu_vram_peak_mib": round(max(vram_vals), 1) if vram_vals else None,
            "gpu_temp_start_c": temp_vals[0] if temp_vals else None,
            "gpu_temp_end_c": temp_vals[-1] if temp_vals else None,
            "gpu_temp_max_c": max(temp_vals) if temp_vals else None,
            "gpu_sm_clock_start_mhz": clk_vals[0] if clk_vals else None,
            "gpu_sm_clock_min_mhz": min(clk_vals) if clk_vals else None,
            "gpu_sm_clock_end_mhz": clk_vals[-1] if clk_vals else None,
            "gpu_power_mean_w": round(statistics.mean(pwr_vals), 2) if pwr_vals else None,
            "thermal_or_clock_drift_warning": thermal_warn,
            "mem_available_min_mib": round(self.mem_avail_min_mib, 1) if self.mem_avail_min_mib < 1e8 else None,
            "system_swap_delta_max_mib": round(self.swap_max_delta_mib, 1),
            "proc_vm_rss_peak_mib": round(self.vm_rss_peak_mib, 1),
            "proc_vm_swap_peak_mib": round(self.vm_swap_peak_mib, 1),
            "iowait_pct": iowait_pct,
            "psi": psi_delta(self.psi_start, psi_end),
            "resource_tripped": self.resource_tripped,
        }
        if self.jitter_ms:
            s = sorted(self.jitter_ms)
            n = len(s)
            out["desktop_wakeup_jitter_ms"] = {
                "samples": n,
                "median": round(statistics.median(s), 3),
                "p95": round(s[min(n - 1, int(0.95 * n))], 3),
                "p99": round(s[min(n - 1, int(0.99 * n))], 3),
                "max": round(s[-1], 3),
            }
        return out


def stats_summary(vals: Sequence[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0}
    s = sorted(float(v) for v in vals)
    n = len(s)
    q1 = s[max(0, int(0.25 * (n - 1)))]
    q3 = s[min(n - 1, int(0.75 * (n - 1)))]
    p95 = s[min(n - 1, int(math.ceil(0.95 * n) - 1))]
    return {
        "n": n,
        "mean": round(statistics.mean(s), 3),
        "median": round(statistics.median(s), 3),
        "p95": round(p95, 3),
        "iqr": round(q3 - q1, 3),
        "stddev": round(statistics.stdev(s), 3) if n > 1 else 0.0,
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "samples": [round(x, 3) for x in vals],
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class ManagedServer:
    proc: subprocess.Popen
    port: int
    log_path: Path
    argv: List[str]
    env_overrides: Dict[str, str]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def read_log(self) -> str:
        return self.log_path.read_text(errors="replace") if self.log_path.exists() else ""


def launch_server(
    model_key: str,
    *,
    ctx: int = 32768,
    ncmoe: Optional[int] = None,
    batch: Optional[int] = None,
    ubatch: Optional[int] = None,
    kv_type: str = "q4_0",
    threads: int = 4,
    threads_batch: int = 6,
    load_mode: str = "none",
    env_overrides: Optional[Dict[str, str]] = None,
    log_path: Path,
    wait_s: int = 180,
) -> ManagedServer:
    meta = MODELS[model_key]
    port = free_port()
    nc = meta["ncmoe_default"] if ncmoe is None else ncmoe
    argv = [
        str(SERVER_BIN),
        "-m", str(meta["path"]),
        "-c", str(ctx),
        "-np", "1",
        "-ngl", "99",
        "-ncmoe", str(nc),
        "-nkvo",
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-t", str(threads),
        "-tb", str(threads_batch),
        "--load-mode", load_mode,
        "--port", str(port),
        "--no-warmup",
    ]
    if batch is not None:
        argv += ["-b", str(batch)]
    if ubatch is not None:
        argv += ["-ub", str(ubatch)]
    argv += list(meta.get("extra_args", []))

    bin_dir = str(SERVER_BIN.parent)
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": f"{bin_dir}:/opt/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""),
        "ARGUS_AUTO": "1",
        "ARGUS_P3_BUFFERS": "2",
        **(env_overrides or {}),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sink = log_path.open("w")
    proc = subprocess.Popen(argv, env=env, stdout=sink, stderr=subprocess.STDOUT)
    srv = ManagedServer(proc=proc, port=port, log_path=log_path, argv=argv, env_overrides=dict(env_overrides or {}))

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            sink.close()
            raise RuntimeError(
                f"llama-server exited early (rc={proc.returncode}):\n{srv.read_log()[-2500:]}"
            )
        try:
            r = httpx.get(f"{srv.base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return srv
        except Exception:
            pass
        time.sleep(0.3)

    srv.stop()
    raise TimeoutError(f"llama-server did not become healthy within {wait_s}s:\n{srv.read_log()[-2500:]}")


def server_reset(base_url: str, *, profile: bool = True, expert_stats: bool = False, flush_trace: bool = False, truncate_trace: bool = False) -> Dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        r = client.post(
            f"{base_url}/argus/reset",
            json={
                "profile": profile,
                "expert_stats": expert_stats,
                "flush_trace": flush_trace,
                "truncate_trace": truncate_trace,
            },
        )
        r.raise_for_status()
        return r.json()


def server_props(base_url: str) -> Dict[str, Any]:
    with httpx.Client(timeout=15.0) as client:
        r = client.get(f"{base_url}/props")
        r.raise_for_status()
        return r.json()


def server_expert_stats(base_url: str) -> Dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        r = client.get(f"{base_url}/argus/expert-stats")
        r.raise_for_status()
        return r.json()


def server_completion(
    base_url: str,
    prompt: str,
    *,
    n_predict: int,
    moe_top_k: int = 0,
    cache_prompt: bool = False,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
    }
    if moe_top_k > 0:
        payload["moe_top_k"] = moe_top_k
    with httpx.Client(timeout=timeout_s) as client:
        r = client.post(f"{base_url}/completion", json=payload)
        r.raise_for_status()
        data = r.json()
    timings = data.get("timings") or {}
    return {
        "content": data.get("content", ""),
        "prompt_n": int(timings.get("prompt_n") or 0),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 2),
        "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "predicted_n": int(timings.get("predicted_n") or 0),
        "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 2),
        "predicted_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "cache_n": int(timings.get("cache_n") or 0),
    }


def server_chat(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int,
    moe_top_k: int = 0,
    enable_thinking: bool = False,
    cache_prompt: bool = False,
    timeout_s: float = 360.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if moe_top_k > 0:
        payload["moe_top_k"] = moe_top_k
    with httpx.Client(timeout=timeout_s) as client:
        r = client.post(f"{base_url}/v1/chat/completions", json=payload)
        r.raise_for_status()
        data = r.json()
    timings = data.get("timings") or {}
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "prompt_n": int(timings.get("prompt_n") or 0),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 2),
        "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "predicted_n": int(timings.get("predicted_n") or 0),
        "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 2),
        "predicted_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "cache_n": int(timings.get("cache_n") or 0),
    }


def calibrate_exact_token_prompt(base_url: str, seed_text: str, exact_tokens: int) -> Tuple[str, int]:
    """Use the live server's /tokenize + /detokenize to construct a prompt whose tokenized length
    equals `exact_tokens` (+/- 1 token due to BOS)."""
    with httpx.Client(timeout=60.0) as client:
        r = client.post(f"{base_url}/tokenize", json={"content": seed_text, "add_special": False})
        r.raise_for_status()
        toks = r.json().get("tokens", [])
        while len(toks) < exact_tokens + 16:
            seed_text = seed_text + "\n" + seed_text
            r = client.post(f"{base_url}/tokenize", json={"content": seed_text, "add_special": False})
            r.raise_for_status()
            toks = r.json().get("tokens", [])
        trimmed = toks[: max(1, exact_tokens - 1)]
        r2 = client.post(f"{base_url}/detokenize", json={"tokens": trimmed})
        r2.raise_for_status()
        text = r2.json().get("content", "")
        r3 = client.post(f"{base_url}/tokenize", json={"content": text, "add_special": True})
        r3.raise_for_status()
        actual = len(r3.json().get("tokens", []))
        return text, actual


def parse_p3_log_entries(log_text: str) -> List[Dict[str, Any]]:
    pat = re.compile(
        r"ARGUS P3 SUMMARY \(bufs=(\d+), ubatches=(\d+)\): wall=([\d.]+)ms, wait/load=([\d.]+)ms, compute=([\d.]+)ms"
    )
    entries = []
    for m in pat.finditer(log_text):
        entries.append(
            {
                "bufs": int(m.group(1)),
                "ubatches": int(m.group(2)),
                "wall_ms": float(m.group(3)),
                "wait_load_ms": float(m.group(4)),
                "compute_ms": float(m.group(5)),
            }
        )
    return entries


def parse_cuda_graph_debug(log_text: str) -> Dict[str, int]:
    return {
        "reused": len(re.findall(r"CUDA Graph id \d+ reused", log_text)),
        "disabled_unsupported": len(re.findall(r"disabling CUDA graphs", log_text)),
        "graph_capture_or_inst": len(re.findall(r"cudaGraphInstantiate|Capture", log_text)),
    }

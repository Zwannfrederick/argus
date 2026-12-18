#!/usr/bin/env python3
"""Reproducible paired A/B/C P3 benchmark harness (repository-native, zero personal paths).

Measures cold (`POSIX_FADV_DONTNEED`) and warm RAM-resident prefill & decode regimes with
n >= 3 paired repeats, streaming TTFT, VRAM/RSS peak, swap delta, memory PSI, page faults,
storage read_bytes, P3 DMA wait/compute telemetry, output SHA-256, and needle accuracy.

Usage:
    python3 benchmarks/p3_paired_bench.py \
        --model scratch/models/gemma-4-26B_q4_0-it.gguf \
        --n-ctx 32768 --kv-type q8_0 --ncmoe 30 --repeats 3 --out /tmp/gemma_p3.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
NEEDLE_CODE = "ZEPHYR-8419"


def find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_needle_prompt(target_chars: int = 31000) -> str:
    para = (
        "Heterogeneous LLM inference coordinates discrete GPU VRAM and host DDR memory across "
        "quantized MoE layers. Layer-major scheduling amortizes PCIe transfers across prompt chunks "
        "while preserving recurrent and KV cache consistency. Mobile GDDR6 delivers roughly 192 GB/s "
        "whereas PCIe Gen3 x4 sustains around 3.2 GB/s effective host-to-device throughput.\n"
    )
    parts = ["[ARCHIVE START]\n"]
    while sum(len(x) for x in parts) < target_chars // 2:
        parts.append(para)
    parts.append(f"\n[CALIBRATION ENTRY] The exact calibration passkey is {NEEDLE_CODE}.\n\n")
    while sum(len(x) for x in parts) < target_chars:
        parts.append(para)
    parts.append("\nQuestion: Repeat ONLY the exact calibration passkey from the archive.\nAnswer:")
    return "".join(parts)


def read_proc_faults(pid: int) -> tuple[int, int]:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        fields = raw[raw.rfind(")") + 2:].split()
        return int(fields[7]), int(fields[9])
    except Exception:
        return -1, -1


def read_proc_io_read_bytes(pid: int) -> int:
    try:
        for ln in Path(f"/proc/{pid}/io").read_text(encoding="utf-8").splitlines():
            if ln.startswith("read_bytes:"):
                return int(ln.split(":", 1)[1].strip())
    except Exception:
        pass
    return -1


def read_meminfo() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) >= 2:
                out[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
    except Exception:
        pass
    return out


def read_mem_psi_some_avg10() -> float | None:
    try:
        for ln in Path("/proc/pressure/memory").read_text(encoding="utf-8").splitlines():
            if ln.startswith("some "):
                m = re.search(r"avg10=([0-9.]+)", ln)
                if m:
                    return float(m.group(1))
    except Exception:
        pass
    return None


def read_gpu_vram_used_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def evict_model_page_cache(model_path: Path) -> list[str]:
    m = re.match(r"^(.+)-\d{5}-of-(\d{5})\.gguf$", model_path.name)
    shards = sorted(model_path.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [model_path]
    evicted = []
    for sp in shards:
        fd = os.open(str(sp), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            evicted.append(sp.name)
        finally:
            os.close(fd)
    return evicted


def stream_completion(port: int, prompt: str, n_predict: int, cache_prompt: bool) -> dict[str, Any]:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first = None
    chunks: list[str] = []
    final_obj: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            js = ln[5:].strip()
            if not js or js == "[DONE]":
                continue
            obj = json.loads(js)
            piece = obj.get("content", "")
            if piece and t_first is None:
                t_first = time.monotonic()
            chunks.append(piece)
            if obj.get("stop"):
                final_obj = obj
    t1 = time.monotonic()
    content = "".join(chunks)
    tim = final_obj.get("timings", {})
    return {
        "sha16": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        "needle_ok": NEEDLE_CODE in content,
        "ttft_ms": round(((t_first or t1) - t0) * 1000.0, 2),
        "wall_ms": round((t1 - t0) * 1000.0, 2),
        "prompt_n": tim.get("prompt_n"),
        "prompt_ms": tim.get("prompt_ms"),
        "prompt_per_second": tim.get("prompt_per_second"),
        "predicted_n": tim.get("predicted_n"),
        "predicted_per_second": tim.get("predicted_per_second"),
    }


def parse_p3_log(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m = re.findall(
        r"Zwaan P3 SUMMARY \(bufs=(\d+), ubatches=(\d+)\): wall=([0-9.]+)ms, wait/load=([0-9.]+)ms, compute=([0-9.]+)ms(?:, h2d_mib=([0-9.]+))?",
        text,
    )
    if m:
        bufs, ubs, wall, wait_l, comp, h2d = m[-1]
        out.update(
            {
                "p3_bufs": int(bufs),
                "p3_ubatches": int(ubs),
                "p3_wall_ms": float(wall),
                "p3_wait_load_ms": float(wait_l),
                "p3_compute_ms": float(comp),
                "p3_h2d_mib": float(h2d) if h2d else None,
            }
        )
    return out


def run_trial(args: argparse.Namespace, mode: str, prompt: str, cold: bool) -> dict[str, Any]:
    model_p = Path(args.model)
    if cold:
        evict_model_page_cache(model_p)
    port = find_free_port()
    env = dict(os.environ)
    env["ARGUS_AUTO"] = "1"
    env["ARGUS_P3_LOG"] = "1"
    if mode == "p3_off":
        env["ARGUS_LAYER_PREFILL"] = "0"
    elif mode == "p3_buf1":
        env["ARGUS_LAYER_PREFILL"] = "1"
        env["ARGUS_P3_BUFFERS"] = "1"
    elif mode == "p3_buf2":
        env["ARGUS_LAYER_PREFILL"] = "1"
        env["ARGUS_P3_BUFFERS"] = "2"

    cmd = [
        args.server_bin,
        "-m", str(model_p),
        "-c", str(args.n_ctx),
        "-b", str(args.n_batch),
        "-ub", str(args.n_ubatch),
        "-np", "1",
        "-fa", "on",
        "-ctk", args.kv_type,
        "-ctv", args.kv_type,
        "-ngl", str(args.ngl),
        "-t", str(args.threads),
        "-tb", str(args.threads_batch),
        "--no-warmup",
        "--port", str(port),
    ]
    if args.ncmoe > 0:
        cmd += ["-ncmoe", str(args.ncmoe)]

    mem0 = read_meminfo()
    swap0 = mem0.get("SwapTotal", 0.0) - mem0.get("SwapFree", 0.0)
    log_path = Path(f"/tmp/zwaan_p3_bench_{port}.log")
    t_load0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen(cmd, env=env, stdout=sink, stderr=subprocess.STDOUT)
    try:
        for _ in range(360):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early:\n{log_path.read_text()[-1500:]}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)
        load_ms = round((time.monotonic() - t_load0) * 1000.0, 1)
        min0, maj0 = read_proc_faults(proc.pid)
        io0 = read_proc_io_read_bytes(proc.pid)
        res = stream_completion(port, prompt, args.n_predict, cache_prompt=False)
        min1, maj1 = read_proc_faults(proc.pid)
        io1 = read_proc_io_read_bytes(proc.pid)
        vram_mib = read_gpu_vram_used_mib()
        mem1 = read_meminfo()
        swap1 = mem1.get("SwapTotal", 0.0) - mem1.get("SwapFree", 0.0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    p3_info = parse_p3_log(log_path.read_text(encoding="utf-8", errors="replace"))
    log_path.unlink(missing_ok=True)
    return {
        "mode": mode,
        "cold": cold,
        "load_ms": load_ms,
        **res,
        "prefill_minflt": min1 - min0 if min0 >= 0 else None,
        "prefill_majflt": maj1 - maj0 if maj0 >= 0 else None,
        "prefill_io_read_mib": round((io1 - io0) / 1_048_576.0, 2) if io0 >= 0 else None,
        "swap_delta_mib": round(swap1 - swap0, 2),
        "mem_psi_some_avg10": read_mem_psi_some_avg10(),
        "vram_used_mib": vram_mib,
        **p3_info,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible paired A/B/C P3 benchmark harness.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--server-bin", default=str(REPO_ROOT / "scratch/llama.cpp-v240/build-cuda/bin/llama-server"))
    ap.add_argument("--modes", default="p3_off,p3_buf1,p3_buf2")
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--n-batch", type=int, default=8192)
    ap.add_argument("--n-ubatch", type=int, default=512)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ncmoe", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--threads-batch", type=int, default=8)
    ap.add_argument("--n-predict", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prompt = build_needle_prompt()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    trials = []
    for r in range(args.repeats):
        for m in modes:
            t = run_trial(args, m, prompt, cold=args.cold)
            t["repeat"] = r + 1
            trials.append(t)
            print(
                f"[r{r+1} {m:7s}] prompt_ms={t['prompt_ms']} ttft_ms={t['ttft_ms']} "
                f"dec_tps={t['predicted_per_second']} sha={t['sha16']} needle={t['needle_ok']}"
            )

    summary: dict[str, Any] = {}
    for m in modes:
        vals = [t["prompt_ms"] for t in trials if t["mode"] == m and t["prompt_ms"] is not None]
        if vals:
            summary[m] = {
                "n": len(vals),
                "median_prompt_ms": round(statistics.median(vals), 2),
                "min_prompt_ms": round(min(vals), 2),
                "max_prompt_ms": round(max(vals), 2),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "trials": trials}, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

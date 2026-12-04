#!/usr/bin/env python3
"""ARGUS v2.4.0 Phase III (P3) — Post-Reboot Local RTX 3050 Ti 4 GB Verification Suite.

Stdlib-only (zero third-party runtime dependencies). NEVER triggers reboot.
Verifies:
  1. NVIDIA driver / NVML health (`nvidia-smi`).
  2. 20/20 CUDA native regression suite (`tests/test_native_libargus.py`).
  3. Real 3-shard Qwen4-35B-A3B-Q4_K_M on RTX 3050 Ti 4 GB:
     - 4K & 16K context, multi-turn chat, PLE lazy loading (VmRSS/VmHWM vs 32.90 GB on disk),
       VRAM, `/proc/<pid>/io` SSD reads, TTFT, decode tok/s, mid-stream cancellation, clean shutdown.
  4. Gemma 4 26B (`gemma-4-26B_q4_0-it.gguf`) & Qwen 3.6 35B (`Qwen3.6-35B-A3B-uncensored-heretic.i1-Q4_K_S.gguf`)
     regression checks against v2.3.0 / Phase I baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "scratch" / "models"
ARGUS_BIN = REPO / "rust" / "target" / "release" / "argus"
LLAMA_SERVER = REPO / "scratch" / "llama.cpp-v240" / "build-cuda" / "bin" / "llama-server"
OUT_PATH = REPO / "docs" / "measurements" / "v240-phase3-2026-12-04" / "p3_local_rtx3050ti.json"


def query_nvidia_smi() -> dict:
    p = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return {"ok": False, "error": (p.stderr or p.stdout).strip()}
    parts = [s.strip() for s in p.stdout.strip().splitlines()[0].split(",")]
    return {
        "ok": True,
        "name": parts[0],
        "driver_version": parts[1],
        "vram_total_mib": float(parts[2]),
        "vram_used_mib": float(parts[3]),
        "vram_free_mib": float(parts[4]),
    }


def read_proc_stats(pid: int) -> dict:
    stats: dict[str, float | int | None] = {
        "rss_mib": None,
        "hwm_mib": None,
        "io_read_mib": None,
        "io_rchar_mib": None,
    }
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                stats["rss_mib"] = round(int(line.split()[1]) / 1024.0, 1)
            elif line.startswith("VmHWM:"):
                stats["hwm_mib"] = round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                stats["io_read_mib"] = round(int(line.split()[1]) / 1048576.0, 1)
            elif line.startswith("rchar:"):
                stats["io_rchar_mib"] = round(int(line.split()[1]) / 1048576.0, 1)
    except OSError:
        pass
    return stats


def http_json(url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            st = http_json(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if st.get("status") == "ok":
                return round(time.monotonic() - t0, 2)
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy on port {port} within {timeout_s}s")


def stop_server_timed(proc: subprocess.Popen) -> dict:
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    try:
        rc = proc.wait(timeout=15.0)
        elapsed = round(time.monotonic() - t0, 3)
        return {"clean": rc in (0, -signal.SIGTERM, 143), "rc": rc, "shutdown_s": elapsed}
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
        return {"clean": False, "rc": -9, "shutdown_s": round(time.monotonic() - t0, 3)}


def build_planned_launch(model: Path, num_ctx: int, port: int) -> dict:
    out = subprocess.check_output(
        [
            str(ARGUS_BIN),
            "plan",
            "--model",
            str(model),
            "--device",
            "cuda",
            "--num-ctx",
            str(num_ctx),
            "--no-vision",
            "--json",
        ],
        cwd=REPO,
        text=True,
    )
    lp = json.loads(out)["launch"]
    argv = list(lp["argv"])
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            argv[i + 1] = str(port)
    argv[0] = str(LLAMA_SERVER)
    env = os.environ.copy()
    env.update(lp.get("env", {}))
    env["LD_LIBRARY_PATH"] = f"{LLAMA_SERVER.parent}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return {"argv": argv, "env": env, "placement": lp["placement"], "summary": lp["summary"]}


def chat_completion(port: int, messages: list[dict], max_tokens: int = 96, extra: dict | None = None) -> dict:
    body = {
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra:
        body.update(extra)
    t0 = time.monotonic()
    res = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=300.0)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    timings = res.get("timings", {})
    content = res["choices"][0]["message"].get("content", "")
    return {
        "wall_ms": wall_ms,
        "prompt_n": timings.get("prompt_n"),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
        "ttft_ms": round(timings.get("prompt_ms", 0.0), 1),
        "predicted_n": timings.get("predicted_n"),
        "decode_tok_s": round(timings.get("predicted_per_second", 0.0), 2),
        "hash": hashlib.sha256(content.encode()).hexdigest()[:16],
        "preview": content[:120],
    }


def run_cancel_probe(port: int) -> dict:
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": "Count slowly from 1 to 200 separated by commas."}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 256,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = 0
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw in resp:
            if raw.startswith(b"data: "):
                chunks += 1
                if chunks >= 8:
                    break
    cancel_ms = round((time.monotonic() - t0) * 1000.0, 1)
    time.sleep(0.5)
    recovery = chat_completion(
        port,
        [{"role": "user", "content": "What is 7 + 8? Answer with only the digits."}],
        max_tokens=16,
        extra={"cache_prompt": False},
    )
    return {
        "cancelled_after_chunks": chunks,
        "cancel_elapsed_ms": cancel_ms,
        "recovery_exact": recovery["preview"].strip() == "15",
        "recovery_preview": recovery["preview"],
    }


def run_qwen4_context(model: Path, num_ctx: int, port: int) -> dict:
    plan = build_planned_launch(model, num_ctx, port)
    log_path = Path(f"/tmp/p3_qwen4_{num_ctx}.log")
    with log_path.open("w") as logf:
        proc = subprocess.Popen(plan["argv"], env=plan["env"], stdout=logf, stderr=subprocess.STDOUT)
        try:
            boot_s = wait_health(port, proc, timeout_s=240.0)
            props = http_json(f"http://127.0.0.1:{port}/props", timeout=10.0)
            idle_proc = read_proc_stats(proc.pid)
            idle_gpu = query_nvidia_smi()

            turns = []
            msgs = [{"role": "user", "content": "Explain in 3 bullet points how sparse MoE routing works."}]
            t1 = chat_completion(port, msgs, max_tokens=96)
            turns.append({"turn": 1, **t1})
            msgs.append({"role": "assistant", "content": t1["preview"]})
            msgs.append({"role": "user", "content": "Give one concise trade-off of active expert count K."})
            t2 = chat_completion(port, msgs, max_tokens=96)
            turns.append({"turn": 2, **t2})
            msgs.append({"role": "assistant", "content": t2["preview"]})
            msgs.append({"role": "user", "content": "Summarize both previous answers in one sentence."})
            t3 = chat_completion(port, msgs, max_tokens=64)
            turns.append({"turn": 3, **t3})

            cancel = run_cancel_probe(port)
            peak_proc = read_proc_stats(proc.pid)
            peak_gpu = query_nvidia_smi()
        finally:
            shutdown = stop_server_timed(proc)

    return {
        "num_ctx": num_ctx,
        "boot_s": boot_s,
        "summary": plan["summary"],
        "placement": {
            "regime": plan["placement"]["memory_regime"],
            "mode": plan["placement"]["mode"],
            "n_cpu_moe": plan["placement"]["n_cpu_moe"],
            "kv_placement": plan["placement"]["kv_placement"],
            "p3_enabled": plan["placement"]["p3_enabled"],
            "lazy_mode": plan["placement"]["lazy_mode"],
            "est_peak_vram_mib": plan["placement"]["estimated_peak_prefill_vram_mib"],
        },
        "argus_props": props.get("argus", {}),
        "idle_proc": idle_proc,
        "peak_proc": peak_proc,
        "idle_vram_used_mib": idle_gpu.get("vram_used_mib"),
        "peak_vram_used_mib": peak_gpu.get("vram_used_mib"),
        "turns": turns,
        "cancellation": cancel,
        "shutdown": shutdown,
    }


def run_moe_regression(model: Path, port: int) -> dict:
    if not model.is_file():
        return {"skipped": True, "reason": f"missing {model}"}
    plan = build_planned_launch(model, 32768, port)
    log_path = Path(f"/tmp/p3_reg_{model.stem}.log")
    with log_path.open("w") as logf:
        proc = subprocess.Popen(plan["argv"], env=plan["env"], stdout=logf, stderr=subprocess.STDOUT)
        try:
            boot_s = wait_health(port, proc, timeout_s=180.0)
            props = http_json(f"http://127.0.0.1:{port}/props", timeout=10.0)
            by_k = {}
            for k in (8, 4, 2):
                by_k[f"K{k}"] = chat_completion(
                    port,
                    [{"role": "user", "content": "Write a concise Python function implementing binary search."}],
                    max_tokens=128,
                    extra={"moe_top_k": k, "cache_prompt": False},
                )
            gpu = query_nvidia_smi()
            pstats = read_proc_stats(proc.pid)
        finally:
            shutdown = stop_server_timed(proc)
    return {
        "model": model.name,
        "boot_s": boot_s,
        "summary": plan["summary"],
        "p3_ready": props.get("argus", {}).get("p3_ready"),
        "peak_vram_used_mib": gpu.get("vram_used_mib"),
        "proc": pstats,
        "by_k": by_k,
        "shutdown": shutdown,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--port", type=int, default=18088)
    args = ap.parse_args()

    gpu = query_nvidia_smi()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "gpu": gpu, "argus_bin": str(ARGUS_BIN), "llama_server": str(LLAMA_SERVER)}, indent=2))
        return 0
    if not gpu.get("ok"):
        print(f"ERROR: NVIDIA driver/NVML unavailable (reboot required after g4diag3b finishes): {gpu.get('error')}", file=sys.stderr)
        return 2

    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu_initial": gpu}

    if not args.skip_pytest:
        env = os.environ.copy()
        env.update(
            {
                "ARGUS_LLAMA_CPP_DIR": str(REPO / "scratch" / "llama.cpp-v240"),
                "ARGUS_LLAMA_BUILD": "build-cuda",
                "ARGUS_TEST_CUDA": "1",
                "ARGUS_TEST_GGUF": str(MODELS / "stories15M.gguf"),
                "ARGUS_TEST_QUANT_GGUF": str(MODELS / "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            }
        )
        t0 = time.monotonic()
        p = subprocess.run(
            [str(REPO / ".venv" / "bin" / "pytest"), "-q", "tests/test_native_libargus.py"],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        report["cuda_native_pytest"] = {
            "returncode": p.returncode,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "tail": (p.stdout + "\n" + p.stderr).strip().splitlines()[-8:],
        }

    qwen4 = MODELS / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    report["qwen4_4k"] = run_qwen4_context(qwen4, 4096, args.port)
    report["qwen4_16k"] = run_qwen4_context(qwen4, 16384, args.port)
    report["regression_gemma4_26b"] = run_moe_regression(MODELS / "gemma-4-26B_q4_0-it.gguf", args.port)
    report["regression_qwen36_35b"] = run_moe_regression(
        MODELS / "Qwen3.6-35B-A3B-uncensored-heretic.i1-Q4_K_S.gguf", args.port
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"P3 local verification saved to {OUT_PATH}")
    return 0 if report.get("cuda_native_pytest", {}).get("returncode", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

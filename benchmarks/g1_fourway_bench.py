#!/usr/bin/env python3
"""G1.5 4-Way Paired Performance Benchmark Orchestrator (repository-native).

Compares four execution transports on identical model, prompt, context, KV dtype,
offload, and greedy sampling across n >= 3 paired repeats:
  A. subprocess : existing `llama-server` HTTP/SSE
  B. libllama   : direct `libllama` C++ reference call
  C. c_abi      : `libzwaan_engine` C ABI from C++
  D. rust_abi   : `zwaan-core::engine` Rust RAII bindings over `libzwaan_engine`

Separates release benchmarks (`enable_timing=false`, `ZWAAN_DECODE_PROFILE=0`) from
instrumented runs (`enable_timing=true` + `ZWAAN_DECODE_PROFILE=2` hardware D2H timers).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def fnv1a_64(text: str) -> str:
    h = 14695981039346656037
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def gpu_stats() -> dict[str, float | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,temperature.gpu,clocks.current.graphics",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        )
        parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        return {
            "vram_used_mib": float(parts[0]),
            "gpu_temp_c": float(parts[1]),
            "gpu_clock_mhz": float(parts[2]),
        }
    except Exception:
        return {"vram_used_mib": None, "gpu_temp_c": None, "gpu_clock_mhz": None}


def build_prompt(target_tokens_approx: int) -> str:
    para = (
        "Heterogeneous LLM inference splits weights between discrete GPU VRAM and host DDR memory. "
        "Layer-major scheduling amortizes PCIe H2D transfers across prompt ubatches while preserving "
        "exact KV cache and recurrent state coherence across all attention and DeltaNet layers.\n"
    )
    target_chars = max(128, int(target_tokens_approx * 4.2))
    parts = ["[G1 FOURWAY BENCH]\n"]
    while sum(len(x) for x in parts) < target_chars // 2:
        parts.append(para)
    parts.append("\nThe calibration code is ORBIT-7319.\n\n")
    while sum(len(x) for x in parts) < target_chars:
        parts.append(para)
    parts.append(
        "\nQuestion: State the exact calibration code from the text, then write a thorough technical "
        "explanation of how layer-major scheduling and PCIe asynchronous DMA reduce prompt latency:\nAnswer:"
    )
    return "".join(parts)


def run_arm_subprocess(args: argparse.Namespace, prompt: str, env_base: dict[str, str]) -> dict[str, Any]:
    port = find_free_port()
    env = dict(env_base)
    env["ARGUS_AUTO"] = "1"
    if args.p3_mode == "off":
        env["ARGUS_PREFILL"] = "batches"
        env.pop("ARGUS_P3_BUFFERS", None)
    elif args.p3_mode == "buf1":
        env["ARGUS_PREFILL"] = "layers"
        env["ARGUS_P3_BUFFERS"] = "1"
    elif args.p3_mode == "buf2":
        env["ARGUS_PREFILL"] = "layers"
        env["ARGUS_P3_BUFFERS"] = "2"
    if args.instrumented:
        env["ZWAAN_DECODE_PROFILE"] = "2"
    else:
        env.pop("ZWAAN_DECODE_PROFILE", None)

    cmd = [
        args.server_bin,
        "-m", str(args.model),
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

    t_load0 = time.monotonic()
    log_path = Path(f"/tmp/g1_fourway_srv_{port}.log")
    with log_path.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen(cmd, env=env, stdout=sink, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(2400):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early:\n{log_path.read_text()[-1200:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as hr:
                    if hr.status == 200:
                        ready = True
                        break
            except OSError:
                time.sleep(0.05)
        if not ready:
            raise RuntimeError("llama-server did not become ready within 120s")
        model_load_ms = (time.monotonic() - t_load0) * 1000.0

        payload = {
            "prompt": prompt,
            "n_predict": args.n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "seed": 42,
            "cache_prompt": False,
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

        props = {}
        if args.instrumented:
            props = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10))

        vmhwm_mib = 0.0
        try:
            for ln in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                if ln.startswith("VmHWM:"):
                    vmhwm_mib = float(ln.split()[1]) / 1024.0
        except Exception:
            pass
        g = gpu_stats()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_path.unlink(missing_ok=True)

    text = "".join(chunks)
    tim = final_obj.get("timings", {})
    out: dict[str, Any] = {
        "mode": "subprocess",
        "enable_timing": args.instrumented,
        "model_load_ms": round(model_load_ms, 2),
        "prompt_tokens": tim.get("prompt_n"),
        "prefill_ms": round(float(tim.get("prompt_ms") or 0.0), 2),
        "prefill_tps": round(float(tim.get("prompt_per_second") or 0.0), 2),
        "ttft_ms": round(((t_first or t1) - t0) * 1000.0, 2),
        "decode_tokens": tim.get("predicted_n"),
        "decode_ms": round(float(tim.get("predicted_ms") or 0.0), 2),
        "decode_tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
        "e2e_ms": round((t1 - t0) * 1000.0, 2),
        "peak_rss_mib": round(vmhwm_mib, 1),
        "fnv16": fnv1a_64(text),
        "output": text,
        **g,
    }
    if args.instrumented:
        out["decode_profile"] = props.get("argus", {}).get("profile")
    return out


def run_arm_binary(cmd: list[str], env_base: dict[str, str]) -> dict[str, Any]:
    g_pre = gpu_stats()
    proc = subprocess.run(cmd, env=env_base, capture_output=True, text=True, check=True, timeout=600)
    g_post = gpu_stats()
    last_json = next(
        (ln for ln in reversed(proc.stdout.splitlines()) if ln.strip().startswith("{")),
        "",
    )
    data = json.loads(last_json)
    data["gpu_temp_c"] = g_post["gpu_temp_c"] if g_post["gpu_temp_c"] is not None else g_pre["gpu_temp_c"]
    data["gpu_clock_mhz"] = g_post["gpu_clock_mhz"]
    if data.get("vram_total_mib") and data.get("vram_free_mib"):
        data["vram_used_mib"] = round(data["vram_total_mib"] - data["vram_free_mib"], 1)
    return data


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(key: str) -> dict[str, float] | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None and float(r[key]) >= 0]
        if not vals:
            return None
        return {
            "median": round(statistics.median(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "stdev": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
        }

    hashes = sorted({r["fnv16"] for r in rows if "fnv16" in r})
    return {
        "n": len(rows),
        "hashes": hashes,
        "model_load_ms": stats("model_load_ms"),
        "ctx_create_ms": stats("ctx_create_ms"),
        "ctx_destroy_ms": stats("ctx_destroy_ms"),
        "prefill_ms": stats("prefill_ms"),
        "prefill_tps": stats("prefill_tps"),
        "ttft_ms": stats("ttft_ms"),
        "decode_tps": stats("decode_tps"),
        "e2e_ms": stats("e2e_ms"),
        "ffi_logits_view_ns": stats("ffi_logits_view_ns"),
        "logits_head_d2h_delta_ms_per_tok": stats("logits_head_d2h_delta_ms_per_tok"),
        "cancel_ms": stats("cancel_ms"),
        "peak_rss_mib": stats("peak_rss_mib"),
        "vram_used_mib": stats("vram_used_mib"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="G1.5 4-way paired performance benchmark.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--server-bin", default=str(REPO_ROOT / "scratch/llama.cpp-v240/build-cuda/bin/llama-server"))
    ap.add_argument("--native-bin", default=str(REPO_ROOT / "scratch/build-argus-engine/g1_fourway_native"))
    ap.add_argument("--rust-bin", default=str(REPO_ROOT / "rust/target/release/examples/g1_fourway_rust"))
    ap.add_argument("--arms", default="subprocess,libllama,c_abi,rust_abi")
    ap.add_argument("--prompt-tokens", type=int, default=1024)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--n-batch", type=int, default=4096)
    ap.add_argument("--n-ubatch", type=int, default=512)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--p3-mode", default="auto")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ncmoe", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--threads-batch", type=int, default=8)
    ap.add_argument("--n-predict", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--instrumented", action="store_true")
    ap.add_argument("--measure-d2h", action="store_true")
    ap.add_argument("--measure-cancel", action="store_true")
    ap.add_argument("--balanced-order", action="store_true", help="Reverse arm execution order on odd repeats (ABBA) to cancel thermal drift")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prompt = build_prompt(args.prompt_tokens)
    env_base = dict(os.environ)
    bin_dir = str(REPO_ROOT / "scratch/llama.cpp-v240/build-cuda/bin")
    env_base["LD_LIBRARY_PATH"] = f"{bin_dir}:/opt/cuda/lib64:{env_base.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env_base["ZWAAN_ENGINE_LIB"] = str(Path(bin_dir) / "libzwaan_engine.so")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    trials: list[dict[str, Any]] = []

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt)
        prompt_path = tf.name

    try:
        for rep in range(args.repeats):
            rep_arms = list(reversed(arms)) if (args.balanced_order and rep % 2 == 1) else list(arms)
            for arm in rep_arms:
                common_flags = [
                    "--model", str(args.model),
                    "--prompt-file", prompt_path,
                    "--n-ctx", str(args.n_ctx),
                    "--n-batch", str(args.n_batch),
                    "--n-ubatch", str(args.n_ubatch),
                    "--kv-type", args.kv_type,
                    "--p3-mode", args.p3_mode,
                    "--ngl", str(args.ngl),
                    "--ncmoe", str(args.ncmoe),
                    "--threads", str(args.threads),
                    "--threads-batch", str(args.threads_batch),
                    "--n-predict", str(args.n_predict),
                ]
                if args.instrumented:
                    common_flags.append("--enable-timing")
                if args.measure_d2h and rep == 0:
                    common_flags.append("--measure-d2h")
                if args.measure_cancel and rep == 0:
                    common_flags.append("--measure-cancel")

                if arm == "subprocess":
                    row = run_arm_subprocess(args, prompt, env_base)
                elif arm in ("libllama", "c_abi"):
                    row = run_arm_binary([args.native_bin, "--mode", arm, *common_flags], env_base)
                elif arm == "rust_abi":
                    row = run_arm_binary([args.rust_bin, *common_flags], env_base)
                else:
                    raise ValueError(f"unknown arm: {arm}")
                row["repeat"] = rep + 1
                trials.append(row)
                print(
                    f"[r{rep+1} {arm:10s}] load={row.get('model_load_ms')}ms "
                    f"pf={row.get('prefill_ms')}ms ({row.get('prefill_tps')} t/s) "
                    f"ttft={row.get('ttft_ms')}ms dec={row.get('decode_tps')} t/s "
                    f"e2e={row.get('e2e_ms')}ms ffi_lv={row.get('ffi_logits_view_ns')}ns "
                    f"temp={row.get('gpu_temp_c')}C hash={row.get('fnv16')}"
                )
    finally:
        Path(prompt_path).unlink(missing_ok=True)

    summary = {arm: summarize_arm([r for r in trials if r["mode"] == arm]) for arm in arms}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "trials": trials}, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

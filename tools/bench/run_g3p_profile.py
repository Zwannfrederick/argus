#!/usr/bin/env python3
"""ARGUS G3-P P1 Runtime Profiler & P3 CUDA Graph Analyzer.

Runs Nsight Systems (`nsys`) + `GGML_CUDA_GRAPH_DEBUG=1` on:
  - Vanilla upstream llama.cpp (1579b02)
  - ARGUS Native Engine (libargus_native_engine.so)
and extracts structured kernel counts, GPU execution time, CUDA API calls
(cudaGraphLaunch vs cudaLaunchKernel, cudaMemcpy*, cudaStreamSynchronize),
H2D/D2H byte counts, and CUDA Graph capture/reuse diagnostics.
"""
import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "scratch" / "llama.cpp-v240" / "build-cuda" / "bin"
VANILLA_BIN_DIR = ROOT / "scratch" / "llama.cpp-vanilla-v1.1.1" / "build-cuda" / "bin"
MODELS = ROOT / "scratch" / "models" / "qwen2.5-0.5b"
TRACE_DIR = ROOT / "scratch" / "g3p-nsys"


def parse_csv_section(text: str):
    rows = []
    reader = csv.DictReader(io.StringIO(text.strip()))
    for r in reader:
        rows.append(dict(r))
    return rows


def nsys_stat_csv(qdrep_path: Path, report: str):
    p = subprocess.run(
        ["nsys", "stats", "--report", report, "--format", "csv", "--force-export=true", str(qdrep_path)],
        capture_output=True, text=True, check=True,
    )
    # Strip nsys header preamble lines until first CSV header (contains commas)
    lines = p.stdout.splitlines()
    start = 0
    for idx, ln in enumerate(lines):
        if "," in ln and ("Time (%)" in ln or "Total Time" in ln or "Operation" in ln):
            start = idx
            break
    return parse_csv_section("\n".join(lines[start:]))


def profile_one(tag: str, cmd: list, env: dict):
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    base = TRACE_DIR / tag
    rep = Path(f"{base}.nsys-rep")
    for ext in (".nsys-rep", ".sqlite"):
        p = Path(f"{base}{ext}")
        if p.exists():
            p.unlink()

    nsys_cmd = [
        "nsys", "profile",
        "--trace=cuda,nvtx",
        "--force-overwrite=true",
        "-o", str(base),
        *cmd,
    ]
    p = subprocess.run(nsys_cmd, capture_output=True, text=True, check=True, env=env)
    bench_json = {}
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith("{"):
            bench_json = json.loads(line)
            break

    api_rows = nsys_stat_csv(rep, "cuda_api_sum")
    kern_rows = nsys_stat_csv(rep, "cuda_gpu_kern_sum")
    mem_time_rows = nsys_stat_csv(rep, "cuda_gpu_mem_time_sum")
    mem_size_rows = nsys_stat_csv(rep, "cuda_gpu_mem_size_sum")

    # Separate run with GGML_CUDA_GRAPH_DEBUG=1 (lightweight stderr trace, no nsys distortion)
    dbg_env = dict(env)
    dbg_env["GGML_CUDA_GRAPH_DEBUG"] = "1"
    dbg_env["ARGUS_BENCH_VERBOSE"] = "1"
    p_dbg = subprocess.run(cmd, capture_output=True, text=True, check=True, env=dbg_env)
    combined = p_dbg.stdout + "\n" + p_dbg.stderr
    graph_debug = {
        "reused_uid_hits": len(re.findall(r"CUDA Graph id \d+ reused", combined)),
        "capture_starts": len(re.findall(r"capturing|CUDA graph capture|cudaGraphInstantiate|updating CUDA graph|enabled CUDA graph", combined, re.I)),
        "disabled_msgs": [ln.strip() for ln in combined.splitlines() if "CUDA graph" in ln or "cuda_graph" in ln.lower()][:40],
    }

    return {
        "tag": tag,
        "bench_under_nsys": bench_json,
        "cuda_api_sum": api_rows,
        "cuda_gpu_kern_top20": kern_rows[:20],
        "cuda_gpu_kern_total_count": sum(int(r.get("Instances", 0)) for r in kern_rows if r.get("Instances", "").isdigit()),
        "cuda_gpu_kern_total_ns": sum(int(r.get("Total Time (ns)", 0)) for r in kern_rows if r.get("Total Time (ns)", "").isdigit()),
        "cuda_gpu_mem_time_sum": mem_time_rows,
        "cuda_gpu_mem_size_sum": mem_size_rows,
        "cuda_graph_debug": graph_debug,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cases = [
        ("native_q4_0_p256_d64",  "native",  "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16", 256, 64),
        ("vanilla_q4_0_p256_d64", "vanilla", "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16", 256, 64),
        ("native_q4km_p256_d64",  "native",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16", 256, 64),
        ("vanilla_q4km_p256_d64", "vanilla", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16", 256, 64),
        ("native_f16_p256_d64",   "native",  "qwen2.5-0.5b-instruct-fp16.gguf",   "f16", 256, 64),
        ("vanilla_f16_p256_d64",  "vanilla", "qwen2.5-0.5b-instruct-fp16.gguf",   "f16", 256, 64),
    ]

    results = []
    for tag, arm, mfile, kv, np_, nd_ in cases:
        mpath = str(MODELS / mfile)
        env = os.environ.copy()
        if arm == "native":
            env["LD_LIBRARY_PATH"] = f"{BIN}:{env.get('LD_LIBRARY_PATH', '')}"
            cmd = [str(BIN / "g3_abi_bench"), str(BIN / "libargus_native_engine.so"), mpath, kv, str(np_), str(nd_), "99", "0"]
        else:
            env["LD_LIBRARY_PATH"] = f"{VANILLA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
            cmd = [str(VANILLA_BIN_DIR / "g3p_vanilla_bench"), mpath, kv, str(np_), str(nd_), "99", "0"]

        print(f"[P1 nsys] Profiling {tag}...")
        r = profile_one(tag, cmd, env)
        results.append(r)

        # Print concise key metrics immediately
        api_map = {row.get("Name", ""): row for row in r["cuda_api_sum"]}
        gl = api_map.get("cudaGraphLaunch", {}).get("Num Calls", "0")
        kl = api_map.get("cudaLaunchKernel", {}).get("Num Calls", "0")
        sy = api_map.get("cudaStreamSynchronize", {}).get("Num Calls", "0")
        mc = api_map.get("cudaMemcpy", {}).get("Num Calls", "0")
        ma = api_map.get("cudaMemcpyAsync", {}).get("Num Calls", "0")
        gi = api_map.get("cudaGraphInstantiate", api_map.get("cudaGraphInstantiateWithFlags", {})).get("Num Calls", "0")
        print(
            f"  {tag:24s} | dec={r['bench_under_nsys'].get('decode_tok_s',0):6.1f} t/s "
            f"pf={r['bench_under_nsys'].get('prefill_tok_s',0):7.1f} t/s | "
            f"GraphLaunch={gl} GraphInst={gi} KernLaunch={kl} StreamSync={sy} "
            f"Memcpy={mc} MemcpyAsync={ma} | uid_reuse={r['cuda_graph_debug']['reused_uid_hits']}"
        )

    out_path.write_text(json.dumps({"schema": "argus_g3p_p1_profile_v1", "cases": results}, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

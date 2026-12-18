#!/usr/bin/env python3
"""Zwaan G3.11 Paired Reference vs Native Engine Benchmark Suite.

Compares `libzwaan_engine.so` (temporary llama.cpp reference) vs `libzwaan_native_engine.so`
(zero-libllama Zwaan native engine) through the exact same `g3_abi_bench` C ABI dlopen harness
with ABBA thermal balancing (`n=3` independent trials per arm), recording host RAM/swap/PSI
and GPU temperature/clock health.
"""
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "scratch" / "llama.cpp-v240" / "build-cuda" / "bin"
MODELS = ROOT / "scratch" / "models" / "qwen2.5-0.5b"
OUT_JSON = ROOT / "docs" / "measurements" / "g3-native-inference" / "g311_native_vs_ref_bench.json"

REF_SO = str(BIN / "libzwaan_engine.so")
NAT_SO = str(BIN / "libzwaan_native_engine.so")
BENCH_BIN = str(BIN / "g3_abi_bench")

WORKLOADS = [
    # (id, model_file, kv_type, prompt_tokens, decode_tokens, ngl, cold)
    ("A_f16_kv_f16_p256",       "qwen2.5-0.5b-instruct-fp16.gguf",   "f16",   256, 64, 99, 0),
    ("B_q4_0_kv_f16_p256",      "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",   256, 64, 99, 0),
    ("C_q4_k_m_kv_f16_p15",     "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",    15, 64, 99, 0),
    ("C_q4_k_m_kv_f16_p256",    "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",   256, 64, 99, 0),
    ("C_q4_k_m_kv_f16_p1024",   "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",  1024, 64, 99, 0),
    ("D_q4_k_m_kv_q8_0_p256",   "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q8_0",  256, 64, 99, 0),
    ("D_q4_k_m_kv_q4_0_p256",   "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q4_0",  256, 64, 99, 0),
    ("C_q4_k_m_cold_load_p256", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",   256, 64, 99, 1),
]


def probe_host_health():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            mem[parts[0].rstrip(":")] = int(parts[1])
    psi = ""
    psi_p = Path("/proc/pressure/memory")
    if psi_p.exists():
        psi = psi_p.read_text().strip().replace("\n", " | ")
    gpu = ""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        )
        gpu = p.stdout.strip()
    except Exception:
        pass
    return {
        "mem_available_mib": round(mem.get("MemAvailable", 0) / 1024.0, 1),
        "swap_used_mib": round((mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / 1024.0, 1),
        "swap_total_mib": round(mem.get("SwapTotal", 0) / 1024.0, 1),
        "memory_psi": psi,
        "gpu_state": gpu,
    }


def run_one(so_path, model_path, kv, n_prompt, n_decode, ngl, cold, is_ref):
    env = os.environ.copy()
    if is_ref and kv in ("q8_0", "q4_0"):
        env["LLAMA_ATTN_ROT_DISABLE"] = "1"
    p = subprocess.run(
        [BENCH_BIN, so_path, model_path, kv, str(n_prompt), str(n_decode), str(ngl), str(cold)],
        capture_output=True, text=True, check=True, env=env,
    )
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"No JSON output from g3_abi_bench: {p.stdout} {p.stderr}")


def summarize(rows, field):
    vals = [r[field] for r in rows]
    med = statistics.median(vals)
    mn = min(vals)
    mx = max(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    cv = (100.0 * sd / med) if med > 0 else 0.0
    return {"median": round(med, 3), "min": round(mn, 3), "max": round(mx, 3), "cv_pct": round(cv, 2)}


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    health_before = probe_host_health()
    print("Host health BEFORE:", health_before)

    report = {
        "schema": "argus_g311_native_vs_ref_bench_v1",
        "model_family": "Qwen2.5-0.5B-Instruct",
        "trials_per_arm": 3,
        "order": "ABBA_balanced (ref, nat, nat, ref, ref, nat)",
        "health_before": health_before,
        "workloads": [],
    }

    for wid, mfile, kv, np_, nd_, ngl, cold in WORKLOADS:
        mpath = str(MODELS / mfile)
        # Warm-up pass for warm workloads so page-cache and CUDA JIT caches are hot on both arms
        if not cold:
            run_one(REF_SO, mpath, kv, np_, 8, ngl, 0, True)
            run_one(NAT_SO, mpath, kv, np_, 8, ngl, 0, False)

        # ABBA-balanced 3-trial schedule: R, N, N, R, R, N
        ref_rows, nat_rows = [], []
        for arm in ("ref", "nat", "nat", "ref", "ref", "nat"):
            if arm == "ref":
                ref_rows.append(run_one(REF_SO, mpath, kv, np_, nd_, ngl, cold, True))
            else:
                nat_rows.append(run_one(NAT_SO, mpath, kv, np_, nd_, ngl, cold, False))

        # Verify ZERO runtime libllama on every single native run and 100% output hash parity!
        assert all(not r["runtime_libllama"] for r in nat_rows), f"libllama leaked in {wid}!"
        assert all(r["impl"] == "zwaan_native" for r in nat_rows), f"wrong impl in {wid}!"
        ref_hashes = {r["output_hash"] for r in ref_rows}
        nat_hashes = {r["output_hash"] for r in nat_rows}
        hash_match = (len(ref_hashes) == 1 and ref_hashes == nat_hashes)

        ref_dec = summarize(ref_rows, "decode_tok_s")
        nat_dec = summarize(nat_rows, "decode_tok_s")
        ref_pf  = summarize(ref_rows, "prefill_tok_s")
        nat_pf  = summarize(nat_rows, "prefill_tok_s")
        ref_e2e = summarize(ref_rows, "e2e_ms")
        nat_e2e = summarize(nat_rows, "e2e_ms")
        ref_ld  = summarize(ref_rows, "load_ms")
        nat_ld  = summarize(nat_rows, "load_ms")
        ref_tok = summarize(ref_rows, "tokenize_us")
        nat_tok = summarize(nat_rows, "tokenize_us")

        dec_pct = 100.0 * nat_dec["median"] / ref_dec["median"]
        pf_pct  = 100.0 * nat_pf["median"] / ref_pf["median"]

        entry = {
            "id": wid,
            "model": mfile,
            "kv_type": kv,
            "prompt_tokens": np_,
            "decode_tokens": nd_,
            "ngl": ngl,
            "cold_file_evict": bool(cold),
            "hash_exact_match": hash_match,
            "output_hash": next(iter(nat_hashes)),
            "native_vs_ref_decode_pct": round(dec_pct, 2),
            "native_vs_ref_prefill_pct": round(pf_pct, 2),
            "reference": {
                "load_ms": ref_ld,
                "ctx_create_ms": summarize(ref_rows, "ctx_create_ms"),
                "tokenize_us": ref_tok,
                "ttft_ms": summarize(ref_rows, "ttft_ms"),
                "prefill_tok_s": ref_pf,
                "decode_tok_s": ref_dec,
                "e2e_ms": ref_e2e,
                "vram_delta_mib": summarize(ref_rows, "vram_delta_mib"),
                "rss_mib": summarize(ref_rows, "rss_mib"),
                "pss_mib": summarize(ref_rows, "pss_mib"),
            },
            "native": {
                "load_ms": nat_ld,
                "ctx_create_ms": summarize(nat_rows, "ctx_create_ms"),
                "tokenize_us": nat_tok,
                "ttft_ms": summarize(nat_rows, "ttft_ms"),
                "prefill_tok_s": nat_pf,
                "decode_tok_s": nat_dec,
                "e2e_ms": nat_e2e,
                "vram_delta_mib": summarize(nat_rows, "vram_delta_mib"),
                "rss_mib": summarize(nat_rows, "rss_mib"),
                "pss_mib": summarize(nat_rows, "pss_mib"),
            },
            "raw_ref": ref_rows,
            "raw_nat": nat_rows,
        }
        report["workloads"].append(entry)
        print(
            f"  [{wid:24s}] hash={'EXACT' if hash_match else 'DIFF'} "
            f"dec: nat={nat_dec['median']:6.1f} vs ref={ref_dec['median']:6.1f} t/s ({dec_pct:5.1f}%) | "
            f"pf: nat={nat_pf['median']:7.1f} vs ref={ref_pf['median']:7.1f} t/s ({pf_pct:5.1f}%) | "
            f"load: {nat_ld['median']:6.1f} vs {ref_ld['median']:6.1f} ms | "
            f"vram: {entry['native']['vram_delta_mib']['median']:.0f} vs {entry['reference']['vram_delta_mib']['median']:.0f} MiB"
        )

    report["health_after"] = probe_host_health()
    print("Host health AFTER: ", report["health_after"])
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

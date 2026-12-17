#!/usr/bin/env python3
"""ARGUS G3-P Three-Arm Benchmark Suite (P0 / A-B / Final Matrix).

Arms:
  A: vanilla    — Unpatched upstream llama.cpp (commit 1579b02 / v1.1.1) via g3p_vanilla_bench
  B: llama_ref  — ARGUS patched libargus_engine.so via g3_abi_bench
  C: native     — ARGUS zero-libllama libargus_native_engine.so via g3_abi_bench

Classes:
  - matched:        Identical algorithmic configuration across all arms (same model SHA256,
                    tokens, n_ctx, n_batch, n_ubatch, threads, FA, KV dtype, sampling, rotation policy).
  - best_supported: Each engine's best validated settings under identical resource & quality budget
                    (e.g., upstream/ref with default Walsh-Hadamard KV rotation enabled vs native).
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "scratch" / "llama.cpp-v240" / "build-cuda" / "bin"
VANILLA_BIN_DIR = ROOT / "scratch" / "llama.cpp-vanilla-v1.1.1" / "build-cuda" / "bin"
MODELS = ROOT / "scratch" / "models" / "qwen2.5-0.5b"

VANILLA_BENCH = str(VANILLA_BIN_DIR / "g3p_vanilla_bench")
ABI_BENCH = str(BIN / "g3_abi_bench")
REF_SO = str(BIN / "libargus_engine.so")
NAT_SO = str(BIN / "libargus_native_engine.so")

# Quick representative matrix (used for P0 baseline & A/B experiments)
QUICK_WORKLOADS = [
    ("f16_kvf16_p256_d64",    "qwen2.5-0.5b-instruct-fp16.gguf",   "f16",   256,  64, 99, 0),
    ("q4_0_kvf16_p256_d64",   "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",   256,  64, 99, 0),
    ("q4_k_m_kvf16_p15_d64",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",    15,  64, 99, 0),
    ("q4_k_m_kvf16_p256_d64", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",   256,  64, 99, 0),
    ("q4_k_m_kvf16_p1024_d64","qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",  1024,  64, 99, 0),
    ("q4_k_m_kvq8_p256_d64",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q8_0",  256,  64, 99, 0),
    ("q4_k_m_kvq4_p256_d64",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q4_0",  256,  64, 99, 0),
    ("q4_k_m_cold_p256_d64",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",   256,  64, 99, 1),
]

# Full final matrix (Section 15 of G3-P brief)
FINAL_WORKLOADS = [
    ("f16_kvf16_p15_d64",      "qwen2.5-0.5b-instruct-fp16.gguf",   "f16",    15,  64, 99, 0),
    ("f16_kvf16_p256_d128",    "qwen2.5-0.5b-instruct-fp16.gguf",   "f16",   256, 128, 99, 0),
    ("f16_kvf16_p1024_d64",    "qwen2.5-0.5b-instruct-fp16.gguf",   "f16",  1024,  64, 99, 0),
    ("q4_0_kvf16_p15_d64",     "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",    15,  64, 99, 0),
    ("q4_0_kvf16_p128_d64",    "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",   128,  64, 99, 0),
    ("q4_0_kvf16_p256_d128",   "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",   256, 128, 99, 0),
    ("q4_0_kvf16_p512_d64",    "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",   512,  64, 99, 0),
    ("q4_0_kvf16_p1024_d128",  "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",  1024, 128, 99, 0),
    ("q4_0_kvf16_p2048_d64",   "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",  2048,  64, 99, 0),
    ("q4_0_kvf16_p4096_d64",   "qwen2.5-0.5b-instruct-q4_0.gguf",   "f16",  4096,  64, 99, 0),
    ("q4_k_m_kvf16_p15_d64",   "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",    15,  64, 99, 0),
    ("q4_k_m_kvf16_p256_d256", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",   256, 256, 99, 0),
    ("q4_k_m_kvf16_p1024_d128","qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",  1024, 128, 99, 0),
    ("q4_k_m_kvf16_p2048_d64", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",  2048,  64, 99, 0),
    ("q4_k_m_kvf16_p4096_d64", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",  4096,  64, 99, 0),
    ("q4_k_m_kvq8_p256_d128",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q8_0",  256, 128, 99, 0),
    ("q4_k_m_kvq8_p2048_d64",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q8_0", 2048,  64, 99, 0),
    ("q4_k_m_kvq4_p256_d128",  "qwen2.5-0.5b-instruct-q4_k_m.gguf", "q4_0",  256, 128, 99, 0),
    ("q4_k_m_cold_p256_d64",   "qwen2.5-0.5b-instruct-q4_k_m.gguf", "f16",   256,  64, 99, 1),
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
    gpu = {}
    try:
        q = "temperature.gpu,clocks.gr,clocks.mem,pstate,power.draw,memory.used,memory.free,memory.total"
        p = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        vals = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
        gpu = {
            "temp_c": vals[0],
            "clock_gr_mhz": vals[1],
            "clock_mem_mhz": vals[2],
            "pstate": vals[3],
            "power_w": vals[4],
            "vram_used_mib": vals[5],
            "vram_free_mib": vals[6],
            "vram_total_mib": vals[7],
        }
    except Exception:
        pass
    return {
        "mem_available_mib": round(mem.get("MemAvailable", 0) / 1024.0, 1),
        "swap_used_mib": round((mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / 1024.0, 1),
        "memory_psi": psi,
        "gpu": gpu,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def summarize(rows, field):
    vals = sorted(float(r[field]) for r in rows)
    n = len(vals)
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    # 95% Student-t CI half-width (df=n-1; t_0.975 lookup for small n)
    t_crit = {1: 0.0, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
    tc = t_crit.get(n - 1, 1.96) if n > 1 else 0.0
    ci95 = tc * sd / math.sqrt(n) if n > 1 else 0.0
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "median": round(med, 3),
        "mean": round(mean, 3),
        "min": round(vals[0], 3),
        "max": round(vals[-1], 3),
        "stdev": round(sd, 3),
        "cv_pct": round((100.0 * sd / med) if med > 0 else 0.0, 2),
        "p95": round(vals[p95_idx], 3),
        "ci95_half": round(ci95, 3),
    }


def run_arm(arm, model_path, kv, np_, nd_, ngl, cold, disable_rot, extra_native_env=None):
    env = os.environ.copy()
    if arm == "vanilla":
        env["LD_LIBRARY_PATH"] = f"{VANILLA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
        if disable_rot and kv in ("q8_0", "q4_0"):
            env["LLAMA_ATTN_ROT_DISABLE"] = "1"
        cmd = [VANILLA_BENCH, model_path, kv, str(np_), str(nd_), str(ngl), str(cold)]
    elif arm == "llama_ref":
        env["LD_LIBRARY_PATH"] = f"{BIN}:{env.get('LD_LIBRARY_PATH', '')}"
        if disable_rot and kv in ("q8_0", "q4_0"):
            env["LLAMA_ATTN_ROT_DISABLE"] = "1"
        cmd = [ABI_BENCH, REF_SO, model_path, kv, str(np_), str(nd_), str(ngl), str(cold)]
    elif arm == "native":
        env["LD_LIBRARY_PATH"] = f"{BIN}:{env.get('LD_LIBRARY_PATH', '')}"
        if extra_native_env:
            env.update(extra_native_env)
        cmd = [ABI_BENCH, NAT_SO, model_path, kv, str(np_), str(nd_), str(ngl), str(cold)]
    else:
        raise ValueError(f"unknown arm: {arm}")

    p = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"No JSON output from {arm}: {p.stdout} {p.stderr}")


def balanced_schedule(arms, trials):
    # Rotated mirror schedule (e.g. A B C, C B A, B C A, ...) so thermal drift cancels across arms.
    seq = []
    for r in range(trials):
        rot = arms[r % len(arms):] + arms[:r % len(arms)]
        if r % 2 == 1:
            rot = list(reversed(rot))
        seq.extend(rot)
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["quick", "final"], default="quick")
    ap.add_argument("--mode", choices=["matched", "best_supported"], default="matched")
    ap.add_argument("--arms", default="vanilla,llama_ref,native")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--disable-rot", action="store_true",
                    help="Disable Walsh-Hadamard KV rotation on vanilla/ref (for matched unrotated comparison)")
    ap.add_argument("--native-env", action="append", default=[],
                    help="KEY=VAL env override passed to native arm only")
    ap.add_argument("--filter", default="", help="Substring filter on workload id")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    extra_nat = {}
    for kv_pair in args.native_env:
        k, v = kv_pair.split("=", 1)
        extra_nat[k] = v

    workloads = QUICK_WORKLOADS if args.suite == "quick" else FINAL_WORKLOADS
    if args.filter:
        workloads = [w for w in workloads if args.filter in w[0]]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Record SHA256 of every distinct model file tested.
    model_hashes = {}
    for _, mfile, *_ in workloads:
        if mfile not in model_hashes:
            model_hashes[mfile] = sha256_file(MODELS / mfile)

    health_before = probe_host_health()
    print(f"=== G3-P Three-Arm Benchmark ({args.suite} / {args.mode}, arms={arms}, n={args.trials}) ===")
    print("Host health BEFORE:", health_before)

    report = {
        "schema": "argus_g3p_three_arm_bench_v1",
        "suite": args.suite,
        "mode": args.mode,
        "arms": arms,
        "trials_per_arm": args.trials,
        "disable_rot_on_ref": bool(args.disable_rot),
        "native_env": extra_nat,
        "model_sha256": model_hashes,
        "health_before": health_before,
        "workloads": [],
    }

    sched = balanced_schedule(arms, args.trials)

    for wid, mfile, kv, np_, nd_, ngl, cold in workloads:
        mpath = str(MODELS / mfile)
        if not cold:
            for arm in arms:
                run_arm(arm, mpath, kv, np_, 8, ngl, 0, args.disable_rot, extra_nat)

        rows_by_arm = {a: [] for a in arms}
        for arm in sched:
            r = run_arm(arm, mpath, kv, np_, nd_, ngl, cold, args.disable_rot, extra_nat)
            if arm == "native":
                assert not r["runtime_libllama"], f"libllama leaked in native arm on {wid}!"
            rows_by_arm[arm].append(r)

        entry = {
            "id": wid,
            "model": mfile,
            "kv_type": kv,
            "prompt_tokens": np_,
            "decode_tokens": nd_,
            "ngl": ngl,
            "cold_file_evict": bool(cold),
            "health_after_workload": probe_host_health()["gpu"],
            "arms": {},
        }
        hashes = {}
        for arm in arms:
            rs = rows_by_arm[arm]
            hset = {r["output_hash"] for r in rs}
            hashes[arm] = next(iter(hset)) if len(hset) == 1 else "NON_DETERMINISTIC"
            entry["arms"][arm] = {
                "output_hash": hashes[arm],
                "load_ms": summarize(rs, "load_ms"),
                "ctx_create_ms": summarize(rs, "ctx_create_ms"),
                "tokenize_us": summarize(rs, "tokenize_us"),
                "ttft_ms": summarize(rs, "ttft_ms"),
                "prefill_tok_s": summarize(rs, "prefill_tok_s"),
                "decode_tok_s": summarize(rs, "decode_tok_s"),
                "e2e_ms": summarize(rs, "e2e_ms"),
                "vram_delta_mib": summarize(rs, "vram_delta_mib"),
                "rss_mib": summarize(rs, "rss_mib"),
                "pss_mib": summarize(rs, "pss_mib"),
                "raw": rs,
            }

        entry["all_hashes_equal"] = (len(set(hashes.values())) == 1 and "NON_DETERMINISTIC" not in hashes.values())
        if "native" in arms and "vanilla" in arms:
            nv_dec = 100.0 * entry["arms"]["native"]["decode_tok_s"]["median"] / entry["arms"]["vanilla"]["decode_tok_s"]["median"]
            nv_pf  = 100.0 * entry["arms"]["native"]["prefill_tok_s"]["median"] / entry["arms"]["vanilla"]["prefill_tok_s"]["median"]
            entry["native_vs_vanilla_decode_pct"] = round(nv_dec, 2)
            entry["native_vs_vanilla_prefill_pct"] = round(nv_pf, 2)
        if "native" in arms and "llama_ref" in arms:
            nr_dec = 100.0 * entry["arms"]["native"]["decode_tok_s"]["median"] / entry["arms"]["llama_ref"]["decode_tok_s"]["median"]
            nr_pf  = 100.0 * entry["arms"]["native"]["prefill_tok_s"]["median"] / entry["arms"]["llama_ref"]["prefill_tok_s"]["median"]
            entry["native_vs_ref_decode_pct"] = round(nr_dec, 2)
            entry["native_vs_ref_prefill_pct"] = round(nr_pf, 2)

        report["workloads"].append(entry)

        parts = [f"  [{wid:24s}] hash={'EQ' if entry['all_hashes_equal'] else 'DIFF'}"]
        for arm in arms:
            a = entry["arms"][arm]
            parts.append(f"{arm[:3]}: dec={a['decode_tok_s']['median']:6.1f} pf={a['prefill_tok_s']['median']:7.1f} ld={a['load_ms']['median']:5.0f}ms")
        if "native_vs_vanilla_decode_pct" in entry:
            parts.append(f"nat/van=({entry['native_vs_vanilla_decode_pct']:5.1f}% dec, {entry['native_vs_vanilla_prefill_pct']:5.1f}% pf)")
        print(" | ".join(parts))

    report["health_after"] = probe_host_health()
    print("Host health AFTER: ", report["health_after"])
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Controlled P0 decode roofline profiler & P3 Multi-LoRA live verification harness (ARGUS v2.0.1).

Strictly zero hardcoded external repository paths: pass adapter directories via ``--lora-dir``
or ``ARGUS_LORA_DIRS`` (os.pathsep-separated).

Measures & gates:
  1. Upfront free-VRAM guard (aborts cleanly if foreign GPU process leaves < min_free_vram_mib).
  2. Profiler perturbation gate: PROFILE=0 vs PROFILE=1 repeated-run medians (|delta| < 1.5%).
  3. Level 1 non-overlapping host breakdown + async CUDA event hardware timings
     (explicitly reporting ``overlap_upper_bound_ms`` + ``event_ring_overflows == 0``),
     across K in {8, 4, 2}, overlap in {1, 0}, and LoRA scale in {1.0, 0.0}.
  4. Level 2 CPU inner breakdown (MUL_MAT_ID prep/compute vs ggml_barrier wait vs other ops).
  5. Multi-LoRA verification gates (when >= 2 compatible adapters are available):
     - KV invalidation on A -> B switch (cache_n == 0)
     - A -> B -> A exact greedy token parity
     - Repeated 12-cycle switch RSS & VRAM stability (leak guard)
     - Concurrent HTTP request isolation
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from argus_cache.adapters.llama_server import (  # noqa: E402
    ARGUS_LLAMA_SERVER,
    llama_server_command,
    plan_multi_lora_scales,
)


def check_vram_available(min_free_mib: int = 3200) -> Tuple[int, int]:
    """Return ``(used_mib, free_mib)`` or raise SystemExit if GPU is held by another workload."""
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=3.0,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit("nvidia-smi unavailable; refusing to launch GPU benchmark.")
    used, free = [int(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")[:2]]
    if free < min_free_mib:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3.0,
        ).stdout.strip()
        raise SystemExit(
            f"GPU VRAM guard: only {free} MiB free (need >= {min_free_mib} MiB; {used} MiB used).\n"
            f"Active GPU processes (not touched):\n{apps or '(none listed)'}"
        )
    return used, free


def _vram_used_mib() -> int:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        return int(r.stdout.strip().splitlines()[0].strip()) if r.returncode == 0 else 0
    except Exception:
        return 0


def _proc_rss_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def _wait_health(base_url: str, proc: subprocess.Popen[Any], timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (rc={proc.returncode})")
            try:
                if client.get(f"{base_url}/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy in {timeout_s}s")


def _start_server(
    *,
    model: str,
    lora_scales: Optional[List[Tuple[str, float]]],
    port: int,
    extra_env: Dict[str, str],
    log_path: Path,
) -> subprocess.Popen[Any]:
    cmd = llama_server_command(
        model_path=model,
        port=port,
        num_ctx=32768,
        kv_cache_type="q4_0",
        binary=ARGUS_LLAMA_SERVER,
        n_cpu_moe=30,
        threads=4,
        threads_batch=6,
        batch_size=512,
        ubatch_size=512,
        load_mode="mmap",
        lora_scales=lora_scales or None,
        no_warmup=True,
        kv_offload=False,
    )
    env = dict(os.environ)
    bin_dir = str(Path(ARGUS_LLAMA_SERVER).parent)
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:/opt/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env.update(extra_env)
    log_fp = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
    proc._argus_log_fp = log_fp  # type: ignore[attr-defined]
    _wait_health(f"http://127.0.0.1:{port}", proc)
    return proc


def _stop_server(proc: Optional[subprocess.Popen[Any]]) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    fp = getattr(proc, "_argus_log_fp", None)
    if fp:
        fp.close()


def _chat(
    base_url: str,
    prompt: str,
    *,
    moe_top_k: int,
    max_tokens: int = 64,
    lora: Optional[List[Dict[str, Any]]] = None,
    cache_prompt: Optional[bool] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "moe_top_k": moe_top_k,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if lora is not None:
        payload["lora"] = lora
    if cache_prompt is not None:
        payload["cache_prompt"] = cache_prompt
    with httpx.Client(timeout=240.0) as client:
        r = client.post(f"{base_url}/v1/chat/completions", json=payload)
        r.raise_for_status()
        data = r.json()
    timings = data.get("timings") or {}
    return {
        "content": (data["choices"][0]["message"].get("content") or ""),
        "tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "predicted_n": int(timings.get("predicted_n") or 0),
        "prompt_n": int(timings.get("prompt_n") or 0),
        "cache_n": int(timings.get("cache_n") or 0),
    }


def _get_profile(base_url: str, *, reset: bool = False) -> Dict[str, Any]:
    with httpx.Client(timeout=5.0) as client:
        if reset:
            r = client.post(f"{base_url}/argus/reset", json={"profile": True})
            r.raise_for_status()
            return (r.json().get("argus") or {}).get("profile") or {}
        return ((client.get(f"{base_url}/props").json()).get("argus") or {}).get("profile") or {}


def _set_global_lora(base_url: str, adapters: List[Dict[str, Any]]) -> None:
    with httpx.Client(timeout=10.0) as client:
        r = client.post(f"{base_url}/lora-adapters", json=adapters)
        r.raise_for_status()


def _run_repeated_profiled(
    base_url: str,
    prompt: str,
    *,
    moe_top_k: int,
    repeats: int,
    max_tokens: int,
) -> Dict[str, Any]:
    tok_s_runs: List[float] = []
    profiles: List[Dict[str, Any]] = []
    # One warmup call to stabilize CUDA graphs / page cache
    _chat(base_url, f"warmup {moe_top_k}", moe_top_k=moe_top_k, max_tokens=8)
    for i in range(repeats):
        _chat(base_url, f"flush {moe_top_k}_{i}", moe_top_k=moe_top_k, max_tokens=2)
        _get_profile(base_url, reset=True)
        res = _chat(base_url, prompt, moe_top_k=moe_top_k, max_tokens=max_tokens)
        prof = _get_profile(base_url, reset=False)
        tok_s_runs.append(res["tok_s"])
        if prof:
            profiles.append(prof)

    summary: Dict[str, Any] = {
        "repeats": repeats,
        "median_tok_s": round(statistics.median(tok_s_runs), 2),
        "samples_tok_s": tok_s_runs,
    }
    if profiles:
        med_prof: Dict[str, Any] = {}
        for k in profiles[0]:
            vals = [p[k] for p in profiles if k in p]
            if k == "event_ring_overflows":
                med_prof[k] = int(max(vals))
            elif isinstance(vals[0], (int, float)):
                med_prof[k] = round(float(statistics.median(vals)), 3)
            else:
                med_prof[k] = vals[-1]
        summary["profile_median"] = med_prof
    return summary


def run_multi_lora_gates(base_url: str, server_pid: int, n_loaded: int) -> Dict[str, Any]:
    """Run mandatory P3 Multi-LoRA gates: KV invalidation, A->B->A parity, leak check, isolation."""
    if n_loaded < 2:
        return {"skipped": True, "reason": f"need >= 2 loaded adapters, got {n_loaded}"}

    prompt_kv = "Explain in two short sentences why CPU cache lines matter for sparse matrix multiplication."
    prompt_cold = "Explain in two short sentences how branch prediction impacts instruction pipelining on modern CPUs."

    # 1. Cross-LoRA KV invalidation (default server --cache-ram ON):
    #    A caches prompt_kv -> switching to B must NOT reuse A's KV (cache_n == 0).
    #    If a 3rd adapter C is loaded, B -> C must also have cache_n == 0.
    _set_global_lora(base_url, [{"id": 0, "scale": 1.0}])
    _chat(base_url, "reset lora gate 0", moe_top_k=4, max_tokens=2)
    _chat(base_url, prompt_kv, moe_top_k=4, max_tokens=48, cache_prompt=True)
    res_a_warm = _chat(base_url, prompt_kv, moe_top_k=4, max_tokens=48, cache_prompt=True)

    t0 = time.perf_counter()
    _set_global_lora(base_url, [{"id": 1, "scale": 1.0}])
    switch_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    res_b_kv = _chat(base_url, prompt_kv, moe_top_k=4, max_tokens=48, cache_prompt=True)

    res_c_cache_n: Optional[int] = None
    if n_loaded >= 3:
        _set_global_lora(base_url, [{"id": 2, "scale": 1.0}])
        res_c_kv = _chat(base_url, prompt_kv, moe_top_k=4, max_tokens=24, cache_prompt=True)
        res_c_cache_n = res_c_kv["cache_n"]

    # Per-LoRA prompt-cache round-trip: switching back to A restores A's own LoRA-tagged
    # prompt cache entry (not B's) and must match A_warm bit-for-bit.
    _set_global_lora(base_url, [{"id": 0, "scale": 1.0}])
    res_a_restored = _chat(base_url, prompt_kv, moe_top_k=4, max_tokens=48, cache_prompt=True)

    # 2. Cold A -> B -> A bit-exact greedy parity (cache_prompt=False isolates adapter state
    #    from checkpoint batch-size rounding so A1 and A2 evaluate identical 1-shot prefills).
    _set_global_lora(base_url, [{"id": 0, "scale": 1.0}])
    res_a1 = _chat(base_url, prompt_cold, moe_top_k=4, max_tokens=48, cache_prompt=False)
    _set_global_lora(base_url, [{"id": 1, "scale": 1.0}])
    res_b1 = _chat(base_url, prompt_cold, moe_top_k=4, max_tokens=48, cache_prompt=False)
    _set_global_lora(base_url, [{"id": 0, "scale": 1.0}])
    res_a2 = _chat(base_url, prompt_cold, moe_top_k=4, max_tokens=48, cache_prompt=False)

    # 3. Repeated 12-cycle switch leak check (RSS & VRAM)
    rss_before = _proc_rss_mib(server_pid)
    vram_before = _vram_used_mib()
    switch_times: List[float] = []
    for i in range(12):
        target_id = i % n_loaded
        ts = time.perf_counter()
        _set_global_lora(base_url, [{"id": target_id, "scale": 1.0}])
        switch_times.append(round((time.perf_counter() - ts) * 1000.0, 2))
        _chat(base_url, f"ping {i}", moe_top_k=2, max_tokens=4, cache_prompt=False)
    rss_after = _proc_rss_mib(server_pid)
    vram_after = _vram_used_mib()

    # 4. Concurrent per-request isolation (id=0 vs id=1 fired concurrently against llama-server)
    _set_global_lora(base_url, [{"id": 0, "scale": 1.0}])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(
            _chat, base_url, prompt_cold, moe_top_k=4, max_tokens=48,
            lora=[{"id": 0, "scale": 1.0}], cache_prompt=False,
        )
        f1 = pool.submit(
            _chat, base_url, prompt_cold, moe_top_k=4, max_tokens=48,
            lora=[{"id": 1, "scale": 1.0}], cache_prompt=False,
        )
        conc_a = f0.result()
        conc_b = f1.result()

    kv_inv_pass = (res_b_kv["cache_n"] == 0) and (res_c_cache_n in (None, 0))
    return {
        "loaded_adapters": n_loaded,
        "switch_ms_first": switch_ms,
        "switch_ms_median_12x": round(statistics.median(switch_times), 2),
        "kv_invalidation_a_to_b_cache_n": res_b_kv["cache_n"],
        "kv_invalidation_b_to_c_cache_n": res_c_cache_n,
        "kv_invalidation_pass": kv_inv_pass,
        "per_lora_prompt_cache_a_restored_cache_n": res_a_restored["cache_n"],
        "per_lora_prompt_cache_a_matches_warm": (res_a_restored["content"] == res_a_warm["content"]),
        "adapters_diverge_on_same_prompt": (res_a1["content"] != res_b1["content"]),
        "a_b_a_cold_cache_n": [res_a1["cache_n"], res_b1["cache_n"], res_a2["cache_n"]],
        "a_b_a_greedy_exact_parity": (res_a1["content"] == res_a2["content"]),
        "concurrent_isolation_a_matches_a1": (conc_a["content"] == res_a1["content"]),
        "concurrent_isolation_b_matches_b1": (conc_b["content"] == res_b1["content"]),
        "rss_before_mib": rss_before,
        "rss_after_mib": rss_after,
        "rss_delta_mib": round(rss_after - rss_before, 1),
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
        "vram_delta_mib": vram_after - vram_before,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="ARGUS v2.0.1 P0 decode profiler & P3 Multi-LoRA live verifier")
    ap.add_argument("--model", default=str(REPO_ROOT / "scratch" / "models" / "gemma-4-26B_q4_0-it.gguf"))
    ap.add_argument("--lora-dir", action="append", default=[], help="Extra adapter search directories")
    ap.add_argument("--port", type=int, default=18292)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--min-free-vram-mib", type=int, default=3200)
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "measurements" / "v201-2026-12-02" / "decode_profile_v201.json"))
    args = ap.parse_args()

    used_init, free_init = check_vram_available(args.min_free_vram_mib)
    lora_scales = plan_multi_lora_scales(
        args.model,
        free_vram_mib=float(free_init),
        extra_dirs=args.lora_dir or None,
        max_adapters=4,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_path.parent
    base_url = f"http://127.0.0.1:{args.port}"
    prompt = (
        "Write a detailed technical explanation of how CPU caches, TLBs, and page tables interact "
        "during sparse matrix multiplication on DDR4 memory."
    )

    git_rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    report: Dict[str, Any] = {
        "git_rev": git_rev,
        "git_dirty": git_dirty,
        "model": Path(args.model).name,
        "initial_vram_mib": {"used": used_init, "free": free_init},
        "planned_loras": [{"name": Path(p).stem, "scale": s} for p, s in lora_scales],
        "repeats": args.repeats,
        "max_tokens": args.max_tokens,
    }

    # 1. Interleaved A-B-A-B perturbation gate (PROFILE=0 vs PROFILE=1) to cancel laptop CPU thermal drift.
    #    Uses exact same lora_scales on both modes across 2 interleaved rounds x 3 repeats = 6 paired samples/K.
    pert_samples: Dict[int, Dict[str, List[float]]] = {
        0: {f"K={k}": [] for k in (8, 4, 2)},
        1: {f"K={k}": [] for k in (8, 4, 2)},
    }
    for rnd, p_lvl in enumerate((0, 1, 0, 1)):
        proc_ab = _start_server(
            model=args.model,
            lora_scales=lora_scales or None,
            port=args.port,
            extra_env={"ARGUS_AUTO": "1", "ARGUS_P3_COALESCE": "1", "ARGUS_DECODE_PROFILE": str(p_lvl)},
            log_path=log_dir / f"pert_r{rnd}_p{p_lvl}.log",
        )
        try:
            _chat(base_url, "warmup pert", moe_top_k=4, max_tokens=8, cache_prompt=False)
            for k in (8, 4, 2):
                for i in range(3):
                    res = _chat(base_url, prompt, moe_top_k=k, max_tokens=args.max_tokens, cache_prompt=False)
                    pert_samples[p_lvl][f"K={k}"].append(res["tok_s"])
        finally:
            _stop_server(proc_ab)
        (log_dir / f"pert_r{rnd}_p{p_lvl}.log").unlink(missing_ok=True)
        time.sleep(2.0)

    report["profile_0_baseline"] = {
        f"K={k}": {
            "repeats": len(pert_samples[0][f"K={k}"]),
            "median_tok_s": round(statistics.median(pert_samples[0][f"K={k}"]), 2),
            "samples_tok_s": pert_samples[0][f"K={k}"],
        }
        for k in (8, 4, 2)
    }
    pert: Dict[str, Any] = {}
    for k in (8, 4, 2):
        key = f"K={k}"
        b_tps = round(statistics.median(pert_samples[0][key]), 2)
        m_tps = round(statistics.median(pert_samples[1][key]), 2)
        pct = round(((m_tps - b_tps) / b_tps) * 100.0, 2) if b_tps > 0 else 0.0
        pert[key] = {
            "design": "interleaved_ABAB_6_samples",
            "baseline_tok_s": b_tps,
            "profile1_tok_s": m_tps,
            "profile1_samples_tok_s": pert_samples[1][key],
            "delta_pct": pct,
            "pass_lt_1_5pct": abs(pct) < 1.5,
        }
    report["perturbation_gate"] = pert

    # 2. Level 1 PROFILE=1 with overlap=1 (with LoRA ON, LoRA OFF, + Multi-LoRA live gates)
    proc1 = _start_server(
        model=args.model,
        lora_scales=lora_scales or None,
        port=args.port,
        extra_env={"ARGUS_AUTO": "1", "ARGUS_P3_COALESCE": "1", "ARGUS_DECODE_PROFILE": "1"},
        log_path=log_dir / "prof1_ov1.log",
    )
    try:
        report["vram_mib_multi_lora"] = _vram_used_mib()
        p1_lora_on: Dict[str, Any] = {}
        for k in (8, 4, 2):
            p1_lora_on[f"K={k}"] = _run_repeated_profiled(base_url, prompt, moe_top_k=k, repeats=args.repeats, max_tokens=args.max_tokens)
        report["profile_1_overlap1_lora1"] = p1_lora_on

        # LoRA OFF A/B (scale=0.0 on all loaded adapters)
        if lora_scales:
            _set_global_lora(base_url, [])
            p1_lora_off: Dict[str, Any] = {}
            for k in (8, 4, 2):
                p1_lora_off[f"K={k}"] = _run_repeated_profiled(base_url, prompt, moe_top_k=k, repeats=args.repeats, max_tokens=args.max_tokens)
            report["profile_1_overlap1_lora0"] = p1_lora_off
            lora_cost: Dict[str, Any] = {}
            for k in (8, 4, 2):
                key = f"K={k}"
                w_on = p1_lora_on[key]["profile_median"]["decode_wall_ms"]
                w_off = p1_lora_off[key]["profile_median"]["decode_wall_ms"]
                lora_cost[key] = {
                    "lora_on_ms": w_on,
                    "lora_off_ms": w_off,
                    "lora_delta_ms": round(w_on - w_off, 3),
                }
            report["lora_cost_ab"] = lora_cost

        # Mandatory Multi-LoRA live gates
        report["multi_lora_gates"] = run_multi_lora_gates(base_url, proc1.pid, len(lora_scales))
    finally:
        _stop_server(proc1)
    time.sleep(4.0)

    # 3. Level 1 PROFILE=1 with overlap=0 (measured real overlap delta vs overlap_upper_bound_ms!)
    proc_ov0 = _start_server(
        model=args.model,
        lora_scales=lora_scales or None,
        port=args.port,
        extra_env={
            "ARGUS_AUTO": "1",
            "ARGUS_P3_COALESCE": "1",
            "ARGUS_HETERO_OVERLAP": "0",
            "ARGUS_DECODE_PROFILE": "1",
        },
        log_path=log_dir / "prof1_ov0.log",
    )
    try:
        p1_ov0: Dict[str, Any] = {}
        for k in (8, 4, 2):
            p1_ov0[f"K={k}"] = _run_repeated_profiled(base_url, prompt, moe_top_k=k, repeats=args.repeats, max_tokens=args.max_tokens)
        report["profile_1_overlap0_lora1"] = p1_ov0
    finally:
        _stop_server(proc_ov0)
    time.sleep(4.0)

    # 4. Level 2 PROFILE=2 (CPU inner MUL_MAT_ID prep/compute vs ggml_barrier wait breakdown)
    proc2 = _start_server(
        model=args.model,
        lora_scales=lora_scales or None,
        port=args.port,
        extra_env={"ARGUS_AUTO": "1", "ARGUS_P3_COALESCE": "1", "ARGUS_DECODE_PROFILE": "2"},
        log_path=log_dir / "prof2_cpu.log",
    )
    try:
        p2: Dict[str, Any] = {}
        for k in (8, 4, 2):
            p2[f"K={k}"] = _run_repeated_profiled(base_url, prompt, moe_top_k=k, repeats=3, max_tokens=args.max_tokens)
        report["profile_2_cpu_inner"] = p2
    finally:
        _stop_server(proc2)

    # Clean up temporary server logs before saving JSON
    for lf in ("prof0.log", "prof1_ov1.log", "prof1_ov0.log", "prof2_cpu.log"):
        (log_dir / lf).unlink(missing_ok=True)

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "vram_mib_multi_lora": report.get("vram_mib_multi_lora"),
        "planned_loras": report["planned_loras"],
        "perturbation_gate": report["perturbation_gate"],
        "lora_cost_ab": report.get("lora_cost_ab"),
        "multi_lora_gates": report.get("multi_lora_gates"),
        "overlap1_profiles": {k: v.get("profile_median") for k, v in report["profile_1_overlap1_lora1"].items()},
        "overlap0_profiles": {k: v.get("profile_median") for k, v in report["profile_1_overlap0_lora1"].items()},
        "cpu_inner_profiles": {k: v.get("profile_median") for k, v in report["profile_2_cpu_inner"].items()},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

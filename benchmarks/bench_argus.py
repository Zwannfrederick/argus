#!/usr/bin/env python3
"""Controlled hardware A/B benchmark harness for ARGUS v2.0 on Gemma-4-26B-A4B-QAT-KAT-v1.

Measures:
  1. Single-pass VoC (preserve_kv=True) vs stateless /embeddings (probe overhead, cache_n, TTFT,
     K=2->K=8 KV-contamination guard, P3 engagement under --embeddings, Dynamic RAM under ARGUS_AUTO=1).
  2. Gemma 4 ARGUS_HETERO_OVERLAP=1 vs 0 (decode tok/s + greedy token equality gate).
  3. Per-layer moe_top_k_layers hourglass profile vs uniform K=2 / K=4 / K=8 (decode tok/s + accuracy).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from argus_cache.adapters.llama_server import ARGUS_LLAMA_SERVER, discover_local_loras, llama_server_command  # noqa: E402
from argus_cache.voc import VoCGate, build_layer_k_profile, find_voc_dir, probe_voc_sync  # noqa: E402


def _check_vram_guard(min_free_mib: int = 3200) -> None:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=3.0,
    )
    if r.returncode == 0 and r.stdout.strip():
        used, free = [int(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")[:2]]
        if free < min_free_mib:
            raise SystemExit(
                f"GPU VRAM guard: only {free} MiB free (need >= {min_free_mib} MiB; {used} MiB used)."
            )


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


def _start_server(
    *,
    model: str,
    lora: Optional[str],
    port: int,
    extra_env: Dict[str, str],
    embeddings: bool = True,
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
        lora_paths=[lora] if lora else None,
        embeddings=embeddings,
        pooling="last" if embeddings else None,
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


def _chat_call(
    base_url: str,
    messages: List[Dict[str, Any]],
    *,
    moe_top_k: int = 0,
    moe_top_k_layers: Optional[List[int]] = None,
    enable_thinking: bool = False,
    max_tokens: int = 96,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if moe_top_k > 0:
        payload["moe_top_k"] = moe_top_k
    if moe_top_k_layers:
        payload["moe_top_k_layers"] = moe_top_k_layers
    t0 = time.perf_counter()
    with httpx.Client(timeout=240.0) as client:
        r = client.post(f"{base_url}/v1/chat/completions", json=payload)
        r.raise_for_status()
        data = r.json()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    msg = data["choices"][0]["message"]
    timings = data.get("timings") or {}
    return {
        "wall_ms": round(wall_ms, 1),
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "prompt_n": int(timings.get("prompt_n") or 0),
        "cache_n": int(timings.get("cache_n") or 0),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
        "prompt_tok_s": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "predicted_n": int(timings.get("predicted_n") or 0),
        "decode_tok_s": round(float(timings.get("predicted_per_second") or 0.0), 2),
    }


def _get_props_argus(base_url: str) -> Dict[str, Any]:
    with httpx.Client(timeout=5.0) as client:
        return (client.get(f"{base_url}/props").json()).get("argus") or {}


def run_benchmark(model: str, lora: Optional[str], voc_dir: Path, port: int, out_path: Path) -> Dict[str, Any]:
    gate = VoCGate.from_dir(voc_dir)
    base_url = f"http://127.0.0.1:{port}"
    log_dir = out_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    git_rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    results: Dict[str, Any] = {
        "git_rev": git_rev,
        "git_dirty": git_dirty,
        "model": Path(model).name,
        "lora": Path(lora).name if lora else None,
        "voc_gate": gate.info(),
    }

    # ── 1. Single-pass preserve_kv VoC + P3-with-embeddings + Dynamic RAM under standalone ARGUS_AUTO=1 ──
    proc = _start_server(
        model=model,
        lora=lora,
        port=port,
        extra_env={"ARGUS_AUTO": "1", "ARGUS_P3_COALESCE": "1", "ARGUS_P3_LOG": "1"},
        embeddings=True,
        log_path=log_dir / "server_auto_overlap1.log",
    )
    try:
        props_init = _get_props_argus(base_url)
        results["vram_mib_auto"] = _vram_used_mib()
        results["props_init"] = props_init

        # Long easy prompt (~550 tokens) to trigger P3 AND demonstrate single-pass KV reuse!
        filler = " ".join(
            f"Paragraph {i}: Consumer GPUs have limited VRAM while system DDR4 RAM holds sparse MoE expert weights."
            for i in range(28)
        )
        long_easy_msgs = [{"role": "user", "content": f"{filler}\n\nSoru: Türkiye'nin başkenti neresidir? Tek kelime yaz."}]
        short_easy_msgs = [{"role": "user", "content": "Merhaba, 2+2 kaç eder? Sadece sayıyı yaz."}]
        hard_msgs = [{"role": "user", "content": "A train travels 180 km in 2.5 hours, then 144 km in 1.5 hours. What is its average speed in km/h? Give exact number."}]

        # A) Stateless baseline (preserve_kv=False) on long easy prompt
        # First clear slot with an unrelated dummy call so baseline starts cold
        _chat_call(base_url, [{"role": "user", "content": "reset slot alpha 991"}], moe_top_k=2, max_tokens=2)
        dec_stateless = probe_voc_sync(base_url, gate, long_easy_msgs, think_k=4, preserve_kv=False)
        res_stateless = _chat_call(
            base_url,
            long_easy_msgs,
            moe_top_k=dec_stateless.moe_top_k,
            enable_thinking=dec_stateless.enable_thinking,
            max_tokens=16,
        )

        # B) Single-pass KV-preserving VoC (preserve_kv=True) on same long easy prompt (cold slot!)
        _chat_call(base_url, [{"role": "user", "content": "reset slot beta 882"}], moe_top_k=2, max_tokens=2)
        p3_before = int(_get_props_argus(base_url).get("p3_calls", 0))
        dec_single = probe_voc_sync(base_url, gate, long_easy_msgs, think_k=4, preserve_kv=True)
        p3_after = int(_get_props_argus(base_url).get("p3_calls", 0))
        res_single = _chat_call(
            base_url,
            long_easy_msgs,
            moe_top_k=dec_single.moe_top_k,
            enable_thinking=dec_single.enable_thinking,
            max_tokens=16,
        )

        # C) Short easy prompt comparison
        _chat_call(base_url, [{"role": "user", "content": "reset slot gamma 773"}], moe_top_k=2, max_tokens=2)
        dec_short_stateless = probe_voc_sync(base_url, gate, short_easy_msgs, think_k=4, preserve_kv=False)
        res_short_stateless = _chat_call(
            base_url, short_easy_msgs, moe_top_k=dec_short_stateless.moe_top_k, enable_thinking=dec_short_stateless.enable_thinking, max_tokens=16
        )
        _chat_call(base_url, [{"role": "user", "content": "reset slot delta 664"}], moe_top_k=2, max_tokens=2)
        dec_short_single = probe_voc_sync(base_url, gate, short_easy_msgs, think_k=4, preserve_kv=True)
        res_short_single = _chat_call(
            base_url, short_easy_msgs, moe_top_k=dec_short_single.moe_top_k, enable_thinking=dec_short_single.enable_thinking, max_tokens=16
        )

        # D) K=2 -> K=8 escalation safety gate (must NOT reuse K=2 KV!)
        _chat_call(base_url, [{"role": "user", "content": "reset slot eps 555"}], moe_top_k=2, max_tokens=2)
        dec_hard = probe_voc_sync(base_url, gate, hard_msgs, think_k=8, preserve_kv=True)
        res_hard = _chat_call(
            base_url, hard_msgs, moe_top_k=dec_hard.moe_top_k, enable_thinking=dec_hard.enable_thinking, max_tokens=256
        )

        results["single_pass_voc"] = {
            "long_prompt_stateless": {"voc": dec_stateless.to_dict(), "chat": res_stateless},
            "long_prompt_preserve_kv": {"voc": dec_single.to_dict(), "chat": res_single},
            "short_prompt_stateless": {"voc": dec_short_stateless.to_dict(), "chat": res_short_stateless},
            "short_prompt_preserve_kv": {"voc": dec_short_single.to_dict(), "chat": res_short_single},
            "hard_escalation_guard": {"voc": dec_hard.to_dict(), "chat": res_hard},
            "p3_calls_delta_under_embeddings": p3_after - p3_before,
        }

        # ── 2. Overlap=1 decode samples (6 greedy samples x K=8, K=4, K=2) + Hourglass per-layer profile ──
        bench_prompt = [{"role": "user", "content": "Write a detailed technical explanation of how CPU caches, TLBs, and page tables interact during sparse matrix multiplication."}]
        overlap_on: Dict[str, Any] = {}
        for k in (8, 4, 2):
            tps_list = []
            first_text = ""
            for i in range(6):
                _chat_call(base_url, [{"role": "user", "content": f"flush {k}_{i}"}], moe_top_k=k, max_tokens=2)
                r = _chat_call(base_url, bench_prompt, moe_top_k=k, enable_thinking=False, max_tokens=96)
                tps_list.append(r["decode_tok_s"])
                if i == 0:
                    first_text = r["content"]
            overlap_on[f"K={k}"] = {"median_tok_s": round(statistics.median(tps_list), 2), "samples": tps_list, "greedy_text": first_text}

        # Per-layer hourglass profile: [4 x 8, 8 x 14, 4 x 8] (mean K = 5.87)
        hg_layers = build_layer_k_profile(30, edge_k=4, mid_k=8)
        hg_tps = []
        for i in range(6):
            _chat_call(base_url, [{"role": "user", "content": f"flush hg_{i}"}], moe_top_k=4, max_tokens=2)
            r = _chat_call(base_url, bench_prompt, moe_top_k_layers=hg_layers, enable_thinking=False, max_tokens=96)
            hg_tps.append(r["decode_tok_s"])

        # Hard math accuracy check on hourglass vs K=8 vs K=4
        math_suite = [
            ("What is 37 * 48 - 29 * 17? Answer with only the final integer.", "1283"),
            ("If 3x + 7 = 52, what is x^2 - 4x? Answer with only the final integer.", "165"),
            ("A rectangle has perimeter 68 and width 13. What is its area? Answer with only the final integer.", "273"),
            ("Find the sum of all integers from 15 to 45 inclusive. Answer with only the final integer.", "930"),
        ]
        profile_acc: Dict[str, Any] = {}
        for label, kw in (
            ("K=8_think", {"moe_top_k": 8, "enable_thinking": True}),
            ("K=4_think", {"moe_top_k": 4, "enable_thinking": True}),
            ("hourglass_4_8_4_think", {"moe_top_k_layers": hg_layers, "enable_thinking": True}),
        ):
            hits = 0
            tps_m = []
            for q, ans in math_suite:
                r = _chat_call(base_url, [{"role": "user", "content": q}], max_tokens=384, **kw)
                ok = ans in (r["content"] or "")
                hits += int(ok)
                tps_m.append(r["decode_tok_s"])
            profile_acc[label] = {"score": f"{hits}/{len(math_suite)}", "median_tok_s": round(statistics.median(tps_m), 2)}

        results["overlap_on"] = overlap_on
        results["per_layer_hourglass"] = {
            "schedule": hg_layers,
            "mean_k": round(sum(hg_layers) / len(hg_layers), 2),
            "median_tok_s": round(statistics.median(hg_tps), 2),
            "samples": hg_tps,
            "math_comparison": profile_acc,
        }
        results["props_final"] = _get_props_argus(base_url)
    finally:
        _stop_server(proc)

    # ── 3. Control server: ARGUS_HETERO_OVERLAP=0 (verify speedup + lossless greedy parity) ──
    proc_ctl = _start_server(
        model=model,
        lora=lora,
        port=port,
        extra_env={"ARGUS_AUTO": "1", "ARGUS_P3_COALESCE": "1", "ARGUS_HETERO_OVERLAP": "0"},
        embeddings=True,
        log_path=log_dir / "server_auto_overlap0.log",
    )
    try:
        bench_prompt = [{"role": "user", "content": "Write a detailed technical explanation of how CPU caches, TLBs, and page tables interact during sparse matrix multiplication."}]
        overlap_off: Dict[str, Any] = {}
        parity: Dict[str, bool] = {}
        for k in (8, 4, 2):
            tps_list = []
            first_text = ""
            for i in range(6):
                _chat_call(base_url, [{"role": "user", "content": f"flush_off {k}_{i}"}], moe_top_k=k, max_tokens=2)
                r = _chat_call(base_url, bench_prompt, moe_top_k=k, enable_thinking=False, max_tokens=96)
                tps_list.append(r["decode_tok_s"])
                if i == 0:
                    first_text = r["content"]
            overlap_off[f"K={k}"] = {"median_tok_s": round(statistics.median(tps_list), 2), "samples": tps_list}
            parity[f"K={k}"] = (first_text == results["overlap_on"][f"K={k}"]["greedy_text"])
        results["overlap_off"] = overlap_off
        results["overlap_greedy_exact_parity"] = parity
    finally:
        _stop_server(proc_ctl)

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="ARGUS v2.0 hardware A/B benchmark")
    ap.add_argument("--model", default=str(REPO_ROOT / "scratch" / "models" / "gemma-4-26B_q4_0-it.gguf"))
    ap.add_argument("--lora", default=None, help="Explicit LoRA GGUF path (auto-discovered via --lora-dir / ARGUS_LORA_DIRS if omitted)")
    ap.add_argument("--lora-dir", action="append", default=[], help="Extra LoRA search directories")
    ap.add_argument("--voc-dir", default=None, help="VoC gate directory (or set ARGUS_VOC_DIR)")
    ap.add_argument("--port", type=int, default=18290)
    ap.add_argument("--min-free-vram-mib", type=int, default=3200)
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "measurements" / "v200-2026-12-02" / "gemma4_kat_v200_ab.json"))
    args = ap.parse_args()

    _check_vram_guard(args.min_free_vram_mib)
    voc_dir = Path(args.voc_dir) if args.voc_dir else find_voc_dir()
    if voc_dir is None:
        raise SystemExit("VoC gate directory not found; pass --voc-dir or set ARGUS_VOC_DIR")
    lora = args.lora if args.lora and Path(args.lora).is_file() else None
    if lora is None:
        found = discover_local_loras(extra_dirs=args.lora_dir or None, base_model_path=args.model)
        if found:
            lora = found[0]["path"]
    res = run_benchmark(args.model, lora, voc_dir, args.port, Path(args.out))
    print(json.dumps({
        "vram_mib_auto": res["vram_mib_auto"],
        "ram_pinned_layers": res["props_init"].get("ram_pinned_layers"),
        "p3_calls_delta": res["single_pass_voc"]["p3_calls_delta_under_embeddings"],
        "long_stateless_prompt_n": res["single_pass_voc"]["long_prompt_stateless"]["chat"]["prompt_n"],
        "long_preserve_kv_prompt_n": res["single_pass_voc"]["long_prompt_preserve_kv"]["chat"]["prompt_n"],
        "long_preserve_kv_cache_n": res["single_pass_voc"]["long_prompt_preserve_kv"]["chat"]["cache_n"],
        "hard_guard_cache_n": res["single_pass_voc"]["hard_escalation_guard"]["chat"]["cache_n"],
        "overlap_on": {k: v["median_tok_s"] for k, v in res["overlap_on"].items()},
        "overlap_off": {k: v["median_tok_s"] for k, v in res["overlap_off"].items()},
        "overlap_greedy_parity": res["overlap_greedy_exact_parity"],
        "hourglass": {
            "median_tok_s": res["per_layer_hourglass"]["median_tok_s"],
            "math": res["per_layer_hourglass"]["math_comparison"],
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

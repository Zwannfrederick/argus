#!/usr/bin/env python3
"""ARGUS Phase 4 — Bottleneck, CUDA Graph, Expert Residency, P3 Crossover & KV/PSI Audit Harness.

Local validation target: RTX 3050 Ti 4 GB + i5-11300H + 32 GB RAM (zero Colab usage).
No performance optimizations are enabled; strictly measures v2.2.0 + permanent default-OFF diagnostics.

Usage (recommended under benchmarks/quiet.sh):
  benchmarks/quiet.sh .venv/bin/python benchmarks/phase4_audit.py --suite all --out-dir docs/measurements/v22x-phase4-audit
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Ensure sibling modules import cleanly whether invoked from repo root or benchmarks/
sys.path.insert(0, str(Path(__file__).resolve().parent))

import expert_trace_replay as replay_mod
from phase4_helpers import (
    MODELS,
    BackgroundMonitor,
    calibrate_exact_token_prompt,
    git_info,
    launch_server,
    parse_cuda_graph_debug,
    parse_p3_log_entries,
    read_gguf_expert_and_ctx_info,
    sample_gpu,
    sample_meminfo,
    sample_proc_stats,
    server_chat,
    server_completion,
    server_expert_stats,
    server_props,
    server_reset,
    stats_summary,
)
from phase4_prompts import build_prompt_of_length, get_train_eval_corpus

ROOFLINE_PROMPT = (
    "Explain in clear technical prose how memory bandwidth, cache line alignment, and PCIe DMA "
    "scheduling interact during autoregressive decoding of sparse Mixture-of-Experts models on "
    "a 4 GB laptop GPU with 32 GB DDR4 host RAM."
)


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _median_profile(profiles: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not profiles:
        return {}
    out: Dict[str, Any] = {}
    for key in profiles[0]:
        vals = [p.get(key) for p in profiles if key in p]
        non_null = [v for v in vals if v is not None]
        if key in ("event_ring_overflows", "lm_head_hw_skipped_cuda_graph", "logits_d2h_hw_skipped_cuda_graph"):
            out[key] = int(max(non_null)) if non_null else 0
        elif not non_null:
            out[key] = None
        elif isinstance(non_null[0], bool):
            out[key] = non_null[-1]
        elif isinstance(non_null[0], (int, float)):
            out[key] = round(float(statistics.median(non_null)), 3)
        else:
            out[key] = non_null[-1]
    return out


# ---------------------------------------------------------------------------
# Suite 1: Level-2 Roofline & Instrumentation Perturbation Gate
# ---------------------------------------------------------------------------


def run_suite1_roofline(models: Sequence[str], out_dir: Path, repeats: int = 6) -> Dict[str, Any]:
    logs_dir = out_dir / "logs"
    result: Dict[str, Any] = {
        "suite": "suite1_roofline",
        "timestamp": dt.datetime.now().isoformat(),
        **git_info(),
        "gpu_start": sample_gpu(),
        "perturbation_gate": {},
        "models": {},
    }

    # 1A. Interleaved A / B / C / A2 perturbation gate on Gemma 4 26B (K=8 and K=2)
    pert_modes = [
        ("A1_off", {"ARGUS_DECODE_PROFILE": "0", "ARGUS_EXPERT_STATS": "0"}),
        ("B_expert_stats", {"ARGUS_DECODE_PROFILE": "0", "ARGUS_EXPERT_STATS": "1"}),
        ("C_profile_l2", {"ARGUS_DECODE_PROFILE": "2", "ARGUS_EXPERT_STATS": "0"}),
        ("A2_off", {"ARGUS_DECODE_PROFILE": "0", "ARGUS_EXPERT_STATS": "0"}),
    ]
    pert_runs: Dict[str, Any] = {}
    for mode_name, env_ov in pert_modes:
        srv = launch_server(
            "gemma4",
            env_overrides=env_ov,
            log_path=logs_dir / f"s1_pert_{mode_name}.log",
        )
        mon = BackgroundMonitor(pid=srv.proc.pid)
        mon.start()
        try:
            mode_out: Dict[str, Any] = {}
            for k in (8, 2):
                server_chat(srv.base_url, f"warmup {k}", max_tokens=8, moe_top_k=k)
                toks = []
                for i in range(4):
                    server_chat(srv.base_url, f"flush {k}_{i}", max_tokens=2, moe_top_k=k)
                    r = server_chat(srv.base_url, ROOFLINE_PROMPT, max_tokens=48, moe_top_k=k)
                    toks.append(r["predicted_tok_s"])
                mode_out[f"K{k}"] = stats_summary(toks)
            pert_runs[mode_name] = {"metrics": mode_out, "telemetry": mon.stop()}
        finally:
            srv.stop()
        time.sleep(2.0)

    # Summarize perturbation deltas vs interleaved OFF average (A1 + A2) / 2
    pert_summary: Dict[str, Any] = {}
    for k in (8, 2):
        kk = f"K{k}"
        a_all = pert_runs["A1_off"]["metrics"][kk]["samples"] + pert_runs["A2_off"]["metrics"][kk]["samples"]
        base_med = statistics.median(a_all)
        base_iqr_pct = (stats_summary(a_all)["iqr"] / max(1e-6, base_med)) * 100.0
        drift_pct = (
            (pert_runs["A2_off"]["metrics"][kk]["median"] - pert_runs["A1_off"]["metrics"][kk]["median"])
            / max(1e-6, base_med)
            * 100.0
        )
        b_med = pert_runs["B_expert_stats"]["metrics"][kk]["median"]
        c_med = pert_runs["C_profile_l2"]["metrics"][kk]["median"]
        b_delta = (b_med - base_med) / max(1e-6, base_med) * 100.0
        c_delta = (c_med - base_med) / max(1e-6, base_med) * 100.0
        pert_summary[kk] = {
            "baseline_off_median_tok_s": round(base_med, 2),
            "baseline_iqr_pct": round(base_iqr_pct, 2),
            "a1_to_a2_drift_pct": round(drift_pct, 2),
            "expert_stats_delta_pct": round(b_delta, 2),
            "profile_l2_delta_pct": round(c_delta, 2),
            "expert_stats_within_1_5pct": abs(b_delta) <= 1.5,
            "profile_l2_within_1_5pct": abs(c_delta) <= 1.5,
            "noise_exceeds_1_5pct_gate": base_iqr_pct > 1.5 or abs(drift_pct) > 1.5,
        }
    result["perturbation_gate"] = {"runs": pert_runs, "summary": pert_summary}

    # 1B. Full Level-2 Roofline on both models across K=8, 4, 2
    for mkey in models:
        gguf_info = read_gguf_expert_and_ctx_info(MODELS[mkey]["path"])
        srv = launch_server(
            mkey,
            env_overrides={"ARGUS_DECODE_PROFILE": "2", "ARGUS_EXPERT_STATS": "0"},
            log_path=logs_dir / f"s1_roofline_{mkey}.log",
        )
        m_out: Dict[str, Any] = {"gguf": gguf_info, "by_k": {}, "lm_head_no_cuda_graph_probe": {}}
        try:
            idle_gpu = sample_gpu()
            idle_proc = sample_proc_stats(srv.proc.pid)
            m_out["idle_gpu"] = idle_gpu
            m_out["idle_proc"] = idle_proc

            need_lm_head_probe = False
            for k in MODELS[mkey]["ks"]:
                server_chat(srv.base_url, f"warmup {mkey} {k}", max_tokens=8, moe_top_k=k)
                mon = BackgroundMonitor(pid=srv.proc.pid)
                mon.start()
                toks: List[float] = []
                profs: List[Dict[str, Any]] = []
                for i in range(repeats):
                    server_chat(srv.base_url, f"flush {mkey} {k}_{i}", max_tokens=2, moe_top_k=k)
                    server_reset(srv.base_url, profile=True)
                    r = server_chat(srv.base_url, ROOFLINE_PROMPT, max_tokens=64, moe_top_k=k)
                    p = (server_props(srv.base_url).get("argus") or {}).get("profile") or {}
                    toks.append(r["predicted_tok_s"])
                    if p:
                        profs.append(p)
                tel = mon.stop()
                med_p = _median_profile(profs)
                if med_p.get("lm_head_status") != "ok":
                    need_lm_head_probe = True

                # Roofline effective DRAM bandwidth on CPU MoE compute
                bytes_read_tok = gguf_info["n_layers"] * k * gguf_info["expert_bytes"]
                mmid_ms = float(med_p.get("cpu_mmid_compute_ms") or 0.0)
                cpu_split_ms = float(med_p.get("cpu_split_ms") or 0.0)
                eff_dram_gb_s_compute = (bytes_read_tok / (mmid_ms / 1000.0)) / 1e9 if mmid_ms > 0 else 0.0
                eff_dram_gb_s_split = (bytes_read_tok / (cpu_split_ms / 1000.0)) / 1e9 if cpu_split_ms > 0 else 0.0
                tok_med = stats_summary(toks)["median"]
                pwr = tel.get("gpu_power_mean_w")
                j_per_tok = round(pwr / tok_med, 3) if (pwr and tok_med > 0) else None

                m_out["by_k"][f"K{k}"] = {
                    "tok_s": stats_summary(toks),
                    "profile_median": med_p,
                    "roofline": {
                        "expert_bytes_per_tok_mib": round(bytes_read_tok / (1024**2), 2),
                        "eff_dram_gb_s_mmid_compute": round(eff_dram_gb_s_compute, 2),
                        "eff_dram_gb_s_cpu_split": round(eff_dram_gb_s_split, 2),
                        "ddr4_ceiling_gb_s_measured": 42.2,
                        "ddr4_utilization_pct_compute": round((eff_dram_gb_s_compute / 42.2) * 100.0, 1),
                        "gpu_energy_j_per_tok": j_per_tok,
                    },
                    "telemetry": tel,
                }
        finally:
            srv.stop()
        time.sleep(2.0)

        # If lm_head was skipped due to CUDA Graph in default mode, run a clearly labeled
        # GGML_CUDA_DISABLE_GRAPHS=1 probe to measure actual hardware lm_head_hw_ms!
        if need_lm_head_probe:
            srv_ng = launch_server(
                mkey,
                env_overrides={
                    "ARGUS_DECODE_PROFILE": "2",
                    "ARGUS_EXPERT_STATS": "0",
                    "GGML_CUDA_DISABLE_GRAPHS": "1",
                },
                log_path=logs_dir / f"s1_lmhead_nograph_{mkey}.log",
            )
            try:
                for k in (8, 2):
                    server_chat(srv_ng.base_url, f"warmup ng {k}", max_tokens=6, moe_top_k=k)
                    server_reset(srv_ng.base_url, profile=True)
                    r = server_chat(srv_ng.base_url, ROOFLINE_PROMPT, max_tokens=48, moe_top_k=k)
                    p = (server_props(srv_ng.base_url).get("argus") or {}).get("profile") or {}
                    m_out["lm_head_no_cuda_graph_probe"][f"K{k}"] = {
                        "note": "GGML_CUDA_DISABLE_GRAPHS=1 diagnostic probe for lm_head hardware timing",
                        "tok_s": r["predicted_tok_s"],
                        "lm_head_hw_ms": p.get("lm_head_hw_ms"),
                        "lm_head_status": p.get("lm_head_status"),
                        "last_gpu_split_hw_ms": p.get("last_gpu_split_hw_ms"),
                        "logits_d2h_hw_ms": p.get("logits_d2h_hw_ms"),
                        "logits_d2h_status": p.get("logits_d2h_status"),
                        "sample_ms": p.get("sample_ms"),
                    }
            finally:
                srv_ng.stop()
            time.sleep(2.0)

        result["models"][mkey] = m_out
        _save_json(out_dir / "suite1_roofline.json", result)

    result["gpu_end"] = sample_gpu()
    _save_json(out_dir / "suite1_roofline.json", result)
    return result


# ---------------------------------------------------------------------------
# Suite 2: Perf-1 CUDA Graph K2 Regression Root-Cause (Fixed -b 2048 -ub 512)
# ---------------------------------------------------------------------------


def run_suite2_perf1(out_dir: Path, repeats: int = 4) -> Dict[str, Any]:
    logs_dir = out_dir / "logs"
    result: Dict[str, Any] = {
        "suite": "suite2_perf1",
        "timestamp": dt.datetime.now().isoformat(),
        **git_info(),
        "fixed_config": {"model": "gemma4", "batch": 2048, "ubatch": 512, "ARGUS_FORCE_UBATCH": "1"},
        "configs": {},
    }

    boundary_seed = build_prompt_of_length(245, seed_tag="kv256_boundary")

    for ncmoe in (30, 29):
        cfg_key = f"ncmoe_{ncmoe}"
        aba_runs: Dict[str, Any] = {}
        for phase_name, ext_val in (("A1_off", "0"), ("B_on", "1"), ("A2_off", "0")):
            log_path = logs_dir / f"s2_{cfg_key}_{phase_name}.log"
            env_ov = {
                "ARGUS_FORCE_UBATCH": "1",
                "ARGUS_CUDA_GRAPH_EXT": ext_val,
                "ARGUS_DECODE_PROFILE": "1",
                "GGML_CUDA_GRAPH_DEBUG": "1",
            }
            # Also validate GPU-layer routing capture on ncmoe=29 B_on? Keep perf1 pure (STATS=0)!
            srv = launch_server(
                "gemma4",
                ncmoe=ncmoe,
                batch=2048,
                ubatch=512,
                env_overrides=env_ov,
                log_path=log_path,
            )
            try:
                idle_gpu = sample_gpu()
                mon = BackgroundMonitor(pid=srv.proc.pid)
                mon.start()
                by_k: Dict[str, Any] = {}
                for k in (8, 4, 2):
                    server_chat(srv.base_url, f"warmup p1 {k}", max_tokens=8, moe_top_k=k)
                    toks: List[float] = []
                    profs: List[Dict[str, Any]] = []
                    for i in range(repeats):
                        server_chat(srv.base_url, f"flush p1 {k}_{i}", max_tokens=2, moe_top_k=k)
                        server_reset(srv.base_url, profile=True)
                        r = server_chat(srv.base_url, ROOFLINE_PROMPT, max_tokens=64, moe_top_k=k)
                        p = (server_props(srv.base_url).get("argus") or {}).get("profile") or {}
                        toks.append(r["predicted_tok_s"])
                        if p:
                            profs.append(p)
                    by_k[f"K{k}"] = {
                        "tok_s": stats_summary(toks),
                        "profile_median": _median_profile(profs),
                    }

                # 256-token KV boundary greedy parity (prompt ~240 + 64 gen crosses 256-cell S1 mirror boundary)
                b_prompt, b_tok_n = calibrate_exact_token_prompt(srv.base_url, boundary_seed, 240)
                b_res = server_completion(srv.base_url, b_prompt, n_predict=64, moe_top_k=2, cache_prompt=False)
                tel = mon.stop()
                log_txt = srv.read_log()
                aba_runs[phase_name] = {
                    "idle_gpu": idle_gpu,
                    "by_k": by_k,
                    "kv256_boundary": {
                        "prompt_tokens": b_tok_n,
                        "predicted_n": b_res["predicted_n"],
                        "output_text": b_res["content"],
                        "tok_s": b_res["predicted_tok_s"],
                    },
                    "cuda_graph_debug": parse_cuda_graph_debug(log_txt),
                    "telemetry": tel,
                }
            finally:
                srv.stop()
            time.sleep(2.0)

        # Compute A/B/A deltas and parity checks
        comp: Dict[str, Any] = {}
        for k in (8, 4, 2):
            kk = f"K{k}"
            a1 = aba_runs["A1_off"]["by_k"][kk]["tok_s"]["median"]
            b = aba_runs["B_on"]["by_k"][kk]["tok_s"]["median"]
            a2 = aba_runs["A2_off"]["by_k"][kk]["tok_s"]["median"]
            a_avg = 0.5 * (a1 + a2)
            comp[kk] = {
                "A1_off_tok_s": a1,
                "B_on_tok_s": b,
                "A2_off_tok_s": a2,
                "delta_vs_A_avg_pct": round(((b - a_avg) / max(1e-6, a_avg)) * 100.0, 2),
                "A1_profile": aba_runs["A1_off"]["by_k"][kk]["profile_median"],
                "B_profile": aba_runs["B_on"]["by_k"][kk]["profile_median"],
            }
        t_a1 = aba_runs["A1_off"]["kv256_boundary"]["output_text"]
        t_b = aba_runs["B_on"]["kv256_boundary"]["output_text"]
        t_a2 = aba_runs["A2_off"]["kv256_boundary"]["output_text"]
        comp["kv256_boundary_parity"] = {
            "A1_eq_A2": t_a1 == t_a2,
            "B_eq_A1": t_b == t_a1,
            "B_eq_A2": t_b == t_a2,
        }
        comp["idle_vram_mib"] = {
            "A1_off": aba_runs["A1_off"]["idle_gpu"].get("vram_used_mib"),
            "B_on": aba_runs["B_on"]["idle_gpu"].get("vram_used_mib"),
            "A2_off": aba_runs["A2_off"]["idle_gpu"].get("vram_used_mib"),
        }
        result["configs"][cfg_key] = {"runs": aba_runs, "comparison": comp}
        _save_json(out_dir / "suite2_perf1.json", result)

    # Record live measured VRAM compute buffer delta between ncmoe=29 and ncmoe=30!
    v30 = result["configs"]["ncmoe_30"]["comparison"]["idle_vram_mib"]["A1_off"]
    v29 = result["configs"]["ncmoe_29"]["comparison"]["idle_vram_mib"]["A1_off"]
    if v30 is not None and v29 is not None:
        result["measured_gpu_moe_layer_plus_compute_buf_delta_mib"] = round(v29 - v30, 1)
    _save_json(out_dir / "suite2_perf1.json", result)
    return result


# ---------------------------------------------------------------------------
# Suite 3: Expert Distribution & Split Train/Eval Trace Replay
# ---------------------------------------------------------------------------


def run_suite3_expert(models: Sequence[str], out_dir: Path) -> Dict[str, Any]:
    logs_dir = out_dir / "logs"
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    # Load Suite 1 baseline profiles if available for realistic latency modeling
    s1_path = out_dir / "suite1_roofline.json"
    s1_data = json.loads(s1_path.read_text()) if s1_path.exists() else {}
    s2_path = out_dir / "suite2_perf1.json"
    s2_data = json.loads(s2_path.read_text()) if s2_path.exists() else {}

    train_items, eval_items = get_train_eval_corpus(include_long_rag=True, rag_tokens=(4096, 16384))
    train_hashes = [str(x["sha256"]) for x in train_items]
    eval_hashes = [str(x["sha256"]) for x in eval_items]
    isolation = replay_mod.verify_disjoint_prompt_hashes(train_hashes, eval_hashes)

    result: Dict[str, Any] = {
        "suite": "suite3_expert",
        "timestamp": dt.datetime.now().isoformat(),
        **git_info(),
        "corpus_isolation": isolation,
        "gpu_layer_coverage_probe": {},
        "models": {},
    }

    # 3A. Verify BOTH CPU and GPU routing capture on Gemma 4 -ncmoe 29 (layer 29 GPU, layers 0..28 CPU)
    gpu_probe_trace = traces_dir / "gemma4_ncmoe29_probe.bin"
    srv_probe = launch_server(
        "gemma4",
        ncmoe=29,
        env_overrides={
            "ARGUS_EXPERT_STATS": "1",
            "ARGUS_EXPERT_TRACE": str(gpu_probe_trace),
            "ARGUS_DECODE_PROFILE": "0",
        },
        log_path=logs_dir / "s3_gpu_layer_probe.log",
    )
    try:
        server_reset(srv_probe.base_url, profile=False, expert_stats=True, flush_trace=True, truncate_trace=True)
        server_chat(srv_probe.base_url, "List three benefits of static typing in Rust.", max_tokens=24, moe_top_k=8)
        server_reset(srv_probe.base_url, profile=False, expert_stats=False, flush_trace=True)
        est = server_expert_stats(srv_probe.base_url)
        result["gpu_layer_coverage_probe"] = {
            "ncmoe": 29,
            "cpu_layers_observed": est.get("cpu_layers_observed"),
            "gpu_layers_observed": est.get("gpu_layers_observed"),
            "n_layers": est.get("n_layers"),
            "full_coverage": (
                len(est.get("cpu_layers_observed", [])) + len(est.get("gpu_layers_observed", []))
                == est.get("n_layers")
                and 29 in est.get("gpu_layers_observed", [])
            ),
            "oob_layer_events": est.get("oob_layer_events"),
            "oob_expert_events": est.get("oob_expert_events"),
            "trace_dropped_records": est.get("trace_dropped_records"),
            "gpu_stage_overflows": est.get("gpu_stage_overflows"),
        }
    finally:
        srv_probe.stop()
    time.sleep(2.0)

    # 3B. Collect Train & Eval traces across K=8, 4, 2 on each model and run split replay
    for mkey in models:
        gguf_info = read_gguf_expert_and_ctx_info(MODELS[mkey]["path"])
        active_trace = traces_dir / f"{mkey}_active.bin"
        srv = launch_server(
            mkey,
            ctx=32768,
            env_overrides={
                "ARGUS_EXPERT_STATS": "1",
                "ARGUS_EXPERT_TRACE": str(active_trace),
                "ARGUS_DECODE_PROFILE": "0",
            },
            log_path=logs_dir / f"s3_expert_{mkey}.log",
        )
        m_out: Dict[str, Any] = {"gguf": gguf_info, "by_k": {}}
        try:
            for k in MODELS[mkey]["ks"]:
                # Collect TRAIN trace
                server_reset(srv.base_url, profile=False, expert_stats=True, flush_trace=True, truncate_trace=True)
                train_log = []
                for item in train_items:
                    r = server_chat(
                        srv.base_url,
                        str(item["prompt"]),
                        max_tokens=int(item["max_tokens"]),
                        moe_top_k=k,
                        enable_thinking=bool(item["enable_thinking"]),
                        cache_prompt=False,
                    )
                    train_log.append(
                        {"id": item["id"], "workload": item["workload"], "sha256": item["sha256"], "prompt_n": r["prompt_n"], "predicted_n": r["predicted_n"]}
                    )
                server_reset(srv.base_url, profile=False, expert_stats=False, flush_trace=True)
                train_stats = server_expert_stats(srv.base_url)
                train_bin = traces_dir / f"{mkey}_K{k}_train.bin"
                shutil.copy2(active_trace, train_bin)
                _save_json(traces_dir / f"{mkey}_K{k}_train.meta.json", {"prompt_hashes": train_hashes, "runs": train_log})

                # Collect EVAL trace (strictly disjoint prompts)
                server_reset(srv.base_url, profile=False, expert_stats=True, flush_trace=True, truncate_trace=True)
                eval_log = []
                for item in eval_items:
                    r = server_chat(
                        srv.base_url,
                        str(item["prompt"]),
                        max_tokens=int(item["max_tokens"]),
                        moe_top_k=k,
                        enable_thinking=bool(item["enable_thinking"]),
                        cache_prompt=False,
                    )
                    eval_log.append(
                        {"id": item["id"], "workload": item["workload"], "sha256": item["sha256"], "prompt_n": r["prompt_n"], "predicted_n": r["predicted_n"]}
                    )
                server_reset(srv.base_url, profile=False, expert_stats=False, flush_trace=True)
                eval_stats = server_expert_stats(srv.base_url)
                eval_bin = traces_dir / f"{mkey}_K{k}_eval.bin"
                shutil.copy2(active_trace, eval_bin)
                _save_json(traces_dir / f"{mkey}_K{k}_eval.meta.json", {"prompt_hashes": eval_hashes, "runs": eval_log})

                # Run offline split Train->Eval trace-replay analysis
                thdr, trecs = replay_mod.read_trace(train_bin)
                ehdr, erecs = replay_mod.read_trace(eval_bin)
                base_prof = (
                    ((s1_data.get("models") or {}).get(mkey) or {})
                    .get("by_k", {})
                    .get(f"K{k}", {})
                    .get("profile_median", {})
                )
                # Use live measured GPU MoE compute scratch overhead if available (default 240 MiB)
                compute_ovh = 240.0
                if mkey == "gemma4" and "measured_gpu_moe_layer_plus_compute_buf_delta_mib" in s2_data:
                    # Delta on ncmoe 29 includes 1 layer's weights (~408 MiB) + compute buf, so keep 240 MiB
                    # conservative compute buffer model documented in Suite 1/2
                    compute_ovh = 240.0

                replay_res = replay_mod.simulate_replay_suite(
                    thdr,
                    trecs,
                    ehdr,
                    erecs,
                    expert_mib=gguf_info["expert_mib"],
                    baseline_profile=base_prof,
                    budgets_mib=(256, 512, 768, 1536, 4096),
                    gpu_compute_buf_overhead_mib=compute_ovh,
                )
                m_out["by_k"][f"K{k}"] = {
                    "train_health": {
                        "decode_steps": train_stats.get("decode_steps"),
                        "prefill_steps": train_stats.get("prefill_steps"),
                        "oob_layer_events": train_stats.get("oob_layer_events"),
                        "oob_expert_events": train_stats.get("oob_expert_events"),
                        "truncated_k_events": train_stats.get("truncated_k_events"),
                        "trace_dropped_records": train_stats.get("trace_dropped_records"),
                        "trace_ring_overflows": train_stats.get("trace_ring_overflows"),
                        "gpu_stage_overflows": train_stats.get("gpu_stage_overflows"),
                        "cpu_layers_count": len(train_stats.get("cpu_layers_observed", [])),
                        "gpu_layers_count": len(train_stats.get("gpu_layers_observed", [])),
                    },
                    "eval_health": {
                        "decode_steps": eval_stats.get("decode_steps"),
                        "prefill_steps": eval_stats.get("prefill_steps"),
                        "oob_layer_events": eval_stats.get("oob_layer_events"),
                        "oob_expert_events": eval_stats.get("oob_expert_events"),
                        "truncated_k_events": eval_stats.get("truncated_k_events"),
                        "trace_dropped_records": eval_stats.get("trace_dropped_records"),
                        "trace_ring_overflows": eval_stats.get("trace_ring_overflows"),
                        "gpu_stage_overflows": eval_stats.get("gpu_stage_overflows"),
                        "cpu_layers_count": len(eval_stats.get("cpu_layers_observed", [])),
                        "gpu_layers_count": len(eval_stats.get("gpu_layers_observed", [])),
                    },
                    "train_prompts_summary": train_log,
                    "eval_prompts_summary": eval_log,
                    "train_distribution": replay_mod.analyze_distribution(thdr, trecs),
                    "eval_distribution": replay_mod.analyze_distribution(ehdr, erecs),
                    "replay": replay_res,
                }
                result["models"][mkey] = m_out
                _save_json(out_dir / "suite3_expert.json", result)
        finally:
            srv.stop()
            if active_trace.exists():
                active_trace.unlink()
        time.sleep(2.0)

    _save_json(out_dir / "suite3_expert.json", result)
    return result


# ---------------------------------------------------------------------------
# Suite 4: P3 Crossover & Tail-Batch Matrix (K=2, 4, 8 + Batch Edges)
# ---------------------------------------------------------------------------


def run_suite4_p3(models: Sequence[str], out_dir: Path) -> Dict[str, Any]:
    logs_dir = out_dir / "logs"
    result: Dict[str, Any] = {
        "suite": "suite4_p3",
        "timestamp": dt.datetime.now().isoformat(),
        **git_info(),
        "models": {},
    }

    lengths_by_k = {
        8: [64, 128, 256, 384, 500, 512, 524, 768, 1024, 2036, 2048, 2060, 2304, 4084, 4096, 4108, 4640, 5200],
        4: [128, 256, 500, 512, 524, 1024, 2048, 2304, 4096, 4640],
        2: [64, 128, 256, 384, 500, 512, 524, 768, 1024, 2036, 2048, 2060, 2304, 4084, 4096, 4108, 4640, 5200],
    }

    for mkey in models:
        m_out: Dict[str, Any] = {"p3_on": {}, "p3_off": {}, "matrix": {}}
        prompts_cache: Dict[int, tuple[str, int]] = {}

        # Launch P3=ON (ARGUS_P3_MIN_TOKENS=32 + ARGUS_P3_LOG=1 so every prompt >=64 measures P3
        # without engaging P3 on n_tokens=1 decode steps or tiny 4-token checkpoint tails)
        srv_on = launch_server(
            mkey,
            ctx=32768,
            env_overrides={
                "ARGUS_PREFILL": "layers",
                "ARGUS_P3_MIN_TOKENS": "32",
                "ARGUS_P3_LOG": "1",
                "ARGUS_DECODE_PROFILE": "0",
            },
            log_path=logs_dir / f"s4_p3on_{mkey}.log",
        )
        try:
            all_lens = sorted({L for ls in lengths_by_k.values() for L in ls})
            base_seed = build_prompt_of_length(5500, seed_tag=f"p3_{mkey}")
            for L in all_lens:
                prompts_cache[L] = calibrate_exact_token_prompt(srv_on.base_url, base_seed, L)

            # Warmup once
            server_completion(srv_on.base_url, prompts_cache[256][0], n_predict=4, moe_top_k=8, cache_prompt=False)
            for k, lens in lengths_by_k.items():
                m_out["p3_on"][f"K{k}"] = {}
                for L in lens:
                    p3_before = len(parse_p3_log_entries(srv_on.read_log()))
                    r = server_completion(
                        srv_on.base_url, prompts_cache[L][0], n_predict=16, moe_top_k=k, cache_prompt=False
                    )
                    p3_after_list = parse_p3_log_entries(srv_on.read_log())
                    new_p3 = p3_after_list[p3_before:]
                    m_out["p3_on"][f"K{k}"][str(L)] = {
                        "target_tokens": L,
                        "prompt_n": r["prompt_n"],
                        "prompt_ms": r["prompt_ms"],
                        "prompt_tok_s": r["prompt_tok_s"],
                        "predicted_tok_s": r["predicted_tok_s"],
                        "p3_invocations": len(new_p3),
                        "p3_entries": new_p3,
                        "output_prefix": r["content"][:120],
                    }
        finally:
            srv_on.stop()
        time.sleep(2.0)

        # Launch P3=OFF (CPU_REPACK batches baseline)
        srv_off = launch_server(
            mkey,
            ctx=32768,
            env_overrides={
                "ARGUS_PREFILL": "batches",
                "ARGUS_DECODE_PROFILE": "0",
            },
            log_path=logs_dir / f"s4_p3off_{mkey}.log",
        )
        try:
            server_completion(srv_off.base_url, prompts_cache[256][0], n_predict=4, moe_top_k=8, cache_prompt=False)
            for k, lens in lengths_by_k.items():
                m_out["p3_off"][f"K{k}"] = {}
                m_out["matrix"][f"K{k}"] = []
                for L in lens:
                    r = server_completion(
                        srv_off.base_url, prompts_cache[L][0], n_predict=16, moe_top_k=k, cache_prompt=False
                    )
                    off_rec = {
                        "target_tokens": L,
                        "prompt_n": r["prompt_n"],
                        "prompt_ms": r["prompt_ms"],
                        "prompt_tok_s": r["prompt_tok_s"],
                        "predicted_tok_s": r["predicted_tok_s"],
                        "output_prefix": r["content"][:120],
                    }
                    m_out["p3_off"][f"K{k}"][str(L)] = off_rec
                    on_rec = m_out["p3_on"][f"K{k}"][str(L)]
                    speedup = (
                        round(off_rec["prompt_ms"] / on_rec["prompt_ms"], 3)
                        if on_rec["prompt_ms"] > 0
                        else None
                    )
                    m_out["matrix"][f"K{k}"].append(
                        {
                            "target_tokens": L,
                            "prompt_n": on_rec["prompt_n"],
                            "p3_on_ms": on_rec["prompt_ms"],
                            "p3_off_ms": off_rec["prompt_ms"],
                            "p3_speedup_x": speedup,
                            "p3_faster": bool(speedup and speedup > 1.0),
                            "p3_invocations": on_rec["p3_invocations"],
                            "tail_double_transfer": on_rec["p3_invocations"] >= 2,
                            "greedy_parity": on_rec["output_prefix"] == off_rec["output_prefix"],
                        }
                    )
        finally:
            srv_off.stop()
        time.sleep(2.0)

        result["models"][mkey] = m_out
        _save_json(out_dir / "suite4_p3.json", result)

    _save_json(out_dir / "suite4_p3.json", result)
    return result


def run_suite4_p3_coalesce(models: Sequence[str], out_dir: Path) -> Dict[str, Any]:
    """Verify 1-pass P3 with ARGUS_P3_COALESCE=1 and merge into suite4_p3.json."""
    p3_path = out_dir / "suite4_p3.json"
    data = json.loads(p3_path.read_text()) if p3_path.exists() else {"suite": "suite4_p3", "models": {}}
    logs_dir = out_dir / "logs"

    coalesce_lens_by_k = {
        8: [256, 512, 768, 1024, 2048, 2304, 4096, 4640, 5200],
        4: [256, 512, 1024, 2048, 2304, 4096, 4640],
        2: [256, 512, 768, 1024, 2048, 2304, 4096, 4640, 5200],
    }
    nl_prompt = (
        "Answer concisely in plain English: what are the three primary bottlenecks "
        "when running a 30B sparse Mixture-of-Experts language model on a 4 GB GPU "
        "over PCIe Gen3 x4 with DDR4 host memory?"
    )

    for mkey in models:
        m_out = data.setdefault("models", {}).setdefault(mkey, {})
        m_out["p3_on_coalesce"] = {}
        m_out["matrix_coalesce"] = {}
        prompts_cache: Dict[int, tuple[str, int]] = {}

        srv_on = launch_server(
            mkey,
            ctx=32768,
            env_overrides={
                "ARGUS_PREFILL": "layers",
                "ARGUS_P3_COALESCE": "1",
                "ARGUS_P3_MIN_TOKENS": "32",
                "ARGUS_P3_LOG": "1",
                "ARGUS_DECODE_PROFILE": "0",
            },
            log_path=logs_dir / f"s4_p3on_coalesce_{mkey}.log",
        )
        try:
            all_lens = sorted({L for ls in coalesce_lens_by_k.values() for L in ls})
            base_seed = build_prompt_of_length(5500, seed_tag=f"p3_{mkey}")
            for L in all_lens:
                prompts_cache[L] = calibrate_exact_token_prompt(srv_on.base_url, base_seed, L)

            server_completion(srv_on.base_url, prompts_cache[256][0], n_predict=4, moe_top_k=8, cache_prompt=False)
            nl_on = server_completion(srv_on.base_url, nl_prompt, n_predict=32, moe_top_k=8, cache_prompt=False)
            for k, lens in coalesce_lens_by_k.items():
                m_out["p3_on_coalesce"][f"K{k}"] = {}
                m_out["matrix_coalesce"][f"K{k}"] = []
                for L in lens:
                    p3_before = len(parse_p3_log_entries(srv_on.read_log()))
                    r = server_completion(
                        srv_on.base_url, prompts_cache[L][0], n_predict=16, moe_top_k=k, cache_prompt=False
                    )
                    p3_after_list = parse_p3_log_entries(srv_on.read_log())
                    new_p3 = p3_after_list[p3_before:]
                    rec = {
                        "target_tokens": L,
                        "prompt_n": r["prompt_n"],
                        "prompt_ms": r["prompt_ms"],
                        "prompt_tok_s": r["prompt_tok_s"],
                        "predicted_tok_s": r["predicted_tok_s"],
                        "p3_invocations": len(new_p3),
                        "p3_entries": new_p3,
                        "output_prefix": r["content"][:120],
                    }
                    m_out["p3_on_coalesce"][f"K{k}"][str(L)] = rec
                    off_rec = (m_out.get("p3_off") or {}).get(f"K{k}", {}).get(str(L))
                    uncoal_rec = (m_out.get("p3_on") or {}).get(f"K{k}", {}).get(str(L))
                    off_ms = off_rec["prompt_ms"] if off_rec else None
                    uncoal_ms = uncoal_rec["prompt_ms"] if uncoal_rec else None
                    spd = round(off_ms / r["prompt_ms"], 3) if (off_ms and r["prompt_ms"] > 0) else None
                    saved_ms = round(uncoal_ms - r["prompt_ms"], 2) if uncoal_ms else None
                    m_out["matrix_coalesce"][f"K{k}"].append(
                        {
                            "target_tokens": L,
                            "prompt_n": r["prompt_n"],
                            "p3_coalesce_ms": r["prompt_ms"],
                            "p3_uncoalesced_ms": uncoal_ms,
                            "coalesce_saved_ms": saved_ms,
                            "p3_off_ms": off_ms,
                            "p3_coalesce_speedup_vs_off_x": spd,
                            "p3_faster_than_off": bool(spd and spd > 1.0),
                            "p3_invocations": len(new_p3),
                        }
                    )
        finally:
            srv_on.stop()
        time.sleep(2.0)

        # Natural-language P3=OFF parity reference (single prompt, ~2s)
        srv_off = launch_server(
            mkey,
            ctx=32768,
            env_overrides={"ARGUS_PREFILL": "batches", "ARGUS_DECODE_PROFILE": "0"},
            log_path=logs_dir / f"s4_nl_p3off_{mkey}.log",
        )
        try:
            nl_off = server_completion(srv_off.base_url, nl_prompt, n_predict=32, moe_top_k=8, cache_prompt=False)
        finally:
            srv_off.stop()
        m_out["natural_language_parity"] = {
            "prompt": nl_prompt,
            "p3_on_output": nl_on["content"],
            "p3_off_output": nl_off["content"],
            "exact_match": nl_on["content"] == nl_off["content"],
        }
        time.sleep(2.0)
        _save_json(p3_path, data)

    _save_json(p3_path, data)
    return data


# ---------------------------------------------------------------------------
# Suite 5: Long Context (32K / 64K / 128K), KV Mirror & PSI Desktop Coexistence
# ---------------------------------------------------------------------------


def run_suite5_kv_psi(models: Sequence[str], out_dir: Path) -> Dict[str, Any]:
    logs_dir = out_dir / "logs"
    result: Dict[str, Any] = {
        "suite": "suite5_kv_psi",
        "timestamp": dt.datetime.now().isoformat(),
        **git_info(),
        "safety_gates": {
            "min_mem_available_mib": 2048.0,
            "max_swap_delta_mib": 64.0,
            "max_iowait_pct": 15.0,
            "min_vram_free_mib": 256.0,
        },
        "models": {},
    }

    ctx_fill_plan = [
        (32768, [16384]),
        (65536, [32768, 56000]),
        (131072, [65536, 96000]),
    ]

    for mkey in models:
        gguf_info = read_gguf_expert_and_ctx_info(MODELS[mkey]["path"])
        m_out: Dict[str, Any] = {"gguf": gguf_info, "contexts": {}}
        for ctx, fills in ctx_fill_plan:
            ckey = f"ctx_{ctx}"
            if gguf_info["n_ctx_train"] > 0 and ctx > gguf_info["n_ctx_train"]:
                m_out["contexts"][ckey] = {
                    "status": "SKIPPED_EXCEEDS_MODEL_CTX",
                    "n_ctx_train": gguf_info["n_ctx_train"],
                }
                continue

            mem_pre = sample_meminfo()
            gpu_pre = sample_gpu()
            if mem_pre.get("MemAvailable", 0.0) < 2048.0 + 2048.0:
                # Require enough pre-launch headroom before allocating large KV/model
                m_out["contexts"][ckey] = {
                    "status": "SKIPPED_RESOURCE_LIMIT",
                    "reason": f"Pre-launch MemAvailable={mem_pre.get('MemAvailable')} MiB too low for ctx={ctx}",
                    "mem_pre": mem_pre,
                }
                continue
            if gpu_pre.get("vram_free_mib", 0.0) < 256.0:
                m_out["contexts"][ckey] = {
                    "status": "SKIPPED_RESOURCE_LIMIT",
                    "reason": f"Pre-launch vram_free={gpu_pre.get('vram_free_mib')} MiB < 256 MiB",
                    "gpu_pre": gpu_pre,
                }
                continue

            try:
                srv = launch_server(
                    mkey,
                    ctx=ctx,
                    env_overrides={"ARGUS_DECODE_PROFILE": "1", "ARGUS_P3_LOG": "1", "ARGUS_P3_COALESCE": "1"},
                    log_path=logs_dir / f"s5_{mkey}_{ckey}.log",
                    wait_s=240,
                )
            except Exception as exc:
                m_out["contexts"][ckey] = {
                    "status": "SKIPPED_RESOURCE_LIMIT",
                    "reason": f"Server failed to allocate/start at ctx={ctx}: {str(exc)[-400:]}",
                    "mem_pre": mem_pre,
                    "gpu_pre": gpu_pre,
                }
                continue

            ctx_rec: Dict[str, Any] = {
                "status": "OK",
                "idle_gpu": sample_gpu(),
                "idle_mem": sample_meminfo(),
                "idle_proc": sample_proc_stats(srv.proc.pid),
                "idle_argus": (server_props(srv.base_url).get("argus") or {}),
                "fills": {},
            }
            try:
                seed_big = build_prompt_of_length(max(fills) + 2048, seed_tag=f"kv_{mkey}_{ctx}")
                for fill_toks in fills:
                    mem_chk = sample_meminfo()
                    if mem_chk.get("MemAvailable", 0.0) < 2048.0:
                        ctx_rec["fills"][f"fill_{fill_toks}"] = {
                            "status": "SKIPPED_RESOURCE_LIMIT",
                            "reason": f"MemAvailable={mem_chk.get('MemAvailable')} MiB < 2048 MiB before fill={fill_toks}",
                        }
                        break

                    prompt_txt, actual_n = calibrate_exact_token_prompt(srv.base_url, seed_big, fill_toks)
                    proc_before = sample_proc_stats(srv.proc.pid)
                    server_reset(srv.base_url, profile=True)
                    mon = BackgroundMonitor(pid=srv.proc.pid, interval_s=0.25, jitter_probe=True)
                    mon.start()
                    t0 = time.monotonic()
                    try:
                        r = server_completion(
                            srv.base_url,
                            prompt_txt,
                            n_predict=32,
                            moe_top_k=8,
                            cache_prompt=False,
                            timeout_s=600.0,
                        )
                        wall_s = round(time.monotonic() - t0, 2)
                        tel = mon.stop()
                        proc_after = sample_proc_stats(srv.proc.pid)
                        argus_after = (server_props(srv.base_url).get("argus") or {})
                        majflt_delta = max(
                            0, int(proc_after.get("majflt", 0)) - int(proc_before.get("majflt", 0))
                        )
                        fill_status = "OK"
                        if tel.get("resource_tripped"):
                            fill_status = "ABORTED_RESOURCE_LIMIT"
                        elif tel.get("iowait_pct", 0.0) > 15.0:
                            fill_status = "WARNING_HIGH_IOWAIT"
                        ctx_rec["fills"][f"fill_{fill_toks}"] = {
                            "status": fill_status,
                            "target_tokens": fill_toks,
                            "actual_prompt_n": r["prompt_n"] or actual_n,
                            "wall_s": wall_s,
                            "prompt_ms": r["prompt_ms"],
                            "prompt_tok_s": r["prompt_tok_s"],
                            "predicted_n": r["predicted_n"],
                            "decode_tok_s": r["predicted_tok_s"],
                            "majflt_delta": majflt_delta,
                            "argus_telemetry": argus_after,
                            "telemetry": tel,
                        }
                        if fill_status == "ABORTED_RESOURCE_LIMIT":
                            ctx_rec["status"] = "PARTIAL_RESOURCE_LIMIT"
                            break
                    except Exception as exc:
                        tel = mon.stop()
                        ctx_rec["fills"][f"fill_{fill_toks}"] = {
                            "status": "SKIPPED_RESOURCE_LIMIT",
                            "reason": str(exc)[-400:],
                            "telemetry": tel,
                        }
                        ctx_rec["status"] = "PARTIAL_RESOURCE_LIMIT"
                        break
            finally:
                srv.stop()
            time.sleep(3.0)

            m_out["contexts"][ckey] = ctx_rec
            result["models"][mkey] = m_out
            _save_json(out_dir / "suite5_kv_psi.json", result)

        result["models"][mkey] = m_out
        _save_json(out_dir / "suite5_kv_psi.json", result)

    _save_json(out_dir / "suite5_kv_psi.json", result)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="ARGUS Phase 4 Bottleneck & Expert Audit Harness")
    ap.add_argument(
        "--suite",
        choices=["roofline", "perf1", "expert", "p3", "p3_coalesce", "kv_psi", "all"],
        required=True,
    )
    ap.add_argument("--models", choices=["gemma4", "qwen36", "both"], default="both")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/measurements/v22x-phase4-audit"))
    args = ap.parse_args()

    models = ["gemma4", "qwen36"] if args.models == "both" else [args.models]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    suites = (
        ["roofline", "perf1", "expert", "p3", "kv_psi"]
        if args.suite == "all"
        else [args.suite]
    )
    for s in suites:
        print(f"=== [PHASE 4] Running suite: {s} (models={models}) ===", flush=True)
        t0 = time.monotonic()
        if s == "roofline":
            run_suite1_roofline(models, args.out_dir)
        elif s == "perf1":
            run_suite2_perf1(args.out_dir)
        elif s == "expert":
            run_suite3_expert(models, args.out_dir)
        elif s == "p3":
            run_suite4_p3(models, args.out_dir)
        elif s == "p3_coalesce":
            run_suite4_p3_coalesce(models, args.out_dir)
        elif s == "kv_psi":
            run_suite5_kv_psi(models, args.out_dir)
        print(f"=== [PHASE 4] Finished suite: {s} in {time.monotonic() - t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

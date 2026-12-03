#!/usr/bin/env python3
"""ARGUS Phase 4 — Split Train/Eval MoE Expert Trace Analyzer & Cache Replay Simulator.

Reads binary ARGETRC v1 trace files produced by libargus (`ARGUS_EXPERT_TRACE`), enforces
strict SHA-256 prompt-hash disjointness between Train and Eval sets, analyzes per-layer
expert routing distributions & cross-layer transitions, and simulates realistic Split-Free
Hot-Pin / Dynamic Expert Residency caches across VRAM budgets (256..4096 MiB).

All unmeasured GPU expert compute & split penalties are explicitly tagged `[TAHMİN]` and
evaluated across a 3-point sensitivity range (optimistic / conservative / pessimistic).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HEADER_FMT = "<8sIIIIIIIIQ64s16s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
REC_FMT = "<IHBBHBB32i"
REC_SIZE = struct.calcsize(REC_FMT)
assert HEADER_SIZE == 128, f"unexpected header size {HEADER_SIZE}"
assert REC_SIZE == 140, f"unexpected record size {REC_SIZE}"

MAGIC = b"ARGETRC\x00"
ENDIAN_MAGIC = 0x01020304

PHASE_UNKNOWN = 0
PHASE_PREFILL = 1
PHASE_DECODE = 2
PHASE_MIXED = 3


@dataclass
class TraceHeader:
    version: int
    n_layers: int
    n_experts: int
    max_k: int
    flags: int
    created_unix_s: int
    model_fingerprint: str


@dataclass
class TraceRecord:
    step: int
    layer: int
    k: int
    phase: int
    n_tokens_batch: int
    backend_kind: int  # 0=cpu, 1=gpu
    flags: int
    ids: Tuple[int, ...]


def read_trace(path: Path) -> Tuple[TraceHeader, List[TraceRecord]]:
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"{path}: truncated trace ({len(raw)} < {HEADER_SIZE} bytes)")
    magic, ver, endian, hbytes, rbytes, n_layers, n_experts, max_k, flags, ts, fp_raw, _ = (
        struct.unpack_from(HEADER_FMT, raw, 0)
    )
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    if ver != 1:
        raise ValueError(f"{path}: unsupported version {ver}")
    if endian != ENDIAN_MAGIC:
        raise ValueError(f"{path}: endian mismatch {endian:#x}")
    if hbytes != HEADER_SIZE or rbytes != REC_SIZE:
        raise ValueError(f"{path}: layout mismatch hdr={hbytes} rec={rbytes}")
    fp = fp_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    hdr = TraceHeader(
        version=ver,
        n_layers=n_layers,
        n_experts=n_experts,
        max_k=max_k,
        flags=flags,
        created_unix_s=ts,
        model_fingerprint=fp,
    )
    payload_len = len(raw) - HEADER_SIZE
    n_recs = payload_len // REC_SIZE
    recs: List[TraceRecord] = []
    off = HEADER_SIZE
    for _ in range(n_recs):
        fields = struct.unpack_from(REC_FMT, raw, off)
        off += REC_SIZE
        step, layer, k, phase, n_tok_b, backend_kind, rflags = fields[:7]
        ids = tuple(int(x) for x in fields[7 : 7 + k])
        recs.append(
            TraceRecord(
                step=step,
                layer=layer,
                k=k,
                phase=phase,
                n_tokens_batch=n_tok_b,
                backend_kind=backend_kind,
                flags=rflags,
                ids=ids,
            )
        )
    return hdr, recs


def verify_disjoint_prompt_hashes(
    train_hashes: Sequence[str], eval_hashes: Sequence[str]
) -> Dict[str, Any]:
    tset = set(train_hashes)
    eset = set(eval_hashes)
    overlap = sorted(tset & eset)
    if overlap:
        raise ValueError(
            f"Train/Eval prompt leakage detected: {len(overlap)} overlapping SHA-256 hashes ({overlap[:3]})"
        )
    return {
        "train_unique_prompts": len(tset),
        "eval_unique_prompts": len(eset),
        "overlap_count": 0,
        "verified_disjoint": True,
    }


def _gini(counts: Sequence[int]) -> float:
    n = len(counts)
    total = sum(counts)
    if n == 0 or total == 0:
        return 0.0
    s = sorted(counts)
    num = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(s))
    return num / (n * total)


def analyze_distribution(hdr: TraceHeader, recs: Sequence[TraceRecord]) -> Dict[str, Any]:
    decode_recs = [r for r in recs if r.phase == PHASE_DECODE]
    prefill_recs = [r for r in recs if r.phase == PHASE_PREFILL]
    mixed_recs = [r for r in recs if r.phase == PHASE_MIXED]
    cpu_layers = sorted({r.layer for r in decode_recs if r.backend_kind == 0})
    gpu_layers = sorted({r.layer for r in decode_recs if r.backend_kind == 1})

    n_layers = hdr.n_layers or (max((r.layer for r in decode_recs), default=-1) + 1)
    n_experts = hdr.n_experts
    layer_counts: List[List[int]] = [[0] * n_experts for _ in range(n_layers)]
    layer_tokens = [0] * n_layers
    ks_seen = set()

    # Group by step for cross-layer transition predictability (Perf-8)
    by_step: Dict[int, Dict[int, Tuple[int, ...]]] = collections.defaultdict(dict)
    for r in decode_recs:
        if 0 <= r.layer < n_layers:
            layer_tokens[r.layer] += 1
            ks_seen.add(r.k)
            by_step[r.step][r.layer] = r.ids
            for eid in r.ids:
                if 0 <= eid < n_experts:
                    layer_counts[r.layer][eid] += 1

    per_layer = []
    entropies = []
    ginis = []
    top8_covs = []
    top16_covs = []
    top32_covs = []
    top25pct_covs = []
    top50pct_covs = []

    top25_n = max(1, n_experts // 4)
    top50_n = max(1, n_experts // 2)
    h_max = math.log2(n_experts) if n_experts > 1 else 1.0

    for l in range(n_layers):
        cnts = layer_counts[l]
        tot = sum(cnts)
        if tot == 0:
            continue
        sorted_c = sorted(cnts, reverse=True)
        unique_e = sum(1 for c in cnts if c > 0)
        h = -sum((c / tot) * math.log2(c / tot) for c in cnts if c > 0)
        h_norm = h / h_max
        g = _gini(cnts)
        c8 = sum(sorted_c[:8]) / tot
        c16 = sum(sorted_c[:16]) / tot
        c32 = sum(sorted_c[:32]) / tot
        c25p = sum(sorted_c[:top25_n]) / tot
        c50p = sum(sorted_c[:top50_n]) / tot
        entropies.append(h_norm)
        ginis.append(g)
        top8_covs.append(c8)
        top16_covs.append(c16)
        top32_covs.append(c32)
        top25pct_covs.append(c25p)
        top50pct_covs.append(c50p)
        per_layer.append(
            {
                "layer": l,
                "tokens": layer_tokens[l],
                "unique_experts": unique_e,
                "active_frac": round(unique_e / max(1, n_experts), 4),
                "norm_entropy": round(h_norm, 4),
                "gini": round(g, 4),
                "top8_cov": round(c8, 4),
                "top16_cov": round(c16, 4),
                "top32_cov": round(c32, 4),
                "top25pct_cov": round(c25p, 4),
                "top50pct_cov": round(c50p, 4),
            }
        )

    def _mean(xs: Sequence[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return {
        "model_fingerprint": hdr.model_fingerprint,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "ks_seen": sorted(ks_seen),
        "total_records": len(recs),
        "decode_records": len(decode_recs),
        "prefill_records": len(prefill_recs),
        "mixed_records": len(mixed_recs),
        "decode_steps": len(by_step),
        "cpu_layers_observed": cpu_layers,
        "gpu_layers_observed": gpu_layers,
        "summary": {
            "mean_norm_entropy": _mean(entropies),
            "min_norm_entropy": round(min(entropies), 4) if entropies else 0.0,
            "max_norm_entropy": round(max(entropies), 4) if entropies else 0.0,
            "mean_gini": _mean(ginis),
            "mean_top8_cov": _mean(top8_covs),
            "mean_top16_cov": _mean(top16_covs),
            "mean_top32_cov": _mean(top32_covs),
            "mean_top25pct_cov": _mean(top25pct_covs),
            "mean_top50pct_cov": _mean(top50pct_covs),
        },
        "per_layer": per_layer,
    }


def evaluate_prefetch_markov(
    train_recs: Sequence[TraceRecord],
    eval_recs: Sequence[TraceRecord],
    n_layers: int,
    prefetch_k: int,
) -> Dict[str, Any]:
    """Evaluate 1st-order cross-layer transition predictor P(e_{l+1} | e_l) trained on
    train_recs and tested strictly on eval_recs (for Perf-8 Go/No-Go)."""
    # Build transition counts on train: trans[l][e_src][e_dst]
    train_by_step: Dict[int, Dict[int, Tuple[int, ...]]] = collections.defaultdict(dict)
    for r in train_recs:
        if r.phase == PHASE_DECODE and 0 <= r.layer < n_layers:
            train_by_step[r.step][r.layer] = r.ids

    trans: List[Dict[int, collections.Counter]] = [
        collections.defaultdict(collections.Counter) for _ in range(n_layers - 1)
    ]
    layer_marginal: List[collections.Counter] = [collections.Counter() for _ in range(n_layers)]
    for step_map in train_by_step.values():
        for l, ids in step_map.items():
            layer_marginal[l].update(ids)
            if l + 1 in step_map:
                nxt = step_map[l + 1]
                for e0 in ids:
                    trans[l][e0].update(nxt)

    # Evaluate on eval_recs
    eval_by_step: Dict[int, Dict[int, Tuple[int, ...]]] = collections.defaultdict(dict)
    for r in eval_recs:
        if r.phase == PHASE_DECODE and 0 <= r.layer < n_layers:
            eval_by_step[r.step][r.layer] = r.ids

    markov_hits = 0
    marginal_hits = 0
    total_targets = 0
    for step_map in eval_by_step.values():
        for l in range(n_layers - 1):
            if l not in step_map or (l + 1) not in step_map:
                continue
            cur_ids = step_map[l]
            nxt_ids = set(step_map[l + 1])
            scores: collections.Counter = collections.Counter()
            for e0 in cur_ids:
                scores.update(trans[l].get(e0, ()))
            if len(scores) < prefetch_k:
                for eid, cnt in layer_marginal[l + 1].most_common(prefetch_k * 2):
                    if eid not in scores:
                        scores[eid] = cnt * 1e-6
            pred_markov = {eid for eid, _ in scores.most_common(prefetch_k)}
            pred_marg = {eid for eid, _ in layer_marginal[l + 1].most_common(prefetch_k)}
            markov_hits += len(pred_markov & nxt_ids)
            marginal_hits += len(pred_marg & nxt_ids)
            total_targets += len(nxt_ids)

    return {
        "prefetch_budget_k": prefetch_k,
        "eval_targets": total_targets,
        "markov_hit_rate": round(markov_hits / max(1, total_targets), 4),
        "static_marginal_hit_rate": round(marginal_hits / max(1, total_targets), 4),
        "markov_lift_over_static": round(
            (markov_hits - marginal_hits) / max(1, total_targets), 4
        ),
    }


def _train_counts(
    recs: Sequence[TraceRecord], n_layers: int, n_experts: int
) -> List[List[int]]:
    cnt = [[0] * n_experts for _ in range(n_layers)]
    for r in recs:
        if r.phase == PHASE_DECODE and 0 <= r.layer < n_layers:
            for e in r.ids:
                if 0 <= e < n_experts:
                    cnt[r.layer][e] += 1
    return cnt


def _eval_static_set(
    eval_decode: Sequence[TraceRecord],
    pinned: set[Tuple[int, int]],
) -> Dict[str, Any]:
    total_exp = 0
    hits = 0
    total_layer_steps = 0
    all_k_hits = 0
    partial_layer_steps = 0
    zero_hit_layer_steps = 0
    for r in eval_decode:
        total_layer_steps += 1
        lh = 0
        for e in r.ids:
            if (r.layer, e) in pinned:
                lh += 1
        hits += lh
        total_exp += r.k
        if lh == r.k:
            all_k_hits += 1
        elif lh == 0:
            zero_hit_layer_steps += 1
        else:
            partial_layer_steps += 1
    return {
        "hit_rate": hits / max(1, total_exp),
        "all_k_hit_rate": all_k_hits / max(1, total_layer_steps),
        "partial_hit_layer_rate": partial_layer_steps / max(1, total_layer_steps),
        "zero_hit_layer_rate": zero_hit_layer_steps / max(1, total_layer_steps),
        "promotions_per_tok": 0.0,
    }


def _eval_dynamic_lru(
    eval_decode: Sequence[TraceRecord],
    initial_order: Sequence[Tuple[int, int]],
    capacity: int,
    n_layers: int,
) -> Dict[str, Any]:
    if capacity <= 0:
        return {
            "hit_rate": 0.0,
            "all_k_hit_rate": 0.0,
            "partial_hit_layer_rate": 0.0,
            "zero_hit_layer_rate": 1.0,
            "promotions_per_tok": 0.0,
        }
    # OrderedDict: oldest at front, MRU at back
    cache: collections.OrderedDict[Tuple[int, int], None] = collections.OrderedDict()
    for key in reversed(initial_order[:capacity]):
        cache[key] = None

    total_exp = 0
    hits = 0
    total_layer_steps = 0
    all_k_hits = 0
    partial_layer_steps = 0
    zero_hit_layer_steps = 0
    promotions = 0

    for r in eval_decode:
        total_layer_steps += 1
        lh = 0
        misses: List[Tuple[int, int]] = []
        for e in r.ids:
            key = (r.layer, e)
            if key in cache:
                lh += 1
                cache.move_to_end(key)
            else:
                misses.append(key)
        # Off-critical-path async promotion after CPU handles misses
        for key in misses:
            if len(cache) >= capacity:
                cache.popitem(last=False)
            cache[key] = None
            promotions += 1
        hits += lh
        total_exp += r.k
        if lh == r.k:
            all_k_hits += 1
        elif lh == 0:
            zero_hit_layer_steps += 1
        else:
            partial_layer_steps += 1

    n_toks = max(1.0, total_layer_steps / max(1, n_layers))
    return {
        "hit_rate": hits / max(1, total_exp),
        "all_k_hit_rate": all_k_hits / max(1, total_layer_steps),
        "partial_hit_layer_rate": partial_layer_steps / max(1, total_layer_steps),
        "zero_hit_layer_rate": zero_hit_layer_steps / max(1, total_layer_steps),
        "promotions_per_tok": promotions / n_toks,
    }


def _eval_dynamic_lfu_hysteresis(
    eval_decode: Sequence[TraceRecord],
    train_cnt: List[List[int]],
    initial_order: Sequence[Tuple[int, int]],
    capacity: int,
    n_layers: int,
    promote_margin: float = 1.25,
    decay: float = 0.995,
) -> Dict[str, Any]:
    """Decayed-LFU with eviction hysteresis: only promotes a missed expert off-critical-path
    when its decayed score exceeds the coldest resident expert by `promote_margin`, limiting
    PCIe thrashing."""
    if capacity <= 0:
        return {
            "hit_rate": 0.0,
            "all_k_hit_rate": 0.0,
            "partial_hit_layer_rate": 0.0,
            "zero_hit_layer_rate": 1.0,
            "promotions_per_tok": 0.0,
        }
    scores: Dict[Tuple[int, int], float] = {}
    for l, row in enumerate(train_cnt):
        for e, c in enumerate(row):
            if c > 0:
                scores[(l, e)] = float(c) * 0.25  # warm prior damped so eval adapts
    resident = set(initial_order[:capacity])

    total_exp = 0
    hits = 0
    total_layer_steps = 0
    all_k_hits = 0
    partial_layer_steps = 0
    zero_hit_layer_steps = 0
    promotions = 0
    last_step = -1

    for r in eval_decode:
        if r.step != last_step:
            last_step = r.step
            # Apply periodic decay once per decode token
            if last_step % 8 == 0:
                for k in scores:
                    scores[k] *= decay
        total_layer_steps += 1
        lh = 0
        misses: List[Tuple[int, int]] = []
        for e in r.ids:
            key = (r.layer, e)
            scores[key] = scores.get(key, 0.0) + 1.0
            if key in resident:
                lh += 1
            else:
                misses.append(key)
        for key in misses:
            if len(resident) < capacity:
                resident.add(key)
                promotions += 1
            else:
                # Find coldest resident
                victim = min(resident, key=lambda x: scores.get(x, 0.0))
                if scores.get(key, 0.0) > scores.get(victim, 0.0) * promote_margin:
                    resident.remove(victim)
                    resident.add(key)
                    promotions += 1
        hits += lh
        total_exp += r.k
        if lh == r.k:
            all_k_hits += 1
        elif lh == 0:
            zero_hit_layer_steps += 1
        else:
            partial_layer_steps += 1

    n_toks = max(1.0, total_layer_steps / max(1, n_layers))
    return {
        "hit_rate": hits / max(1, total_exp),
        "all_k_hit_rate": all_k_hits / max(1, total_layer_steps),
        "partial_hit_layer_rate": partial_layer_steps / max(1, total_layer_steps),
        "zero_hit_layer_rate": zero_hit_layer_steps / max(1, total_layer_steps),
        "promotions_per_tok": promotions / n_toks,
    }


def estimate_latency_sensitivity(
    policy_stats: Dict[str, Any],
    *,
    n_layers: int,
    k: int,
    expert_mib: float,
    baseline_decode_wall_ms: float,
    baseline_cpu_split_ms: float,
    baseline_cpu_mmid_compute_ms: float,
    baseline_cpu_fixed_overhead_ms: float,
    baseline_gpu_pre_hw_ms: float,
    pcie_gb_s: float = 3.14,
) -> Dict[str, Any]:
    """Conservative net latency model with explicit [TAHMİN] sensitivity bands.

    Physics:
    - Each layer runs CPU routed-expert misses overlapped with GPU shared-expert (`gpu_pre_hw`).
    - When `all_k_hit` occurs on a layer, the entire CPU split + D2H/H2D round-trip for that
      layer disappears; when a partial hit occurs, CPU still pays fixed dispatch/barrier
      overhead + `(1 - hit_rate)` of `cpu_mmid_compute_ms` AND an extra hybrid split/reduce
      sync penalty (`0.00 / 0.02 / 0.05 ms/layer`).
    - GPU hits add `[TAHMİN]` GPU expert compute time on GDDR6 (sensitivity over effective BW
      140 / 100 / 65 GB/s + launch overhead 0.015 / 0.030 / 0.060 ms per hit layer).
    - Dynamic promotions pay PCIe Gen3 x4 DMA cost (`3.14 GB/s`, single Copy Engine contention
      multiplier `0.5x / 1.0x / 1.5x`).
    """
    hit_rate = policy_stats["hit_rate"]
    all_k_rate = policy_stats["all_k_hit_rate"]
    partial_rate = policy_stats["partial_hit_layer_rate"]
    promos_per_tok = policy_stats["promotions_per_tok"]

    expert_bytes = expert_mib * 1024.0 * 1024.0
    gpu_pre_per_layer = baseline_gpu_pre_hw_ms / max(1, n_layers)
    cpu_compute_per_layer = baseline_cpu_mmid_compute_ms / max(1, n_layers)
    cpu_fixed_per_layer = baseline_cpu_fixed_overhead_ms / max(1, n_layers)
    base_layer_critical = max(gpu_pre_per_layer, cpu_compute_per_layer + cpu_fixed_per_layer)
    non_moe_wall_ms = max(0.0, baseline_decode_wall_ms - n_layers * base_layer_critical)

    # Effective per-layer hit fraction conditional on partial hit
    # Overall hit_rate = all_k_rate * 1.0 + partial_rate * h_partial
    h_partial = (
        max(0.0, min(1.0, (hit_rate - all_k_rate) / partial_rate))
        if partial_rate > 1e-6
        else 0.0
    )

    scenarios = {
        "optimistic": {
            "gpu_eff_gb_s": 140.0,
            "gpu_launch_ms": 0.015,
            "extra_split_ms": 0.00,
            "pcie_contention": 0.5,
        },
        "conservative": {
            "gpu_eff_gb_s": 100.0,
            "gpu_launch_ms": 0.030,
            "extra_split_ms": 0.02,
            "pcie_contention": 1.0,
        },
        "pessimistic": {
            "gpu_eff_gb_s": 65.0,
            "gpu_launch_ms": 0.060,
            "extra_split_ms": 0.05,
            "pcie_contention": 1.5,
        },
    }

    out: Dict[str, Any] = {
        "epistemic_label": "[TAHMİN — ölçülmemiş GPU expert compute & hybrid split maliyeti duyarlılık aralığı]",
        "baseline_decode_wall_ms": round(baseline_decode_wall_ms, 3),
        "pcie_gb_s_measured": pcie_gb_s,
        "scenarios": {},
    }

    for name, sc in scenarios.items():
        gpu_ms_per_exp = (expert_bytes / (sc["gpu_eff_gb_s"] * 1e9)) * 1000.0
        # 1) All-K hit layers: no CPU split, GPU runs shared + K routed experts
        t_all_k = gpu_pre_per_layer + k * gpu_ms_per_exp + sc["gpu_launch_ms"]
        # 2) Partial hit layers: CPU runs (1 - h_partial)*K + fixed overhead; GPU runs shared + h_partial*K;
        #    overlapped -> max(gpu, cpu) + extra hybrid split/reduce penalty
        t_partial_cpu = cpu_fixed_per_layer + (1.0 - h_partial) * cpu_compute_per_layer
        t_partial_gpu = gpu_pre_per_layer + (h_partial * k) * gpu_ms_per_exp + sc["gpu_launch_ms"]
        t_partial = max(t_partial_cpu, t_partial_gpu) + sc["extra_split_ms"]
        # 3) Zero-hit layers: identical to baseline
        t_zero = base_layer_critical

        zero_rate = max(0.0, 1.0 - all_k_rate - partial_rate)
        new_moe_ms = n_layers * (all_k_rate * t_all_k + partial_rate * t_partial + zero_rate * t_zero)
        promo_dma_ms = (
            promos_per_tok * (expert_bytes / (pcie_gb_s * 1e9)) * 1000.0 * sc["pcie_contention"]
        )
        new_wall_ms = non_moe_wall_ms + new_moe_ms + promo_dma_ms
        delta_ms = baseline_decode_wall_ms - new_wall_ms
        speedup_pct = (delta_ms / max(1e-6, baseline_decode_wall_ms)) * 100.0

        out["scenarios"][name] = {
            "params": sc,
            "est_gpu_ms_per_expert": round(gpu_ms_per_exp, 4),
            "promo_dma_ms_per_tok": round(promo_dma_ms, 3),
            "est_new_wall_ms": round(new_wall_ms, 3),
            "est_delta_ms": round(delta_ms, 3),
            "est_speedup_pct": round(speedup_pct, 2),
            "positive_net_gain": delta_ms > 0.0,
        }

    return out


def simulate_replay_suite(
    train_hdr: TraceHeader,
    train_recs: Sequence[TraceRecord],
    eval_hdr: TraceHeader,
    eval_recs: Sequence[TraceRecord],
    *,
    expert_mib: float,
    baseline_profile: Dict[str, Any],
    budgets_mib: Sequence[int] = (256, 512, 768, 1536, 4096),
    gpu_compute_buf_overhead_mib: float = 240.0,
    allocator_overhead_pct: float = 8.0,
    vram_total_mib: float = 4096.0,
    kv_p3_baseline_free_mib: float = 1500.0,
) -> Dict[str, Any]:
    n_layers = eval_hdr.n_layers or train_hdr.n_layers
    n_experts = eval_hdr.n_experts or train_hdr.n_experts
    eval_decode = [r for r in eval_recs if r.phase == PHASE_DECODE and 0 <= r.layer < n_layers]
    if not eval_decode:
        raise ValueError("Eval trace has zero decode records")
    k_eff = int(round(sum(r.k for r in eval_decode) / len(eval_decode)))

    train_cnt = _train_counts(train_recs, n_layers, n_experts)
    eval_cnt = _train_counts(eval_recs, n_layers, n_experts)

    global_train_order = sorted(
        [(l, e) for l in range(n_layers) for e in range(n_experts)],
        key=lambda x: train_cnt[x[0]][x[1]],
        reverse=True,
    )
    global_eval_oracle_order = sorted(
        [(l, e) for l in range(n_layers) for e in range(n_experts)],
        key=lambda x: eval_cnt[x[0]][x[1]],
        reverse=True,
    )

    wall_ms = float(baseline_profile.get("decode_wall_ms") or 0.0)
    cpu_split_ms = float(baseline_profile.get("cpu_split_ms") or 0.0)
    cpu_mmid_compute_ms = float(baseline_profile.get("cpu_mmid_compute_ms") or cpu_split_ms * 0.85)
    cpu_fixed_ms = max(0.0, cpu_split_ms - cpu_mmid_compute_ms)
    gpu_pre_hw_ms = float(baseline_profile.get("gpu_pre_hw_ms") or 0.0)

    results_by_budget = []
    for gross_mib in budgets_mib:
        alloc_overhead_mib = gross_mib * (allocator_overhead_pct / 100.0)
        net_pool_mib = max(0.0, gross_mib - gpu_compute_buf_overhead_mib - alloc_overhead_mib)
        capacity = int(net_pool_mib // max(1e-6, expert_mib))
        total_experts_all_layers = n_layers * n_experts
        capacity = min(capacity, total_experts_all_layers)

        fits_4gb = gross_mib <= kv_p3_baseline_free_mib
        kv_p3_opportunity_cost = (
            "displaces_kv_mirror_and_p3_arena_on_4gb"
            if gross_mib > 512 and vram_total_mib <= 4096.5
            else ("tight_on_4gb_reduces_kv_mirror_headroom" if gross_mib >= 256 else "minimal")
        )

        # 1) Static global top-N trained strictly on Train
        pinned_global = set(global_train_order[:capacity])
        st_global = _eval_static_set(eval_decode, pinned_global)

        # 2) Static uniform per-layer trained strictly on Train
        per_l_cap = capacity // max(1, n_layers)
        pinned_unif: set[Tuple[int, int]] = set()
        for l in range(n_layers):
            top_l = sorted(range(n_experts), key=lambda e: train_cnt[l][e], reverse=True)[:per_l_cap]
            for e in top_l:
                pinned_unif.add((l, e))
        st_unif = _eval_static_set(eval_decode, pinned_unif)

        # 3) Dynamic LRU (warmed on Train, off-critical-path promotion on Eval)
        st_lru = _eval_dynamic_lru(eval_decode, global_train_order, capacity, n_layers)

        # 4) Dynamic Decayed-LFU with eviction hysteresis
        st_lfu = _eval_dynamic_lfu_hysteresis(
            eval_decode, train_cnt, global_train_order, capacity, n_layers
        )

        # 5) Oracle upper bound (Eval-fitted; strictly for measuring train->eval gap, NEVER Go decision)
        st_oracle = _eval_static_set(eval_decode, set(global_eval_oracle_order[:capacity]))

        policies = {}
        for pname, pstats in (
            ("static_train_global", st_global),
            ("static_train_uniform", st_unif),
            ("dynamic_lru", st_lru),
            ("dynamic_lfu_hysteresis", st_lfu),
            ("oracle_eval_upper_bound", st_oracle),
        ):
            lat = estimate_latency_sensitivity(
                pstats,
                n_layers=n_layers,
                k=k_eff,
                expert_mib=expert_mib,
                baseline_decode_wall_ms=wall_ms,
                baseline_cpu_split_ms=cpu_split_ms,
                baseline_cpu_mmid_compute_ms=cpu_mmid_compute_ms,
                baseline_cpu_fixed_overhead_ms=cpu_fixed_ms,
                baseline_gpu_pre_hw_ms=gpu_pre_hw_ms,
            )
            cons = lat["scenarios"]["conservative"]
            policies[pname] = {
                "hit_rate": round(pstats["hit_rate"], 4),
                "all_k_hit_rate": round(pstats["all_k_hit_rate"], 4),
                "partial_hit_layer_rate": round(pstats["partial_hit_layer_rate"], 4),
                "promotions_per_tok": round(pstats["promotions_per_tok"], 2),
                "latency_model": lat,
                "conservative_speedup_pct": cons["est_speedup_pct"],
                "conservative_go": (
                    pname != "oracle_eval_upper_bound"
                    and capacity > 0
                    and cons["positive_net_gain"]
                    and cons["est_speedup_pct"] >= 15.0
                ),
            }

        results_by_budget.append(
            {
                "gross_budget_mib": gross_mib,
                "gpu_compute_buf_overhead_mib": gpu_compute_buf_overhead_mib,
                "allocator_overhead_mib": round(alloc_overhead_mib, 1),
                "net_expert_pool_mib": round(net_pool_mib, 1),
                "expert_mib": round(expert_mib, 3),
                "cached_experts_capacity": capacity,
                "cached_fraction_of_model": round(capacity / max(1, total_experts_all_layers), 4),
                "fits_on_4gb_rtx3050ti": fits_4gb,
                "vram_opportunity_cost": kv_p3_opportunity_cost,
                "policies": policies,
            }
        )

    prefetch_markov = evaluate_prefetch_markov(train_recs, eval_recs, n_layers, prefetch_k=k_eff)
    return {
        "model_fingerprint": eval_hdr.model_fingerprint,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "k_effective": k_eff,
        "expert_mib": round(expert_mib, 3),
        "train_decode_records": sum(1 for r in train_recs if r.phase == PHASE_DECODE),
        "eval_decode_records": len(eval_decode),
        "budgets": results_by_budget,
        "prefetch_markov_eval": prefetch_markov,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ARGUS Phase 4 split train/eval expert trace replay")
    ap.add_argument("--train", type=Path, required=True, help="Training binary ARGETRC trace")
    ap.add_argument("--eval", type=Path, required=True, help="Evaluation binary ARGETRC trace")
    ap.add_argument("--train-meta", type=Path, help="Optional train prompt metadata JSON (prompt_hashes)")
    ap.add_argument("--eval-meta", type=Path, help="Optional eval prompt metadata JSON (prompt_hashes)")
    ap.add_argument("--expert-mib", type=float, required=True, help="Exact bytes per expert in MiB")
    ap.add_argument("--profile-json", type=Path, required=True, help="Baseline Level-2 profile JSON")
    ap.add_argument("--compute-overhead-mib", type=float, default=240.0)
    ap.add_argument("--out", type=Path, help="Write JSON report to path")
    args = ap.parse_args()

    train_hdr, train_recs = read_trace(args.train)
    eval_hdr, eval_recs = read_trace(args.eval)

    isolation = {"verified_disjoint": False, "reason": "meta_not_provided"}
    if args.train_meta and args.eval_meta:
        tm = json.loads(args.train_meta.read_text())
        em = json.loads(args.eval_meta.read_text())
        isolation = verify_disjoint_prompt_hashes(tm.get("prompt_hashes", []), em.get("prompt_hashes", []))

    profile = json.loads(args.profile_json.read_text())
    report = {
        "isolation": isolation,
        "train_distribution": analyze_distribution(train_hdr, train_recs),
        "eval_distribution": analyze_distribution(eval_hdr, eval_recs),
        "replay": simulate_replay_suite(
            train_hdr,
            train_recs,
            eval_hdr,
            eval_recs,
            expert_mib=args.expert_mib,
            baseline_profile=profile,
            gpu_compute_buf_overhead_mib=args.compute_overhead_mib,
        ),
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

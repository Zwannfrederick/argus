"""Adaptive VRAM & RAM budget planner for ARGUS (P1).

Allocates spare GPU VRAM across competing demands — safety reserve, KV cache
(dedicated GPU vs shared ``-nkvo`` S1/K1 + P3 arena), on-demand P3 double-buffer
DMA slot, and permanent GPU MoE layers (including the measured +240 MiB CUDA
compute-buffer jump on the first GPU MoE layer) — and selects host ``CPU_REPACK``
(``--load-mode none --no-host``) when Q4_0 MoE tensors fit comfortably in RAM.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

VRAM_PROFILES = ("balanced", "decode", "prefill", "coexist")

#: Measured on RTX 3050 Ti (Gemma 4 26B Q4_0): moving the first MoE layer onto CUDA
#: (-ncmoe 30 -> 29) adds +644 MiB total (+408.4 MiB weights + 235.6 MiB compute buffer
#: for GPU MUL_MAT_ID). Subsequent GPU MoE layers add only their weight size.
GPU_MOE_COMPUTE_OVERHEAD_MIB = 240.0

DEFAULT_VRAM_RESERVE_MIB = 512.0
COEXIST_VRAM_RESERVE_MIB = 1024.0
CPU_REPACK_MIN_FREE_RAM_MIB = 6144.0


def read_available_ram_mib() -> Optional[float]:
    """Return Linux ``MemAvailable`` in MiB from ``/proc/meminfo``, or None if unavailable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(int(parts[1])) / 1024.0
    except (OSError, ValueError):
        return None
    return None


@dataclass(frozen=True)
class VramBudgetPlan:
    profile: str
    n_cpu_moe: Optional[int]
    tensor_overrides: List[str]
    gpu_moe_layers: int
    total_moe_layers: int
    kv_offload: bool
    p3_buffers: int
    load_mode: Optional[str]
    no_host: bool
    vram_reserve_mib: float
    base_vram_mib: float
    estimated_idle_vram_mib: float
    estimated_peak_prefill_vram_mib: float
    remaining_idle_vram_mib: float
    remaining_prefill_vram_mib: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _rank_moe_layers_for_gpu(
    moe_layers_mib: List[float],
    layer_exec_weights: List[int],
    *,
    is_looped: bool,
) -> List[int]:
    if is_looped:
        return sorted(
            (il for il, sz in enumerate(moe_layers_mib) if sz > 0),
            key=lambda il: (-(layer_exec_weights[il] / moe_layers_mib[il]), -layer_exec_weights[il], il),
        )
    # Standard MoE: trailing layers first (matches llama.cpp's -ncmoe convention).
    return [il for il in range(len(moe_layers_mib) - 1, -1, -1) if moe_layers_mib[il] > 0]


def _fit_gpu_moe_layers(
    moe_layers_mib: List[float],
    layer_exec_weights: List[int],
    *,
    budget_mib: float,
    is_looped: bool,
) -> Tuple[Optional[int], List[str], List[int], float]:
    """Greedily pack MoE layers into ``budget_mib``, charging the one-time compute overhead once."""
    if not moe_layers_mib:
        return None, [], [], 0.0
    if budget_mib <= 0.0:
        return len(moe_layers_mib), [], [], 0.0

    ranked = _rank_moe_layers_for_gpu(moe_layers_mib, layer_exec_weights, is_looped=is_looped)
    gpu_layers: List[int] = []
    spent = 0.0
    for il in ranked:
        extra = moe_layers_mib[il] + (GPU_MOE_COMPUTE_OVERHEAD_MIB if not gpu_layers else 0.0)
        if spent + extra <= budget_mib:
            spent += extra
            gpu_layers.append(il)
        elif not is_looped:
            # -ncmoe is contiguous from layer 0..n_cpu-1, so stop at the first non-fitting trailing layer.
            break

    if not gpu_layers:
        return len(moe_layers_mib), [], [], 0.0

    if not is_looped:
        return len(moe_layers_mib) - len(gpu_layers), [], gpu_layers, spent

    gpu_set = set(gpu_layers)
    cpu_layers = [il for il, sz in enumerate(moe_layers_mib) if sz > 0 and il not in gpu_set]
    if not cpu_layers:
        return 0, [], gpu_layers, spent
    from argus_cache.adapters.llama_server import _LLM_FFN_EXPS_REGEX

    pat = "|".join(str(il) for il in cpu_layers)
    return 0, [f"blk\\.({pat}){_LLM_FFN_EXPS_REGEX}=CPU"], gpu_layers, spent


def plan_vram_budget(
    model_path: str,
    *,
    free_vram_mib: float,
    free_ram_mib: Optional[float] = None,
    num_ctx: int = 32768,
    kv_cache_type: str = "q4_0",
    profile: str = "balanced",
    vram_reserve_mib: Optional[float] = None,
    kv_offload: Optional[bool] = None,
    prefer_p3_prefill: bool = True,
    extra_vram_mib: float = 0.0,
    explicit_p3_buffers: Optional[int] = None,
    explicit_load_mode: Optional[str] = None,
    explicit_no_host: Optional[bool] = None,
) -> VramBudgetPlan:
    """Compute a unified VRAM + RAM placement plan for ``llama-server`` with ``libargus``."""
    from argus_cache.adapters.llama_server import (
        NEXT_GEN_ARCHITECTURES,
        _base_vram_usage_mib,
        inspect_gguf_layout,
    )

    if profile not in VRAM_PROFILES:
        raise ValueError(f"vram_profile must be one of {', '.join(VRAM_PROFILES)}; got {profile!r}")
    if explicit_p3_buffers is not None and explicit_p3_buffers not in (1, 2):
        raise ValueError(f"explicit_p3_buffers must be 1, 2, or None; got {explicit_p3_buffers!r}")

    reserve = float(
        vram_reserve_mib
        if vram_reserve_mib is not None
        else (COEXIST_VRAM_RESERVE_MIB if profile == "coexist" else DEFAULT_VRAM_RESERVE_MIB)
    )
    layout = inspect_gguf_layout(model_path) if (model_path and os.path.isfile(model_path)) else {}
    arch = str(layout.get("architecture") or "")
    is_next_gen = arch in NEXT_GEN_ARCHITECTURES
    p3_enabled = bool(prefer_p3_prefill and not is_next_gen and layout.get("p3_arena_mib", 0.0) > 0.0)
    moe_layers: List[float] = list(layout.get("moe_layers_mib") or [])
    weights: List[int] = list(layout.get("layer_exec_weights") or ([1] * len(moe_layers)))
    is_looped = int(layout.get("loop_count", 1)) > 1
    p3_slot_mib = float(layout.get("p3_arena_mib", 0.0)) if p3_enabled else 0.0

    # 1. Decide KV offload (-nkvo vs full GPU KV) before budgeting spare VRAM.
    base_gpu_kv = _base_vram_usage_mib(
        layout,
        num_ctx=num_ctx,
        kv_cache_type=kv_cache_type,
        vram_reserve_mib=0.0,
        prefer_p3_prefill=p3_enabled,
        extra_vram_mib=extra_vram_mib,
        kv_offload=True,
    )
    base_host_kv = _base_vram_usage_mib(
        layout,
        num_ctx=num_ctx,
        kv_cache_type=kv_cache_type,
        vram_reserve_mib=0.0,
        prefer_p3_prefill=p3_enabled,
        extra_vram_mib=extra_vram_mib,
        kv_offload=False,
    )
    if kv_offload is not None:
        use_kv_offload = bool(kv_offload)
    elif is_next_gen or not p3_enabled:
        use_kv_offload = True
    else:
        # With libargus S1/K1 + P3 enabled, -nkvo shares one device arena between KV mirrors
        # and P3 slot 0 (zero GPU-mirror decode penalty while freeing min(kv_mib, p3_slot_mib)
        # of VRAM for P3 double-buffering or GPU MoE layers).
        shared_savings = base_gpu_kv - base_host_kv
        if shared_savings >= 64.0:
            use_kv_offload = False
        else:
            kv_target = reserve + (p3_slot_mib if profile in ("balanced", "prefill") else 0.0)
            use_kv_offload = (base_gpu_kv + kv_target) <= free_vram_mib

    base_vram = base_gpu_kv if use_kv_offload else base_host_kv
    headroom = max(0.0, free_vram_mib - base_vram - reserve)

    # 2. Allocate spare headroom between P3 double-buffering (on-demand slot1) and permanent GPU MoE layers.
    n_cpu_moe: Optional[int] = len(moe_layers) if moe_layers else None
    overrides: List[str] = []
    gpu_moe_list: List[int] = []
    gpu_moe_spent = 0.0
    p3_buffers = 1
    reason_parts: List[str] = [f"profile={profile}"]

    if profile == "coexist":
        p3_buffers = explicit_p3_buffers if explicit_p3_buffers is not None else 1
        if p3_buffers == 2 and (not p3_enabled or p3_slot_mib > headroom):
            p3_buffers = 1
        reason_parts.append("coexist-cpu-moe")
    elif profile == "decode" or (profile == "balanced" and is_looped):
        n_cpu_moe, overrides, gpu_moe_list, gpu_moe_spent = _fit_gpu_moe_layers(
            moe_layers, weights, budget_mib=headroom, is_looped=is_looped
        )
        rem_after_moe = max(0.0, headroom - gpu_moe_spent)
        if explicit_p3_buffers == 1 or not p3_enabled:
            p3_buffers = 1
        elif explicit_p3_buffers == 2 or rem_after_moe >= p3_slot_mib:
            p3_buffers = 2 if (p3_enabled and rem_after_moe >= p3_slot_mib) else 1
        reason_parts.append(f"gpu_moe={len(gpu_moe_list)},p3buf={p3_buffers}")
    else:
        # "balanced" (non-looped) and "prefill": prioritize on-demand P3 double-buffering first,
        # because slot1 costs 0 MiB idle and delivers +15..70% prefill speedup; spend leftover on GPU MoE.
        want_p3_2 = p3_enabled and (explicit_p3_buffers != 1) and (headroom >= p3_slot_mib)
        p3_buffers = 2 if want_p3_2 else 1
        rem_for_moe = max(0.0, headroom - (p3_slot_mib if p3_buffers == 2 else 0.0))
        n_cpu_moe, overrides, gpu_moe_list, gpu_moe_spent = _fit_gpu_moe_layers(
            moe_layers, weights, budget_mib=rem_for_moe, is_looped=is_looped
        )
        reason_parts.append(f"p3buf={p3_buffers},gpu_moe={len(gpu_moe_list)}")

    # 3. Choose host load_mode + --no-host (CPU_REPACK Q4_0_8x8 AVX-512/AVX2) when RAM allows.
    avail_ram = read_available_ram_mib() if free_ram_mib is None else float(free_ram_mib)
    moe_total_mib = float(layout.get("moe_total_mib", sum(moe_layers)))
    can_repack_q4_0 = (
        bool(layout.get("moe_q4_0"))
        and len(moe_layers) > 0
        and profile != "coexist"
        and avail_ram is not None
        and (avail_ram - moe_total_mib) >= CPU_REPACK_MIN_FREE_RAM_MIB
        and (p3_buffers == 2 or profile == "decode" or not p3_enabled)
    )
    if explicit_load_mode is not None and explicit_load_mode != "auto":
        load_mode: Optional[str] = explicit_load_mode
        no_host = bool(explicit_no_host) if explicit_no_host is not None else (load_mode == "none" and bool(layout.get("moe_q4_0")))
    elif can_repack_q4_0:
        load_mode = "none"
        no_host = True if explicit_no_host is None else bool(explicit_no_host)
        reason_parts.append("cpu_repack_q4_0")
    else:
        load_mode = "mmap"
        no_host = bool(explicit_no_host) if explicit_no_host is not None else False
        reason_parts.append("mmap")

    idle_vram = base_vram + gpu_moe_spent
    peak_prefill_vram = idle_vram + (p3_slot_mib if p3_buffers == 2 else 0.0)
    return VramBudgetPlan(
        profile=profile,
        n_cpu_moe=n_cpu_moe,
        tensor_overrides=overrides,
        gpu_moe_layers=len(gpu_moe_list),
        total_moe_layers=len(moe_layers),
        kv_offload=use_kv_offload,
        p3_buffers=p3_buffers,
        load_mode=load_mode,
        no_host=no_host,
        vram_reserve_mib=round(reserve, 1),
        base_vram_mib=round(base_vram, 1),
        estimated_idle_vram_mib=round(idle_vram, 1),
        estimated_peak_prefill_vram_mib=round(peak_prefill_vram, 1),
        remaining_idle_vram_mib=round(free_vram_mib - idle_vram, 1),
        remaining_prefill_vram_mib=round(free_vram_mib - peak_prefill_vram, 1),
        reason=",".join(reason_parts),
    )

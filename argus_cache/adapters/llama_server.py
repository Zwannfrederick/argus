"""llama-server launch planning: binary choice, GGUF layout, MoE offload, argv.

ARGUS serves local models through llama-server directly rather than through
Ollama: the flags that matter on a small GPU (``-ncmoe``, a quantized KV cache,
per-run context sizing) are llama-server flags Ollama does not surface.
"""

from __future__ import annotations

import os
import shutil
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: llama-server accepts a wider set than Ollama's env var does, so validating
#: llama-server flags against Ollama's shorter list would reject usable types.
#: Note iq4_nl is the same width as q4_0 -- a non-linear codebook, not a smaller
#: one -- so it cannot buy context, only fidelity at equal size. None of the
#: types beyond f16/q8_0/q4_0 have been measured here.
LLAMA_KV_CACHE_TYPES = (
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
)


#: Fallback when the in-tree ARGUS build is absent: a stock llama-server on PATH.
DEFAULT_LLAMA_SERVER = shutil.which("llama-server") or "llama-server"

#: Single unified in-tree ARGUS CUDA binary (llama.cpp-next + libargus + dynamic moe_top_k).
ARGUS_LLAMA_SERVER = str(
    Path(__file__).resolve().parent.parent.parent
    / "scratch"
    / "llama.cpp-next"
    / "build-cuda"
    / "bin"
    / "llama-server"
)
ARGUS_NEXT_LLAMA_SERVER = ARGUS_LLAMA_SERVER

NEXT_GEN_ARCHITECTURES = frozenset({"inkling2", "inkling2_loop"})

#: KV width llama-server is started with. q4_0 rather than iq4_nl because q4_0
#: is the rung every number in this module was measured on.
DEFAULT_SERVER_LLAMA_KV_TYPE = "q4_0"

#: Largest context measured to load *reliably* on a 4 GB card with the experts
#: on CPU and a q4_0 KV cache: 3420 of 3770 MiB, 2/2 loads. 163840 fits on paper
#: too -- 3696 MiB -- but at 98% occupancy it aborted inside CUDA on a repeat
#: run, so the ceiling arithmetic allows is not the ceiling that ships. At
#: 131072 the measured decode was 15.8-17.6 tok/s. See
#: ``test_default_context_leaves_vram_headroom``.
DEFAULT_LLAMA_SERVER_CTX = 131072

_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_KV_BYTES_PER_ELEM = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q5_0": 0.6875,
    "q5_1": 0.75,
    "q4_0": 0.5625,
    "q4_1": 0.625,
    "iq4_nl": 0.5625,
}


_LIBARGUS_PROBE_CACHE: Dict[Tuple[str, int], bool] = {}


def binary_has_libargus(binary_path: Optional[str]) -> bool:
    """Return True if ``binary_path`` (or its sibling ``libllama.so``) embeds ``libargus``."""
    if not binary_path:
        return False
    p = Path(binary_path)
    candidates: List[Path] = []
    if p.is_file():
        candidates.append(p)
        for lib in sorted(p.parent.glob("libllama.so*")):
            if lib.is_file() and not lib.is_symlink():
                candidates.append(lib)
                break
        else:
            lib_link = p.parent / "libllama.so"
            if lib_link.is_file():
                candidates.append(lib_link)
    for cand in candidates:
        try:
            st = cand.stat()
        except OSError:
            continue
        if st.st_size < 4096:
            # Tiny unit-test stub binary: rely on canonical path match.
            return os.path.abspath(binary_path) == os.path.abspath(ARGUS_LLAMA_SERVER)
        key = (str(cand), st.st_mtime_ns)
        cached = _LIBARGUS_PROBE_CACHE.get(key)
        if cached is not None:
            if cached:
                return True
            continue
        found = False
        try:
            with cand.open("rb") as f:
                overlap = b""
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    if b"ARGUS_AUTO" in (overlap + chunk):
                        found = True
                        break
                    overlap = chunk[-16:]
        except OSError:
            found = False
        _LIBARGUS_PROBE_CACHE[key] = found
        if found:
            return True
    return False


def resolve_llama_server_binary(explicit: Optional[str] = None) -> str:
    """Prefer the unified ARGUS CUDA build when executable, else stock ``llama-server`` on PATH."""
    if explicit:
        return explicit
    if os.path.isfile(ARGUS_LLAMA_SERVER) and os.access(ARGUS_LLAMA_SERVER, os.X_OK):
        return ARGUS_LLAMA_SERVER
    return DEFAULT_LLAMA_SERVER


_GGUF_INT_TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 7: "<?", 10: "<Q", 11: "<q"}
_LLM_FFN_EXPS_REGEX = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"


def inspect_gguf_layout(model_path: str, *, include_tensor_shapes: bool = False) -> Dict[str, Any]:
    """Read GGUF header metadata and per-layer MoE vs non-MoE byte sizes in <2 ms.

    Parses scalar and per-layer array metadata (including SWA patterns for Gemma 4 /
    Inkling 2 and looped-layer bounds ``loop.{start,end,count}`` for ``inkling2_loop``)
    so VRAM and KV planning match real hybrid, sliding-window, and looped MoE models.
    """
    _SCALAR_SUFFIXES = (
        ".block_count",
        ".attention.key_length",
        ".attention.value_length",
        ".attention.key_length_swa",
        ".attention.value_length_swa",
        ".attention.head_count_kv",
        ".attention.sliding_window",
        ".full_attention_interval",
        ".expert_count",
        ".expert_used_count",
        ".loop.start",
        ".loop.end",
        ".loop.count",
    )
    _ARRAY_SUFFIXES = (
        ".attention.head_count_kv",
        ".attention.sliding_window_pattern",
    )

    try:
        file_size = os.path.getsize(model_path)
        with open(model_path, "rb") as f:
            magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF" or version not in (2, 3):
                return {}

            def read_str() -> str:
                ln = struct.unpack("<Q", f.read(8))[0]
                return f.read(ln).decode("utf-8", "replace")

            def read_int_scalar(vtype: int) -> int:
                fmt = _GGUF_INT_TYPES[vtype]
                return int(struct.unpack(fmt, f.read(_GGUF_SCALAR_SIZES[vtype]))[0])

            def skip_val(vtype: int) -> None:
                if vtype in _GGUF_SCALAR_SIZES:
                    f.read(_GGUF_SCALAR_SIZES[vtype])
                elif vtype == 8:
                    read_str()
                elif vtype == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in _GGUF_SCALAR_SIZES:
                        f.read(_GGUF_SCALAR_SIZES[et] * cnt)
                    else:
                        for _ in range(cnt):
                            skip_val(et)

            meta: Dict[str, Any] = {}
            for _ in range(n_kv):
                key = read_str()
                vt = struct.unpack("<I", f.read(4))[0]
                if vt == 8 and key in ("general.architecture", "general.type", "adapter.type"):
                    meta[key] = read_str()
                elif vt in _GGUF_INT_TYPES and key.endswith(_SCALAR_SUFFIXES):
                    meta[key] = read_int_scalar(vt)
                elif vt == 9 and key.endswith(_ARRAY_SUFFIXES):
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in _GGUF_INT_TYPES and cnt <= 512:
                        meta[key] = [read_int_scalar(et) for _ in range(cnt)]
                    elif et in _GGUF_SCALAR_SIZES:
                        f.read(_GGUF_SCALAR_SIZES[et] * cnt)
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    skip_val(vt)

            tensors = []
            tensor_shapes: Dict[str, Tuple[int, ...]] = {}
            for _ in range(n_tensors):
                tname = read_str()
                nd = struct.unpack("<I", f.read(4))[0]
                if include_tensor_shapes:
                    dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                    tensor_shapes[tname] = tuple(int(d) for d in dims)
                else:
                    f.read(8 * nd)
                ttype, off = struct.unpack("<IQ", f.read(12))
                tensors.append((off, tname, int(ttype)))
            data_start = (f.tell() + 31) & ~31
    except (OSError, struct.error, ValueError):
        return {}

    arch = meta.get("general.architecture", "")
    block_count = int(meta.get(f"{arch}.block_count", 0))
    tensors.sort()
    has_mtp = any(".nextn." in name for _, name, _ in tensors)
    has_output_weight = any(name == "output.weight" for _, name, _ in tensors)
    non_moe_bytes = 0
    embd_bytes = 0
    moe_by_layer: Dict[int, int] = {}
    moe_weight_types: set[int] = set()
    for idx, (off, name, ttype) in enumerate(tensors):
        nxt = tensors[idx + 1][0] if idx + 1 < len(tensors) else max(off, file_size - data_start)
        sz = max(0, nxt - off)
        if ".nextn." in name or (block_count > 0 and name.startswith(f"blk.{block_count}.")):
            continue
        if "_exps." in name and name.startswith("blk."):
            try:
                il = int(name.split(".")[1])
            except ValueError:
                continue
            if block_count == 0 or il < block_count:
                moe_by_layer[il] = moe_by_layer.get(il, 0) + sz
                if name.endswith(".weight"):
                    moe_weight_types.add(ttype)
        else:
            non_moe_bytes += sz
            if name.startswith("token_embd."):
                embd_bytes += sz

    # Tied-embedding models (no distinct output.weight, e.g. Gemma 4) place token_embd on GPU
    # for lm_head; only subtract token_embd when output.weight is a separate tensor.
    if has_output_weight and non_moe_bytes > embd_bytes:
        gpu_non_moe_bytes = non_moe_bytes - embd_bytes
    else:
        gpu_non_moe_bytes = non_moe_bytes
    n_moe_layers = block_count if block_count > 0 else (max(moe_by_layer) + 1 if moe_by_layer else 0)
    # MTP GGUFs sometimes include the unused nextn block in block_count with zero MoE bytes.
    if has_mtp and moe_by_layer and n_moe_layers > 1 and moe_by_layer.get(n_moe_layers - 1, 0) == 0:
        n_moe_layers -= 1
    moe_layers_mib = [moe_by_layer.get(i, 0) / 1048576.0 for i in range(n_moe_layers)] if moe_by_layer else []

    loop_start = int(meta.get(f"{arch}.loop.start", -1))
    loop_end = int(meta.get(f"{arch}.loop.end", -1))
    loop_count = max(1, int(meta.get(f"{arch}.loop.count", 1)))
    # llama.cpp loop bounds follow half-open [loop.start, loop.end), e.g. [6, 18) = layers 6..17.
    has_loop = loop_count > 1 and 0 <= loop_start < loop_end <= n_moe_layers
    layer_exec_weights = [
        loop_count if (has_loop and loop_start <= il < loop_end) else 1
        for il in range(n_moe_layers)
    ]

    fa_interval = int(meta.get(f"{arch}.full_attention_interval", 0))
    swa_window = int(meta.get(f"{arch}.attention.sliding_window", 0))
    swa_pattern = meta.get(f"{arch}.attention.sliding_window_pattern")
    raw_head_kv = meta.get(f"{arch}.attention.head_count_kv", 2)
    k_len = int(meta.get(f"{arch}.attention.key_length", 256))
    v_len = int(meta.get(f"{arch}.attention.value_length", k_len))
    k_len_swa = int(meta.get(f"{arch}.attention.key_length_swa", k_len))
    v_len_swa = int(meta.get(f"{arch}.attention.value_length_swa", v_len))

    def _head_kv(il: int) -> int:
        if isinstance(raw_head_kv, list):
            return int(raw_head_kv[il]) if il < len(raw_head_kv) else (int(raw_head_kv[0]) if raw_head_kv else 2)
        return int(raw_head_kv)

    kv_elems_per_token = 0
    swa_kv_elems_fixed = 0
    if n_moe_layers > 0:
        for il in range(n_moe_layers):
            mult = layer_exec_weights[il]
            h_kv = _head_kv(il)
            if isinstance(swa_pattern, list) and il < len(swa_pattern):
                is_swa = bool(swa_pattern[il])
                if is_swa and swa_window > 0:
                    swa_kv_elems_fixed += mult * swa_window * h_kv * (k_len_swa + v_len_swa)
                else:
                    kv_elems_per_token += mult * h_kv * (k_len + v_len)
            elif swa_window > 0 and fa_interval > 0:
                if (il + 1) % fa_interval == 0:
                    kv_elems_per_token += mult * h_kv * (k_len + v_len)
                else:
                    swa_kv_elems_fixed += mult * swa_window * h_kv * (k_len_swa + v_len_swa)
            elif swa_window > 0:
                swa_kv_elems_fixed += mult * swa_window * h_kv * (k_len_swa + v_len_swa)
            elif fa_interval > 0:
                if (il + 1) % fa_interval == 0:
                    kv_elems_per_token += mult * h_kv * (k_len + v_len)
            else:
                kv_elems_per_token += mult * h_kv * (k_len + v_len)
    else:
        kv_elems_per_token = _head_kv(0) * (k_len + v_len)

    is_lora = (
        (meta.get("general.type") == "adapter" and meta.get("adapter.type") == "lora")
        or any(name.endswith((".lora_a", ".lora_b")) for _, name, _ in tensors)
    )
    out: Dict[str, Any] = {
        "architecture": arch,
        "is_lora": is_lora,
        "block_count": n_moe_layers,
        "has_mtp": has_mtp,
        "has_output_weight": has_output_weight,
        "moe_q4_0": bool(moe_weight_types and moe_weight_types == {2}),
        "moe_total_mib": sum(moe_layers_mib),
        "non_moe_mib": non_moe_bytes / 1048576.0,
        "gpu_non_moe_mib": gpu_non_moe_bytes / 1048576.0,
        "moe_layers_mib": moe_layers_mib,
        "p3_arena_mib": max(moe_layers_mib) if moe_layers_mib else 0.0,
        "kv_elems_per_token": kv_elems_per_token,
        "swa_kv_elems_fixed": swa_kv_elems_fixed,
        "sliding_window": swa_window,
        "loop_start": loop_start if has_loop else -1,
        "loop_end": loop_end if has_loop else -1,
        "loop_count": loop_count if has_loop else 1,
        "layer_exec_weights": layer_exec_weights,
        "expert_count": int(meta.get(f"{arch}.expert_count", 0)),
        "expert_used_count": int(meta.get(f"{arch}.expert_used_count", 0)),
    }
    if include_tensor_shapes:
        out["tensor_shapes"] = tensor_shapes
    return out


def sanitize_spec_type(spec_type: Optional[str], model_path: Optional[str]) -> Optional[str]:
    """Strip draft-mtp when a GGUF contains no MTP nextn tensors, avoiding startup GGML_ASSERT."""
    if not spec_type or "draft-mtp" not in spec_type or not model_path or not os.path.isfile(model_path):
        return spec_type
    layout = inspect_gguf_layout(model_path)
    if not layout or layout.get("has_mtp", True):
        return spec_type
    kept = [part.strip() for part in spec_type.split(",") if part.strip() and part.strip() != "draft-mtp"]
    return ",".join(kept) if kept else None


def _base_vram_usage_mib(
    layout: Dict[str, Any],
    *,
    num_ctx: int,
    kv_cache_type: str,
    vram_reserve_mib: float,
    prefer_p3_prefill: bool,
    extra_vram_mib: float = 0.0,
    kv_offload: bool = True,
) -> float:
    bpe = _KV_BYTES_PER_ELEM.get(kv_cache_type, 1.0625)
    kv_elems = num_ctx * layout.get("kv_elems_per_token", 10240) + layout.get("swa_kv_elems_fixed", 0)
    kv_mib = (kv_elems * bpe) / 1048576.0
    # Calibrated on RTX 3050 Ti (Gemma 4 26B Q4_0, 32K, -nkvo): CUDA ctx/cuBLAS/S2 ~250 MiB,
    # compute buffer ~275 MiB (275.3 MiB measured with all MoE on CPU).
    s2_and_cuda_mib = 250.0
    compute_mib = 275.0 + max(0, num_ctx - 32768) * (40.0 / 32768.0)
    p3_mib = layout.get("p3_arena_mib", 0.0) if prefer_p3_prefill else 0.0
    # Under -nkvo (kv_offload=False), libargus shares one device arena between KV mirrors and P3 slot 0.
    kv_and_p3_mib = max(kv_mib, p3_mib) if (not kv_offload and prefer_p3_prefill) else (kv_mib + p3_mib)
    gpu_non_moe = layout.get("gpu_non_moe_mib", layout.get("non_moe_mib", 0.0))
    return gpu_non_moe + s2_and_cuda_mib + compute_mib + kv_and_p3_mib + vram_reserve_mib + max(0.0, extra_vram_mib)


def plan_moe_offload(
    model_path: str,
    *,
    free_vram_mib: float,
    num_ctx: int = 32768,
    kv_cache_type: str = "q4_0",
    vram_reserve_mib: float = 320.0,
    prefer_p3_prefill: bool = True,
    extra_vram_mib: float = 0.0,
    kv_offload: bool = True,
) -> Optional[int]:
    """Choose ``-ncmoe N`` so trailing MoE layers use spare VRAM without freezing the desktop."""
    layout = inspect_gguf_layout(model_path)
    moe_layers = layout.get("moe_layers_mib") or []
    if not moe_layers or free_vram_mib <= 0:
        return None

    used_mib = _base_vram_usage_mib(
        layout,
        num_ctx=num_ctx,
        kv_cache_type=kv_cache_type,
        vram_reserve_mib=vram_reserve_mib,
        prefer_p3_prefill=prefer_p3_prefill,
        extra_vram_mib=extra_vram_mib,
        kv_offload=kv_offload,
    )

    n_cpu = len(moe_layers)
    gpu_count = 0
    while n_cpu > 0:
        layer_cost = moe_layers[n_cpu - 1] + (GPU_MOE_COMPUTE_OVERHEAD_MIB if gpu_count == 0 else 0.0)
        if (used_mib + layer_cost) > free_vram_mib:
            break
        used_mib += layer_cost
        gpu_count += 1
        n_cpu -= 1
    return n_cpu


def plan_moe_placement(
    model_path: str,
    *,
    free_vram_mib: float,
    num_ctx: int = 32768,
    kv_cache_type: str = "q4_0",
    vram_reserve_mib: float = 320.0,
    prefer_p3_prefill: bool = True,
    extra_vram_mib: float = 0.0,
    kv_offload: bool = True,
) -> Tuple[Optional[int], List[str]]:
    """Plan MoE layer placement: standard ``-ncmoe`` or loop-aware hot-core GPU pinning.

    On looped MoE models (e.g. Inkling 2 Mini ``inkling2_loop``, where core layers 6..17 run
    3x per token), pinning a loop-core layer in spare VRAM saves 3x more CPU bandwidth per MiB
    than pinning a trailing 1x coda layer. Emits one backend-agnostic ``=CPU`` regex override
    for the non-pinned layers so ``-ngl 99`` places the hot loop core on GPU automatically.
    """
    layout = inspect_gguf_layout(model_path)
    moe_layers = layout.get("moe_layers_mib") or []
    if not moe_layers or free_vram_mib <= 0:
        return None, []

    if layout.get("loop_count", 1) <= 1:
        n_cpu = plan_moe_offload(
            model_path,
            free_vram_mib=free_vram_mib,
            num_ctx=num_ctx,
            kv_cache_type=kv_cache_type,
            vram_reserve_mib=vram_reserve_mib,
            prefer_p3_prefill=prefer_p3_prefill,
            extra_vram_mib=extra_vram_mib,
            kv_offload=kv_offload,
        )
        return n_cpu, []

    used_mib = _base_vram_usage_mib(
        layout,
        num_ctx=num_ctx,
        kv_cache_type=kv_cache_type,
        vram_reserve_mib=vram_reserve_mib,
        prefer_p3_prefill=prefer_p3_prefill,
        extra_vram_mib=extra_vram_mib,
        kv_offload=kv_offload,
    )
    weights = layout.get("layer_exec_weights") or [1] * len(moe_layers)
    # Highest execution-frequency / MiB ROI first (loop core layers before 1x prelude/coda).
    ranked = sorted(
        (il for il, sz in enumerate(moe_layers) if sz > 0),
        key=lambda il: (-(weights[il] / moe_layers[il]), -weights[il], il),
    )
    gpu_layers = set()
    for il in ranked:
        layer_cost = moe_layers[il] + (GPU_MOE_COMPUTE_OVERHEAD_MIB if not gpu_layers else 0.0)
        if used_mib + layer_cost <= free_vram_mib:
            used_mib += layer_cost
            gpu_layers.add(il)

    if not gpu_layers:
        return len(moe_layers), []
    cpu_layers = [il for il, sz in enumerate(moe_layers) if sz > 0 and il not in gpu_layers]
    if not cpu_layers:
        return 0, []
    pat = "|".join(str(il) for il in cpu_layers)
    return 0, [f"blk\\.({pat}){_LLM_FFN_EXPS_REGEX}=CPU"]


def estimate_kv_offload_needed(
    model_path: str,
    *,
    free_vram_mib: float,
    num_ctx: int = 32768,
    kv_cache_type: str = "q4_0",
    vram_reserve_mib: float = 320.0,
    prefer_p3_prefill: bool = True,
    extra_vram_mib: float = 0.0,
) -> bool:
    """Return True when full-GPU KV cache would overflow VRAM and should spill to host (-nkvo).

    On ARGUS-instrumented binaries, passing ``-nkvo`` lets ``ARGUS_AUTO=1`` keep the hot KV
    tier (S1/K1) in remaining VRAM and overflow cleanly into DDR4 RAM instead of crashing
    with CUDA OOM. Architectures with relative KQ bias (``inkling2_loop``) are skipped because
    their attention path requires GPU-resident KV.
    """
    if not model_path or free_vram_mib <= 0:
        return False
    layout = inspect_gguf_layout(model_path)
    if not layout or layout.get("architecture") in NEXT_GEN_ARCHITECTURES:
        return False
    bpe = _KV_BYTES_PER_ELEM.get(kv_cache_type, 1.0625)
    kv_elems = num_ctx * layout.get("kv_elems_per_token", 10240) + layout.get("swa_kv_elems_fixed", 0)
    kv_mib = (kv_elems * bpe) / 1048576.0
    if kv_mib < 64.0:
        return False
    needed_mib = _base_vram_usage_mib(
        layout,
        num_ctx=num_ctx,
        kv_cache_type=kv_cache_type,
        vram_reserve_mib=vram_reserve_mib,
        prefer_p3_prefill=prefer_p3_prefill,
        extra_vram_mib=extra_vram_mib,
    )
    return needed_mib > free_vram_mib


def plan_mmproj_cpu_fallback(
    model_path: str,
    mmproj_path: Optional[str],
    *,
    free_vram_mib: float,
    num_ctx: int = 32768,
    kv_cache_type: str = "q4_0",
    vram_reserve_mib: float = 320.0,
    prefer_p3_prefill: bool = True,
) -> bool:
    """Return True when ``mmproj`` should stay in host RAM (``--no-mmproj-offload``) to avoid GPU OOM.

    Measured on RTX 3050 Ti (4 GB): offloading ``mmproj-gemma-4-26B-BF16.gguf`` (1.2 GiB) onto
    GPU triggers a 3,678 + 545 MiB compute-buffer OOM, whereas ``--no-mmproj-offload`` keeps
    total VRAM at 2,724-2,820 MiB with >1.25 GiB headroom and full visual comprehension.
    """
    if not mmproj_path or not os.path.isfile(mmproj_path) or free_vram_mib <= 0:
        return False
    try:
        mmproj_mib = (os.path.getsize(mmproj_path) / 1048576.0) + 128.0
    except OSError:
        return False
    layout = inspect_gguf_layout(model_path) if model_path and os.path.isfile(model_path) else {}
    if not layout:
        return mmproj_mib > (free_vram_mib * 0.25)
    needed_with_mmproj = _base_vram_usage_mib(
        layout,
        num_ctx=num_ctx,
        kv_cache_type=kv_cache_type,
        vram_reserve_mib=vram_reserve_mib,
        prefer_p3_prefill=prefer_p3_prefill,
        extra_vram_mib=mmproj_mib,
    )
    return needed_with_mmproj > free_vram_mib


def match_mmproj_for_model(model_path: str | Path) -> Optional[str]:
    """Find a sibling mmproj GGUF matching a vision-capable model, preferring Q8_0 > F16 > BF16."""
    mp = Path(model_path)
    parent = mp.parent
    if not parent.is_dir():
        return None
    low = mp.name.lower()
    candidates = sorted(p for p in parent.glob("mmproj*.gguf") if p.is_file())
    for sub in sorted(parent.glob("mmproj*")):
        if sub.is_dir():
            candidates.extend(sorted(p for p in sub.glob("*.gguf") if p.is_file()))
    if not candidates:
        return None

    matched: List[Path] = []
    for key in ("gemma-4-26b", "gemma-4-e4b", "inkling-2-mini", "inkling2", "qwen3.6", "ui-mate-9b"):
        if key in low:
            tok = "inkling" if "inkling" in key else ("qwen36" if "qwen3.6" in key else key)
            matched = [p for p in candidates if tok in p.name.lower() or tok in p.parent.name.lower()]
            if matched:
                break
    if not matched:
        return None

    def _rank(p: Path) -> Tuple[int, int]:
        n = p.name.lower()
        if "q8_0" in n:
            return (0, p.stat().st_size)
        if "f16" in n and "bf16" not in n:
            return (1, p.stat().st_size)
        if "bf16" in n:
            return (2, p.stat().st_size)
        return (3, p.stat().st_size)

    matched.sort(key=_rank)
    return str(matched[0])


def llama_server_command(
    *,
    model_path: str,
    port: int,
    num_ctx: int = DEFAULT_LLAMA_SERVER_CTX,
    kv_cache_type: str = "q4_0",
    binary: str = DEFAULT_LLAMA_SERVER,
    host: str = "127.0.0.1",
    spec_type: Optional[str] = None,
    spec_draft_n_max: int = 2,
    draft_model: Optional[str] = None,
    flash_attn: str = "on",
    load_mode: Optional[str] = None,
    spec_draft_p_min: Optional[float] = None,
    n_cpu_moe: Optional[int] = None,
    threads: Optional[int] = None,
    threads_batch: Optional[int] = None,
    webui: bool = False,
    cache_ram: Optional[int] = None,
    mmproj: Optional[str] = None,
    no_mmproj_offload: bool = False,
    lora_paths: Optional[List[str]] = None,
    lora_scales: Optional[List[Tuple[str, float]]] = None,
    lora_init_without_apply: bool = False,
    embeddings: bool = False,
    pooling: Optional[str] = None,
    no_warmup: bool = False,
    batch_size: Optional[int] = None,
    tensor_overrides: Optional[List[str]] = None,
    ubatch_size: Optional[int] = None,
    no_op_offload: bool = False,
    no_host: bool = False,
    kv_offload: bool = True,
    slot_save_path: Optional[str] = None,
    sleep_idle_seconds: Optional[int] = None,
    metrics: bool = False,
) -> List[str]:
    """Build argument vector for an ARGUS-tuned ``llama-server`` on consumer GPU/RAM hardware.

    Key levers:
    * ``--cpu-moe`` / ``-ncmoe`` pins sparse MoE experts in host RAM so attention weights and KV
      stay on GPU.
    * ``-ctk``/``-ctv`` ``q4_0`` with ``-fa on`` keeps long context inside 4 GB VRAM; ``-nkvo``
      engages ``libargus`` S1/K1 tiered KV when full KV exceeds VRAM.
    * ``--lora`` / ``--lora-scaled`` + ``--embeddings --pooling last`` + runtime ``moe_top_k``
      power adaptive MoE compute and specialist cassette hot-swap; speculative decoding is left
      off by default (``spec_type=None``) because DDR4 MoE gains are workload-dependent.
    * ``--no-mmproj-offload`` keeps large vision projectors in host RAM so 4 GB GPUs do not OOM.
    """
    if kv_cache_type not in LLAMA_KV_CACHE_TYPES:
        raise ValueError(
            f"kv_cache_type must be one of {', '.join(LLAMA_KV_CACHE_TYPES)}; "
            f"got {kv_cache_type!r}"
        )
    effective_spec = sanitize_spec_type(spec_type, model_path)
    cmd = [
        binary,
        "--model", model_path,
        "--port", str(port),
        "--host", host,
    ]
    cmd.append("--jinja")
    if not webui:
        cmd.append("--no-webui")
    cmd.extend([
        "-c", str(num_ctx),
        "-ngl", "99",
    ])
    for override in tensor_overrides or ():
        cmd.extend(["-ot", override])
    if n_cpu_moe is None and not tensor_overrides:
        cmd.append("--cpu-moe")
    elif n_cpu_moe is not None and n_cpu_moe > 0:
        cmd.extend(["-ncmoe", str(n_cpu_moe)])
    cmd.extend([
        "-ctk", kv_cache_type,
        "-ctv", kv_cache_type,
        "-fa", flash_attn,
        "-np", "1",
    ])
    if threads is not None and threads > 0:
        cmd.extend(["-t", str(threads)])
    if threads_batch is not None and threads_batch > 0:
        cmd.extend(["-tb", str(threads_batch)])
    if batch_size is not None and batch_size > 0:
        cmd.extend(["-b", str(batch_size)])
    if ubatch_size is not None and ubatch_size > 0:
        cmd.extend(["-ub", str(ubatch_size)])
    if effective_spec:
        cmd.extend(["--spec-type", effective_spec])
        if spec_draft_n_max > 0:
            cmd.extend(["--spec-draft-n-max", str(spec_draft_n_max)])
            if "ngram-mod" in effective_spec:
                cmd.extend([
                    "--spec-ngram-mod-n-min", str(min(2, spec_draft_n_max)),
                    "--spec-ngram-mod-n-max", str(spec_draft_n_max),
                ])
        if spec_draft_p_min is not None:
            cmd.extend(["--spec-draft-p-min", str(spec_draft_p_min)])
        if draft_model:
            cmd.extend(["--spec-draft-model", draft_model])
    if load_mode:
        cmd.extend(["--load-mode", load_mode])
    if no_host:
        cmd.append("--no-host")
    if cache_ram is not None:
        cmd.extend(["--cache-ram", str(cache_ram)])
    need_init_without_apply = bool(lora_init_without_apply)
    if lora_scales:
        for lora_path, scale in lora_scales:
            if not lora_path:
                continue
            p_str = str(lora_path)
            if ":" in p_str or "," in p_str:
                cmd.extend(["--lora", p_str])
                if float(scale) == 0.0:
                    need_init_without_apply = True
            else:
                cmd.extend(["--lora-scaled", f"{p_str}:{float(scale):g}"])
    else:
        for lora in lora_paths or ():
            if lora:
                cmd.extend(["--lora", str(lora)])
    if need_init_without_apply and (lora_scales or lora_paths):
        cmd.append("--lora-init-without-apply")
    if mmproj:
        cmd.extend(["--mmproj", mmproj])
        if no_mmproj_offload:
            cmd.append("--no-mmproj-offload")
    if embeddings:
        cmd.append("--embeddings")
        if pooling:
            cmd.extend(["--pooling", pooling])
    if no_warmup:
        cmd.append("--no-warmup")
    if no_op_offload:
        cmd.append("--no-op-offload")
    if not kv_offload:
        cmd.append("-nkvo")
    if slot_save_path:
        cmd.extend(["--slot-save-path", str(slot_save_path)])
    if sleep_idle_seconds is not None and int(sleep_idle_seconds) > 0:
        cmd.extend(["--sleep-idle-seconds", str(int(sleep_idle_seconds))])
    if metrics:
        cmd.append("--metrics")
    return cmd


from argus_cache.adapters.lora import (  # noqa: E402, F401
    DEFAULT_MAX_LORAS,
    discover_local_loras,
    estimate_lora_vram_mib,
    plan_multi_lora_scales,
    verify_lora_compatibility,
)
from argus_cache.adapters.vram_planner import (  # noqa: E402, F401
    GPU_MOE_COMPUTE_OVERHEAD_MIB,
    VRAM_PROFILES,
    VramBudgetPlan,
    plan_vram_budget,
    read_available_ram_mib,
)

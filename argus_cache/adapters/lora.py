"""GGUF LoRA adapter discovery, base-model tensor compatibility check, and VRAM-gated planning.

Zero hardcoded external repository dependencies: configure extra adapter search directories via
``extra_dirs``, ``config.json["lora_dirs"]``, or ``ARGUS_LORA_DIRS`` (os.pathsep-separated).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from argus_cache.adapters.llama_server import _base_vram_usage_mib, inspect_gguf_layout

DEFAULT_MAX_LORAS = 4
DEFAULT_LORA_VRAM_OVERHEAD_MIB = 32.0


def _split_env_dirs(env_var: str) -> List[Path]:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return []
    return [Path(part).expanduser() for part in raw.split(os.pathsep) if part.strip()]


def verify_lora_compatibility(
    lora_path: str | Path,
    base_model_path: str | Path,
) -> Tuple[bool, str]:
    """Verify architecture, tensor presence, and exact matrix shapes against a base GGUF."""
    lp = str(lora_path)
    bp = str(base_model_path)
    lora = inspect_gguf_layout(lp, include_tensor_shapes=True)
    if not lora:
        return False, "unreadable LoRA GGUF header"
    if not lora.get("is_lora"):
        return False, "GGUF is not a LoRA adapter"
    base = inspect_gguf_layout(bp, include_tensor_shapes=True)
    if not base:
        return False, "unreadable base model GGUF header"

    lora_arch = str(lora.get("architecture") or "")
    base_arch = str(base.get("architecture") or "")
    if not lora_arch or lora_arch != base_arch:
        return False, f"architecture mismatch (lora={lora_arch!r}, base={base_arch!r})"

    lora_shapes: Dict[str, Tuple[int, ...]] = lora.get("tensor_shapes") or {}
    base_shapes: Dict[str, Tuple[int, ...]] = base.get("tensor_shapes") or {}
    if not lora_shapes or not base_shapes:
        return False, "missing tensor shape metadata"

    pairs: Dict[str, Dict[str, Tuple[int, ...]]] = {}
    for name, dims in lora_shapes.items():
        if name.endswith(".lora_a"):
            pairs.setdefault(name[:-7], {})["a"] = dims
        elif name.endswith(".lora_b"):
            pairs.setdefault(name[:-7], {})["b"] = dims

    if not pairs:
        return False, "no .lora_a/.lora_b tensors found"

    for target, ab in pairs.items():
        if target not in base_shapes:
            return False, f"missing base tensor {target!r}"
        base_dims = base_shapes[target]
        if len(base_dims) < 2:
            return False, f"non-matrix base tensor {target!r}: {base_dims}"
        a_dims = ab.get("a")
        b_dims = ab.get("b")
        if a_dims is None or b_dims is None:
            return False, f"incomplete LoRA pair for {target!r}"
        if len(a_dims) < 2 or len(b_dims) < 2:
            return False, f"invalid LoRA rank dims for {target!r}"
        if a_dims[0] != base_dims[0]:
            return False, f"input dim mismatch on {target!r}: lora_a={a_dims}, base={base_dims}"
        if b_dims[1] != base_dims[1]:
            return False, f"output dim mismatch on {target!r}: lora_b={b_dims}, base={base_dims}"
        if a_dims[1] != b_dims[0]:
            return False, f"rank mismatch on {target!r}: lora_a={a_dims}, lora_b={b_dims}"
        if a_dims[2:] != base_dims[2:] or b_dims[2:] != base_dims[2:]:
            return False, f"extra dim mismatch on {target!r}: a={a_dims}, b={b_dims}, base={base_dims}"

    return True, "ok"


def _iter_gguf_candidates(roots: Iterable[Path], max_depth: int = 2) -> Iterable[Path]:
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*.gguf")):
            yield p
        if max_depth >= 1:
            for sub in sorted(root.iterdir()):
                if sub.is_dir() and not sub.name.startswith("."):
                    for p in sorted(sub.glob("*.gguf")):
                        yield p
                    if max_depth >= 2:
                        for sub2 in sorted(sub.iterdir()):
                            if sub2.is_dir() and not sub2.name.startswith("."):
                                for p in sorted(sub2.glob("*.gguf")):
                                    yield p


def discover_local_loras(
    extra_dirs: Optional[List[str | Path]] = None,
    *,
    base_model_path: Optional[str | Path] = None,
    architecture: Optional[str] = None,
    max_adapters: int = DEFAULT_MAX_LORAS,
) -> List[Dict[str, Any]]:
    """Discover local GGUF LoRA adapters verified by GGUF metadata (and base tensor shapes when provided).

    Priority order: caller ``extra_dirs`` -> ``ARGUS_LORA_DIRS`` -> ARGUS standard local dirs.
    Deduplicates by canonical filename stem (earlier directory wins) and sorts KAT adapters first.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    roots: List[Path] = [Path(d).expanduser() for d in (extra_dirs or []) if d]
    roots.extend(_split_env_dirs("ARGUS_LORA_DIRS"))
    roots.extend([
        repo_root / "scratch" / "models" / "loras",
        repo_root / "scratch" / "models" / "gemma4-kat-v1",
        repo_root / "scratch" / "models",
        Path.home() / ".argus_runtime" / "loras",
        Path.home() / "models" / "loras",
    ])

    seen_paths: set[Path] = set()
    seen_stems: set[str] = set()
    found: List[Dict[str, Any]] = []

    for p in _iter_gguf_candidates(roots, max_depth=2):
        try:
            rp = p.resolve()
            sz = rp.stat().st_size
        except OSError:
            continue
        if rp in seen_paths or sz < 64 * 1024 or sz > 1024 * 1024 * 1024:
            continue
        seen_paths.add(rp)

        stem_key = rp.stem.lower()
        if stem_key in seen_stems:
            continue

        layout = inspect_gguf_layout(str(rp))
        if not layout or not layout.get("is_lora"):
            continue
        arch = str(layout.get("architecture") or "")
        if architecture and arch != architecture:
            continue
        if base_model_path:
            ok, _ = verify_lora_compatibility(rp, base_model_path)
            if not ok:
                continue

        seen_stems.add(stem_key)
        found.append({
            "name": rp.stem,
            "path": str(rp),
            "architecture": arch,
            "size_mib": round(sz / 1048576.0, 1),
        })

    def _sort_key(item: Dict[str, Any]) -> Tuple[int, str]:
        low = item["name"].lower()
        return (0 if "kat" in low else 1, low)

    found.sort(key=_sort_key)
    return found[: max(1, int(max_adapters))] if max_adapters > 0 else found


def estimate_lora_vram_mib(lora_paths: Iterable[str | Path]) -> float:
    """Estimate total VRAM footprint of loaded LoRA adapters (file bytes + small runtime overhead)."""
    total = 0.0
    count = 0
    for p in lora_paths:
        if not p:
            continue
        try:
            total += os.path.getsize(str(p)) / 1048576.0
            count += 1
        except OSError:
            continue
    return (total + DEFAULT_LORA_VRAM_OVERHEAD_MIB) if count > 0 else 0.0


def plan_multi_lora_scales(
    base_model_path: Optional[str | Path],
    *,
    free_vram_mib: Optional[float] = None,
    num_ctx: int = 32768,
    kv_cache_type: str = "q4_0",
    configured_lora_scales: Optional[List[Any]] = None,
    configured_lora_paths: Optional[List[str]] = None,
    extra_dirs: Optional[List[str | Path]] = None,
    max_adapters: int = DEFAULT_MAX_LORAS,
    vram_reserve_mib: float = 512.0,
) -> List[Tuple[str, float]]:
    """Plan compatible ``(lora_path, scale)`` pairs with config precedence and VRAM gating.

    - Explicit config (``configured_lora_scales`` or ``configured_lora_paths``) overrides
      auto-discovery, still validating compatibility against ``base_model_path``.
    - Auto-discovery loads up to ``max_adapters`` (default 4) verified adapters with KAT active
      (``1.0``) and remaining specialists on standby (``0.0``).
    - When ``free_vram_mib`` is provided, caps standby adapters so VRAM stays within budget.
    """
    if not base_model_path or not os.path.isfile(str(base_model_path)):
        return []

    candidates: List[Tuple[str, float]] = []
    if configured_lora_scales:
        for entry in configured_lora_scales:
            path_val: Optional[str] = None
            scale_val: float = 0.0
            if isinstance(entry, dict):
                path_val = str(entry.get("path") or "")
                scale_val = float(entry.get("scale", 0.0))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                path_val = str(entry[0] or "")
                scale_val = float(entry[1])
            if not path_val or not os.path.isfile(path_val):
                continue
            ok, _ = verify_lora_compatibility(path_val, base_model_path)
            if ok:
                candidates.append((str(Path(path_val).resolve()), scale_val))
    elif configured_lora_paths:
        for idx, raw_p in enumerate(configured_lora_paths):
            if not raw_p or not os.path.isfile(raw_p):
                continue
            ok, _ = verify_lora_compatibility(raw_p, base_model_path)
            if ok:
                candidates.append((str(Path(raw_p).resolve()), 1.0 if idx == 0 else 0.0))
    else:
        discovered = discover_local_loras(
            extra_dirs=extra_dirs,
            base_model_path=base_model_path,
            max_adapters=max_adapters,
        )
        has_kat = any("kat" in item["name"].lower() for item in discovered)
        kat_assigned = False
        for idx, item in enumerate(discovered):
            is_kat = "kat" in item["name"].lower()
            if has_kat:
                scale = 1.0 if (is_kat and not kat_assigned) else 0.0
                if is_kat:
                    kat_assigned = True
            else:
                scale = 1.0 if idx == 0 else 0.0
            candidates.append((item["path"], scale))

    candidates = candidates[: max(0, int(max_adapters))]
    if not candidates or free_vram_mib is None:
        return candidates

    layout = inspect_gguf_layout(str(base_model_path))
    base_total_mib = _base_vram_usage_mib(
        layout,
        num_ctx=num_ctx,
        kv_cache_type=kv_cache_type,
        vram_reserve_mib=vram_reserve_mib,
        prefer_p3_prefill=True,
    ) if layout else float(vram_reserve_mib)
    budget_mib = max(0.0, float(free_vram_mib) - base_total_mib)

    selected: List[Tuple[str, float]] = []
    used_mib = DEFAULT_LORA_VRAM_OVERHEAD_MIB
    for path_val, scale in candidates:
        try:
            sz_mib = os.path.getsize(path_val) / 1048576.0
        except OSError:
            continue
        if used_mib + sz_mib > budget_mib:
            break
        selected.append((path_val, scale))
        used_mib += sz_mib
    return selected

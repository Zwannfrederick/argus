"""Python <-> Rust golden parity tests (CPU-only, zero GPU contact).

Verifies bit-for-bit / <0.01 MiB parity between the legacy Python reference
implementation and the new Rust `argus-core` / `argus-cli` binaries before
retiring the obsolete Python control plane.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path
from typing import Any, List

import pytest

from argus_cache.adapters.llama_server import (
    inspect_gguf_layout,
    plan_vram_budget,
    verify_lora_compatibility,
)

REPO = Path(__file__).resolve().parent.parent
ARGUS_BIN = REPO / "rust" / "target" / "debug" / "argus"


def _require_rust_bin() -> Path:
    if not ARGUS_BIN.is_file():
        pytest.skip(f"Rust binary not built yet at {ARGUS_BIN}")
    return ARGUS_BIN


def _run_argus(*args: str) -> dict[str, Any]:
    bin_path = _require_rust_bin()
    res = subprocess.run(
        [str(bin_path), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(res.stdout)


def _write_gguf(
    path: Path,
    kv_entries: List[tuple[str, int, Any]],
    tensors: List[tuple[str, tuple[int, ...], int, int]],
    total_bytes: int,
) -> None:
    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries)))
    for key, vt, val in kv_entries:
        buf.extend(_s(key))
        buf.extend(struct.pack("<I", vt))
        if vt == 8:
            buf.extend(_s(str(val)))
        elif vt == 4:
            buf.extend(struct.pack("<I", int(val)))
        elif vt == 9:
            et, items = val
            buf.extend(struct.pack("<IQ", et, len(items)))
            fmt = {4: "<I", 7: "<?"}[et]
            for it in items:
                buf.extend(struct.pack(fmt, it))
        else:
            raise ValueError(f"unsupported vt={vt}")

    for name, dims, ttype, off in tensors:
        buf.extend(_s(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", int(ttype), int(off)))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(buf)
        if total_bytes > len(buf):
            f.truncate(total_bytes)


def _make_gemma4_q40(tmp_path: Path) -> Path:
    gguf = tmp_path / "gemma4-26b-q4_0.gguf"
    swa = [True, True, True, True, True, False] * 5
    kvh = [8, 8, 8, 8, 8, 2] * 5
    kv = [
        ("general.architecture", 8, "gemma4"),
        ("general.type", 8, "model"),
        ("gemma4.block_count", 4, 30),
        ("gemma4.attention.head_count_kv", 9, (4, kvh)),
        ("gemma4.attention.sliding_window_pattern", 9, (7, swa)),
        ("gemma4.attention.sliding_window", 4, 1024),
        ("gemma4.attention.key_length", 4, 512),
        ("gemma4.attention.value_length", 4, 512),
        ("gemma4.attention.key_length_swa", 4, 256),
        ("gemma4.attention.value_length_swa", 4, 256),
        ("gemma4.expert_count", 4, 128),
        ("gemma4.expert_used_count", 4, 8),
    ]
    tensors = [
        ("token_embd.weight", (2816, 262144), 2, 0),
        ("blk.0.attn_q.weight", (2816, 4096), 2, 577 * 1048576),
    ]
    off = 1504 * 1048576
    for il in range(30):
        tensors.append((f"blk.{il}.ffn_gate_exps.weight", (2816, 704, 128), 2, off))
        off += 408 * 1048576
    _write_gguf(gguf, kv, tensors, total_bytes=off + 1048576)
    return gguf


def _make_inkling2_loop(tmp_path: Path) -> Path:
    gguf = tmp_path / "inkling2-loop.gguf"
    swa = [True, True, True, True, True, False] * 2
    kv = [
        ("general.architecture", 8, "inkling2_loop"),
        ("general.type", 8, "model"),
        ("inkling2_loop.block_count", 4, 12),
        ("inkling2_loop.loop.start", 4, 3),
        ("inkling2_loop.loop.end", 4, 9),
        ("inkling2_loop.loop.count", 4, 3),
        ("inkling2_loop.attention.head_count_kv", 4, 8),
        ("inkling2_loop.attention.key_length", 4, 128),
        ("inkling2_loop.attention.value_length", 4, 128),
        ("inkling2_loop.attention.sliding_window", 4, 1024),
        ("inkling2_loop.attention.sliding_window_pattern", 9, (7, swa)),
    ]
    tensors = [
        ("token_embd.weight", (2048, 32000), 12, 0),
        ("blk.0.attn_q.weight", (2048, 2048), 12, 200 * 1048576),
        ("output.weight", (2048, 32000), 12, 400 * 1048576),
    ]
    off = 600 * 1048576
    for il in range(12):
        tensors.append((f"blk.{il}.ffn_gate_exps.weight", (2048, 512, 64), 12, off))
        off += 500 * 1048576
    _write_gguf(gguf, kv, tensors, total_bytes=off + 1048576)
    return gguf


def test_gguf_layout_parity_synthetic(tmp_path: Path):
    for model_path in (_make_gemma4_q40(tmp_path), _make_inkling2_loop(tmp_path)):
        py = inspect_gguf_layout(str(model_path), include_tensor_shapes=True)
        rs = _run_argus("inspect", str(model_path), "--shapes", "--json")

        for exact_key in (
            "architecture",
            "is_lora",
            "block_count",
            "has_mtp",
            "has_output_weight",
            "moe_q4_0",
            "kv_elems_per_token",
            "swa_kv_elems_fixed",
            "sliding_window",
            "loop_start",
            "loop_end",
            "loop_count",
            "layer_exec_weights",
            "expert_count",
            "expert_used_count",
        ):
            assert rs[exact_key] == py[exact_key], f"{model_path.name} mismatch on {exact_key}: rs={rs[exact_key]} py={py[exact_key]}"

        for float_key in ("moe_total_mib", "non_moe_mib", "gpu_non_moe_mib", "p3_arena_mib"):
            assert abs(rs[float_key] - py[float_key]) < 0.01, f"{model_path.name} mismatch on {float_key}"

        assert len(rs["moe_layers_mib"]) == len(py["moe_layers_mib"])
        for a, b in zip(rs["moe_layers_mib"], py["moe_layers_mib"]):
            assert abs(a - b) < 0.01

        py_shapes = {k: list(v) for k, v in py["tensor_shapes"].items()}
        assert rs["tensor_shapes"] == py_shapes


@pytest.mark.parametrize("profile", ["balanced", "decode", "prefill", "coexist"])
@pytest.mark.parametrize(
    "free_vram,free_ram",
    [(2400.0, 25000.0), (3754.0, 25000.0), (3754.0, 10000.0)],
)
def test_vram_budget_planner_parity_matrix(
    tmp_path: Path, profile: str, free_vram: float, free_ram: float
):
    model = _make_gemma4_q40(tmp_path)
    py_plan = plan_vram_budget(
        str(model),
        free_vram_mib=free_vram,
        free_ram_mib=free_ram,
        num_ctx=32768,
        kv_cache_type="q4_0",
        profile=profile,
    ).to_dict()

    rs_out = _run_argus(
        "--runtime-dir",
        str(tmp_path / "rt"),
        "plan",
        "--model",
        str(model),
        "--vram-profile",
        profile,
        "--free-vram-mib",
        str(free_vram),
        "--free-ram-mib",
        str(free_ram),
        "--num-ctx",
        "32768",
        "--kv-cache-type",
        "q4_0",
        "--json",
    )
    rs_plan = rs_out["budget"]

    for key in (
        "profile",
        "n_cpu_moe",
        "tensor_overrides",
        "gpu_moe_layers",
        "total_moe_layers",
        "kv_offload",
        "p3_buffers",
        "load_mode",
        "no_host",
        "vram_reserve_mib",
        "base_vram_mib",
        "estimated_idle_vram_mib",
        "estimated_peak_prefill_vram_mib",
        "remaining_idle_vram_mib",
        "remaining_prefill_vram_mib",
    ):
        assert rs_plan[key] == py_plan[key], (
            f"profile={profile} vram={free_vram} ram={free_ram} mismatch on {key}: "
            f"rs={rs_plan[key]} != py={py_plan[key]}"
        )


def test_lora_compatibility_parity(tmp_path: Path):
    base = _make_gemma4_q40(tmp_path)
    good = tmp_path / "good_lora.gguf"
    _write_gguf(
        good,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")],
        [("blk.0.attn_q.weight.lora_a", (2816, 16), 0, 0), ("blk.0.attn_q.weight.lora_b", (16, 4096), 0, 4096)],
        total_bytes=128 * 1024,
    )
    bad_dim = tmp_path / "bad_dim_lora.gguf"
    _write_gguf(
        bad_dim,
        [("general.architecture", 8, "gemma4"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")],
        [("blk.0.attn_q.weight.lora_a", (2560, 16), 0, 0), ("blk.0.attn_q.weight.lora_b", (16, 4096), 0, 4096)],
        total_bytes=128 * 1024,
    )

    for cand in (good, bad_dim):
        py_ok, _ = verify_lora_compatibility(cand, base)
        rs = _run_argus("inspect", str(cand), "--base-model", str(base), "--json")
        assert rs["lora_compatibility"]["compatible"] == py_ok


def test_real_local_gguf_header_parity_if_present():
    models_dir = REPO / "scratch" / "models"
    if not models_dir.is_dir():
        pytest.skip("no local scratch/models directory")
    ggufs = [
        p
        for p in sorted(models_dir.glob("*.gguf"))
        if p.is_file()
        and not p.name.lower().startswith(("mmproj-", "mtp-", "dspark-", "dflash-"))
        and os.path.getsize(p) > 100 * 1024 * 1024
    ][:3]
    if not ggufs:
        pytest.skip("no local GGUF models found")
    for mp in ggufs:
        py = inspect_gguf_layout(str(mp))
        rs = _run_argus("inspect", str(mp), "--json")
        assert rs["architecture"] == py["architecture"]
        assert rs["block_count"] == py["block_count"]
        assert rs["moe_q4_0"] == py["moe_q4_0"]
        assert rs["has_output_weight"] == py["has_output_weight"]
        assert abs(rs["gpu_non_moe_mib"] - py["gpu_non_moe_mib"]) < 0.01
        assert abs(rs["moe_total_mib"] - py["moe_total_mib"]) < 0.01
        assert abs(rs["p3_arena_mib"] - py["p3_arena_mib"]) < 0.01
        assert rs["kv_elems_per_token"] == py["kv_elems_per_token"]
        assert rs["swa_kv_elems_fixed"] == py["swa_kv_elems_fixed"]

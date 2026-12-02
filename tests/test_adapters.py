"""llama-server launch planning: command line, GGUF inspection, MoE offload and KV choices."""

import os
import sys

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from argus_cache.adapters.llama_server import (
    DEFAULT_LLAMA_SERVER_CTX,
    inspect_gguf_layout,
    llama_server_command,
    plan_moe_offload,
    plan_moe_placement,
    sanitize_spec_type,
)

# ── llama-server launch configuration ───────────────────────────────────────


def test_llama_server_command_keeps_experts_on_cpu():
    """--cpu-moe is the single largest lever on a small GPU, so it is not optional.

    Measured on an RTX 3050 Ti (4 GB) with qwen3.6-35b-a3b at 32k: 12.09 tok/s
    without it, 19.14 tok/s with it. A mixture-of-experts model activates 8 of
    256 experts per token, so pinning the experts to CPU frees VRAM for the
    attention weights and the KV cache, which is what actually needs to be
    resident.
    """
    cmd = llama_server_command(model_path="/m.gguf", port=8080)

    assert "--cpu-moe" in cmd


def test_llama_server_command_requests_a_quantized_kv_cache():
    """A quantized KV cache is what keeps long context inside VRAM.

    Throughput is governed by whether the cache fits on the device: roughly
    18 tok/s while it does and 8.8 tok/s once it spills to host memory. q4_0
    moved the ceiling from 96k to 160k without costing throughput.
    """
    cmd = llama_server_command(model_path="/m.gguf", port=8080)

    assert "-ctk" in cmd and "-ctv" in cmd
    assert cmd[cmd.index("-ctk") + 1] == "q4_0"
    assert cmd[cmd.index("-ctv") + 1] == "q4_0"
    # llama.cpp requires flash attention for a quantized KV cache; without it
    # the request is silently ineffective.
    assert "-fa" in cmd


def test_llama_server_command_carries_model_and_port():
    cmd = llama_server_command(model_path="/models/q.gguf", port=9099)

    assert cmd[cmd.index("--model") + 1] == "/models/q.gguf"
    assert cmd[cmd.index("--port") + 1] == "9099"


def test_llama_server_context_is_configurable():
    cmd = llama_server_command(model_path="/m.gguf", port=8080, num_ctx=32768)

    assert cmd[cmd.index("-c") + 1] == "32768"


def test_llama_server_command_rejects_unsupported_kv_type():
    with pytest.raises(ValueError, match="kv_cache_type"):
        llama_server_command(model_path="/m.gguf", port=8080, kv_cache_type="q3_k")


def test_llama_server_accepts_iq4_nl_kv():
    """iq4_nl measured 224k of context in 4 GB of VRAM at 16.64 tok/s where q4_0
    could not load past 160k, so the KV vocabulary must accept it."""
    cmd = llama_server_command(model_path="/m.gguf", port=8080, kv_cache_type="iq4_nl")

    assert cmd[cmd.index("-ctk") + 1] == "iq4_nl"


def test_default_context_leaves_vram_headroom():
    """The shipped context must load reliably, not sit on the VRAM cliff.

    Measured on the 4 GB RTX 3050 Ti with ``--cpu-moe`` and a q4_0 KV cache
    (usable VRAM 3770 MiB):

    ======  =========  ===========================
    ctx     VRAM       outcome
    ======  =========  ===========================
    262144  --         OOM (needs 969 MiB more)
    196608  --         OOM (needs 777 MiB more)
    163840  3696 MiB   98% -- loaded once, aborted
                       once in CUDA on the retry
    131072  3420 MiB   91% -- loaded 2/2
    ======  =========  ===========================

    163840 fits arithmetically and still fails intermittently: at 98% the
    allocation outcome depends on driver overhead and fragmentation rather
    than on anything the caller controls. A default that OOMs some of the time
    is worse than a smaller one that always works, so the shipped value keeps
    real headroom.
    """
    assert DEFAULT_LLAMA_SERVER_CTX <= 131072


def test_llama_server_command_supports_speculative_types():
    cmd = llama_server_command(
        model_path="/m.gguf",
        port=8080,
        spec_type="draft-mtp,ngram-mod",
        spec_draft_n_max=3,
    )
    assert "--spec-type" in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp,ngram-mod"
    assert "--spec-draft-n-max" in cmd
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "3"


def test_llama_server_command_supports_draft_model():
    cmd = llama_server_command(
        model_path="/m.gguf",
        port=8080,
        spec_type="draft-simple",
        draft_model="/draft.gguf",
    )
    assert "--spec-type" in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "draft-simple"
    assert "--spec-draft-model" in cmd
    assert cmd[cmd.index("--spec-draft-model") + 1] == "/draft.gguf"


def test_jinja_stays_on_when_the_bundled_web_page_is_off():
    """Tool calling needs the chat template; it used to share a flag with the web page."""
    cmd = llama_server_command(model_path="/m.gguf", port=8080, webui=False)
    assert "--jinja" in cmd
    assert "--no-webui" in cmd


def test_llama_server_command_supports_partial_gpu_moe_and_webui():
    cmd = llama_server_command(
        model_path="/m.gguf",
        port=8080,
        n_cpu_moe=38,
        threads=4,
        threads_batch=6,
        webui=True,
    )
    assert "--cpu-moe" not in cmd
    assert cmd[cmd.index("-ncmoe") + 1] == "38"
    assert cmd[cmd.index("-t") + 1] == "4"
    assert cmd[cmd.index("-tb") + 1] == "6"
    assert "--no-webui" not in cmd
    assert "--jinja" in cmd


def _write_fake_gguf(path, *, has_mtp: bool = False) -> None:
    import struct

    def s(text: str) -> bytes:
        b = text.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    tensors = [
        ("token_embd.weight", 0),
        ("blk.0.ffn_gate_exps.weight", 1500 * 1048576),
        ("blk.1.ffn_gate_exps.weight", 1900 * 1048576),
    ]
    if has_mtp:
        tensors.append(("blk.2.nextn.eh_proj.weight", 2300 * 1048576))

    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 2))
    buf += s("general.architecture") + struct.pack("<I", 8) + s("qwen35moe")
    buf += s("qwen35moe.block_count") + struct.pack("<II", 4, 2)
    for name, off in tensors:
        buf += s(name) + struct.pack("<IQIQ", 1, 1024, 0, off)
    with open(path, "wb") as f:
        f.write(buf)
        f.truncate(2400 * 1048576)


def test_gguf_inspection_and_mtp_sanitizer_and_moe_planner(tmp_path):
    no_mtp = tmp_path / "heretic.gguf"
    _write_fake_gguf(no_mtp, has_mtp=False)

    layout = inspect_gguf_layout(str(no_mtp))
    assert layout["architecture"] == "qwen35moe"
    assert layout["block_count"] == 2
    assert layout["has_mtp"] is False
    assert sanitize_spec_type("draft-mtp,ngram-mod", str(no_mtp)) == "ngram-mod"
    assert sanitize_spec_type("draft-mtp", str(no_mtp)) is None

    # Tight VRAM keeps all 2 MoE layers on CPU; roomy VRAM moves trailing layer(s) to GPU.
    assert plan_moe_offload(str(no_mtp), free_vram_mib=2600.0, num_ctx=32768) == 2
    assert plan_moe_offload(str(no_mtp), free_vram_mib=3650.0, num_ctx=32768) == 1

    with_mtp = tmp_path / "mtp.gguf"
    _write_fake_gguf(with_mtp, has_mtp=True)
    assert sanitize_spec_type("draft-mtp,ngram-mod", str(with_mtp)) == "draft-mtp,ngram-mod"




def test_vision_projector_is_passed_only_when_configured():
    """Seeing screenshots needs the model's mmproj; without one the server stays text-only."""
    plain = llama_server_command(model_path="/m.gguf", port=8080)
    assert "--mmproj" not in plain
    vision = llama_server_command(model_path="/m.gguf", port=8080, mmproj="/p.gguf")
    assert vision[vision.index("--mmproj") + 1] == "/p.gguf"


def _write_gguf_with_kv(path, *, kv_entries, tensors, file_size_mib: int) -> None:
    import struct

    def s(text: str) -> bytes:
        b = text.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries)))
    for key, vtype, val in kv_entries:
        buf += s(key) + struct.pack("<I", vtype)
        if vtype == 8:
            buf += s(val)
        elif vtype == 4:
            buf += struct.pack("<I", val)
        elif vtype == 9:
            elem_type, items = val
            buf += struct.pack("<IQ", elem_type, len(items))
            fmt = {4: "<I", 7: "<?"}[elem_type]
            for it in items:
                buf += struct.pack(fmt, it)
    for name, off in tensors:
        buf += s(name) + struct.pack("<IQIQ", 1, 1024, 0, off)
    with open(path, "wb") as f:
        f.write(buf)
        f.truncate(file_size_mib * 1048576)


def test_inspect_gguf_layout_handles_gemma4_swa_arrays(tmp_path):
    """Gemma 4 stores per-layer head_count_kv and sliding_window_pattern as GGUF arrays."""
    gguf = tmp_path / "gemma4-fake.gguf"
    # 6 layers: 5 SWA (8 KV heads, dim 256) + 1 Full (2 KV heads, dim 512)
    swa_pattern = [True, True, True, True, True, False]
    kv_heads = [8, 8, 8, 8, 8, 2]
    tensors = [("token_embd.weight", 0), ("blk.0.attn_q.weight", 200 * 1048576)]
    off = 400 * 1048576
    for il in range(6):
        tensors.append((f"blk.{il}.ffn_gate_exps.weight", off))
        off += 400 * 1048576
    _write_gguf_with_kv(
        gguf,
        kv_entries=[
            ("general.architecture", 8, "gemma4"),
            ("gemma4.block_count", 4, 6),
            ("gemma4.attention.head_count_kv", 9, (4, kv_heads)),
            ("gemma4.attention.sliding_window_pattern", 9, (7, swa_pattern)),
            ("gemma4.attention.sliding_window", 4, 1024),
            ("gemma4.attention.key_length", 4, 512),
            ("gemma4.attention.value_length", 4, 512),
            ("gemma4.attention.key_length_swa", 4, 256),
            ("gemma4.attention.value_length_swa", 4, 256),
        ],
        tensors=tensors,
        file_size_mib=off // 1048576 + 10,
    )
    layout = inspect_gguf_layout(str(gguf))
    # Only the 1 full-attention layer grows with num_ctx: 2 * (512 + 512) = 2048 elems/tok.
    assert layout["kv_elems_per_token"] == 2048
    # The 5 SWA layers have fixed window 1024: 5 * 1024 * 8 * (256 + 256) = 20,971,520 elems.
    assert layout["swa_kv_elems_fixed"] == 5 * 1024 * 8 * 512
    assert layout["loop_count"] == 1


def test_looped_moe_inkling2_pins_hot_loop_core_layers_to_gpu(tmp_path):
    """On looped MoE (Inkling 2 Mini), spare VRAM must pin 3x loop-core layers, not 1x coda layers."""
    gguf = tmp_path / "inkling2-mini-fake.gguf"
    # 12 physical layers: prelude 0..2, loop core 3..8 (3x), coda 9..11; 5:1 SWA pattern (2 full physical).
    swa_pattern = [True, True, True, True, True, False, True, True, True, True, True, False]
    tensors = [("token_embd.weight", 0), ("blk.0.attn_q.weight", 200 * 1048576)]
    off = 600 * 1048576
    for il in range(12):
        tensors.append((f"blk.{il}.ffn_gate_exps.weight", off))
        off += 500 * 1048576
    _write_gguf_with_kv(
        gguf,
        kv_entries=[
            ("general.architecture", 8, "inkling2_loop"),
            ("inkling2_loop.block_count", 4, 12),
            ("inkling2_loop.loop.start", 4, 3),
            ("inkling2_loop.loop.end", 4, 9),
            ("inkling2_loop.loop.count", 4, 3),
            ("inkling2_loop.attention.head_count_kv", 4, 8),
            ("inkling2_loop.attention.key_length", 4, 128),
            ("inkling2_loop.attention.value_length", 4, 128),
            ("inkling2_loop.attention.sliding_window", 4, 1024),
            ("inkling2_loop.attention.sliding_window_pattern", 9, (7, swa_pattern)),
            ("inkling2_loop.expert_count", 4, 128),
            ("inkling2_loop.expert_used_count", 4, 8),
        ],
        tensors=tensors,
        file_size_mib=off // 1048576 + 10,
    )
    layout = inspect_gguf_layout(str(gguf))
    assert layout["architecture"] == "inkling2_loop"
    assert layout["loop_count"] == 3
    assert layout["loop_start"] == 3 and layout["loop_end"] == 9
    assert layout["layer_exec_weights"] == [1, 1, 1, 3, 3, 3, 3, 3, 3, 1, 1, 1]
    # Layer 5 (in loop core, 3x) + layer 11 (coda, 1x) => 4 full-attention passes total!
    assert layout["kv_elems_per_token"] == 4 * 8 * 256
    # 20 SWA passes across prelude(3) + core(5*3=15) + coda(2)
    assert layout["swa_kv_elems_fixed"] == 20 * 1024 * 8 * 256

    # Give enough VRAM for base (~1950 MiB) + 2 MoE layers (~1000 MiB) => should pin loop layers 3 & 4 on GPU!
    n_cpu, overrides = plan_moe_placement(str(gguf), free_vram_mib=3200.0, num_ctx=32768)
    assert n_cpu == 0
    assert len(overrides) == 1
    ov = overrides[0]
    assert ov.endswith("=CPU")
    # Layers 3 and 4 (loop core) are NOT in the CPU override => they stay on GPU!
    assert "3|" not in ov and "|3|" not in ov and "(3|" not in ov
    assert "4|" not in ov and "|4|" not in ov
    # Coda layer 11 (1x) IS on CPU because loop-core layers have 3x ROI!
    assert "|11)" in ov

    cmd = llama_server_command(model_path=str(gguf), port=8080, n_cpu_moe=n_cpu, tensor_overrides=overrides)
    assert "--cpu-moe" not in cmd
    assert "-ncmoe" not in cmd
    assert cmd[cmd.index("-ot") + 1] == ov

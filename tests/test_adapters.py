"""Runtime adapter tests.

vLLM is not assumed to be installed. The adapters take an
injected transport / resolve their targets by dotted path, so their lifecycle,
failure handling, and rollback behavior are testable against fakes — which is
what most of these tests exercise. Tests that need the real runtime skip.

The property that matters most here: an adapter failure must never leave the
runtime half-patched or ARGUS's state disturbed.
"""

import os
import sys
import types

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from argus_cache.adapters.llama_server import (
    DEFAULT_LLAMA_SERVER_CTX,
    inspect_gguf_layout,
    llama_server_command,
    plan_moe_offload,
    sanitize_spec_type,
)
from argus_cache.adapters import (
    AdapterError,
    AdapterState,
    RuntimeKind,
    get_adapter,
    list_adapters,
)
from argus_cache.adapters.vllm import (
    PROBED_VLLM_VERSIONS,
    SUPPORTED_VLLM_RANGE,
    VLLMAdapter,
    inject_argus_to_vllm,
)


# ── registry ────────────────────────────────────────────────────────────────


def test_adapter_registry_lists_runtimes():
    assert list_adapters() == ["vllm"]


def test_unknown_adapter_raises():
    with pytest.raises(AdapterError, match="unknown runtime adapter"):
        get_adapter("sglang")


def test_adapters_declare_honest_capabilities():
    assert get_adapter("vllm").capabilities.kind is RuntimeKind.IN_PROCESS
    assert get_adapter("vllm").capabilities.manages_kv_cache is False


# ── vLLM ────────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_vllm(monkeypatch):
    """Install a minimal fake vLLM package for the compatibility probe."""
    vllm = types.ModuleType("vllm")
    vllm.__version__ = "0.9.0"
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    return vllm


def test_legacy_injection_helper_refuses_with_an_explanation():
    """The old block_tables division was incorrect; it must not silently run."""
    with pytest.raises(AdapterError, match="block-table"):
        inject_argus_to_vllm()


def test_vllm_missing_is_reported_clearly(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    adapter = VLLMAdapter(cache_factory=lambda: object())

    with pytest.raises(AdapterError, match="not installed"):
        adapter.initialize()


def test_vllm_has_no_guessed_supported_range():
    assert SUPPORTED_VLLM_RANGE == ()
    assert "0.27.1" in PROBED_VLLM_VERSIONS


def test_vllm_probe_refuses_false_forward_hook_integration(fake_vllm):
    adapter = VLLMAdapter(cache_factory=lambda: object())

    with pytest.raises(AdapterError, match="KVConnectorBase_V1"):
        adapter.initialize()
    assert adapter.state is AdapterState.FAILED
    assert adapter.vllm_version == "0.9.0"
    assert adapter.is_fully_restored()
    assert adapter.cache is None


def test_vllm_unsafe_override_cannot_reenable_noop_patch(fake_vllm):
    adapter = VLLMAdapter(cache_factory=lambda: object(), strict_version=False)
    with pytest.raises(AdapterError, match="activation is refused"):
        adapter.activate()
    assert adapter.is_fully_restored()


def test_vllm_probe_never_constructs_an_argus_cache(fake_vllm):
    calls = []
    adapter = VLLMAdapter(cache_factory=lambda: calls.append("constructed"))
    with pytest.raises(AdapterError):
        adapter.initialize()
    assert calls == []


def test_vllm_telemetry_never_claims_cache_ownership(fake_vllm):
    adapter = VLLMAdapter()
    with pytest.raises(AdapterError):
        adapter.initialize()
    assert adapter.telemetry() == {
        "runtime": "vllm",
        "vllm_version": "0.9.0",
        "argus_manages_kv_cache": False,
        "integration_available": False,
    }


def test_vllm_failed_probe_can_be_shutdown_idempotently(fake_vllm):
    adapter = VLLMAdapter()
    with pytest.raises(AdapterError):
        adapter.initialize()
    adapter.shutdown()
    adapter.shutdown()
    assert adapter.state is AdapterState.SHUTDOWN
    assert adapter.is_fully_restored()


def test_vllm_target_paths_are_never_monkey_patched(fake_vllm):
    sentinel = type("Attention", (), {"forward": lambda self: "native"})
    original = sentinel.forward
    adapter = VLLMAdapter(target_modules=["fake.module.Attention"])
    with pytest.raises(AdapterError):
        adapter.initialize()
    assert sentinel.forward is original


def test_vllm_repeated_probes_do_not_mutate_runtime_module(fake_vllm):
    before = dict(vars(fake_vllm))
    for _ in range(5):
        with pytest.raises(AdapterError):
            VLLMAdapter().initialize()
    assert vars(fake_vllm) == before


# ── live runtimes (skipped unless present) ──────────────────────────────────


@pytest.mark.skipif(
    "vllm" not in sys.modules and not os.environ.get("ARGUS_TEST_VLLM"),
    reason="vLLM not installed (set ARGUS_TEST_VLLM=1 to force)",
)
def test_vllm_live_probe_fails_closed():
    adapter = VLLMAdapter(cache_factory=lambda: object())
    with pytest.raises(AdapterError, match="KVConnectorBase_V1"):
        adapter.initialize()
    assert adapter.vllm_version
    assert adapter.capabilities.manages_kv_cache is False
    assert adapter.is_fully_restored()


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

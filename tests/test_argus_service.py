"""Service configuration resolution.

The waybar module and any other launcher that cannot pass arguments call
``argus_ctl.sh start`` bare. Without a persisted configuration that invocation
silently takes the untuned path -- stock settings instead of the tuned ones -- which
gives up the largest measured speedup (12.09 -> 19.14 tok/s from ``--cpu-moe``)
precisely when a user clicks the button rather than typing a command.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "argus_service",
    Path(__file__).resolve().parent.parent / "scripts" / "argus_service.py",
)
argus_service = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(argus_service)


class _Args:
    """Stand-in for the argparse namespace, with everything unset."""

    def __init__(self, **kwargs):
        self.llama_server_model = None
        self.num_ctx = None
        self.kv_cache_type = None
        self.llama_server_port = None
        self.cwd = None
        for key, value in kwargs.items():
            setattr(self, key, value)


def test_config_supplies_settings_when_no_flags_were_given(tmp_path):
    """A bare `start` picks up the persisted backend, which is what waybar does."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "llama_server_model": "/models/qwen.gguf",
        "num_ctx": 229376,
        "kv_cache_type": "iq4_nl",
    }))

    args = argus_service.apply_config(_Args(), config_path=config)

    assert args.llama_server_model == "/models/qwen.gguf"
    assert args.num_ctx == 229376
    assert args.kv_cache_type == "iq4_nl"


def test_explicit_flags_win_over_the_config(tmp_path):
    """Typing a flag must override the stored value, not be silently ignored."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"num_ctx": 229376, "kv_cache_type": "iq4_nl"}))

    args = argus_service.apply_config(
        _Args(num_ctx=32768, kv_cache_type="q8_0"), config_path=config
    )

    assert args.num_ctx == 32768
    assert args.kv_cache_type == "q8_0"


def test_absent_config_leaves_built_in_defaults(tmp_path):
    """No config is a normal state, not an error."""
    args = argus_service.apply_config(_Args(), config_path=tmp_path / "nope.json")

    assert args.llama_server_model is None
    assert args.num_ctx == argus_service.DEFAULT_LLAMA_SERVER_CTX


def test_unreadable_config_does_not_prevent_startup(tmp_path):
    """A corrupt config must degrade to defaults rather than crash the service.

    This runs from a window-manager click with output discarded, so an
    exception here would look like the button simply not working.
    """
    config = tmp_path / "config.json"
    config.write_text("{ this is not json")

    args = argus_service.apply_config(_Args(), config_path=config)

    assert args.num_ctx == argus_service.DEFAULT_LLAMA_SERVER_CTX


def test_config_rejects_an_unusable_kv_type(tmp_path):
    """A typo in the stored KV type is reported, not carried into llama-server.

    llama.cpp fails late and obscurely on an unknown cache type, so the value
    is checked where it can still be attributed to the config file.
    """
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"kv_cache_type": "q3_k"}))

    with pytest.raises(ValueError, match="kv_cache_type"):
        argus_service.apply_config(_Args(), config_path=config)


def test_get_vram_metrics_skips_nvidia_smi_when_dgpu_is_suspended(tmp_path, monkeypatch):
    """Waybar polling when ARGUS is OFF must not wake an Optimus laptop dGPU from D3cold."""
    power_status = tmp_path / "runtime_status"
    power_status.write_text("suspended\n")
    monkeypatch.setattr(argus_service, "_DGPU_RUNTIME_STATUS", power_status)

    called = False

    def _forbid_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("nvidia-smi should not run while dGPU is suspended")

    monkeypatch.setattr(argus_service.subprocess, "run", _forbid_run)
    metrics = argus_service.get_vram_metrics(allow_wake=False)

    assert called is False
    assert metrics["available"] is False


def test_stop_goes_through_systemd_when_the_units_are_installed(monkeypatch):
    """Killing the PIDs of a systemd-managed stack made systemd restart it at once
    (Restart= saw a dead service, not a user who wanted it off)."""
    calls = []
    monkeypatch.setattr(argus_service, "_systemd_managed", lambda: True)
    monkeypatch.setattr(argus_service.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or argus_service.subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(argus_service.os, "kill", lambda *a: (_ for _ in ()).throw(AssertionError("must not kill PIDs")))

    argus_service.cmd_stop(_Args())

    assert calls == [["systemctl", "--user", "stop", "argus-studio.service", "argus-llm.service", "argus.target"]]


def test_argus_launch_coalesces_p3_prefill_passes(monkeypatch, tmp_path):
    """Each server-side checkpoint split was a full P3 pass (~6 s of expert PCIe traffic).

    Measured 2026-11-09 on the prod config: 997 incremental tokens 13.4 s -> 7.5 s and a
    7K chat turn 22.2 s -> 16.1 s with the same prompt_n per turn (prefix reuse intact).
    """
    monkeypatch.delenv("ARGUS_P3_COALESCE", raising=False)
    binary = tmp_path / "llama-server"
    binary.write_text("")
    monkeypatch.setattr(argus_service, "ARGUS_LLAMA_SERVER", str(binary))
    monkeypatch.setattr(argus_service, "resolve_llama_server_binary", lambda _: str(binary))
    args = argus_service.apply_config(_Args(llama_server_model=str(tmp_path / "m.gguf")),
                                      config_path=tmp_path / "absent.json")

    _, env, _, _ = argus_service.plan_llama_server_launch(args)

    assert env["ARGUS_P3_COALESCE"] == "1"


def test_plan_llama_server_launch_uses_loop_core_pinning_for_inkling2(monkeypatch, tmp_path):
    """Looped MoE (inkling2_loop) gets loop-core GPU pinning via -ot when spare VRAM fits."""
    from tests.test_adapters import _write_gguf_with_kv

    gguf = tmp_path / "inkling2-mini.gguf"
    swa_pattern = [True, True, True, True, True, False] * 2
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
        ],
        tensors=tensors,
        file_size_mib=off // 1048576 + 10,
    )
    binary = tmp_path / "llama-server"
    binary.write_text("")
    monkeypatch.setattr(argus_service, "ARGUS_LLAMA_SERVER", str(binary))
    monkeypatch.setattr(argus_service, "resolve_llama_server_binary", lambda _: str(binary))
    monkeypatch.setattr(
        argus_service,
        "get_vram_metrics",
        lambda **kw: {"available": True, "free_mib": 3200.0, "total_mib": 4096.0, "used_mib": 896.0, "utilization_pct": 21.9, "gpu_name": "RTX 3050 Ti"},
    )
    args = argus_service.apply_config(
        _Args(llama_server_model=str(gguf), num_ctx=32768),
        config_path=tmp_path / "absent.json",
    )

    cmd, _, _, summary = argus_service.plan_llama_server_launch(args)

    assert "-ot" in cmd
    assert "--cpu-moe" not in cmd
    assert "loop-core-gpu" in summary


def test_stop_uses_configured_backend_port(monkeypatch, tmp_path):
    """Non-systemd stop must target args.llama_server_port rather than hardcoded 8080."""
    monkeypatch.setattr(argus_service, "_systemd_managed", lambda: False)
    monkeypatch.setattr(argus_service, "PID_FILE", tmp_path / "gw.pid")
    monkeypatch.setattr(argus_service, "BACKEND_PID_FILE", tmp_path / "be.pid")
    probed = []

    def _answering(port):
        probed.append(port)
        return len(probed) == 1

    fuser_cmds = []
    monkeypatch.setattr(argus_service, "_llama_server_answering", _answering)
    monkeypatch.setattr(argus_service.subprocess, "run", lambda cmd, **kw: fuser_cmds.append(cmd))

    argus_service.cmd_stop(_Args(port=8090, llama_server_port=8085))

    assert probed[0] == 8085
    assert ["fuser", "-k", "-TERM", "8085/tcp"] in fuser_cmds


def test_plan_llama_server_launch_routes_inkling2_to_next_engine_and_accounts_mmproj(monkeypatch, tmp_path):
    """inkling2_loop GGUFs auto-route to ARGUS_NEXT_LLAMA_SERVER with LD_LIBRARY_PATH and mmproj VRAM accounting."""
    from tests.test_adapters import _write_gguf_with_kv

    gguf = tmp_path / "inkling2-mini.gguf"
    swa_pattern = [True, True, True, True, True, False] * 2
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
        ],
        tensors=tensors,
        file_size_mib=off // 1048576 + 10,
    )
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"\0" * (320 * 1048576 // 320))  # 1 MiB placeholder
    v050_bin = tmp_path / "v050" / "llama-server"
    v050_bin.parent.mkdir()
    v050_bin.write_text("")
    v050_bin.chmod(0o755)
    next_bin = tmp_path / "next" / "llama-server"
    next_bin.parent.mkdir()
    next_bin.write_text("")
    next_bin.chmod(0o755)

    monkeypatch.setattr(argus_service, "ARGUS_LLAMA_SERVER", str(v050_bin))
    monkeypatch.setattr(argus_service, "ARGUS_NEXT_LLAMA_SERVER", str(next_bin))
    monkeypatch.setattr(argus_service, "resolve_llama_server_binary", lambda _: str(v050_bin))
    monkeypatch.setattr(
        argus_service,
        "get_vram_metrics",
        lambda **kw: {"available": True, "free_mib": 3500.0, "total_mib": 4096.0, "used_mib": 596.0, "utilization_pct": 14.6, "gpu_name": "RTX 3050 Ti"},
    )
    args = argus_service.apply_config(
        _Args(llama_server_model=str(gguf), num_ctx=32768, mmproj=str(mmproj)),
        config_path=tmp_path / "absent.json",
    )

    cmd, env, load_mode, summary = argus_service.plan_llama_server_launch(args)

    assert cmd[0] == str(next_bin)
    assert str(next_bin.parent) in env["LD_LIBRARY_PATH"]
    assert env["ARGUS_P3_COALESCE"] == "1"
    assert load_mode == "mmap"
    assert "--no-op-offload" in cmd
    assert "-ub" in cmd
    assert "-ot" in cmd
    assert "ARGUS-next CUDA" in summary
    assert "loop-core-gpu" in summary

"""Native libargus checks, driven from pytest.

Needs llama.cpp at the pinned revision with integrations/llama.cpp/argus.patch applied and
built with -DARGUS_CORE_DIR=argus_cache/csrc (see the README), plus small GGUF models:

  ARGUS_LLAMA_CPP_DIR=/path/to/llama.cpp ARGUS_LLAMA_BUILD=build-cuda ARGUS_TEST_CUDA=1 \
  ARGUS_TEST_GGUF=/path/to/stories15M.gguf ARGUS_TEST_QUANT_GGUF=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
    pytest tests/test_native_libargus.py
"""

import json
import os
import socket
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("ARGUS_LLAMA_CPP_DIR", "/nonexistent"))
MODEL = Path(os.environ.get("ARGUS_TEST_GGUF", "/nonexistent"))
QWEN = Path(os.environ.get("ARGUS_TEST_QUANT_GGUF", "/nonexistent"))
BUILD = LLAMA / os.environ.get("ARGUS_LLAMA_BUILD", "build-cpu") / "bin"
CUDA = os.environ.get("ARGUS_TEST_CUDA") == "1"

pytestmark = pytest.mark.skipif(
    not (BUILD / "libllama.so").exists() or not MODEL.exists(),
    reason="set ARGUS_LLAMA_CPP_DIR (patched, built) and ARGUS_TEST_GGUF to run native checks",
)


def _compile(out_dir, source, extra, libraries):
    binary = Path(out_dir) / Path(source).stem
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{LLAMA}/include", f"-I{LLAMA}/ggml/include",
         "-isystem", f"{LLAMA}/ggml/src", f"-I{ROOT}/argus_cache/csrc", str(ROOT / source), *extra,
         f"-L{BUILD}", f"-Wl,-rpath,{BUILD}", *libraries, "-o", str(binary)],
        check=True,
    )
    return binary


@pytest.mark.parametrize("isa", [["-march=native"], []], ids=["simd", "scalar"])
def test_decode_attention_k1_matches_reference_at_every_thread_count(tmp_path, isa):
    binary = _compile(tmp_path, "tests/cpp/test_ggml_decode_attention.cpp",
                      [str(ROOT / "argus_cache/csrc/ggml_decode_attention.cpp"), *isa],
                      ["-lggml-base", "-lggml-cpu", "-lggml"])
    result = subprocess.run([binary], capture_output=True, text=True, timeout=1200, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.count("k1_error=") == 10 and "sinks_k1_err=" in result.stdout and result.stdout.endswith("ok\n")


@pytest.mark.skipif(not CUDA, reason="set ARGUS_TEST_CUDA=1 with CUDA build")
def test_split_attention_gpu_and_k1_parts_match_reference(tmp_path):
    binary = _compile(tmp_path, "tests/cpp/test_ggml_split_attention.cpp", [],
                      ["-lllama", "-lggml-base", "-lggml-cpu", "-lggml-cuda", "-lggml"])
    result = subprocess.run([binary], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.count("identical_to_f16_mirror=1") == 2
    assert result.stdout.count("\nparallel_hea ") == 5
    assert result.stdout.count("parallel_quantized_mirror ") == 2
    assert result.stdout.count("sinks_split ") == 2
    assert result.stdout.count("sinks_parallel_hea ") == 1
    assert result.stdout.count("tier_append") == 4 and result.stdout.endswith("ok\n")


# ── KV tiers end to end ─────────────────────────────────────────────────────

#: Qwen2.5-0.5B: 24 layers, 2 KV heads of 64 dims, so one cell of K and V is
#: 24 * 2 * row_bytes(128 elements). A budget of 600 cells mirrors 512 (whole 256-cell
#: steps) of the 600-token prompt, so decode splits between the mirror and K1.
ROW_BYTES = {"f16": 256, "q8_0": 136, "q4_0": 72}
MODES = {
    "k1": ("0", "ARGUS K1: decode attention on host KV"),
    "mirror": ("268435456", "ARGUS S1: decode attention on the GPU mirror"),
    "split": (None, "ARGUS S1: split decode attention"),
}


@pytest.fixture(scope="module")
def tiers_binary(tmp_path_factory):
    return _compile(tmp_path_factory.mktemp("tiers"), "tests/cpp/test_llama_kv_tiers.cpp", [],
                    ["-lllama", "-lggml-base", "-lggml"])


_CLEAN = {k: v for k, v in os.environ.items() if not k.startswith("ARGUS_")}
_STOCK = {}


def _run_schedule(binary, out, kv_type, env):
    result = subprocess.run([binary, QWEN, kv_type, out, ROOT / "LICENSE"], env=env,
                            capture_output=True, text=True, timeout=900, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    meta = json.loads(result.stdout.strip().splitlines()[-1])
    data = Path(out).read_bytes()
    steps, vocabulary = meta["steps"], meta["vocabulary"]
    assert steps == 22 and len(data) == steps * vocabulary * 4  # prompt, 8, crop batch, 4, other text, 4, slot dirty, 2
    return [struct.unpack_from(f"{vocabulary}f", data, i * vocabulary * 4) for i in range(steps)], result.stderr


def _distance(a, b):
    worst = max(max(abs(x - y) for x, y in zip(s, t)) for s, t in zip(a, b))
    agree = sum(max(range(len(s)), key=s.__getitem__) == max(range(len(t)), key=t.__getitem__) for s, t in zip(a, b))
    return worst, agree


def _stock(binary, tmp_path, kv_type):
    """Stock llama.cpp on host KV with the layers on the GPU, and the same on the CPU: how far
    two stock attention paths already drift on this model is the yardstick for ARGUS."""
    if kv_type not in _STOCK:
        gpu, _ = _run_schedule(binary, tmp_path / "stock-gpu.bin", kv_type, _CLEAN)
        cpu, _ = _run_schedule(binary, tmp_path / "stock-cpu.bin", kv_type, {**_CLEAN, "ARGUS_TEST_GPU_LAYERS": "0"})
        _STOCK[kv_type] = (gpu, _distance(gpu, cpu))
    return _STOCK[kv_type]


@pytest.mark.skipif(not CUDA or not QWEN.exists(), reason="needs ARGUS_TEST_CUDA=1 and ARGUS_TEST_QUANT_GGUF")
@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("kv_type", list(ROW_BYTES))
def test_kv_tiers_match_stock_through_decode_crop_and_restore(tmp_path, tiers_binary, kv_type, mode):
    """K1, a whole-context mirror and a split mirror against stock llama.cpp on host KV, over
    prefill, decode, a crop (seq_rm) and a state save/clear/restore (a prompt-cache hit).

    Exactness is the kernel tests' job; here a wrong or stale cell would put ARGUS far outside
    the drift between stock's own GPU and CPU attention, which is the bound."""
    stock, (stock_drift, stock_agree) = _stock(tiers_binary, tmp_path, kv_type)
    budget, marker = MODES[mode]
    if budget is None:
        budget = str(600 * 24 * 2 * ROW_BYTES[kv_type])
    argus, log = _run_schedule(tiers_binary, tmp_path / f"{mode}.bin", kv_type,
                               {**_CLEAN, "ARGUS_AUTO": "1", "ARGUS_KV_VRAM_BYTES": budget})
    assert marker in log, log[-3000:]
    if mode == "split":
        assert "cells [0, 512) of 1024" in log, log[-3000:]
    worst, agree = _distance(stock, argus)
    assert worst <= 1.5 * stock_drift, f"logit drift {worst} vs stock's own {stock_drift}"
    assert agree >= stock_agree - 1, f"greedy agreement {agree}/22 vs stock's own {stock_agree}/22"


def test_server_props_exposes_argus_telemetry_json(tmp_path):
    """Unified llama-server built with libargus exposes live telemetry under GET /props ['argus']."""
    server = BUILD / "llama-server"
    if not server.exists():
        pytest.skip("llama-server was not built")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "ARGUS_AUTO": "1"}
    log = tmp_path / "server_props.log"
    with log.open("w") as sink:
        process = subprocess.Popen(
            [server, "-m", MODEL, "-c", "512", "-np", "1", "-nkvo", "-fa", "on", "-ngl", "0", "--port", str(port)],
            env=env, stdout=sink, stderr=subprocess.STDOUT,
        )
    try:
        for _ in range(120):
            if process.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)
        assert process.poll() is None, log.read_text()[-2000:]
        props = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10))
        argus = props.get("argus")
        assert isinstance(argus, dict), f"missing 'argus' telemetry in /props: {list(props.keys())}"
        assert argus.get("enabled") is True
        assert argus.get("backend") in {"cpu", "cuda", "rocm", "vulkan", "metal"}
        assert argus.get("auto") is True
        assert argus.get("k1") is True
        assert "kv_total_cells" in argus and "ram_pinned_layers" in argus
        assert "moe_top_k" in argus and "moe_top_k_per_layer" in argus
        amtp = argus.get("adaptive_mtp")
        assert isinstance(amtp, dict) and amtp.get("enabled") is False
        assert "steps_total" in amtp and "circuit_breaks" in amtp
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_embeddings_preserve_kv_reuses_prompt_and_guards_k_mismatch(tmp_path):
    """Single-pass VoC: /embeddings with preserve_kv=True preserves slot KV for matching K
    and invalidates cached KV when moe_top_k changes (preventing K=2 -> K=8 contamination)."""
    server = BUILD / "llama-server"
    if not server.exists():
        pytest.skip("llama-server was not built")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "ARGUS_AUTO": "1"}
    log = tmp_path / "server_preserve_kv.log"
    with log.open("w") as sink:
        process = subprocess.Popen(
            [
                server, "-m", MODEL, "-c", "512", "-np", "1", "-ngl", "0", "-t", "2",
                "--embeddings", "--pooling", "last", "--port", str(port),
            ],
            env=env, stdout=sink, stderr=subprocess.STDOUT,
        )

    def _post(path: str, body: dict):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            headers={"Content-Type": "application/json"},
            data=json.dumps(body).encode(),
        )
        return json.load(urllib.request.urlopen(req, timeout=60))

    try:
        for _ in range(120):
            if process.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)
        assert process.poll() is None, log.read_text()[-2000:]

        prompt = "Once upon a time in a quiet valley surrounded by tall pine trees there lived a clever little fox named Pip."
        # 1. Probe with preserve_kv=True at moe_top_k=2
        emb = _post("/embeddings", {"content": prompt, "embd_normalize": -1, "moe_top_k": 2, "preserve_kv": True})
        assert isinstance(emb, list) and len(emb[0]["embedding"]) > 0

        # 2. Matching K=2 completion MUST reuse cached KV (prompt_n == 1, cache_n >= 15)
        same_k = _post("/completion", {"prompt": prompt, "n_predict": 4, "temperature": 0, "moe_top_k": 2})
        timings_same = same_k["timings"]
        assert timings_same["cache_n"] >= 15, f"expected preserved KV reuse, got {timings_same}"
        assert timings_same["prompt_n"] <= 2, f"expected <=2 evaluated tokens, got {timings_same}"

        # 3. Escalating K=2 -> K=8 MUST NOT reuse K=2 KV (zero KV contamination)
        _post("/embeddings", {"content": prompt, "embd_normalize": -1, "moe_top_k": 2, "preserve_kv": True})
        diff_k = _post("/completion", {"prompt": prompt, "n_predict": 4, "temperature": 0, "moe_top_k": 8})
        timings_diff = diff_k["timings"]
        assert timings_diff["cache_n"] == 0, f"expected K-mismatch invalidation, got {timings_diff}"

        # 4. Per-layer moe_top_k_layers schedule is accepted and completes cleanly
        layered = _post("/completion", {
            "prompt": prompt, "n_predict": 4, "temperature": 0, "moe_top_k_layers": [2, 2, 4, 4, 2, 2],
        })
        assert layered.get("content") is not None
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_unsupported_model_falls_back_to_stock_kv_at_load(tmp_path):
    """Two KV streams (-np 2) are outside ARGUS attention: the server must start on
    llama.cpp's own KV cache and say so, instead of failing at graph build."""
    server = BUILD / "llama-server"
    if not server.exists():
        pytest.skip("llama-server was not built")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "ARGUS_AUTO": "1"}
    log = tmp_path / "server.log"
    with log.open("w") as sink:
        process = subprocess.Popen([server, "-m", MODEL, "-c", "1024", "-np", "2", "-nkvo", "-fa", "on", "-ngl", "0",
                                    "--port", str(port)], env=env, stdout=sink, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            if process.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        assert process.poll() is None, log.read_text()[-2000:]
        request = urllib.request.Request(f"http://127.0.0.1:{port}/completion", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"prompt": "Once upon a time", "n_predict": 8, "temperature": 0}).encode())
        assert json.load(urllib.request.urlopen(request, timeout=60))["content"]
    finally:
        process.terminate()
        process.wait(timeout=30)
    text = log.read_text()
    assert "ARGUS KV disabled (multiple KV streams is unsupported)" in text
    assert "ARGUS KV tiers:" not in text


def test_argus_expert_stats_bounds_dedup_trace_and_overflow(tmp_path):
    """Standalone C++ unit check for argus_expert_stats.h: header magic/endian/fingerprint,
    per-step dedup, CPU+GPU coverage, OOB/K>32 bounds reporting, and non-blocking ring overflow."""
    binary = _compile(tmp_path, "tests/cpp/test_argus_expert_stats.cpp", ["-pthread"], [])
    trace_file = tmp_path / "expert_trace.bin"
    result = subprocess.run([binary, str(trace_file)], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "expert_stats_unit_test ok" in result.stdout


def test_decode_profiler_props_and_reset(tmp_path):
    """P0/Phase-4 decode profiler exports non-overlapping host buckets, last_gpu_split_hw_ms,
    non-double-counted gpu_idle_ms, lm_head/logits_d2h status (never 0.0 when unavailable),
    pure sample_ms, read-only GET /props, and POST-only /argus/reset."""
    server = BUILD / "llama-server"
    if not server.exists():
        pytest.skip("llama-server was not built")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "ARGUS_AUTO": "1", "ARGUS_DECODE_PROFILE": "2"}
    log = tmp_path / "server_prof.log"
    with log.open("w") as sink:
        process = subprocess.Popen(
            [server, "-m", MODEL, "-c", "1024", "-np", "1", "-nkvo", "-fa", "on", "-ngl", "99",
             "--port", str(port), "--no-warmup"],
            env=env, stdout=sink, stderr=subprocess.STDOUT,
        )

    def _get(path: str):
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30))

    def _post(path: str, payload: dict):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload).encode(),
        )
        return json.load(urllib.request.urlopen(req, timeout=60))

    try:
        for _ in range(120):
            if process.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)
        assert process.poll() is None, log.read_text()[-2000:]

        _post("/argus/reset", {"profile": True})
        out = _post("/completion", {"prompt": "Once upon a time", "n_predict": 12, "temperature": 0})
        assert out.get("content") is not None

        props = _get("/props")
        assert props["argus"]["expert_stats_enabled"] is False
        prof = props["argus"]["profile"]
        assert prof["level"] == 2
        assert prof["decode_tokens"] >= 10
        assert prof["decode_wall_ms"] > 0.0
        assert prof["event_ring_overflows"] == 0
        assert "overlap_upper_bound_ms" in prof
        assert "last_gpu_split_hw_ms" in prof
        assert "gpu_active_hw_ms" in prof and "gpu_idle_ms" in prof
        assert prof["gpu_active_hw_ms"] >= 0.0 and prof["gpu_idle_ms"] >= 0.0
        # lm_head / logits_d2h must NEVER report 0.0 when status != "ok"
        if prof["lm_head_status"] != "ok":
            assert prof["lm_head_hw_ms"] is None
        if prof["logits_d2h_status"] != "ok":
            assert prof["logits_d2h_hw_ms"] is None
        assert prof["sample_tokens"] >= 10
        assert prof["sample_ms"] is not None and prof["sample_ms"] >= 0.0

        host_sum = (
            prof["graph_build_ms"] + prof["event_sync_ms"] + prof["h2d_copy_ms"] +
            prof["d2h_copy_ms"] + prof["d2h_sync_ms"] + prof["gpu_pre_submit_ms"] +
            prof["cpu_split_ms"] + prof["gpu_split_submit_ms"] + prof["final_sync_ms"] +
            prof["other_host_ms"]
        )
        assert abs(host_sum - prof["decode_wall_ms"]) <= 0.15, f"host_sum={host_sum} vs wall={prof['decode_wall_ms']}"

        # Read-only GET /argus/expert-stats returns disabled by default
        estats = _get("/argus/expert-stats")
        assert estats["enabled"] is False

        # GET /props?reset_profile=1 must NOT mutate state
        non_reset = _get("/props?reset_profile=1")
        assert non_reset["argus"]["profile"]["decode_tokens"] >= 10

        # POST /argus/reset must zero accumulated token count cleanly
        reset_res = _post("/argus/reset", {"profile": True})
        assert reset_res["ok"] is True
        assert reset_res["argus"]["profile"]["decode_tokens"] == 0
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_q4_0_kv_rotation_gpu_placement_and_p3_telemetry_fields(tmp_path):
    """P0.5 keeps Q4_0 Hadamard KV-rotation matrices on GPU under -nkvo (no CPU rot splits),
    and P2 exports p3_buffers_active / p3_dma_overlapped_layers in /props telemetry."""
    server = BUILD / "llama-server"
    if not server.exists() or not QWEN.exists():
        pytest.skip("llama-server or ARGUS_TEST_QUANT_GGUF was not provided")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "ARGUS_AUTO": "1", "ARGUS_DECODE_PROFILE": "1", "ARGUS_P3_BUFFERS": "2"}
    log = tmp_path / "server_q4rot.log"
    with log.open("w") as sink:
        process = subprocess.Popen(
            [server, "-m", QWEN, "-c", "1024", "-np", "1", "-nkvo", "-fa", "on", "-ngl", "99",
             "-ctk", "q4_0", "-ctv", "q4_0", "--port", str(port), "--no-warmup"],
            env=env, stdout=sink, stderr=subprocess.STDOUT,
        )

    def _get(path: str):
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30))

    def _post(path: str, payload: dict):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload).encode(),
        )
        return json.load(urllib.request.urlopen(req, timeout=60))

    try:
        for _ in range(120):
            if process.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)
        assert process.poll() is None, log.read_text()[-2000:]

        _post("/argus/reset", {"profile": True})
        out = _post("/completion", {"prompt": "Once upon a time", "n_predict": 8, "temperature": 0})
        assert out.get("content")
        props = _get("/props")
        argus = props["argus"]
        assert argus.get("p3_coalesce") is True, f"expected p3_coalesce default ON under ARGUS_AUTO=1: {argus}"
        assert "p3_buffers_active" in argus and argus["p3_buffers_active"] in (0, 1, 2)
        assert "p3_dma_overlapped_layers" in argus and argus["p3_dma_overlapped_layers"] >= 0
        prof = argus["profile"]
        # With k_rot/v_rot placed on CUDA0, a dense GPU model under -nkvo -ctk q4_0 must not
        # bounce to CPU per layer for Hadamard rotation.
        assert prof["cpu_splits_per_tok"] <= 1.0, f"unexpected CPU splits under q4_0 KV: {prof}"
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_argus_p3_policy_unit(tmp_path):
    """C++ unit check: ARGUS_P3_COALESCE default ON/explicit OFF, K-curve interpolation,
    and separate CPU_REPACK vs mmap fallback policies."""
    binary = _compile(tmp_path, "tests/cpp/test_argus_p3_policy.cpp", [], [])
    result = subprocess.run([binary], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "ALL PASS" in result.stdout


def test_argus_adaptive_mtp_unit(tmp_path):
    """C++ unit check: opt-in Adaptive MTP default-OFF passthrough, VoC coupling, EMA bounds,
    circuit breaker cooldown, and exponential backoff 1-token recovery probe."""
    binary = _compile(tmp_path, "tests/cpp/test_argus_adaptive_mtp.cpp", [], [])
    result = subprocess.run([binary], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "test_argus_adaptive_mtp: ok" in result.stdout


def test_argus_hea_planner_unit(tmp_path):
    """C++ unit check: P2 adaptive HEA cost model — never spills GPU-fitting KV, adapts G*
    dynamically to GPU/CPU bandwidth & KV quant type, trims near-fit tail, and updates via EMA."""
    binary = _compile(tmp_path, "tests/cpp/test_argus_hea_planner.cpp", [], [])
    result = subprocess.run([binary], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "hea_planner_ok" in result.stdout

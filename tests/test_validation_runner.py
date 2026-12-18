import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "validation"
SPEC = importlib.util.spec_from_file_location("validation_runner", TOOLS / "run.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def test_numeric_guard_detects_probability_drift_with_identical_greedy_token():
    config = {"logit_atol": 0.2, "logprob_atol": 0.05}
    previous = [(0, [1.0, 0.9])]
    result, details = RUNNER.compare(previous, [(0, [1.0, 0.75])], config)
    assert not result
    assert details["max_abs_logit_delta"] < config["logit_atol"]
    assert details["max_abs_cold_token_logprob_delta"] > config["logprob_atol"]
    assert RUNNER.compare(previous, previous, config)[1]["bit_exact_logits"]
    result, details = RUNNER.compare([(0, [1.0, -0.0])], [(0, [1.0, 0.0])], config)
    assert result and not details["bit_exact_logits"]


def test_logit_diagnostics_distinguish_shift_from_top_two_margin_change():
    config = {"logit_atol": 0.2, "logprob_atol": 0.05, "prompt_tokens": 200}
    result, details = RUNNER.compare([(0, [1.0, 0.75, -1.0])], [(0, [2.0, 1.75, 0.0])], config)
    row = details["positions"][0]

    assert not result
    assert row["position"] == 199
    assert row["abs_logit_delta"] == 1.0
    assert row["relative_logit_l2"] == pytest.approx((3 / 2.5625) ** 0.5)
    assert row["abs_logprob_delta"] == pytest.approx(0.0)
    assert row["cold"] == row["candidate"] == {"top1": 0, "top2": 1, "margin": 0.25}


def test_matched_warm_matrix_requires_exact_logits(monkeypatch):
    class Context:
        def __init__(self):
            self.position = -1
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def prefill(self, tokens, *, pos_start=0, **kwargs):
            self.position = pos_start + len(tokens) - 1
            self.calls += 1

    class Model:
        def create_context(self, **kwargs):
            return Context()

    monkeypatch.setattr(RUNNER, "abi_position", lambda ctx: ctx.position)
    monkeypatch.setattr(
        RUNNER, "continuation",
        lambda ctx, *args, **kwargs: [(0, [1.0, 0.01 * (ctx.calls - 1)])],
    )
    cold = [(0, [1.0, 0.0])]
    cfg = {"matrix_ubatches": [2], "prefix_tokens": 2, "logit_atol": 0.2, "logprob_atol": 0.05}
    report = {"tests": {}}
    RUNNER.run_shape_matrix(report, Model(), cfg, {}, [0, 0, 0], cold, 2, [])
    assert report["tests"]["matrix_cold_2"]["outcome"] == "PASS"
    warm = report["tests"]["matrix_matched_warm_2"]
    assert warm["max_abs_logit_delta"] < cfg["logit_atol"]
    assert warm["outcome"] == "FAIL"


@pytest.mark.parametrize("exit_code", [RUNNER.EXIT_CODES["FAIL"], RUNNER.EXIT_CODES["SKIP"]])
def test_colab_preserves_remote_outcome(tmp_path, exit_code):
    fake = tmp_path / "colab"
    remote = {"schema_version": 1, "outcome": "FAIL" if exit_code == 1 else "SKIP", "exit_code": exit_code}
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import ast, json, pathlib, sys\n"
        "if sys.argv[1] == 'exec':\n"
        "    code = ast.parse(pathlib.Path(sys.argv[-1]).read_text())\n"
        "    entry = next(n for n in ast.walk(code) if isinstance(n, ast.Assign)\n"
        "                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'args')\n"
        "    assert ast.literal_eval(entry.value)[:2] == ['--backend', 'cuda']\n"
        "else:\n"
        f"    report = {remote!r}\n"
        "    pathlib.Path(sys.argv[-1]).write_text(json.dumps(report))\n"
    )
    fake.chmod(0o755)
    out = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(TOOLS / "colab.py"), "--session", "test", "--out", str(out),
         "--", "--backend", "cuda"],
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        check=False,
    )
    assert result.returncode == exit_code
    assert json.loads(out.read_text())["exit_code"] == exit_code


def test_invalid_source_artifact_produces_infrastructure_error(tmp_path):
    out = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(TOOLS / "run.py"), "--library", str(tmp_path / "missing.so"),
         "--out", str(out)],
        check=False,
    )
    report = json.loads(out.read_text())
    assert result.returncode == report["exit_code"] == 2
    assert report["outcome"] == "INFRASTRUCTURE_ERROR"
    assert report["tests"]["cold_prefill"]["outcome"] == "NOT_TESTED"

#!/usr/bin/env python3
"""Run validation on an existing named Google Colab CLI session and retrieve JSON."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from run import EXIT_CODES, write_report


def invoke(timeout, *args):
    result = subprocess.run(
        ["colab", *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=timeout, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"colab {args[0]} exited {result.returncode}; check CLI auth and session status")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--transport-timeout", type=int, default=1200)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.transport_timeout < 1:
        parser.error("transport timeout must be positive")
    runner_args = args.runner_args
    if runner_args[:1] == ["--"]:
        runner_args = runner_args[1:]
    if not runner_args:
        parser.error("supply run.py arguments after --; paths are on the remote runtime")

    remote_report = f"/tmp/zwaan-validation-{uuid4().hex}.json"
    runner = Path(__file__).with_name("run.py").read_text()
    with tempfile.TemporaryDirectory(prefix="zwaan-colab-") as temp:
        launcher = Path(temp) / "launcher.py"
        downloaded = Path(temp) / "report.json"
        launcher.write_text(
            "import os, pathlib, subprocess, sys, tempfile\n"
            "with tempfile.TemporaryDirectory(prefix='zwaan-validation-') as directory:\n"
            "    runner = pathlib.Path(directory) / 'run.py'\n"
            f"    runner.write_text({runner!r})\n"
            f"    args = {[*runner_args, '--out', remote_report]!r}\n"
            "    subprocess.run([sys.executable, str(runner), *args], check=False,\n"
            "                   env=dict(os.environ, COLAB_RELEASE_TAG='cli'))\n"
        )
        try:
            invoke(args.transport_timeout, "exec", "-s", args.session, "-f", str(launcher))
            invoke(60, "download", "-s", args.session, remote_report, str(downloaded))
            report = json.loads(downloaded.read_text())
            outcome = report["outcome"]
            if report["schema_version"] != 1 or report["exit_code"] != EXIT_CODES[outcome]:
                raise ValueError("inconsistent remote report schema or outcome")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            outcome = "INFRASTRUCTURE_ERROR"
            report = {
                "schema_version": 1, "outcome": outcome, "exit_code": EXIT_CODES[outcome],
                "tests": {"colab_transport": {"outcome": outcome, "detail": str(exc)}},
            }

    report["transport"] = "colab_cli"
    write_report(args.out, report)
    print(f"{outcome}: {args.out}")
    return EXIT_CODES[outcome]


if __name__ == "__main__":
    raise SystemExit(main())

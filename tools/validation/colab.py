#!/usr/bin/env python3
"""Run validation on an existing named Google Colab CLI session and retrieve JSON."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from run import EXIT_CODES, write_report


def colab_cmd():
    exe = shutil.which("colab")
    if exe:
        return [exe]
    if shutil.which("uvx"):
        return ["uvx", "--offline", "--from", "google-colab-cli", "colab"]
    return ["colab"]


def colab_env():
    env = os.environ.copy()
    if "DBUS_SESSION_BUS_ADDRESS" not in env:
        bus = Path(f"/run/user/{os.getuid()}/bus")
        if bus.exists():
            env.setdefault("XDG_RUNTIME_DIR", str(bus.parent))
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


def invoke(timeout, *args):
    result = subprocess.run(
        [*colab_cmd(), *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
        env=colab_env(), timeout=timeout, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"colab {args[0]} exited {result.returncode}; check CLI auth and session status")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--transport-timeout", type=int, default=1200)
    parser.add_argument("--detached", action="store_true", help="Launch detached and poll status over REST download to survive WebSocket drops")
    parser.add_argument("--poll-interval", type=int, default=10)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.transport_timeout < 1 or args.poll_interval < 1:
        parser.error("timeouts must be positive")
    runner_args = args.runner_args
    if runner_args[:1] == ["--"]:
        runner_args = runner_args[1:]
    if not runner_args:
        parser.error("supply run.py arguments after --; paths are on the remote runtime")

    import time

    remote_stem = f"/tmp/zwaan-validation-{uuid4().hex}"
    remote_report = f"{remote_stem}.json"
    remote_log = f"{remote_stem}.log"
    remote_done = f"{remote_stem}.done"
    runner = Path(__file__).with_name("run.py").read_text()
    matrix_mod = Path(__file__).with_name("z02_matrix.py").read_text()
    with tempfile.TemporaryDirectory(prefix="zwaan-colab-") as temp:
        launcher = Path(temp) / "launcher.py"
        worker = Path(temp) / "worker.py"
        downloaded = Path(temp) / "report.json"
        downloaded_log = Path(temp) / "remote.log"
        downloaded_done = Path(temp) / "done.json"
        worker_src = (
            "import json, os, pathlib, subprocess, sys, tempfile, time\n"
            "t0 = time.monotonic()\n"
            "with tempfile.TemporaryDirectory(prefix='zwaan-validation-') as directory:\n"
            "    runner = pathlib.Path(directory) / 'run.py'\n"
            f"    runner.write_text({runner!r})\n"
            "    matrix = pathlib.Path(directory) / 'z02_matrix.py'\n"
            f"    matrix.write_text({matrix_mod!r})\n"
            f"    args = {[*runner_args, '--out', remote_report]!r}\n"
            f"    with open({remote_log!r}, 'w', encoding='utf-8', buffering=1) as lf:\n"
            "        lf.write(f'[start] args={args!r}\\n')\n"
            "        lf.flush()\n"
            "        proc = subprocess.run([sys.executable, '-u', str(runner), *args], stdout=lf, stderr=subprocess.STDOUT,\n"
            "                              check=False, env=dict(os.environ, COLAB_RELEASE_TAG='cli', PYTHONUNBUFFERED='1'))\n"
            "        elapsed = round(time.monotonic()-t0, 2)\n"
            "        lf.write(f'[end] rc={proc.returncode} elapsed_s={elapsed}\\n')\n"
            f"    pathlib.Path({remote_done!r}).write_text(json.dumps({{'rc': proc.returncode, 'elapsed_s': elapsed}}))\n"
        )
        try:
            if args.detached:
                remote_worker = f"{remote_stem}.py"
                worker.write_text(worker_src)
                invoke(60, "upload", "-s", args.session, str(worker), remote_worker)
                launcher.write_text(
                    "import subprocess, sys\n"
                    f"subprocess.Popen([sys.executable, '-u', {remote_worker!r}], stdin=subprocess.DEVNULL, "
                    "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
                )
                invoke(60, "exec", "--timeout", "60", "-s", args.session, "-f", str(launcher))
                deadline = time.monotonic() + args.transport_timeout
                while True:
                    if time.monotonic() > deadline:
                        raise subprocess.TimeoutExpired("colab detached poll", args.transport_timeout)
                    try:
                        invoke(30, "download", "-s", args.session, remote_done, str(downloaded_done))
                        if downloaded_done.exists():
                            break
                    except RuntimeError:
                        time.sleep(args.poll_interval)
            else:
                launcher.write_text(worker_src)
                invoke(args.transport_timeout, "exec", "--timeout", str(args.transport_timeout), "-s", args.session, "-f", str(launcher))
            invoke(60, "download", "-s", args.session, remote_report, str(downloaded))
            report = json.loads(downloaded.read_text())
            outcome = report["outcome"]
            if report["schema_version"] != 1 or report["exit_code"] != EXIT_CODES[outcome]:
                raise ValueError("inconsistent remote report schema or outcome")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            outcome = "INFRASTRUCTURE_ERROR"
            detail = {"outcome": outcome, "detail": str(exc)}
            try:
                invoke(20, "download", "-s", args.session, remote_log, str(downloaded_log))
                tail = downloaded_log.read_text(encoding="utf-8", errors="replace")[-4096:]
                detail["partial_log_tail"] = tail
            except Exception:
                pass
            report = {
                "schema_version": 1, "outcome": outcome, "exit_code": EXIT_CODES[outcome],
                "tests": {"colab_transport": detail},
            }

    report["transport"] = "colab_cli"
    write_report(args.out, report)
    print(f"{outcome}: {args.out}")
    return EXIT_CODES[outcome]


if __name__ == "__main__":
    raise SystemExit(main())

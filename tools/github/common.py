"""Shared stdlib-only helpers for idempotent Zwaan Labs GitHub CLI (`gh api`) administration.

All mutating scripts default to dry-run mode and require explicit `--apply` to
execute write requests. Auth tokens are never read, printed, or persisted.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parent / "config"


class GhApiError(RuntimeError):
    def __init__(self, endpoint: str, status_code: int | None, message: str) -> None:
        super().__init__(f"gh api {endpoint} failed (HTTP {status_code}): {message}")
        self.endpoint = endpoint
        self.status_code = status_code
        self.raw_message = message


def load_config(name: str) -> dict[str, Any]:
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def gh_api(
    endpoint: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    paginate: bool = False,
    retries: int = 2,
) -> Any:
    cmd = ["gh", "api", "-X", method, endpoint, "-H", "Accept: application/vnd.github+json"]
    if paginate and method == "GET":
        cmd.extend(["--paginate", "--slurp"])
    stdin_text: str | None = None
    if payload is not None:
        cmd.extend(["--input", "-"])
        stdin_text = json.dumps(payload)

    for attempt in range(retries + 1):
        proc = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=False)
        if proc.returncode == 0:
            raw = proc.stdout.strip()
            if not raw:
                return None
            parsed = json.loads(raw)
            if paginate and isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
                flat: list[Any] = []
                for chunk in parsed:
                    flat.extend(chunk)
                return flat
            return parsed

        err_msg = (proc.stderr or proc.stdout).strip()
        status = _extract_http_status(err_msg)
        if status in (429, 502, 503) and attempt < retries:
            time.sleep(1.5 * (attempt + 1))
            continue
        raise GhApiError(endpoint, status, err_msg)

    raise GhApiError(endpoint, None, "exhausted retries")


def _extract_http_status(text: str) -> int | None:
    import re

    m = re.search(r"HTTP\s+(\d{3})", text)
    return int(m.group(1)) if m else None


def get_auth_scopes() -> set[str]:
    proc = subprocess.run(["gh", "auth", "status"], text=True, capture_output=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    import re

    m = re.search(r"Token scopes:\s*(.+)", combined)
    if not m:
        return set()
    return {tok.strip().strip("'\"") for tok in m.group(1).split(",") if tok.strip()}


def write_snapshot(path: Path | None, data: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[snapshot] saved rollback state to {path}")

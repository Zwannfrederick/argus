#!/usr/bin/env python3
"""Idempotent repository metadata, topics, merge policy, and security settings updater.

Defaults to dry-run (read-only GETs). Pass `--apply` to execute write calls.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from common import GhApiError, gh_api, load_config, write_snapshot


def main() -> int:
    cfg = load_config("repository.json")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=f"{cfg['owner']}/{cfg['current_name']}", help="Target owner/repo")
    ap.add_argument("--apply", action="store_true", help="Apply changes (default is dry-run)")
    ap.add_argument("--snapshot-out", type=Path, default=None)
    args = ap.parse_args()

    mode = "APPLY" if args.apply else "DRY-RUN"
    current = gh_api(f"repos/{args.repo}")
    pvr = gh_api(f"repos/{args.repo}/private-vulnerability-reporting")
    write_snapshot(args.snapshot_out, {"repository_before": current, "pvr_before": pvr})

    # 1. Core settings + description
    desired_settings: dict[str, Any] = {"description": cfg["description"], **cfg["settings"]}
    patch: dict[str, Any] = {}
    for k, want in desired_settings.items():
        have = current.get(k)
        if have != want:
            patch[k] = want
            print(f"[{mode}] PATCH repos/{args.repo}: {k}: {have!r} -> {want!r}")

    if not patch:
        print(f"[{mode}] repos/{args.repo}: core settings already match desired config.")
    elif args.apply:
        gh_api(f"repos/{args.repo}", method="PATCH", payload=patch)
        print(f"[APPLY] Updated core settings on {args.repo}.")

    # 2. Topics
    cur_topics = sorted(current.get("topics") or [])
    want_topics = sorted(cfg["topics"])
    if cur_topics != want_topics:
        print(f"[{mode}] PUT repos/{args.repo}/topics: {cur_topics} -> {want_topics}")
        if args.apply:
            gh_api(f"repos/{args.repo}/topics", method="PUT", payload={"names": cfg["topics"]})
            print(f"[APPLY] Updated topics on {args.repo}.")
    else:
        print(f"[{mode}] repos/{args.repo}/topics: already in sync.")

    # 3. Private vulnerability reporting
    want_pvr = bool(cfg["security"]["private_vulnerability_reporting"])
    have_pvr = bool((pvr or {}).get("enabled", False))
    if want_pvr and not have_pvr:
        print(f"[{mode}] PUT repos/{args.repo}/private-vulnerability-reporting (enable)")
        if args.apply:
            gh_api(f"repos/{args.repo}/private-vulnerability-reporting", method="PUT")
            print(f"[APPLY] Enabled private vulnerability reporting on {args.repo}.")
    else:
        print(f"[{mode}] private-vulnerability-reporting: already {'enabled' if have_pvr else 'disabled'}.")

    # 4. Dependabot vulnerability alerts + automated security fixes
    sec = current.get("security_and_analysis") or {}
    dep_status = (sec.get("dependabot_security_updates") or {}).get("status")
    if cfg["security"].get("automated_security_fixes") and dep_status != "enabled":
        print(f"[{mode}] PUT repos/{args.repo}/vulnerability-alerts (prerequisite for automated security fixes)")
        print(f"[{mode}] PUT repos/{args.repo}/automated-security-fixes (enable Dependabot security updates)")
        if args.apply:
            try:
                gh_api(f"repos/{args.repo}/vulnerability-alerts", method="PUT")
                gh_api(f"repos/{args.repo}/automated-security-fixes", method="PUT")
                print(f"[APPLY] Enabled vulnerability alerts and automated security fixes on {args.repo}.")
            except GhApiError as exc:
                print(f"[WARN] Could not enable automated-security-fixes via API: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

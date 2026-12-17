#!/usr/bin/env python3
"""Idempotent Zwaan Labs organization metadata and .github profile repository setup.

Defaults to dry-run (read-only GETs). Pass `--apply` to execute write calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import GhApiError, get_auth_scopes, gh_api, load_config, write_snapshot


def main() -> int:
    cfg = load_config("organization.json")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--org", default=cfg["login"])
    ap.add_argument("--apply", action="store_true", help="Apply changes (default is dry-run)")
    ap.add_argument("--snapshot-out", type=Path, default=None)
    args = ap.parse_args()

    mode = "APPLY" if args.apply else "DRY-RUN"
    scopes = get_auth_scopes()
    has_admin_org = "admin:org" in scopes or "write:org" in scopes

    current = gh_api(f"orgs/{args.org}")
    write_snapshot(args.snapshot_out, {"organization_before": current})

    desired = {
        "name": cfg["name"],
        "description": cfg["description"],
    }
    patch: dict[str, str] = {}
    for k, want in desired.items():
        have = current.get(k) or ""
        if have != want:
            patch[k] = want
            print(f"[{mode}] PATCH orgs/{args.org}: {k}: {have!r} -> {want!r}")

    if not patch:
        print(f"[{mode}] orgs/{args.org}: display name and description already match desired config.")
    elif not has_admin_org:
        print(
            f"[{mode}] SCOPE NOTICE: current gh token scopes {sorted(scopes)} lack 'admin:org'.\n"
            f"  PATCH /orgs/{args.org} requires either `gh auth refresh -s admin:org` OR updating\n"
            f"  Organization Settings -> Profile in GitHub Web UI."
        )
        if args.apply:
            print("Aborting org PATCH due to missing admin:org scope.")
            return 1
    elif args.apply:
        gh_api(f"orgs/{args.org}", method="PATCH", payload=patch)
        print(f"[APPLY] Updated orgs/{args.org} successfully.")

    # Check zwaan-labs/.github profile repository
    profile_repo = f"{args.org}/{cfg['profile_repo']}"
    exists = True
    try:
        gh_api(f"repos/{profile_repo}")
    except GhApiError as exc:
        if exc.status_code == 404:
            exists = False
        else:
            raise

    if exists:
        print(f"[{mode}] {profile_repo} already exists.")
    else:
        create_payload = {
            "name": cfg["profile_repo"],
            "description": "Zwaan Labs organization profile and community health files",
            "private": False,
            "has_issues": False,
            "has_wiki": False,
            "has_projects": False,
            "auto_init": False,
        }
        print(f"[{mode}] POST orgs/{args.org}/repos: {json.dumps(create_payload)}")
        print(f"[{mode}] Next step after creation: publish staged files from `{cfg['profile_staging_dir']}/` to `{profile_repo}`.")
        if args.apply:
            gh_api(f"orgs/{args.org}/repos", method="POST", payload=create_payload)
            print(f"[APPLY] Created empty repository {profile_repo}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Safe repository rename: zwaan-labs/argus -> zwaan-labs/zwaan-inference.

Uses PATCH /repos/{owner}/{current_name} which preserves full Git history,
stars, forks, issues, PRs, releases, tags, contributors, Actions runs, and
automatic GitHub URL redirects. Never creates a fresh empty repository.

Defaults to dry-run. Pass `--apply` only after explicit maintainer approval.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import GhApiError, gh_api, load_config, write_snapshot


def main() -> int:
    cfg = load_config("repository.json")
    owner = cfg["owner"]
    src_name = cfg["current_name"]
    dst_name = cfg["target_name"]

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="Execute repository rename (default is dry-run)")
    ap.add_argument("--snapshot-out", type=Path, default=None)
    args = ap.parse_args()

    mode = "APPLY" if args.apply else "DRY-RUN"

    # Check if already renamed
    try:
        dst_repo = gh_api(f"repos/{owner}/{dst_name}")
        if dst_repo and dst_repo.get("name") == dst_name:
            print(f"[{mode}] Repository {owner}/{dst_name} already exists (id={dst_repo.get('id')}). Nothing to rename.")
            return 0
    except GhApiError as exc:
        if exc.status_code != 404:
            raise

    src_repo = gh_api(f"repos/{owner}/{src_name}")
    write_snapshot(args.snapshot_out, {"repository_before_rename": src_repo})

    print(
        f"[{mode}] Pre-rename state: {src_repo['full_name']} (id={src_repo['id']}, "
        f"stars={src_repo['stargazers_count']}, forks={src_repo['forks_count']}, "
        f"default_branch={src_repo['default_branch']}, has_pages={src_repo['has_pages']})"
    )
    print(f"[{mode}] PATCH repos/{owner}/{src_name} -> {{\"name\": \"{dst_name}\"}}")
    print(f"[{mode}] Impact checklist:")
    print("  - Git history, stars, forks, issues, PRs, tags, releases, Actions: PRESERVED")
    print(f"  - Automatic GitHub redirect: https://github.com/{owner}/{src_name} -> https://github.com/{owner}/{dst_name}")
    print(f"  - Update local git remote after rename: git remote set-url origin https://github.com/{owner}/{dst_name}.git")
    print("  - README/CI badge URLs on oss/zwaan-foundation already target zwaan-labs/zwaan-inference.")

    if args.apply:
        updated = gh_api(f"repos/{owner}/{src_name}", method="PATCH", payload={"name": dst_name})
        print(f"[APPLY] Renamed successfully: {updated['full_name']} (id={updated['id']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

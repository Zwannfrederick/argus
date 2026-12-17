#!/usr/bin/env python3
"""Idempotent GitHub label synchronization for Zwaan Inference.

Defaults to dry-run. Preserves existing labels unless `--prune` is explicitly
specified (never deletes unknown labels by default).
"""
from __future__ import annotations

import argparse
import urllib.parse
from pathlib import Path

from common import gh_api, load_config, write_snapshot


def main() -> int:
    repo_cfg = load_config("repository.json")
    lbl_cfg = load_config("labels.json")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=f"{repo_cfg['owner']}/{repo_cfg['current_name']}")
    ap.add_argument("--apply", action="store_true", help="Apply changes (default is dry-run)")
    ap.add_argument("--prune", action="store_true", help="Delete remote labels not in labels.json (OFF by default)")
    ap.add_argument("--snapshot-out", type=Path, default=None)
    args = ap.parse_args()

    mode = "APPLY" if args.apply else "DRY-RUN"
    existing_raw = gh_api(f"repos/{args.repo}/labels", paginate=True)
    write_snapshot(args.snapshot_out, {"labels_before": existing_raw})

    existing = {lbl["name"].lower(): lbl for lbl in existing_raw}
    desired_names: set[str] = set()
    creates = updates = unchanged = 0

    for want in lbl_cfg["labels"]:
        key = want["name"].lower()
        desired_names.add(key)
        color = want["color"].lstrip("#").lower()
        desc = want["description"]

        if key not in existing:
            creates += 1
            print(f"[{mode}] CREATE label {want['name']!r} (#{color})")
            if args.apply:
                gh_api(
                    f"repos/{args.repo}/labels",
                    method="POST",
                    payload={"name": want["name"], "color": color, "description": desc},
                )
        else:
            cur = existing[key]
            cur_color = str(cur.get("color", "")).lower()
            cur_desc = str(cur.get("description") or "")
            if cur["name"] != want["name"] or cur_color != color or cur_desc != desc:
                updates += 1
                print(
                    f"[{mode}] UPDATE label {cur['name']!r} -> {want['name']!r} "
                    f"(#{cur_color} -> #{color})"
                )
                if args.apply:
                    enc = urllib.parse.quote(cur["name"], safe="")
                    gh_api(
                        f"repos/{args.repo}/labels/{enc}",
                        method="PATCH",
                        payload={"new_name": want["name"], "color": color, "description": desc},
                    )
            else:
                unchanged += 1

    preserved = [lbl["name"] for key, lbl in existing.items() if key not in desired_names]
    if preserved:
        if args.prune:
            for name in sorted(preserved):
                print(f"[{mode}] DELETE label {name!r} (--prune enabled)")
                if args.apply:
                    enc = urllib.parse.quote(name, safe="")
                    gh_api(f"repos/{args.repo}/labels/{enc}", method="DELETE")
        else:
            print(f"[{mode}] PRESERVE {len(preserved)} existing labels not in manifest: {sorted(preserved)}")

    print(f"[{mode}] Summary: create={creates} update={updates} unchanged={unchanged} preserved={len(preserved)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

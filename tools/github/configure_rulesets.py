#!/usr/bin/env python3
"""Idempotent GitHub Ruleset configuration for Zwaan Inference (`main` + `v*` tags).

Defaults to dry-run. Verifies whether required status checks (e.g. `ci-gate`)
have actually been observed on the default branch before allowing `--apply`
to activate them, preventing self-lockout during initial CI rollout.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import gh_api, load_config, write_snapshot


def _ci_gate_observed(repo: str) -> bool:
    runs = gh_api(f"repos/{repo}/actions/runs?per_page=20")
    for run in (runs or {}).get("workflow_runs") or []:
        if run.get("name") == "ci" and run.get("conclusion") == "success":
            return True
    return False


def main() -> int:
    repo_cfg = load_config("repository.json")
    rs_cfg = load_config("rulesets.json")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=f"{repo_cfg['owner']}/{repo_cfg['current_name']}")
    ap.add_argument("--apply", action="store_true", help="Apply changes (default is dry-run)")
    ap.add_argument(
        "--force-unobserved-checks",
        action="store_true",
        help="Allow enabling ci-gate even if workflow 'ci' has not yet succeeded on main",
    )
    ap.add_argument("--snapshot-out", type=Path, default=None)
    args = ap.parse_args()

    mode = "APPLY" if args.apply else "DRY-RUN"
    existing_raw = gh_api(f"repos/{args.repo}/rulesets")
    write_snapshot(args.snapshot_out, {"rulesets_before": existing_raw})
    existing = {r["name"]: r for r in (existing_raw or [])}

    ci_ok = _ci_gate_observed(args.repo)
    print(f"[{mode}] Workflow 'ci' previously observed succeeding on {args.repo}: {ci_ok}")
    if not ci_ok:
        print(
            f"[{mode}] SAFETY NOTICE: 'ci-gate' has not yet run on {args.repo}. "
            "Merge .github/workflows/ci.yml to main first so required status checks do not block PRs."
        )

    for want in rs_cfg["rulesets"]:
        name = want["name"]
        needs_ci = any(r.get("type") == "required_status_checks" for r in want.get("rules", []))
        if name in existing:
            rs_id = existing[name]["id"]
            print(f"[{mode}] PUT repos/{args.repo}/rulesets/{rs_id} (update {name!r})")
            if args.apply:
                if needs_ci and not ci_ok and not args.force_unobserved_checks:
                    print(f"[SKIP] Refusing to enforce unobserved ci-gate on {name!r} without --force-unobserved-checks.")
                    continue
                gh_api(f"repos/{args.repo}/rulesets/{rs_id}", method="PUT", payload=want)
                print(f"[APPLY] Updated ruleset {name!r} (id={rs_id}).")
        else:
            print(f"[{mode}] POST repos/{args.repo}/rulesets (create {name!r}, target={want['target']})")
            if args.apply:
                if needs_ci and not ci_ok and not args.force_unobserved_checks:
                    print(f"[SKIP] Refusing to enforce unobserved ci-gate on {name!r} without --force-unobserved-checks.")
                    continue
                created = gh_api(f"repos/{args.repo}/rulesets", method="POST", payload=want)
                print(f"[APPLY] Created ruleset {name!r} (id={created.get('id')}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

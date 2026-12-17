#!/usr/bin/env python3
"""Read-only GitHub organization and repository inventory for Zwaan Labs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import GhApiError, get_auth_scopes, gh_api, load_config, write_snapshot


def safe_get(endpoint: str, *, paginate: bool = False) -> dict[str, Any] | list[Any]:
    try:
        return gh_api(endpoint, paginate=paginate)
    except GhApiError as exc:
        return {"_error": True, "status_code": exc.status_code, "message": exc.raw_message[:240]}


def main() -> int:
    org_cfg = load_config("organization.json")
    repo_cfg = load_config("repository.json")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--org", default=org_cfg["login"])
    ap.add_argument("--repo", default=f"{repo_cfg['owner']}/{repo_cfg['current_name']}")
    ap.add_argument("--snapshot-out", type=Path, default=None)
    args = ap.parse_args()

    org = safe_get(f"orgs/{args.org}")
    repo = safe_get(f"repos/{args.repo}")
    dot_github = safe_get(f"repos/{args.org}/.github")
    labels = safe_get(f"repos/{args.repo}/labels", paginate=True)
    rulesets = safe_get(f"repos/{args.repo}/rulesets")
    workflows = safe_get(f"repos/{args.repo}/actions/workflows")
    pvr = safe_get(f"repos/{args.repo}/private-vulnerability-reporting")
    org_actions = safe_get(f"orgs/{args.org}/actions/permissions")

    summary = {
        "auth_scopes": sorted(get_auth_scopes()),
        "organization": {
            "login": org.get("login") if isinstance(org, dict) else None,
            "name": org.get("name") if isinstance(org, dict) else None,
            "description": org.get("description") if isinstance(org, dict) else None,
            "blog": org.get("blog") if isinstance(org, dict) else None,
            "public_repos": org.get("public_repos") if isinstance(org, dict) else None,
            "default_repository_permission": org.get("default_repository_permission") if isinstance(org, dict) else None,
            "actions_permissions_status": "error" if isinstance(org_actions, dict) and org_actions.get("_error") else "ok",
            "dot_github_exists": not (isinstance(dot_github, dict) and dot_github.get("_error")),
        },
        "repository": {
            "full_name": repo.get("full_name") if isinstance(repo, dict) else None,
            "default_branch": repo.get("default_branch") if isinstance(repo, dict) else None,
            "description": repo.get("description") if isinstance(repo, dict) else None,
            "topics": repo.get("topics") if isinstance(repo, dict) else None,
            "has_discussions": repo.get("has_discussions") if isinstance(repo, dict) else None,
            "has_wiki": repo.get("has_wiki") if isinstance(repo, dict) else None,
            "delete_branch_on_merge": repo.get("delete_branch_on_merge") if isinstance(repo, dict) else None,
            "private_vulnerability_reporting": pvr.get("enabled") if isinstance(pvr, dict) else None,
            "label_count": len(labels) if isinstance(labels, list) else None,
            "ruleset_count": len(rulesets) if isinstance(rulesets, list) else None,
            "workflow_names": [w.get("name") for w in (workflows.get("workflows") or [])] if isinstance(workflows, dict) else None,
        },
    }
    print(json.dumps(summary, indent=2))
    write_snapshot(args.snapshot_out, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

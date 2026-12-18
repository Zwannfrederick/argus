#!/usr/bin/env python3
"""GitHub-native PR/issue triage for Zwaan Inference (stdlib only, no external services).

Subcommands (all driven by environment variables, never by interpolated event text):

- ``resolve-pr``: map a ``workflow_run`` (CI requested for a pull request) back to its
  open PR number by matching head owner, branch, and exact head SHA. Writes
  ``number=<n>`` to ``$GITHUB_OUTPUT``. Works for fork PRs, where
  ``workflow_run.pull_requests`` is empty.
- ``pr``: apply one ``size: *`` label and post a one-time welcome for first-time
  contributors.
- ``issue``: add ``area:*`` labels derived from Issue Form dropdown answers and post a
  one-time welcome for first-time contributors.

Never closes, merges, or assigns priority/difficulty. PR head code is never executed:
the workflow runs this file from the default branch only.
"""
from __future__ import annotations

import os
import re
import sys
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_policy_check import GitHubApi, count_meaningful_lines, is_bot_account  # noqa: E402

WELCOME_MARKER = "<!-- zwaan-welcome:v1 -->"
FIRST_TIME_ASSOCIATIONS = frozenset({"FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER"})

# (upper bound inclusive, label). Same meaningful-line count as pr_policy_check.py.
SIZE_TIERS = ((10, "size: XS"), (100, "size: S"), (500, "size: M"), (1000, "size: L"))
SIZE_XL = "size: XL"
SIZE_LABELS = frozenset([lbl for _, lbl in SIZE_TIERS] + [SIZE_XL])

# Issue Form answers -> area labels. Keyed by the form's static type label so an
# answer is only interpreted for the form that asked the question.
FORM_AREA_RULES: dict[str, dict[str, dict[str, str]]] = {
    "type: hardware": {
        "Compute Backend": {
            "CUDA": "area: cuda",
            "ROCm / HIP": "area: rocm",
            "Vulkan": "area: vulkan",
            "CPU only": "area: cpu",
        },
    },
    "type: bug": {
        "Execution Mode": {
            "Native in-process (--engine inprocess --engine-backend native)": "area: native-engine",
            "Reference in-process (--engine inprocess --engine-backend reference)": "area: reference-adapter",
            "Reference subprocess (--engine subprocess)": "area: reference-adapter",
            "C99 ABI consumer (include/zwaan_engine.h)": "area: c-abi",
            "Build / Packaging": "area: build-ci",
        },
    },
    "type: model-support": {
        "Target Backend": {
            "Zwaan Native Engine (zero libllama)": "area: native-engine",
            "Temporary Reference Adapter (llama.cpp)": "area: reference-adapter",
            "Control-Plane Planner / GGUF Inspector": "area: rust-control-plane",
        },
    },
}

def welcome_pr(repo: str) -> str:
    base = f"https://github.com/{repo}"
    return (
        f"{WELCOME_MARKER}\n"
        "Thanks for your first pull request to Zwaan Inference.\n\n"
        "A maintainer will review it. In the meantime:\n\n"
        f"- CI must pass (`ci-gate`). The local checks are listed in [AGENTS.md]({base}/blob/main/AGENTS.md).\n"
        "- Please complete the AI disclosure and responsibility checklist in the PR template "
        f"([AI_POLICY.md]({base}/blob/main/AI_POLICY.md)).\n"
        "- Report the tests you actually ran and mark anything untested as `NOT TESTED`.\n\n"
        f"See [CONTRIBUTING.md]({base}/blob/main/CONTRIBUTING.md) for review expectations.\n"
    )


def welcome_issue(repo: str) -> str:
    return (
        f"{WELCOME_MARKER}\n"
        "Thanks for opening your first issue in Zwaan Inference. A maintainer will triage it.\n\n"
        "Reproduction steps, exact commands, and hardware details speed this up. "
        f"For usage questions, [Discussions](https://github.com/{repo}/discussions) is usually faster.\n"
    )


def size_label(meaningful_lines: int) -> str:
    for upper, label in SIZE_TIERS:
        if meaningful_lines <= upper:
            return label
    return SIZE_XL


def parse_form_sections(body: str | None) -> dict[str, str]:
    """Parse rendered Issue Form markdown (`### Label` headings followed by the answer)."""
    sections: dict[str, str] = {}
    if not body:
        return sections
    parts = re.split(r"^###\s+(.+?)\s*$", body, flags=re.MULTILINE)
    for i in range(1, len(parts) - 1, 2):
        sections[parts[i].strip()] = parts[i + 1].strip()
    return sections


def issue_area_labels(existing_labels: Iterable[str], body: str | None) -> set[str]:
    labels = set(existing_labels)
    sections = parse_form_sections(body)
    out: set[str] = set()
    for form_label, questions in FORM_AREA_RULES.items():
        if form_label not in labels:
            continue
        for heading, mapping in questions.items():
            answer = sections.get(heading)
            if answer in mapping:
                out.add(mapping[answer])
    return out - labels


def is_first_time(author_association: str, login: str, user_type: str) -> bool:
    return author_association in FIRST_TIME_ASSOCIATIONS and not is_bot_account(login, user_type)


def resolve_pr_number(api: Any, head_owner: str, head_branch: str, head_sha: str) -> int | None:
    if not (head_owner and head_branch and re.fullmatch(r"[0-9a-f]{40}", head_sha)):
        return None
    head = urllib.parse.quote(f"{head_owner}:{head_branch}", safe="")
    for pr in api.paginate(f"/repos/{api.repo}/pulls?state=open&head={head}") or []:
        pr_head = pr.get("head") or {}
        if pr_head.get("sha") != head_sha:
            continue
        base_full = ((pr.get("base") or {}).get("repo") or {}).get("full_name")
        if base_full is not None and str(base_full).lower() != api.repo.lower():
            continue
        pr_ref = pr_head.get("ref")
        if pr_ref is not None and pr_ref != head_branch:
            continue
        pr_owner = (pr_head.get("user") or {}).get("login") or ((pr_head.get("repo") or {}).get("owner") or {}).get("login")
        if pr_owner is not None and str(pr_owner).lower() != head_owner.lower():
            continue
        return int(pr["number"])
    return None


def _post_welcome_once(api: Any, number: int, body: str, *, dry_run: bool) -> None:
    comments = api.paginate(f"/repos/{api.repo}/issues/{number}/comments")
    if any(WELCOME_MARKER in str(c.get("body", "")) for c in comments):
        return
    print(f"#{number}: post first-time contributor welcome")
    if not dry_run:
        api.request("POST", f"/repos/{api.repo}/issues/{number}/comments", {"body": body})


def _add_labels(api: Any, number: int, labels: Iterable[str], *, dry_run: bool) -> None:
    labels = sorted(labels)
    if not labels:
        return
    print(f"#{number}: add labels {labels}")
    if not dry_run:
        api.request("POST", f"/repos/{api.repo}/issues/{number}/labels", {"labels": labels})


def triage_pr(api: Any, number: int, *, dry_run: bool) -> None:
    pr = api.request("GET", f"/repos/{api.repo}/pulls/{number}")
    current = {str(l.get("name", "")) for l in (pr.get("labels") or [])}
    files = api.paginate(f"/repos/{api.repo}/pulls/{number}/files")
    want = size_label(count_meaningful_lines(files))
    for stale in sorted((current & SIZE_LABELS) - {want}):
        print(f"#{number}: remove stale label '{stale}'")
        if not dry_run:
            try:
                api.request("DELETE", f"/repos/{api.repo}/issues/{number}/labels/{urllib.parse.quote(stale, safe='')}")
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
    if want not in current:
        _add_labels(api, number, [want], dry_run=dry_run)
    user = pr.get("user") or {}
    if is_first_time(str(pr.get("author_association", "")), str(user.get("login", "")), str(user.get("type", ""))):
        _post_welcome_once(api, number, welcome_pr(api.repo), dry_run=dry_run)


def triage_issue(api: Any, number: int, *, dry_run: bool) -> None:
    issue = api.request("GET", f"/repos/{api.repo}/issues/{number}")
    if issue.get("pull_request"):
        return
    current = {str(l.get("name", "")) for l in (issue.get("labels") or [])}
    _add_labels(api, number, issue_area_labels(current, issue.get("body")), dry_run=dry_run)
    user = issue.get("user") or {}
    if is_first_time(str(issue.get("author_association", "")), str(user.get("login", "")), str(user.get("type", ""))):
        _post_welcome_once(api, number, welcome_issue(api.repo), dry_run=dry_run)


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    dry_run = os.environ.get("DRY_RUN", "0").strip() == "1"
    if cmd not in {"resolve-pr", "pr", "issue"} or not repo or not token:
        print("usage: triage.py {resolve-pr|pr|issue}; requires GITHUB_REPOSITORY and GITHUB_TOKEN", file=sys.stderr)
        return 2
    api = GitHubApi(repo, token)

    if cmd == "resolve-pr":
        number = resolve_pr_number(
            api,
            os.environ.get("HEAD_OWNER", "").strip(),
            os.environ.get("HEAD_BRANCH", "").strip(),
            os.environ.get("HEAD_SHA", "").strip(),
        )
        if number is None:
            print("No open PR matches this workflow_run head; nothing to triage.")
            return 0
        print(f"Resolved PR #{number}")
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(f"number={number}\n")
        return 0

    raw = os.environ.get("ITEM_NUMBER", "").strip()
    if not raw.isdigit():
        print("ITEM_NUMBER must be an integer", file=sys.stderr)
        return 2
    (triage_pr if cmd == "pr" else triage_issue)(api, int(raw), dry_run=dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

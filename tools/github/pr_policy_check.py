#!/usr/bin/env python3
"""Idempotent, non-destructive Pull Request policy checker for Zwaan Inference.

Designed to run safely from `pull_request_target` using ONLY base-branch code
and GitHub REST API responses (never checking out untrusted PR head code or
interpolating untrusted PR strings in shell commands).

Policy rules:
- Never auto-close any pull request.
- Maintainers with effective repository role `admin` or `maintain` (queried via
  `GET /repos/{owner}/{repo}/collaborators/{username}/permission` `role_name`)
  and bots (`type == "Bot"` or `[bot]`) are exempt from human concurrent-PR limits.
- Raw `MEMBER` or `COLLABORATOR` `author_association` alone NEVER grants exemption.
- Permission API failures fail closed (`None` -> no automatic exemption).
- Explicit per-PR override (`status: pr-limit-override`) and paused statuses
  (`status: blocked`, `status: on hold`) are excluded independently of `CODEOWNERS`.
- New contributors (0 merged PRs): up to 2 active open PRs.
- Returning contributors (>=1 merged PR): up to 3 active open PRs.
- Only PRs strictly newer than the oldest `limit` active PRs are flagged
  (`status: over-pr-limit`); older valid PRs are never blocked.
- Re-evaluates all open PRs by the same author on `closed`, `labeled`,
  `unlabeled`, `opened`, `reopened`, and `synchronize` events so labels clear
  automatically once an author drops back within the limit.
- Meaningful PR size guidance (>500 / >1000 lines) excludes lockfiles, patch
  diffs, binary assets, generated files, and historical measurement JSONs.
- Maintains at most one marker-tagged comment (`<!-- zwaan-pr-policy:v1 -->`)
  per PR.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable

COMMENT_MARKER = "<!-- zwaan-pr-policy:v1 -->"
OVER_LIMIT_LABEL = "status: over-pr-limit"
EXEMPT_STATUS_LABELS = frozenset({"status: blocked", "status: on hold", "status: pr-limit-override"})
MAINTAINER_ROLE_NAMES = frozenset({"admin", "maintain"})

NEW_CONTRIBUTOR_LIMIT = 2
RETURNING_CONTRIBUTOR_LIMIT = 3
SIZE_LARGE_THRESHOLD = 500
SIZE_XL_THRESHOLD = 1000

EXCLUDED_FILE_PATTERNS = (
    re.compile(r"(^|/)Cargo\.lock$"),
    re.compile(r"(^|/)(package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|uv\.lock)$"),
    re.compile(r"\.patch$"),
    re.compile(r"^docs/measurements/"),
    re.compile(r"^assets/branding/"),
    re.compile(r"(^|/)[^/]*(\.generated\.|_generated\.)"),
    re.compile(r"\.(png|jpg|jpeg|webp|ico|svg|pdf|gguf)$", re.IGNORECASE),
)


@dataclass(frozen=True)
class PrSummary:
    number: int
    author: str
    author_type: str
    author_association: str
    created_at: str
    draft: bool
    labels: frozenset[str]


@dataclass(frozen=True)
class PolicyDecision:
    pr_number: int
    exempt: bool
    exempt_reason: str
    limit: int
    active_pr_numbers: tuple[int, ...]
    over_limit: bool
    meaningful_lines: int | None
    size_tier: str  # "ok", "large", "xl", "unknown"

    def render_comment(self) -> str | None:
        sections: list[str] = []
        if self.over_limit:
            active_list = ", ".join(f"#{n}" for n in self.active_pr_numbers)
            sections.append(
                f"### Concurrent PR Limit Notice\n\n"
                f"To keep review turnaround healthy, contributors are limited to **{self.limit}** active open pull requests "
                f"(active open PRs: {active_list}; drafts count, while `status: blocked`, `status: on hold`, and maintainer `status: pr-limit-override` PRs are excluded).\n\n"
                f"This PR has been tagged `{OVER_LIMIT_LABEL}` and **will not be auto-closed**. "
                f"Older open PRs remain unaffected. Once an earlier PR is merged, closed, or marked on hold, "
                f"this notice will clear automatically."
            )
        if self.size_tier == "xl" and self.meaningful_lines is not None:
            sections.append(
                f"### PR Size Guidance (`{self.meaningful_lines}` meaningful lines)\n\n"
                f"This PR modifies more than **{SIZE_XL_THRESHOLD}** meaningful lines (excluding lockfiles, patches, and generated/binary assets). "
                f"Consider splitting it into smaller, self-contained PRs unless the scope is atomic and documented in the summary."
            )
        elif self.size_tier == "large" and self.meaningful_lines is not None:
            sections.append(
                f"### PR Size Guidance (`{self.meaningful_lines}` meaningful lines)\n\n"
                f"This PR modifies more than **{SIZE_LARGE_THRESHOLD}** meaningful lines (excluding lockfiles, patches, and generated/binary assets). "
                f"A concise reviewer walkthrough in the PR description helps speed up review."
            )
        if not sections:
            return None
        return COMMENT_MARKER + "\n" + "\n\n".join(sections) + "\n"


def is_bot_account(login: str, user_type: str) -> bool:
    return user_type == "Bot" or login.lower().endswith("[bot]")


def is_maintainer_role(role_name: str | None) -> bool:
    """Only effective repository `admin` or `maintain` roles grant maintainer exemption."""
    if not isinstance(role_name, str):
        return False
    return role_name.strip().lower() in MAINTAINER_ROLE_NAMES


def is_exempt_pr_status(labels: Iterable[str]) -> bool:
    lowered = {lbl.strip().lower() for lbl in labels}
    return bool(lowered & EXEMPT_STATUS_LABELS)


def is_excluded_file(filename: str) -> bool:
    return any(pat.search(filename) for pat in EXCLUDED_FILE_PATTERNS)


def count_meaningful_lines(files: Iterable[dict[str, Any]]) -> int:
    total = 0
    for f in files:
        name = str(f.get("filename", ""))
        if is_excluded_file(name):
            continue
        # Binary files omit textual patch hunks in GitHub's PR files API.
        if f.get("patch") is None and f.get("changes", 0) == 0:
            continue
        total += int(f.get("additions", 0)) + int(f.get("deletions", 0))
    return total


def classify_size(meaningful_lines: int | None) -> str:
    if meaningful_lines is None:
        return "unknown"
    if meaningful_lines > SIZE_XL_THRESHOLD:
        return "xl"
    if meaningful_lines > SIZE_LARGE_THRESHOLD:
        return "large"
    return "ok"


def evaluate_author_prs(
    author_open_prs: list[PrSummary],
    *,
    has_merged_pr: bool,
    author_role_name: str | None = None,
    meaningful_lines_by_pr: dict[int, int] | None = None,
) -> dict[int, PolicyDecision]:
    """Evaluate every open PR by one author deterministically (oldest PRs kept valid).

    Maintainer exemption requires an explicit effective repository `role_name`
    in `{"admin", "maintain"}`. Raw `author_association` (`MEMBER`,
    `COLLABORATOR`, etc.) never grants automatic exemption, and `None` (API
    failure) fails closed.
    """
    meaningful_lines_by_pr = meaningful_lines_by_pr or {}
    if not author_open_prs:
        return {}

    sample = author_open_prs[0]
    if is_bot_account(sample.author, sample.author_type):
        return {
            pr.number: PolicyDecision(
                pr_number=pr.number,
                exempt=True,
                exempt_reason="bot",
                limit=0,
                active_pr_numbers=(),
                over_limit=False,
                meaningful_lines=meaningful_lines_by_pr.get(pr.number),
                size_tier="ok",
            )
            for pr in author_open_prs
        }

    is_maintainer = is_maintainer_role(author_role_name)
    limit = RETURNING_CONTRIBUTOR_LIMIT if has_merged_pr else NEW_CONTRIBUTOR_LIMIT

    ordered = sorted(author_open_prs, key=lambda p: (p.created_at, p.number))
    active = [pr for pr in ordered if not is_exempt_pr_status(pr.labels)]
    active_nums = tuple(pr.number for pr in active)
    allowed_set = set(active_nums[:limit])

    decisions: dict[int, PolicyDecision] = {}
    for pr in ordered:
        lines = meaningful_lines_by_pr.get(pr.number)
        size_tier = classify_size(lines)
        if is_maintainer:
            decisions[pr.number] = PolicyDecision(
                pr_number=pr.number,
                exempt=True,
                exempt_reason="maintainer",
                limit=limit,
                active_pr_numbers=active_nums,
                over_limit=False,
                meaningful_lines=lines,
                size_tier=size_tier,
            )
            continue

        status_exempt = is_exempt_pr_status(pr.labels)
        over = (not status_exempt) and (pr.number not in allowed_set)
        decisions[pr.number] = PolicyDecision(
            pr_number=pr.number,
            exempt=status_exempt,
            exempt_reason="status_exempt" if status_exempt else "",
            limit=limit,
            active_pr_numbers=active_nums,
            over_limit=over,
            meaningful_lines=lines,
            size_tier=size_tier,
        )
    return decisions


class GitHubApi:
    def __init__(self, repo: str, token: str) -> None:
        self.repo = repo
        self.token = token

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        url = f"https://api.github.com{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "zwaan-pr-policy/1",
                **({"Content-Type": "application/json"} if data is not None else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return json.loads(raw) if raw.strip() else None

    def paginate(self, path: str) -> list[Any]:
        out: list[Any] = []
        page = 1
        sep = "&" if "?" in path else "?"
        while page <= 20:
            chunk = self.request("GET", f"{path}{sep}per_page=100&page={page}")
            if not isinstance(chunk, list) or not chunk:
                break
            out.extend(chunk)
            if len(chunk) < 100:
                break
            page += 1
        return out


def _to_summary(raw: dict[str, Any]) -> PrSummary:
    user = raw.get("user") or {}
    return PrSummary(
        number=int(raw["number"]),
        author=str(user.get("login", "")),
        author_type=str(user.get("type", "User")),
        author_association=str(raw.get("author_association", "NONE")),
        created_at=str(raw.get("created_at", "")),
        draft=bool(raw.get("draft", False)),
        labels=frozenset(str(l.get("name", "")) for l in (raw.get("labels") or [])),
    )


def fetch_effective_role_name(api: Any, username: str) -> str | None:
    """Query effective repository role_name; fail closed (None) on any API error."""
    if not username or not username.strip():
        return None
    encoded = urllib.parse.quote(username.strip(), safe="")
    try:
        res = api.request("GET", f"/repos/{api.repo}/collaborators/{encoded}/permission")
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        print(
            f"[warn] permission lookup failed for user (fail-closed, no automatic exemption): {exc}",
            file=sys.stderr,
        )
        return None
    if not isinstance(res, dict):
        return None
    role = res.get("role_name")
    if not isinstance(role, str) or not role.strip():
        return None
    return role.strip().lower()


def _sync_pr_feedback(api: GitHubApi, pr: PrSummary, decision: PolicyDecision, *, dry_run: bool) -> None:
    has_label = any(lbl.lower() == OVER_LIMIT_LABEL for lbl in pr.labels)
    if decision.over_limit and not has_label:
        print(f"PR #{pr.number}: add label '{OVER_LIMIT_LABEL}'")
        if not dry_run:
            api.request("POST", f"/repos/{api.repo}/issues/{pr.number}/labels", {"labels": [OVER_LIMIT_LABEL]})
    elif not decision.over_limit and has_label:
        print(f"PR #{pr.number}: remove label '{OVER_LIMIT_LABEL}'")
        if not dry_run:
            encoded = urllib.parse.quote(OVER_LIMIT_LABEL, safe="")
            try:
                api.request("DELETE", f"/repos/{api.repo}/issues/{pr.number}/labels/{encoded}")
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise

    comments = api.paginate(f"/repos/{api.repo}/issues/{pr.number}/comments")
    existing = next((c for c in comments if COMMENT_MARKER in str(c.get("body", ""))), None)
    desired = decision.render_comment()

    if desired is not None:
        if existing is None:
            print(f"PR #{pr.number}: create policy comment")
            if not dry_run:
                api.request("POST", f"/repos/{api.repo}/issues/{pr.number}/comments", {"body": desired})
        elif str(existing.get("body", "")).strip() != desired.strip():
            print(f"PR #{pr.number}: update policy comment #{existing['id']}")
            if not dry_run:
                api.request("PATCH", f"/repos/{api.repo}/issues/comments/{existing['id']}", {"body": desired})
    elif existing is not None:
        resolved = COMMENT_MARKER + "\nPolicy checks are now clear for this pull request.\n"
        if str(existing.get("body", "")).strip() != resolved.strip():
            print(f"PR #{pr.number}: mark policy comment #{existing['id']} resolved")
            if not dry_run:
                api.request("PATCH", f"/repos/{api.repo}/issues/comments/{existing['id']}", {"body": resolved})


def main() -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    pr_num_raw = os.environ.get("PR_NUMBER", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    dry_run = os.environ.get("DRY_RUN", "0").strip() == "1"

    if not repo or not pr_num_raw.isdigit() or not token:
        print("Required env vars: GITHUB_REPOSITORY, PR_NUMBER (int), GITHUB_TOKEN", file=sys.stderr)
        return 2

    pr_number = int(pr_num_raw)
    api = GitHubApi(repo, token)
    target_raw = api.request("GET", f"/repos/{repo}/pulls/{pr_number}")
    target = _to_summary(target_raw)

    open_prs_raw = api.paginate(f"/repos/{repo}/pulls?state=open&sort=created&direction=asc")
    author_open = [_to_summary(p) for p in open_prs_raw if (p.get("user") or {}).get("login") == target.author]

    if not author_open:
        print(f"No open PRs remaining for author @{target.author}.")
        return 0

    q = urllib.parse.quote(f"repo:{repo} is:pr is:merged author:{target.author}", safe="")
    search_res = api.request("GET", f"/search/issues?q={q}&per_page=1")
    has_merged = int((search_res or {}).get("total_count", 0)) > 0

    lines_by_pr: dict[int, int] = {}
    if any(p.number == pr_number for p in author_open):
        pr_files = api.paginate(f"/repos/{repo}/pulls/{pr_number}/files")
        lines_by_pr[pr_number] = count_meaningful_lines(pr_files)

    author_role_name: str | None = None
    if not is_bot_account(target.author, target.author_type):
        author_role_name = fetch_effective_role_name(api, target.author)

    decisions = evaluate_author_prs(
        author_open,
        has_merged_pr=has_merged,
        author_role_name=author_role_name,
        meaningful_lines_by_pr=lines_by_pr,
    )
    for pr in author_open:
        _sync_pr_feedback(api, pr, decisions[pr.number], dry_run=dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit and invariant tests for GitHub-native triage automation (tools/github/triage.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "github"))

import triage  # noqa: E402

GITHUB_DIR = REPO / ".github"
MANIFEST = {l["name"] for l in json.loads((REPO / "tools/github/config/labels.json").read_text())["labels"]}


class FakeApi:
    def __init__(self, repo: str = "zwaan-labs/zwaan-inference", **routes: Any) -> None:
        self.repo = repo
        self.routes = routes
        self.calls: list[tuple[str, str, Any]] = []

    def request(self, method: str, path: str, body: Any = None) -> Any:
        self.calls.append((method, path, body))
        return self.routes.get(f"{method} {path}")

    def paginate(self, path: str) -> list[Any]:
        self.calls.append(("PAGINATE", path, None))
        return self.routes.get(f"PAGINATE {path}", [])

    def writes(self) -> list[tuple[str, str, Any]]:
        return [c for c in self.calls if c[0] in {"POST", "DELETE", "PATCH", "PUT"}]


@pytest.mark.parametrize(
    "lines,label",
    [(0, "size: XS"), (10, "size: XS"), (11, "size: S"), (100, "size: S"), (101, "size: M"),
     (500, "size: M"), (501, "size: L"), (1000, "size: L"), (1001, "size: XL")],
)
def test_size_label_boundaries(lines: int, label: str) -> None:
    assert triage.size_label(lines) == label


def test_all_automation_labels_exist_in_manifest() -> None:
    assert triage.SIZE_LABELS <= MANIFEST
    for questions in triage.FORM_AREA_RULES.values():
        for mapping in questions.values():
            assert set(mapping.values()) <= MANIFEST
    assert set(triage.FORM_AREA_RULES) <= MANIFEST
    labeler = yaml.safe_load((GITHUB_DIR / "labeler.yml").read_text())
    assert set(labeler) <= MANIFEST
    drafter = yaml.safe_load((GITHUB_DIR / "release-drafter.yml").read_text())
    assert "exclude-labels" not in drafter, "Use v8 pre-exclude category instead of deprecated exclude-labels"
    for cat in drafter["categories"]:
        assert "label" not in cat and "labels" not in cat, f"Use v8 'when' condition in category: {cat}"
        when = cat.get("when") or {}
        cat_labels = ([when["label"]] if "label" in when else []) + list(when.get("labels") or [])
        assert cat_labels, f"Category missing v8 when.label/labels: {cat}"
        if cat.get("type") != "pre-exclude":
            assert set(cat_labels) <= MANIFEST, cat
    for legacy_var in ("$TITLE", "$NUMBER", "$AUTHOR"):
        assert legacy_var not in drafter.get("change-template", ""), f"Legacy v7 var {legacy_var} in change-template"
    dependabot = yaml.safe_load((GITHUB_DIR / "dependabot.yml").read_text())
    for upd in dependabot["updates"]:
        assert "dependencies" in upd["labels"]
        assert set(upd["labels"]) <= MANIFEST


def test_automation_never_infers_priority_or_difficulty() -> None:
    produced = set(triage.SIZE_LABELS)
    for questions in triage.FORM_AREA_RULES.values():
        for mapping in questions.values():
            produced |= set(mapping.values())
    produced |= set(yaml.safe_load((GITHUB_DIR / "labeler.yml").read_text()))
    for lbl in produced:
        assert not lbl.startswith("priority:")
        assert lbl not in {"good first issue", "help wanted"}


def test_form_rules_match_real_issue_form_dropdowns() -> None:
    forms = {}
    for f in (GITHUB_DIR / "ISSUE_TEMPLATE").glob("*.yml"):
        data = yaml.safe_load(f.read_text())
        if isinstance(data, dict) and "body" in data:
            for lbl in data.get("labels", []):
                forms[lbl] = data
    for form_label, questions in triage.FORM_AREA_RULES.items():
        body = forms[form_label]["body"]
        dropdowns = {b["attributes"]["label"]: b["attributes"]["options"] for b in body if b.get("type") == "dropdown"}
        for heading, mapping in questions.items():
            assert heading in dropdowns, f"{form_label}: missing dropdown {heading!r}"
            assert set(mapping) <= set(dropdowns[heading]), f"{form_label}/{heading}: stale options"


def test_issue_area_labels_from_rendered_form() -> None:
    body = "### Compute Backend\n\nCUDA\n\n### Overall Result\n\nPass (build + inference verified)\n"
    assert triage.issue_area_labels({"type: hardware", "status: needs-triage"}, body) == {"area: cuda"}
    # Same answer under a different form is ignored; existing labels are not re-added.
    assert triage.issue_area_labels({"type: bug"}, body) == set()
    assert triage.issue_area_labels({"type: hardware", "area: cuda"}, body) == set()
    assert triage.issue_area_labels({"type: hardware"}, "### Compute Backend\n\nMetal\n") == set()
    assert triage.issue_area_labels({"type: hardware"}, None) == set()


def test_resolve_pr_requires_exact_head_sha_and_repo_match() -> None:
    sha = "a" * 40
    path = "/repos/zwaan-labs/zwaan-inference/pulls?state=open&head=fork-user%3Afeature"
    api = FakeApi(**{
        f"PAGINATE {path}": [
            {"number": 7, "head": {"sha": "b" * 40, "ref": "feature", "user": {"login": "fork-user"}},
             "base": {"repo": {"full_name": "zwaan-labs/zwaan-inference"}}},
            {"number": 8, "head": {"sha": sha, "ref": "feature", "user": {"login": "fork-user"}},
             "base": {"repo": {"full_name": "other-org/wrong-repo"}}},
            {"number": 9, "head": {"sha": sha, "ref": "feature", "user": {"login": "fork-user"}},
             "base": {"repo": {"full_name": "zwaan-labs/zwaan-inference"}}},
        ]
    })
    assert triage.resolve_pr_number(api, "fork-user", "feature", sha) == 9
    assert triage.resolve_pr_number(api, "fork-user", "feature", "c" * 40) is None
    assert triage.resolve_pr_number(api, "fork-user", "feature", "not-a-sha") is None
    assert triage.resolve_pr_number(api, "", "feature", sha) is None


def test_dependabot_pr_resolution_and_triage_skips_welcome() -> None:
    sha = "d" * 40
    branch = "dependabot/cargo/rust/tokio-1.54.2"
    path = "/repos/zwaan-labs/zwaan-inference/pulls?state=open&head=zwaan-labs%3Adependabot%2Fcargo%2Frust%2Ftokio-1.54.2"
    r = "/repos/zwaan-labs/zwaan-inference"
    api = FakeApi(**{
        f"PAGINATE {path}": [{
            "number": 4,
            "head": {"sha": sha, "ref": branch, "user": {"login": "zwaan-labs"}},
            "base": {"repo": {"full_name": "zwaan-labs/zwaan-inference"}},
        }],
        f"GET {r}/pulls/4": {
            "labels": [{"name": "dependencies"}, {"name": "type: maintenance"}],
            "author_association": "FIRST_TIME_CONTRIBUTOR",
            "user": {"login": "dependabot[bot]", "type": "Bot"},
        },
        f"PAGINATE {r}/pulls/4/files": [
            {"filename": "rust/Cargo.toml", "additions": 1, "deletions": 1, "patch": "@@"},
            {"filename": "rust/Cargo.lock", "additions": 40, "deletions": 40, "patch": "@@"},
        ],
        f"PAGINATE {r}/issues/4/comments": [],
    })
    assert triage.resolve_pr_number(api, "zwaan-labs", branch, sha) == 4
    triage.triage_pr(api, 4, dry_run=False)
    assert api.writes() == [("POST", f"{r}/issues/4/labels", {"labels": ["size: XS"]})]


def test_issue_welcome_not_repeated_when_marker_present() -> None:
    r = "/repos/zwaan-labs/zwaan-inference"
    api = FakeApi(**{
        f"GET {r}/issues/10": {
            "labels": [{"name": "type: hardware"}, {"name": "area: cuda"}],
            "body": "### Compute Backend\n\nCUDA\n",
            "author_association": "FIRST_TIMER",
            "user": {"login": "first-reporter", "type": "User"},
        },
        f"PAGINATE {r}/issues/10/comments": [{"body": f"{triage.WELCOME_MARKER}\nWelcome"}],
    })
    triage.triage_issue(api, 10, dry_run=False)
    assert api.writes() == []


def _pr_api(labels: list[str], association: str, comments: list[dict], files: list[dict], user_type: str = "User") -> FakeApi:
    r = "/repos/zwaan-labs/zwaan-inference"
    return FakeApi(**{
        f"GET {r}/pulls/5": {"labels": [{"name": n} for n in labels], "author_association": association,
                             "user": {"login": "newbie", "type": user_type}},
        f"PAGINATE {r}/pulls/5/files": files,
        f"PAGINATE {r}/issues/5/comments": comments,
    })


def test_triage_pr_replaces_stale_size_label_and_welcomes_once() -> None:
    files = [{"filename": "rust/src/a.rs", "additions": 30, "deletions": 5, "patch": "@@"},
             {"filename": "rust/Cargo.lock", "additions": 900, "deletions": 0, "patch": "@@"}]
    api = _pr_api(["size: XL", "area: rust-control-plane"], "FIRST_TIME_CONTRIBUTOR", [], files)
    triage.triage_pr(api, 5, dry_run=False)
    w = api.writes()
    assert ("DELETE", "/repos/zwaan-labs/zwaan-inference/issues/5/labels/size%3A%20XL", None) in w
    assert ("POST", "/repos/zwaan-labs/zwaan-inference/issues/5/labels", {"labels": ["size: S"]}) in w
    welcome = [c for c in w if c[1].endswith("/issues/5/comments")]
    assert len(welcome) == 1 and triage.WELCOME_MARKER in welcome[0][2]["body"]
    assert "https://github.com/zwaan-labs/zwaan-inference/blob/main/AI_POLICY.md" in welcome[0][2]["body"]
    # No merge, close, or assignment calls of any kind.
    assert not any("/merge" in c[1] or (c[2] or {}).get("state") == "closed" or "assignees" in c[1] for c in w)


def test_triage_pr_is_idempotent_and_skips_bots_and_returning_contributors() -> None:
    files = [{"filename": "README.md", "additions": 3, "deletions": 1, "patch": "@@"}]
    marker = [{"body": triage.WELCOME_MARKER + "\nhi"}]
    api = _pr_api(["size: XS"], "FIRST_TIME_CONTRIBUTOR", marker, files)
    triage.triage_pr(api, 5, dry_run=False)
    assert api.writes() == []
    assert _run_writes(_pr_api(["size: XS"], "CONTRIBUTOR", [], files)) == []
    assert _run_writes(_pr_api(["size: XS"], "FIRST_TIME_CONTRIBUTOR", [], files, user_type="Bot")) == []


def _run_writes(api: FakeApi) -> list:
    triage.triage_pr(api, 5, dry_run=False)
    return api.writes()


def test_triage_issue_skips_pull_requests_and_respects_dry_run() -> None:
    r = "/repos/zwaan-labs/zwaan-inference"
    api = FakeApi(**{f"GET {r}/issues/3": {"pull_request": {}, "labels": []}})
    triage.triage_issue(api, 3, dry_run=False)
    assert api.writes() == []
    api = FakeApi(**{f"GET {r}/issues/4": {"labels": [{"name": "type: hardware"}], "body": "### Compute Backend\n\nVulkan\n",
                                         "author_association": "FIRST_TIMER", "user": {"login": "x", "type": "User"}}})
    triage.triage_issue(api, 4, dry_run=True)
    assert api.writes() == []


def test_triage_workflow_security_invariants() -> None:
    text = (GITHUB_DIR / "workflows" / "triage.yml").read_text()
    data = yaml.safe_load(text)
    on = data.get("on", data.get(True))
    assert "pull_request_target" not in on and "pull_request" not in on
    assert on["workflow_run"]["workflows"] == ["ci"]
    assert data["permissions"] == {}
    assert data["jobs"]["pr"]["permissions"] == {"contents": "read", "pull-requests": "write"}
    assert data["jobs"]["issue"]["permissions"] == {"contents": "read", "issues": "write"}
    for job in data["jobs"].values():
        for step in job["steps"]:
            if "actions/checkout@" in str(step.get("uses", "")):
                assert step["with"]["ref"] == "${{ github.event.repository.default_branch }}"
                assert step["with"]["persist-credentials"] is False
            # Event-controlled strings may only appear in env:, never inside run: scripts.
            assert "github.event" not in str(step.get("run", ""))
    assert "head_sha }}" not in str([s.get("with", {}) for j in data["jobs"].values() for s in j["steps"]])
    assert "download-artifact" not in text
    assert "actions/cache" not in text


def test_release_drafter_cannot_publish() -> None:
    data = yaml.safe_load((GITHUB_DIR / "workflows" / "release-drafter.yml").read_text())
    on = data.get("on", data.get(True))
    assert set(on) == {"push", "workflow_dispatch"} and on["push"]["branches"] == ["main"]
    assert data["permissions"] == {}
    assert data["jobs"]["update-draft"]["permissions"] == {"contents": "write", "pull-requests": "read"}
    cfg = yaml.safe_load((GITHUB_DIR / "release-drafter.yml").read_text())
    assert cfg.get("publish") in (None, False)
    # Placeholder tag can never satisfy publish-pypi.yml's vX.Y.Z[-pre.N] tag check.
    assert not cfg["tag-template"].startswith("v")

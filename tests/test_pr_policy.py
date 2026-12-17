"""Unit tests for tools/github/pr_policy_check.py covering all edge cases."""

from __future__ import annotations

import importlib.util
import sys
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("pr_policy_check", REPO / "tools/github/pr_policy_check.py")
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


def _pr(
    num: int,
    *,
    author: str = "alice",
    user_type: str = "User",
    assoc: str = "NONE",
    created_at: str | None = None,
    draft: bool = False,
    labels: tuple[str, ...] = (),
):
    return MOD.PrSummary(
        number=num,
        author=author,
        author_type=user_type,
        author_association=assoc,
        created_at=created_at or f"2026-12-0{num}T00:00:00Z",
        draft=draft,
        labels=frozenset(labels),
    )


def test_new_contributor_limit_keeps_oldest_two_valid_and_includes_drafts():
    prs = [_pr(1, draft=True), _pr(2), _pr(3)]
    res = MOD.evaluate_author_prs(prs, has_merged_pr=False, author_role_name="read")
    assert res[1].over_limit is False
    assert res[2].over_limit is False
    assert res[3].over_limit is True
    comment = res[3].render_comment()
    assert comment and MOD.COMMENT_MARKER in comment and "will not be auto-closed" in comment
    assert res[1].render_comment() is None


def test_returning_contributor_gets_limit_three():
    prs = [_pr(1), _pr(2), _pr(3), _pr(4)]
    res = MOD.evaluate_author_prs(prs, has_merged_pr=True, author_role_name="read")
    assert [res[n].over_limit for n in (1, 2, 3, 4)] == [False, False, False, True]


def test_blocked_on_hold_and_maintainer_override_prs_excluded_from_limit():
    prs = [
        _pr(1, labels=("status: blocked",)),
        _pr(2, labels=("status: on hold",)),
        _pr(3, labels=("status: pr-limit-override",)),
        _pr(4),
        _pr(5),
    ]
    # Works even when permission API lookup failed (author_role_name=None).
    res = MOD.evaluate_author_prs(prs, has_merged_pr=False, author_role_name=None)
    assert all(not res[n].over_limit for n in (1, 2, 3, 4, 5))
    assert res[1].exempt and res[2].exempt and res[3].exempt
    assert not res[4].exempt and not res[5].exempt


def test_closing_earlier_pr_clears_newer_pr_on_reevaluation():
    after_close = [_pr(2), _pr(3)]
    res = MOD.evaluate_author_prs(after_close, has_merged_pr=False, author_role_name="none")
    assert res[2].over_limit is False
    assert res[3].over_limit is False


@pytest.mark.parametrize("role_name", ["admin", "maintain", "Admin", "Maintain"])
def test_effective_admin_and_maintain_roles_are_exempt(role_name: str):
    prs = [_pr(i, assoc="NONE") for i in range(1, 6)]
    res = MOD.evaluate_author_prs(prs, has_merged_pr=False, author_role_name=role_name)
    assert all(not d.over_limit and d.exempt and d.exempt_reason == "maintainer" for d in res.values())


@pytest.mark.parametrize("assoc", ["MEMBER", "COLLABORATOR", "OWNER"])
@pytest.mark.parametrize("role_name", [None, "none", "read", "triage", "write", "custom_readonly"])
def test_raw_member_collaborator_or_api_failure_never_grants_automatic_exemption(
    assoc: str,
    role_name: str | None,
):
    prs = [_pr(1, assoc=assoc), _pr(2, assoc=assoc), _pr(3, assoc=assoc)]
    res = MOD.evaluate_author_prs(prs, has_merged_pr=False, author_role_name=role_name)
    assert res[1].over_limit is False
    assert res[2].over_limit is False
    assert res[3].over_limit is True
    assert not res[3].exempt


def test_bots_are_exempt_without_role_lookup():
    bots = [_pr(i, author="dependabot[bot]", user_type="Bot") for i in range(1, 6)]
    res_b = MOD.evaluate_author_prs(bots, has_merged_pr=False, author_role_name=None)
    assert all(not d.over_limit and d.exempt and d.exempt_reason == "bot" for d in res_b.values())


def test_fetch_effective_role_name_parses_roles_and_fails_closed_on_errors():
    class _StubApi:
        repo = "zwaan-labs/zwaan-inference"

        def __init__(self, result=None, exc=None):
            self._result = result
            self._exc = exc
            self.last_path = None

        def request(self, method: str, path: str, body=None):
            self.last_path = (method, path)
            if self._exc is not None:
                raise self._exc
            return self._result

    api_admin = _StubApi({"permission": "admin", "role_name": "admin"})
    assert MOD.fetch_effective_role_name(api_admin, "Zwannfrederick") == "admin"
    assert api_admin.last_path == ("GET", "/repos/zwaan-labs/zwaan-inference/collaborators/Zwannfrederick/permission")

    api_maint = _StubApi({"permission": "write", "role_name": "maintain"})
    assert MOD.fetch_effective_role_name(api_maint, "alice") == "maintain"

    api_write = _StubApi({"permission": "write", "role_name": "write"})
    assert MOD.fetch_effective_role_name(api_write, "bob") == "write"

    # Missing role_name fails closed (never infers maintain from legacy permission="write").
    api_missing = _StubApi({"permission": "admin"})
    assert MOD.fetch_effective_role_name(api_missing, "bob") is None

    # HTTP 403 / 404 / network errors fail closed (None, no exception propagation).
    http_403 = urllib.error.HTTPError("https://api.github.com/x", 403, "Forbidden", {}, None)
    assert MOD.fetch_effective_role_name(_StubApi(exc=http_403), "carol") is None
    assert MOD.fetch_effective_role_name(_StubApi(exc=OSError("timeout")), "carol") is None


def test_pr_policy_is_decoupled_from_codeowners():
    src = (REPO / "tools/github/pr_policy_check.py").read_text(encoding="utf-8")
    assert "CODEOWNERS" not in src or "independently of `CODEOWNERS`" in src
    assert ".github/CODEOWNERS" not in src


def test_meaningful_line_count_excludes_lockfiles_patches_and_generated():
    files = [
        {"filename": "rust/Cargo.lock", "additions": 2000, "deletions": 500, "patch": "@@"},
        {"filename": "integrations/llama.cpp/argus.patch", "additions": 1500, "deletions": 0, "patch": "@@"},
        {"filename": "docs/measurements/g3/out.json", "additions": 3000, "deletions": 0, "patch": "@@"},
        {"filename": "assets/branding/icon-512.png", "additions": 0, "deletions": 0, "changes": 0, "patch": None},
        {"filename": "engine/src/zwaan_abi_shim.cpp", "additions": 420, "deletions": 110, "patch": "@@"},
    ]
    lines = MOD.count_meaningful_lines(files)
    assert lines == 530
    assert MOD.classify_size(lines) == "large"
    assert MOD.classify_size(1001) == "xl"
    assert MOD.classify_size(499) == "ok"

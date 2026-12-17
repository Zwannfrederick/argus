"""Unit tests for tools/github/pr_policy_check.py covering all edge cases."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("pr_policy_check", REPO / "tools/github/pr_policy_check.py")
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
import sys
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
    res = MOD.evaluate_author_prs(prs, has_merged_pr=False)
    assert res[1].over_limit is False
    assert res[2].over_limit is False
    assert res[3].over_limit is True
    comment = res[3].render_comment()
    assert comment and MOD.COMMENT_MARKER in comment and "will not be auto-closed" in comment
    assert res[1].render_comment() is None


def test_returning_contributor_gets_limit_three():
    prs = [_pr(1), _pr(2), _pr(3), _pr(4)]
    res = MOD.evaluate_author_prs(prs, has_merged_pr=True)
    assert [res[n].over_limit for n in (1, 2, 3, 4)] == [False, False, False, True]


def test_blocked_on_hold_and_maintainer_override_prs_excluded_from_limit():
    prs = [
        _pr(1, labels=("status: blocked",)),
        _pr(2, labels=("status: on hold",)),
        _pr(3, labels=("status: pr-limit-override",)),
        _pr(4),
        _pr(5),
    ]
    res = MOD.evaluate_author_prs(prs, has_merged_pr=False)
    assert all(not res[n].over_limit for n in (1, 2, 3, 4, 5))
    assert res[1].exempt and res[2].exempt and res[3].exempt
    assert not res[4].exempt and not res[5].exempt


def test_closing_earlier_pr_clears_newer_pr_on_reevaluation():
    after_close = [_pr(2), _pr(3)]
    res = MOD.evaluate_author_prs(after_close, has_merged_pr=False)
    assert res[2].over_limit is False
    assert res[3].over_limit is False


def test_maintainers_and_bots_are_exempt():
    maint = [_pr(i, assoc="OWNER") for i in range(1, 6)]
    res_m = MOD.evaluate_author_prs(maint, has_merged_pr=True)
    assert all(not d.over_limit and d.exempt for d in res_m.values())

    bots = [_pr(i, author="dependabot[bot]", user_type="Bot") for i in range(1, 6)]
    res_b = MOD.evaluate_author_prs(bots, has_merged_pr=False)
    assert all(not d.over_limit and d.exempt and d.exempt_reason == "bot" for d in res_b.values())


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

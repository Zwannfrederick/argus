"""Packaging and import hygiene invariants for Zwaan Inference (`zwaan` + legacy `argus_cache` shim)."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_no_second_copy_at_the_repository_root():
    """Legacy duplicate directories must not return at repo root."""
    for name in ("core", "models"):
        assert not (REPO / name).exists(), (
            f"{name}/ is back at the repository root, where it can diverge from "
            "zwaan and be installed as a top-level package"
        )


def test_only_expected_packages_are_packaged():
    """Only `zwaan` (canonical SDK) and `argus_cache` (legacy shim) may be packaged."""
    from setuptools import find_packages

    top_level = {
        name.split(".")[0]
        for name in find_packages(where=str(REPO), include=["zwaan*", "argus_cache*"])
    }
    assert top_level == {"zwaan", "argus_cache"}, (
        f"packaging would install {sorted(top_level)}; expected only zwaan and argus_cache"
    )
    all_found = {name.split(".")[0] for name in find_packages(where=str(REPO))}
    assert all_found <= {"zwaan", "argus_cache"}, (
        f"unexpected stray Python packages found at repo root: {sorted(all_found - {'zwaan', 'argus_cache'})}"
    )


def test_scratch_is_excluded_from_test_collection():
    config = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "norecursedirs" in config
    assert "scratch" in config
    assert "experiments" in config


def test_scratch_is_documented_as_unsupported():
    readme = REPO / "scratch" / "README.md"
    assert readme.exists(), "scratch/ must state that it is unsupported"
    assert "not part of the package" in readme.read_text(encoding="utf-8").lower()


def test_package_import_needs_no_torch():
    """Both `zwaan` and legacy `argus_cache` are strictly thin stdlib SDKs."""
    code = "\n".join(
        [
            "import sys, warnings",
            "import zwaan",
            "from zwaan import ZwaanClient",
            "with warnings.catch_warnings(record=True) as w:",
            "    warnings.simplefilter('always')",
            "    import argus_cache",
            "    from argus_cache import ArgusClient",
            "    assert ArgusClient is ZwaanClient",
            "    assert any(issubclass(x.category, DeprecationWarning) for x in w)",
            "banned = {'torch', 'numpy', 'httpx', 'fastapi', 'uvicorn', 'pydantic'}",
            "assert not banned.intersection(sys.modules)",
        ]
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert not (REPO / "argus_cache" / "adapters").exists(), "legacy argus_cache/adapters/ must stay removed"
    assert not (REPO / "argus_cache" / "voc.py").exists(), "legacy argus_cache/voc.py must stay removed"


def test_ci_llama_cpp_rev_matches_readme():
    """Keep CI LLAMA_CPP_REV synced with integrations/llama.cpp/README.md so argus.patch always applies."""
    import re

    ci_wf = REPO / ".github" / "workflows" / "ci.yml"
    wf_path = ci_wf if ci_wf.exists() else (REPO / ".github" / "workflows" / "packaging.yml")
    wf = wf_path.read_text(encoding="utf-8")
    readme = (REPO / "integrations" / "llama.cpp" / "README.md").read_text(encoding="utf-8")
    m_wf = re.search(r"LLAMA_CPP_REV:\s*([0-9a-f]{40})", wf)
    m_rd = re.search(r"Pinned upstream revision:\s*`([0-9a-f]{40})`", readme)
    assert m_wf and m_rd, f"Both {wf_path.name} and integrations/llama.cpp/README.md must pin a 40-char SHA"
    assert m_wf.group(1) == m_rd.group(1), f"CI rev {m_wf.group(1)} != README rev {m_rd.group(1)}"

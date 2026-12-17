"""Packaging and import hygiene invariants for Zwaan Inference (`zwaan`)."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_no_second_copy_at_the_repository_root():
    """Legacy duplicate directories must not return at repo root."""
    for name in ("core", "models"):
        assert not (REPO / name).exists(), (
            f"{name}/ is back at the repository root, where it can diverge from "
            "zwaan and be installed as a top-level package"
        )


def test_only_zwaan_package_is_packaged():
    """Only `zwaan` may be packaged as a Python distribution module."""
    from setuptools import find_packages

    top_level = {
        name.split(".")[0]
        for name in find_packages(where=str(REPO), include=["zwaan*"])
    }
    assert top_level == {"zwaan"}, (
        f"packaging would install {sorted(top_level)}; expected only zwaan"
    )
    all_found = {name.split(".")[0] for name in find_packages(where=str(REPO))}
    assert all_found == {"zwaan"}, (
        f"unexpected stray Python packages found at repo root: {sorted(all_found - {'zwaan'})}"
    )
    assert not (REPO / "argus_cache" / "__init__.py").exists(), (
        "legacy argus_cache Python shim must stay removed (only argus_cache/csrc C++/CUDA sources remain)"
    )
    assert not (REPO / "argus_cache" / "client.py").exists(), (
        "legacy argus_cache/client.py must stay removed"
    )


def test_python_version_matches_pyproject():
    """Keep zwaan.__version__ strictly aligned with pyproject.toml [project].version."""
    import zwaan

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "zwaan-inference"
    assert pyproject["project"]["dependencies"] == []
    assert zwaan.__version__ == pyproject["project"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+|\.dev\d+)?", zwaan.__version__)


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
    """`zwaan` is strictly a thin stdlib SDK with zero third-party runtime dependencies."""
    code = "\n".join(
        [
            "import sys",
            "import zwaan",
            "from zwaan import SseEvent, ZwaanClient, ZwaanClientError",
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

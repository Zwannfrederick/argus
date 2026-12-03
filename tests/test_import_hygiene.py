"""There must be exactly one copy of each module, under argus_cache.

A second copy of a class silently diverges. The root attention wrapper had
drifted 121 lines from the canonical one in argus_cache and lost `pipeline=`
and `balloon_driver=` support entirely -- so anything importing it got a cache
that ignored its own tier configuration, with no error to say so. Root `core/`
and `models/` were reduced to re-export shims to stop that, and removed in
v0.5.2 once nothing imported them: a package that does not exist cannot drift,
and installing the tree no longer puts top-level `core`/`models` names into a
user's environment. These tests hold that line.
"""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_no_second_copy_at_the_repository_root():
    """The duplicate that drifted lived here; it must not come back."""
    for name in ("core", "models"):
        assert not (REPO / name).exists(), (
            f"{name}/ is back at the repository root, where it can diverge from "
            "argus_cache and be installed as a top-level package"
        )


def test_only_argus_cache_is_packaged():
    """The stray top-level package shipped in 0.5.0 and 0.5.1 came from here.

    find_packages() walks the repository, so any directory with an __init__.py
    beside argus_cache/ becomes a top-level package in the user's environment.
    Verifying the built sdist would be stronger, but building it runs setup.py,
    and CUDAExtension resolves CUDA library paths as it is constructed, so that
    check needs CUDA_HOME and stays local.
    """
    from setuptools import find_packages

    top_level = {name.split(".")[0] for name in find_packages(where=str(REPO))}
    assert top_level == {"argus_cache"}, (
        f"packaging would install {sorted(top_level)}; only argus_cache belongs "
        "there, and anything else collides with that name in a user's environment"
    )


def test_scratch_is_excluded_from_test_collection():
    """scratch/ and experiments/ hold throwaway or archived scripts named test_*;
    collecting them would make the suite's pass count meaningless."""
    config = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "norecursedirs" in config
    assert "scratch" in config
    assert "experiments" in config


def test_scratch_is_documented_as_unsupported():
    readme = REPO / "scratch" / "README.md"
    assert readme.exists(), "scratch/ must state that it is unsupported"
    assert "not part of the package" in readme.read_text(encoding="utf-8").lower()


def test_package_import_needs_no_torch():
    """The Python package is strictly a thin stdlib SDK; legacy runtime modules must not return."""
    code = (
        "import sys; import argus_cache; from argus_cache import ArgusClient; "
        "banned = {'torch', 'numpy', 'httpx', 'fastapi', 'uvicorn', 'pydantic'}; "
        "assert not banned.intersection(sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert not (REPO / "argus_cache" / "adapters").exists(), "legacy argus_cache/adapters/ must stay removed"
    assert not (REPO / "argus_cache" / "voc.py").exists(), "legacy argus_cache/voc.py must stay removed"


def test_ci_llama_cpp_rev_matches_readme():
    """Keep packaging.yml LLAMA_CPP_REV synced with integrations/llama.cpp/README.md so argus.patch always applies."""
    import re
    wf = (REPO / ".github" / "workflows" / "packaging.yml").read_text(encoding="utf-8")
    readme = (REPO / "integrations" / "llama.cpp" / "README.md").read_text(encoding="utf-8")
    m_wf = re.search(r"LLAMA_CPP_REV:\s*([0-9a-f]{40})", wf)
    m_rd = re.search(r"Pinned upstream revision:\s*`([0-9a-f]{40})`", readme)
    assert m_wf and m_rd, "Both packaging.yml and integrations/llama.cpp/README.md must pin a 40-char SHA"
    assert m_wf.group(1) == m_rd.group(1), f"CI rev {m_wf.group(1)} != README rev {m_rd.group(1)}"

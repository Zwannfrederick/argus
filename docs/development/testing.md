# Testing Guide

## 1. Rust Control Plane & Daemon Tests

```bash
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --lib --bins -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace
```

Live model integration tests (`tests/native_engine_live.rs`) require built shared libraries (`ZWAAN_NATIVE_ENGINE_LIB` / `ZWAAN_ENGINE_LIB`) and local GGUF fixtures; they skip cleanly when models are absent.

## 2. Python SDK & Packaging Hygiene Tests

```bash
python3 -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py tests/test_pr_policy.py
```

These verify:
- Zero heavy third-party imports (`torch`, `numpy`, `fastapi`, etc.) when importing `zwaan`
- Clean `zwaan-inference` packaging (`zwaan` only, aligned `pyproject.toml` / `zwaan.__version__`, zero legacy `argus_cache` Python shim)
- Loopback JSON/SSE client parsing and error handling
- Sync between CI `LLAMA_CPP_REV` and `integrations/llama.cpp/README.md`
- CI workflow security invariants (SHA pinning, OIDC Trusted Publishing in `publish-pypi.yml`) and PR policy edge cases

## 3. Public C99 ABI & Native Independence Tests

Strict C99 header validation (zero `llama_*`/`ggml_*`/`argus_*` leakage):

```bash
cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi
/tmp/test_zwaan_c99_abi
```

With a built native-only library (`-DZWAAN_BUILD_REFERENCE=OFF`):

```bash
LD_LIBRARY_PATH=/path/to/native-out:/path/to/ggml /tmp/test_zwaan_c99_abi /path/to/native-out/libzwaan_native_engine.so
```

Verify zero `libllama` dependency:

```bash
readelf -d /path/to/native-out/libzwaan_native_*.so | grep NEEDED
nm -D /path/to/native-out/libzwaan_native_*.so | grep -i llama || echo "OK: zero llama"
```

## 4. C++ Unit & Differential Suites

Standalone C++ tests live under `tests/cpp/` (loader corruption/overflow tests, buffer pool tests, admission tests, hardware dedup tests, and G3 differential verifiers). See [`docs/measurements/g3-native-inference/g3-final-report.md`](../measurements/g3-native-inference/g3-final-report.md) for differential test invocation details.

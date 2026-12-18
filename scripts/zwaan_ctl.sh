#!/usr/bin/env bash
# Thin launcher delegating exclusively to the native Rust `zwaan` CLI (zero Python runtime).
set -euo pipefail

SCRIPT_SOURCE="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_SOURCE")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

for candidate in \
    "$PROJECT_ROOT/rust/target/release/zwaan" \
    "$PROJECT_ROOT/rust/target/debug/zwaan" \
    "$(command -v zwaan 2>/dev/null || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
        exec "$candidate" "$@"
    fi
done

echo "ERROR: native Rust 'zwaan' binary not found." >&2
echo "Build or install it without Python via: ./scripts/install_zwaan.sh" >&2
exit 1

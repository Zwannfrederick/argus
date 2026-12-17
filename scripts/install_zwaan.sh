#!/usr/bin/env bash
# Install Zwaan Inference CLI (`zwaan`) and daemon (`zwaand`) binaries to ~/.local/bin.
# Optional --with-legacy-aliases also symlinks legacy `argus` and `argusd` names.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX_BIN="${ZWAAN_INSTALL_BIN:-${HOME}/.local/bin}"
WITH_LEGACY=0

for arg in "$@"; do
    case "$arg" in
        --with-legacy-aliases) WITH_LEGACY=1 ;;
        -h|--help)
            echo "Usage: $0 [--with-legacy-aliases]"
            echo "Builds and installs zwaan and zwaand into \$ZWAAN_INSTALL_BIN (default: ~/.local/bin)."
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$PREFIX_BIN"
cargo build --manifest-path "${REPO_ROOT}/rust/Cargo.toml" --release --bins

install -m 755 "${REPO_ROOT}/rust/target/release/zwaan"  "${PREFIX_BIN}/zwaan"
install -m 755 "${REPO_ROOT}/rust/target/release/zwaand" "${PREFIX_BIN}/zwaand"

if [[ "$WITH_LEGACY" -eq 1 ]]; then
    ln -sf "${PREFIX_BIN}/zwaan"  "${PREFIX_BIN}/argus"
    ln -sf "${PREFIX_BIN}/zwaand" "${PREFIX_BIN}/argusd"
    echo "Installed zwaan, zwaand, and legacy argus/argusd aliases in ${PREFIX_BIN}"
else
    echo "Installed zwaan and zwaand in ${PREFIX_BIN}"
fi

#!/usr/bin/env bash
# Uninstall native ARGUS Rust binaries and optional user systemd unit.
set -euo pipefail

PREFIX="${ARGUS_PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
USER_UNIT_DIR="$HOME/.config/systemd/user"

if command -v systemctl >/dev/null 2>&1; then
    systemctl --user disable --now argusd.service argus-studio.service argus-llm.service argus.target 2>/dev/null || true
fi

if [ -x "$BIN_DIR/argus" ]; then
    "$BIN_DIR/argus" stop >/dev/null 2>&1 || true
fi

rm -f "$BIN_DIR/argus" "$BIN_DIR/argusd"
rm -f "$USER_UNIT_DIR/argusd.service" "$USER_UNIT_DIR/argus-studio.service" \
      "$USER_UNIT_DIR/argus-llm.service" "$USER_UNIT_DIR/argus.target"
if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload 2>/dev/null || true
fi

echo "Removed ARGUS binaries from $BIN_DIR and systemd units from $USER_UNIT_DIR."
echo "Runtime config/logs in ~/.argus_runtime were preserved (remove manually if desired)."

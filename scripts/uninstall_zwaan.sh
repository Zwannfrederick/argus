#!/usr/bin/env bash
# Uninstall Zwaan Inference Rust binaries (`zwaan`, `zwaand`), optional legacy aliases, and systemd unit.
set -euo pipefail

PREFIX="${ZWAAN_PREFIX:-${ARGUS_PREFIX:-$HOME/.local}}"
BIN_DIR="$PREFIX/bin"
USER_UNIT_DIR="$HOME/.config/systemd/user"

if command -v systemctl >/dev/null 2>&1; then
    systemctl --user disable --now zwaand.service argusd.service argus-studio.service argus-llm.service argus.target 2>/dev/null || true
fi

if [ -x "$BIN_DIR/zwaan" ]; then
    "$BIN_DIR/zwaan" stop >/dev/null 2>&1 || true
fi

rm -f "$BIN_DIR/zwaan" "$BIN_DIR/zwaand" "$BIN_DIR/argus" "$BIN_DIR/argusd"
rm -f "$USER_UNIT_DIR/zwaand.service" "$USER_UNIT_DIR/argusd.service" \
      "$USER_UNIT_DIR/argus-studio.service" "$USER_UNIT_DIR/argus-llm.service" "$USER_UNIT_DIR/argus.target"
if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload 2>/dev/null || true
fi

echo "Removed Zwaan binaries from $BIN_DIR and systemd units from $USER_UNIT_DIR."
echo "Runtime config/logs in ~/.config/zwaan (or ~/.argus_runtime) were preserved."

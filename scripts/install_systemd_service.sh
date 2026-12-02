#!/usr/bin/env bash
# Install native Rust `argus`/`argusd` and register the single `argusd.service` user unit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_UNIT_DIR="$HOME/.config/systemd/user"

ARGUS_INSTALL_SYSTEMD=1 "$SCRIPT_DIR/install_argus.sh"

mkdir -p "$HOME/.local/share/applications"
cp -f "$SCRIPT_DIR/systemd/argus-studio.desktop" "$HOME/.local/share/applications/argus-studio.desktop"

# Retire legacy Python systemd units if present from v2.1.x
systemctl --user disable --now argus-studio.service argus-llm.service argus.target 2>/dev/null || true
rm -f "$USER_UNIT_DIR/argus-studio.service" "$USER_UNIT_DIR/argus-llm.service" "$USER_UNIT_DIR/argus.target"
systemctl --user daemon-reload
systemctl --user enable --now argusd.service
systemctl --user status --no-pager argusd.service || true

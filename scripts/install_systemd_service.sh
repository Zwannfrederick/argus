#!/usr/bin/env bash
# Idempotent installer for native Rust `argus`/`argusd` and single `argusd.service` user unit.
# Backs up and cleanly retires any legacy v2.1.x Python/bash units without touching user models,
# chat history, config.json, or calibration profiles.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_UNIT_DIR="$HOME/.config/systemd/user"
BACKUP_ROOT="$HOME/.argus_runtime/backups/systemd-migration-$(date +%Y%m%d-%H%M%S)"

# Stop and disable legacy Python/bash systemd units first (stop restart loops cleanly)
legacy_units=(argus-studio.service argus-llm.service argus.target)
has_legacy=0
for u in "${legacy_units[@]}"; do
    if [ -e "$USER_UNIT_DIR/$u" ] || [ -L "$USER_UNIT_DIR/$u" ]; then
        has_legacy=1
        break
    fi
done

if [ "$has_legacy" -eq 1 ]; then
    mkdir -p "$BACKUP_ROOT/systemd"
    for u in "${legacy_units[@]}"; do
        [ -e "$USER_UNIT_DIR/$u" ] && cp -a "$USER_UNIT_DIR/$u" "$BACKUP_ROOT/systemd/" || true
    done
    [ -d "$USER_UNIT_DIR/argus.target.wants" ] && cp -a "$USER_UNIT_DIR/argus.target.wants" "$BACKUP_ROOT/systemd/" || true
    systemctl --user disable --now argus-studio.service argus-llm.service argus.target 2>/dev/null || true
    rm -f "$USER_UNIT_DIR/argus-studio.service" "$USER_UNIT_DIR/argus-llm.service" "$USER_UNIT_DIR/argus.target"
    rm -rf "$USER_UNIT_DIR/argus.target.wants"
    systemctl --user reset-failed argus-studio.service argus-llm.service argus.target 2>/dev/null || true
    echo "Legacy systemd units backed up to $BACKUP_ROOT/systemd and retired."
fi

# Remove stale broken Waybar script symlink from ~/.local/bin if present
if [ -L "$HOME/.local/bin/argus_waybar.sh" ] && [ ! -e "$HOME/.local/bin/argus_waybar.sh" ]; then
    rm -f "$HOME/.local/bin/argus_waybar.sh"
fi

ARGUS_INSTALL_SYSTEMD=1 "$SCRIPT_DIR/install_argus.sh"

mkdir -p "$HOME/.local/share/applications"
cp -f "$SCRIPT_DIR/systemd/argus-studio.desktop" "$HOME/.local/share/applications/argus-studio.desktop"

systemctl --user daemon-reload
systemctl --user enable --now argusd.service
systemctl --user status --no-pager argusd.service || true

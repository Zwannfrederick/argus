#!/usr/bin/env bash
# Idempotent installer for Zwaan Inference (`zwaan`/`zwaand`) and `zwaand.service` user unit.
# Retires any legacy ARGUS v2.x systemd units without touching user models or config.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_UNIT_DIR="$HOME/.config/systemd/user"
BACKUP_ROOT="${XDG_CONFIG_HOME:-$HOME/.config}/zwaan/backups/systemd-migration-$(date +%Y%m%d-%H%M%S)"

legacy_units=(argusd.service argus-studio.service argus-llm.service argus.target)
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
    systemctl --user disable --now "${legacy_units[@]}" 2>/dev/null || true
    rm -f "$USER_UNIT_DIR/argusd.service" "$USER_UNIT_DIR/argus-studio.service" "$USER_UNIT_DIR/argus-llm.service" "$USER_UNIT_DIR/argus.target"
    rm -rf "$USER_UNIT_DIR/argus.target.wants"
    systemctl --user reset-failed "${legacy_units[@]}" 2>/dev/null || true
    echo "Legacy ARGUS systemd units backed up to $BACKUP_ROOT/systemd and retired."
fi

ZWAAN_INSTALL_BIN="${ZWAAN_INSTALL_BIN:-$HOME/.local/bin}" "$SCRIPT_DIR/install_zwaan.sh"

mkdir -p "$USER_UNIT_DIR"
cp -f "$SCRIPT_DIR/systemd/zwaand.service" "$USER_UNIT_DIR/zwaand.service"
systemctl --user daemon-reload
systemctl --user enable --now zwaand.service
systemctl --user status --no-pager zwaand.service || true

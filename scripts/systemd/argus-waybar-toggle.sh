#!/usr/bin/env bash
# Minimal Waybar right-click toggle wrapper for native `argusd.service`.
set -euo pipefail

if systemctl --user is-active --quiet argusd.service; then
    systemctl --user stop argusd.service
else
    systemctl --user start argusd.service
fi
pkill -RTMIN+8 waybar 2>/dev/null || true

#!/usr/bin/env bash
# Install native ARGUS Rust binaries (`argus`, `argusd`) without requiring Python.
# Note: GPU inference still requires a compatible NVIDIA driver / CUDA runtime and a
# compiled `llama-server` (+ libargus) binary — this script does NOT hide that dependency.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PREFIX="${ARGUS_PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
USER_UNIT_DIR="$HOME/.config/systemd/user"
BUILD_PROFILE="${ARGUS_BUILD_PROFILE:-release}"
CARGO_JOBS="${CARGO_BUILD_JOBS:-2}"

echo "Building ARGUS Rust binaries (profile=$BUILD_PROFILE, jobs=$CARGO_JOBS)..."
if [ "$BUILD_PROFILE" = "release" ]; then
    CARGO_BUILD_JOBS="$CARGO_JOBS" cargo build --manifest-path "$REPO_ROOT/rust/Cargo.toml" --release --bins
    OUT_DIR="$REPO_ROOT/rust/target/release"
else
    CARGO_BUILD_JOBS="$CARGO_JOBS" cargo build --manifest-path "$REPO_ROOT/rust/Cargo.toml" --bins
    OUT_DIR="$REPO_ROOT/rust/target/debug"
fi

mkdir -p "$BIN_DIR" "$HOME/.argus_runtime"
# Remove legacy symlink (e.g. old scripts/argus_ctl.sh) cleanly before installing binary
rm -f "$BIN_DIR/argus" "$BIN_DIR/argusd" "$BIN_DIR/argus-waybar-toggle"
install -m 0755 "$OUT_DIR/argus" "$BIN_DIR/argus"
install -m 0755 "$OUT_DIR/argusd" "$BIN_DIR/argusd"
if [ -f "$SCRIPT_DIR/systemd/argus-waybar-toggle.sh" ]; then
    install -m 0755 "$SCRIPT_DIR/systemd/argus-waybar-toggle.sh" "$BIN_DIR/argus-waybar-toggle"
fi

if [ "${ARGUS_INSTALL_SYSTEMD:-0}" = "1" ]; then
    mkdir -p "$USER_UNIT_DIR"
    cat > "$USER_UNIT_DIR/argusd.service" <<EOF
[Unit]
Description=ARGUS Rust Control-Plane Daemon & Embedded WebUI
After=network.target

[Service]
Type=simple
Environment="ARGUS_REPO_ROOT=$REPO_ROOT"
ExecStart=$BIN_DIR/argusd --manage-backend
Restart=on-failure
RestartSec=3
TimeoutStopSec=25
KillSignal=SIGTERM
KillMode=control-group

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload || true
    echo "Installed user systemd unit: $USER_UNIT_DIR/argusd.service"
fi

echo "Installed: $BIN_DIR/argus and $BIN_DIR/argusd"
"$BIN_DIR/argus" version
echo "Next: ensure '$BIN_DIR' is on PATH and run 'argus doctor' to verify llama-server and hardware."

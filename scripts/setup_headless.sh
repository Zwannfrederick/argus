#!/usr/bin/env bash
# Headless Linux / Google Colab bootstrap for ARGUS (zero systemd dependency).
# Builds native Rust binaries (argus, argusd) and the requested llama.cpp + libargus backend.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

BACKEND="${ARGUS_BACKEND:-auto}"
PREFIX="${ARGUS_PREFIX:-$HOME/.local}"
START_DAEMON="${ARGUS_START_DAEMON:-0}"
PORT="${ARGUS_PORT:-8899}"
HOST="${ARGUS_HOST:-127.0.0.1}"

usage() {
    cat <<EOF
Usage: $0 [--backend auto|cpu|cuda|rocm|vulkan] [--start] [--port 8899] [--host 127.0.0.1]

Builds ARGUS Rust binaries (argus, argusd) and patched llama-server without systemd.
Suitable for Google Colab, cloud VMs, and headless containers.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --backend) BACKEND="$2"; shift 2 ;;
        --start)   START_DAEMON=1; shift ;;
        --port)    PORT="$2"; shift 2 ;;
        --host)    HOST="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# 1. Verify or install Rust toolchain only if cargo is missing (respect user's existing rustup)
if ! command -v cargo >/dev/null 2>&1; then
    if [ -f "$HOME/.cargo/env" ]; then
        # shellcheck disable=SC1091
        source "$HOME/.cargo/env"
    fi
fi
if ! command -v cargo >/dev/null 2>&1; then
    echo "[argus-headless] Rust toolchain not found. Install via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y" >&2
    exit 1
fi

# 2. Build & install argus + argusd (explicitly without systemd)
echo "[argus-headless] Building Rust control plane (argus, argusd)..."
ARGUS_PREFIX="$PREFIX" ARGUS_INSTALL_SYSTEMD=0 CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}" \
    "$SCRIPT_DIR/install_argus.sh"

# 3. Build llama-server + libargus for the chosen backend
echo "[argus-headless] Building llama.cpp + libargus (backend=$BACKEND)..."
"$SCRIPT_DIR/build_backend.sh" "$BACKEND"

export PATH="$PREFIX/bin:$PATH"
export ARGUS_REPO_ROOT="$REPO_ROOT"

echo "[argus-headless] Verifying environment with argus doctor..."
"$PREFIX/bin/argus" doctor || true

if [ "$START_DAEMON" = "1" ]; then
    LOG_FILE="${ARGUS_LOG_FILE:-/tmp/argusd.log}"
    echo "[argus-headless] Starting argusd on http://$HOST:$PORT (log: $LOG_FILE)..."
    nohup "$PREFIX/bin/argusd" --host "$HOST" --port "$PORT" --manage-backend >"$LOG_FILE" 2>&1 &
    DAEMON_PID=$!
    echo "$DAEMON_PID" > /tmp/argusd.pid
    for _ in $(seq 1 40); do
        if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
            echo "[argus-headless] argusd healthy (pid=$DAEMON_PID, url=http://$HOST:$PORT)"
            exit 0
        fi
        if ! kill -0 "$DAEMON_PID" 2>/dev/null; then
            echo "[argus-headless] argusd exited early; tail $LOG_FILE:" >&2
            tail -n 40 "$LOG_FILE" >&2 || true
            exit 1
        fi
        sleep 0.25
    done
    echo "[argus-headless] Timed out waiting for /health; inspect $LOG_FILE" >&2
    exit 1
fi

#!/usr/bin/env bash
# Safe benchmark wrapper for ARGUS measurements.
#
# By default, this script NEVER pauses or modifies desktop applications, IDEs, browsers, or
# language servers — it records current CPU/GPU load warnings and runs the target command cleanly.
#
# Optional opt-in pausing (`--allow-desktop-pause` or `ARGUS_QUIET_ALLOW_DESKTOP=1`) pauses only
# explicit background indexers / user-listed processes while STRICTLY protecting this script's
# entire ancestor PID tree (shell, IDE, language_server, terminal) so parent processes can never
# be frozen or deadlocked.
#
# Usage:
#   quiet.sh [--allow-desktop-pause] [--] <command> [args...]
set -euo pipefail

ALLOW_PAUSE="${ARGUS_QUIET_ALLOW_DESKTOP:-0}"
while (($#)); do
    case "$1" in
        --allow-desktop-pause)
            ALLOW_PAUSE=1
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done

if (($# == 0)); then
    echo "Usage: quiet.sh [--allow-desktop-pause] [--] <command> [args...]" >&2
    exit 2
fi

# Collect complete ancestor PID chain up to PID 1 plus our own PGID/SID members
# so we NEVER signal our own parent tree, shell, terminal, or language_server.
declare -A PROTECTED_PIDS=()
cur_pid="$$"
while [[ -n "$cur_pid" && "$cur_pid" =~ ^[0-9]+$ && "$cur_pid" -gt 1 ]]; do
    PROTECTED_PIDS["$cur_pid"]=1
    if [[ -r "/proc/$cur_pid/stat" ]]; then
        # Field 4 after the last ')' is PPID.
        stat_rest="$(sed 's/.*) //' "/proc/$cur_pid/stat")"
        next_pid="$(awk '{print $2}' <<< "$stat_rest")"
        [[ "$next_pid" == "$cur_pid" ]] && break
        cur_pid="$next_pid"
    else
        break
    fi
done
my_pgid="$(ps -o pgid= -p "$$" 2>/dev/null | tr -d ' ' || true)"
my_sid="$(ps -o sid= -p "$$" 2>/dev/null | tr -d ' ' || true)"
if [[ -n "$my_pgid" ]]; then
    while read -r p; do [[ -n "$p" ]] && PROTECTED_PIDS["$p"]=1; done < <(ps -o pid= -g "$my_pgid" 2>/dev/null | tr -d ' ' || true)
fi
if [[ -n "$my_sid" ]]; then
    while read -r p; do [[ -n "$p" ]] && PROTECTED_PIDS["$p"]=1; done < <(ps -o pid= -s "$my_sid" 2>/dev/null | tr -d ' ' || true)
fi

is_forbidden_proc() {
    case "$1" in
        bash|sh|dash|zsh|fish|sshd|systemd|dbus-daemon|Xorg|Xwayland|gnome-shell|mutter|kwin*|antigravity*|language_server*|code)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

pids=()
if [[ "$ALLOW_PAUSE" == "1" ]]; then
    # Only pause explicit background indexers / ARGUS_QUIET_EXTRA when explicitly opted in,
    # and NEVER touch protected ancestors, our PGID/SID, shells, or desktop/IDE servers.
    names=(codebase-memory pyrefly clangd.main ${ARGUS_QUIET_EXTRA:-})
    for name in "${names[@]}"; do
        if is_forbidden_proc "$name"; then
            continue
        fi
        while read -r pid; do
            if [[ -n "$pid" && -z "${PROTECTED_PIDS[$pid]:-}" ]]; then
                comm="$(ps -o comm= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
                if [[ -n "$comm" ]] && ! is_forbidden_proc "$comm"; then
                    pids+=("$pid")
                fi
            fi
        done < <(pgrep -x "$name" 2>/dev/null || true)
    done
    resume() { ((${#pids[@]})) && kill -CONT "${pids[@]}" 2>/dev/null || true; }
    trap resume EXIT INT TERM
    if ((${#pids[@]})); then
        kill -STOP "${pids[@]}" 2>/dev/null || true
        echo "quiet.sh: paused ${#pids[@]} opt-in processes (ancestors protected): $(ps -o comm= -p "$(IFS=,; echo "${pids[*]}")" | sort | uniq -c | awk '{printf "%s%s x%s", sep, $2, $1; sep=", "}')" >&2
        sleep 2
    else
        echo "quiet.sh: opt-in pause active; 0 eligible non-ancestor processes matched" >&2
    fi
else
    echo "quiet.sh: non-intrusive mode (no desktop/IDE processes paused; pass --allow-desktop-pause to opt in)" >&2
fi

"$@"

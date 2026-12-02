"""Zero-vision OS-native context & fast action helpers for Linux/Wayland/Hyprland (<50 ms)."""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from argus_cache.webui.hermes_vision import ensure_wayland_env, hypr_json

_MEDIA_COMMANDS = frozenset({"play-pause", "play", "pause", "next", "previous", "stop"})


def _run_quick(cmd: List[str], *, input_text: Optional[str] = None, timeout: float = 2.0) -> tuple[int, str, str]:
    ensure_wayland_env()
    try:
        proc = subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def read_clipboard(*, primary: bool = False, max_chars: int = 4000) -> str:
    wl_paste = shutil.which("wl-paste")
    if not wl_paste:
        return ""
    cmd = [wl_paste, "--no-newline"]
    if primary:
        cmd.append("--primary")
    rc, out, _ = _run_quick(cmd, timeout=1.5)
    if rc != 0:
        return ""
    return out[:max_chars] + ("…(kısaltıldı)" if len(out) > max_chars else "")


def write_clipboard(text: str) -> bool:
    wl_copy = shutil.which("wl-copy")
    if not wl_copy:
        return False
    ensure_wayland_env()
    try:
        proc = subprocess.run([wl_copy], input=text, text=True, capture_output=True, timeout=2.0)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def get_active_context() -> Dict[str, Any]:
    win = hypr_json(["activewindow"]) or {}
    ws = win.get("workspace") if isinstance(win, dict) else {}
    selection = read_clipboard(primary=True, max_chars=1500)
    clip_preview = read_clipboard(primary=False, max_chars=500)
    return {
        "window_class": str(win.get("class") or "") if isinstance(win, dict) else "",
        "window_title": str(win.get("title") or "") if isinstance(win, dict) else "",
        "workspace_id": int((ws or {}).get("id") or 0) if isinstance(ws, dict) else 0,
        "pid": int(win.get("pid") or 0) if isinstance(win, dict) else 0,
        "selected_text": selection,
        "clipboard_preview": clip_preview,
    }


def _daemon_running(name: str) -> bool:
    rc, out, _ = _run_quick(["pgrep", "-x", name], timeout=1.0)
    return rc == 0 and bool(out)


def read_notifications(limit: int = 10) -> str:
    if _daemon_running("dunst") and shutil.which("dunstctl"):
        rc, out, _ = _run_quick(["dunstctl", "history"], timeout=2.0)
        if rc == 0 and out:
            try:
                data = json.loads(out)
                items = (data.get("data") or [[]])[0][:limit]
                if not items:
                    return "Dunst bildirim geçmişi boş."
                lines = []
                for it in items:
                    app = (it.get("appname") or {}).get("data", "?")
                    summ = (it.get("summary") or {}).get("data", "")
                    body = (it.get("body") or {}).get("data", "")
                    lines.append(f"- [{app}] {summ}" + (f": {body[:180]}" if body else ""))
                return "Son Bildirimler (dunst):\n" + "\n".join(lines)
            except (ValueError, KeyError, TypeError):
                pass

    if _daemon_running("mako") and shutil.which("makoctl"):
        rc, out, _ = _run_quick(["makoctl", "list"], timeout=2.0)
        if rc == 0:
            return f"Aktif Bildirimler (mako):\n{out[:3000]}" if out else "Aktif mako bildirimi yok."

    if _daemon_running("swaync") and shutil.which("swaync-client"):
        rc_c, cnt_raw, _ = _run_quick(["swaync-client", "-c", "-sw"], timeout=1.5)
        rc_d, dnd_raw, _ = _run_quick(["swaync-client", "-D", "-sw"], timeout=1.5)
        count = int(cnt_raw) if (rc_c == 0 and cnt_raw.isdigit()) else -1
        dnd = dnd_raw.lower() == "true" if rc_d == 0 else False
        if count == 0:
            return f"SwayNC bildirimi yok (bekleyen: 0, Rahatsız Etme: {'Açık' if dnd else 'Kapalı'})."
        if count > 0:
            return (
                f"SwayNC üzerinde {count} bekleyen bildirim var (Rahatsız Etme: {'Açık' if dnd else 'Kapalı'}). "
                "SwayNC CLI bildirim gövdesini düz metin olarak dışa aktarmıyor; ilgili uygulamayı (`pc_focus_or_launch`) "
                "veya bildirim panelini açarak içeriği okuyabilirsin."
            )
    return "Çalışan bir bildirim yöneticisi (swaync/dunst/mako) bulunamadı veya erişilemedi."


def read_media_status() -> str:
    playerctl = shutil.which("playerctl")
    if not playerctl:
        return "`playerctl` kurulu değil."
    rc, out, _ = _run_quick(
        [
            playerctl,
            "--all-players",
            "metadata",
            "--format",
            "{{playerName}} | {{status}} | {{artist}} - {{title}} ({{album}})",
        ],
        timeout=2.0,
    )
    if rc != 0 or not out:
        return "Şu an aktif medya oynatıcı yok."
    return "Medya Durumu:\n" + "\n".join(f"- {ln}" for ln in out.splitlines() if ln.strip())


def control_media(command: str) -> str:
    cmd_clean = (command or "").strip().lower()
    if cmd_clean not in _MEDIA_COMMANDS:
        return f"Geçersiz medya komutu `{command}`. Geçerli: {', '.join(sorted(_MEDIA_COMMANDS))}."
    playerctl = shutil.which("playerctl")
    if not playerctl:
        return "`playerctl` kurulu değil."
    rc, _, err = _run_quick([playerctl, cmd_clean], timeout=2.0)
    if rc != 0:
        return f"Medya kontrolü başarısız ({cmd_clean}): {err or 'aktif oynatıcı yok'}"
    return f"Medya komutu uygulandı: `{cmd_clean}`.\n{read_media_status()}"


def execute_os_context_tool(args: Dict[str, Any]) -> str:
    action = str(args.get("action") or "active").strip().lower()
    value = str(args.get("value") or "")

    if action == "active":
        ctx = get_active_context()
        lines = [
            f"Aktif Pencere: [WS {ctx['workspace_id']}] {ctx['window_class'] or '?'} — {ctx['window_title'] or '?'} (PID {ctx['pid']})",
        ]
        if ctx["selected_text"]:
            lines.append(f"Seçili Metin (Primary):\n{ctx['selected_text']}")
        if ctx["clipboard_preview"]:
            lines.append(f"Pano Önizleme:\n{ctx['clipboard_preview']}")
        return "\n\n".join(lines)

    if action == "clipboard":
        text = read_clipboard(primary=False, max_chars=4000)
        return f"Pano İçeriği ({len(text)} karakter):\n{text}" if text else "Pano boş veya metin içermiyor."

    if action == "set_clipboard":
        if not value:
            return "Hata: `set_clipboard` için `value` metni gerekli."
        ok = write_clipboard(value)
        return f"Panoya kopyalandı ({len(value)} karakter)." if ok else "Panoya yazılamadı (`wl-copy` kontrol et)."

    if action == "notifications":
        return read_notifications()

    if action == "media":
        return read_media_status()

    if action == "media_control":
        return control_media(value or "play-pause")

    return (
        f"Bilinmeyen `action`: `{action}`. Geçerli değerler: "
        "active, clipboard, set_clipboard, notifications, media, media_control."
    )

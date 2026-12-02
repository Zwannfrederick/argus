"""Hermes Wayland / Hyprland PC & Desktop Control adapter for ARGUS Studio (Background + Foreground)."""

from __future__ import annotations

import asyncio
from collections import Counter
import json
import logging
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from argus_cache.webui.hermes_os import execute_os_context_tool
from argus_cache.webui.hermes_vision import (
    fast_click,
    fast_detect_elements,
    fast_find_text,
    fast_read_screen_text,
    focus_or_launch_smart,
    frame_content_sparse,
    frames_diff_score,
    is_studio_window,
    list_clients_full,
    remove_stale_headless_monitors,
    transient_target_focus,
)
from argus_cache.webui.permissions import PermissionBroker

HERMES_DIR = Path(__file__).resolve().parents[2] / "experiments" / "hermes"
if str(HERMES_DIR) not in sys.path:
    sys.path.insert(0, str(HERMES_DIR))

# The Hermes desktop agent lives in experiments/hermes and is not part of the
# wheel. Without it Studio still runs; it just offers no PC tools.
try:
    import agent_bridge  # type: ignore  # noqa: E402
    import wayland_ui  # type: ignore  # noqa: E402
    from cognitive_router import CognitiveRouter  # type: ignore  # noqa: E402
except ImportError as _exc:
    HERMES_UNAVAILABLE: Optional[str] = f"Hermes desktop agent not installed ({_exc})"
    logging.getLogger("argus.studio").warning("%s; PC tools disabled", HERMES_UNAVAILABLE)
    _ROUTER = None
else:
    HERMES_UNAVAILABLE = None
    _ROUTER = CognitiveRouter()

#: Tools whose output is a reading of the screen. It is stale once the turn
#: ends, so chat history replays a marker instead of the old screen text.
SCREEN_STATE_TOOLS = frozenset({
    "pc_list_windows", "pc_focus_or_launch", "pc_shortcut", "pc_capture_screen",
    "pc_click", "pc_scroll", "pc_type_text", "pc_press_key",
})

#: Keys that change nothing on screen and are undone by pressing them again
#: (volume, media, brightness). Every other bind opens a window, changes the
#: layout or (zapret) the network, so it waits for the user's approval.
_SILENT_KEY_PREFIXES = ("XF86Audio", "XF86MonBrightness")

#: Hyprland modmask bits, in the order a person would say the combination.
_MODMASK = ((64, "super"), (4, "ctrl"), (8, "alt"), (1, "shift"))


def parse_live_shortcuts(binds: List[Dict[str, Any]], known_keys) -> Dict[str, Tuple[List[str], str]]:
    """``hyprctl binds -j`` -> {the user's own bind description: (modifiers, key)}.

    The tool used to copy commands out of hyprland.lua and drifted whenever the
    config changed. Reading the compositor's live binds and pressing the key
    combination keeps it exactly in step. Mouse, catch-all and release binds
    are skipped, as are keys ydotool cannot press.
    """
    counts = Counter((b.get("description") or "").strip() for b in binds)
    table: Dict[str, Tuple[List[str], str]] = {}
    for b in binds:
        desc, key = (b.get("description") or "").strip(), str(b.get("key") or "")
        if desc in ("", "-") or b.get("mouse") or b.get("catch_all") or b.get("release"):
            continue
        if key.lower() not in known_keys:
            continue
        name = f"{desc} {key}" if counts[desc] > 1 else desc
        table[name] = ([m for bit, m in _MODMASK if int(b.get("modmask") or 0) & bit], key)
    return table


_SHORTCUTS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": {}}


def live_shortcuts() -> Dict[str, Tuple[List[str], str]]:
    """The binds Hyprland has right now (cached 60 s); empty when hyprctl is unavailable."""
    now = time.monotonic()
    if _SHORTCUTS_CACHE["data"] and (now - float(_SHORTCUTS_CACHE["ts"])) < 60.0:
        return dict(_SHORTCUTS_CACHE["data"])
    try:
        r = subprocess.run(["hyprctl", "binds", "-j"], capture_output=True, text=True, timeout=3)
        parsed = parse_live_shortcuts(json.loads(r.stdout), wayland_ui.KEYCODES)
        _SHORTCUTS_CACHE["ts"] = now
        _SHORTCUTS_CACHE["data"] = parsed
        return dict(parsed)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logging.getLogger("argus.studio").warning("could not read Hyprland binds: %s", exc)
        return {}

PC_HINT_RE = re.compile(
    r"(\bpc\b|bilgisayar|masaüstü|masaustu|pencere|workspace|ekran görüntüsü|ekran goruntusu|screenshot|"
    r"ekranda|ekrandaki|ekranı|ekrani|ne açık|ne acik|ne görünüyor|ne gorunuyor|pano|clipboard|bildirim|"
    r"seçili metin|secili metin|ne çalıyor|ne caliyor|"
    r"uygulama|odakla|başlat|baslat|tıkla|tikla|tuşa|tusa|kısayol|kisayol|sesi\s+(?:aç|ac|kıs|kis|kapat)|"
    r"şarkı|sarki|müzik|muzik|durdur|oynat|sonraki parça|terminalde|komut çalıştır|komut calistir|"
    r"\b(?:chrome|kitty|spotify|discord|zapzap|whatsapp|signal|rofi|cava|waybar|dolphin|hyprctl)\b|"
    r"mesaj gönder|mesaj gonder|mesaj at|hermes)",
    re.IGNORECASE,
)

PC_TOOL_NAMES = frozenset({
    "pc_system_context",
    "pc_list_windows",
    "pc_focus_or_launch",
    "pc_shortcut",
    "pc_capture_screen",
    "pc_click",
    "pc_scroll",
    "pc_type_text",
    "pc_press_key",
    "pc_terminal_command",
    "hermes_skill",
})


def _fn(name: str, desc: str, props: Dict[str, Any], req: List[str]) -> Dict[str, Any]:
    schema: Dict[str, Any] = {"type": "object", "properties": props}
    if req:
        schema["required"] = req
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": schema}}


MAX_CONSEC_SCROLLS = 2
SNAP_CACHE_TTL_S = 180.0


def _os_context_schema() -> Dict[str, Any]:
    return _fn(
        "pc_system_context",
        "Ekran görüntüsü almadan (<50ms) aktif pencere+seçili metin (`active`), pano (`clipboard`/`set_clipboard`), bildirimler (`notifications`) veya medya durumunu (`media`/`media_control`) okur/yönetir.",
        {
            "action": {
                "type": "string",
                "enum": ["active", "clipboard", "set_clipboard", "notifications", "media", "media_control"],
            },
            "value": {"type": "string", "description": "set_clipboard metni veya media_control komutu (play-pause, next, previous, pause, play)."},
        },
        ["action"],
    )


def build_hermes_pc_schemas(*, vision_enabled: bool = False) -> List[Dict[str, Any]]:
    if HERMES_UNAVAILABLE:
        return [_os_context_schema()]
    if vision_enabled:
        capture_schema = _fn(
            "pc_capture_screen",
            "Hedef pencere veya ekranın güncel görüntüsünü (Vision) alır. Yalnızca ekran değiştiyse kullan.",
            {"scope": {"type": "string", "enum": ["active_window", "full"]}},
            [],
        )
        click_schema = _fn(
            "pc_click",
            "Görseldeki öğeye 0-1000 normalize (x, y) koordinatla tıklar (x: 0 sol..1000 sağ, y: 0 üst..1000 alt) ve sonraki ekranı döndürür.",
            {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "double": {"type": "boolean"},
            },
            ["x", "y"],
        )
        focus_desc = "Uygulamayı arka planda açar/odaklar ve hazır ekran görüntüsünü (Vision) döndürür (ör: zapzap, chrome, kitty, spotify)."
    else:
        capture_schema = _fn(
            "pc_capture_screen",
            "Hedef pencere veya ekranı OCR ile okur.",
            {"scope": {"type": "string", "enum": ["active_window", "full"]}},
            [],
        )
        click_schema = _fn(
            "pc_click",
            "Ekrandaki öğeye görünür `text` (önerilen) veya 0-1000 normalize `x`,`y` ile tıklar.",
            {
                "text": {"type": "string"},
                "occurrence": {"type": "integer"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "double": {"type": "boolean"},
            },
            [],
        )
        focus_desc = "Uygulamayı arka planda açar/odaklar ve ekranı okur (ör: zapzap, chrome, kitty, spotify)."

    return [
        _os_context_schema(),
        _fn("pc_list_windows", "Açık pencereleri ve workspace'leri listeler.", {}, []),
        _fn(
            "pc_focus_or_launch",
            focus_desc,
            {"app_name": {"type": "string"}, "include_screen": {"type": "boolean"}},
            ["app_name"],
        ),
        _fn(
            "pc_shortcut",
            "Hyprland kısayolu çalıştırır (ör: Sesi artır, Sesi kıs, Sessiz, Medya oynat).",
            {"action": {"type": "string"}},
            ["action"],
        ),
        capture_schema,
        click_schema,
        _fn(
            "pc_scroll",
            "Pencereyi (`main` veya `sidebar`) yukarı (`up`, eski mesajlar) veya aşağı (`down`) kaydırır (ardışık maks 2).",
            {
                "direction": {"type": "string", "enum": ["up", "down"]},
                "amount": {"type": "integer"},
                "region": {"type": "string", "enum": ["main", "sidebar"]},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            ["direction"],
        ),
        _fn(
            "pc_type_text",
            "Odaklı uygulamaya metin yazar (Enter basmaz).",
            {"text": {"type": "string"}, "target_app": {"type": "string"}, "append": {"type": "boolean"}},
            ["text", "target_app"],
        ),
        _fn(
            "pc_press_key",
            "Tuş/kısayol gönderir (Return, Escape, Tab, f+ctrl). Mesaj gönderirken `confirmed_recipient` zorunlu.",
            {
                "key": {"type": "string"},
                "modifiers": {"type": "array", "items": {"type": "string", "enum": ["ctrl", "alt", "shift", "logo"]}},
                "repeat": {"type": "integer"},
                "confirmed_recipient": {"type": "string"},
            },
            ["key"],
        ),
        _fn(
            "pc_terminal_command",
            "Onaylı bash komutu çalıştırır.",
            {"command": {"type": "string"}, "cwd": {"type": "string"}},
            ["command"],
        ),
    ]


def _png_size(path: Path) -> Tuple[int, int]:
    try:
        head = path.read_bytes()[:24]
        if len(head) >= 24 and head[12:16] == b"IHDR":
            return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    except OSError:
        pass
    return (0, 0)


def _unlink_quiet(path: Optional[str]) -> None:
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def _resolve_xy(raw_x: int, raw_y: int, sw: int, sh: int, *, vision_enabled: bool) -> Tuple[int, int]:
    """Map 0..1000 normalized Vision coords into window pixels; preserve raw coords otherwise."""
    if vision_enabled and sw > 0 and sh > 0 and 0 <= raw_x <= 1000 and 0 <= raw_y <= 1000:
        px = max(0, min(sw - 1, int(round(sw * raw_x / 1000.0))))
        py = max(0, min(sh - 1, int(round(sh * raw_y / 1000.0))))
        return px, py
    return int(raw_x), int(raw_y)


def _grab_screen_with_ocr(
    screenshots_dir: Path,
    scope: str,
    mark_elements: bool,
    pc_state: Dict[str, Any],
    emit_event: Callable[[str, Dict[str, Any]], None],
    *,
    attach_vision: bool = False,
    vision_enabled: bool = False,
    emit_to_ui: bool = True,
) -> Dict[str, Any]:
    del mark_elements
    remove_stale_headless_monitors()
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    snap_name = f"snap_{int(time.time() * 1000)}_{secrets.token_hex(4)}.png"
    filepath = screenshots_dir / snap_name

    origin = (0, 0)
    size: Optional[Tuple[int, int]] = None
    target = dict(pc_state.get("target_window") or {})
    win_label = ""
    ok = False

    if scope == "active_window" and (target.get("address") or target.get("class")):
        for client in list_clients_full():
            if (target.get("address") and client["address"] == target["address"]) or (
                not target.get("address") and target.get("class") and client["class"] == target["class"]
            ):
                target.update(client)
                pc_state["target_window"] = target
                break
        at, sz = target.get("at"), target.get("size")
        if at and sz and int(sz[0]) > 0 and int(sz[1]) > 0:
            origin, size = (int(at[0]), int(at[1])), (int(sz[0]), int(sz[1]))
        bg_tag = " [Arka Plan]" if target.get("background") else ""
        win_label = f"{target.get('class', 'uygulama')} — {target.get('title', '')}{bg_tag}".strip(" —")

        stable_id = str(target.get("stable_id") or "").strip()
        if stable_id:
            try:
                proc = subprocess.run(["/usr/bin/grim", "-T", stable_id, str(filepath)], capture_output=True, timeout=5)
                ok = proc.returncode == 0 and filepath.is_file() and filepath.stat().st_size > 0
            except Exception:
                ok = False

        if not ok:
            with transient_target_focus(wayland_ui, pc_state):
                grim_cmd = ["/usr/bin/grim"]
                if size and size[0] > 0 and size[1] > 0:
                    grim_cmd += ["-g", f"{origin[0]},{origin[1]} {size[0]}x{size[1]}"]
                grim_cmd.append(str(filepath))
                try:
                    proc = subprocess.run(grim_cmd, capture_output=True, timeout=5)
                    ok = proc.returncode == 0 and filepath.is_file() and filepath.stat().st_size > 0
                except Exception:
                    ok = False
    else:
        grim_cmd = ["/usr/bin/grim"]
        if scope == "active_window":
            win = wayland_ui.get_active_window() or {}
            if is_studio_window(win):
                candidates = [w for w in list_clients_full() if w.get("mapped", True) and not is_studio_window(w)]
                if candidates and candidates[0].get("stable_id"):
                    c0 = candidates[0]
                    origin = (int(c0["at"][0]), int(c0["at"][1]))
                    size = (int(c0["size"][0]), int(c0["size"][1]))
                    win_label = f"{c0['class']} — {c0['title']}".strip(" —")
                    grim_cmd += ["-T", str(c0["stable_id"])]
            if "-T" not in grim_cmd:
                at, sz = win.get("at"), win.get("size")
                if at and sz and sz[0] > 0 and sz[1] > 0:
                    origin, size = (int(at[0]), int(at[1])), (int(sz[0]), int(sz[1]))
                    grim_cmd += ["-g", f"{origin[0]},{origin[1]} {size[0]}x{size[1]}"]
                win_label = f"{win.get('class', 'masaüstü')} — {win.get('title', '')}".strip(" —")
        grim_cmd.append(str(filepath))
        try:
            proc = subprocess.run(grim_cmd, capture_output=True, timeout=5)
            ok = proc.returncode == 0 and filepath.is_file() and filepath.stat().st_size > 0
        except Exception:
            ok = False

    if not ok:
        return {"error": "Ekran görüntüsü alınamadı (`grim` veya aktif Wayland oturumu bulunamadı)."}

    if not size or size[0] <= 0:
        size = _png_size(filepath)
    pc_state["shot_origin"] = origin
    pc_state["shot_size"] = size
    pc_state["last_snap_path"] = str(filepath)
    pc_state["last_snap_ts"] = time.monotonic()

    if vision_enabled:
        # Pure Vision mode: zero Tesseract OCR overhead, clean visual grounding only.
        screen_text = ""
        pc_state["marks"] = []
        pc_state["fresh_snap_for_vision"] = str(filepath)
    else:
        els = fast_detect_elements(wayland_ui, str(filepath), max_elements=60)
        screen_text = fast_read_screen_text(
            wayland_ui,
            str(filepath),
            width=int(size[0]) if size else 0,
            height=int(size[1]) if size else 0,
        )
        if attach_vision or len((screen_text or "").strip()) < 80:
            pc_state["fresh_snap_for_vision"] = str(filepath)
        pc_state["marks"] = [
            {"xy": ((e["box"][0] + e["box"][2]) // 2, (e["box"][1] + e["box"][3]) // 2), "label": e["label"]}
            for e in els
        ]

    url = f"/screenshots/{snap_name}"
    if not win_label:
        active = wayland_ui.get_active_window() or {}
        win_label = f"{active.get('class', 'masaüstü')} — {active.get('title', '')}".strip(" —")
    if emit_to_ui:
        emit_event("pc_screenshot", {"url": url, "scope": scope, "window": win_label})

    return {
        "url": url,
        "path": str(filepath),
        "focused_window": win_label,
        "size": f"{size[0]}x{size[1]}",
        "elements_summary": screen_text,
    }


async def _capture_settled_frame(
    screenshots_dir: Path,
    pc_state: Dict[str, Any],
    emit_event: Callable[[str, Dict[str, Any]], None],
    *,
    prev_snap: Optional[str] = None,
    initial_wait_s: float = 0.18,
    poll_interval_s: float = 0.18,
    max_polls: int = 6,
    vision_enabled: bool = True,
) -> Dict[str, Any]:
    """Poll window capture adaptively, exiting as soon as the frame changes and is non-sparse."""
    if initial_wait_s > 0:
        await asyncio.sleep(initial_wait_s)
    snap = await asyncio.to_thread(
        _grab_screen_with_ocr,
        screenshots_dir,
        "active_window",
        False,
        pc_state,
        emit_event,
        vision_enabled=True,
        emit_to_ui=False,
    )
    if "error" in snap:
        return snap
    for _ in range(max_polls):
        sparse = await asyncio.to_thread(frame_content_sparse, snap["path"])
        unchanged = bool(
            prev_snap
            and Path(prev_snap).is_file()
            and await asyncio.to_thread(frames_diff_score, str(prev_snap), snap["path"]) < 1.2
        )
        if not sparse and not unchanged:
            break
        prev_tmp = snap["path"]
        await asyncio.sleep(poll_interval_s)
        nxt = await asyncio.to_thread(
            _grab_screen_with_ocr,
            screenshots_dir,
            "active_window",
            False,
            pc_state,
            emit_event,
            vision_enabled=True,
            emit_to_ui=False,
        )
        if "error" in nxt:
            break
        _unlink_quiet(prev_tmp)
        snap = nxt
    if not vision_enabled:
        sw, sh = pc_state.get("shot_size", (0, 0))
        snap["elements_summary"] = await asyncio.to_thread(
            fast_read_screen_text, wayland_ui, snap["path"], width=int(sw), height=int(sh)
        )
    emit_event("pc_screenshot", {"url": snap["url"], "scope": "active_window", "window": snap["focused_window"]})
    return snap


async def execute_hermes_pc_tool(
    name: str,
    args: Dict[str, Any],
    *,
    session_id: str,
    workspace_dir: str,
    screenshots_dir: Path,
    broker: PermissionBroker,
    pc_state: Dict[str, Any],
    emit_event: Callable[[str, Dict[str, Any]], None],
    pc_mode: str = "background",
    vision_enabled: bool = False,
) -> str:
    if name == "pc_system_context":
        return await asyncio.to_thread(execute_os_context_tool, args)
    if HERMES_UNAVAILABLE:
        return HERMES_UNAVAILABLE
    use_background = pc_mode != "foreground"

    if name == "pc_list_windows":
        wins = await asyncio.to_thread(wayland_ui.list_windows)
        if not wins:
            return "Açık Wayland/Hyprland penceresi bulunamadı."
        rows = [f"- [WS {w['workspace_id']}] {w['class']} — {w['title']} (PID {w['pid']})" for w in wins]
        return f"Açık Pencereler ({len(wins)} adet):\n" + "\n".join(rows)

    if name == "pc_focus_or_launch":
        app_name = str(args.get("app_name") or args.get("app") or "").strip()
        if not app_name:
            return "Hata: `app_name` belirtilmedi."
        pc_state["consec_scrolls"] = 0
        res = await asyncio.to_thread(
            focus_or_launch_smart,
            wayland_ui,
            app_name,
            background=use_background,
            pc_state=pc_state,
        )
        if args.get("include_screen", True) and pc_state.get("target_window"):
            pc_state["last_app"] = app_name
            is_new_launch = str(res.get("action") or "").startswith("launched")
            if is_new_launch:
                snap = await _capture_settled_frame(
                    screenshots_dir,
                    pc_state,
                    emit_event,
                    initial_wait_s=0.35,
                    poll_interval_s=0.25,
                    max_polls=9,
                    vision_enabled=vision_enabled,
                )
            else:
                await asyncio.sleep(0.10)
                snap = await asyncio.to_thread(
                    _grab_screen_with_ocr,
                    screenshots_dir,
                    "active_window",
                    False,
                    pc_state,
                    emit_event,
                    vision_enabled=vision_enabled,
                )
            if "error" not in snap:
                if vision_enabled:
                    return (
                        f"Uygulama hazır ({snap['focused_window']}, {snap['size']}). "
                        f"Güncel ekran görüntüsü (kenarlarında 0-1000 mavi koordinat cetveliyle) eklendi — doğrudan görsele bakarak oku "
                        f"(yeniden `pc_capture_screen` çağırma). İstenen sohbet/öğe açık değilse cetvelden tam satır merkezini okuyup "
                        f"`pc_click(x, y)` ile tıkla; zaten açıksa hemen yanıtla."
                    )
                return (
                    f"Uygulama hazır: {json.dumps(res, ensure_ascii=False)}\n"
                    f"Güncel Ekran ({snap['size']}, {snap['focused_window']}):\n"
                    f"ÖNEMLİ: Kullanıcının sorduğu sohbet/kişi/sekme/not şu an `[Açık Başlık]` içinde açık değilse "
                    f"(yalnızca `Sol Panel` listesinde görünüyorsa), önizlemeyi okuyup durma; hemen `pc_click(text=...)` çağırarak o öğeyi aç!\n"
                    f"{snap['elements_summary']}"
                )
        return json.dumps(res, ensure_ascii=False, indent=2)

    if name == "pc_shortcut":
        action = str(args.get("action", "")).strip()
        table = live_shortcuts()
        if action not in table:
            return f"Bilinmeyen kısayol `{action}`. Geçerli kısayollar: {', '.join(sorted(table)) or '(Hyprland okunamadı)'}"
        mods, key = table[action]
        if not key.startswith(_SILENT_KEY_PREFIXES):
            allowed = await broker.ensure_permission(
                session_id=session_id,
                operation="desktop",
                target=Path(workspace_dir or Path.home()),
                workspace_dir=workspace_dir or None,
                summary=f"Masaüstü Kısayolu: {action}",
                diff_preview="",
                emit_event=emit_event,
            )
            if not allowed:
                return f"Kullanıcı '{action}' masaüstü kısayolunu reddetti."
        ok = await asyncio.to_thread(wayland_ui.simulate_key, key, mods)
        combo = "+".join([*mods, key]).upper()
        return json.dumps({"action": action, "shortcut": combo, "pressed": bool(ok)}, ensure_ascii=False)

    if name == "pc_capture_screen":
        scope = str(args.get("scope") or "active_window")
        want_visual = bool(args.get("visual", False))
        snap = await asyncio.to_thread(
            _grab_screen_with_ocr,
            screenshots_dir,
            scope,
            False,
            pc_state,
            emit_event,
            attach_vision=want_visual,
            vision_enabled=vision_enabled,
        )
        if "error" in snap:
            return snap["error"]
        if vision_enabled:
            return (
                f"Ekran görüntüsü alındı ({snap['size']}, odak: {snap['focused_window']}). "
                f"Görsele bakarak doğrudan yanıtla veya gerekirse `pc_click(x, y)` (0-1000 normalize) ile tıkla."
            )
        return (
            f"Ekran görüntüsü alındı ({snap['size']}, odak: {snap['focused_window']}).\n"
            f"Ekranda okunan içerik (kullanıcı ekranda ne olduğunu soruyorsa aşağıdaki gerçek metinleri özetle; "
            f"tıklama gerekiyorsa `pc_click(text=...)` çağır):\n\n{snap['elements_summary']}"
        )

    if name == "pc_click":
        pc_state["consec_scrolls"] = 0
        prev_snap = pc_state.get("last_snap_path")
        needle = str(args.get("text") or "").strip()
        mark = args.get("mark")
        sw, sh = pc_state.get("shot_size", (0, 0))
        if (not sw or not sh) and isinstance(pc_state.get("target_window"), dict):
            tsz = pc_state["target_window"].get("size") or [0, 0]
            sw, sh = int(tsz[0]), int(tsz[1])

        if args.get("x") is not None and args.get("y") is not None:
            raw_x, raw_y = int(args["x"]), int(args["y"])
            cx, cy = _resolve_xy(raw_x, raw_y, sw, sh, vision_enabled=vision_enabled)
            target_desc = f"norm({raw_x},{raw_y}) -> ({cx},{cy})px" if vision_enabled else f"({cx},{cy})"
        elif needle:
            last_path = pc_state.get("last_snap_path")
            fresh = (
                bool(last_path)
                and Path(last_path).is_file()
                and (time.monotonic() - float(pc_state.get("last_snap_ts") or 0)) < SNAP_CACHE_TTL_S
            )
            hits = await asyncio.to_thread(fast_find_text, wayland_ui, str(last_path), needle) if fresh else []
            if not hits:
                # Silent pre-click OCR refresh: never emit a duplicate pre-click screenshot to the UI.
                snap = await asyncio.to_thread(
                    _grab_screen_with_ocr,
                    screenshots_dir,
                    "active_window",
                    False,
                    pc_state,
                    emit_event,
                    vision_enabled=False,
                    emit_to_ui=False,
                )
                if "error" in snap:
                    return snap["error"]
                png_path = pc_state.get("last_snap_path") or str(screenshots_dir / Path(snap["url"]).name)
                hits = await asyncio.to_thread(fast_find_text, wayland_ui, png_path, needle)
                if not hits:
                    emit_event("pc_screenshot", {"url": snap["url"], "scope": "active_window", "window": snap["focused_window"]})
                    return f"Ekranda '{needle}' metni bulunamadı. Güncel öğeler:\n{snap['elements_summary']}"
                _unlink_quiet(png_path)
            occ = max(1, min(len(hits), int(args.get("occurrence") or 1)))
            cx, cy = hits[occ - 1]["x"], hits[occ - 1]["y"]
            target_desc = f"'{hits[occ - 1]['text']}' ({occ}/{len(hits)})"
            pc_state["last_opened"] = hits[occ - 1]["text"]
        elif mark is not None:
            marks = pc_state.get("marks") or []
            idx = int(mark)
            if not (1 <= idx <= len(marks)):
                return f"Geçersiz `mark={idx}`. Mevcut aralık: 1..{len(marks)}."
            cx, cy = marks[idx - 1]["xy"]
            target_desc = f"mark #{idx} ({marks[idx - 1]['label']})"
        else:
            return "Hata: `x`+`y` (0-1000 normalize) belirtmelisin." if vision_enabled else "Hata: `text`, `mark` veya `x`+`y` belirtmelisin."

        ox, oy = pc_state.get("shot_origin", (0, 0))
        btn = str(args.get("button") or "left")
        dbl = bool(args.get("double", False))

        def _do_click() -> Dict[str, Any]:
            with transient_target_focus(wayland_ui, pc_state) as focused_win:
                eff_ox, eff_oy = ox, oy
                if focused_win and focused_win.get("at"):
                    eff_ox, eff_oy = int(focused_win["at"][0]), int(focused_win["at"][1])
                return fast_click(wayland_ui, eff_ox + cx, eff_oy + cy, btn, dbl)

        clk = await asyncio.to_thread(_do_click)
        if clk.get("error"):
            return f"Tıklama başarısız: {clk['error']}"

        if vision_enabled:
            after = await _capture_settled_frame(
                screenshots_dir,
                pc_state,
                emit_event,
                prev_snap=str(prev_snap) if prev_snap else None,
                initial_wait_s=0.18,
                poll_interval_s=0.18,
                max_polls=6,
                vision_enabled=True,
            )
            if "error" not in after:
                return (
                    f"Tıklandı: {target_desc} ({after['focused_window']}). "
                    f"Güncel ekran görüntüsü eklendi — istenen içerik göründüyse ek kaydırma veya tekrar ekran görüntüsü almadan HEMEN yanıtla."
                )
            return f"Tıklandı: {target_desc}, ancak ekran görüntüsü alınamadı."

        after = await _capture_settled_frame(
            screenshots_dir,
            pc_state,
            emit_event,
            prev_snap=str(prev_snap) if prev_snap else None,
            initial_wait_s=0.18,
            poll_interval_s=0.18,
            max_polls=4,
            vision_enabled=False,
        )
        return f"Tıklandı: {target_desc}.\nSonraki ekran ({after.get('focused_window', '')}):\n{after.get('elements_summary', '')}"

    if name == "pc_scroll":
        consec = int(pc_state.get("consec_scrolls") or 0)
        if consec >= MAX_CONSEC_SCROLLS:
            return (
                f"Ardışık kaydırma sınırına ({MAX_CONSEC_SCROLLS}) ulaşıldı. "
                "Daha fazla kaydırma yapma; şimdiye kadar gördüğün mesajları/içeriği hemen kullanıcıya özetle."
            )
        direction = str(args.get("direction") or "up").strip().lower()
        if direction not in ("up", "down"):
            direction = "up"
        amount = max(1, min(25, int(args.get("amount") or 8)))
        region = str(args.get("region") or "main").strip().lower()
        ox, oy = pc_state.get("shot_origin", (0, 0))
        sw, sh = pc_state.get("shot_size", (1280, 800))
        if args.get("x") is not None and args.get("y") is not None:
            cx, cy = _resolve_xy(int(args["x"]), int(args["y"]), sw, sh, vision_enabled=vision_enabled)
        elif region == "sidebar":
            cx, cy = int(sw * 0.16), int(sh * 0.50)
        else:
            cx, cy = int(sw * 0.65), int(sh * 0.50)

        prev_snap = pc_state.get("last_snap_path")

        def _do_scroll() -> Dict[str, Any]:
            with transient_target_focus(wayland_ui, pc_state) as focused_win:
                eff_ox, eff_oy = ox, oy
                if focused_win and focused_win.get("at"):
                    eff_ox, eff_oy = int(focused_win["at"][0]), int(focused_win["at"][1])
                return wayland_ui.scroll_at(eff_ox + cx, eff_oy + cy, direction=direction, clicks=amount)

        scr = await asyncio.to_thread(_do_scroll)
        if scr.get("error"):
            return f"Kaydırma başarısız: {scr['error']}"
        await asyncio.sleep(0.35)
        after = await asyncio.to_thread(
            _grab_screen_with_ocr,
            screenshots_dir,
            "active_window",
            False,
            pc_state,
            emit_event,
            vision_enabled=vision_enabled,
        )
        pc_state["consec_scrolls"] = consec + 1
        unchanged = bool(
            prev_snap
            and after.get("path")
            and Path(prev_snap).is_file()
            and await asyncio.to_thread(frames_diff_score, str(prev_snap), after["path"]) <= 1.2
        )
        stop_note = ""
        if unchanged:
            stop_note = " NOT: Ekran değişmedi (listenin/sohbetin sonuna ulaşıldı). Tekrar kaydırma yapma, hemen yanıtla."
        elif pc_state["consec_scrolls"] >= MAX_CONSEC_SCROLLS:
            stop_note = f" NOT: Ardışık {MAX_CONSEC_SCROLLS}. kaydırma tamamlandı — daha fazla kaydırmadan şimdiye kadar gördüklerini özetle."

        if vision_enabled:
            return (
                f"Kaydırıldı ({direction}, {amount} adım, bölge={region}, {after.get('focused_window', '')}). "
                f"Güncel ekran görüntüsü eklendi — tekrar `pc_capture_screen` çağırma, doğrudan görsele bakarak yanıtla.{stop_note}"
            )

        summary = after.get("elements_summary", "")
        if region == "main" and "### Sol Panel" in summary and "### Ana İçerik" in summary:
            before_sb, rest = summary.split("### Sol Panel", 1)
            _, ana = rest.split("### Ana İçerik", 1)
            summary = f"{before_sb.rstrip()}\n\n### Ana İçerik{ana}"
        return f"Kaydırıldı ({direction}, {amount} adım, bölge={region}).{stop_note}\nGüncel ekran ({after.get('focused_window', '')}):\n{summary}"

    if name == "pc_type_text":
        pc_state["consec_scrolls"] = 0
        text_arg = str(args.get("text") or "")
        target_app = str(args.get("target_app") or "").strip()
        pinned = pc_state.get("target_window") or {}
        pinned_id = f"{pinned.get('class', '')} {pinned.get('title', '')}".lower()
        use_pinned = bool(target_app) and bool(pinned.get("address")) and target_app.lower() in pinned_id

        if not use_pinned:
            active = await asyncio.to_thread(wayland_ui.get_active_window) or {}
            active_id = f"{active.get('class', '')} {active.get('title', '')}".lower()
            if not target_app or target_app.lower() not in active_id:
                return (
                    f"Yazma reddedildi: Odaktaki pencere '{active.get('class') or 'yok'}' ({active.get('title') or '-'}), "
                    f"beklenen '{target_app}'. Önce `pc_focus_or_launch` ile hedef uygulamayı hazırla."
                )

        def _do_type() -> bool:
            with transient_target_focus(wayland_ui, pc_state):
                if not args.get("append"):
                    wayland_ui.clear_focused_field()
                return wayland_ui.simulate_typing(text_arg)

        ok = await asyncio.to_thread(_do_type)
        if not ok:
            return "Metin yazılamadı (`wl-copy` / `ydotool` kontrol et)."
        pc_state["draft_pending"] = True
        await asyncio.sleep(0.25)
        after = await asyncio.to_thread(
            _grab_screen_with_ocr,
            screenshots_dir,
            "active_window",
            False,
            pc_state,
            emit_event,
            vision_enabled=vision_enabled,
        )
        if vision_enabled:
            return (
                f"Metin yazıldı (HENÜZ GÖNDERİLMEDİ): '{text_arg[:60]}'. "
                f"Güncel ekran görüntüsünde alıcı doğruysa `pc_press_key(key='Return', confirmed_recipient='...')` çağır."
            )
        return (
            f"Metin yazıldı (HENÜZ GÖNDERİLMEDİ): '{text_arg[:60]}'.\n"
            f"Alıcı doğruysa `pc_press_key(key='Return', confirmed_recipient='...')` çağır.\n"
            f"Güncel ekran:\n{after.get('elements_summary', '')}"
        )

    if name == "pc_press_key":
        key_arg = str(args.get("key") or "").strip()
        mods = [str(m) for m in (args.get("modifiers") or [])]
        recipient = str(args.get("confirmed_recipient") or "").strip()
        is_send = key_arg.lower() in ("return", "enter") and bool(pc_state.get("draft_pending"))
        if is_send and not recipient:
            return "Gönderim engellendi: Yazılmış taslağı göndermek için `confirmed_recipient` alanına alıcı/sohbet başlığını yazmalısın."
        repeat = max(1, min(15, int(args.get("repeat") or 1)))

        def _do_keys() -> bool:
            all_ok = True
            with transient_target_focus(wayland_ui, pc_state):
                for _ in range(repeat):
                    all_ok = wayland_ui.simulate_key(key_arg, mods or None) and all_ok
            return all_ok

        ok = await asyncio.to_thread(_do_keys)
        if is_send and ok:
            pc_state["draft_pending"] = False
        return f"Tuş gönderildi: {'+'.join(mods + [key_arg])} x{repeat} (başarılı={ok})."

    if name == "pc_terminal_command":
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return "Komut boş olamaz."
        cwd_path = Path(str(args.get("cwd") or workspace_dir or Path.home())).expanduser().resolve(strict=False)
        risk = _ROUTER.evaluate_risk(prompt=cmd)
        op_kind = "exec_critical" if risk.requires_approval else "exec"
        risk_badge = "KRİTİK / YIKICI KOMUT" if risk.requires_approval else "Terminal Komutu"
        allowed = await broker.ensure_permission(
            session_id=session_id,
            operation=op_kind,
            target=cwd_path,
            workspace_dir=workspace_dir or None,
            summary=f"{risk_badge} ({cwd_path}): {cmd}",
            diff_preview=f"$ cd {cwd_path}\n$ {cmd}",
            emit_event=emit_event,
        )
        if not allowed:
            return f"Kullanıcı terminal komutunu onaylamadı: `{cmd}`"

        def _run_cmd() -> str:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(cwd_path) if cwd_path.is_dir() else str(Path.home()),
                capture_output=True,
                text=True,
                timeout=45,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            combined = "\n".join(x for x in (out, f"[stderr]\n{err}" if err else "") if x).strip()
            if len(combined) > 6_000:
                combined = combined[:6_000] + "\n…(çıktı kısaltıldı)"
            return f"Çıkış Kodu: {proc.returncode}\n{combined or '(çıktı yok)'}"

        return await asyncio.to_thread(_run_cmd)

    if name == "hermes_skill":
        skill = str(args.get("name") or "").strip()
        query = str(args.get("query") or "").strip()
        if not skill:
            res = await asyncio.to_thread(agent_bridge.search, query, 10)
            return json.dumps(res, ensure_ascii=False, indent=2)
        skill_args = args.get("arguments") or {}
        if skill in agent_bridge.HIGH_RISK_TOOLS:
            allowed = await broker.ensure_permission(
                session_id=session_id,
                operation="exec_critical",
                target=Path(workspace_dir or Path.home()),
                workspace_dir=workspace_dir or None,
                summary=f"Hermes Aracı: {skill}",
                diff_preview=json.dumps(skill_args, ensure_ascii=False, indent=2)[:800],
                emit_event=emit_event,
            )
            if not allowed:
                return f"Kullanıcı '{skill}' Hermes aracını onaylamadı."
        res = await agent_bridge.dispatch(skill, skill_args)
        return json.dumps(res, ensure_ascii=False, indent=2)[:6_000]

    return f"Bilinmeyen Hermes aracı: {name}"

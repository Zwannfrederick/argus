#!/usr/bin/env python3
"""Hyprland / Wayland Global Quick-Ask launcher for ARGUS (Super+Shift+A).

Captures active window + selected text (primary selection) + clipboard in <30 ms
without taking a screenshot, prompts via Rofi (or CLI), and streams the answer
through ARGUS Studio (:8090) — keeping the session persisted so you can jump
into the browser with one keypress (`s`) or copy the answer (`c`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from argus_cache.webui.hermes_os import get_active_context, write_clipboard  # noqa: E402

DEFAULT_STUDIO_URL = "http://127.0.0.1:8090"
DEFAULT_LLM_URL = "http://127.0.0.1:8080/v1"
ROFI_THEME = Path.home() / ".config/rofi/launchers/type-1/style-1.rasi"

_QUICK_PRESETS = [
    "Seçili metni veya panodaki içeriği kısaca özetle ve ne yapmam gerektiğini söyle",
    "Panodaki / seçili metindeki hatayı açıkla ve en kısa çözümü ver",
    "Seçili metni veya panoyu akıcı Türkçeye çevir",
    "Panodaki metni profesyonel ve kısa bir yanıt/mesaj olarak yeniden yaz",
]


def build_context_prompt(user_prompt: str, ctx: Dict[str, Any]) -> str:
    """Attach lightweight OS context (<30 ms) to a Quick-Ask prompt."""
    blocks: List[str] = []
    win_cls = (ctx.get("window_class") or "").strip()
    win_title = (ctx.get("window_title") or "").strip()
    if win_cls or win_title:
        blocks.append(f"Aktif Pencere: {win_cls} — {win_title}".strip(" —"))
    sel = (ctx.get("selected_text") or "").strip()
    clip = (ctx.get("clipboard_preview") or "").strip()
    if sel:
        blocks.append(f"Seçili Metin:\n{sel[:1500]}")
    if clip and clip != sel:
        blocks.append(f"Pano:\n{clip[:1000]}")
    if not blocks:
        return user_prompt.strip()
    return f"{user_prompt.strip()}\n\n<anlik_masaustu_baglami>\n" + "\n\n".join(blocks) + "\n</anlik_masaustu_baglami>"


def _rofi_prompt(ctx: Dict[str, Any]) -> Optional[str]:
    rofi = shutil.which("rofi")
    if not rofi:
        return None
    has_sel = bool((ctx.get("selected_text") or "").strip())
    win_tag = (ctx.get("window_class") or "Masaüstü")[:18]
    prompt_lbl = f"󱚣 ARGUS ({win_tag}{' · seçili' if has_sel else ''})"
    cmd = [rofi, "-dmenu", "-i", "-p", prompt_lbl, "-lines", "4"]
    if ROFI_THEME.is_file():
        cmd.extend(["-theme", str(ROFI_THEME)])
    proc = subprocess.run(
        cmd,
        input="\n".join(_QUICK_PRESETS) + "\n",
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    text = (proc.stdout or "").strip()
    return text or None


def _studio_healthy(studio_url: str) -> bool:
    try:
        with httpx.Client(timeout=1.0) as c:
            return c.get(f"{studio_url.rstrip('/')}/health").status_code == 200
    except httpx.HTTPError:
        return False


def _stream_via_studio(
    studio_url: str,
    full_prompt: str,
    short_title: str,
    *,
    session_id: Optional[str] = None,
    enable_web: bool = True,
) -> tuple[Optional[str], str]:
    base = studio_url.rstrip("/")
    timeout = httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0)
    reply_parts: List[str] = []
    timings_line = ""
    slot_line = ""

    with httpx.Client(timeout=timeout) as client:
        if not session_id:
            s_resp = client.post(
                f"{base}/api/sessions",
                json={"title": f"⚡ {short_title[:42]}", "mode": "assistant"},
            )
            s_resp.raise_for_status()
            session_id = s_resp.json()["id"]

        payload = {
            "session_id": session_id,
            "message": full_prompt,
            "mode": "assistant",
            "enable_web": enable_web,
            "web_mode": "auto" if enable_web else "off",
            "pc_mode": "auto",
            "enable_thinking": False,
        }
        with client.stream("POST", f"{base}/api/chat/stream", json=payload) as resp:
            resp.raise_for_status()
            ev_name = "message"
            for line in resp.iter_lines():
                if not line:
                    ev_name = "message"
                    continue
                if line.startswith("event: "):
                    ev_name = line[7:].strip()
                    continue
                if not line.startswith("data: "):
                    continue
                try:
                    data = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if ev_name == "content_delta":
                    piece = data.get("text") or ""
                    if piece:
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                        reply_parts.append(piece)
                elif ev_name == "tool_start":
                    sys.stdout.write(f"\n\033[33m[🔧 {data.get('name', 'araç')}...]\033[0m\n")
                    sys.stdout.flush()
                elif ev_name == "slot_status":
                    st = data.get("status", "")
                    if st in ("hot", "session_restored", "base_restored"):
                        slot_line = f"slot:{st} {data.get('ms', 0)}ms"
                elif ev_name == "timings":
                    tps = data.get("decode_tps")
                    pps = data.get("prefill_tps")
                    if tps:
                        timings_line = f"{tps} tok/s decode" + (f" · {pps}/s pp" if pps else "")
                elif ev_name == "error":
                    sys.stdout.write(f"\n\033[31mHata: {data.get('message')}\033[0m\n")
                    sys.stdout.flush()

    meta_bits = [b for b in (timings_line, slot_line) if b]
    if meta_bits:
        sys.stdout.write(f"\n\n\033[36m[⚡ {' | '.join(meta_bits)}]\033[0m\n")
        sys.stdout.flush()
    return session_id, "".join(reply_parts).strip()


def _stream_via_llm_direct(llm_url: str, full_prompt: str) -> str:
    endpoint = f"{llm_url.rstrip('/')}/chat/completions"
    timeout = httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0)
    reply_parts: List[str] = []
    with httpx.Client(timeout=timeout) as client:
        with client.stream(
            "POST",
            endpoint,
            json={
                "messages": [
                    {"role": "system", "content": "Kısa, net ve doğrudan Türkçe yanıt ver."},
                    {"role": "user", "content": full_prompt},
                ],
                "stream": True,
                "temperature": 0.5,
                "reasoning_budget_tokens": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if delta:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
                    reply_parts.append(delta)
    sys.stdout.write("\n")
    return "".join(reply_parts).strip()


def _run_interactive_popup(payload_file: Path, studio_url: str, llm_url: str) -> int:
    try:
        data = json.loads(payload_file.read_text(encoding="utf-8"))
    finally:
        payload_file.unlink(missing_ok=True)

    prompt = str(data.get("prompt") or "").strip()
    ctx = data.get("context") or {}
    full_prompt = build_context_prompt(prompt, ctx)

    print(f"\033[1;36m⚡ ARGUS Hızlı Sor\033[0m — {prompt}\n")
    if ctx.get("window_class"):
        print(f"\033[2mBağlam: {ctx['window_class']} — {(ctx.get('window_title') or '')[:60]}\033[0m\n")

    session_id: Optional[str] = None
    last_answer = ""

    while True:
        try:
            if _studio_healthy(studio_url):
                session_id, last_answer = _stream_via_studio(
                    studio_url, full_prompt, prompt, session_id=session_id
                )
            else:
                last_answer = _stream_via_llm_direct(llm_url, full_prompt)
        except Exception as exc:
            print(f"\n\033[31m❌ ARGUS bağlantısı kurulamadı:\033[0m {exc}")
            print("\033[2mİpucu: `./scripts/argus_ctl.sh start` ile ARGUS'u başlatabilirsin.\033[0m")

        print("\033[2m─" * 56 + "\033[0m")
        opts = "[c] Kopyala  " + ("[s] Studio'da Aç  " if session_id else "") + "[q] Kapat  veya takip sorusu yaz:"
        try:
            nxt = input(f"\033[1;32m{opts}\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not nxt or nxt.lower() in ("q", "quit", "exit"):
            return 0
        if nxt.lower() == "c":
            ok = write_clipboard(last_answer)
            print("✓ Yanıt panoya kopyalandı." if ok else "Panoya kopyalanamadı.")
            time.sleep(0.5)
            continue
        if nxt.lower() == "s" and session_id:
            url = f"{studio_url.rstrip('/')}/?session={session_id}"
            subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return 0
        prompt = nxt
        full_prompt = nxt
        print()


def _spawn_terminal_popup(payload: Dict[str, Any], studio_url: str, llm_url: str) -> int:
    fd, tmp_path = tempfile.mkstemp(prefix="argus_qa_", suffix=".json")
    os.close(fd)
    Path(tmp_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    py_bin = str(PROJECT_ROOT / ".venv/bin/python")
    if not os.path.isfile(py_bin):
        py_bin = sys.executable
    self_cmd = [py_bin, str(Path(__file__).resolve()), "--stream-file", tmp_path, "--studio-url", studio_url, "--llm-url", llm_url]

    if shutil.which("kitty"):
        term_cmd = ["kitty", "--class", "argus-quick-ask", "--title", "ARGUS Hızlı Yanıt", "-e", *self_cmd]
    elif shutil.which("alacritty"):
        term_cmd = ["alacritty", "--class", "argus-quick-ask", "--title", "ARGUS Hızlı Yanıt", "-e", *self_cmd]
    elif shutil.which("foot"):
        term_cmd = ["foot", "--app-id=argus-quick-ask", "--title", "ARGUS Hızlı Yanıt", *self_cmd]
    else:
        return _run_interactive_popup(Path(tmp_path), studio_url, llm_url)

    subprocess.Popen(term_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ARGUS Hyprland Global Quick-Ask (Super+Shift+A)")
    parser.add_argument("--popup", action="store_true", help="Capture OS context, ask via Rofi, stream in floating terminal")
    parser.add_argument("--stream-file", type=str, default=None, help="Internal: payload file for popup terminal")
    parser.add_argument("--studio-url", type=str, default=DEFAULT_STUDIO_URL)
    parser.add_argument("--llm-url", type=str, default=DEFAULT_LLM_URL)
    parser.add_argument("--no-context", action="store_true", help="Skip active window / selection / clipboard capture")
    parser.add_argument("prompt", nargs="*", help="One-shot CLI prompt")
    args = parser.parse_args()

    if args.stream_file:
        return _run_interactive_popup(Path(args.stream_file), args.studio_url, args.llm_url)

    ctx = {} if args.no_context else get_active_context()
    cli_prompt = " ".join(args.prompt).strip()

    if args.popup:
        prompt = cli_prompt or _rofi_prompt(ctx)
        if not prompt:
            return 0
        return _spawn_terminal_popup({"prompt": prompt, "context": ctx}, args.studio_url, args.llm_url)

    if not cli_prompt:
        cli_prompt = _rofi_prompt(ctx) or ""
        if not cli_prompt:
            return 0

    full = build_context_prompt(cli_prompt, ctx)
    if _studio_healthy(args.studio_url):
        _stream_via_studio(args.studio_url, full, cli_prompt)
    else:
        _stream_via_llm_direct(args.llm_url, full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

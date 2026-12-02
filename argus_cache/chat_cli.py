"""Interactive streaming terminal chat with single-pass VoC dynamic-K routing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from argus_cache.voc import VoCGate, find_voc_dir, probe_voc_sync


def run_terminal_chat(
    base_url: str,
    *,
    prompt: Optional[List[str]] = None,
    system: Optional[str] = None,
    temp: float = 0.6,
    think: bool = False,
    voc: bool = False,
    voc_dir: Optional[str] = None,
    moe_top_k: int = 0,
    think_k: int = 4,
) -> int:
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    thinking = bool(think)
    fixed_k = int(moe_top_k or 0)
    voc_gate: Optional[VoCGate] = None
    if voc or voc_dir:
        vdir = Path(voc_dir).expanduser() if voc_dir else find_voc_dir()
        if vdir:
            try:
                voc_gate = VoCGate.from_dir(vdir)
                print(f"🧭 VoC Gate aktif: {vdir.name}/{voc_gate.npz_path.name} (think_k={think_k})")
            except OSError:
                voc_gate = None

    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})

    def _stream_turn(user_text: str) -> None:
        messages.append({"role": "user", "content": user_text})
        turn_k = fixed_k
        turn_think = thinking
        voc_tag = ""
        if voc_gate is not None and turn_k == 0:
            try:
                dec = probe_voc_sync(base_url, voc_gate, messages, think_k=think_k, preserve_kv=True)
                turn_k = dec.moe_top_k
                turn_think = dec.enable_thinking
                voc_tag = f" | VoC={dec.voc:.2f} K={turn_k} probe={dec.probe_ms:.0f}ms"
            except Exception:
                pass
        payload: Dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "temperature": temp,
            "n_predict": -1,
            "chat_template_kwargs": {"enable_thinking": turn_think},
        }
        if turn_k > 0:
            payload["moe_top_k"] = turn_k

        full_reply: List[str] = []
        t0 = time.perf_counter()
        tok_count = 0
        printed_timings = False
        with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=None, write=60.0, pool=15.0)) as client:
            with client.stream("POST", endpoint, json=payload) as resp:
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
                    delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                    r_piece = delta.get("reasoning_content") or ""
                    c_piece = delta.get("content") or ""
                    if r_piece:
                        sys.stdout.write(f"\033[2m{r_piece}\033[0m")
                        sys.stdout.flush()
                        tok_count += 1
                    if c_piece:
                        sys.stdout.write(c_piece)
                        sys.stdout.flush()
                        full_reply.append(c_piece)
                        tok_count += 1
                    timings = chunk.get("timings")
                    if timings and timings.get("predicted_per_second"):
                        tps = timings["predicted_per_second"]
                        pps = timings.get("prompt_per_second", 0.0)
                        cn = timings.get("cache_n", 0)
                        sys.stdout.write(f"\n\033[36m[⚡ {tps:.1f} tok/s | pp {pps:.1f} | cache {cn}{voc_tag}]\033[0m")
                        printed_timings = True
        elapsed = max(1e-3, time.perf_counter() - t0)
        if tok_count and not printed_timings:
            sys.stdout.write(f"\n\033[36m[⚡ ~{tok_count / elapsed:.1f} tok/s{voc_tag}]\033[0m")
        print("\n")
        messages.append({"role": "assistant", "content": "".join(full_reply)})

    one_shot = " ".join(prompt or []).strip()
    if one_shot:
        _stream_turn(one_shot)
        return 0

    print(f"⚡ ARGUS Chat ({base_url}) — '/clear' sıfırlar, '/think' düşünme, '/exit' çıkar.\n")
    while True:
        try:
            user_inp = input("\033[1;32msen>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_inp:
            continue
        if user_inp in ("/exit", "/quit", "exit", "quit"):
            return 0
        if user_inp == "/clear":
            messages = [m for m in messages if m["role"] == "system"]
            print("🧹 Bağlam temizlendi.\n")
            continue
        if user_inp == "/think":
            thinking = not thinking
            print(f"🧠 Thinking: {'AÇIK' if thinking else 'KAPALI'}\n")
            continue
        try:
            _stream_turn(user_inp)
        except Exception as exc:
            print(f"\n❌ İstek hatası: {exc}\n")

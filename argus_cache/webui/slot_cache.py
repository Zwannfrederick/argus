"""Session & base-prefix KV slot persistence over llama-server's --slot-save-path API.

Single-slot llama-server (-np 1) drops the live KV cache whenever the user switches
sessions or opens a new chat, forcing 30-90 s cold prefills on CPU-MoE setups.
SlotCacheManager saves/restores slot 0 transparently with a bounded LRU disk quota
(disk-light: skips tiny prompts, never blocks chat on failure).
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger("argus.studio.slots")

DEFAULT_SLOTS_DIR = Path.home() / ".argus_runtime" / "slots"
DEFAULT_SLOT_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB LRU cap
MIN_TOKENS_TO_SAVE = 256

_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _safe_slug(raw: str, max_len: int = 24) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", (raw or "").strip()).strip("_")
    return (cleaned[:max_len] or "default")


def compute_model_fingerprint(
    model_path: str,
    context_length: Optional[int],
    vision_enabled: bool,
) -> str:
    raw = f"{Path(model_path).name if model_path else 'unknown'}|{context_length or 0}|{int(bool(vision_enabled))}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def compute_base_prefix_key(
    mode: str,
    vision_enabled: bool,
    web_mode: str,
    pc_mode: str,
    user_memory: str,
) -> str:
    mem_h = hashlib.sha256((user_memory or "").strip().encode("utf-8")).hexdigest()[:6]
    return f"{_safe_slug(mode, 12)}_v{int(bool(vision_enabled))}_w{_safe_slug(web_mode, 6)}_p{_safe_slug(pc_mode, 6)}_{mem_h}"


class SlotCacheManager:
    """Manages slot-0 save/restore across Studio sessions and warm base prefixes."""

    def __init__(
        self,
        slots_dir: Path = DEFAULT_SLOTS_DIR,
        *,
        max_bytes: int = DEFAULT_SLOT_MAX_BYTES,
        enabled: bool = True,
    ) -> None:
        self.slots_dir = slots_dir.expanduser().resolve(strict=False)
        self.max_bytes = max(64 * 1024 * 1024, int(max_bytes))
        self.enabled = bool(enabled)
        self.active_session_id: Optional[str] = None
        self.active_model_fp: Optional[str] = None
        self.active_tokens: int = 0
        self.supported: Optional[bool] = None  # None = unknown until first attempt
        self.last_event: Dict[str, Any] = {"status": "idle", "filename": None, "ms": 0}

    def session_filename(self, session_id: str, model_fp: str) -> str:
        return f"sess_{_safe_slug(session_id, 20)}_{_safe_slug(model_fp, 12)}.bin"

    def base_filename(self, base_key: str, model_fp: str) -> str:
        return f"base_{_safe_slug(base_key, 40)}_{_safe_slug(model_fp, 12)}.bin"

    def _slot_path(self, filename: str) -> Path:
        return self.slots_dir / filename

    def _ensure_dir(self) -> None:
        try:
            self.slots_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    @staticmethod
    def _base_url(upstream_url: str) -> str:
        u = upstream_url.rstrip("/")
        return u[:-3] if u.endswith("/v1") else u

    async def _post_slot_action(
        self,
        client: httpx.AsyncClient,
        upstream_url: str,
        action: str,
        filename: str,
        timeout_s: float = 20.0,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled or self.supported is False:
            return None
        url = f"{self._base_url(upstream_url)}/slots/0"
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                url,
                params={"action": action},
                json={"filename": filename},
                timeout=timeout_s,
            )
            if resp.status_code == 501:
                self.supported = False
                return None
            if resp.status_code == 200:
                self.supported = True
                data = resp.json() if resp.content else {}
                data["_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return data
            # 400/500 on restore usually means incompatible model/KV file -> drop stale file
            if action == "restore" and resp.status_code in (400, 404, 500):
                try:
                    self._slot_path(filename).unlink(missing_ok=True)
                except OSError:
                    pass
            return None
        except (httpx.HTTPError, ValueError, OSError, AttributeError, TypeError) as exc:
            logger.debug("slot %s(%s) skipped: %s", action, filename, exc)
            return None

    async def prepare_session(
        self,
        client: httpx.AsyncClient,
        upstream_url: str,
        *,
        session_id: str,
        model_fp: str,
        base_key: str,
        has_prior_msgs: bool,
    ) -> Dict[str, Any]:
        """Ensure slot 0 holds the best available KV cache before streaming a turn."""
        if not self.enabled or not model_fp or self.supported is False:
            return {"status": "disabled", "filename": None, "ms": 0}

        if self.active_session_id == session_id and self.active_model_fp == model_fp:
            self.last_event = {"status": "hot", "filename": None, "ms": 0}
            return dict(self.last_event)

        self._ensure_dir()
        candidates = []
        if has_prior_msgs:
            candidates.append(("session_restored", self.session_filename(session_id, model_fp)))
        candidates.append(("base_restored", self.base_filename(base_key, model_fp)))

        for status_tag, fname in candidates:
            fpath = self._slot_path(fname)
            if not fpath.is_file() or fpath.stat().st_size < 4096:
                continue
            res = await self._post_slot_action(client, upstream_url, "restore", fname)
            if res is not None and int(res.get("n_restored") or 0) > 0:
                try:
                    fpath.touch(exist_ok=True)
                except OSError:
                    pass
                self.active_session_id = session_id
                self.active_model_fp = model_fp
                self.active_tokens = int(res.get("n_restored") or 0)
                self.last_event = {
                    "status": status_tag,
                    "filename": fname,
                    "n_restored": self.active_tokens,
                    "ms": res.get("_elapsed_ms", 0),
                }
                return dict(self.last_event)

        self.active_session_id = session_id
        self.active_model_fp = model_fp
        self.active_tokens = 0
        self.last_event = {"status": "cold", "filename": None, "ms": 0}
        return dict(self.last_event)

    async def save_session(
        self,
        client: httpx.AsyncClient,
        upstream_url: str,
        *,
        session_id: str,
        model_fp: str,
        n_tokens: int,
        base_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist slot 0 for fast future resume and seed the warm base prefix if absent."""
        self.active_session_id = session_id
        self.active_model_fp = model_fp
        self.active_tokens = max(0, int(n_tokens))

        if not self.enabled or not model_fp or self.supported is False or self.active_tokens < MIN_TOKENS_TO_SAVE:
            return {"status": "skipped", "filename": None}

        self._ensure_dir()
        saved_info: Dict[str, Any] = {"status": "skipped", "filename": None}

        # Seed warm base prefix once per (mode, vision, web, pc, memory, model) so future new chats skip ~2K prefill.
        if base_key:
            base_name = self.base_filename(base_key, model_fp)
            base_path = self._slot_path(base_name)
            if not base_path.is_file() or base_path.stat().st_size < 4096:
                bres = await self._post_slot_action(client, upstream_url, "save", base_name)
                if bres is not None:
                    n_base = int(bres.get("n_saved") or 0)
                    if n_base < MIN_TOKENS_TO_SAVE:
                        try:
                            base_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    else:
                        saved_info = {"status": "base_saved", "filename": base_name, "n_saved": n_base, "ms": bres.get("_elapsed_ms", 0)}

        sess_name = self.session_filename(session_id, model_fp)
        sess_path = self._slot_path(sess_name)
        sres = await self._post_slot_action(client, upstream_url, "save", sess_name)
        if sres is not None:
            n_saved = int(sres.get("n_saved") or 0)
            if n_saved < MIN_TOKENS_TO_SAVE:
                try:
                    sess_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return {"status": "skipped", "filename": None, "n_saved": n_saved}
            saved_info = {
                "status": "saved",
                "filename": sess_name,
                "n_saved": n_saved,
                "ms": sres.get("_elapsed_ms", 0),
            }
            self.last_event = dict(saved_info)
            self.enforce_quota(keep={sess_name})
        return saved_info

    def delete_session_slots(self, session_id: str) -> int:
        if not self.slots_dir.is_dir():
            return 0
        prefix = f"sess_{_safe_slug(session_id, 20)}_"
        removed = 0
        for p in self.slots_dir.glob(f"{prefix}*.bin"):
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        if self.active_session_id == session_id:
            self.active_session_id = None
            self.active_tokens = 0
        return removed

    def enforce_quota(self, *, keep: Optional[set[str]] = None) -> int:
        """Evict oldest session slots first (then stale base slots) to stay under max_bytes."""
        if not self.slots_dir.is_dir():
            return 0
        keep_set = keep or set()
        entries = []
        total = 0
        for p in self.slots_dir.glob("*.bin"):
            try:
                st = p.stat()
            except OSError:
                continue
            total += st.st_size
            # Prefer keeping base_* prefixes over old session files
            is_base = p.name.startswith("base_")
            entries.append((is_base, st.st_mtime, st.st_size, p))
        if total <= self.max_bytes:
            return 0
        entries.sort(key=lambda it: (it[0], it[1]))
        removed = 0
        for _is_base, _mtime, sz, path in entries:
            if total <= self.max_bytes:
                break
            if path.name in keep_set:
                continue
            try:
                path.unlink(missing_ok=True)
                total -= sz
                removed += 1
            except OSError:
                pass
        return removed

    def summary(self) -> Dict[str, Any]:
        count = 0
        total_bytes = 0
        if self.slots_dir.is_dir():
            for p in self.slots_dir.glob("*.bin"):
                try:
                    total_bytes += p.stat().st_size
                    count += 1
                except OSError:
                    continue
        return {
            "enabled": self.enabled,
            "supported": self.supported,
            "saved_files": count,
            "total_mib": round(total_bytes / (1024 * 1024), 1),
            "max_gib": round(self.max_bytes / (1024**3), 1),
            "active_session_id": self.active_session_id,
            "last_event": dict(self.last_event),
        }

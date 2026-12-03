"""Thin, zero-dependency Python HTTP/SSE client SDK for the Rust `argusd` daemon."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional


class ArgusClientError(RuntimeError):
    """Raised when `argusd` returns an HTTP error or is unreachable."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SseEvent:
    event: str
    data: Dict[str, Any]


class ArgusClient:
    """Thin stdlib-only client for the ARGUS Rust control-plane daemon (`argusd`).

    Requires zero third-party packages (no FastAPI, Uvicorn, Pydantic, NumPy, or Torch).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8090",
        *,
        api_token: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token
        self.timeout = float(timeout)

    def _headers(self, *, json_body: bool = False) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Accept": "application/json"}
        if json_body:
            hdrs["Content-Type"] = "application/json"
        if self.api_token:
            hdrs["Authorization"] = f"Bearer {self.api_token}"
        return hdrs

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers=self._headers(json_body=payload is not None),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise ArgusClientError(f"HTTP {exc.code}: {detail}", status_code=exc.code) from exc
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise ArgusClientError(f"ARGUS request failed: {exc}") from exc

    def health(self) -> Dict[str, Any]:
        return self._request_json("GET", "/health")

    def status(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/status")

    def capabilities(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/capabilities")

    def models(self) -> List[Dict[str, Any]]:
        data = self._request_json("GET", "/api/models")
        models = data.get("models")
        return list(models) if isinstance(models, list) else []

    def switch_model(
        self,
        model_path: str,
        *,
        vram_profile: Optional[str] = None,
        enable_vision: bool = True,
        num_ctx: Optional[int] = None,
        timeout: float = 150.0,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model_path": model_path,
            "enable_vision": bool(enable_vision),
        }
        if vram_profile is not None:
            payload["vram_profile"] = vram_profile
        if num_ctx is not None:
            payload["num_ctx"] = int(num_ctx)
        return self._request_json("POST", "/api/models/switch", payload, timeout=timeout)

    def loras(self) -> List[Dict[str, Any]]:
        data = self._request_json("GET", "/api/loras")
        adapters = data.get("adapters")
        return list(adapters) if isinstance(adapters, list) else []

    def set_loras(self, adapters: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._request_json("POST", "/api/loras", {"adapters": adapters})

    def stop(self) -> Dict[str, Any]:
        return self._request_json("POST", "/api/chat/stop", {})

    def profile(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/profile")

    def reset_profile(self) -> Dict[str, Any]:
        return self._request_json("POST", "/api/profile/reset", {})

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        routing: str = "auto",
        think_k: int = 4,
        temperature: float = 0.6,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        lora_id: Optional[int] = None,
        timeout: float = 600.0,
    ) -> Iterator[SseEvent]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "routing": routing,
            "think_k": int(think_k),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if enable_thinking is not None:
            payload["enable_thinking"] = bool(enable_thinking)
        if lora_id is not None:
            payload["lora_id"] = int(lora_id)

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(json_body=True),
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise ArgusClientError(f"HTTP {exc.code}: {detail}", status_code=exc.code) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ArgusClientError(f"ARGUS stream failed: {exc}") from exc

        with resp:
            event_name = "message"
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("event:"):
                    event_name = line[6:].strip() or "message"
                elif line.startswith("data:"):
                    raw_data = line[5:].strip()
                    if not raw_data:
                        continue
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        yield SseEvent(event=event_name, data=parsed)

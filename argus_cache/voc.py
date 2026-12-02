"""Pure-NumPy self-supervised VoC gate and single-pass KV-preserving dynamic-K router.

Works with Gemma-4-26B-A4B-QAT-KAT-v1's Q4_0-native linear probe (``voc_gate_q40.npz``, 11 KB)
or 2-layer MLP reference gate (``voc_gate.npz``), zero PyTorch required.

Single-pass flow against ARGUS ``llama-server`` (``--embeddings --pooling last``):
  1. Render exact chat prompt via ``/apply-template`` (``enable_thinking=False``).
  2. Call ``/embeddings`` with ``moe_top_k=2, embd_normalize=-1, preserve_kv=True``.
     ARGUS saves an ``end-1`` checkpoint (SWA-safe) and keeps the slot KV intact.
  3. Score ``RMSNorm(h2)`` on CPU in <0.1 ms to choose ``(moe_top_k, enable_thinking)``.
  4. When ``K=2`` is chosen (easy/aleatoric), ``/v1/chat/completions`` reuses ``N-1`` cached
     tokens (evaluates 1 token, zero double prefill). When ``K=4/8`` is chosen, ARGUS detects
     the ``moe_top_k`` change in-server and cleanly re-evaluates with P3 (zero KV contamination).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np


@dataclass(frozen=True)
class VoCDecision:
    voc: float
    moe_top_k: int
    enable_thinking: bool
    probe_ms: float
    kv_preserved: bool
    moe_top_k_layers: Optional[List[int]] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "voc": round(self.voc, 4),
            "moe_top_k": self.moe_top_k,
            "enable_thinking": self.enable_thinking,
            "probe_ms": round(self.probe_ms, 1),
            "kv_preserved": self.kv_preserved,
        }
        if self.moe_top_k_layers:
            out["moe_top_k_layers"] = self.moe_top_k_layers
        return out


class VoCGate:
    """Exact NumPy VoC gate supporting linear Q4_0-native and 2-layer MLP checkpoints."""

    def __init__(self, npz_path: Path, cal_path: Path) -> None:
        self.npz_path = Path(npz_path)
        self.cal_path = Path(cal_path)
        with np.load(self.npz_path) as z:
            self.is_linear = "linear_w" in z.files
            if self.is_linear:
                self.linear_w = z["linear_w"].astype(np.float32)
                self.linear_b = float(z["linear_b"].reshape(-1)[0])
                self.n_params = int(self.linear_w.size + 1)
            else:
                self.norm_w = z["in_norm.weight"].astype(np.float32)
                self.fc1_w = z["fc1.weight"].astype(np.float32)
                self.fc1_b = z["fc1.bias"].astype(np.float32)
                self.fc2_w = z["fc2.weight"].astype(np.float32)
                self.fc2_b = z["fc2.bias"].astype(np.float32)
                self.n_params = int(
                    self.norm_w.size + self.fc1_w.size + self.fc1_b.size + self.fc2_w.size + self.fc2_b.size
                )
        cal = json.loads(self.cal_path.read_text(encoding="utf-8"))
        self.tau_k4 = float(cal["tau_k4"])
        self.tau_k8 = float(cal["tau_k8"])
        self.use_logit = bool(cal.get("use_logit", False))
        self.default_ent = float(cal.get("default_entropy", 0.5))
        self.default_maxp = float(cal.get("default_max_prob", 0.8))

    @classmethod
    def from_dir(cls, voc_dir: str | Path) -> "VoCGate":
        d = Path(voc_dir).expanduser()
        npz = d / "voc_gate_q40.npz" if (d / "voc_gate_q40.npz").is_file() else d / "voc_gate.npz"
        cal = (
            d / "voc_calibration_q40.json"
            if (d / "voc_calibration_q40.json").is_file()
            else d / "voc_calibration.json"
        )
        if not npz.is_file() or not cal.is_file():
            raise FileNotFoundError(f"VoC gate files not found in {d}")
        return cls(npz, cal)

    def predict(
        self,
        h: np.ndarray,
        entropy: Optional[float] = None,
        max_prob: Optional[float] = None,
    ) -> float:
        hf = np.asarray(h, dtype=np.float32).reshape(-1)
        expected_dim = self.linear_w.size if self.is_linear else self.norm_w.size
        if hf.size != expected_dim:
            raise ValueError(f"VoC hidden dim mismatch: got {hf.size}, expected {expected_dim}")
        rms = math.sqrt(float(np.mean(hf * hf)) + 1e-6)
        if self.is_linear:
            zn = hf / rms
            logit = float(zn @ self.linear_w + self.linear_b)
            if self.use_logit:
                return logit
            return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        zn = (hf / rms) * self.norm_w
        ent = self.default_ent if entropy is None else float(entropy)
        mp = self.default_maxp if max_prob is None else float(max_prob)
        x = np.concatenate([zn, np.array([ent, mp], dtype=np.float32)])
        h1 = x @ self.fc1_w.T + self.fc1_b
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -40.0, 40.0)))
        return float((h1 @ self.fc2_w.T + self.fc2_b)[0])

    def route(self, voc: float, *, think_k: int = 4) -> Tuple[int, bool]:
        """Map VoC score to ``(moe_top_k, enable_thinking)``."""
        if voc >= self.tau_k8:
            return int(think_k), True
        if voc >= self.tau_k4:
            return 4, False
        return 2, False

    def info(self) -> Dict[str, Any]:
        return {
            "gate_file": self.npz_path.name,
            "kind": "linear" if self.is_linear else "mlp",
            "params": self.n_params,
            "tau_k4": round(self.tau_k4, 4),
            "tau_k8": round(self.tau_k8, 4),
        }


def build_layer_k_profile(
    n_layers: int,
    *,
    edge_k: int = 4,
    mid_k: int = 8,
    mid_start_frac: float = 0.25,
    mid_end_frac: float = 0.75,
) -> List[int]:
    """Build an hourglass per-layer ``moe_top_k_layers`` schedule (low K at edges, high K in middle)."""
    if n_layers <= 0:
        return []
    lo = max(0, min(n_layers, int(round(n_layers * mid_start_frac))))
    hi = max(lo, min(n_layers, int(round(n_layers * mid_end_frac))))
    return [mid_k if lo <= il < hi else edge_k for il in range(n_layers)]


def find_voc_dir(candidates: Optional[List[str | Path]] = None) -> Optional[Path]:
    """Locate a directory containing ``voc_gate_q40.npz`` + calibration JSON.

    External directories can be supplied via ``candidates`` or ``ARGUS_VOC_DIR`` / ``ARGUS_VOC_DIRS``.
    """
    repo_root = Path(__file__).resolve().parent.parent
    search: List[Path] = [Path(c).expanduser() for c in (candidates or []) if c]
    for env_key in ("ARGUS_VOC_DIR", "ARGUS_VOC_DIRS"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            search.extend(Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip())
    search.extend([
        repo_root / "scratch" / "models" / "voc",
        repo_root / "scratch" / "models" / "gemma4-kat-v1",
        repo_root / "scratch" / "models",
        Path.home() / ".argus_runtime" / "voc",
        Path.home() / "models" / "voc",
        Path.home() / "models" / "gemma4-kat-v1",
    ])
    for d in search:
        if not d.is_dir():
            continue
        has_q40 = (d / "voc_gate_q40.npz").is_file() and (d / "voc_calibration_q40.json").is_file()
        has_ref = (d / "voc_gate.npz").is_file() and (d / "voc_calibration.json").is_file()
        if has_q40 or has_ref:
            return d
    return None


def _extract_embedding_vec(emb_res: Any) -> np.ndarray:
    vec = emb_res[0]["embedding"] if isinstance(emb_res, list) else emb_res["data"][0]["embedding"]
    if vec and isinstance(vec[0], list):
        vec = vec[-1]
    return np.asarray(vec, dtype=np.float32)


def _has_multimodal_content(messages: List[Dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_audio"):
                    return True
    return False


def _fallback_gemma4_prompt(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        if role == "assistant":
            parts.append(f"<|turn>model\n{content}<turn|>\n")
        elif role == "system":
            parts.append(f"<|turn>system\n{content}<turn|>\n")
        else:
            parts.append(f"<|turn>user\n{content}<turn|>\n")
    parts.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "".join(parts)


async def probe_voc_async(
    client: httpx.AsyncClient,
    upstream_base: str,
    gate: VoCGate,
    messages: List[Dict[str, Any]],
    *,
    think_k: int = 4,
    preserve_kv: bool = True,
    lora: Optional[List[Dict[str, Any]]] = None,
) -> VoCDecision:
    """Run a single-pass K=2 VoC probe via ``/embeddings`` (preserving slot KV when supported)."""
    base = upstream_base.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    t0 = time.perf_counter()

    multimodal = _has_multimodal_content(messages)
    emb_payload: Dict[str, Any] = {
        "embd_normalize": -1,
        "moe_top_k": 2,
        "preserve_kv": bool(preserve_kv and not multimodal),
    }
    if lora is not None:
        emb_payload["lora"] = lora

    if multimodal:
        emb_payload["content"] = _fallback_gemma4_prompt(messages)
    else:
        prompt_text = ""
        try:
            tr = await client.post(
                f"{base}/apply-template",
                json={
                    "messages": messages,
                    "add_generation_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=15.0,
            )
            if tr.status_code == 200:
                prompt_text = str(tr.json().get("prompt") or "")
        except httpx.HTTPError:
            prompt_text = ""
        if not prompt_text:
            prompt_text = _fallback_gemma4_prompt(messages)
        emb_payload["content"] = prompt_text

    er = await client.post(f"{base}/embeddings", json=emb_payload, timeout=180.0)
    er.raise_for_status()
    h2 = _extract_embedding_vec(er.json())
    voc = gate.predict(h2)
    chosen_k, enable_thinking = gate.route(voc, think_k=think_k)
    probe_ms = (time.perf_counter() - t0) * 1000.0
    return VoCDecision(
        voc=voc,
        moe_top_k=chosen_k,
        enable_thinking=enable_thinking,
        probe_ms=probe_ms,
        kv_preserved=bool(emb_payload["preserve_kv"] and chosen_k == 2 and not enable_thinking),
    )


def probe_voc_sync(
    upstream_base: str,
    gate: VoCGate,
    messages: List[Dict[str, Any]],
    *,
    think_k: int = 4,
    preserve_kv: bool = True,
) -> VoCDecision:
    """Synchronous counterpart of :func:`probe_voc_async` for CLI and benchmarks."""
    base = upstream_base.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    t0 = time.perf_counter()

    multimodal = _has_multimodal_content(messages)
    emb_payload: Dict[str, Any] = {
        "embd_normalize": -1,
        "moe_top_k": 2,
        "preserve_kv": bool(preserve_kv and not multimodal),
    }

    with httpx.Client(timeout=180.0) as client:
        if multimodal:
            emb_payload["content"] = _fallback_gemma4_prompt(messages)
        else:
            prompt_text = ""
            try:
                tr = client.post(
                    f"{base}/apply-template",
                    json={
                        "messages": messages,
                        "add_generation_prompt": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=15.0,
                )
                if tr.status_code == 200:
                    prompt_text = str(tr.json().get("prompt") or "")
            except httpx.HTTPError:
                prompt_text = ""
            if not prompt_text:
                prompt_text = _fallback_gemma4_prompt(messages)
            emb_payload["content"] = prompt_text

        er = client.post(f"{base}/embeddings", json=emb_payload)
        er.raise_for_status()
        h2 = _extract_embedding_vec(er.json())

    voc = gate.predict(h2)
    chosen_k, enable_thinking = gate.route(voc, think_k=think_k)
    probe_ms = (time.perf_counter() - t0) * 1000.0
    return VoCDecision(
        voc=voc,
        moe_top_k=chosen_k,
        enable_thinking=enable_thinking,
        probe_ms=probe_ms,
        kv_preserved=bool(emb_payload["preserve_kv"] and chosen_k == 2 and not enable_thinking),
    )

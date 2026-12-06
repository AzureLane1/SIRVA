"""OpenJarvis Local-First Inference Engine Bridge for SIRVA.

Adapted from Stanford OpenJarvis (https://github.com/open-jarvis/OpenJarvis, Apache-2.0).
Zero mandatory extra dependencies (100% Python stdlib HTTP), automatically bridging to:
  1. Installed ``openjarvis`` Python SDK (``from openjarvis import Jarvis``) if available.
  2. Running OpenJarvis local server (``http://localhost:8000/v1/chat/completions``).
  3. Running Ollama local daemon (``http://localhost:11434/api/chat``), including Qwen3
     ``/think`` & ``/no_think`` control-token stripping.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_OPENJARVIS_SERVER = "http://localhost:8000"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
_DETECT_CACHE_TTL = 15.0
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)


@dataclass
class LocalEngineStatus:
    """Detected local OpenJarvis / Ollama inference backend status."""

    available: bool
    backend: str = "none"  # "openjarvis_sdk" | "openjarvis_server" | "ollama" | "none"
    endpoint: str = ""
    model: str = ""
    models: list[str] | None = None
    sdk_installed: bool = False


@dataclass
class LocalGenerationResult:
    """Response + telemetry returned by a local OpenJarvis / Ollama inference call."""

    text: str
    backend: str
    model: str
    latency_seconds: float
    estimated_tokens: int


class OpenJarvisEngineBridge:
    """Zero-dependency bridge connecting SIRVA to local OpenJarvis / Ollama LLMs."""

    def __init__(
        self,
        *,
        server_url: str = DEFAULT_OPENJARVIS_SERVER,
        ollama_url: str = DEFAULT_OLLAMA_HOST,
        preferred_model: str = "",
        timeout_sec: float = 20.0,
    ) -> None:
        self.server_url = (server_url or DEFAULT_OPENJARVIS_SERVER).strip().rstrip("/")
        self.ollama_url = (ollama_url or DEFAULT_OLLAMA_HOST).strip().rstrip("/")
        self.preferred_model = (preferred_model or "").strip()
        self.timeout_sec = max(3.0, float(timeout_sec))
        self._lock = threading.Lock()
        self._cached_status: LocalEngineStatus | None = None
        self._cached_at: float = 0.0
        self._sdk_checked = False
        self._sdk_available = False

    def configure(
        self,
        *,
        server_url: str | None = None,
        ollama_url: str | None = None,
        preferred_model: str | None = None,
    ) -> None:
        if server_url is not None:
            self.server_url = (server_url or DEFAULT_OPENJARVIS_SERVER).strip().rstrip("/")
        if ollama_url is not None:
            self.ollama_url = (ollama_url or DEFAULT_OLLAMA_HOST).strip().rstrip("/")
        if preferred_model is not None:
            self.preferred_model = (preferred_model or "").strip()
        with self._lock:
            self._cached_status = None
            self._cached_at = 0.0

    def _is_sdk_installed(self) -> bool:
        if not self._sdk_checked:
            self._sdk_checked = True
            try:
                import openjarvis  # type: ignore  # noqa: F401

                self._sdk_available = True
            except Exception:
                self._sdk_available = False
        return self._sdk_available

    @staticmethod
    def _http_get_json(url: str, timeout: float = 0.35) -> dict[str, Any] | None:
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    return data if isinstance(data, dict) else None
        except Exception:
            return None
        return None

    def detect_local_engine(self, *, force_refresh: bool = False) -> LocalEngineStatus:
        """Fast (<150ms cached / <0.4s probe) discovery of local OpenJarvis Server or Ollama."""
        now = time.monotonic()
        if not force_refresh:
            with self._lock:
                if self._cached_status is not None and (now - self._cached_at) < _DETECT_CACHE_TTL:
                    return self._cached_status

        sdk_ok = self._is_sdk_installed()
        status = LocalEngineStatus(available=False, backend="none", sdk_installed=sdk_ok)

        # 1. Probe OpenJarvis OpenAI-compatible Server (default http://localhost:8000/v1/models)
        oj_models_resp = self._http_get_json(f"{self.server_url}/v1/models", timeout=0.35)
        if oj_models_resp is not None:
            raw_list = oj_models_resp.get("data") or []
            names = [str(m.get("id") or "") for m in raw_list if isinstance(m, dict) and m.get("id")]
            chosen = self._pick_model(names)
            status = LocalEngineStatus(
                available=True,
                backend="openjarvis_server",
                endpoint=self.server_url,
                model=chosen or "openjarvis-default",
                models=names,
                sdk_installed=sdk_ok,
            )
        else:
            # 2. Probe local Ollama daemon (default http://localhost:11434/api/tags)
            ol_resp = self._http_get_json(f"{self.ollama_url}/api/tags", timeout=0.35)
            if ol_resp is not None:
                raw_models = ol_resp.get("models") or []
                names = [
                    str(m.get("name") or "")
                    for m in raw_models
                    if isinstance(m, dict)
                    and m.get("name")
                    and "embed" not in str(m.get("name") or "").lower()
                ]
                if names:
                    chosen = self._pick_model(names)
                    status = LocalEngineStatus(
                        available=True,
                        backend="ollama",
                        endpoint=self.ollama_url,
                        model=chosen,
                        models=names,
                        sdk_installed=sdk_ok,
                    )

        with self._lock:
            self._cached_status = status
            self._cached_at = time.monotonic()
        return status

    def _pick_model(self, available: list[str]) -> str:
        if not available:
            return self.preferred_model
        if self.preferred_model:
            for m in available:
                if m.lower() == self.preferred_model.lower() or self.preferred_model.lower() in m.lower():
                    return m
            return self.preferred_model
        # Prefer fast chat/instruction models (gemma3, qwen3, llama3, phi4, mistral)
        prefs = ("qwen3", "gemma3", "llama3", "qwen2.5", "phi4", "mistral")
        for kw in prefs:
            for m in available:
                if kw in m.lower():
                    return m
        return available[0]

    @staticmethod
    def _strip_reasoning_tokens(text: str) -> str:
        cleaned = _THINK_TAG_RE.sub("", text or "")
        cleaned = cleaned.replace("/no_think", "").replace("/think", "")
        return cleaned.strip()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        system_prompt: str = "",
        max_tokens: int = 480,
        temperature: float = 0.4,
        on_stream_text: Callable[[str], None] | None = None,
        on_stream_sentence: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> LocalGenerationResult | None:
        """Run chat completion against local OpenJarvis Server or Ollama (with live streaming!)."""
        status = self.detect_local_engine()
        if not status.available:
            return None

        full_msgs: list[dict[str, str]] = []
        if system_prompt:
            full_msgs.append({"role": "system", "content": system_prompt})
        for m in messages:
            role = str(m.get("role") or "user")
            if role == "model":
                role = "assistant"
            content = str(m.get("content") or "").strip()
            if content:
                full_msgs.append({"role": role, "content": content})

        t0 = time.monotonic()
        if status.backend == "openjarvis_server":
            text = self._chat_openai_compat(
                f"{status.endpoint}/v1/chat/completions",
                model=status.model,
                messages=full_msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                on_stream_text=on_stream_text,
                on_stream_sentence=on_stream_sentence,
                cancel_event=cancel_event,
            )
        elif status.backend == "ollama":
            text = self._chat_ollama(
                f"{status.endpoint}/api/chat",
                model=status.model,
                messages=full_msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                on_stream_text=on_stream_text,
                on_stream_sentence=on_stream_sentence,
                cancel_event=cancel_event,
            )
        else:
            return None

        cleaned = self._strip_reasoning_tokens(text)
        if not cleaned:
            return None
        elapsed = max(0.001, time.monotonic() - t0)
        est_tokens = max(1, int(len(cleaned.split()) * 1.35))
        return LocalGenerationResult(
            text=cleaned,
            backend=status.backend,
            model=status.model,
            latency_seconds=round(elapsed, 3),
            estimated_tokens=est_tokens,
        )

    def _chat_openai_compat(
        self,
        url: str,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        on_stream_text: Callable[[str], None] | None,
        on_stream_sentence: Callable[[str], None] | None,
        cancel_event: threading.Event | None,
    ) -> str:
        want_stream = on_stream_text is not None or on_stream_sentence is not None
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": want_stream,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream" if want_stream else "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                if not want_stream:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    choices = data.get("choices") or []
                    if choices:
                        return str((choices[0].get("message") or {}).get("content") or "")
                    return ""

                parts: list[str] = []
                sent_buf = ""
                for raw_line in resp:
                    if cancel_event is not None and cancel_event.is_set():
                        return ""
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    blob = line[5:].strip()
                    if not blob or blob == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(blob)
                        delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                    except Exception:
                        delta = ""
                    if delta:
                        parts.append(delta)
                        sent_buf = self._emit_stream_callbacks(
                            "".join(parts), delta, sent_buf, on_stream_text, on_stream_sentence
                        )
                if on_stream_sentence is not None and sent_buf.strip():
                    try:
                        on_stream_sentence(sent_buf.strip())
                    except Exception:
                        pass
                return "".join(parts)
        except Exception as exc:
            logger.debug("OpenJarvis server chat failed: %s", exc)
            return ""

    def _chat_ollama(
        self,
        url: str,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        on_stream_text: Callable[[str], None] | None,
        on_stream_sentence: Callable[[str], None] | None,
        cancel_event: threading.Event | None,
    ) -> str:
        want_stream = on_stream_text is not None or on_stream_sentence is not None
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "stream": want_stream,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "num_ctx": 8192,
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                if not want_stream:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    return str((data.get("message") or {}).get("content") or "")

                parts: list[str] = []
                sent_buf = ""
                for raw_line in resp:
                    if cancel_event is not None and cancel_event.is_set():
                        return ""
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        delta = str((obj.get("message") or {}).get("content") or "")
                    except Exception:
                        delta = ""
                    if delta:
                        parts.append(delta)
                        sent_buf = self._emit_stream_callbacks(
                            "".join(parts), delta, sent_buf, on_stream_text, on_stream_sentence
                        )
                if on_stream_sentence is not None and sent_buf.strip():
                    try:
                        on_stream_sentence(sent_buf.strip())
                    except Exception:
                        pass
                return "".join(parts)
        except Exception as exc:
            logger.debug("Ollama local chat failed: %s", exc)
            return ""

    @staticmethod
    def _emit_stream_callbacks(
        full_so_far: str,
        delta: str,
        sent_buf: str,
        on_stream_text: Callable[[str], None] | None,
        on_stream_sentence: Callable[[str], None] | None,
    ) -> str:
        if on_stream_text is not None:
            try:
                on_stream_text(full_so_far)
            except Exception:
                pass
        if on_stream_sentence is not None:
            sent_buf += delta
            while True:
                m = re.search(r"([.!?](?=\s)|\n)", sent_buf)
                if not m:
                    break
                cut = m.end()
                cand = sent_buf[:cut].strip()
                sent_buf = sent_buf[cut:].lstrip()
                if len(cand) >= 10:
                    try:
                        on_stream_sentence(cand)
                    except Exception:
                        pass
                elif cand:
                    sent_buf = f"{cand} {sent_buf}".strip()
                    break
        return sent_buf

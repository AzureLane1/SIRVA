"""Persistent active conversation store so SIRVA never loses or resets chats on close/restart.

Stores the exact live conversation thread in ``~/.sirva/active_conversation.json`` (or next to
``memory.db`` when running with a custom memory path).

Key guarantees:
- Closing/hiding the HUD OR restarting SIRVA.exe restores the exact ongoing conversation
  (both visible UI messages AND Gemini/OpenJarvis LLM history).
- Clicking ``NEW`` (or asking for a new conversation) writes an explicit empty active session so
  subsequent restarts stay clean instead of resurrecting pre-reset rows from ``memory.db``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sirva.config import APP_DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_CONVERSATION_FILE = APP_DATA_DIR / "active_conversation.json"
DEFAULT_MAX_MESSAGES = 48  # 24 full user/SIRVA turns


class ActiveConversationStore:
    """Thread-safe, atomic JSON persistence for SIRVA's active conversation thread."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        max_messages: int = DEFAULT_MAX_MESSAGES,
    ) -> None:
        self.path = Path(path) if path is not None else DEFAULT_CONVERSATION_FILE
        self.max_messages = max(4, int(max_messages))
        self._lock = threading.Lock()

    def exists(self) -> bool:
        return self.path.exists()

    def _read_raw_locked(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": 1, "session_id": uuid.uuid4().hex[:12], "updated_at": "", "messages": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("messages"), list):
                return data
        except Exception as exc:
            logger.debug("Could not read active conversation file %s: %s", self.path, exc)
        return {"version": 1, "session_id": uuid.uuid4().hex[:12], "updated_at": "", "messages": []}

    def _write_raw_locked(self, payload: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, self.path)
        except Exception as exc:
            logger.debug("Failed to persist active conversation to %s: %s", self.path, exc)

    def load_messages(self) -> list[dict[str, str]]:
        """Return persisted messages as ordered dicts: {role, text, model_text, timestamp}."""
        with self._lock:
            data = self._read_raw_locked()
            cleaned: list[dict[str, str]] = []
            for item in data.get("messages", []):
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role", "")).strip().lower()
                if role in ("assistant", "model"):
                    role = "sirva"
                if role not in ("user", "sirva"):
                    continue
                text = str(item.get("text", "")).strip()
                model_text = str(item.get("model_text", "") or text).strip()
                if not text and not model_text:
                    continue
                cleaned.append(
                    {
                        "role": role,
                        "text": text or model_text,
                        "model_text": model_text or text,
                        "timestamp": str(item.get("timestamp", "")),
                    }
                )
            return cleaned[-self.max_messages :]

    def ui_pairs(self) -> list[tuple[str, str]]:
        """Return ordered ``('user'|'sirva', display_text)`` pairs for restoring the HUD feed."""
        return [(m["role"], m["text"]) for m in self.load_messages() if m.get("text")]

    def append_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        model_assistant_text: str | None = None,
    ) -> None:
        """Append a completed user/SIRVA exchange atomically to disk."""
        u = (user_text or "").strip()
        a = (assistant_text or "").strip()
        if not u and not a:
            return
        ma = (model_assistant_text or a).strip()
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            data = self._read_raw_locked()
            msgs: list[dict[str, Any]] = list(data.get("messages") or [])
            if u:
                msgs.append({"role": "user", "text": u, "model_text": u, "timestamp": now})
            if a:
                msgs.append({"role": "sirva", "text": a, "model_text": ma, "timestamp": now})
            if len(msgs) > self.max_messages:
                msgs = msgs[-self.max_messages :]
            payload = {
                "version": 1,
                "session_id": str(data.get("session_id") or uuid.uuid4().hex[:12]),
                "updated_at": now,
                "messages": msgs,
            }
            self._write_raw_locked(payload)

    def save_messages(self, messages: list[dict[str, str]]) -> None:
        """Persist a full message list (used for one-time hydration from legacy memory.db)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            trimmed = list(messages)[-self.max_messages :]
            payload = {
                "version": 1,
                "session_id": uuid.uuid4().hex[:12],
                "updated_at": now,
                "messages": trimmed,
            }
            self._write_raw_locked(payload)

    def clear(self) -> None:
        """Explicitly start a brand-new conversation session (only when the user asks for NEW)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            payload = {
                "version": 1,
                "session_id": uuid.uuid4().hex[:12],
                "updated_at": now,
                "messages": [],
            }
            self._write_raw_locked(payload)

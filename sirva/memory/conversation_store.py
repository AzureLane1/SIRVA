"""Conversation session & long-term conversation memory store for SIRVA.

Lifecycle:
- While SIRVA is open, turns append live to ``~/.sirva/active_conversation.json``.
- Whenever SIRVA is closed (``✕`` / ``Esc`` / Alt+F4 / quit) or ``NEW`` is clicked,
  the previous conversation is **archived into long-term memory**
  (``~/.sirva/conversation_memory.json``) and the active chat resets to a **clean fresh
  conversation**.
- On every turn of a fresh conversation, ``build_memory_context()`` injects concise recall
  of recent & topic-relevant archived conversations so SIRVA remembers everything you talked
  about previously without cluttering the chat screen!
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sirva.config import APP_DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_CONVERSATION_FILE = APP_DATA_DIR / "active_conversation.json"
DEFAULT_MAX_MESSAGES = 48  # 24 full user/SIRVA turns
DEFAULT_MAX_ARCHIVED_SESSIONS = 40


class ActiveConversationStore:
    """Thread-safe, atomic JSON persistence for active chats + archived conversation memory."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        max_messages: int = DEFAULT_MAX_MESSAGES,
        max_archived_sessions: int = DEFAULT_MAX_ARCHIVED_SESSIONS,
    ) -> None:
        self.path = Path(path) if path is not None else DEFAULT_CONVERSATION_FILE
        self.archive_path = self.path.with_name("conversation_memory.json")
        self.max_messages = max(4, int(max_messages))
        self.max_archived_sessions = max(5, int(max_archived_sessions))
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

    def _write_json_atomic_locked(self, target: Path, payload: Any) -> None:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_name(f"{target.stem}.{threading.get_ident()}.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, target)
        except Exception as exc:
            logger.debug("Failed to persist conversation data to %s: %s", target, exc)

    def _write_raw_locked(self, payload: dict[str, Any]) -> None:
        self._write_json_atomic_locked(self.path, payload)

    def _read_archive_locked(self) -> list[dict[str, Any]]:
        if not self.archive_path.exists():
            return []
        try:
            data = json.loads(self.archive_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("sessions"), list):
                return [s for s in data["sessions"] if isinstance(s, dict)]
            if isinstance(data, list):
                return [s for s in data if isinstance(s, dict)]
        except Exception as exc:
            logger.debug("Could not read archived conversations %s: %s", self.archive_path, exc)
        return []

    def _write_archive_locked(self, sessions: list[dict[str, Any]]) -> None:
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "sessions": sessions[-self.max_archived_sessions :],
        }
        self._write_json_atomic_locked(self.archive_path, payload)

    @staticmethod
    def _clean_message_list(raw_msgs: list[Any], limit: int) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for item in raw_msgs:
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
        return cleaned[-limit:]

    @staticmethod
    def _build_session_summary(messages: list[dict[str, str]]) -> tuple[str, str]:
        first_user = next((m["text"] for m in messages if m.get("role") == "user" and m.get("text")), "")
        title = (first_user[:72] + "…") if len(first_user) > 72 else (first_user or "Saved Conversation")
        snippets: list[str] = []
        for m in messages[-8:]:
            who = "User" if m.get("role") == "user" else "SIRVA"
            txt = re.sub(r"\s+", " ", m.get("text", "")).strip()
            if len(txt) > 140:
                txt = txt[:139] + "…"
            if txt:
                snippets.append(f"{who}: {txt}")
        return title, " | ".join(snippets)

    def load_messages(self) -> list[dict[str, str]]:
        """Return active conversation messages as ordered dicts: {role, text, model_text, timestamp}."""
        with self._lock:
            data = self._read_raw_locked()
            return self._clean_message_list(data.get("messages", []), self.max_messages)

    def ui_pairs(self) -> list[tuple[str, str]]:
        """Return ordered ``('user'|'sirva', display_text)`` pairs for the active HUD feed."""
        return [(m["role"], m["text"]) for m in self.load_messages() if m.get("text")]

    def append_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        model_assistant_text: str | None = None,
    ) -> None:
        """Append a completed user/SIRVA exchange atomically to the active session."""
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
        """Persist a full active message list."""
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

    def archive_current_and_reset(self) -> dict[str, Any] | None:
        """Save the current active conversation into long-term memory and start a clean new conversation."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            data = self._read_raw_locked()
            msgs = self._clean_message_list(data.get("messages", []), self.max_messages)
            archived_entry: dict[str, Any] | None = None
            if msgs:
                title, summary = self._build_session_summary(msgs)
                session_id = str(data.get("session_id") or uuid.uuid4().hex[:12])
                archived_entry = {
                    "session_id": session_id,
                    "archived_at": now,
                    "title": title,
                    "turn_count": sum(1 for m in msgs if m["role"] == "user") or len(msgs),
                    "summary": summary,
                    "messages": [
                        {"role": m["role"], "text": m["text"], "timestamp": m.get("timestamp", "")}
                        for m in msgs
                    ],
                }
                sessions = self._read_archive_locked()
                # Avoid duplicate archive if same session_id with identical length was already saved
                sessions = [s for s in sessions if s.get("session_id") != session_id]
                sessions.append(archived_entry)
                self._write_archive_locked(sessions)

            fresh_payload = {
                "version": 1,
                "session_id": uuid.uuid4().hex[:12],
                "updated_at": now,
                "messages": [],
            }
            self._write_raw_locked(fresh_payload)
            return archived_entry

    def list_archived_conversations(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return newest-first archived conversation sessions saved in memory."""
        with self._lock:
            sessions = self._read_archive_locked()
            return list(reversed(sessions))[: max(1, int(limit))]

    def export_archived_conversations(self) -> list[dict[str, Any]]:
        """Export archived conversation sessions in chronological order for cloud sync."""
        with self._lock:
            return list(self._read_archive_locked())[-self.max_archived_sessions :]

    def import_archived_conversations(self, remote_sessions: list[dict[str, Any]]) -> int:
        """Losslessly merge archived conversation sessions from another device (Windows/Android/Vercel KV)."""
        if not isinstance(remote_sessions, list) or not remote_sessions:
            return 0
        with self._lock:
            local_sessions = self._read_archive_locked()
            by_id: dict[str, dict[str, Any]] = {}
            seen_keys: set[tuple[str, str]] = set()
            for sess in local_sessions:
                sid = str(sess.get("session_id") or "").strip()
                if sid:
                    by_id[sid] = sess
                seen_keys.add((str(sess.get("title") or "").strip().lower(), str(sess.get("archived_at") or "").strip()[:19]))

            added = 0
            for raw in remote_sessions:
                if not isinstance(raw, dict):
                    continue
                title = str(raw.get("title") or "").strip()
                summary = str(raw.get("summary") or "").strip()
                raw_msgs = raw.get("messages")
                if not title and not summary and not raw_msgs:
                    continue
                archived_at = str(raw.get("archived_at") or datetime.now(timezone.utc).isoformat()).strip()
                sid = str(raw.get("session_id") or "").strip() or uuid.uuid4().hex[:12]
                dedup_key = (title.lower(), archived_at[:19])
                if sid in by_id or (title and dedup_key in seen_keys):
                    continue
                cleaned_msgs = self._clean_message_list(raw_msgs if isinstance(raw_msgs, list) else [], self.max_messages)
                if not title or not summary:
                    gen_title, gen_summary = self._build_session_summary(cleaned_msgs)
                    title = title or gen_title
                    summary = summary or gen_summary
                entry = {
                    "session_id": sid,
                    "archived_at": archived_at,
                    "title": title,
                    "turn_count": int(raw.get("turn_count") or sum(1 for m in cleaned_msgs if m["role"] == "user") or len(cleaned_msgs) or 1),
                    "summary": summary,
                    "messages": [
                        {"role": m["role"], "text": m["text"], "timestamp": m.get("timestamp", "")}
                        for m in cleaned_msgs
                    ],
                }
                by_id[sid] = entry
                seen_keys.add(dedup_key)
                local_sessions.append(entry)
                added += 1

            if added > 0:
                local_sessions.sort(key=lambda s: str(s.get("archived_at") or ""))
                self._write_archive_locked(local_sessions)
            return added

    def build_memory_context(self, query: str = "", *, max_sessions: int = 4) -> str:
        """Build a concise recall block of saved past conversations for Gemini / OpenJarvis."""
        archived = self.list_archived_conversations(limit=25)
        if not archived:
            return ""

        selected: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Match topic-relevant earlier conversations using keyword overlap
        q_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", (query or "").lower()) if tok not in {"the", "and", "for", "that", "this", "with", "about", "what", "you", "sirva"}}
        if q_tokens:
            scored: list[tuple[int, dict[str, Any]]] = []
            for sess in archived:
                hay = f"{sess.get('title', '')} {sess.get('summary', '')}".lower()
                hits = sum(1 for tok in q_tokens if tok in hay)
                if hits > 0:
                    scored.append((hits, sess))
            scored.sort(key=lambda x: x[0], reverse=True)
            for _hits, sess in scored[:2]:
                sid = str(sess.get("session_id", ""))
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    selected.append(sess)

        # 2. Always include the most recent saved conversations for seamless recall across closes
        for sess in archived:
            if len(selected) >= max_sessions:
                break
            sid = str(sess.get("session_id", ""))
            if sid not in seen_ids:
                seen_ids.add(sid)
                selected.append(sess)

        lines: list[str] = []
        for sess in selected[:max_sessions]:
            stamp = str(sess.get("archived_at", ""))[:16].replace("T", " ")
            summary = str(sess.get("summary") or sess.get("title") or "").strip()
            if summary:
                lines.append(f"- [{stamp}] {summary[:380]}")

        if not lines:
            return ""
        return "[Saved Past Conversations in Memory — recall naturally if relevant]\n" + "\n".join(lines)

    def clear(self) -> None:
        """Archive any current conversation to memory and start a brand-new empty session."""
        self.archive_current_and_reset()

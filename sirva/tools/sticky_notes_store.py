"""Persistent storage & observer model for Sirva's floating Desktop Sticky Notes."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from sirva.config import STICKY_NOTES_FILE


VALID_NOTE_COLORS: tuple[str, ...] = ("yellow", "mint", "sky", "lavender", "peach", "rose")


@dataclass
class StickyNoteData:
    """Data model for a single floating desktop sticky note."""

    id: str
    title: str
    content: str
    due_label: str = ""
    color: str = "yellow"
    x: int | None = None
    y: int | None = None
    width: int = 290
    height: int = 260
    pinned: bool = True
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StickyNoteData":
        valid = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid}
        if filtered.get("color") not in VALID_NOTE_COLORS:
            filtered["color"] = "yellow"
        return cls(**filtered)


class StickyNoteStore:
    """Manages persistent desktop sticky notes and notifies UI observers on change."""

    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = storage_path or STICKY_NOTES_FILE
        self._notes: dict[str, StickyNoteData] = {}
        self._listeners: list[Callable[[str, StickyNoteData], None]] = []
        self.load()

    def subscribe(self, callback: Callable[[str, StickyNoteData], None]) -> None:
        """Register ``callback(event, note)`` where event is created|updated|deleted."""
        if callback not in self._listeners:
            self._listeners.append(callback)

    def _emit(self, event: str, note: StickyNoteData) -> None:
        for cb in list(self._listeners):
            try:
                cb(event, note)
            except Exception:
                pass

    def load(self) -> None:
        self._notes.clear()
        if not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("id"):
                        note = StickyNoteData.from_dict(item)
                        self._notes[note.id] = note
        except (OSError, json.JSONDecodeError):
            pass

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [n.to_dict() for n in self._notes.values()]
        self.storage_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_notes(self) -> list[StickyNoteData]:
        return list(self._notes.values())

    def get(self, note_id: str) -> StickyNoteData | None:
        return self._notes.get(note_id)

    def find_by_title_or_id(self, identifier: str) -> StickyNoteData | None:
        needle = identifier.strip().lower()
        if not needle:
            return None
        if identifier in self._notes:
            return self._notes[identifier]
        for note in self._notes.values():
            if note.id.lower().startswith(needle) or needle in note.title.lower():
                return note
        return None

    def create(
        self,
        title: str,
        content: str,
        due_label: str = "",
        color: str = "yellow",
    ) -> StickyNoteData:
        chosen_color = color.strip().lower() if color else "yellow"
        if chosen_color not in VALID_NOTE_COLORS:
            chosen_color = "yellow"
        note = StickyNoteData(
            id=uuid.uuid4().hex[:8],
            title=title.strip() or "Sticky Note",
            content=content.strip(),
            due_label=due_label.strip(),
            color=chosen_color,
        )
        self._notes[note.id] = note
        self.save()
        self._emit("created", note)
        return note

    def update(
        self,
        note_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        due_label: str | None = None,
        color: str | None = None,
        x: int | None = None,
        y: int | None = None,
        width: int | None = None,
        height: int | None = None,
        pinned: bool | None = None,
        emit: bool = True,
    ) -> StickyNoteData | None:
        note = self._notes.get(note_id)
        if note is None:
            return None
        if title is not None:
            note.title = title.strip() or note.title
        if content is not None:
            note.content = content
        if due_label is not None:
            note.due_label = due_label.strip()
        if color is not None and color.strip().lower() in VALID_NOTE_COLORS:
            note.color = color.strip().lower()
        if x is not None:
            note.x = x
        if y is not None:
            note.y = y
        if width is not None:
            note.width = max(200, width)
        if height is not None:
            note.height = max(160, height)
        if pinned is not None:
            note.pinned = pinned
        note.updated_at = datetime.now().isoformat(timespec="seconds")
        self.save()
        if emit:
            self._emit("updated", note)
        return note

    def append_content(self, identifier: str, extra_text: str) -> StickyNoteData | None:
        note = self.find_by_title_or_id(identifier)
        if note is None:
            return None
        combined = f"{note.content.rstrip()}\n{extra_text.strip()}" if note.content.strip() else extra_text.strip()
        return self.update(note.id, content=combined)

    def delete(self, identifier: str) -> StickyNoteData | None:
        note = self.find_by_title_or_id(identifier)
        if note is None:
            return None
        removed = self._notes.pop(note.id)
        self.save()
        self._emit("deleted", removed)
        return removed

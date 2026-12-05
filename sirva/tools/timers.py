"""Non-blocking spoken countdown timers for Sirva (e.g. 'set a 20 minute study timer')."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ActiveTimer:
    id: str
    label: str
    duration_seconds: int
    ends_at: float
    timer: threading.Timer


class TimerManager:
    """Manages active countdown timers and notifies the controller when one finishes."""

    def __init__(self, on_timer_finished: Callable[[str], None] | None = None) -> None:
        self._on_finished = on_timer_finished
        self._lock = threading.Lock()
        self._timers: dict[str, ActiveTimer] = {}

    def set_callback(self, callback: Callable[[str], None]) -> None:
        self._on_finished = callback

    def create_timer(self, seconds: int, label: str = "Timer") -> dict[str, Any]:
        dur = max(1, int(seconds))
        tid = uuid.uuid4().hex[:6]
        clean_label = label.strip() or "Timer"

        def _fire() -> None:
            with self._lock:
                self._timers.pop(tid, None)
            if self._on_finished is not None:
                try:
                    self._on_finished(clean_label)
                except Exception:
                    pass

        t = threading.Timer(float(dur), _fire)
        t.daemon = True
        with self._lock:
            self._timers[tid] = ActiveTimer(
                id=tid,
                label=clean_label,
                duration_seconds=dur,
                ends_at=time.time() + dur,
                timer=t,
            )
        t.start()

        mins, secs = divmod(dur, 60)
        human = f"{mins}m {secs}s" if mins and secs else (f"{mins} min" if mins else f"{secs} sec")
        return {
            "ok": True,
            "id": tid,
            "label": clean_label,
            "seconds": dur,
            "badge": f"Timer: {human}",
            "message": f"Started a {human} timer for '{clean_label}'.",
        }

    def list_timers(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            items = [
                {
                    "id": at.id,
                    "label": at.label,
                    "remaining_seconds": max(0, int(round(at.ends_at - now))),
                }
                for at in self._timers.values()
            ]
        return {"ok": True, "count": len(items), "timers": items}

    def cancel_matching(self, *, timer_id: str = "", label: str = "") -> dict[str, Any]:
        """Cancel a specific timer by ID or case-insensitive label without clearing unrelated timers."""
        tid = timer_id.strip()
        lbl = label.strip().lower()
        cancelled_labels: list[str] = []
        with self._lock:
            to_remove = [
                key
                for key, at in self._timers.items()
                if (tid and key == tid) or (lbl and at.label.strip().lower() == lbl)
            ]
            for key in to_remove:
                at = self._timers.pop(key)
                at.timer.cancel()
                cancelled_labels.append(at.label)
        return {
            "ok": True,
            "cancelled": len(cancelled_labels),
            "labels": cancelled_labels,
            "badge": "Timer Stopped" if cancelled_labels else "",
            "message": (
                f"Cancelled timer: {', '.join(cancelled_labels)}."
                if cancelled_labels
                else "No matching active timer was running."
            ),
        }

    def cancel_all(self) -> dict[str, Any]:
        with self._lock:
            count = len(self._timers)
            for at in self._timers.values():
                at.timer.cancel()
            self._timers.clear()
        return {
            "ok": True,
            "cancelled": count,
            "badge": "Timers Cleared",
            "message": f"Cancelled {count} active timer(s).",
        }

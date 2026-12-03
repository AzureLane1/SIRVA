"""Google Drive & Cloud Folder two-way sync for Tuffy's memory, trained presets, ML samples, and sticky notes.

Works with ZERO OAuth/API setup when Google Drive for Desktop is installed (auto-detects
`G:\\My Drive`, `~/Google Drive`, etc.) OR with any user-selected synced folder (Google Drive,
OneDrive, Dropbox, or external drive). Keeps local `~/.tuffy/` instant for 100% offline use
while automatically merging data across multiple laptops whenever the Drive folder is available.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from tuffy.memory.learning import AdaptiveMemory
from tuffy.tools.sticky_notes_store import StickyNoteStore

logger = logging.getLogger(__name__)

SYNC_SUBFOLDER = "TuffyData"
SYNC_JSON_NAME = "tuffy_cloud_sync.json"


def detect_google_drive_root() -> Path | None:
    """Auto-detect an installed Google Drive for Desktop folder on Windows, macOS, or Linux."""
    home = Path.home()
    candidates: list[Path] = []

    if platform.system() == "Windows":
        # Google Drive for Desktop typically mounts My Drive on G:, H:, F:, or E:
        for letter in ("G", "H", "F", "E", "I", "D"):
            candidates.append(Path(f"{letter}:\\My Drive"))
            candidates.append(Path(f"{letter}:\\Google Drive"))
        # Also check user-profile Google Drive mount locations
        candidates.append(home / "Google Drive" / "My Drive")
        candidates.append(home / "Google Drive")
        candidates.append(home / "My Drive")
    else:
        candidates.append(home / "Google Drive" / "My Drive")
        candidates.append(home / "Google Drive")
        candidates.append(home / "My Drive")

    for cand in candidates:
        try:
            if cand.exists() and cand.is_dir():
                return cand
        except OSError:
            continue
    return None


def resolve_sync_directory(configured_dir: str = "") -> Path | None:
    """Resolve the target TuffyData cloud sync directory (explicit folder or auto-detected Google Drive)."""
    raw = (configured_dir or "").strip()
    if raw:
        p = Path(os.path.expandvars(os.path.expanduser(raw)))
        if p.name.lower() == SYNC_SUBFOLDER.lower():
            return p
        return p / SYNC_SUBFOLDER

    gdrive = detect_google_drive_root()
    if gdrive is not None:
        return gdrive / SYNC_SUBFOLDER
    return None


class CloudSyncManager:
    """Debounced, non-blocking two-way sync engine for Google Drive / Cloud folders."""

    def __init__(
        self,
        memory: AdaptiveMemory,
        sticky_store: StickyNoteStore,
        *,
        enabled: bool = True,
        sync_dir: str = "",
    ) -> None:
        self.memory = memory
        self.sticky_store = sticky_store
        self.enabled = enabled
        self.configured_dir = sync_dir
        self._lock = threading.Lock()
        self._last_sync_ts: float = 0.0
        self._debounce_timer: threading.Timer | None = None

    def configure(self, enabled: bool, sync_dir: str) -> None:
        self.enabled = enabled
        self.configured_dir = sync_dir

    def target_dir(self) -> Path | None:
        return resolve_sync_directory(self.configured_dir)

    def sync_now(self) -> dict[str, Any]:
        """Perform a safe two-way merge between local Tuffy data and Google Drive / Cloud folder."""
        dest_dir = self.target_dir()
        if dest_dir is None:
            return {
                "ok": False,
                "connected": False,
                "error": (
                    "Google Drive folder wasn't auto-detected yet. Install Google Drive for Desktop "
                    "(mounts G:\\My Drive) OR pick any synced Google Drive / OneDrive folder in ⚙ Settings!"
                ),
            }

        with self._lock:
            try:
                dest_dir.mkdir(parents=True, exist_ok=True)
                sync_file = dest_dir / SYNC_JSON_NAME

                # 1. Pull & merge any remote data from another laptop first
                pulled_counts = {"preferences": 0, "routines": 0, "training_samples": 0, "sticky_notes": 0}
                if sync_file.exists():
                    try:
                        remote = json.loads(sync_file.read_text(encoding="utf-8"))
                        if isinstance(remote, dict):
                            pulled_mem = self.memory.import_sync_payload(remote.get("memory") or {})
                            pulled_counts["preferences"] = pulled_mem.get("preferences", 0)
                            pulled_counts["routines"] = pulled_mem.get("routines", 0)
                            pulled_counts["training_samples"] = pulled_mem.get("training_samples", 0)
                            pulled_counts["sticky_notes"] = self._merge_remote_stickies(remote.get("sticky_notes") or [])
                    except Exception as exc:
                        logger.debug("Could not merge existing cloud sync file: %s", exc)

                # 2. Export combined state back to Google Drive atomically
                mem_payload = self.memory.export_sync_payload()
                notes_payload = [n.to_dict() for n in self.sticky_store.list_notes()]
                now_iso = datetime.now().isoformat(timespec="seconds")
                bundle = {
                    "version": 1,
                    "updated_at": now_iso,
                    "memory": mem_payload,
                    "sticky_notes": notes_payload,
                }

                tmp_json = dest_dir / f"{SYNC_JSON_NAME}.tmp"
                tmp_json.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_json, sync_file)

                # Also keep a clean SQLite backup snapshot in Drive
                if self.memory.db_path.exists():
                    try:
                        shutil.copy2(str(self.memory.db_path), str(dest_dir / "memory_backup.db"))
                    except OSError:
                        pass

                self._last_sync_ts = time.monotonic()
                n_prefs = len(mem_payload.get("preferences") or [])
                n_rout = len(mem_payload.get("routines") or [])
                n_train = len(mem_payload.get("training_samples") or [])
                n_notes = len(notes_payload)

                card = {
                    "kind": "metric",
                    "category": "☁️ Google Drive / Cloud Sync",
                    "expression": str(dest_dir),
                    "value": "Synced ✓",
                    "detail": (
                        f"{n_rout} routines · {n_train} trained ML samples · "
                        f"{n_prefs} preferences · {n_notes} sticky notes"
                    ),
                }
                return {
                    "ok": True,
                    "connected": True,
                    "sync_dir": str(dest_dir),
                    "pulled": pulled_counts,
                    "counts": {
                        "preferences": n_prefs,
                        "routines": n_rout,
                        "training_samples": n_train,
                        "sticky_notes": n_notes,
                    },
                    "rich_card": card,
                    "badge": "☁️ Drive Synced",
                    "message": (
                        f"Synced all Tuffy data with {dest_dir} "
                        f"({n_rout} routines, {n_train} trained samples, {n_prefs} preferences, {n_notes} sticky notes)."
                    ),
                }
            except Exception as exc:
                logger.warning("Cloud sync failed: %s", exc)
                return {"ok": False, "error": f"Could not sync with {dest_dir}: {exc}"}

    def _merge_remote_stickies(self, remote_notes: list[dict[str, Any]]) -> int:
        """Add any sticky notes from Google Drive that don't yet exist locally."""
        if not remote_notes:
            return 0
        existing_ids = {n.id for n in self.sticky_store.list_notes()}
        existing_titles = {(n.title.strip().lower(), n.content.strip()) for n in self.sticky_store.list_notes()}
        added = 0
        for rn in remote_notes:
            if not isinstance(rn, dict):
                continue
            rid = str(rn.get("id") or "")
            title = str(rn.get("title") or "").strip()
            content = str(rn.get("content") or "").strip()
            if not title and not content:
                continue
            if rid in existing_ids or (title.lower(), content) in existing_titles:
                continue
            self.sticky_store.create(
                title=title or "Sticky Note",
                content=content,
                due_label=str(rn.get("due_label") or ""),
                color=str(rn.get("color") or "yellow"),
            )
            added += 1
        return added

    def schedule_background_sync(self, delay_sec: float = 3.0) -> None:
        """Trigger a debounced non-blocking background sync (zero impact on response latency!)."""
        if not self.enabled or self.target_dir() is None:
            return
        if self._debounce_timer is not None:
            self._debounce_timer.cancel()

        def _run() -> None:
            try:
                self.sync_now()
            except Exception:
                pass

        t = threading.Timer(max(0.2, float(delay_sec)), _run)
        t.daemon = True
        self._debounce_timer = t
        t.start()

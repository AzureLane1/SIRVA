"""Two-way Cloud Sync for Sirva's memory, trained presets, ML samples, sticky notes, and saved conversations.

Supports BOTH:
1. **Vercel Cloud KV Sync (`<backend_url>/api/sync`)** — instant cross-device sync between Windows
   `SIRVA.exe` and Android `SIRVA-Android.apk` once Upstash Redis / Vercel KV is connected in Vercel
   (gracefully skips when `/api/sync` returns 404/405/501).
2. **Google Drive / Cloud Folder Sync (`SirvaData/sirva_cloud_sync.json`)** — zero-OAuth folder sync
   via Google Drive for Desktop (`G:\\My Drive`), OneDrive, Dropbox, or any chosen folder.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from sirva.memory.learning import AdaptiveMemory
from sirva.tools.sticky_notes_store import StickyNoteStore

logger = logging.getLogger(__name__)

SYNC_SUBFOLDER = "SirvaData"
SYNC_JSON_NAME = "sirva_cloud_sync.json"
DEFAULT_SYNC_CLIENT_KEY = "tuffy-cloud-client"
_REMOTE_UNAVAILABLE_BACKOFF_SEC = 300.0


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
    """Resolve the target SirvaData cloud sync directory (explicit folder or auto-detected Google Drive)."""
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
    """Debounced, non-blocking two-way sync engine for Vercel Cloud KV (/api/sync) + Google Drive folders."""

    def __init__(
        self,
        memory: AdaptiveMemory,
        sticky_store: StickyNoteStore,
        *,
        enabled: bool = True,
        sync_dir: str = "",
        conversation_store: Any | None = None,
        backend_url: str = "",
        sync_user_id: str = "default",
        sync_secret: str = "",
        client_key: str = DEFAULT_SYNC_CLIENT_KEY,
    ) -> None:
        self.memory = memory
        self.sticky_store = sticky_store
        self.conversation_store = conversation_store
        self.enabled = enabled
        self.configured_dir = sync_dir
        self.backend_url = (backend_url or "").strip().rstrip("/")
        self.sync_user_id = (sync_user_id or "default").strip() or "default"
        self.sync_secret = (sync_secret or "").strip()
        self.client_key = (client_key or DEFAULT_SYNC_CLIENT_KEY).strip()
        self._lock = threading.Lock()
        self._last_sync_ts: float = 0.0
        self._remote_unavailable_until: float = 0.0
        self._debounce_timer: threading.Timer | None = None

    def configure(
        self,
        enabled: bool,
        sync_dir: str,
        *,
        backend_url: str | None = None,
        sync_user_id: str | None = None,
        sync_secret: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.configured_dir = sync_dir
        if backend_url is not None:
            new_url = (backend_url or "").strip().rstrip("/")
            if new_url != self.backend_url:
                self._remote_unavailable_until = 0.0
            self.backend_url = new_url
        if sync_user_id is not None:
            self.sync_user_id = (sync_user_id or "default").strip() or "default"
        if sync_secret is not None:
            self.sync_secret = (sync_secret or "").strip()
            self._remote_unavailable_until = 0.0

    def target_dir(self) -> Path | None:
        return resolve_sync_directory(self.configured_dir)

    def has_remote_sync(self) -> bool:
        return bool(self.backend_url and self.backend_url.startswith(("http://", "https://")))

    def can_sync(self) -> bool:
        return self.target_dir() is not None or self.has_remote_sync()

    def _remote_sync_url(self) -> str:
        qs = urllib.parse.urlencode({"user": self.sync_user_id or "default"})
        return f"{self.backend_url}/api/sync?{qs}"

    def _remote_headers(self, *, include_content_type: bool = False) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "SIRVA-Windows/2.0",
        }
        if include_content_type:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self.client_key:
            headers["x-sirva-client-key"] = self.client_key
        if self.sync_secret:
            headers["x-sirva-sync-key"] = self.sync_secret
            headers["Authorization"] = f"Bearer {self.sync_secret}"
        return headers

    def _build_bundle(self) -> dict[str, Any]:
        mem_payload = self.memory.export_sync_payload()
        notes_payload = [n.to_dict() for n in self.sticky_store.list_notes()]
        archived_payload: list[dict[str, Any]] = []
        if self.conversation_store is not None and hasattr(self.conversation_store, "export_archived_conversations"):
            try:
                archived_payload = self.conversation_store.export_archived_conversations()
            except Exception as exc:
                logger.debug("Could not export archived conversations for sync: %s", exc)
        return {
            "version": 2,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "memory": mem_payload,
            "sticky_notes": notes_payload,
            "archived_conversations": archived_payload,
        }

    def _merge_remote_bundle(self, remote: dict[str, Any], pulled_counts: dict[str, int]) -> None:
        if not isinstance(remote, dict):
            return
        pulled_mem = self.memory.import_sync_payload(remote.get("memory") or {})
        pulled_counts["preferences"] += pulled_mem.get("preferences", 0)
        pulled_counts["routines"] += pulled_mem.get("routines", 0)
        pulled_counts["training_samples"] += pulled_mem.get("training_samples", 0)
        pulled_counts["sticky_notes"] += self._merge_remote_stickies(remote.get("sticky_notes") or [])
        if (
            self.conversation_store is not None
            and hasattr(self.conversation_store, "import_archived_conversations")
            and isinstance(remote.get("archived_conversations"), list)
        ):
            try:
                pulled_counts["saved_chats"] += self.conversation_store.import_archived_conversations(
                    remote["archived_conversations"]
                )
            except Exception as exc:
                logger.debug("Could not merge remote archived conversations: %s", exc)

    def _sync_remote_http(self, pulled_counts: dict[str, int], *, background: bool = False) -> dict[str, Any]:
        """Two-way HTTP sync against `<backend_url>/api/sync` (Vercel Fluid Compute + Upstash Redis)."""
        if not self.has_remote_sync():
            return {"ok": False, "configured": False, "skipped": True}
        if background and time.monotonic() < self._remote_unavailable_until:
            return {"ok": False, "configured": False, "skipped": True}

        sync_url = self._remote_sync_url()
        # 1. GET existing cloud snapshot first (lossless pull & merge)
        try:
            get_req = urllib.request.Request(sync_url, headers=self._remote_headers(), method="GET")
            with urllib.request.urlopen(get_req, timeout=6.0) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            if isinstance(data, dict) and isinstance(data.get("snapshot"), dict):
                self._merge_remote_bundle(data["snapshot"], pulled_counts)
        except urllib.error.HTTPError as http_err:
            if http_err.code in (404, 405, 501):
                self._remote_unavailable_until = time.monotonic() + _REMOTE_UNAVAILABLE_BACKOFF_SEC
                return {
                    "ok": False,
                    "configured": False,
                    "status": http_err.code,
                    "error": (
                        "Vercel Cloud KV sync isn't connected yet. In Vercel, open your project → "
                        "Storage → Create Database → Upstash Redis and redeploy."
                    ),
                }
            return {"ok": False, "configured": True, "status": http_err.code, "error": f"HTTP {http_err.code} reading /api/sync"}
        except Exception as exc:
            return {"ok": False, "configured": True, "error": f"Could not reach {sync_url}: {exc}"}

        # 2. POST combined snapshot back to Vercel KV
        try:
            bundle = self._build_bundle()
            payload_bytes = json.dumps(bundle, ensure_ascii=False).encode("utf-8")
            post_req = urllib.request.Request(
                sync_url,
                data=payload_bytes,
                headers=self._remote_headers(include_content_type=True),
                method="POST",
            )
            with urllib.request.urlopen(post_req, timeout=8.0) as resp:
                resp.read()
            self._remote_unavailable_until = 0.0
            return {"ok": True, "configured": True, "endpoint": sync_url, "bundle": bundle}
        except urllib.error.HTTPError as http_err:
            if http_err.code in (404, 405, 501):
                self._remote_unavailable_until = time.monotonic() + _REMOTE_UNAVAILABLE_BACKOFF_SEC
                return {"ok": False, "configured": False, "status": http_err.code, "error": "Cloud KV sync not enabled on server."}
            return {"ok": False, "configured": True, "status": http_err.code, "error": f"HTTP {http_err.code} writing /api/sync"}
        except Exception as exc:
            return {"ok": False, "configured": True, "error": f"Could not push to {sync_url}: {exc}"}

    def sync_now(self, *, background: bool = False) -> dict[str, Any]:
        """Perform a safe two-way merge across Google Drive / Cloud folder AND Vercel /api/sync (when configured)."""
        dest_dir = self.target_dir()
        has_remote = self.has_remote_sync()
        if dest_dir is None and not has_remote:
            return {
                "ok": False,
                "connected": False,
                "error": (
                    "Neither a Google Drive folder nor a Vercel Cloud Sync backend is configured yet. "
                    "Set your Vercel URL in ⚙ Settings (with Upstash Redis connected) OR pick a synced Drive folder!"
                ),
            }

        with self._lock:
            pulled_counts = {
                "preferences": 0,
                "routines": 0,
                "training_samples": 0,
                "sticky_notes": 0,
                "saved_chats": 0,
            }
            drive_ok = False
            drive_err = ""
            remote_res: dict[str, Any] = {"ok": False, "configured": False}
            latest_bundle: dict[str, Any] | None = None

            # 1. Pull from Google Drive folder first (if present)
            if dest_dir is not None:
                try:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    sync_file = dest_dir / SYNC_JSON_NAME
                    if sync_file.exists():
                        try:
                            remote_drive = json.loads(sync_file.read_text(encoding="utf-8"))
                            self._merge_remote_bundle(remote_drive, pulled_counts)
                        except Exception as exc:
                            logger.debug("Could not merge existing cloud sync file: %s", exc)
                except Exception as exc:
                    drive_err = str(exc)

            # 2. Two-way merge with Vercel /api/sync (if backend_url is configured)
            if has_remote:
                remote_res = self._sync_remote_http(pulled_counts, background=background)
                if remote_res.get("ok") and isinstance(remote_res.get("bundle"), dict):
                    latest_bundle = remote_res["bundle"]

            # 3. Write combined merged bundle back to Google Drive folder atomically
            if dest_dir is not None and not drive_err:
                try:
                    bundle = latest_bundle or self._build_bundle()
                    latest_bundle = bundle
                    sync_file = dest_dir / SYNC_JSON_NAME
                    tmp_json = dest_dir / f"{SYNC_JSON_NAME}.tmp"
                    tmp_json.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp_json, sync_file)

                    # Also keep a clean SQLite backup snapshot in Drive
                    if self.memory.db_path.exists():
                        try:
                            shutil.copy2(str(self.memory.db_path), str(dest_dir / "memory_backup.db"))
                        except OSError:
                            pass
                    drive_ok = True
                except Exception as exc:
                    drive_err = str(exc)
                    logger.warning("Drive cloud sync failed: %s", exc)

            remote_ok = bool(remote_res.get("ok"))
            if not drive_ok and not remote_ok:
                if drive_err:
                    return {"ok": False, "connected": False, "error": f"Could not sync with {dest_dir}: {drive_err}"}
                return {
                    "ok": False,
                    "connected": False,
                    "error": str(
                        remote_res.get("error")
                        or (
                            "Google Drive folder wasn't auto-detected and Vercel Upstash Redis isn't connected yet. "
                            "Connect Upstash Redis in Vercel (Storage → Create Database) OR pick a synced Drive folder in ⚙ Settings!"
                        )
                    ),
                }

            self._last_sync_ts = time.monotonic()
            final_bundle = latest_bundle or self._build_bundle()
            mem_payload = final_bundle.get("memory") or {}
            notes_payload = final_bundle.get("sticky_notes") or []
            archived_payload = final_bundle.get("archived_conversations") or []

            n_prefs = len(mem_payload.get("preferences") or [])
            n_rout = len(mem_payload.get("routines") or [])
            n_train = len(mem_payload.get("training_samples") or [])
            n_notes = len(notes_payload)
            n_chats = len(archived_payload)

            if drive_ok and remote_ok:
                target_label = f"Vercel Cloud + {dest_dir}"
                badge = "☁️ Vercel + Drive Synced"
                category = "☁️ Vercel Cloud + Google Drive Sync"
            elif remote_ok:
                target_label = f"{self.backend_url}/api/sync"
                badge = "☁️ Vercel Cloud Synced"
                category = "☁️ Vercel Cloud Sync"
            else:
                target_label = str(dest_dir)
                badge = "☁️ Drive Synced"
                category = "☁️ Google Drive / Cloud Sync"

            card = {
                "kind": "metric",
                "category": category,
                "expression": target_label,
                "value": "Synced ✓",
                "detail": (
                    f"{n_rout} routines · {n_train} ML samples · "
                    f"{n_prefs} preferences · {n_notes} notes · {n_chats} saved chats"
                ),
            }
            return {
                "ok": True,
                "connected": True,
                "sync_dir": str(dest_dir) if drive_ok else "",
                "remote_synced": remote_ok,
                "drive_synced": drive_ok,
                "pulled": pulled_counts,
                "counts": {
                    "preferences": n_prefs,
                    "routines": n_rout,
                    "training_samples": n_train,
                    "sticky_notes": n_notes,
                    "saved_chats": n_chats,
                },
                "rich_card": card,
                "badge": badge,
                "message": (
                    f"Synced all Sirva data with {target_label} "
                    f"({n_rout} routines, {n_train} trained samples, {n_prefs} preferences, "
                    f"{n_notes} sticky notes, {n_chats} saved chats)."
                ),
            }

    def _merge_remote_stickies(self, remote_notes: list[dict[str, Any]]) -> int:
        """Add any sticky notes from Google Drive / Vercel Cloud that don't yet exist locally."""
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
        if not self.enabled or not self.can_sync():
            return
        if self._debounce_timer is not None:
            self._debounce_timer.cancel()

        def _run() -> None:
            try:
                self.sync_now(background=True)
            except Exception:
                pass

        t = threading.Timer(max(0.2, float(delay_sec)), _run)
        t.daemon = True
        self._debounce_timer = t
        t.start()

"""Persistent SQLite history and online TF-IDF adaptive machine learning engine.

Every time the user gives Sirva a command, ``AdaptiveMemory``:
1. Persists the full interaction (command, active window, tools used, outcome) in SQLite.
2. Automatically learns habits from tool outcomes (e.g., preferred brightness by time of day,
   favorite apps, frequently accessed file paths).
3. Uses online TF-IDF + cosine similarity to retrieve relevant past episodes and learned
   multi-step routines so Sirva continually adapts to how the user works.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sirva.config import APP_DATA_DIR


MEMORY_DB_FILE = APP_DATA_DIR / "memory.db"

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "for",
        "from", "hey", "hi", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "please", "put", "sirva", "taffy", "toffee", "the", "this", "that",
        "to", "up", "you", "your", "what", "when", "with", "would",
    }
)


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if len(w) > 1 and w not in _STOP_WORDS]


def _time_bucket(now: datetime | None = None) -> str:
    hour = (now or datetime.now()).hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


@dataclass
class InteractionRecord:
    id: int
    timestamp: str
    user_text: str
    active_window: str
    assistant_text: str
    tools_used: list[dict[str, Any]]
    badges: list[str]
    success: bool


class AdaptiveMemory:
    """Thread-safe persistent memory & online habit/TF-IDF learner backed by SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or MEMORY_DB_FILE
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._clf_cache: Any = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    active_window TEXT DEFAULT '',
                    assistant_text TEXT NOT NULL,
                    tools_used_json TEXT DEFAULT '[]',
                    badges_json TEXT DEFAULT '[]',
                    success INTEGER DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    pref_key TEXT PRIMARY KEY,
                    pref_value TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS routines (
                    trigger_phrase TEXT PRIMARY KEY,
                    steps_description TEXT NOT NULL,
                    use_count INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS habit_signals (
                    signal_type TEXT NOT NULL,
                    context_key TEXT NOT NULL,
                    value_num REAL DEFAULT 0.0,
                    value_text TEXT DEFAULT '',
                    sample_count INTEGER DEFAULT 1,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (signal_type, context_key)
                );

                CREATE TABLE IF NOT EXISTS training_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    phrase TEXT NOT NULL,
                    intent_label TEXT NOT NULL,
                    weight REAL DEFAULT 1.35,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_interactions_success_id ON interactions(success, id DESC);
                CREATE INDEX IF NOT EXISTS idx_training_id ON training_samples(id DESC);
                """
            )
            # Self-heal any legacy misclassified deactivation samples (e.g. "off study mode" -> "preset:study mode")
            from sirva.memory.presets import is_mode_deactivation_phrase

            bad_ids = [
                int(r["id"])
                for r in conn.execute(
                    "SELECT id, phrase FROM training_samples WHERE intent_label LIKE 'preset:%'"
                ).fetchall()
                if is_mode_deactivation_phrase(str(r["phrase"] or ""))
            ]
            if bad_ids:
                conn.executemany("DELETE FROM training_samples WHERE id = ?", [(bid,) for bid in bad_ids])
            conn.commit()

    # --- Recording & Automatic Online Learning ---
    def record_interaction(
        self,
        user_text: str,
        assistant_text: str,
        *,
        active_window: str = "",
        tools_used: list[dict[str, Any]] | None = None,
        badges: list[str] | None = None,
        success: bool = True,
    ) -> int:
        """Persist a completed command turn and update online habit models."""
        now = datetime.now()
        stamp = now.isoformat(timespec="seconds")
        tool_list = tools_used or []
        badge_list = badges or []

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO interactions
                    (timestamp, user_text, active_window, assistant_text, tools_used_json, badges_json, success)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stamp,
                    user_text.strip(),
                    active_window.strip(),
                    assistant_text.strip(),
                    json.dumps(tool_list, ensure_ascii=False),
                    json.dumps(badge_list, ensure_ascii=False),
                    1 if success else 0,
                ),
            )
            row_id = int(cur.lastrowid or 0)
            if success and tool_list:
                self._learn_from_tools_locked(conn, user_text, tool_list, now)
                self._clf_cache = None
            # Keep interactions table cleanly bounded over years of continuous daily use
            if row_id % 25 == 0:
                conn.execute(
                    "DELETE FROM interactions WHERE id NOT IN (SELECT id FROM interactions ORDER BY id DESC LIMIT 2000)"
                )
            conn.commit()
            return row_id

    def _learn_from_tools_locked(
        self,
        conn: sqlite3.Connection,
        user_text: str,
        tools_used: list[dict[str, Any]],
        now: datetime,
    ) -> None:
        """Online habit updates (EMA brightness, app frequencies, file shortcuts, routine counts)."""
        stamp = now.isoformat(timespec="seconds")
        bucket = _time_bucket(now)

        for entry in tools_used:
            name = str(entry.get("name", ""))
            args = entry.get("args") or {}
            res = entry.get("result") or {}
            if not res.get("ok"):
                continue

            # 1. Learn preferred brightness per time-of-day via Exponential Moving Average
            if name in ("set_screen_brightness", "adjust_screen_brightness") and "brightness" in res:
                val = float(res["brightness"])
                row = conn.execute(
                    "SELECT value_num, sample_count FROM habit_signals WHERE signal_type = 'brightness_pref' AND context_key = ?",
                    (bucket,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO habit_signals (signal_type, context_key, value_num, value_text, sample_count, updated_at) VALUES (?, ?, ?, '', 1, ?)",
                        ("brightness_pref", bucket, val, stamp),
                    )
                else:
                    # EMA with alpha=0.35 so Sirva adapts rapidly to recent preference shifts
                    new_ema = float(row["value_num"]) * 0.65 + val * 0.35
                    conn.execute(
                        "UPDATE habit_signals SET value_num = ?, sample_count = sample_count + 1, updated_at = ? WHERE signal_type = 'brightness_pref' AND context_key = ?",
                        (round(new_ema, 1), stamp, bucket),
                    )

            # 1b. Learn preferred audio volume per time-of-day via Exponential Moving Average
            elif name == "set_system_volume" and "volume" in res:
                val = float(res["volume"])
                row = conn.execute(
                    "SELECT value_num FROM habit_signals WHERE signal_type = 'volume_pref' AND context_key = ?",
                    (bucket,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO habit_signals (signal_type, context_key, value_num, value_text, sample_count, updated_at) VALUES (?, ?, ?, '', 1, ?)",
                        ("volume_pref", bucket, val, stamp),
                    )
                else:
                    new_ema = float(row["value_num"]) * 0.65 + val * 0.35
                    conn.execute(
                        "UPDATE habit_signals SET value_num = ?, sample_count = sample_count + 1, updated_at = ? WHERE signal_type = 'volume_pref' AND context_key = ?",
                        (round(new_ema, 1), stamp, bucket),
                    )

            # 2. Learn most frequently used apps
            elif name == "open_application" and res.get("app"):
                app_name = str(res["app"])
                conn.execute(
                    """
                    INSERT INTO habit_signals (signal_type, context_key, value_num, value_text, sample_count, updated_at)
                    VALUES ('app_freq', ?, 1.0, ?, 1, ?)
                    ON CONFLICT(signal_type, context_key) DO UPDATE SET
                        sample_count = sample_count + 1,
                        value_num = value_num + 1.0,
                        updated_at = excluded.updated_at
                    """,
                    (app_name.lower(), app_name, stamp),
                )

            # 3. Learn file keyword -> path associations when user opens/reads files
            elif name in ("open_laptop_file", "read_laptop_file", "find_and_open_file") and res.get("path"):
                fpath = str(res["path"])
                fname = Path(fpath).name.lower()
                conn.execute(
                    """
                    INSERT INTO habit_signals (signal_type, context_key, value_num, value_text, sample_count, updated_at)
                    VALUES ('file_shortcut', ?, 1.0, ?, 1, ?)
                    ON CONFLICT(signal_type, context_key) DO UPDATE SET
                        value_text = excluded.value_text,
                        sample_count = sample_count + 1,
                        updated_at = excluded.updated_at
                    """,
                    (fname, fpath, stamp),
                )

        # 3b. Continuous Online Self-Training: feed successful user phrasings into training_samples
        #     so Sirva's local intent classifier keeps learning your exact vocabulary!
        from sirva.memory.presets import is_mode_deactivation_phrase

        trainable_tools = {
            "check_battery_health",
            "get_system_status",
            "get_network_info",
            "list_top_processes",
            "lock_screen",
            "sleep_computer",
            "show_desktop",
            "get_news",
            "get_weather",
            "tell_joke",
            "run_preset_mode",
            "stop_preset_mode",
        }
        clean_phrase = user_text.strip()
        if clean_phrase and len(clean_phrase) <= 120:
            for entry in tools_used:
                tname = str(entry.get("name", ""))
                tres = entry.get("result") or {}
                if not tres.get("ok"):
                    continue
                if tname == "run_preset_mode":
                    preset_key = str((entry.get("args") or {}).get("preset_name") or "").strip().lower()
                    if preset_key and not is_mode_deactivation_phrase(clean_phrase):
                        conn.execute(
                            "INSERT INTO training_samples (phrase, intent_label, weight, updated_at) VALUES (?, ?, 1.45, ?)",
                            (clean_phrase, f"preset:{preset_key}", stamp),
                        )
                elif tname == "stop_preset_mode":
                    preset_key = str(tres.get("preset") or (entry.get("args") or {}).get("preset_name") or "").strip().lower()
                    conn.execute(
                        "INSERT INTO training_samples (phrase, intent_label, weight, updated_at) VALUES (?, ?, 1.45, ?)",
                        (clean_phrase, f"preset_off:{preset_key}", stamp),
                    )
                elif tname in trainable_tools:
                    conn.execute(
                        "INSERT INTO training_samples (phrase, intent_label, weight, updated_at) VALUES (?, ?, 1.35, ?)",
                        (clean_phrase, tname, stamp),
                    )
            # Keep table bounded to the 400 most recent learned user samples
            conn.execute(
                "DELETE FROM training_samples WHERE id NOT IN (SELECT id FROM training_samples ORDER BY id DESC LIMIT 400)"
            )

        # 4. Increment routine hit counter if user invoked a learned routine trigger
        lower_text = user_text.lower()
        routines = conn.execute("SELECT trigger_phrase FROM routines").fetchall()
        for r in routines:
            trig = str(r["trigger_phrase"])
            if trig and trig in lower_text:
                conn.execute(
                    "UPDATE routines SET use_count = use_count + 1, updated_at = ? WHERE trigger_phrase = ?",
                    (stamp, trig),
                )

    # --- Explicit Preferences & Routines ---
    def save_preference(self, key: str, value: str, category: str = "general") -> dict[str, Any]:
        k = key.strip().lower()
        v = value.strip()
        if not k or not v:
            return {"ok": False, "error": "Preference key and value cannot be empty."}
        stamp = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO preferences (pref_key, pref_value, category, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(pref_key) DO UPDATE SET
                    pref_value = excluded.pref_value,
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (k, v, category.strip().lower() or "general", stamp),
            )
            conn.commit()
        return {
            "ok": True,
            "key": k,
            "value": v,
            "badge": f"Learned: {k}",
            "message": f"Got it — I'll remember that {k} is {v}.",
        }

    def save_routine(self, trigger_phrase: str, steps_description: str) -> dict[str, Any]:
        trig = trigger_phrase.strip().lower()
        steps = steps_description.strip()
        if not trig or not steps:
            return {"ok": False, "error": "Routine trigger phrase and steps are required."}
        stamp = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO routines (trigger_phrase, steps_description, use_count, updated_at)
                VALUES (?, ?, 0, ?)
                ON CONFLICT(trigger_phrase) DO UPDATE SET
                    steps_description = excluded.steps_description,
                    updated_at = excluded.updated_at
                """,
                (trig, steps, stamp),
            )
            conn.commit()
        return {
            "ok": True,
            "trigger": trig,
            "steps": steps,
            "badge": f"Learned Routine: {trig}",
            "message": f"Learned routine '{trig}': {steps}",
        }

    def delete_preference(self, key: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM preferences WHERE pref_key = ?", (key.strip().lower(),))
            conn.commit()
            return cur.rowcount > 0

    def delete_routine(self, trigger_phrase: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM routines WHERE trigger_phrase = ?", (trigger_phrase.strip().lower(),))
            conn.commit()
            return cur.rowcount > 0

    def clear_history(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM interactions")
            conn.commit()

    # --- Queries & Online TF-IDF Retrieval ---
    def get_recent_interactions(self, limit: int = 10) -> list[InteractionRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interactions ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        out: list[InteractionRecord] = []
        for r in reversed(rows):
            out.append(
                InteractionRecord(
                    id=int(r["id"]),
                    timestamp=str(r["timestamp"]),
                    user_text=str(r["user_text"]),
                    active_window=str(r["active_window"] or ""),
                    assistant_text=str(r["assistant_text"]),
                    tools_used=json.loads(r["tools_used_json"] or "[]"),
                    badges=json.loads(r["badges_json"] or "[]"),
                    success=bool(r["success"]),
                )
            )
        return out

    def list_preferences(self) -> list[dict[str, str]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT pref_key, pref_value, category, updated_at FROM preferences ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def list_routines(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT trigger_phrase, steps_description, use_count, updated_at FROM routines ORDER BY use_count DESC, updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_learned_habits_summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            bright_rows = conn.execute(
                "SELECT context_key, value_num, sample_count FROM habit_signals WHERE signal_type = 'brightness_pref'"
            ).fetchall()
            vol_rows = conn.execute(
                "SELECT context_key, value_num, sample_count FROM habit_signals WHERE signal_type = 'volume_pref'"
            ).fetchall()
            app_rows = conn.execute(
                "SELECT value_text, sample_count FROM habit_signals WHERE signal_type = 'app_freq' ORDER BY sample_count DESC LIMIT 8"
            ).fetchall()
            file_rows = conn.execute(
                "SELECT context_key, value_text, sample_count FROM habit_signals WHERE signal_type = 'file_shortcut' ORDER BY updated_at DESC LIMIT 10"
            ).fetchall()
            total_cmds = conn.execute("SELECT COUNT(*) AS cnt FROM interactions").fetchone()

        return {
            "total_interactions": int(total_cmds["cnt"]) if total_cmds else 0,
            "brightness_by_time": {r["context_key"]: round(float(r["value_num"])) for r in bright_rows},
            "volume_by_time": {r["context_key"]: round(float(r["value_num"])) for r in vol_rows},
            "frequent_apps": [f"{r['value_text']} ({r['sample_count']}x)" for r in app_rows],
            "recent_files": {r["context_key"]: r["value_text"] for r in file_rows},
        }

    def add_training_sample(self, phrase: str, intent_label: str, weight: float = 1.45) -> None:
        """Explicitly add a new user training example to Sirva's local online intent classifier."""
        p = phrase.strip()
        lbl = intent_label.strip()
        if not p or not lbl:
            return
        stamp = datetime.now().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO training_samples (phrase, intent_label, weight, updated_at) VALUES (?, ?, ?, ?)",
                (p, lbl, float(weight), stamp),
            )
            conn.commit()
        self._clf_cache = None

    def list_training_samples(self, limit: int = 400) -> list[tuple[str, str, float]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT phrase, intent_label, weight FROM training_samples ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [(str(r["phrase"]), str(r["intent_label"]), float(r["weight"])) for r in rows]

    def predict_intent(self, user_text: str, min_confidence: float = 0.45) -> tuple[str | None, float]:
        """Classify a natural phrase in <0.5ms using cached pre-trained + user-learned online ML model."""
        clf = self._clf_cache
        if clf is None:
            from sirva.memory.presets import OnlineIntentClassifier

            user_samples = self.list_training_samples(limit=400)
            clf = OnlineIntentClassifier(extra_samples=user_samples)
            self._clf_cache = clf
        return clf.predict(user_text, min_confidence=min_confidence)

    def get_training_stats(self) -> dict[str, int]:
        """Return counts of built-in pre-trained vs user-learned online training samples."""
        from sirva.memory.presets import DEFAULT_SMART_PRESETS, PRETRAINED_INTENT_EXAMPLES

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM training_samples").fetchone()
            user_cnt = int(row["cnt"]) if row else 0
        pre_cnt = len(PRETRAINED_INTENT_EXAMPLES)
        return {
            "pretrained_samples": pre_cnt,
            "user_trained_samples": user_cnt,
            "total_model_samples": pre_cnt + user_cnt,
            "builtin_presets": len(DEFAULT_SMART_PRESETS),
        }

    def export_sync_payload(self) -> dict[str, Any]:
        """Export preferences, learned routines, ML training samples, and habit signals for cloud sync."""
        with self._lock, self._connect() as conn:
            prefs = [dict(r) for r in conn.execute("SELECT pref_key, pref_value, category, updated_at FROM preferences").fetchall()]
            routines = [dict(r) for r in conn.execute("SELECT trigger_phrase, steps_description, use_count, updated_at FROM routines").fetchall()]
            samples = [dict(r) for r in conn.execute("SELECT phrase, intent_label, weight, updated_at FROM training_samples ORDER BY id DESC LIMIT 400").fetchall()]
            habits = [dict(r) for r in conn.execute("SELECT signal_type, context_key, value_num, value_text, sample_count, updated_at FROM habit_signals").fetchall()]
        return {
            "preferences": prefs,
            "routines": routines,
            "training_samples": samples,
            "habit_signals": habits,
        }

    def import_sync_payload(self, payload: dict[str, Any]) -> dict[str, int]:
        """Lossless two-way merge of cloud-synced preferences, routines, ML samples, and habits."""
        if not isinstance(payload, dict):
            return {"preferences": 0, "routines": 0, "training_samples": 0}
        added = {"preferences": 0, "routines": 0, "training_samples": 0}
        with self._lock, self._connect() as conn:
            for p in payload.get("preferences") or []:
                if not isinstance(p, dict) or not p.get("pref_key"):
                    continue
                cur = conn.execute(
                    "SELECT updated_at FROM preferences WHERE pref_key = ?",
                    (p["pref_key"],),
                ).fetchone()
                if cur is None or str(p.get("updated_at", "")) > str(cur["updated_at"]):
                    conn.execute(
                        """
                        INSERT INTO preferences (pref_key, pref_value, category, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(pref_key) DO UPDATE SET
                            pref_value = excluded.pref_value,
                            category = excluded.category,
                            updated_at = excluded.updated_at
                        """,
                        (p["pref_key"], p.get("pref_value", ""), p.get("category", "general"), p.get("updated_at", "")),
                    )
                    added["preferences"] += 1

            for r in payload.get("routines") or []:
                if not isinstance(r, dict) or not r.get("trigger_phrase"):
                    continue
                cur = conn.execute(
                    "SELECT updated_at, use_count FROM routines WHERE trigger_phrase = ?",
                    (r["trigger_phrase"],),
                ).fetchone()
                if cur is None or str(r.get("updated_at", "")) > str(cur["updated_at"]):
                    use_cnt = max(int(r.get("use_count", 0)), int(cur["use_count"]) if cur else 0)
                    conn.execute(
                        """
                        INSERT INTO routines (trigger_phrase, steps_description, use_count, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(trigger_phrase) DO UPDATE SET
                            steps_description = excluded.steps_description,
                            use_count = excluded.use_count,
                            updated_at = excluded.updated_at
                        """,
                        (r["trigger_phrase"], r.get("steps_description", ""), use_cnt, r.get("updated_at", "")),
                    )
                    added["routines"] += 1

            existing_pairs = {
                (str(row["phrase"]).lower(), str(row["intent_label"]))
                for row in conn.execute("SELECT phrase, intent_label FROM training_samples").fetchall()
            }
            for s in payload.get("training_samples") or []:
                if not isinstance(s, dict) or not s.get("phrase") or not s.get("intent_label"):
                    continue
                key = (str(s["phrase"]).lower(), str(s["intent_label"]))
                if key not in existing_pairs:
                    conn.execute(
                        "INSERT INTO training_samples (phrase, intent_label, weight, updated_at) VALUES (?, ?, ?, ?)",
                        (s["phrase"], s["intent_label"], float(s.get("weight", 1.35)), s.get("updated_at", "")),
                    )
                    existing_pairs.add(key)
                    added["training_samples"] += 1

            for h in payload.get("habit_signals") or []:
                if not isinstance(h, dict) or not h.get("signal_type") or not h.get("context_key"):
                    continue
                cur = conn.execute(
                    "SELECT updated_at FROM habit_signals WHERE signal_type = ? AND context_key = ?",
                    (h["signal_type"], h["context_key"]),
                ).fetchone()
                if cur is None or str(h.get("updated_at", "")) > str(cur["updated_at"]):
                    conn.execute(
                        """
                        INSERT INTO habit_signals (signal_type, context_key, value_num, value_text, sample_count, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(signal_type, context_key) DO UPDATE SET
                            value_num = excluded.value_num,
                            value_text = excluded.value_text,
                            sample_count = MAX(habit_signals.sample_count, excluded.sample_count),
                            updated_at = excluded.updated_at
                        """,
                        (
                            h["signal_type"],
                            h["context_key"],
                            float(h.get("value_num", 0.0)),
                            str(h.get("value_text", "")),
                            int(h.get("sample_count", 1)),
                            str(h.get("updated_at", "")),
                        ),
                    )
            conn.commit()
        if added["training_samples"] > 0:
            self._clf_cache = None
        return added

    def retrieve_similar_episodes(self, query: str, top_k: int = 4) -> list[tuple[float, InteractionRecord]]:
        """Online TF-IDF cosine similarity search over past successful interactions."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interactions WHERE success = 1 ORDER BY id DESC LIMIT 250"
            ).fetchall()

        if not rows:
            return []

        docs: list[tuple[InteractionRecord, list[str]]] = []
        df: Counter[str] = Counter()
        for r in rows:
            rec = InteractionRecord(
                id=int(r["id"]),
                timestamp=str(r["timestamp"]),
                user_text=str(r["user_text"]),
                active_window=str(r["active_window"] or ""),
                assistant_text=str(r["assistant_text"]),
                tools_used=json.loads(r["tools_used_json"] or "[]"),
                badges=json.loads(r["badges_json"] or "[]"),
                success=True,
            )
            tool_names = " ".join(str(t.get("name", "")) for t in rec.tools_used)
            tokens = _tokenize(f"{rec.user_text} {rec.active_window} {tool_names}")
            if tokens:
                docs.append((rec, tokens))
                for tok in set(tokens):
                    df[tok] += 1

        if not docs:
            return []

        n_docs = len(docs)
        idf = {tok: math.log((n_docs + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}

        q_counts = Counter(q_tokens)
        q_vec = {tok: (cnt / len(q_tokens)) * idf.get(tok, 1.0) for tok, cnt in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: list[tuple[float, InteractionRecord]] = []
        for rec, d_tokens in docs:
            d_counts = Counter(d_tokens)
            d_len = len(d_tokens)
            dot = 0.0
            d_sq = 0.0
            for tok, cnt in d_counts.items():
                w = (cnt / d_len) * idf.get(tok, 1.0)
                d_sq += w * w
                if tok in q_vec:
                    dot += w * q_vec[tok]
            sim = dot / (q_norm * (math.sqrt(d_sq) or 1.0))
            if sim >= 0.16:
                scored.append((round(sim, 3), rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:top_k]

    def recall(self, query: str) -> dict[str, Any]:
        """Search preferences, learned routines, habits, and similar past commands."""
        q_lower = query.strip().lower()
        prefs = [
            p for p in self.list_preferences()
            if not q_lower or q_lower in p["pref_key"].lower() or q_lower in p["pref_value"].lower()
        ]
        routines = [
            r for r in self.list_routines()
            if not q_lower or q_lower in r["trigger_phrase"].lower() or q_lower in r["steps_description"].lower()
        ]
        episodes = [
            {
                "similarity": score,
                "timestamp": rec.timestamp,
                "command": rec.user_text,
                "tools": [t.get("name") for t in rec.tools_used],
                "reply": rec.assistant_text[:200],
            }
            for score, rec in self.retrieve_similar_episodes(query, top_k=5)
        ]
        return {
            "ok": True,
            "preferences": prefs[:10],
            "routines": routines[:8],
            "similar_past_commands": episodes,
            "habits": self.get_learned_habits_summary(),
        }

    def build_adaptive_context(self, user_text: str, active_window: str = "") -> str:
        """Build a concise personalized context block injected into Gemini each turn."""
        lines: list[str] = []

        # 1. Learned routines (especially any whose trigger matches the current request!)
        routines = self.list_routines()
        if routines:
            routine_strs = [f"- '{r['trigger_phrase']}' => {r['steps_description']}" for r in routines[:8]]
            lines.append("Learned user routines (execute all steps automatically if triggered):\n" + "\n".join(routine_strs))

        # 2. Explicit user preferences
        prefs = self.list_preferences()
        if prefs:
            pref_strs = [f"- {p['pref_key']}: {p['pref_value']}" for p in prefs[:10]]
            lines.append("Remembered user preferences:\n" + "\n".join(pref_strs))

        # 3. Online learned habits
        habits = self.get_learned_habits_summary()
        bucket = _time_bucket()
        habit_bits: list[str] = []
        if bucket in habits["brightness_by_time"]:
            habit_bits.append(f"typical {bucket} brightness: ~{habits['brightness_by_time'][bucket]}%")
        if habits["frequent_apps"]:
            habit_bits.append("frequently used apps: " + ", ".join(habits["frequent_apps"][:5]))
        if habits["recent_files"]:
            recent_f = ", ".join(f"{k} ({v})" for k, v in list(habits["recent_files"].items())[:4])
            habit_bits.append(f"recent files: {recent_f}")
        if habit_bits:
            lines.append("Learned laptop habits: " + "; ".join(habit_bits))

        # 4. Top similar past episodes via online TF-IDF retrieval
        similar = self.retrieve_similar_episodes(f"{user_text} {active_window}", top_k=3)
        if similar:
            ep_lines: list[str] = []
            for _score, rec in similar:
                tools_str = ", ".join(
                    f"{t.get('name')}({json.dumps(t.get('args', {}))})"
                    for t in rec.tools_used[:4]
                )
                ep_lines.append(
                    f"- Past command: \"{rec.user_text}\" -> Actions: [{tools_str or 'chat'}]"
                )
            lines.append("Relevant past commands (use to stay consistent with user's style):\n" + "\n".join(ep_lines))

        if not lines:
            return ""
        return "[Sirva Adaptive Memory]\n" + "\n".join(lines)

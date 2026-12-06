"""Dialog showing Sirva's persistent command history, learned routines, preferences, habits,
and interactive on-device Voice Audio Dataset recorder, corrector, and exporter.
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import subprocess
import threading
from typing import Any

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from sirva.memory.learning import AdaptiveMemory
from sirva.ui.theme import SETTINGS_STYLESHEET
from sirva.voice.dataset_collector import VoiceDatasetCollector


class MemoryDialog(QDialog):
    """Lets the user inspect and manage everything Sirva has learned over time + record audio datasets."""

    _sig_record_done = pyqtSignal(bool, str)

    def __init__(
        self,
        memory: AdaptiveMemory,
        parent: QWidget | None = None,
        *,
        voice_listener: Any | None = None,
        brain: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self._memory = memory
        self._voice_listener = voice_listener
        self._brain = brain
        self._collector: VoiceDatasetCollector = (
            voice_listener.dataset_collector
            if voice_listener is not None and getattr(voice_listener, "dataset_collector", None) is not None
            else VoiceDatasetCollector()
        )
        self._recording_active = False
        self._sig_record_done.connect(self._on_record_finished)

        self.setWindowTitle("Sirva Memory, OpenJarvis & Voice Datasets")
        self.setMinimumSize(640, 500)
        self.setStyleSheet(SETTINGS_STYLESHEET)
        self._build_ui()
        self._refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        heading = QLabel("Sirva Adaptive Memory & Voice Datasets")
        heading.setObjectName("heading")
        layout.addWidget(heading)

        hint = QLabel(
            "Sirva continuously learns your habits, routines, preferences, and records 16 kHz mono WAV "
            "voice clips locally (~/.sirva/voice_dataset/) to improve wake & speech accuracy."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._tabs = QTabWidget()

        # Tab 1: Saved Conversations (archived automatically into memory whenever SIRVA closes)
        chats_tab = QWidget()
        cl = QVBoxLayout(chats_tab)
        cl.addWidget(QLabel("Conversations automatically saved to memory when SIRVA closes (SIRVA remembers these in new chats):"))
        self._saved_chats_list = QListWidget()
        self._saved_chats_list.currentRowChanged.connect(self._on_saved_chat_selected)
        cl.addWidget(self._saved_chats_list, 1)
        self._saved_chat_preview = QTextEdit()
        self._saved_chat_preview.setReadOnly(True)
        self._saved_chat_preview.setMaximumHeight(140)
        self._saved_chat_preview.setPlaceholderText("Select a saved conversation above to read the full transcript...")
        cl.addWidget(self._saved_chat_preview)
        self._tabs.addTab(chats_tab, "Saved Chats")

        # Tab 2: History
        hist_tab = QWidget()
        hl = QVBoxLayout(hist_tab)
        self._history_list = QListWidget()
        hl.addWidget(self._history_list, 1)
        clear_hist_btn = QPushButton("Clear Command History")
        clear_hist_btn.clicked.connect(self._clear_history)
        hl.addWidget(clear_hist_btn)
        self._tabs.addTab(hist_tab, "History")

        # Tab 2: Learned Routines & Preferences
        learn_tab = QWidget()
        ll = QVBoxLayout(learn_tab)
        ll.addWidget(QLabel("Learned Multi-Step Routines:"))
        self._routines_list = QListWidget()
        ll.addWidget(self._routines_list, 1)
        ll.addWidget(QLabel("Remembered Preferences:"))
        self._prefs_list = QListWidget()
        ll.addWidget(self._prefs_list, 1)

        del_row = QHBoxLayout()
        add_routine_btn = QPushButton("+ Train New Preset / Routine")
        add_routine_btn.clicked.connect(self._add_custom_routine)
        del_row.addWidget(add_routine_btn)

        del_routine_btn = QPushButton("Delete Selected Routine")
        del_routine_btn.clicked.connect(self._delete_selected_routine)
        del_row.addWidget(del_routine_btn)

        del_pref_btn = QPushButton("Delete Selected Preference")
        del_pref_btn.clicked.connect(self._delete_selected_pref)
        del_row.addWidget(del_pref_btn)
        ll.addLayout(del_row)
        self._tabs.addTab(learn_tab, "Presets & Routines")

        # Tab 3: Online Learned Habits & Self-Training ML
        habits_tab = QWidget()
        bl = QVBoxLayout(habits_tab)
        self._habits_view = QTextEdit()
        self._habits_view.setReadOnly(True)
        bl.addWidget(self._habits_view, 1)
        self._tabs.addTab(habits_tab, "Trained ML & Habits")

        # Tab 4: Live Audio Voice Dataset Recorder & ASR Corrections
        ds_tab = QWidget()
        dl = QVBoxLayout(ds_tab)

        self._ds_summary = QLabel("")
        self._ds_summary.setWordWrap(True)
        dl.addWidget(self._ds_summary)

        self._auto_record_chk = QCheckBox(
            "Automatically record my spoken wake calls & commands as 16 kHz WAV audio dataset clips"
        )
        self._auto_record_chk.setChecked(self._collector.enabled)
        self._auto_record_chk.toggled.connect(self._toggle_auto_record)
        dl.addWidget(self._auto_record_chk)

        rec_row = QHBoxLayout()
        self._rec_label_combo = QComboBox()
        self._rec_label_combo.addItem("SIRVA Wake ('SIRVA')", "sirva")
        self._rec_label_combo.addItem("Hey SIRVA ('Hey SIRVA')", "hey_sirva")
        self._rec_label_combo.addItem("Voice Command (5s)", "commands")
        self._rec_label_combo.addItem("Other Speech / Negative", "other_speech")
        rec_row.addWidget(self._rec_label_combo, 1)

        self._record_btn = QPushButton("Record Audio Sample")
        self._record_btn.setObjectName("primary")
        self._record_btn.clicked.connect(self._record_sample_clicked)
        rec_row.addWidget(self._record_btn)

        correct_btn = QPushButton("Teach / Correct Phrase")
        correct_btn.clicked.connect(self._teach_correction_clicked)
        rec_row.addWidget(correct_btn)
        dl.addLayout(rec_row)

        self._rec_status = QLabel("Tip: Say or type 'I said <correct phrase>' anytime to teach SIRVA instantly!")
        self._rec_status.setObjectName("hint")
        self._rec_status.setWordWrap(True)
        dl.addWidget(self._rec_status)

        dl.addWidget(QLabel("Recent Recorded WAV Clips:"))
        self._clips_list = QListWidget()
        dl.addWidget(self._clips_list, 1)

        dl.addWidget(QLabel("Learned Personal Voice Corrections (applied immediately):"))
        self._corr_list = QListWidget()
        self._corr_list.setMaximumHeight(95)
        dl.addWidget(self._corr_list)

        export_row = QHBoxLayout()
        open_dir_btn = QPushButton("Open Dataset Folder")
        open_dir_btn.clicked.connect(self._open_dataset_folder)
        export_row.addWidget(open_dir_btn)

        export_zip_btn = QPushButton("Export Dataset ZIP")
        export_zip_btn.clicked.connect(self._export_dataset_zip)
        export_row.addWidget(export_zip_btn)

        del_corr_btn = QPushButton("Delete Selected Correction")
        del_corr_btn.clicked.connect(self._delete_selected_correction)
        export_row.addWidget(del_corr_btn)
        dl.addLayout(export_row)

        self._tabs.addTab(ds_tab, "Voice Dataset")

        # Tab 5: OpenJarvis Local-First Stack (Engine, FTS5 Knowledge, TOML Skills, Traces)
        oj_tab = QWidget()
        ojl = QVBoxLayout(oj_tab)
        self._oj_status_view = QTextEdit()
        self._oj_status_view.setReadOnly(True)
        ojl.addWidget(self._oj_status_view, 1)

        oj_btn_row = QHBoxLayout()
        index_folder_btn = QPushButton("Index Folder into FTS5 Knowledge...")
        index_folder_btn.setObjectName("primary")
        index_folder_btn.clicked.connect(self._index_openjarvis_folder)
        oj_btn_row.addWidget(index_folder_btn)

        open_skills_btn = QPushButton("Open Custom Skills Folder")
        open_skills_btn.clicked.connect(self._open_openjarvis_skills_folder)
        oj_btn_row.addWidget(open_skills_btn)
        ojl.addLayout(oj_btn_row)
        self._tabs.addTab(oj_tab, "OpenJarvis")

        layout.addWidget(self._tabs, 1)

        btn_row = QHBoxLayout()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh)
        btn_row.addWidget(refresh_btn)
        btn_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setObjectName("primary")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _on_saved_chat_selected(self, row: int) -> None:
        if row < 0 or row >= len(getattr(self, "_archived_chats_cache", [])):
            self._saved_chat_preview.clear()
            return
        sess = self._archived_chats_cache[row]
        lines: list[str] = []
        for m in sess.get("messages") or []:
            who = "You" if m.get("role") == "user" else "SIRVA"
            lines.append(f"{who}: {m.get('text', '')}")
        self._saved_chat_preview.setPlainText("\n\n".join(lines) or str(sess.get("summary", "")))

    def _refresh(self) -> None:
        # Saved archived conversations
        self._saved_chats_list.clear()
        self._saved_chat_preview.clear()
        self._archived_chats_cache: list[dict[str, Any]] = []
        if self._brain is not None and hasattr(self._brain, "list_archived_conversations"):
            self._archived_chats_cache = list(self._brain.list_archived_conversations(limit=30))
        else:
            from sirva.memory.conversation_store import ActiveConversationStore

            self._archived_chats_cache = ActiveConversationStore().list_archived_conversations(limit=30)
        for sess in self._archived_chats_cache:
            stamp = str(sess.get("archived_at", ""))[:16].replace("T", " ")
            title = str(sess.get("title") or "Saved Conversation")
            turns = int(sess.get("turn_count") or 0)
            self._saved_chats_list.addItem(QListWidgetItem(f"{stamp}  •  {title}  ({turns} turn{'s' if turns != 1 else ''})"))
        if self._archived_chats_cache:
            self._saved_chats_list.setCurrentRow(0)

        # History
        self._history_list.clear()
        for rec in reversed(self._memory.get_recent_interactions(limit=40)):
            badges = f"  [{', '.join(rec.badges)}]" if rec.badges else ""
            item = QListWidgetItem(f"{rec.timestamp}  •  “{rec.user_text}”{badges}\n    → {rec.assistant_text[:140]}")
            self._history_list.addItem(item)

        # Routines (User-trained + Built-in Smart Presets)
        self._routines_list.clear()
        user_triggers: set[str] = set()
        for r in self._memory.list_routines():
            user_triggers.add(r["trigger_phrase"].lower())
            it = QListWidgetItem(f"[Learned] '{r['trigger_phrase']}' ({r['use_count']}x) → {r['steps_description']}")
            it.setData(256, r["trigger_phrase"])
            self._routines_list.addItem(it)

        from sirva.memory.presets import DEFAULT_SMART_PRESETS

        for trig, spec in DEFAULT_SMART_PRESETS.items():
            if trig not in user_triggers:
                it = QListWidgetItem(f"[Preset] '{trig}' → {spec['steps_description']}")
                it.setData(256, "")
                self._routines_list.addItem(it)

        # Preferences
        self._prefs_list.clear()
        for p in self._memory.list_preferences():
            it = QListWidgetItem(f"[{p['category']}] {p['pref_key']} = {p['pref_value']}")
            it.setData(256, p["pref_key"])
            self._prefs_list.addItem(it)

        # Habits & Online ML Training Summary
        habits = self._memory.get_learned_habits_summary()
        stats = self._memory.get_training_stats()
        lines = [
            f"Online Intent Classifier: {stats['total_model_samples']} active training samples "
            f"({stats['pretrained_samples']} built-in presets + {stats['user_trained_samples']} learned from you)",
            f"Total recorded interactions: {habits['total_interactions']}",
            "",
            "Learned Preferred Brightness by Time of Day (Online EMA):",
        ]
        if habits["brightness_by_time"]:
            for bucket, val in habits["brightness_by_time"].items():
                lines.append(f"  • {bucket.title()}: ~{val}%")
        else:
            lines.append("  • (Adjust brightness a few times so Sirva learns your preferred levels)")

        lines.append("")
        lines.append("Learned Preferred Volume by Time of Day (Online EMA):")
        if habits.get("volume_by_time"):
            for bucket, val in habits["volume_by_time"].items():
                lines.append(f"  • {bucket.title()}: ~{val}%")
        else:
            lines.append("  • (Adjust volume a few times so Sirva learns your preferred audio levels)")

        lines.append("")
        lines.append("Most Frequently Opened Apps:")
        if habits["frequent_apps"]:
            for app in habits["frequent_apps"]:
                lines.append(f"  • {app}")
        else:
            lines.append("  • (Open apps via Sirva to learn your favorites)")

        lines.append("")
        lines.append("Remembered File Shortcuts:")
        if habits["recent_files"]:
            for fname, fpath in habits["recent_files"].items():
                lines.append(f"  • {fname} → {fpath}")
        else:
            lines.append("  • (Ask Sirva to open or read files to remember their paths)")

        self._habits_view.setPlainText("\n".join(lines))

        # Voice Audio Dataset Tab
        ds_stats = self._collector.stats()
        tot_sec = self._collector.total_duration_seconds()
        self._auto_record_chk.setChecked(self._collector.enabled)
        self._ds_summary.setText(
            f"Recorded Audio Clips: {ds_stats['total']} WAVs ({tot_sec:.1f}s total)  •  "
            f"SIRVA: {ds_stats['sirva']}  |  Hey SIRVA: {ds_stats['hey_sirva']}  |  "
            f"Commands: {ds_stats['commands']}  |  Other: {ds_stats['other_speech']}  •  "
            f"Personal Corrections: {ds_stats['corrections']}\n"
            f"Folder: {self._collector.root_dir}"
        )

        self._clips_list.clear()
        recent_clips = self._collector.list_recent_clips(limit=25)
        if not recent_clips:
            self._clips_list.addItem("(No audio clips recorded yet — speak to SIRVA or click 'Record Audio Sample'!)")
        else:
            for row in recent_clips:
                lbl = row.get("label", "?")
                dur = row.get("duration_sec", 0.0)
                eng = row.get("stt_engine") or row.get("source") or "mic"
                tag = " [CORRECTED]" if row.get("corrected") else ""
                txt = row.get("normalized_transcript") or row.get("raw_transcript") or "(unlabeled audio)"
                self._clips_list.addItem(f"[{lbl}] {dur:.1f}s ({eng}){tag}  •  “{txt}”")

        self._corr_list.clear()
        corrs = self._collector.load_corrections()
        if not corrs:
            self._corr_list.addItem("(No personal phrase corrections saved yet)")
        else:
            for src, dst in sorted(corrs.items()):
                it = QListWidgetItem(f"“{src}”  →  “{dst}”")
                it.setData(256, src)
                self._corr_list.addItem(it)

        # OpenJarvis Local-First Stack Summary
        self._refresh_openjarvis_tab()

    def _refresh_openjarvis_tab(self) -> None:
        from sirva.openjarvis.engine import OpenJarvisEngineBridge
        from sirva.openjarvis.knowledge import LocalKnowledgeStore
        from sirva.openjarvis.skills import OpenJarvisSkillManager
        from sirva.openjarvis.traces import OpenJarvisTraceStore

        bridge = getattr(self._brain, "openjarvis_engine", None) or OpenJarvisEngineBridge()
        kstore = getattr(self._brain, "openjarvis_knowledge", None) or LocalKnowledgeStore()
        tstore = getattr(self._brain, "openjarvis_traces", None) or OpenJarvisTraceStore()

        st = bridge.detect_local_engine(force_refresh=False)
        kstats = kstore.stats()
        skills = OpenJarvisSkillManager().list_skills()
        tsum = tstore.summary()

        oj_lines = [
            "OpenJarvis Local-First Integration (open-jarvis/OpenJarvis, Apache-2.0)",
            "─────────────────────────────────────────────────────────────",
            f"Local Inference Engine: {st.backend} ({st.model} @ {st.endpoint})"
            if st.available
            else "Local Inference Engine: Standby (install Ollama or OpenJarvis Server for local LLM fallback)",
            f"OpenJarvis Python SDK Installed: {'Yes' if st.sdk_installed else 'No (zero-dep built-in bridge active)'}",
            "",
            f"Local FTS5 Knowledge Base: {kstats['documents']} document(s), {kstats['chunks']} indexed chunk(s)",
            f"Knowledge DB: {kstats['db_path']}",
            "",
            f"Intelligence-Per-Watt Telemetry ({tsum['total_traces']} recorded turn(s)):",
            f"  • Local Execution Ratio: {tsum['local_ratio_pct']}% ({tsum['local_turns']} local turns)",
            f"  • Average Turn Latency: {tsum['avg_latency_sec']} sec",
            f"  • Total Tokens / Energy: {tsum['total_tokens']} tok  |  {tsum['total_energy_joules']} J ({tsum['tokens_per_joule']} tok/J)",
            "",
            f"Loaded OpenJarvis TOML Skills ({len(skills)}):",
        ]
        for s in skills:
            oj_lines.append(f"  • {s.name} (v{s.version}) — {s.description}")
        oj_lines.append("")
        oj_lines.append(
            "Voice Commands: 'openjarvis status', 'deep research <topic>', 'morning digest', "
            "'list skills', 'run skill topic-research <topic>', 'index my documents'."
        )
        self._oj_status_view.setPlainText("\n".join(oj_lines))

    def _index_openjarvis_folder(self) -> None:
        from sirva.openjarvis.knowledge import LocalKnowledgeStore

        chosen = QFileDialog.getExistingDirectory(self, "Choose Folder to Index into OpenJarvis FTS5 Knowledge Base")
        if not chosen:
            return
        kstore = getattr(self._brain, "openjarvis_knowledge", None) or LocalKnowledgeStore()
        res = kstore.index_path(chosen)
        QMessageBox.information(
            self,
            "OpenJarvis Knowledge Indexed",
            str(res.get("message") or res.get("error") or "Indexing finished."),
        )
        self._refresh_openjarvis_tab()

    def _open_openjarvis_skills_folder(self) -> None:
        from sirva.config import APP_DATA_DIR

        folder = APP_DATA_DIR / "skills"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if platform.system() == "Windows":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as exc:
            QMessageBox.information(self, "OpenJarvis Skills Folder", f"Folder path:\n{folder}\n\n({exc})")

    def _toggle_auto_record(self, checked: bool) -> None:
        self._collector.enabled = bool(checked)

    def _record_sample_clicked(self) -> None:
        if self._recording_active:
            return
        if self._voice_listener is None or not self._voice_listener.is_available:
            QMessageBox.information(self, "Microphone Unavailable", "No microphone audio stream is currently available.")
            return

        label = str(self._rec_label_combo.currentData() or "sirva")
        dur = 5.0 if label == "commands" else 2.8
        default_text = "SIRVA" if label == "sirva" else ("Hey SIRVA" if label == "hey_sirva" else "")
        transcript, ok = QInputDialog.getText(
            self,
            "Record Voice Dataset Sample",
            f"What phrase will you speak for this {dur:.1f}s '{label}' clip?\n(Click OK, then speak clearly right away!)",
            text=default_text,
        )
        if not ok:
            return

        self._recording_active = True
        self._record_btn.setEnabled(False)
        self._rec_status.setText(f"Recording {dur:.1f}s audio clip ({label}) — speak now...")

        def _worker() -> None:
            path, err = self._voice_listener.record_dataset_sample(
                duration_sec=dur,
                label=label,
                transcript=transcript.strip(),
            )
            if path is not None:
                extra = " + enrolled in live Neural Wake detector!" if label in ("sirva", "hey_sirva") else "!"
                self._sig_record_done.emit(True, f"Saved {path.name} ({dur:.1f}s){extra}")
            else:
                self._sig_record_done.emit(False, err or "Failed to record audio sample.")

        threading.Thread(target=_worker, name="SirvaDatasetRecord", daemon=True).start()

    def _on_record_finished(self, ok: bool, message: str) -> None:
        self._recording_active = False
        self._record_btn.setEnabled(True)
        self._rec_status.setText(message if ok else f"Recording error: {message}")
        self._refresh()

    def _teach_correction_clicked(self) -> None:
        default_heard = ""
        if self._voice_listener is not None:
            default_heard = str(getattr(self._voice_listener, "last_raw_transcript", "") or "")
        if not default_heard:
            default_heard = self._collector.last_raw_transcript

        heard, ok1 = QInputDialog.getText(
            self,
            "Teach Voice Correction (Step 1/2)",
            "What wrong text did SIRVA hear?",
            text=default_heard,
        )
        if not ok1 or not heard.strip():
            return
        corrected, ok2 = QInputDialog.getText(
            self,
            "Teach Voice Correction (Step 2/2)",
            f"What did you actually say instead of:\n“{heard.strip()}”?",
        )
        if not ok2 or not corrected.strip():
            return
        if self._collector.save_correction(heard.strip(), corrected.strip()):
            self._rec_status.setText(f"Learned: “{heard.strip()}” → “{corrected.strip()}” (manifest updated!)")
            self._refresh()

    def _delete_selected_correction(self) -> None:
        item = self._corr_list.currentItem()
        if item is not None:
            key = item.data(256)
            if key and self._collector.delete_correction(str(key)):
                self._refresh()

    def _open_dataset_folder(self) -> None:
        folder = self._collector.root_dir
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if platform.system() == "Windows":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as exc:
            QMessageBox.information(self, "Dataset Folder", f"Folder path:\n{folder}\n\n({exc})")

    def _export_dataset_zip(self) -> None:
        default_name = str(Path.home() / "Desktop" / "SIRVA-My-Voice-Dataset.zip")
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export Voice Audio Dataset ZIP",
            default_name,
            "ZIP Archives (*.zip)",
        )
        if not dest:
            return
        count, out_path = self._collector.export_zip(Path(dest))
        QMessageBox.information(
            self,
            "Dataset Exported",
            f"Exported {count} WAV audio clip(s) + manifest.jsonl + corrections.json to:\n{out_path}\n\n"
            "You can upload this ZIP to Google Drive or pass the unzipped folder to scripts/train_voice_models.py!",
        )

    def _add_custom_routine(self) -> None:
        trig, ok1 = QInputDialog.getText(self, "Train New Preset", "Trigger phrase (e.g. 'gaming mode', 'chill mode'):")
        if not ok1 or not trig.strip():
            return
        steps, ok2 = QInputDialog.getText(
            self,
            "Train New Preset",
            f"What should Sirva do when you say '{trig.strip()}'?\n(e.g. 'Set brightness to 40% and open Spotify'):",
        )
        if not ok2 or not steps.strip():
            return
        self._memory.save_routine(trig.strip(), steps.strip())
        self._refresh()

    def _clear_history(self) -> None:
        self._memory.clear_history()
        self._refresh()

    def _delete_selected_routine(self) -> None:
        item = self._routines_list.currentItem()
        if item is not None:
            trig = item.data(256)
            if trig:
                self._memory.delete_routine(str(trig))
                self._refresh()

    def _delete_selected_pref(self) -> None:
        item = self._prefs_list.currentItem()
        if item is not None:
            key = item.data(256)
            if key:
                self._memory.delete_preference(str(key))
                self._refresh()

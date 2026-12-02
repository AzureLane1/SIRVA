"""Dialog showing Tuffy's persistent command history, learned routines, preferences, and habits."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from tuffy.memory.learning import AdaptiveMemory
from tuffy.ui.theme import SETTINGS_STYLESHEET


class MemoryDialog(QDialog):
    """Lets the user inspect and manage everything Tuffy has learned over time."""

    def __init__(self, memory: AdaptiveMemory, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._memory = memory
        self.setWindowTitle("Tuffy Memory & Learning")
        self.setMinimumSize(560, 440)
        self.setStyleSheet(SETTINGS_STYLESHEET)
        self._build_ui()
        self._refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        heading = QLabel("Tuffy Adaptive Memory & History")
        heading.setObjectName("heading")
        layout.addWidget(heading)

        hint = QLabel("Tuffy continuously learns your habits, routines, preferences, and command history locally on your laptop.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._tabs = QTabWidget()

        # Tab 1: History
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

    def _refresh(self) -> None:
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

        from tuffy.memory.presets import DEFAULT_SMART_PRESETS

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
            lines.append("  • (Adjust brightness a few times so Tuffy learns your preferred levels)")

        lines.append("")
        lines.append("Learned Preferred Volume by Time of Day (Online EMA):")
        if habits.get("volume_by_time"):
            for bucket, val in habits["volume_by_time"].items():
                lines.append(f"  • {bucket.title()}: ~{val}%")
        else:
            lines.append("  • (Adjust volume a few times so Tuffy learns your preferred audio levels)")

        lines.append("")
        lines.append("Most Frequently Opened Apps:")
        if habits["frequent_apps"]:
            for app in habits["frequent_apps"]:
                lines.append(f"  • {app}")
        else:
            lines.append("  • (Open apps via Tuffy to learn your favorites)")

        lines.append("")
        lines.append("Remembered File Shortcuts:")
        if habits["recent_files"]:
            for fname, fpath in habits["recent_files"].items():
                lines.append(f"  • {fname} → {fpath}")
        else:
            lines.append("  • (Ask Tuffy to open or read files to remember their paths)")

        self._habits_view.setPlainText("\n".join(lines))

    def _add_custom_routine(self) -> None:
        from PyQt6.QtWidgets import QInputDialog

        trig, ok1 = QInputDialog.getText(self, "Train New Preset", "Trigger phrase (e.g. 'gaming mode', 'chill mode'):")
        if not ok1 or not trig.strip():
            return
        steps, ok2 = QInputDialog.getText(
            self,
            "Train New Preset",
            f"What should Tuffy do when you say '{trig.strip()}'?\n(e.g. 'Set brightness to 40% and open Spotify'):",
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

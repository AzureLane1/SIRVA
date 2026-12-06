"""Settings dialog for configuring Sirva's Gemini API key, voice, wake word, and hotkey."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from sirva.config import SirvaConfig
from sirva.ui.theme import SETTINGS_STYLESHEET


GEMINI_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-neon",
    "gemini-4-carbon",
)

EDGE_VOICES: tuple[tuple[str, str], ...] = (
    ("Aria — US Natural Female (Recommended)", "en-US-AriaNeural"),
    ("Jenny — US Friendly Female", "en-US-JennyNeural"),
    ("Ava — US Expressive Female", "en-US-AvaNeural"),
    ("Sonia — UK Natural Female", "en-GB-SoniaNeural"),
    ("Natasha — AU Friendly Female", "en-AU-NatashaNeural"),
    ("Rosa — PH English Female", "en-PH-RosaNeural"),
)


class SettingsDialog(QDialog):
    """GUI dialog allowing users to configure Sirva without editing files manually."""

    def __init__(self, config: SirvaConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self.setWindowTitle("Sirva Settings")
        self.setMinimumWidth(480)
        self.setStyleSheet(SETTINGS_STYLESHEET)
        self._build_ui()
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(560, max(480, avail.width() - 60))
            target_h = min(680, max(440, avail.height() - 60))
            self.resize(target_w, target_h)
            self.setMaximumHeight(max(440, avail.height() - 32))

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        heading = QLabel("Sirva Settings")
        heading.setObjectName("heading")
        layout.addWidget(heading)

        hint = QLabel("Works out-of-the-box for apps, brightness, files & sticky notes! Add a free Gemini key or Cloud Backend URL for full AI & screen vision.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        form_host = QWidget()
        form_host.setStyleSheet("background: transparent;")
        form = QFormLayout(form_host)
        form.setContentsMargins(2, 4, 8, 4)
        form.setSpacing(10)

        self._api_key = QLineEdit(self._config.gemini_api_key)
        self._api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key.setPlaceholderText("AQ.... or AIza... (optional if using Cloud Backend)")
        form.addRow("Gemini API Key:", self._api_key)

        self._backend_url = QLineEdit(self._config.backend_url)
        self._backend_url.setPlaceholderText("https://sirva-cloud-backend.<you>.workers.dev (optional)")
        form.addRow("Cloud Backend URL:", self._backend_url)

        self._use_vertex = QCheckBox("Use Vertex AI endpoint (Google Cloud only — leave unchecked for AI Studio)")
        self._use_vertex.setChecked(self._config.use_vertex_ai)
        form.addRow("", self._use_vertex)

        self._model = QComboBox()
        self._model.setEditable(True)
        for m in GEMINI_MODELS:
            self._model.addItem(m)
        self._model.setCurrentText(self._config.model)
        form.addRow("Gemini Model:", self._model)

        self._wake_word = QLineEdit(self._config.wake_word)
        form.addRow("Wake Word:", self._wake_word)

        self._wake_enabled = QCheckBox("Always listen for wake word ('Sirva')")
        self._wake_enabled.setChecked(self._config.wake_word_enabled)
        form.addRow("", self._wake_enabled)

        self._mic_device = QComboBox()
        from sirva.voice.stt import list_input_microphones

        mic_idx = 0
        for i, (dev_id, dev_name) in enumerate(list_input_microphones()):
            self._mic_device.addItem(dev_name, dev_id)
            if dev_id == self._config.mic_device_index:
                mic_idx = i
        self._mic_device.setCurrentIndex(mic_idx)
        form.addRow("Microphone:", self._mic_device)

        self._mic_sens = QComboBox()
        sens_presets = [
            ("Ultra Sensitive — whisper / across room (50)", 50),
            ("Normal Voice — Recommended, no shouting (70)", 70),
            ("Balanced Desk Distance (150)", 150),
            ("Noisy Room (260)", 260),
        ]
        best_idx = 1
        best_diff = 9999
        for idx, (label, val) in enumerate(sens_presets):
            self._mic_sens.addItem(label, val)
            if abs(val - int(self._config.energy_threshold)) < best_diff:
                best_diff = abs(val - int(self._config.energy_threshold))
                best_idx = idx
        self._mic_sens.setCurrentIndex(best_idx)
        form.addRow("Mic Sensitivity:", self._mic_sens)

        self._post_silence = QDoubleSpinBox()
        self._post_silence.setRange(0.5, 4.0)
        self._post_silence.setSingleStep(0.1)
        self._post_silence.setSuffix(" sec after speaking")
        self._post_silence.setValue(self._config.post_speech_silence)
        form.addRow("Wait Before Processing:", self._post_silence)

        self._hotkey = QLineEdit(self._config.hotkey)
        self._hotkey.setPlaceholderText("ctrl+space")
        form.addRow("Summon Hotkey:", self._hotkey)

        self._voice = QComboBox()
        current_idx = 0
        for idx, (label, voice_id) in enumerate(EDGE_VOICES):
            self._voice.addItem(label, voice_id)
            if voice_id == self._config.tts_voice:
                current_idx = idx
        self._voice.setCurrentIndex(current_idx)
        form.addRow("Sirva Voice:", self._voice)

        self._tts_enabled = QCheckBox("Speak responses aloud (Neural TTS + Offline fallback)")
        self._tts_enabled.setChecked(self._config.tts_enabled)
        form.addRow("", self._tts_enabled)

        self._run_on_startup = QCheckBox("Start Sirva automatically when Windows turns on")
        self._run_on_startup.setChecked(self._config.run_on_startup)
        form.addRow("", self._run_on_startup)

        self._edge_glow = QCheckBox("Siri-style glowing screen edge when active")
        self._edge_glow.setChecked(self._config.edge_glow_enabled)
        form.addRow("", self._edge_glow)

        self._learning_enabled = QCheckBox("Continuously learn habits, routines & command history")
        self._learning_enabled.setChecked(self._config.learning_enabled)
        form.addRow("", self._learning_enabled)

        # Google Drive / Cloud Sync Folder row
        from sirva.memory.cloud_sync import detect_google_drive_root

        detected_gd = detect_google_drive_root()
        sync_placeholder = (
            f"Auto-detected: {detected_gd / 'SirvaData'}"
            if detected_gd is not None
            else "Auto-detect Google Drive (G:\\My Drive) or Browse..."
        )
        sync_row = QHBoxLayout()
        self._sync_dir = QLineEdit(self._config.cloud_sync_dir)
        self._sync_dir.setPlaceholderText(sync_placeholder)
        sync_row.addWidget(self._sync_dir, 1)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_sync_folder)
        sync_row.addWidget(browse_btn)
        form.addRow("Google Drive Sync:", sync_row)

        self._cloud_sync_enabled = QCheckBox("Auto-sync memory, saved chats & sticky notes (Vercel Cloud / Drive)")
        self._cloud_sync_enabled.setChecked(self._config.cloud_sync_enabled)
        form.addRow("", self._cloud_sync_enabled)

        # OpenJarvis Local-First Engine controls
        self._oj_mode = QComboBox()
        oj_modes = [
            ("Hybrid — Gemini Cloud + Local OpenJarvis/Ollama Backup", "hybrid"),
            ("Local-First — OpenJarvis / Ollama First, Cloud Escalation", "local_first"),
            ("Cloud Only — Gemini Cloud + Local Tools", "cloud_only"),
        ]
        oj_idx = 0
        for idx, (label, val) in enumerate(oj_modes):
            self._oj_mode.addItem(label, val)
            if val == self._config.openjarvis_mode:
                oj_idx = idx
        self._oj_mode.setCurrentIndex(oj_idx)
        form.addRow("OpenJarvis AI Mode:", self._oj_mode)

        self._oj_model = QLineEdit(self._config.openjarvis_local_model)
        self._oj_model.setPlaceholderText("Auto-detect local Ollama / OpenJarvis model (e.g. qwen3:8b, gemma3:4b)")
        form.addRow("Local LLM Model:", self._oj_model)

        self._auto_hide = QDoubleSpinBox()
        self._auto_hide.setRange(0.0, 60.0)
        self._auto_hide.setSingleStep(1.0)
        self._auto_hide.setSuffix(" sec (0 = stay open)")
        self._auto_hide.setValue(self._config.auto_hide_seconds)
        form.addRow("Auto-hide Overlay:", self._auto_hide)

        scroll.setWidget(form_host)
        layout.addWidget(scroll, 1)

        # Action buttons + creator credit (pinned cleanly at bottom — never clipped!)
        btn_row = QHBoxLayout()
        credit = QLabel("Created by Vivencio Michael Araneta")
        credit.setObjectName("hint")
        btn_row.addWidget(credit)
        btn_row.addStretch(1)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Save Settings")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(save_btn)

        layout.addLayout(btn_row)

    def _browse_sync_folder(self) -> None:
        from PyQt6.QtWidgets import QFileDialog

        chosen = QFileDialog.getExistingDirectory(self, "Choose Google Drive or Cloud Sync Folder")
        if chosen:
            self._sync_dir.setText(chosen)

    def updated_config(self) -> SirvaConfig:
        """Apply dialog inputs back onto the config dataclass and return it."""
        self._config.gemini_api_key = self._api_key.text().strip()
        self._config.backend_url = self._backend_url.text().strip().rstrip("/")
        self._config.use_vertex_ai = self._use_vertex.isChecked()
        self._config.model = self._model.currentText().strip() or "gemini-4-hydrogen"
        self._config.wake_word = self._wake_word.text().strip().lower() or "sirva"
        self._config.wake_word_enabled = self._wake_enabled.isChecked()
        self._config.mic_device_index = self._mic_device.currentData()
        self._config.energy_threshold = int(self._mic_sens.currentData() or 70)
        self._config.post_speech_silence = float(self._post_silence.value())
        self._config.hotkey = self._hotkey.text().strip().lower() or "ctrl+space"
        self._config.tts_voice = str(self._voice.currentData() or "en-US-AriaNeural")
        self._config.tts_enabled = self._tts_enabled.isChecked()
        self._config.run_on_startup = self._run_on_startup.isChecked()
        self._config.edge_glow_enabled = self._edge_glow.isChecked()
        self._config.learning_enabled = self._learning_enabled.isChecked()
        self._config.cloud_sync_dir = self._sync_dir.text().strip()
        self._config.cloud_sync_enabled = self._cloud_sync_enabled.isChecked()
        self._config.openjarvis_mode = str(self._oj_mode.currentData() or "hybrid")
        self._config.openjarvis_local_model = self._oj_model.text().strip()
        self._config.auto_hide_seconds = float(self._auto_hide.value())
        return self._config

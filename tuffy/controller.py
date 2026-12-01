"""Main Qt controller orchestrating voice wake-word, hotkey, sound-wave overlay, Gemini brain, and sticky notes."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

from tuffy.ai.brain import TuffyBrain
from tuffy.config import TuffyConfig
from tuffy.personality import Personality, WakeMatch
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.ui.overlay import TuffyOverlay
from tuffy.ui.settings_dialog import SettingsDialog
from tuffy.ui.sticky_note import StickyNoteManager
from tuffy.ui.tray import TuffyTray
from tuffy.ui.waveform import WaveState
from tuffy.voice.audio_monitor import AudioLevelMonitor
from tuffy.voice.stt import VoiceListener
from tuffy.voice.tts import SpeechEngine

logger = logging.getLogger(__name__)


def _to_pynput_hotkey(hotkey: str) -> str:
    """Convert 'ctrl+space' or 'alt+t' into pynput syntax like '<ctrl>+<space>'."""
    specials = {
        "ctrl", "control", "alt", "shift", "cmd", "win", "space",
        "tab", "enter", "esc", "escape", "up", "down", "left", "right",
    }
    parts = [p.strip().lower() for p in hotkey.split("+") if p.strip()]
    formatted: list[str] = []
    for p in parts:
        if p == "control":
            p = "ctrl"
        elif p == "win":
            p = "cmd"
        if p in specials or (p.startswith("f") and p[1:].isdigit()):
            formatted.append(f"<{p}>")
        else:
            formatted.append(p)
    return "+".join(formatted) if formatted else "<ctrl>+<space>"


class TuffyController(QObject):
    """Connects all Tuffy subsystems safely across GUI and background worker threads."""

    # Cross-thread signals (always delivered on the Qt main thread)
    sig_show_overlay = pyqtSignal()
    sig_hide_overlay = pyqtSignal()
    sig_state = pyqtSignal(object, str)  # WaveState, status_text
    sig_audio_level = pyqtSignal(float)
    sig_transcript = pyqtSignal(str)
    sig_response = pyqtSignal(str, list)  # text, badges
    sig_clear_turn = pyqtSignal()
    sig_auto_hide = pyqtSignal()
    sig_summon_voice = pyqtSignal(str)  # optional chained command
    sig_capture_visibility = pyqtSignal(bool, object)  # visible, threading.Event

    def __init__(self, app: QApplication, config: TuffyConfig | None = None) -> None:
        super().__init__()
        self.app = app
        self.config = config or TuffyConfig.load()

        self.personality = Personality(self.config.wake_responses)
        self.sticky_store = StickyNoteStore()
        self.sticky_manager = StickyNoteManager(self.sticky_store)
        self.brain = TuffyBrain(self.config, self.sticky_store)

        self.overlay = TuffyOverlay(auto_hide_seconds=self.config.auto_hide_seconds)
        self.tray = TuffyTray(wake_enabled=self.config.wake_word_enabled)
        self.app.setWindowIcon(self.tray.icon)

        self.tts = SpeechEngine(
            voice=self.config.tts_voice,
            rate=self.config.tts_rate,
            enabled=self.config.tts_enabled,
            on_amplitude=self._emit_audio_level,
        )
        self.audio_monitor = AudioLevelMonitor(
            on_level=self._emit_audio_level,
            device_index=self.config.mic_device_index,
        )
        self.voice_listener = VoiceListener(
            wake_word=self.config.wake_word,
            device_index=self.config.mic_device_index,
            energy_threshold=self.config.energy_threshold,
            ambient_duration=self.config.ambient_noise_duration,
            listen_timeout=self.config.listen_timeout,
            phrase_time_limit=self.config.phrase_time_limit,
            on_wake=self._on_wake_word,
            on_error=lambda err: logger.warning("VoiceListener: %s", err),
        )

        self._busy_lock = threading.Lock()
        self._busy = False
        self._hotkey_listener: Any = None
        self._overlay_was_visible_before_capture = False

        self._connect_signals()

    def _connect_signals(self) -> None:
        # Internal worker -> GUI signals
        self.sig_show_overlay.connect(self.overlay.show_overlay)
        self.sig_hide_overlay.connect(self.overlay.hide)
        self.sig_state.connect(self.overlay.set_state)
        self.sig_audio_level.connect(self.overlay.set_audio_level)
        self.sig_transcript.connect(self.overlay.set_transcript)
        self.sig_response.connect(self._apply_response)
        self.sig_clear_turn.connect(self.overlay.clear_turn)
        self.sig_auto_hide.connect(self.overlay.schedule_auto_hide)
        self.sig_summon_voice.connect(self._handle_summon_on_main)
        self.sig_capture_visibility.connect(self._handle_capture_visibility)

        # Overlay user actions
        self.overlay.mic_clicked.connect(lambda: self.summon_interactive(speak_greeting=False))
        self.overlay.vision_clicked.connect(self.trigger_screen_review)
        self.overlay.text_submitted.connect(self.handle_text_command)
        self.overlay.settings_clicked.connect(self.open_settings)
        self.overlay.dismissed.connect(self._on_overlay_dismissed)

        # System tray actions
        self.tray.summon_requested.connect(lambda: self.summon_interactive(speak_greeting=True))
        self.tray.vision_requested.connect(self.trigger_screen_review)
        self.tray.new_sticky_requested.connect(self._create_blank_sticky)
        self.tray.toggle_stickies_requested.connect(self.sticky_manager.toggle_all)
        self.tray.toggle_wake_requested.connect(self._set_wake_enabled)
        self.tray.settings_requested.connect(self.open_settings)
        self.tray.quit_requested.connect(self.shutdown)

    def _emit_audio_level(self, level: float) -> None:
        self.sig_audio_level.emit(level)

    def _apply_response(self, text: str, badges: list[str]) -> None:
        self.overlay.set_badges(badges)
        self.overlay.set_response(text)

    def _handle_capture_visibility(self, visible: bool, done_event: threading.Event) -> None:
        try:
            if not visible:
                self._overlay_was_visible_before_capture = self.overlay.isVisible()
                if self._overlay_was_visible_before_capture:
                    self.overlay.hide()
                    self.app.processEvents()
            else:
                if self._overlay_was_visible_before_capture:
                    self.overlay.show()
                    self.overlay.raise_()
                    self.app.processEvents()
        finally:
            done_event.set()

    def _before_screen_capture(self) -> None:
        ev = threading.Event()
        self.sig_capture_visibility.emit(False, ev)
        ev.wait(timeout=0.5)
        time.sleep(0.06)

    def _after_screen_capture(self) -> None:
        ev = threading.Event()
        self.sig_capture_visibility.emit(True, ev)
        ev.wait(timeout=0.5)

    # --- Lifecycle ---
    def start(self) -> None:
        """Start system tray, restore sticky notes, register hotkey, and start wake listener."""
        self.tray.show()
        self.sticky_manager.restore_all()
        self._start_hotkey_listener()

        if self.config.wake_word_enabled:
            self.voice_listener.start()

        # Show brief welcome overlay on startup
        self.overlay.show_overlay()
        if not self.config.has_api_key:
            self.overlay.set_state(WaveState.IDLE, "Set your Gemini API key to begin")
            self.overlay.set_response(
                "Hi, I'm Tuffy! Click the gear icon (⚙) to paste your free Gemini API key "
                "from aistudio.google.com/apikey — then just say 'Tuffy' anytime!"
            )
        else:
            self.overlay.set_state(WaveState.IDLE, f"Ready — say '{self.config.wake_word.title()}' or press {self.config.hotkey}")
            self.overlay.set_response(
                "Tuffy is active! Call out 'Tuffy' anytime to adjust brightness, open apps, "
                "find files, place sticky notes, or ask me to check your assignment or PPT design."
            )
            self.overlay.schedule_auto_hide(6.5)

    def shutdown(self) -> None:
        """Cleanly stop all background threads and exit."""
        self.tts.stop()
        self.audio_monitor.stop()
        self.voice_listener.stop()
        self._stop_hotkey_listener()
        self.app.quit()

    def _start_hotkey_listener(self) -> None:
        self._stop_hotkey_listener()
        try:
            from pynput import keyboard

            combo = _to_pynput_hotkey(self.config.hotkey)
            self._hotkey_listener = keyboard.GlobalHotKeys(
                {combo: lambda: self.sig_summon_voice.emit("")}
            )
            self._hotkey_listener.daemon = True
            self._hotkey_listener.start()
            logger.info("Registered global hotkey %s", combo)
        except Exception as exc:
            logger.debug("Global hotkey unavailable: %s", exc)
            self._hotkey_listener = None

    def _stop_hotkey_listener(self) -> None:
        if self._hotkey_listener is not None:
            try:
                self._hotkey_listener.stop()
            except Exception:
                pass
            self._hotkey_listener = None

    # --- Wake Word & Command Flow ---
    def _on_wake_word(self, match: WakeMatch) -> None:
        """Invoked from background wake thread when the user calls out 'Tuffy'."""
        self.sig_summon_voice.emit(match.trailing_command)

    def _handle_summon_on_main(self, chained_command: str) -> None:
        if chained_command.strip():
            self.handle_text_command(chained_command.strip())
        else:
            self.summon_interactive(speak_greeting=True)

    def summon_interactive(self, speak_greeting: bool = True) -> None:
        """Pop up the floating sound wave, say 'Yes, what can I do for you today?', and listen."""
        with self._busy_lock:
            if self._busy:
                self.overlay.show_overlay()
                return
            self._busy = True

        self.voice_listener.pause()
        self.tts.stop()

        def _worker() -> None:
            try:
                self.sig_clear_turn.emit()
                self.sig_show_overlay.emit()

                if speak_greeting:
                    greeting = self.personality.pick_wake_response()
                    self.sig_state.emit(WaveState.SPEAKING, "Tuffy")
                    self.sig_response.emit(greeting, [])
                    self.tts.speak(greeting)

                # Now actively listen to the user's command with live microphone waveform
                self.sig_state.emit(WaveState.LISTENING, "Listening...")
                self.audio_monitor.start()
                try:
                    transcript, err = self.voice_listener.listen_for_command()
                finally:
                    self.audio_monitor.stop()

                if not transcript:
                    self.sig_state.emit(WaveState.IDLE, "Ready")
                    if err:
                        self.sig_response.emit(err, [])
                    self.sig_auto_hide.emit()
                    return

                self._process_command_sync(transcript, force_vision=False)
            finally:
                with self._busy_lock:
                    self._busy = False
                if self.config.wake_word_enabled:
                    self.voice_listener.resume()

        threading.Thread(target=_worker, name="TuffyVoiceTurn", daemon=True).start()

    def handle_text_command(self, text: str, force_vision: bool = False) -> None:
        """Process a typed or chained voice command in a background worker thread."""
        cleaned = text.strip()
        if not cleaned:
            return
        with self._busy_lock:
            if self._busy:
                return
            self._busy = True

        self.voice_listener.pause()
        self.tts.stop()

        def _worker() -> None:
            try:
                self.sig_clear_turn.emit()
                self.sig_show_overlay.emit()
                self._process_command_sync(cleaned, force_vision=force_vision)
            finally:
                with self._busy_lock:
                    self._busy = False
                if self.config.wake_word_enabled:
                    self.voice_listener.resume()

        threading.Thread(target=_worker, name="TuffyTextTurn", daemon=True).start()

    def trigger_screen_review(self) -> None:
        """One-click screen commentary: look at the active tab/assignment/PPT and give feedback."""
        self.handle_text_command(
            "Look at what I'm currently working on on my screen. If it's an assignment or code, "
            "check whether it looks correct and point out any mistakes. If it's a PowerPoint slide "
            "or design, critique the layout, readability, and style with actionable tips.",
            force_vision=True,
        )

    def _process_command_sync(self, command_text: str, force_vision: bool = False) -> None:
        self.sig_transcript.emit(command_text)
        self.sig_state.emit(WaveState.THINKING, "Thinking...")

        def _on_status(status: str) -> None:
            if "screen" in status.lower():
                self.sig_state.emit(WaveState.VISION, status)
            else:
                self.sig_state.emit(WaveState.THINKING, status)

        reply = self.brain.ask(
            command_text,
            force_vision=force_vision,
            before_capture=self._before_screen_capture,
            after_capture=self._after_screen_capture,
            on_status=_on_status,
        )

        self.sig_response.emit(reply.text, reply.badges)

        if self.config.tts_enabled and reply.text:
            self.sig_state.emit(WaveState.SPEAKING, "Speaking...")
            self.tts.speak(reply.text)

        self.sig_state.emit(WaveState.IDLE, f"Say '{self.config.wake_word.title()}' anytime")
        self.sig_auto_hide.emit()

    # --- Settings, Sticky Notes, Misc ---
    def _on_overlay_dismissed(self) -> None:
        self.tts.stop()
        self.audio_monitor.stop()

    def _create_blank_sticky(self) -> None:
        self.sticky_store.create(
            title="To-Do",
            content="- [ ] ",
            due_label="Today",
            color="yellow",
        )

    def _set_wake_enabled(self, enabled: bool) -> None:
        self.config.wake_word_enabled = enabled
        self.config.save()
        self.tray.set_wake_checked(enabled)
        if enabled:
            self.voice_listener.start()
            self.voice_listener.resume()
        else:
            self.voice_listener.pause()

    def open_settings(self) -> None:
        self.overlay.cancel_auto_hide()
        dlg = SettingsDialog(self.config, parent=self.overlay)
        if dlg.exec():
            self.config = dlg.updated_config()
            self.config.save()
            self.brain.reconfigure(self.config)
            self.tts.configure(self.config.tts_voice, self.config.tts_rate, self.config.tts_enabled)
            self.voice_listener.update_wake_word(self.config.wake_word)
            self.tray.set_wake_checked(self.config.wake_word_enabled)
            self.overlay._auto_hide_seconds = self.config.auto_hide_seconds
            if self.config.wake_word_enabled:
                self.voice_listener.start()
                self.voice_listener.resume()
            else:
                self.voice_listener.pause()
            self._start_hotkey_listener()
            self.overlay.set_state(WaveState.IDLE, "Settings saved!")

"""Main Qt controller orchestrating Siri-style overlay, edge glow, barge-in wake word, adaptive learning, timers, and sticky notes."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

from tuffy.ai.brain import TuffyBrain
from tuffy.config import TuffyConfig
from tuffy.memory.learning import AdaptiveMemory
from tuffy.personality import Personality, WakeMatch
from tuffy.tools.com_utils import windows_com_context
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.tools.timers import TimerManager
from tuffy.ui.edge_glow import SiriEdgeGlowOverlay
from tuffy.ui.memory_dialog import MemoryDialog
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
    """Connects all Tuffy subsystems safely with true barge-in cancellation & Windows COM safety."""

    # Cross-thread signals (delivered strictly on the Qt GUI thread)
    sig_show_overlay = pyqtSignal()
    sig_hide_overlay = pyqtSignal()
    sig_state = pyqtSignal(int, object, str)  # turn_id, WaveState, status_text
    sig_audio_level = pyqtSignal(float)
    sig_transcript = pyqtSignal(int, str)  # turn_id, transcript
    sig_response = pyqtSignal(int, str, list)  # turn_id, text, badges
    sig_clear_turn = pyqtSignal(int)  # turn_id
    sig_auto_hide = pyqtSignal(int)  # turn_id
    sig_summon_voice = pyqtSignal(str)  # optional chained command
    sig_timer_done = pyqtSignal(str)  # timer label
    sig_capture_visibility = pyqtSignal(bool, object)  # visible, threading.Event

    def __init__(self, app: QApplication, config: TuffyConfig | None = None) -> None:
        super().__init__()
        self.app = app
        self.config = config or TuffyConfig.load()

        self.personality = Personality(self.config.wake_responses)
        self.memory = AdaptiveMemory()
        self.timers = TimerManager(on_timer_finished=lambda label: self.sig_timer_done.emit(label))
        self.sticky_store = StickyNoteStore()
        self.sticky_manager = StickyNoteManager(self.sticky_store)
        self.brain = TuffyBrain(
            self.config,
            self.sticky_store,
            memory=self.memory,
            timers=self.timers,
        )

        self.edge_glow = SiriEdgeGlowOverlay()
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

        # Turn-generation barge-in state (allows calling "Tuffy"/"Taffy" while thinking!)
        self._turn_lock = threading.Lock()
        self._turn_id: int = 0
        self._active_cancel: threading.Event | None = None
        self._hotkey_listener: Any = None
        self._overlay_was_visible_before_capture = False

        self._connect_signals()

    def _connect_signals(self) -> None:
        self.sig_show_overlay.connect(self.overlay.show_overlay)
        self.sig_hide_overlay.connect(self._hide_all_siri_ui)
        self.sig_state.connect(self._apply_state)
        self.sig_audio_level.connect(self.overlay.set_audio_level)
        self.sig_transcript.connect(self._apply_transcript)
        self.sig_response.connect(self._apply_response)
        self.sig_clear_turn.connect(self._apply_clear_turn)
        self.sig_auto_hide.connect(self._apply_auto_hide)
        self.sig_summon_voice.connect(self._handle_summon_on_main)
        self.sig_timer_done.connect(self._announce_timer_done)
        self.sig_capture_visibility.connect(self._handle_capture_visibility)

        # Overlay user actions
        self.overlay.mic_clicked.connect(lambda: self.summon_interactive(speak_greeting=False))
        self.overlay.vision_clicked.connect(self.trigger_screen_review)
        self.overlay.memory_clicked.connect(self.open_memory_dialog)
        self.overlay.text_submitted.connect(self.handle_text_command)
        self.overlay.settings_clicked.connect(self.open_settings)
        self.overlay.dismissed.connect(self._on_overlay_dismissed)

        # System tray actions
        self.tray.summon_requested.connect(lambda: self.summon_interactive(speak_greeting=True))
        self.tray.vision_requested.connect(self.trigger_screen_review)
        self.tray.memory_requested.connect(self.open_memory_dialog)
        self.tray.new_sticky_requested.connect(self._create_blank_sticky)
        self.tray.toggle_stickies_requested.connect(self.sticky_manager.toggle_all)
        self.tray.toggle_wake_requested.connect(self._set_wake_enabled)
        self.tray.settings_requested.connect(self.open_settings)
        self.tray.quit_requested.connect(self.shutdown)

    # --- Turn Generation & Barge-In Helpers ---
    def _begin_new_turn(self) -> tuple[int, threading.Event]:
        """Cancel any in-flight thinking/speaking turn cleanly and mint a new turn ID."""
        with self._turn_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._turn_id += 1
            cancel_ev = threading.Event()
            self._active_cancel = cancel_ev
            tid = self._turn_id

        self.tts.stop()
        self.audio_monitor.stop()
        return tid, cancel_ev

    def _is_current_turn(self, turn_id: int) -> bool:
        with self._turn_lock:
            return turn_id == self._turn_id

    # --- GUI Signal Handlers (guarded by turn_id to prevent stale race glitches) ---
    def _emit_audio_level(self, level: float) -> None:
        self.sig_audio_level.emit(level)

    def _apply_state(self, turn_id: int, state: WaveState, status_text: str) -> None:
        if turn_id != 0 and not self._is_current_turn(turn_id):
            return
        self.overlay.set_state(state, status_text)
        self.edge_glow.set_active_state(state, enabled=self.config.edge_glow_enabled)

    def _apply_transcript(self, turn_id: int, text: str) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.overlay.set_transcript(text)

    def _apply_response(self, turn_id: int, text: str, badges: list[str]) -> None:
        if turn_id != 0 and not self._is_current_turn(turn_id):
            return
        self.overlay.set_badges(badges)
        self.overlay.set_response(text)

    def _apply_clear_turn(self, turn_id: int) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.overlay.clear_turn()

    def _apply_auto_hide(self, turn_id: int) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.overlay.schedule_auto_hide()

    def _hide_all_siri_ui(self) -> None:
        self.edge_glow.force_hide()
        self.overlay.hide()

    def _handle_capture_visibility(self, visible: bool, done_event: threading.Event) -> None:
        try:
            if not visible:
                self._overlay_was_visible_before_capture = self.overlay.isVisible()
                self.edge_glow.force_hide()
                if self._overlay_was_visible_before_capture:
                    self.overlay.hide()
                self.app.processEvents()
            else:
                if self._overlay_was_visible_before_capture:
                    self.overlay.show()
                    self.overlay.raise_()
                self.edge_glow.set_active_state(self.overlay.waveform.state, enabled=self.config.edge_glow_enabled)
                self.app.processEvents()
        finally:
            done_event.set()

    def _before_screen_capture(self) -> None:
        ev = threading.Event()
        self.sig_capture_visibility.emit(False, ev)
        ev.wait(timeout=0.5)
        time.sleep(0.07)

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

        self.overlay.show_overlay()
        if not self.config.has_api_key:
            self.overlay.set_state(WaveState.IDLE, "Set your Gemini API key to begin")
            self.overlay.set_response(
                "Hi, I'm Tuffy! Click the gear icon (⚙) to paste your free Gemini API key "
                "from aistudio.google.com/apikey — then just say 'Tuffy' anytime!"
            )
        else:
            habits = self.memory.get_learned_habits_summary()
            n_hist = habits.get("total_interactions", 0)
            mem_note = f" ({n_hist} learned interactions)" if n_hist > 0 else ""
            self.overlay.set_state(
                WaveState.IDLE,
                f"Ready — say '{self.config.wake_word.title()}' or press {self.config.hotkey}{mem_note}",
            )
            self.overlay.set_response(
                "Tuffy is active! Call out 'Tuffy' anytime — even while I'm thinking — to run "
                "simple or multi-step commands, place sticky notes, or review your screen."
            )
            self.overlay.schedule_auto_hide(6.5)

    def shutdown(self) -> None:
        """Cleanly stop all background threads, timers, and exit."""
        self._begin_new_turn()
        self.timers.cancel_all()
        self.voice_listener.stop()
        self._stop_hotkey_listener()
        self.edge_glow.force_hide()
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

    # --- Wake Word, Barge-In & Command Flow ---
    def _on_wake_word(self, match: WakeMatch) -> None:
        """Invoked from background wake thread when the user calls out 'Tuffy' / 'Taffy'."""
        self.sig_summon_voice.emit(match.trailing_command)

    def _handle_summon_on_main(self, chained_command: str) -> None:
        if chained_command.strip():
            self.handle_text_command(chained_command.strip())
        else:
            self.summon_interactive(speak_greeting=True)

    def summon_interactive(self, speak_greeting: bool = True) -> None:
        """Interrupt any current thinking/speaking turn, pop up Siri-style wave, greet, and listen."""
        turn_id, cancel_ev = self._begin_new_turn()
        self.voice_listener.pause()

        def _worker() -> None:
            with windows_com_context():
                try:
                    self.sig_clear_turn.emit(turn_id)
                    self.sig_show_overlay.emit()

                    if speak_greeting:
                        greeting = self.personality.pick_wake_response()
                        self.sig_state.emit(turn_id, WaveState.SPEAKING, "Tuffy")
                        self.sig_response.emit(turn_id, greeting, [])
                        self.tts.speak(greeting)
                        if cancel_ev.is_set():
                            return

                    # Actively listen to the user's command with live microphone waveform
                    self.sig_state.emit(turn_id, WaveState.LISTENING, "Listening...")
                    self.audio_monitor.start()
                    try:
                        transcript, err = self.voice_listener.listen_for_command()
                    finally:
                        self.audio_monitor.stop()

                    if cancel_ev.is_set():
                        return

                    if not transcript:
                        self.sig_state.emit(turn_id, WaveState.IDLE, "Ready")
                        if err:
                            self.sig_response.emit(turn_id, err, [])
                        self.sig_auto_hide.emit(turn_id)
                        return

                    self._process_command_sync(turn_id, cancel_ev, transcript, force_vision=False)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name=f"TuffyVoiceTurn-{turn_id}", daemon=True).start()

    def handle_text_command(self, text: str, force_vision: bool = False) -> None:
        """Process a typed or chained voice command, interrupting any older turn cleanly."""
        cleaned = text.strip()
        if not cleaned:
            return
        turn_id, cancel_ev = self._begin_new_turn()

        def _worker() -> None:
            with windows_com_context():
                try:
                    self.sig_clear_turn.emit(turn_id)
                    self.sig_show_overlay.emit()
                    self._process_command_sync(turn_id, cancel_ev, cleaned, force_vision=force_vision)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name=f"TuffyTextTurn-{turn_id}", daemon=True).start()

    def trigger_screen_review(self) -> None:
        """One-click screen commentary: inspect the active tab/assignment/PPT and give feedback."""
        self.handle_text_command(
            "Look at what I'm currently working on on my screen. If it's an assignment or code, "
            "check whether it looks correct and point out any mistakes. If it's a PowerPoint slide "
            "or design, critique the layout, readability, and style with actionable tips.",
            force_vision=True,
        )

    def _process_command_sync(
        self,
        turn_id: int,
        cancel_ev: threading.Event,
        command_text: str,
        force_vision: bool = False,
    ) -> None:
        self.sig_transcript.emit(turn_id, command_text)
        self.sig_state.emit(turn_id, WaveState.THINKING, "Thinking...")

        # Keep wake-word listener ACTIVE while Tuffy is thinking so calling out
        # "Tuffy" / "Taffy" mid-thought immediately interrupts and responds back!
        if self.config.wake_word_enabled:
            self.voice_listener.resume()

        def _on_status(status: str) -> None:
            if cancel_ev.is_set():
                return
            if "screen" in status.lower():
                self.sig_state.emit(turn_id, WaveState.VISION, status)
            else:
                self.sig_state.emit(turn_id, WaveState.THINKING, status)

        reply = self.brain.ask(
            command_text,
            force_vision=force_vision,
            before_capture=self._before_screen_capture,
            after_capture=self._after_screen_capture,
            on_status=_on_status,
            cancel_event=cancel_ev,
        )

        if reply.cancelled or cancel_ev.is_set():
            return

        self.sig_response.emit(turn_id, reply.text, reply.badges)

        if self.config.tts_enabled and reply.text:
            # Pause wake listener briefly while speaking so Tuffy doesn't trigger on its own voice
            self.voice_listener.pause()
            self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
            self.tts.speak(reply.text)
            if cancel_ev.is_set():
                return
            if self.config.wake_word_enabled:
                self.voice_listener.resume()

        self.sig_state.emit(turn_id, WaveState.IDLE, f"Say '{self.config.wake_word.title()}' anytime")
        self.sig_auto_hide.emit(turn_id)

    def _announce_timer_done(self, label: str) -> None:
        """Pop up Tuffy and speak aloud when a countdown timer finishes."""
        turn_id, cancel_ev = self._begin_new_turn()
        msg = f"Time's up! Your '{label}' timer has finished."

        def _worker() -> None:
            with windows_com_context():
                self.voice_listener.pause()
                try:
                    self.sig_clear_turn.emit(turn_id)
                    self.sig_show_overlay.emit()
                    self.sig_state.emit(turn_id, WaveState.SPEAKING, "Timer finished!")
                    self.sig_response.emit(turn_id, msg, [f"Timer Done: {label}"])
                    self.tts.speak(msg)
                    if not cancel_ev.is_set():
                        self.sig_state.emit(turn_id, WaveState.IDLE, "Ready")
                        self.sig_auto_hide.emit(turn_id)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name="TuffyTimerAlert", daemon=True).start()

    # --- Settings, Memory Viewer, Sticky Notes ---
    def _on_overlay_dismissed(self) -> None:
        self._begin_new_turn()
        self.edge_glow.force_hide()
        if self.config.wake_word_enabled:
            self.voice_listener.resume()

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

    def open_memory_dialog(self) -> None:
        self.overlay.cancel_auto_hide()
        dlg = MemoryDialog(self.memory, parent=self.overlay)
        dlg.exec()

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
            if not self.config.edge_glow_enabled:
                self.edge_glow.force_hide()
            if self.config.wake_word_enabled:
                self.voice_listener.start()
                self.voice_listener.resume()
            else:
                self.voice_listener.pause()
            self._start_hotkey_listener()
            self.overlay.set_state(WaveState.IDLE, "Settings saved!")

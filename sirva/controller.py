"""Main Qt controller orchestrating Siri-style overlay, automatic follow-up replies, barge-in wake word, adaptive learning, timers, and sticky notes."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

from sirva.ai.brain import SirvaBrain
from sirva.config import SirvaConfig
from sirva.memory.learning import AdaptiveMemory
from sirva.personality import Personality, WakeMatch, is_conversation_end
from sirva.tools.com_utils import windows_com_context
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.tools.timers import TimerManager
from sirva.ui.edge_glow import SiriEdgeGlowOverlay
from sirva.ui.jarvis_hud import JarvisHudWindow
from sirva.ui.memory_dialog import MemoryDialog
from sirva.ui.settings_dialog import SettingsDialog
from sirva.ui.sticky_note import StickyNoteManager
from sirva.ui.tray import SirvaTray
from sirva.ui.waveform import WaveState
from sirva.voice.audio_monitor import AudioLevelMonitor
from sirva.voice.stt import VoiceListener
from sirva.voice.tts import SpeechEngine

logger = logging.getLogger(__name__)


MAX_FOLLOW_UP_TURNS = 12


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


class SirvaController(QObject):
    """Connects all Sirva subsystems safely with persistent multi-turn conversations, automatic follow-up listening, and barge-in."""

    # Cross-thread signals (delivered strictly on the Qt GUI thread)
    sig_show_overlay = pyqtSignal()
    sig_hide_overlay = pyqtSignal()
    sig_state = pyqtSignal(int, object, str)  # turn_id, WaveState, status_text
    sig_audio_level = pyqtSignal(float)
    sig_user_msg = pyqtSignal(int, str)  # turn_id, user_text
    sig_stream_text = pyqtSignal(int, str)  # turn_id, live streamed assistant text
    sig_sirva_msg = pyqtSignal(int, str, list)  # turn_id, assistant_text, badges
    sig_rich_card = pyqtSignal(int, object)  # turn_id, rich_card dict | None
    sig_wake_notice = pyqtSignal(int, str)  # turn_id, greeting (non-destructive!)
    sig_auto_hide = pyqtSignal(int)  # turn_id
    sig_summon_voice = pyqtSignal(str)  # optional chained command
    sig_timer_done = pyqtSignal(str)  # timer label
    sig_capture_visibility = pyqtSignal(bool, object)  # visible, threading.Event
    sig_jarvis_hud = pyqtSignal(bool)  # True = open JARVIS HUD, False = close

    def __init__(
        self,
        app: QApplication,
        config: SirvaConfig | None = None,
        launched_at_startup: bool = False,
    ) -> None:
        super().__init__()
        self.app = app
        self.config = config or SirvaConfig.load()
        self._launched_at_startup = launched_at_startup

        self.personality = Personality(self.config.wake_responses)
        self.memory = AdaptiveMemory()
        self.timers = TimerManager(on_timer_finished=lambda label: self.sig_timer_done.emit(label))
        self.sticky_store = StickyNoteStore()
        self.sticky_manager = StickyNoteManager(self.sticky_store)

        from sirva.memory.cloud_sync import CloudSyncManager

        self.cloud_sync = CloudSyncManager(
            self.memory,
            self.sticky_store,
            enabled=self.config.cloud_sync_enabled,
            sync_dir=self.config.cloud_sync_dir,
            backend_url=self.config.backend_url,
            sync_user_id=self.config.cloud_sync_user_id,
            sync_secret=self.config.cloud_sync_secret,
        )
        self.brain = SirvaBrain(
            self.config,
            self.sticky_store,
            memory=self.memory,
            timers=self.timers,
            cloud_sync=self.cloud_sync,
        )
        self.cloud_sync.conversation_store = self.brain.conversation_store

        self.edge_glow = SiriEdgeGlowOverlay()
        self.jarvis_hud = JarvisHudWindow()
        self.tray = SirvaTray(
            wake_enabled=self.config.wake_word_enabled,
            startup_enabled=self.config.run_on_startup,
        )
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
            post_speech_silence=self.config.post_speech_silence,
            on_wake=self._on_wake_word,
            on_level=self._emit_audio_level,
            on_error=lambda err: logger.warning("VoiceListener: %s", err),
        )
        self.voice_listener.set_cloud_audio_transcriber(self.brain.transcribe_audio_pcm)
        self._last_voice_raw_text: str = ""

        self._turn_lock = threading.Lock()
        self._turn_id: int = 0
        self._active_cancel: threading.Event | None = None
        self._hotkey_listener: Any = None
        self._jarvis_hud_was_visible_before_capture = False

        self._connect_signals()

    def _connect_signals(self) -> None:
        self.sig_show_overlay.connect(self.jarvis_hud.show_hud)
        self.sig_hide_overlay.connect(self._hide_all_siri_ui)
        self.sig_state.connect(self._apply_state)
        self.sig_audio_level.connect(self.jarvis_hud.set_audio_level)
        self.sig_user_msg.connect(self._apply_user_msg)
        self.sig_stream_text.connect(self._apply_stream_text)
        self.sig_sirva_msg.connect(self._apply_sirva_msg)
        self.sig_rich_card.connect(self._apply_rich_card)
        self.sig_wake_notice.connect(self._apply_wake_notice)
        self.sig_auto_hide.connect(self._apply_auto_hide)
        self.sig_summon_voice.connect(self._handle_summon_on_main)
        self.sig_timer_done.connect(self._announce_timer_done)
        self.sig_capture_visibility.connect(self._handle_capture_visibility)
        self.sig_jarvis_hud.connect(self._apply_jarvis_hud)

        # Primary JARVIS Holographic HUD actions
        self.jarvis_hud.mic_clicked.connect(lambda: self.summon_interactive(speak_greeting=False))
        self.jarvis_hud.vision_clicked.connect(self.trigger_screen_review)
        self.jarvis_hud.memory_clicked.connect(self.open_memory_dialog)
        self.jarvis_hud.new_chat_clicked.connect(self.start_new_conversation)
        self.jarvis_hud.settings_clicked.connect(self.open_settings)
        self.jarvis_hud.command_submitted.connect(self.handle_text_command)
        self.jarvis_hud.closed.connect(self._on_overlay_dismissed)

        # System tray actions
        self.tray.summon_requested.connect(lambda: self.summon_interactive(speak_greeting=True))
        self.tray.hud_requested.connect(self.toggle_jarvis_hud)
        self.tray.vision_requested.connect(self.trigger_screen_review)
        self.tray.new_chat_requested.connect(self.start_new_conversation)
        self.tray.memory_requested.connect(self.open_memory_dialog)
        self.tray.new_sticky_requested.connect(self._create_blank_sticky)
        self.tray.toggle_stickies_requested.connect(self.sticky_manager.toggle_all)
        self.tray.toggle_wake_requested.connect(self._set_wake_enabled)
        self.tray.toggle_startup_requested.connect(self._set_startup_enabled)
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
        self.voice_listener.cancel_command_listen()
        self.audio_monitor.stop()
        return tid, cancel_ev

    def _is_current_turn(self, turn_id: int) -> bool:
        with self._turn_lock:
            return turn_id == self._turn_id

    # --- GUI Signal Handlers (guarded by turn_id to prevent stale race glitches) ---
    def toggle_jarvis_hud(self) -> None:
        if self.jarvis_hud.isVisible():
            self.jarvis_hud.hide_hud()
        else:
            self.jarvis_hud.show_hud()

    def _apply_jarvis_hud(self, enabled: bool) -> None:
        if enabled:
            self.jarvis_hud.show_hud()
        else:
            self.jarvis_hud.hide_hud()

    def _emit_audio_level(self, level: float) -> None:
        self.sig_audio_level.emit(level)

    def _apply_state(self, turn_id: int, state: WaveState, status_text: str) -> None:
        if turn_id != 0 and not self._is_current_turn(turn_id):
            return
        self.jarvis_hud.set_state(state, status_text)
        self.edge_glow.set_active_state(state, enabled=self.config.edge_glow_enabled)

    def _apply_user_msg(self, turn_id: int, text: str) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.jarvis_hud.append_user_message(text)

    def _apply_stream_text(self, turn_id: int, text: str) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.jarvis_hud.update_streaming_assistant_message(text)

    def _apply_sirva_msg(self, turn_id: int, text: str, badges: list[str]) -> None:
        if turn_id != 0 and not self._is_current_turn(turn_id):
            return
        if badges:
            self.jarvis_hud.set_badges(badges)
        self.jarvis_hud.append_assistant_message(text)

    def _apply_rich_card(self, turn_id: int, card: object) -> None:
        if turn_id != 0 and not self._is_current_turn(turn_id):
            return
        # Rich card info is already reflected in the JARVIS HUD conversation feed and telemetry panels.

    def _apply_wake_notice(self, turn_id: int, greeting: str) -> None:
        """Show wake greeting WITHOUT erasing any ongoing conversation on screen."""
        if not self._is_current_turn(turn_id):
            return
        if not self.jarvis_hud.has_messages:
            self.jarvis_hud.set_feed_text(greeting)

    def _apply_auto_hide(self, turn_id: int) -> None:
        # Keep the JARVIS Command Deck open on desktop until the operator closes it (Esc / ✕ / "close hud").
        return

    def _hide_all_siri_ui(self) -> None:
        self.edge_glow.force_hide()
        self.jarvis_hud.hide_hud()

    def _handle_capture_visibility(self, visible: bool, done_event: threading.Event) -> None:
        try:
            if not visible:
                self._jarvis_hud_was_visible_before_capture = self.jarvis_hud.isVisible()
                self.edge_glow.force_hide()
                if self._jarvis_hud_was_visible_before_capture:
                    self.jarvis_hud.hide()
                self.app.processEvents()
            else:
                if self._jarvis_hud_was_visible_before_capture:
                    self.jarvis_hud.show()
                    self.jarvis_hud.raise_()
                    self.jarvis_hud.ensure_timers_running()
                self.edge_glow.set_active_state(self.jarvis_hud.state, enabled=self.config.edge_glow_enabled)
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

    def _before_typing_into_app(self) -> None:
        """Briefly release focus from Sirva so keystrokes go straight into Word/PPT/Excel/OneNote."""
        ev = threading.Event()
        self.sig_capture_visibility.emit(False, ev)
        ev.wait(timeout=0.4)
        time.sleep(0.12)
        ev2 = threading.Event()
        self.sig_capture_visibility.emit(True, ev2)
        ev2.wait(timeout=0.4)

    # --- Lifecycle ---
    def start(self) -> None:
        self.tray.show()
        self.sticky_manager.restore_all()
        self._start_hotkey_listener()

        # Automatically register/update Windows startup so Sirva launches every time the laptop turns on
        from sirva.tools.startup import sync_startup_registration

        sync_startup_registration(self.config.run_on_startup)

        # Pre-warm cached wake greetings & short replies (<30ms reply!) + Windows apps index in background
        quick_phrases = list(self.config.wake_responses) + [
            "Done!",
            "Got it!",
            "You're welcome! Just call out 'Sirva' anytime.",
        ]
        self.tts.prewarm_phrases(quick_phrases)
        from sirva.tools.apps import index_all_windows_start_apps
        from sirva.tools.files import refresh_quick_file_index

        threading.Thread(target=index_all_windows_start_apps, name="SirvaAppIndexWarm", daemon=True).start()
        threading.Thread(target=refresh_quick_file_index, name="SirvaFileIndexWarm", daemon=True).start()

        # Non-blocking background Google Drive / Cloud sync + Cloudflare edge TLS pre-warm!
        self.cloud_sync.schedule_background_sync(delay_sec=2.0)
        self.brain.prewarm_cloud_connection()

        if self.config.wake_word_enabled:
            self.voice_listener.start()

        # Previous session (if any) was automatically archived into long-term conversation memory
        # so launching SIRVA always starts on a clean fresh conversation while remembering past chats!
        saved_chats = self.brain.list_archived_conversations(limit=40)

        # When Windows auto-starts Sirva at login, stay unobtrusive in the tray ready to hear "Sirva"
        if self._launched_at_startup:
            self.tray.notify(
                "Sirva is active",
                f"Running in the background — say '{self.config.wake_word.title()}' or press {self.config.hotkey} anytime!",
            )
            return

        self.jarvis_hud.show_hud()
        if not self.config.has_ai_access:
            self.jarvis_hud.set_state(
                WaveState.IDLE,
                f"INSTANT MODE — SAY '{self.config.wake_word.upper()}' OR CLICK ARC-REACTOR",
            )
            if not self.jarvis_hud.has_messages:
                self.jarvis_hud.set_feed_text(
                    "J.A.R.V.I.S. // Sirva OS online (created by Vivencio Michael Araneta). "
                    "Say 'Sirva' or click the Arc-Reactor Core to begin."
                )
        else:
            habits = self.memory.get_learned_habits_summary()
            n_hist = habits.get("total_interactions", 0)
            mem_note = f" • {n_hist} LEARNED" if n_hist > 0 else ""
            arch_note = f" • {len(saved_chats)} SAVED CHATS" if saved_chats else ""
            self.jarvis_hud.set_state(
                WaveState.IDLE,
                f"ALL SYSTEMS NOMINAL — SAY '{self.config.wake_word.upper()}' OR CLICK CORE{mem_note}{arch_note}",
            )
            if not self.jarvis_hud.has_messages:
                self.jarvis_hud.set_feed_text(
                    "At your service. New conversation ready — previous chats are saved in memory."
                )

    def shutdown(self) -> None:
        self._begin_new_turn()
        self.brain.archive_and_start_new_conversation()
        self.timers.cancel_all()
        self.voice_listener.stop()
        self._stop_hotkey_listener()
        self.edge_glow.force_hide()
        self.jarvis_hud.hide_hud()
        if self.cloud_sync.enabled and self.cloud_sync.can_sync():
            try:
                self.cloud_sync.sync_now(background=True)
            except Exception:
                pass
        self.app.quit()

    def start_new_conversation(self) -> None:
        """Archive the current conversation into memory and initialize a fresh session."""
        self._begin_new_turn()
        archived = self.brain.archive_and_start_new_conversation()
        if archived is not None:
            self.cloud_sync.schedule_background_sync(delay_sec=1.5)
        self.jarvis_hud.reset_conversation()
        self.jarvis_hud.show_hud()
        status_txt = (
            "PREVIOUS CHAT SAVED TO MEMORY • FRESH SESSION"
            if archived is not None
            else "FRESH SESSION INITIALIZED"
        )
        self.jarvis_hud.set_state(WaveState.IDLE, status_txt)
        if self.config.wake_word_enabled:
            self.voice_listener.resume()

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

    # --- Wake Word, Barge-In, Multi-Turn Continuity & Automatic Follow-Up ---
    def _on_wake_word(self, match: WakeMatch) -> None:
        self.sig_summon_voice.emit(match.trailing_command)

    def _handle_summon_on_main(self, chained_command: str) -> None:
        if chained_command.strip():
            self.handle_text_command(chained_command.strip())
        else:
            self.summon_interactive(speak_greeting=True)

    def summon_interactive(self, speak_greeting: bool = True) -> None:
        """Wake Sirva, keep existing conversation intact, greet naturally, and listen."""
        turn_id, cancel_ev = self._begin_new_turn()
        self.voice_listener.pause()
        self.brain.prewarm_cloud_connection()

        def _worker() -> None:
            with windows_com_context():
                try:
                    self.sig_show_overlay.emit()

                    if speak_greeting:
                        greeting = self.personality.pick_wake_response()
                        self.sig_state.emit(turn_id, WaveState.SPEAKING, greeting)
                        self.sig_wake_notice.emit(turn_id, greeting)
                        self.tts.speak(greeting)
                        if self.config.tts_enabled and not cancel_ev.is_set():
                            time.sleep(0.14)
                        if cancel_ev.is_set():
                            return

                    def _emit_live_partial(partial_text: str) -> None:
                        if not cancel_ev.is_set() and partial_text:
                            snippet = partial_text[-68:] if len(partial_text) > 68 else partial_text
                            self.sig_state.emit(turn_id, WaveState.LISTENING, f"“{snippet}”")

                    # Actively listen via the single unified DSP stream (Siri-style live words + waveform!)
                    self.sig_state.emit(turn_id, WaveState.LISTENING, "Listening...")
                    transcript, err = self.voice_listener.listen_for_command(
                        on_partial=_emit_live_partial,
                        on_processing=lambda: (
                            not cancel_ev.is_set()
                            and self.sig_state.emit(turn_id, WaveState.THINKING, "Transcribing audio...")
                        ),
                    )

                    if cancel_ev.is_set():
                        return

                    if not transcript:
                        self.sig_state.emit(turn_id, WaveState.IDLE, err or "Ready")
                        self.sig_auto_hide.emit(turn_id)
                        return

                    # If the user said "SIRVA" (or ASR heard "sarah" / "sara" / "sierra"), show clean "SIRVA"
                    wake_hit = self.voice_listener.detector.match(transcript)
                    if wake_hit.triggered:
                        if wake_hit.trailing_command:
                            transcript = wake_hit.trailing_command
                        else:
                            self.sig_user_msg.emit(turn_id, "SIRVA")
                            reply_text = self.personality.pick_wake_response()
                            self.sig_sirva_msg.emit(turn_id, reply_text, ["🎙️ SIRVA Wake"])
                            if self.config.tts_enabled:
                                self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                                self.tts.speak(reply_text)
                                if not cancel_ev.is_set():
                                    time.sleep(0.14)
                            if cancel_ev.is_set():
                                return
                            # Immediately listen for the user's actual request!
                            self.sig_state.emit(turn_id, WaveState.LISTENING, "Listening...")
                            follow_txt, _ferr = self.voice_listener.listen_for_command(
                                on_partial=_emit_live_partial,
                                on_processing=lambda: (
                                    not cancel_ev.is_set()
                                    and self.sig_state.emit(turn_id, WaveState.THINKING, "Transcribing audio...")
                                ),
                            )
                            if cancel_ev.is_set() or not follow_txt:
                                self.sig_state.emit(turn_id, WaveState.IDLE, f"SAY '{self.config.wake_word.upper()}' ANYTIME")
                                return
                            transcript = follow_txt

                    spoken_corr = self._extract_user_correction(transcript)
                    if spoken_corr and self._last_voice_raw_text:
                        if self.voice_listener.dataset_collector.save_correction(
                            self._last_voice_raw_text,
                            spoken_corr,
                        ):
                            self.sig_sirva_msg.emit(
                                turn_id,
                                f"Got it — saved voice dataset correction: “{spoken_corr}”. Running it now!",
                                ["🎙️ Learned Voice Correction"],
                            )
                            transcript = spoken_corr
                        self._last_voice_raw_text = ""
                    else:
                        self._last_voice_raw_text = self.voice_listener.last_raw_transcript or transcript

                    self._run_conversation_chain(turn_id, cancel_ev, transcript, force_vision=False)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name=f"SirvaVoiceTurn-{turn_id}", daemon=True).start()

    @staticmethod
    def _extract_user_correction(text: str) -> str:
        """Detect phrases like 'I said open youtube' or 'no, I meant check battery'."""
        import re as _re

        m = _re.match(
            r"^(?:no[, ]+)?(?:actually[, ]+)?(?:i\s+(?:said|meant)|not\s+that[, ]+i\s+(?:said|meant))[:,\s]+[\"']?(.+?)[\"']?$",
            (text or "").strip(),
            _re.I,
        )
        return m.group(1).strip() if m else ""

    def handle_text_command(self, text: str, force_vision: bool = False) -> None:
        """Process a typed or chained voice command inside the ongoing conversation (never resets)."""
        cleaned = text.strip()
        if not cleaned:
            return
        turn_id, cancel_ev = self._begin_new_turn()

        def _worker() -> None:
            with windows_com_context():
                try:
                    self.sig_show_overlay.emit()
                    target_text = cleaned
                    corrected = self._extract_user_correction(cleaned)
                    if corrected and self._last_voice_raw_text:
                        saved = self.voice_listener.dataset_collector.save_correction(
                            self._last_voice_raw_text,
                            corrected,
                        )
                        self._last_voice_raw_text = ""
                        if saved:
                            self.sig_sirva_msg.emit(
                                turn_id,
                                f"Got it — saved voice dataset correction: “{corrected}”. Running it now!",
                                ["🎙️ Learned Voice Correction"],
                            )
                            target_text = corrected
                    self._run_conversation_chain(turn_id, cancel_ev, target_text, force_vision=force_vision)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name=f"SirvaTextTurn-{turn_id}", daemon=True).start()

    def trigger_screen_review(self) -> None:
        self.handle_text_command(
            "Look at what I'm currently working on on my screen. If it's an assignment or code, "
            "check whether it looks correct and point out any mistakes. If it's a PowerPoint slide "
            "or design, critique the layout, readability, and style with actionable tips.",
            force_vision=True,
        )

    @staticmethod
    def _is_new_chat_request(text: str) -> bool:
        import re as _re

        cleaned = _re.sub(r"[^a-z0-9\s]", "", (text or "").lower()).strip()
        return bool(
            _re.match(
                r"^(?:please\s+)?(?:start\s+(?:a\s+)?new\s+(?:conversation|chat|session)|"
                r"new\s+(?:conversation|chat)|clear\s+(?:this\s+|the\s+)?(?:conversation|chat)|"
                r"reset\s+(?:this\s+|the\s+)?(?:conversation|chat))$",
                cleaned,
            )
        )

    def _run_conversation_chain(
        self,
        turn_id: int,
        cancel_ev: threading.Event,
        initial_text: str,
        force_vision: bool = False,
    ) -> None:
        """Run a user command and automatically stay listening whenever Sirva asks a follow-up question."""
        current_text = initial_text
        current_force_vision = force_vision

        if self._is_new_chat_request(current_text):
            self.brain.clear_history()
            # Trigger UI reset cleanly via Qt GUI thread without spawning a stale turn
            from PyQt6.QtCore import QTimer

            QTimer.singleShot(0, self.jarvis_hud.reset_conversation)
            msg = "Fresh conversation started! What would you like to talk about?"
            self.sig_sirva_msg.emit(turn_id, msg, ["✨ New Session"])
            if self.config.tts_enabled:
                self.voice_listener.pause()
                self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                self.tts.speak(msg)
            self.sig_state.emit(turn_id, WaveState.IDLE, f"Say '{self.config.wake_word.title()}' anytime")
            return

        for follow_step in range(MAX_FOLLOW_UP_TURNS + 1):
            if cancel_ev.is_set():
                return

            self.sig_user_msg.emit(turn_id, current_text)
            self.sig_state.emit(turn_id, WaveState.THINKING, "Thinking...")

            # Keep wake-word listener ACTIVE while SIRVA is thinking so calling "SIRVA"
            # interrupts immediately!
            if self.config.wake_word_enabled:
                self.voice_listener.resume()

            def _on_status(status: str) -> None:
                if cancel_ev.is_set():
                    return
                if "screen" in status.lower():
                    self.sig_state.emit(turn_id, WaveState.VISION, status)
                else:
                    self.sig_state.emit(turn_id, WaveState.THINKING, status)

            speech_session = self.tts.start_streaming_session() if self.config.tts_enabled else None
            stream_spoke = False

            def _on_stream_text(live_text: str) -> None:
                if not cancel_ev.is_set():
                    self.sig_stream_text.emit(turn_id, live_text)

            def _on_stream_sentence(sentence: str) -> None:
                nonlocal stream_spoke
                if cancel_ev.is_set() or speech_session is None:
                    return
                if not stream_spoke:
                    stream_spoke = True
                    self.voice_listener.pause()
                    self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                speech_session.push_sentence(sentence)

            reply = self.brain.ask(
                current_text,
                force_vision=current_force_vision,
                before_capture=self._before_screen_capture,
                after_capture=self._after_screen_capture,
                before_type=self._before_typing_into_app,
                on_jarvis_hud=lambda en: self.sig_jarvis_hud.emit(bool(en)),
                jarvis_mode=self.jarvis_hud.isVisible(),
                on_status=_on_status,
                on_stream_text=_on_stream_text,
                on_stream_sentence=_on_stream_sentence,
                cancel_event=cancel_ev,
                voice_profile=getattr(self.voice_listener, "last_voice_profile", None),
                accent_hint=getattr(self.voice_listener, "last_accent_hint", ""),
            )

            if reply.cancelled or cancel_ev.is_set():
                if speech_session is not None:
                    speech_session.abort()
                return

            self.sig_rich_card.emit(turn_id, reply.rich_card)
            self.sig_sirva_msg.emit(turn_id, reply.text, reply.badges)

            if self.config.tts_enabled and reply.text:
                if speech_session is not None and speech_session.spoken_any:
                    self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                    speech_session.finish_and_wait()
                else:
                    self.voice_listener.pause()
                    self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                    if speech_session is not None:
                        speech_session.abort()
                    self.tts.speak(reply.text)
                if cancel_ev.is_set():
                    return
            else:
                self.sig_state.emit(turn_id, WaveState.IDLE, f"Say '{self.config.wake_word.title()}' anytime")
                if speech_session is not None:
                    speech_session.abort()

            # If Sirva asked a follow-up question ("Do you want me to open this?" or conversational prompt),
            # automatically listen for the user's answer right away for smooth back-and-forth dialogue!
            if (
                reply.expects_reply
                and follow_step < MAX_FOLLOW_UP_TURNS
                and self.voice_listener.is_available
                and not cancel_ev.is_set()
            ):
                self.voice_listener.pause()
                if self.config.tts_enabled:
                    time.sleep(0.20)
                self.sig_state.emit(turn_id, WaveState.LISTENING, "Listening...")
                follow_up, _err = self.voice_listener.listen_for_command(
                    initial_timeout=5.0,
                    on_partial=lambda p: (
                        not cancel_ev.is_set()
                        and p
                        and self.sig_state.emit(turn_id, WaveState.LISTENING, f"“{p[-68:]}”")
                    ),
                    on_processing=lambda: (
                        not cancel_ev.is_set()
                        and self.sig_state.emit(turn_id, WaveState.THINKING, "Transcribing audio...")
                    ),
                )

                if cancel_ev.is_set():
                    return

                if not follow_up:
                    # User stayed silent — leave Sirva's message cleanly on screen and wait
                    break

                if is_conversation_end(follow_up):
                    closing = "Alright — I'm right here whenever you want to pick this back up!"
                    self.sig_user_msg.emit(turn_id, follow_up)
                    self.sig_sirva_msg.emit(turn_id, closing, [])
                    if self.config.tts_enabled:
                        self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                        self.tts.speak(closing)
                    break

                # Strip accidental leading "Sirva" if user said "Sirva, yes open it" during follow-up
                wake_m = self.voice_listener.detector.match(follow_up)
                if wake_m.triggered and wake_m.trailing_command:
                    follow_up = wake_m.trailing_command

                current_text = follow_up
                current_force_vision = False
                continue

            break

        if not cancel_ev.is_set():
            self.sig_state.emit(turn_id, WaveState.IDLE, f"Say '{self.config.wake_word.title()}' anytime")
            self.sig_auto_hide.emit(turn_id)

    def _announce_timer_done(self, label: str) -> None:
        turn_id, cancel_ev = self._begin_new_turn()
        msg = f"Time's up! Your '{label}' timer has finished."

        def _worker() -> None:
            with windows_com_context():
                self.voice_listener.pause()
                try:
                    self.sig_show_overlay.emit()
                    self.sig_state.emit(turn_id, WaveState.SPEAKING, "Timer finished!")
                    self.sig_sirva_msg.emit(turn_id, msg, [f"Timer Done: {label}"])
                    self.tts.speak(msg)
                    if not cancel_ev.is_set():
                        self.sig_state.emit(turn_id, WaveState.IDLE, "Ready")
                        self.sig_auto_hide.emit(turn_id)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name="SirvaTimerAlert", daemon=True).start()

    # --- Settings, Memory Viewer, Sticky Notes ---
    def _on_overlay_dismissed(self) -> None:
        """When SIRVA closes, save the previous conversation into memory and reset to a fresh chat."""
        self._begin_new_turn()
        archived = self.brain.archive_and_start_new_conversation()
        if archived is not None:
            self.cloud_sync.schedule_background_sync(delay_sec=1.5)
        self.jarvis_hud.reset_conversation()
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

    def _set_startup_enabled(self, enabled: bool) -> None:
        from sirva.tools.startup import sync_startup_registration

        self.config.run_on_startup = enabled
        self.config.save()
        self.tray.set_startup_checked(enabled)
        sync_startup_registration(enabled)

    def open_memory_dialog(self) -> None:
        dlg = MemoryDialog(self.memory, voice_listener=self.voice_listener, brain=self.brain, parent=self.jarvis_hud)
        dlg.exec()

    def open_settings(self) -> None:
        from sirva.tools.startup import sync_startup_registration

        dlg = SettingsDialog(self.config, parent=self.jarvis_hud)
        if dlg.exec():
            self.config = dlg.updated_config()
            self.config.save()
            sync_startup_registration(self.config.run_on_startup)
            self.tray.set_startup_checked(self.config.run_on_startup)
            self.cloud_sync.configure(
                self.config.cloud_sync_enabled,
                self.config.cloud_sync_dir,
                backend_url=self.config.backend_url,
                sync_user_id=self.config.cloud_sync_user_id,
                sync_secret=self.config.cloud_sync_secret,
            )
            if self.config.cloud_sync_enabled:
                self.cloud_sync.schedule_background_sync(delay_sec=0.5)
            self.brain.reconfigure(self.config)
            self.tts.configure(self.config.tts_voice, self.config.tts_rate, self.config.tts_enabled)
            self.tts.prewarm_phrases(self.config.wake_responses)
            self.voice_listener.update_wake_word(self.config.wake_word)
            self.voice_listener.set_sensitivity(self.config.energy_threshold)
            self.voice_listener.set_post_speech_silence(self.config.post_speech_silence)
            self.voice_listener.set_device(self.config.mic_device_index)
            self.tray.set_wake_checked(self.config.wake_word_enabled)
            if not self.config.edge_glow_enabled:
                self.edge_glow.force_hide()
            if self.config.wake_word_enabled:
                self.voice_listener.start()
                self.voice_listener.resume()
            else:
                self.voice_listener.pause()
            self._start_hotkey_listener()
            self.jarvis_hud.set_state(WaveState.IDLE, "SETTINGS SAVED")

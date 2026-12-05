"""Main Qt controller orchestrating Siri-style overlay, automatic follow-up replies, barge-in wake word, adaptive learning, timers, and sticky notes."""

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
from tuffy.personality import Personality, WakeMatch, is_conversation_end
from tuffy.tools.com_utils import windows_com_context
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.tools.timers import TimerManager
from tuffy.ui.edge_glow import SiriEdgeGlowOverlay
from tuffy.ui.jarvis_hud import JarvisHudWindow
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


MAX_FOLLOW_UP_TURNS = 4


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
    """Connects all Tuffy subsystems safely with persistent multi-turn conversations, automatic follow-up listening, and barge-in."""

    # Cross-thread signals (delivered strictly on the Qt GUI thread)
    sig_show_overlay = pyqtSignal()
    sig_hide_overlay = pyqtSignal()
    sig_state = pyqtSignal(int, object, str)  # turn_id, WaveState, status_text
    sig_audio_level = pyqtSignal(float)
    sig_user_msg = pyqtSignal(int, str)  # turn_id, user_text
    sig_stream_text = pyqtSignal(int, str)  # turn_id, live streamed assistant text
    sig_tuffy_msg = pyqtSignal(int, str, list)  # turn_id, assistant_text, badges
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
        config: TuffyConfig | None = None,
        launched_at_startup: bool = False,
    ) -> None:
        super().__init__()
        self.app = app
        self.config = config or TuffyConfig.load()
        self._launched_at_startup = launched_at_startup

        self.personality = Personality(self.config.wake_responses)
        self.memory = AdaptiveMemory()
        self.timers = TimerManager(on_timer_finished=lambda label: self.sig_timer_done.emit(label))
        self.sticky_store = StickyNoteStore()
        self.sticky_manager = StickyNoteManager(self.sticky_store)

        from tuffy.memory.cloud_sync import CloudSyncManager

        self.cloud_sync = CloudSyncManager(
            self.memory,
            self.sticky_store,
            enabled=self.config.cloud_sync_enabled,
            sync_dir=self.config.cloud_sync_dir,
        )
        self.brain = TuffyBrain(
            self.config,
            self.sticky_store,
            memory=self.memory,
            timers=self.timers,
            cloud_sync=self.cloud_sync,
        )

        self.edge_glow = SiriEdgeGlowOverlay()
        self.overlay = TuffyOverlay(auto_hide_seconds=self.config.auto_hide_seconds)
        self.jarvis_hud = JarvisHudWindow()
        self.tray = TuffyTray(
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

        self._turn_lock = threading.Lock()
        self._turn_id: int = 0
        self._active_cancel: threading.Event | None = None
        self._hotkey_listener: Any = None
        self._overlay_was_visible_before_capture = False
        self._jarvis_hud_was_visible_before_capture = False

        self._connect_signals()

    def _connect_signals(self) -> None:
        self.sig_show_overlay.connect(self.overlay.show_overlay)
        self.sig_hide_overlay.connect(self._hide_all_siri_ui)
        self.sig_state.connect(self._apply_state)
        self.sig_audio_level.connect(self.overlay.set_audio_level)
        self.sig_audio_level.connect(self.jarvis_hud.set_audio_level)
        self.sig_user_msg.connect(self._apply_user_msg)
        self.sig_stream_text.connect(self._apply_stream_text)
        self.sig_tuffy_msg.connect(self._apply_tuffy_msg)
        self.sig_rich_card.connect(self._apply_rich_card)
        self.sig_wake_notice.connect(self._apply_wake_notice)
        self.sig_auto_hide.connect(self._apply_auto_hide)
        self.sig_summon_voice.connect(self._handle_summon_on_main)
        self.sig_timer_done.connect(self._announce_timer_done)
        self.sig_capture_visibility.connect(self._handle_capture_visibility)
        self.sig_jarvis_hud.connect(self._apply_jarvis_hud)

        # Overlay user actions
        self.overlay.mic_clicked.connect(lambda: self.summon_interactive(speak_greeting=False))
        self.overlay.vision_clicked.connect(self.trigger_screen_review)
        self.overlay.hud_clicked.connect(self.toggle_jarvis_hud)
        self.overlay.memory_clicked.connect(self.open_memory_dialog)
        self.overlay.new_chat_clicked.connect(self.start_new_conversation)
        self.overlay.text_submitted.connect(self.handle_text_command)
        self.overlay.settings_clicked.connect(self.open_settings)
        self.overlay.dismissed.connect(self._on_overlay_dismissed)

        # JARVIS Holographic HUD actions
        self.jarvis_hud.mic_clicked.connect(lambda: self.summon_interactive(speak_greeting=False))
        self.jarvis_hud.vision_clicked.connect(self.trigger_screen_review)
        self.jarvis_hud.command_submitted.connect(self.handle_text_command)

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
        self.overlay.set_state(state, status_text)
        self.jarvis_hud.set_state(state, status_text)
        self.edge_glow.set_active_state(state, enabled=self.config.edge_glow_enabled)

    def _apply_user_msg(self, turn_id: int, text: str) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.overlay.append_user_message(text)
        self.jarvis_hud.set_feed_text(f"You: “{text}”")

    def _apply_stream_text(self, turn_id: int, text: str) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.overlay.update_streaming_assistant_message(text)
        self.jarvis_hud.set_feed_text(text)

    def _apply_tuffy_msg(self, turn_id: int, text: str, badges: list[str]) -> None:
        if turn_id != 0 and not self._is_current_turn(turn_id):
            return
        if badges:
            self.overlay.set_badges(badges)
        self.overlay.append_assistant_message(text)
        self.jarvis_hud.set_feed_text(text)

    def _apply_rich_card(self, turn_id: int, card: object) -> None:
        if turn_id != 0 and not self._is_current_turn(turn_id):
            return
        self.overlay.set_rich_card(card if isinstance(card, dict) else None)

    def _apply_wake_notice(self, turn_id: int, greeting: str) -> None:
        """Show wake greeting WITHOUT erasing any ongoing conversation on screen."""
        if not self._is_current_turn(turn_id):
            return
        if self.overlay.has_messages:
            # Keep the user's previous conversation & Tuffy's pending question visible!
            self.overlay.set_transcript(f"Tuffy: {greeting}")
        else:
            self.overlay.set_response(greeting)

    def _apply_auto_hide(self, turn_id: int) -> None:
        if not self._is_current_turn(turn_id):
            return
        self.overlay.schedule_auto_hide()

    def _hide_all_siri_ui(self) -> None:
        self.edge_glow.force_hide()
        self.overlay.hide()
        self.overlay.reset_conversation()

    def _handle_capture_visibility(self, visible: bool, done_event: threading.Event) -> None:
        try:
            if not visible:
                self._overlay_was_visible_before_capture = self.overlay.isVisible()
                self._jarvis_hud_was_visible_before_capture = self.jarvis_hud.isVisible()
                self.edge_glow.force_hide()
                if self._overlay_was_visible_before_capture:
                    self.overlay.hide()
                if self._jarvis_hud_was_visible_before_capture:
                    self.jarvis_hud.hide()
                self.app.processEvents()
            else:
                if self._overlay_was_visible_before_capture:
                    self.overlay.show()
                    self.overlay.raise_()
                if self._jarvis_hud_was_visible_before_capture:
                    self.jarvis_hud.show()
                    self.jarvis_hud.raise_()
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

    def _before_typing_into_app(self) -> None:
        """Briefly release focus from Tuffy so keystrokes go straight into Word/PPT/Excel/OneNote."""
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

        # Automatically register/update Windows startup so Tuffy launches every time the laptop turns on
        from tuffy.tools.startup import sync_startup_registration

        sync_startup_registration(self.config.run_on_startup)

        # Pre-warm cached wake greetings & short replies (<30ms Siri reply!) + Windows apps index in background
        quick_phrases = list(self.config.wake_responses) + [
            "Done!",
            "Got it!",
            "You're welcome! Just call out 'Tuffy' anytime.",
        ]
        self.tts.prewarm_phrases(quick_phrases)
        from tuffy.tools.apps import index_all_windows_start_apps
        from tuffy.tools.files import refresh_quick_file_index

        threading.Thread(target=index_all_windows_start_apps, name="TuffyAppIndexWarm", daemon=True).start()
        threading.Thread(target=refresh_quick_file_index, name="TuffyFileIndexWarm", daemon=True).start()

        # Non-blocking background Google Drive / Cloud sync on launch (merges data from other laptops!)
        self.cloud_sync.schedule_background_sync(delay_sec=2.0)

        if self.config.wake_word_enabled:
            self.voice_listener.start()

        # When Windows auto-starts Tuffy at login, stay unobtrusive in the tray ready to hear "Tuffy"
        if self._launched_at_startup:
            self.tray.notify(
                "Tuffy is active",
                f"Running in the background — say '{self.config.wake_word.title()}' or press {self.config.hotkey} anytime!",
            )
            return

        self.overlay.show_overlay()
        if not self.config.has_ai_access:
            self.overlay.set_state(
                WaveState.IDLE,
                f"Instant Mode — say '{self.config.wake_word.title()}' or press {self.config.hotkey}",
            )
            self.overlay.set_response(
                "Hi, I'm Tuffy (created by Vivencio Michael Araneta)! I'm ready online or offline — say 'Tuffy' "
                "in a normal voice to open apps, adjust brightness/volume, control music, set alarms/timers, "
                "check news & weather, do math & conversions, or manage sticky notes!"
            )
            self.overlay.schedule_auto_hide(6.0)
        else:
            habits = self.memory.get_learned_habits_summary()
            n_hist = habits.get("total_interactions", 0)
            mem_note = f" ({n_hist} learned interactions)" if n_hist > 0 else ""
            self.overlay.set_state(
                WaveState.IDLE,
                f"Ready — say '{self.config.wake_word.title()}' or press {self.config.hotkey}{mem_note}",
            )
            self.overlay.set_response(
                "Tuffy is active (online & offline ready)! Say 'Tuffy' in a normal voice anytime — "
                "I'll also start automatically whenever you turn on your laptop."
            )
            self.overlay.schedule_auto_hide(5.5)

    def shutdown(self) -> None:
        self._begin_new_turn()
        self.timers.cancel_all()
        self.voice_listener.stop()
        self._stop_hotkey_listener()
        self.edge_glow.force_hide()
        self.jarvis_hud.hide_hud()
        if self.cloud_sync.enabled and self.cloud_sync.target_dir() is not None:
            try:
                self.cloud_sync.sync_now()
            except Exception:
                pass
        self.app.quit()

    def start_new_conversation(self) -> None:
        """Explicitly reset the conversation thread (only when the user clicks 'New')."""
        self._begin_new_turn()
        self.brain.clear_history()
        self.overlay.reset_conversation()
        self.overlay.show_overlay()
        self.overlay.set_state(WaveState.IDLE, "Started a fresh conversation")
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
        """Wake Tuffy, keep existing conversation intact, greet naturally, and listen."""
        turn_id, cancel_ev = self._begin_new_turn()
        self.voice_listener.pause()

        def _worker() -> None:
            with windows_com_context():
                try:
                    self.sig_show_overlay.emit()

                    if speak_greeting:
                        greeting = self.personality.pick_wake_response()
                        self.sig_state.emit(turn_id, WaveState.SPEAKING, greeting)
                        self.sig_wake_notice.emit(turn_id, greeting)
                        self.tts.speak(greeting)
                        if cancel_ev.is_set():
                            return

                    # Actively listen via the single unified DSP stream (drives sound wave directly!)
                    self.sig_state.emit(turn_id, WaveState.LISTENING, "Listening...")
                    transcript, err = self.voice_listener.listen_for_command()

                    if cancel_ev.is_set():
                        return

                    if not transcript:
                        self.sig_state.emit(turn_id, WaveState.IDLE, err or "Ready")
                        self.sig_auto_hide.emit(turn_id)
                        return

                    self._run_conversation_chain(turn_id, cancel_ev, transcript, force_vision=False)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name=f"TuffyVoiceTurn-{turn_id}", daemon=True).start()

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
                    self._run_conversation_chain(turn_id, cancel_ev, cleaned, force_vision=force_vision)
                finally:
                    if self.config.wake_word_enabled and self._is_current_turn(turn_id):
                        self.voice_listener.resume()

        threading.Thread(target=_worker, name=f"TuffyTextTurn-{turn_id}", daemon=True).start()

    def trigger_screen_review(self) -> None:
        self.handle_text_command(
            "Look at what I'm currently working on on my screen. If it's an assignment or code, "
            "check whether it looks correct and point out any mistakes. If it's a PowerPoint slide "
            "or design, critique the layout, readability, and style with actionable tips.",
            force_vision=True,
        )

    def _run_conversation_chain(
        self,
        turn_id: int,
        cancel_ev: threading.Event,
        initial_text: str,
        force_vision: bool = False,
    ) -> None:
        """Run a user command and automatically stay listening whenever Tuffy asks a follow-up question."""
        current_text = initial_text
        current_force_vision = force_vision

        for follow_step in range(MAX_FOLLOW_UP_TURNS + 1):
            if cancel_ev.is_set():
                return

            self.sig_user_msg.emit(turn_id, current_text)
            self.sig_state.emit(turn_id, WaveState.THINKING, "Thinking...")

            # Keep wake-word listener ACTIVE while Tuffy is thinking so calling "Tuffy" / "Taffy"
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
            self.sig_tuffy_msg.emit(turn_id, reply.text, reply.badges)

            if self.config.tts_enabled and reply.text:
                if speech_session is not None and speech_session.spoken_any:
                    speech_session.finish_and_wait()
                else:
                    if speech_session is not None:
                        speech_session.abort()
                    self.voice_listener.pause()
                    self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                    self.tts.speak(reply.text)
                if cancel_ev.is_set():
                    return
            elif speech_session is not None:
                speech_session.abort()

            # If Tuffy asked a follow-up question ("Do you want me to open this?"), automatically
            # listen for the user's answer right away — just like Siri!
            if (
                reply.expects_reply
                and follow_step < MAX_FOLLOW_UP_TURNS
                and self.voice_listener.is_available
                and not cancel_ev.is_set()
            ):
                self.voice_listener.pause()
                self.sig_state.emit(turn_id, WaveState.LISTENING, "Listening...")
                follow_up, _err = self.voice_listener.listen_for_command()

                if cancel_ev.is_set():
                    return

                if not follow_up:
                    # User stayed silent — leave Tuffy's question cleanly on screen and wait
                    break

                if is_conversation_end(follow_up):
                    self.sig_user_msg.emit(turn_id, follow_up)
                    self.sig_tuffy_msg.emit(turn_id, "Okay, let me know if you need anything else!", [])
                    if self.config.tts_enabled:
                        self.sig_state.emit(turn_id, WaveState.SPEAKING, "Speaking...")
                        self.tts.speak("Okay, let me know if you need anything else!")
                    break

                # Strip accidental leading "Tuffy" if user said "Tuffy, yes open it" during follow-up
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
                    self.sig_tuffy_msg.emit(turn_id, msg, [f"Timer Done: {label}"])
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

    def _set_startup_enabled(self, enabled: bool) -> None:
        from tuffy.tools.startup import sync_startup_registration

        self.config.run_on_startup = enabled
        self.config.save()
        self.tray.set_startup_checked(enabled)
        sync_startup_registration(enabled)

    def open_memory_dialog(self) -> None:
        self.overlay.cancel_auto_hide()
        dlg = MemoryDialog(self.memory, parent=self.overlay)
        dlg.exec()

    def open_settings(self) -> None:
        from tuffy.tools.startup import sync_startup_registration

        self.overlay.cancel_auto_hide()
        dlg = SettingsDialog(self.config, parent=self.overlay)
        if dlg.exec():
            self.config = dlg.updated_config()
            self.config.save()
            sync_startup_registration(self.config.run_on_startup)
            self.tray.set_startup_checked(self.config.run_on_startup)
            self.cloud_sync.configure(self.config.cloud_sync_enabled, self.config.cloud_sync_dir)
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

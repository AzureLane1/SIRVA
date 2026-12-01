"""Fast, far-field high-sensitivity wake-word ('Tuffy') listener and active command speech-to-text."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from tuffy.personality import WakeMatch, WakePhraseDetector

logger = logging.getLogger(__name__)

try:
    import speech_recognition as sr
except ImportError:  # pragma: no cover
    sr = None


class VoiceListener:
    """Listens continuously with far-field sensitivity for 'Tuffy' and captures follow-up commands.

    Key responsiveness optimizations:
    - Uses a low energy threshold (default 90, configurable down to 40) with a capped ambient
      ceiling so far-away / soft voices are still heard reliably.
    - Keeps the microphone stream continuously open during passive wake listening instead of
      re-opening WASAPI/PyAudio every second (eliminates ~400ms blind gaps on Windows).
    - Uses fast wake timing (pause_threshold=0.42s, phrase_time_limit=2.6s) so calling out
      "Tuffy" triggers quickly!
    """

    def __init__(
        self,
        wake_word: str = "tuffy",
        device_index: int | None = None,
        energy_threshold: int = 90,
        ambient_duration: float = 0.4,
        listen_timeout: float = 7.5,
        phrase_time_limit: float = 20.0,
        on_wake: Callable[[WakeMatch], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)
        self.device_index = device_index
        self.energy_threshold = max(25, int(energy_threshold))
        self.ambient_duration = ambient_duration
        self.listen_timeout = listen_timeout
        self.phrase_time_limit = phrase_time_limit
        self._on_wake = on_wake
        self._on_error = on_error

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._mic_lock = threading.Lock()
        self._wake_recognizer = self._build_recognizer(is_wake=True)
        self._cmd_recognizer = self._build_recognizer(is_wake=False)

    def _build_recognizer(self, *, is_wake: bool):
        if sr is None:
            return None
        rec = sr.Recognizer()
        rec.energy_threshold = self.energy_threshold
        # Disable runaway dynamic drift so far-field / quiet voices stay detectable!
        rec.dynamic_energy_threshold = False
        if is_wake:
            rec.pause_threshold = 0.42
            rec.non_speaking_duration = 0.20
            rec.phrase_threshold = 0.14
        else:
            rec.pause_threshold = 0.72
            rec.non_speaking_duration = 0.35
            rec.phrase_threshold = 0.18
        return rec

    @property
    def is_available(self) -> bool:
        return sr is not None

    def update_wake_word(self, wake_word: str) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)

    def set_sensitivity(self, energy_threshold: int) -> None:
        """Update microphone pickup threshold (lower = more sensitive / hears further away)."""
        self.energy_threshold = max(25, min(600, int(energy_threshold)))
        if self._wake_recognizer is not None:
            self._wake_recognizer.energy_threshold = self.energy_threshold
        if self._cmd_recognizer is not None:
            self._cmd_recognizer.energy_threshold = self.energy_threshold

    def start(self) -> bool:
        """Start the background wake-word listener thread."""
        if sr is None:
            logger.warning("SpeechRecognition is not installed; wake-word listener disabled.")
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._pause_event.clear()
        self._thread = threading.Thread(target=self._wake_loop, name="TuffyWakeListener", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def pause(self) -> None:
        """Temporarily pause wake-word listening (e.g. while Tuffy speaks or captures a command)."""
        self._pause_event.set()

    def resume(self) -> None:
        """Resume wake-word listening."""
        self._pause_event.clear()

    def _transcribe_audio(self, recognizer, audio) -> str:
        if recognizer is None:
            return ""
        try:
            return str(recognizer.recognize_google(audio)).strip()
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as exc:
            logger.debug("STT service request error: %s", exc)
            return ""
        except Exception as exc:
            logger.debug("STT error: %s", exc)
            return ""

    def _calibrate_capped(self, recognizer, source) -> None:
        """Measure ambient room noise briefly without letting the threshold exceed far-field sensitivity."""
        if recognizer is None:
            return
        try:
            recognizer.adjust_for_ambient_noise(source, duration=self.ambient_duration)
            # Cap the calibrated threshold near the user's configured sensitivity so Tuffy
            # STILL hears quiet or far-away voices instead of drifting deaf!
            measured = float(recognizer.energy_threshold)
            capped = max(35.0, min(measured, float(self.energy_threshold) * 1.25))
            recognizer.energy_threshold = capped
        except Exception:
            recognizer.energy_threshold = self.energy_threshold

    def _handle_wake_audio_async(self, audio) -> None:
        """Transcribe a wake audio chunk on a short worker thread so the mic NEVER stops listening."""
        transcript = self._transcribe_audio(self._wake_recognizer, audio)
        if not transcript or self._pause_event.is_set() or self._stop_event.is_set():
            return
        match = self.detector.match(transcript)
        if match.triggered and self._on_wake is not None:
            logger.info("Wake word matched (%s): %r", match.matched_alias, transcript)
            self.pause()
            try:
                self._on_wake(match)
            except Exception:
                logger.exception("on_wake callback raised an exception")

    def _wake_loop(self) -> None:
        if sr is None or self._wake_recognizer is None:
            return

        calibrated = False
        err_backoff = 1.0
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.06)
                continue

            acquired = self._mic_lock.acquire(timeout=0.2)
            if not acquired:
                time.sleep(0.06)
                continue
            try:
                with sr.Microphone(device_index=self.device_index) as source:
                    if not calibrated:
                        self._calibrate_capped(self._wake_recognizer, source)
                        calibrated = True
                    err_backoff = 1.0

                    # Keep stream continuously open while unpaused -> zero blind gaps & fast pickup!
                    while not self._stop_event.is_set() and not self._pause_event.is_set():
                        try:
                            audio = self._wake_recognizer.listen(
                                source,
                                timeout=0.9,
                                phrase_time_limit=2.6,
                            )
                        except sr.WaitTimeoutError:
                            continue
                        if self._pause_event.is_set() or self._stop_event.is_set():
                            break
                        threading.Thread(
                            target=self._handle_wake_audio_async,
                            args=(audio,),
                            name="TuffyWakeSTT",
                            daemon=True,
                        ).start()
            except OSError as exc:
                msg = f"Microphone not available: {exc}"
                logger.warning(msg)
                if self._on_error:
                    self._on_error(msg)
                time.sleep(err_backoff)
                err_backoff = min(6.0, err_backoff * 1.5)
            except Exception as exc:
                logger.debug("Wake listener error: %s", exc)
                time.sleep(0.25)
            finally:
                self._mic_lock.release()

    def listen_for_command(self) -> tuple[str | None, str | None]:
        """Actively listen for a single spoken command with far-field sensitivity.

        Returns ``(transcript, error_message)``.
        """
        if sr is None or self._cmd_recognizer is None:
            return None, "SpeechRecognition is not installed. You can type your request below."

        self._cmd_recognizer.energy_threshold = self.energy_threshold
        with self._mic_lock:
            try:
                with sr.Microphone(device_index=self.device_index) as source:
                    audio = self._cmd_recognizer.listen(
                        source,
                        timeout=self.listen_timeout,
                        phrase_time_limit=self.phrase_time_limit,
                    )
            except sr.WaitTimeoutError:
                return None, "Didn't hear anything — say 'Tuffy' or press Ctrl+Space again."
            except OSError as exc:
                return None, f"Could not access microphone: {exc}"
            except Exception as exc:
                return None, f"Microphone error: {exc}"

        text = self._transcribe_audio(self._cmd_recognizer, audio)
        if not text:
            return None, "I couldn't quite catch that — try again or type below."
        return text, None

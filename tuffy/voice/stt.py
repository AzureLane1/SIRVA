"""Continuous wake-word ('Tuffy') listener and active command speech-to-text."""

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
    """Listens in the background for 'Tuffy' and captures follow-up voice commands.

    Uses a pause gate (``pause()`` / ``resume()``) so Tuffy never hears its own
    TTS voice and never fights for microphone access during active command capture.
    """

    def __init__(
        self,
        wake_word: str = "tuffy",
        device_index: int | None = None,
        energy_threshold: int = 300,
        ambient_duration: float = 0.6,
        listen_timeout: float = 7.0,
        phrase_time_limit: float = 18.0,
        on_wake: Callable[[WakeMatch], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)
        self.device_index = device_index
        self.energy_threshold = energy_threshold
        self.ambient_duration = ambient_duration
        self.listen_timeout = listen_timeout
        self.phrase_time_limit = phrase_time_limit
        self._on_wake = on_wake
        self._on_error = on_error

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._mic_lock = threading.Lock()
        self._recognizer = self._build_recognizer()

    def _build_recognizer(self):
        if sr is None:
            return None
        rec = sr.Recognizer()
        rec.energy_threshold = self.energy_threshold
        rec.dynamic_energy_threshold = True
        rec.pause_threshold = 0.85
        rec.non_speaking_duration = 0.45
        return rec

    @property
    def is_available(self) -> bool:
        return sr is not None

    def update_wake_word(self, wake_word: str) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)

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

    def _transcribe_audio(self, audio) -> str:
        if self._recognizer is None:
            return ""
        try:
            return str(self._recognizer.recognize_google(audio)).strip()
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as exc:
            logger.debug("STT service request error: %s", exc)
            return ""
        except Exception as exc:
            logger.debug("STT error: %s", exc)
            return ""

    def _wake_loop(self) -> None:
        if sr is None or self._recognizer is None:
            return

        calibrated = False
        err_backoff = 1.0
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.08)
                continue

            audio = None
            acquired = self._mic_lock.acquire(timeout=0.25)
            if not acquired:
                time.sleep(0.08)
                continue
            try:
                if self._stop_event.is_set() or self._pause_event.is_set():
                    continue
                try:
                    with sr.Microphone(device_index=self.device_index) as source:
                        if not calibrated:
                            self._recognizer.adjust_for_ambient_noise(source, duration=self.ambient_duration)
                            calibrated = True
                        audio = self._recognizer.listen(source, timeout=1.4, phrase_time_limit=3.6)
                    err_backoff = 1.0
                except sr.WaitTimeoutError:
                    continue
                except OSError as exc:
                    msg = f"Microphone not available: {exc}"
                    logger.warning(msg)
                    if self._on_error:
                        self._on_error(msg)
                    time.sleep(err_backoff)
                    err_backoff = min(8.0, err_backoff * 1.6)
                    continue
                except Exception as exc:
                    logger.debug("Wake listener error: %s", exc)
                    time.sleep(0.35)
                    continue
            finally:
                self._mic_lock.release()

            if audio is None or self._pause_event.is_set() or self._stop_event.is_set():
                continue

            transcript = self._transcribe_audio(audio)
            if not transcript:
                continue

            match = self.detector.match(transcript)
            if match.triggered and self._on_wake is not None:
                logger.info("Wake word matched (%s): %r", match.matched_alias, transcript)
                # Pause immediately so controller owns the mic for greeting + command
                self.pause()
                try:
                    self._on_wake(match)
                except Exception:
                    logger.exception("on_wake callback raised an exception")

    def listen_for_command(self) -> tuple[str | None, str | None]:
        """Actively listen for a single spoken command after wake-up or hotkey.

        Returns ``(transcript, error_message)``.
        """
        if sr is None or self._recognizer is None:
            return None, "SpeechRecognition is not installed. You can type your request below."

        with self._mic_lock:
            try:
                with sr.Microphone(device_index=self.device_index) as source:
                    self._recognizer.adjust_for_ambient_noise(source, duration=0.2)
                    audio = self._recognizer.listen(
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

        text = self._transcribe_audio(audio)
        if not text:
            return None, "I couldn't quite catch that — try again or type below."
        return text, None

"""Natural neural Text-to-Speech (edge-tts) with instant offline pyttsx3 fallback."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
import threading
import time
from typing import Callable

logger = logging.getLogger(__name__)


def clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting and noisy symbols so Tuffy sounds natural aloud."""
    if not text:
        return ""
    s = text
    # Replace markdown links [label](url) with just label
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Remove fenced code blocks (summarize instead of spelling code)
    s = re.sub(r"```[\s\S]*?```", " I've shown the code on your screen. ", s)
    # Strip inline markdown characters
    s = re.sub(r"[*_`#>~]+", "", s)
    # Turn checklist markers into natural pauses
    s = re.sub(r"^\s*-\s*\[\s*[xX ]?\s*\]\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-•]\s+", "", s, flags=re.MULTILINE)
    # Collapse excess whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


class SpeechEngine:
    """Speaks Tuffy's responses with Edge neural TTS and automatic SAPI5 fallback."""

    def __init__(
        self,
        voice: str = "en-US-AriaNeural",
        rate: str = "+4%",
        enabled: bool = True,
        on_amplitude: Callable[[float], None] | None = None,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.enabled = enabled
        self._on_amplitude = on_amplitude
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pygame_ready = False

    def configure(self, voice: str, rate: str, enabled: bool) -> None:
        self.voice = voice
        self.rate = rate
        self.enabled = enabled

    def stop(self) -> None:
        """Interrupt any currently playing speech."""
        self._stop_event.set()
        try:
            import pygame

            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass

    def speak(self, text: str) -> None:
        """Synchronously speak *text* (intended to be called from a worker thread)."""
        if not self.enabled:
            return
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        with self._lock:
            self._stop_event.clear()
            if self._speak_edge_tts(spoken):
                return
            self._speak_pyttsx3(spoken)

    def _speak_edge_tts(self, text: str) -> bool:
        try:
            import edge_tts
            import pygame
        except ImportError:
            return False

        tmp_path: str | None = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="tuffy_tts_", suffix=".mp3")
            os.close(fd)

            async def _synth() -> None:
                communicate = edge_tts.Communicate(text=text, voice=self.voice, rate=self.rate)
                await communicate.save(tmp_path)

            asyncio.run(_synth())
            if self._stop_event.is_set():
                return True

            if not self._pygame_ready or not pygame.mixer.get_init():
                pygame.mixer.init()
                self._pygame_ready = True

            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()

            phase = 0.0
            while pygame.mixer.music.get_busy():
                if self._stop_event.is_set():
                    pygame.mixer.music.stop()
                    break
                # Smooth expressive cadence pulses for the speaking wave animation
                if self._on_amplitude:
                    import math

                    level = 0.42 + 0.34 * abs(math.sin(phase * 2.7)) + 0.16 * abs(math.sin(phase * 6.3))
                    self._on_amplitude(min(1.0, level))
                phase += 0.12
                time.sleep(0.04)

            if self._on_amplitude:
                self._on_amplitude(0.0)

            try:
                pygame.mixer.music.unload()
            except Exception:
                pass
            return True
        except Exception as exc:
            logger.debug("edge-tts failed, falling back to pyttsx3: %s", exc)
            return False
        finally:
            if tmp_path and os.path.exists(tmp_path):
                # Brief retry avoids Windows file-handle lock right after pygame unload
                for _ in range(4):
                    try:
                        os.remove(tmp_path)
                        break
                    except OSError:
                        time.sleep(0.05)

    def _speak_pyttsx3(self, text: str) -> None:
        from tuffy.tools.com_utils import windows_com_context

        try:
            import pyttsx3

            with windows_com_context():
                engine = pyttsx3.init()
                engine.setProperty("rate", 185)
                if self._on_amplitude:
                    self._on_amplitude(0.55)
                engine.say(text)
                engine.runAndWait()
                try:
                    engine.stop()
                except Exception:
                    pass
                if self._on_amplitude:
                    self._on_amplitude(0.0)
        except Exception as exc:
            logger.debug("pyttsx3 fallback unavailable: %s", exc)
            if self._on_amplitude:
                self._on_amplitude(0.0)

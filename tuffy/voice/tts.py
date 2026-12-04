"""Natural neural Text-to-Speech (edge-tts) with instant greeting cache & offline pyttsx3 fallback."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from tuffy.config import APP_DATA_DIR

logger = logging.getLogger(__name__)

TTS_CACHE_DIR = APP_DATA_DIR / "tts_cache"


def clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting and noisy symbols so Tuffy sounds natural aloud."""
    if not text:
        return ""
    s = text
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"```[\s\S]*?```", " I've shown the code on your screen. ", s)
    s = re.sub(r"[*_`#>~]+", "", s)
    s = re.sub(r"^\s*-\s*\[\s*[xX ]?\s*\]\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-•]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class SpeechEngine:
    """Speaks Tuffy's responses with Edge neural TTS, instant local cache for wake greetings, and SAPI5 fallback."""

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
        self._edge_offline_until: float = 0.0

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

    def _cache_path_for(self, text: str) -> Path:
        key = hashlib.sha1(f"{self.voice}|{self.rate}|{text}".encode("utf-8")).hexdigest()[:16]
        return TTS_CACHE_DIR / f"{key}.mp3"

    def prewarm_phrases(self, phrases: list[str]) -> None:
        """Background-synthesize short wake greetings & quick replies so Tuffy responds in <30ms!"""
        if not self.enabled or not phrases:
            return

        def _worker() -> None:
            from tuffy.voice.offline_stt import is_internet_available

            if not is_internet_available():
                return
            try:
                import edge_tts
            except ImportError:
                return
            TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            for phrase in phrases:
                cleaned = clean_text_for_speech(phrase)
                if not cleaned or len(cleaned) > 90:
                    continue
                target = self._cache_path_for(cleaned)
                if target.exists() and target.stat().st_size > 200:
                    continue
                try:
                    tmp = target.with_suffix(".tmp.mp3")

                    async def _synth(t: str = cleaned, out: str = str(tmp)) -> None:
                        comm = edge_tts.Communicate(text=t, voice=self.voice, rate=self.rate)
                        await asyncio.wait_for(comm.save(out), timeout=4.0)

                    asyncio.run(_synth())
                    if tmp.exists() and tmp.stat().st_size > 200:
                        os.replace(tmp, target)
                except Exception:
                    break
            # Keep TTS cache bounded to newest 80 clips over long-term use
            try:
                cached_files = sorted(TTS_CACHE_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)
                for old in cached_files[80:]:
                    old.unlink(missing_ok=True)
            except OSError:
                pass

        threading.Thread(target=_worker, name="TuffyTTSPrewarm", daemon=True).start()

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

    def _play_mp3(self, mp3_path: str) -> None:
        import pygame

        if not self._pygame_ready or not pygame.mixer.get_init():
            pygame.mixer.init()
            self._pygame_ready = True

        pygame.mixer.music.load(mp3_path)
        pygame.mixer.music.play()

        phase = 0.0
        while pygame.mixer.music.get_busy():
            if self._stop_event.is_set():
                pygame.mixer.music.stop()
                break
            if self._on_amplitude:
                level = 0.42 + 0.34 * abs(math.sin(phase * 2.7)) + 0.16 * abs(math.sin(phase * 6.3))
                self._on_amplitude(min(1.0, level))
            phase += 0.12
            time.sleep(0.035)

        if self._on_amplitude:
            self._on_amplitude(0.0)

        try:
            pygame.mixer.music.unload()
        except Exception:
            pass

    def _speak_edge_tts(self, text: str) -> bool:
        try:
            import edge_tts
            import pygame  # noqa: F401
        except ImportError:
            return False

        # Instant cached playback for short greetings & recurring phrases (<30ms — works OFFLINE too!)
        use_cache = len(text) <= 90
        if use_cache:
            cached = self._cache_path_for(text)
            if cached.exists() and cached.stat().st_size > 200:
                try:
                    self._play_mp3(str(cached))
                    return True
                except Exception:
                    pass

        # Fast offline bypass — don't stall waiting for Azure TTS when offline!
        from tuffy.voice.offline_stt import is_internet_available

        if time.monotonic() < self._edge_offline_until or not is_internet_available():
            return False

        tmp_path: str | None = None
        try:
            if use_cache:
                TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                target = self._cache_path_for(text)
                tmp = target.with_suffix(".tmp.mp3")

                async def _synth_cache() -> None:
                    comm = edge_tts.Communicate(text=text, voice=self.voice, rate=self.rate)
                    await asyncio.wait_for(comm.save(str(tmp)), timeout=3.0)

                asyncio.run(_synth_cache())
                if self._stop_event.is_set():
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return True
                os.replace(tmp, target)
                self._play_mp3(str(target))
                return True

            fd, tmp_path = tempfile.mkstemp(prefix="tuffy_tts_", suffix=".mp3")
            os.close(fd)

            async def _synth() -> None:
                communicate = edge_tts.Communicate(text=text, voice=self.voice, rate=self.rate)
                await asyncio.wait_for(communicate.save(tmp_path), timeout=3.0)

            asyncio.run(_synth())
            if self._stop_event.is_set():
                return True

            self._play_mp3(tmp_path)
            return True
        except Exception as exc:
            logger.debug("edge-tts failed/timed out, switching immediately to offline SAPI5: %s", exc)
            self._edge_offline_until = time.monotonic() + 45.0
            return False
        finally:
            if tmp_path and os.path.exists(tmp_path):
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
                engine.setProperty("rate", 195)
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

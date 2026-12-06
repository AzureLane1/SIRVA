"""Pipelined Streaming Neural TTS (Piper Offline Neural + Edge Neural + Instant Cache + SAPI5).

Streams multi-sentence replies sentence-by-sentence (Gemini Live / Siri style): while
Sentence N is speaking aloud, Sentence N+1 is already synthesizing in a background thread,
slashing time-to-first-word by 2–4x with zero gaps!
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from sirva.config import APP_DATA_DIR

logger = logging.getLogger(__name__)

TTS_CACHE_DIR = APP_DATA_DIR / "tts_cache"
PIPER_MODELS_DIR = APP_DATA_DIR / "models" / "piper"

DEFAULT_FEMALE_VOICE = "en-US-AriaNeural"

_MALE_VOICE_TOKENS: tuple[str, ...] = (
    "guy", "christopher", "ryan", "william", "prabhat", "andrew", "steffan",
    "brian", "eric", "roger", "tony", "davis", "jason", "brandon", "james",
    "liam", "sam", "david", "mark", "george", "richard", "sean", "ravi",
    "joe", "alan", "danny", "bryce", "john", "norman", "kusal", "jacob",
    "adam", "alex", "daniel", "male",
)

_FEMALE_VOICE_PRIORITY: tuple[str, ...] = (
    "zira", "aria", "jenny", "ava", "eva", "hazel", "susan", "catherine",
    "linda", "heera", "sabina", "sonia", "natasha", "rosa", "clara", "luna",
    "emily", "amy", "lessac", "kathleen", "kristin", "cori", "alba", "ljspeech",
    "samantha", "victoria", "karen", "moira", "tessa", "veena", "female", "woman",
)


def is_male_voice_name(name: str) -> bool:
    """Return True when a TTS voice identifier/name represents a male voice."""
    low = (name or "").lower()
    if "female" in low:
        return False
    tokens = re.findall(r"[a-z]+", low)
    return any(tok in _MALE_VOICE_TOKENS for tok in tokens) or any(
        f"-{m}neural" in low for m in _MALE_VOICE_TOKENS if m != "male"
    )


def enforce_female_voice(voice: str | None) -> str:
    """Always keep SIRVA's neural TTS locked to a consistent female voice."""
    cleaned = (voice or "").strip()
    if not cleaned or is_male_voice_name(cleaned):
        return DEFAULT_FEMALE_VOICE
    return cleaned


def _select_female_sapi_voice(engine: object) -> str | None:
    """Pick the best installed female Windows SAPI5 voice (e.g. Microsoft Zira), never David/Mark."""
    try:
        voices = engine.getProperty("voices") or []  # type: ignore[attr-defined]
    except Exception:
        return None
    best_id: str | None = None
    best_rank = 9999
    for v in voices:
        vid = str(getattr(v, "id", "") or "")
        vname = str(getattr(v, "name", "") or "")
        vgender = str(getattr(v, "gender", "") or "")
        combined = f"{vname} {vid} {vgender}".lower()
        if is_male_voice_name(vname) or ("male" in vgender.lower() and "female" not in vgender.lower()):
            continue
        rank = 500
        for idx, kw in enumerate(_FEMALE_VOICE_PRIORITY):
            if kw in combined:
                rank = idx
                break
        # Strongly prefer English female voices
        if any(tag in combined for tag in ("en_us", "en-us", "english", "zira", "hazel", "eva")):
            rank -= 50
        if rank < best_rank:
            best_rank = rank
            best_id = vid
    if best_id:
        try:
            engine.setProperty("voice", best_id)  # type: ignore[attr-defined]
        except Exception:
            pass
    return best_id


def clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting and noisy symbols so Sirva sounds natural aloud."""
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


def split_into_sentences(text: str) -> list[str]:
    """Split spoken text into natural speakable sentences for low-latency pipelined TTS."""
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])", cleaned)
    merged: list[str] = []
    for part in raw_parts:
        p = part.strip()
        if not p:
            continue
        if merged and (len(merged[-1]) < 12 or re.search(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc)\.$", merged[-1])):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def locate_piper_voice() -> tuple[str, Path] | None:
    """Locate an installed FEMALE Piper offline neural TTS binary + .onnx voice model."""
    piper_bin = shutil.which("piper") or shutil.which("piper.exe")
    search_dirs: list[Path] = [PIPER_MODELS_DIR]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        search_dirs.insert(0, Path(meipass) / "piper")
    if getattr(sys, "frozen", False):
        search_dirs.insert(0, Path(sys.executable).resolve().parent / "piper")

    if piper_bin is None:
        for d in search_dirs:
            for cand in (d / "piper.exe", d / "piper"):
                if cand.is_file():
                    piper_bin = str(cand)
                    break
            if piper_bin:
                break

    if not piper_bin:
        return None

    for d in search_dirs:
        if d.is_dir():
            models = [m for m in sorted(d.glob("*.onnx")) if not is_male_voice_name(m.stem)]
            if models:
                # Prefer known crisp female Piper voices first
                models.sort(
                    key=lambda p: next(
                        (i for i, kw in enumerate(_FEMALE_VOICE_PRIORITY) if kw in p.stem.lower()),
                        999,
                    )
                )
                return (piper_bin, models[0])
    return None


class StreamingSpeechSession:
    """Pipelined sentence-by-sentence TTS player with consistent per-reply female voice lock."""

    def __init__(self, engine: "SpeechEngine") -> None:
        self._engine = engine
        self._text_q: queue.Queue[str | None] = queue.Queue()
        self._audio_q: queue.Queue[tuple[str, str, bool] | None] = queue.Queue(maxsize=4)
        self._closed = False
        self._spoken_any = False
        self._locked_to_sapi = False
        self._synth_thread = threading.Thread(target=self._synth_worker, name="SirvaTTSSynth", daemon=True)
        self._play_thread = threading.Thread(target=self._play_worker, name="SirvaTTSPlay", daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    @property
    def spoken_any(self) -> bool:
        return self._spoken_any

    def push_sentence(self, text: str) -> None:
        if self._closed or not self._engine.enabled or self._engine._stop_event.is_set():
            return
        cleaned = clean_text_for_speech(text)
        if not cleaned:
            return
        self._spoken_any = True
        self._text_q.put(cleaned)

    def finish_and_wait(self, timeout: float = 45.0) -> None:
        if not self._closed:
            self._closed = True
            self._text_q.put(None)
        self._synth_thread.join(timeout=timeout)
        self._play_thread.join(timeout=timeout)

    def abort(self) -> None:
        self._closed = True
        self._engine.stop()
        while not self._text_q.empty():
            try:
                self._text_q.get_nowait()
            except queue.Empty:
                break
        while not self._audio_q.empty():
            try:
                stale = self._audio_q.get_nowait()
                if stale and stale[2] and stale[0] == "file":
                    self._engine._safe_unlink(stale[1])
            except queue.Empty:
                break
        try:
            self._text_q.put_nowait(None)
        except queue.Full:
            pass

    def _synth_worker(self) -> None:
        try:
            while True:
                sentence = self._text_q.get()
                if sentence is None or self._engine._stop_event.is_set():
                    break
                # Keep one consistent voice engine throughout the entire reply (no mid-reply switch!)
                audio_item = None if self._locked_to_sapi else self._engine._synthesize_to_file(sentence)
                if self._engine._stop_event.is_set():
                    if audio_item and audio_item[2]:
                        self._engine._safe_unlink(audio_item[1])
                    break
                item_to_queue = audio_item if audio_item is not None else ("sapi", sentence, False)
                if audio_item is None:
                    self._locked_to_sapi = True
                try:
                    self._audio_q.put(item_to_queue, timeout=2.0)
                except queue.Full:
                    if item_to_queue[2] and item_to_queue[0] == "file":
                        self._engine._safe_unlink(item_to_queue[1])
                    break
        finally:
            try:
                self._audio_q.put(None, timeout=1.0)
            except queue.Full:
                pass

    def _play_worker(self) -> None:
        while True:
            item = self._audio_q.get()
            if item is None:
                break
            kind, payload, cleanup = item
            try:
                if self._engine._stop_event.is_set():
                    continue
                if kind == "file":
                    self._engine._play_audio_file(payload)
                elif kind == "sapi":
                    self._engine._speak_pyttsx3(payload)
            finally:
                if cleanup and kind == "file":
                    self._engine._safe_unlink(payload)


class SpeechEngine:
    """Speaks SIRVA's responses with a consistent FEMALE voice (Edge Neural -> Piper -> Female SAPI5)."""

    def __init__(
        self,
        voice: str = DEFAULT_FEMALE_VOICE,
        rate: str = "+4%",
        enabled: bool = True,
        on_amplitude: Callable[[float], None] | None = None,
    ) -> None:
        self.voice = enforce_female_voice(voice)
        self.rate = rate
        self.enabled = enabled
        self._on_amplitude = on_amplitude
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pygame_ready = False
        self._edge_offline_until: float = 0.0
        self._edge_consec_failures: int = 0
        self._active_sapi_engine: object | None = None
        self._piper_info: tuple[str, Path] | None = locate_piper_voice()

    @property
    def active_backend_name(self) -> str:
        if self._piper_info is not None:
            return f"Edge Neural ({self.voice}) + Piper Female ({self._piper_info[1].stem})"
        return f"Edge Neural ({self.voice}) + Female SAPI5"

    def configure(self, voice: str, rate: str, enabled: bool) -> None:
        self.voice = enforce_female_voice(voice)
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
        sapi = self._active_sapi_engine
        if sapi is not None:
            try:
                sapi.stop()  # type: ignore[attr-defined]
            except Exception:
                pass

    def start_streaming_session(self) -> StreamingSpeechSession:
        """Start a pipelined streaming speech session for real-time sentence playback."""
        self._stop_event.clear()
        return StreamingSpeechSession(self)

    def _cache_path_for(self, text: str) -> Path:
        key = hashlib.sha1(f"{self.voice}|{self.rate}|{text}".encode("utf-8")).hexdigest()[:16]
        return TTS_CACHE_DIR / f"{key}.mp3"

    @staticmethod
    def _safe_unlink(path: str) -> None:
        if not path or not os.path.exists(path):
            return
        for _ in range(4):
            try:
                os.remove(path)
                break
            except OSError:
                time.sleep(0.05)

    def prewarm_phrases(self, phrases: list[str]) -> None:
        """Background-synthesize short wake greetings & quick replies so Sirva responds in <30ms!"""
        if not self.enabled or not phrases:
            return

        def _worker() -> None:
            from sirva.voice.offline_stt import is_internet_available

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
                    tmp = target.with_name(f"{target.stem}.{threading.get_ident()}.tmp.mp3")

                    async def _synth(t: str = cleaned, out: str = str(tmp)) -> None:
                        comm = edge_tts.Communicate(text=t, voice=self.voice, rate=self.rate)
                        await asyncio.wait_for(comm.save(out), timeout=4.0)

                    asyncio.run(_synth())
                    if tmp.exists() and tmp.stat().st_size > 200:
                        os.replace(tmp, target)
                    else:
                        self._safe_unlink(str(tmp))
                except Exception:
                    break
            # Keep TTS cache bounded to newest 80 clips over long-term use
            try:
                cached_files = sorted(TTS_CACHE_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)
                for old in cached_files[80:]:
                    old.unlink(missing_ok=True)
            except OSError:
                pass

        threading.Thread(target=_worker, name="SirvaTTSPrewarm", daemon=True).start()

    def speak(self, text: str) -> None:
        """Synchronously speak *text* (pipelines multi-sentence replies so first sentence plays fast!)."""
        if not self.enabled:
            return
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        with self._lock:
            self._stop_event.clear()
            sentences = split_into_sentences(spoken)
            if len(sentences) >= 2 and len(spoken) > 55:
                sess = StreamingSpeechSession(self)
                for s in sentences:
                    if self._stop_event.is_set():
                        break
                    sess.push_sentence(s)
                sess.finish_and_wait()
                return

            audio_item = self._synthesize_to_file(spoken)
            if audio_item is not None:
                _kind, path, cleanup = audio_item
                try:
                    if not self._stop_event.is_set():
                        self._play_audio_file(path)
                finally:
                    if cleanup:
                        self._safe_unlink(path)
                return
            self._speak_pyttsx3(spoken)

    def _play_audio_file(self, audio_path: str) -> None:
        import pygame

        if not self._pygame_ready or not pygame.mixer.get_init():
            pygame.mixer.init()
            self._pygame_ready = True

        pygame.mixer.music.load(audio_path)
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

    def _synthesize_piper(self, text: str) -> tuple[str, str, bool] | None:
        """Synthesize natural offline neural speech via Piper TTS (<80ms, 100% offline!) if installed."""
        if self._piper_info is None:
            return None
        piper_bin, model_path = self._piper_info
        wav_path: str | None = None
        try:
            fd, wav_path = tempfile.mkstemp(prefix="sirva_piper_", suffix=".wav")
            os.close(fd)
            res = subprocess.run(
                [piper_bin, "--model", str(model_path), "--output_file", wav_path],
                input=text,
                text=True,
                capture_output=True,
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            if res.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 512:
                return ("file", wav_path, True)
            self._safe_unlink(wav_path)
            return None
        except Exception as exc:
            logger.debug("Piper TTS skipped: %s", exc)
            if wav_path:
                self._safe_unlink(wav_path)
            return None

    def _synthesize_to_file(self, text: str) -> tuple[str, str, bool] | None:
        """Synthesize speech to an audio file via Cached -> Edge Neural -> Offline Female Piper."""
        use_cache = len(text) <= 90
        if use_cache:
            cached = self._cache_path_for(text)
            if cached.exists() and cached.stat().st_size > 200:
                return ("file", str(cached), False)

        from sirva.voice.offline_stt import is_internet_available

        online = is_internet_available() and time.monotonic() >= self._edge_offline_until
        if not online and self._piper_info is not None:
            return self._synthesize_piper(text)

        if online:
            try:
                import edge_tts
                import pygame  # noqa: F401
            except ImportError:
                return self._synthesize_piper(text)

            voice_name = enforce_female_voice(self.voice)
            self.voice = voice_name
            last_exc: Exception | None = None
            for attempt in range(2):
                if self._stop_event.is_set():
                    return None
                tmp_path: str | None = None
                try:
                    if use_cache:
                        TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                        target = self._cache_path_for(text)
                        tmp = target.with_name(f"{target.stem}.{threading.get_ident()}.tmp.mp3")
                        tmp_path = str(tmp)

                        async def _synth_cache(out: str = tmp_path, v: str = voice_name) -> None:
                            comm = edge_tts.Communicate(text=text, voice=v, rate=self.rate)
                            await asyncio.wait_for(comm.save(out), timeout=6.0)

                        asyncio.run(_synth_cache())
                        if self._stop_event.is_set():
                            self._safe_unlink(tmp_path)
                            return None
                        if tmp.exists() and tmp.stat().st_size > 200:
                            os.replace(tmp, target)
                            self._edge_consec_failures = 0
                            return ("file", str(target), False)
                        self._safe_unlink(tmp_path)
                        raise RuntimeError("edge-tts wrote empty audio cache file")

                    fd, tmp_path = tempfile.mkstemp(prefix="sirva_tts_", suffix=".mp3")
                    os.close(fd)

                    async def _synth(out: str = tmp_path, v: str = voice_name) -> None:
                        communicate = edge_tts.Communicate(text=text, voice=v, rate=self.rate)
                        await asyncio.wait_for(communicate.save(out), timeout=6.0)

                    asyncio.run(_synth())
                    if self._stop_event.is_set():
                        self._safe_unlink(tmp_path)
                        return None
                    if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 200:
                        self._edge_consec_failures = 0
                        return ("file", tmp_path, True)
                    self._safe_unlink(tmp_path)
                    raise RuntimeError("edge-tts wrote empty audio file")
                except Exception as exc:
                    last_exc = exc
                    if tmp_path:
                        self._safe_unlink(tmp_path)
                    if attempt == 0 and not self._stop_event.is_set():
                        time.sleep(0.18)

            self._edge_consec_failures += 1
            logger.debug(
                "edge-tts failed after retry (%d consecutive): %s",
                self._edge_consec_failures,
                last_exc,
            )
            if self._edge_consec_failures >= 2:
                self._edge_offline_until = time.monotonic() + 20.0

        if self._piper_info is not None:
            return self._synthesize_piper(text)
        return None

    def _speak_pyttsx3(self, text: str) -> None:
        from sirva.tools.com_utils import windows_com_context

        try:
            import pyttsx3

            with windows_com_context():
                engine = pyttsx3.init()
                self._active_sapi_engine = engine
                chosen_id = _select_female_sapi_voice(engine)
                if chosen_id:
                    logger.debug("Using female SAPI5 fallback voice: %s", chosen_id)
                engine.setProperty("rate", 182)
                if self._on_amplitude:
                    self._on_amplitude(0.55)
                engine.say(text)
                engine.runAndWait()
                try:
                    engine.stop()
                except Exception:
                    pass
        except Exception as exc:
            logger.debug("pyttsx3 fallback failed: %s", exc)
        finally:
            self._active_sapi_engine = None
            if self._on_amplitude:
                self._on_amplitude(0.0)

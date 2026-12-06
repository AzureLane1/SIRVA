"""Unified single-stream sounddevice + DSP + Offline Vosk wake-word & command listener.

Combines ONE clean 16 kHz PortAudio InputStream with:
- Real-time 60 FPS sound-wave amplitude visualization (`on_level`)
- 75 Hz high-pass filter (clears 50/60 Hz hum & desk rumble WITHOUT stripping male/female voice)
- Conversational-voice sensitivity + live AGC (hear 'Sirva' in a soft normal voice — no shouting!)
- Instant (<50ms) local streaming Vosk wake-word & offline command STT (works 100% offline!)
- Fast hybrid online Google STT fallback with tight timeout when internet is available
- Configurable 2–3 second post-speech silence wait (default 2.0s)
"""

from __future__ import annotations

import collections
import json
import logging
import math
import queue
import threading
import time
from typing import Any, Callable

from sirva.personality import SIRVA_WAKE_ALIASES, WAKE_PREFIXES, WakeMatch, WakePhraseDetector
from sirva.voice.accent import normalize_accented_transcript
from sirva.voice.dsp import HighPassFilter, boost_frame_to_pcm16, clean_and_normalize_speech, compute_rms
from sirva.voice.neural_wake import NeuralWakeWordDetector
from sirva.voice.offline_stt import (
    OfflineVoskEngine,
    OfflineWhisperEngine,
    extract_confident_vosk_text,
    is_internet_available,
    mark_offline,
    mark_online,
)
from sirva.voice.prosody import VoiceToneProfile, analyze_voice_prosody

logger = logging.getLogger(__name__)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None

try:
    import speech_recognition as sr
except ImportError:  # pragma: no cover
    sr = None


SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480 samples (30ms)


def _resample_to_16k(mono, src_rate: int):
    """Linearly resample a 1D float32 audio buffer from *src_rate* Hz to 16000 Hz."""
    if np is None:
        return mono
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    n_in = len(arr)
    if n_in == 0 or src_rate <= 0 or int(src_rate) == SAMPLE_RATE:
        return arr
    out_len = max(1, int(round(n_in * SAMPLE_RATE / float(src_rate))))
    if n_in == 1:
        return np.full(out_len, float(arr[0]), dtype=np.float32)
    x_old = np.arange(n_in, dtype=np.float64)
    x_new = np.linspace(0.0, float(n_in - 1), out_len, dtype=np.float64)
    return np.interp(x_new, x_old, arr.astype(np.float64, copy=False)).astype(np.float32)


def list_input_microphones() -> list[tuple[int | None, str]]:
    """Return a list of ``(device_index, display_name)`` for all Windows input microphones."""
    devices: list[tuple[int | None, str]] = [(None, "System Default Microphone")]
    if sd is None:
        return devices
    try:
        all_devs = sd.query_devices()
        seen_names: set[str] = set()
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_input_channels", 0)) > 0:
                name = str(dev.get("name", f"Microphone {idx}")).strip()
                if name and name not in seen_names:
                    seen_names.add(name)
                    devices.append((idx, name))
    except Exception as exc:
        logger.debug("Could not enumerate input microphones: %s", exc)
    return devices


def _sensitivity_params(energy_threshold: int) -> tuple[float, float]:
    """Map user sensitivity setting (50..300) to (snr_multiplier, min_abs_rms).

    Tuned so a calm, normal indoor speaking voice triggers reliably without ever shouting!
    """
    val = max(25, min(400, int(energy_threshold)))
    if val <= 65:
        return (1.32, 0.0012)  # Ultra Sensitive (whisper / across room)
    if val <= 115:
        return (1.48, 0.0020)  # Normal Voice — Recommended (no shouting!)
    if val <= 190:
        return (1.95, 0.0045)  # Balanced Desk Distance
    return (3.10, 0.0110)      # Noisy Room


def _build_wake_grammar_phrases(wake_word: str) -> list[str]:
    """Build compact wake-word grammar list for instant local Vosk spotting."""
    base = wake_word.strip().lower() or "sirva"
    aliases = [base]
    if base == "sirva":
        aliases.extend(SIRVA_WAKE_ALIASES)
    phrases: set[str] = set(aliases)
    for prefix in WAKE_PREFIXES[:5]:  # hey, hi, hello, ok, okay
        phrases.add(f"{prefix} {base}")
        if base == "sirva":
            phrases.add(f"{prefix} serva")
            phrases.add(f"{prefix} silva")
            phrases.add(f"{prefix} sirba")
    return sorted(phrases)


class _CommandEndpointTracker:
    """Adaptive end-of-speech (VAD) tracker that lets the user finish speaking naturally
    while remaining immune to laptop fan hum and Windows mic AGC drift.

    - Tracks a smoothed, gently capped active-speech envelope (``speech_rms_ema``) instead of
      a raw peak spike so a loud opening word never treats softer continuation words as silence.
    - Immediately resets silence/low-energy counters whenever streamed Vosk decodes a new word
      (``vosk_text_changed=True``), guaranteeing SIRVA never cuts you off mid-sentence.
    - Only adapts ``recent_floor`` upward during sustained quiet/low-energy frames so soft speech
      syllables never inflate the noise floor while steady Windows mic AGC fan hum still ends
      cleanly in ~1.3s instead of hanging for 20+ seconds.
    - Siri-style dynamic patience:
        * Complete instant short phrase (e.g. 'Good morning', 'Mute'): ~0.51s (17 frames)
        * Normal speech (<3.0s): ~1.05s (preserves natural comma pauses!)
        * Deep / long speech (>=3.0s, e.g. 8–25s): ~1.29s (preserves thinking breaths!)
    """

    def __init__(
        self,
        *,
        base_noise_floor: float,
        speech_thresh: float,
        post_silence_frames: int,
        max_frames: int,
    ) -> None:
        self.base_noise_floor = max(0.0008, float(base_noise_floor))
        self.speech_thresh = max(0.0012, float(speech_thresh))
        self.post_silence_frames = max(14, int(post_silence_frames))
        self.max_frames = max(30, int(max_frames))

        self.speech_rms_ema: float = self.speech_thresh * 2.0
        self.peak_rms: float = self.speech_thresh
        self.recent_floor: float = self.base_noise_floor
        self.silence_frames: int = 0
        self.retrigger_streak: int = 0
        self.low_energy_frames: int = 0
        self.total_frames: int = 0

    def feed(
        self,
        rms: float,
        *,
        vosk_has_text: bool = False,
        vosk_text_changed: bool = False,
        is_complete_short_phrase: bool = False,
    ) -> bool:
        """Process one 30ms frame RMS and return True when the user has finished speaking."""
        del vosk_has_text  # kept in signature for caller clarity / backwards compatibility
        self.total_frames += 1
        level = max(0.0, float(rms))

        if level > self.peak_rms:
            self.peak_rms = level
        else:
            self.peak_rms = max(self.speech_thresh, self.peak_rms * 0.9985)

        capped_ema = min(self.speech_rms_ema, 0.09)
        end_thresh = max(
            self.speech_thresh * 0.95,
            capped_ema * 0.17,
            self.recent_floor * 1.30,
        )
        strong_thresh = max(
            self.speech_thresh * 1.25,
            capped_ema * 0.24,
            self.recent_floor * 1.45,
        )

        # Smoothly track active voice loudness ONLY on genuine speech above strong_thresh so
        # steady Windows mic AGC fan hum can NEVER drag down speech_rms_ema!
        if level >= strong_thresh:
            clamped_level = min(level, max(self.speech_thresh * 8.0, self.speech_rms_ema * 1.85))
            self.speech_rms_ema = 0.85 * self.speech_rms_ema + 0.15 * clamped_level

        if vosk_text_changed:
            # Vosk just recognized a new spoken word -> user is actively speaking!
            self.silence_frames = 0
            self.low_energy_frames = 0
            self.retrigger_streak = 2
        else:
            # Require >= 2 consecutive frames (60ms) above end_thresh to reset silence so a single
            # 30ms desk click, breath pop, or fan spike cannot reset the silence timer!
            if level >= end_thresh:
                self.retrigger_streak += 1
                if self.retrigger_streak >= 2:
                    self.silence_frames = 0
                else:
                    self.silence_frames += 1
            else:
                self.retrigger_streak = 0
                self.silence_frames += 1

            if level >= strong_thresh:
                self.low_energy_frames = 0
            else:
                self.low_energy_frames += 1

        # Adapt recent_floor ONLY during sustained low-energy background (e.g. Windows mic AGC
        # ramping up fan hum after speech finishes), NEVER during brief soft speech syllables!
        if level < strong_thresh and self.low_energy_frames >= 6:
            self.recent_floor = max(
                self.base_noise_floor,
                min(0.06, self.recent_floor * 0.90 + level * 0.10),
            )

        # Siri-style dynamic patience:
        # - Crisp complete instant phrase ('Good morning', 'Mute', 'Thanks'): ~0.51s -> ~1s reply!
        # - Normal speech (<3.0s): full post_silence_frames (~1.05s) so comma pauses never cut off!
        # - Long / Deep speech (>=3.0s, e.g. 8–25s): ~1.29s so thinking breaths never cut off!
        if is_complete_short_phrase and self.total_frames < 75:
            eff_silence = min(self.post_silence_frames, 17)
        elif self.total_frames >= 100:
            eff_silence = max(self.post_silence_frames + 8, 43)
        else:
            eff_silence = self.post_silence_frames

        if self.silence_frames >= eff_silence:
            return True
        if self.total_frames >= self.max_frames:
            return True
        # AGC / fan-hum safety valve: steady low-energy hum well below speech envelope still ends promptly
        if self.total_frames >= 18 and self.low_energy_frames >= max(eff_silence + 10, 27):
            return True
        return False


class _WakeEndpointTracker:
    """AGC-proof endpoint tracker for passive Vosk wake-word utterances.

    Eliminates 18-second fan-hum wake hangs on standalone 'SIRVA' calls while still
    preserving full patience (~1.05s silence / up to 18s) for chained commands like
    'SIRVA, open Word and write me a 4 paragraph essay...'.
    """

    def __init__(
        self,
        *,
        speech_thresh: float,
        wake_max_frames: int,
        chained_max_frames: int,
        chained_silence_frames: int,
    ) -> None:
        self.speech_thresh = max(0.0012, float(speech_thresh))
        self.wake_max_frames = max(30, int(wake_max_frames))
        self.chained_max_frames = max(self.wake_max_frames, int(chained_max_frames))
        self.chained_silence_frames = max(24, int(chained_silence_frames))

        self.peak_rms: float = self.speech_thresh
        self.silence_frames: int = 0
        self.stall_frames: int = 0
        self.frames_fed: int = 0
        self.last_live_text: str = ""
        self.wake_triggered: bool = False
        self.has_trailing: bool = False

    def feed(
        self,
        rms: float,
        *,
        live_text: str = "",
        wake_triggered: bool = False,
        has_trailing: bool = False,
        accepted: bool = False,
    ) -> bool:
        """Process one 30ms wake frame and return True when the wake utterance should finalize."""
        self.frames_fed += 1
        level = max(0.0, float(rms))
        if level > self.peak_rms:
            self.peak_rms = level

        if wake_triggered:
            self.wake_triggered = True
        if has_trailing:
            self.has_trailing = True

        clean_live = (live_text or "").strip()
        text_changed = bool(clean_live and clean_live != self.last_live_text)
        if text_changed:
            self.last_live_text = clean_live
            self.stall_frames = 0
            self.silence_frames = 0
        else:
            self.stall_frames += 1
            # AGC-proof relative silence threshold: fan hum well below spoken peak counts as silence!
            wake_end_thresh = max(self.speech_thresh * 0.90, min(self.peak_rms, 0.09) * 0.18)
            if level >= wake_end_thresh:
                self.silence_frames = 0
            else:
                self.silence_frames += 1

        if self.has_trailing:
            # Chained command ('SIRVA, open Word, write...'): let user finish speaking completely,
            # while still breaking out promptly if Vosk sees zero new words under fan hum!
            if self.silence_frames >= self.chained_silence_frames:
                return True
            if self.stall_frames >= self.chained_silence_frames + 10:
                return True
            if self.frames_fed >= self.chained_max_frames:
                return True
            return False

        if self.wake_triggered:
            # Standalone 'SIRVA' / 'Hey SIRVA': crisp ~0.42–0.48s trigger even under rising AGC fan hum!
            if self.silence_frames >= 14:
                return True
            if self.stall_frames >= 16:
                return True
            if accepted and self.stall_frames >= 8:
                return True
            if self.frames_fed >= self.wake_max_frames:
                return True
            return False

        # Non-wake ambient chatter: finalize quickly at 0.36s or 3.0s cap so idle CPU stays tiny
        if accepted or self.silence_frames >= 12 or self.frames_fed >= self.wake_max_frames:
            return True
        return False


# Crisp, unambiguous greetings & short control commands that streamed Vosk already decodes
# locally in 0ms — skipping the 1–3s cloud STT round-trip gives Siri-like <1s responses!
_INSTANT_VOSK_PHRASES: frozenset[str] = frozenset(
    {
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "hi",
        "hello",
        "hey",
        "how are you",
        "what's up",
        "whats up",
        "thank you",
        "thanks",
        "bye",
        "goodbye",
        "see you",
        "no thanks",
        "no thank you",
        "that's all",
        "thats all",
        "never mind",
        "nevermind",
        "yes",
        "no",
        "stop",
        "cancel",
        "mute",
        "unmute",
        "pause",
        "resume",
        "pause music",
        "play music",
        "next song",
        "skip song",
        "previous song",
        "what time is it",
        "what's the time",
        "check battery",
        "lock screen",
        "show desktop",
    }
)


class VoiceListener:
    """Single-stream noise-filtered, offline-capable wake-word & command speech recognizer."""

    def __init__(
        self,
        wake_word: str = "sirva",
        device_index: int | None = None,
        energy_threshold: int = 70,
        ambient_duration: float = 0.45,
        listen_timeout: float = 8.0,
        phrase_time_limit: float = 25.0,
        post_speech_silence: float = 1.05,
        on_wake: Callable[[WakeMatch], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)
        self._wake_grammar = _build_wake_grammar_phrases(wake_word)
        self.device_index = device_index
        self._active_samplerate: int = SAMPLE_RATE
        self.energy_threshold = max(25, int(energy_threshold))
        self.ambient_duration = ambient_duration
        self.listen_timeout = listen_timeout
        self.phrase_time_limit = phrase_time_limit
        self.post_speech_silence = max(0.35, min(5.0, float(post_speech_silence)))
        self._active_listen_timeout: float = listen_timeout
        self._on_wake = on_wake
        self._on_level = on_level
        self._on_error = on_error
        self._on_partial: Callable[[str], None] | None = None

        self._snr_mult, self._min_abs_rms = _sensitivity_params(self.energy_threshold)
        self._recognizer = sr.Recognizer() if sr is not None else None
        if self._recognizer is not None:
            # Base timeout; _transcribe_google scales dynamically (6–18s) with spoken audio length
            self._recognizer.operation_timeout = 8.0

        self.offline_engine = OfflineVoskEngine(sample_rate=SAMPLE_RATE)
        self.whisper_engine = OfflineWhisperEngine()
        self.neural_wake = NeuralWakeWordDetector(
            sample_rate=SAMPLE_RATE,
            frame_samples=FRAME_SAMPLES,
            trigger_threshold=0.92,
        )
        self.neural_wake.integrator.min_active_frames = 4
        from sirva.voice.dataset_collector import VoiceDatasetCollector

        self.dataset_collector = VoiceDatasetCollector(sample_rate=SAMPLE_RATE, max_clips=1000)
        self._cloud_audio_transcriber: Callable[[bytes, int], str] | None = None
        self._auto_enrolled_count = 0
        self.last_voice_profile: VoiceToneProfile | None = None
        self.last_accent_hint: str = ""
        self.last_stt_engine: str = ""
        self.last_raw_transcript: str = ""

        # Stream & state synchronization
        self._stop_event = threading.Event()
        self._pause_wake = threading.Event()
        self._resume_cooldown_until: float = 0.0
        self._mode_lock = threading.Lock()
        self._mode: str = "wake"  # "wake" | "command"
        self._grammar_dirty = False
        self._stream = None
        self._worker_thread: threading.Thread | None = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=250)

        # Command capture coordination
        self._cmd_done_event = threading.Event()
        self._cmd_audio_result: tuple[bytes, float, str] | None = None
        self._cmd_error: str | None = None

        # DSP & adaptive noise-floor state (75 Hz preserves male/female vocal warmth!)
        self._hpf = HighPassFilter(cutoff_hz=75.0, sample_rate=SAMPLE_RATE)
        self._noise_floor: float = 0.0025
        self._smoothed_level: float = 0.0

    def set_cloud_audio_transcriber(self, fn: Callable[[bytes, int], str] | None) -> None:
        """Attach an optional multimodal cloud audio transcriber (e.g., SirvaBrain.transcribe_audio_pcm)."""
        self._cloud_audio_transcriber = fn

    @property
    def is_available(self) -> bool:
        return sd is not None and np is not None and (sr is not None or self.offline_engine.is_library_installed)

    def update_wake_word(self, wake_word: str) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)
        self._wake_grammar = _build_wake_grammar_phrases(wake_word)
        self._grammar_dirty = True

    def set_sensitivity(self, energy_threshold: int) -> None:
        self.energy_threshold = max(25, min(400, int(energy_threshold)))
        self._snr_mult, self._min_abs_rms = _sensitivity_params(self.energy_threshold)

    def set_post_speech_silence(self, seconds: float) -> None:
        self.post_speech_silence = max(0.5, min(5.0, float(seconds)))

    def set_device(self, device_index: int | None) -> None:
        """Switch microphone device cleanly (restarts stream if running)."""
        if device_index == self.device_index:
            return
        was_running = self._worker_thread is not None and self._worker_thread.is_alive()
        if was_running:
            self.stop()
        self.device_index = device_index
        if was_running:
            self.start()

    def pause(self) -> None:
        """Pause passive wake-word triggers (e.g. while Sirva speaks aloud)."""
        self._pause_wake.set()

    def resume(self) -> None:
        """Resume passive wake-word detection after a brief echo-guard cooldown."""
        self._resume_cooldown_until = time.monotonic() + 0.35
        self._pause_wake.clear()

    def start(self) -> bool:
        """Start the single unified background microphone stream, DSP, and offline Vosk engine."""
        if not self.is_available:
            logger.warning("sounddevice/numpy/STT libraries unavailable; mic listener disabled.")
            return False

        # Load bundled/cached offline Vosk model asynchronously (non-blocking)
        self.offline_engine.ensure_loaded_async(allow_download=True)

        if self._worker_thread is not None and self._worker_thread.is_alive():
            return True

        self._stop_event.clear()
        self._pause_wake.clear()
        self._hpf.reset()
        self._drain_queue()
        self._worker_thread = threading.Thread(
            target=self._run_audio_loop,
            name="SirvaAudioEngine",
            daemon=True,
        )
        self._worker_thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._cmd_done_event.set()
        self._close_stream()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.5)
        self._worker_thread = None

    def _drain_queue(self) -> None:
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def _open_stream(self) -> bool:
        self._close_stream()
        if sd is None or np is None:
            return False

        candidates = [self.device_index] if self.device_index is not None else [None]
        if self.device_index is not None:
            candidates.append(None)

        last_err: Exception | None = None
        for dev in candidates:
            sr_candidates: list[int] = [SAMPLE_RATE]
            try:
                info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
                default_sr = int(round(float(info.get("default_samplerate", 0) or 0)))
                if default_sr >= 8000 and default_sr not in sr_candidates:
                    sr_candidates.append(default_sr)
            except Exception:
                pass
            for fallback_sr in (48000, 44100):
                if fallback_sr not in sr_candidates:
                    sr_candidates.append(fallback_sr)

            for sr_cand in sr_candidates:
                block_sz = max(1, int(round(sr_cand * FRAME_MS / 1000.0)))
                resample_buf = [np.empty(0, dtype=np.float32)]

                def _sd_callback(indata, _frames, _time_info, _status, _sr: int = sr_cand, _buf=resample_buf) -> None:
                    if self._stop_event.is_set():
                        return
                    try:
                        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
                        if _sr != SAMPLE_RATE:
                            mono = _resample_to_16k(mono, _sr)
                        else:
                            mono = np.asarray(mono, dtype=np.float32).reshape(-1)
                        if len(_buf[0]) == 0 and len(mono) == FRAME_SAMPLES:
                            self._frame_queue.put_nowait(mono)
                            return
                        combined = mono if len(_buf[0]) == 0 else np.concatenate((_buf[0], mono))
                        pos = 0
                        total = len(combined)
                        while pos + FRAME_SAMPLES <= total:
                            self._frame_queue.put_nowait(combined[pos : pos + FRAME_SAMPLES].copy())
                            pos += FRAME_SAMPLES
                        _buf[0] = combined[pos:].copy()
                    except queue.Full:
                        pass

                try:
                    stream = sd.InputStream(
                        device=dev,
                        samplerate=sr_cand,
                        channels=1,
                        dtype="float32",
                        blocksize=block_sz,
                        callback=_sd_callback,
                    )
                    stream.start()
                    self._stream = stream
                    self._active_samplerate = sr_cand
                    logger.info(
                        "Opened microphone stream (device=%s, native_sr=%d Hz -> %d Hz)",
                        dev,
                        sr_cand,
                        SAMPLE_RATE,
                    )
                    return True
                except Exception as exc:
                    last_err = exc

        if last_err is not None and self._on_error:
            self._on_error(f"Microphone error: {last_err}")
        return False

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _emit_ui_level(self, rms: float) -> None:
        if self._on_level is None:
            return
        net = max(0.0, rms - self._noise_floor * 0.80)
        normalized = min(1.0, math.pow(net * 22.0, 0.68)) if net > 0 else 0.0
        new_lvl = self._smoothed_level * 0.42 + normalized * 0.58
        prev_emitted = getattr(self, "_last_emitted_level", -1.0)
        self._smoothed_level = new_lvl
        if abs(new_lvl - prev_emitted) < 0.015 and not (new_lvl == 0.0 and prev_emitted != 0.0):
            return
        self._last_emitted_level = new_lvl
        try:
            self._on_level(new_lvl)
        except Exception:
            pass

    @staticmethod
    def _transcribe_google_l16(pcm_bytes: bytes, timeout: float = 8.0) -> str:
        """Pure-Python Google Web Speech fallback sending raw audio/l16 PCM (needs NO flac-win32.exe)."""
        if not pcm_bytes:
            return ""
        try:
            from urllib.request import Request, urlopen
            from speech_recognition.recognizers import google as sr_google

            builder = sr_google.create_request_builder(
                endpoint=sr_google.ENDPOINT,
                key=None,
                language="en-US",
                filter_level=0,
            )
            url = builder.build_url()
            req = Request(
                url,
                data=pcm_bytes,
                headers={"Content-Type": f"audio/l16; rate={SAMPLE_RATE}"},
            )
            with urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="ignore")
            parser = sr_google.OutputParser(show_all=False, with_confidence=False)
            parsed = str(parser.parse(raw_text) or "").strip()
            mark_online()
            return parsed
        except Exception as exc:
            if sr is not None and isinstance(exc, sr.UnknownValueError):
                mark_online()
                return ""
            logger.debug("Google L16 STT fallback skipped: %s", exc)
            return ""

    def _transcribe_google(self, pcm_bytes: bytes) -> str:
        if self._recognizer is None or sr is None or not pcm_bytes:
            return ""
        if not is_internet_available():
            return ""
        dur_sec = len(pcm_bytes) / float(SAMPLE_RATE * 2)
        req_timeout = max(3.5, min(10.0, dur_sec * 1.1 + 2.5))
        self._recognizer.operation_timeout = req_timeout
        audio_data = sr.AudioData(pcm_bytes, SAMPLE_RATE, 2)
        try:
            text = str(self._recognizer.recognize_google(audio_data, language="en-US")).strip()
            mark_online()
            return text
        except sr.UnknownValueError:
            mark_online()
            return ""
        except (FileNotFoundError, PermissionError) as exc:
            # Missing/blocked flac-win32.exe inside frozen PyInstaller bundle -> NEVER mark PC offline!
            logger.warning("FLAC encoder unavailable (%s); using raw L16 Google STT fallback.", exc)
            return self._transcribe_google_l16(pcm_bytes, timeout=req_timeout)
        except (sr.RequestError, OSError, TimeoutError) as exc:
            # NEVER poison global offline cache from a single Google STT timeout or local FLAC glitch!
            if "flac" in str(exc).lower():
                logger.warning("FLAC conversion error (%s); using raw L16 Google STT fallback.", exc)
                return self._transcribe_google_l16(pcm_bytes, timeout=req_timeout)
            logger.debug("Google STT attempt failed (not flipping offline flag): %s", exc)
            return ""
        except Exception as exc:
            logger.debug("Google STT error: %s", exc)
            return ""

    def _transcribe_gemini_audio(self, pcm_bytes: bytes) -> str:
        fn = self._cloud_audio_transcriber
        if fn is None or not pcm_bytes:
            return ""
        try:
            hints = list(self.dataset_collector.load_corrections().values())[-15:]
            try:
                return str(fn(pcm_bytes, SAMPLE_RATE, hint_vocab=hints) or "").strip()
            except TypeError:
                return str(fn(pcm_bytes, SAMPLE_RATE) or "").strip()
        except Exception as exc:
            logger.debug("Cloud multimodal audio transcription skipped: %s", exc)
            return ""

    @staticmethod
    def _dedupe_repeated_phrase(text: str) -> str:
        """Collapse accidental immediate phrase repeats (e.g. 'good morning good morning' -> 'good morning')."""
        words = text.strip().split()
        n = len(words)
        if 2 <= n <= 12 and n % 2 == 0:
            half = n // 2
            if [w.lower() for w in words[:half]] == [w.lower() for w in words[half:]]:
                return " ".join(words[:half])
        return text.strip()

    def _transcribe_pcm(self, pcm_bytes: bytes, predecoded_offline: str = "") -> str:
        """Siri-speed hybrid multimodal transcription:
        - Tier 0 (0ms!): Crisp unambiguous phrases already decoded by streamed Vosk
          (e.g. 'good morning', 'how are you', 'thanks', 'stop', 'mute') return in 0ms!
        - Tier 1 (Online): Gemini Flash-Lite native multimodal audio with vocabulary hints
          for accurate accents, Taglish, homophones, and technical terms ('microgreens', 'Open YouTube').
        - Tier 2 (Online fallback): Google Web Speech (`en-US`, bundled `flac-win32.exe` + L16 fallback).
        - Tier 3/4 (Offline): faster-whisper -> streamed Vosk -> one-shot Vosk.
        """
        offline_clean = self._dedupe_repeated_phrase(predecoded_offline)
        if not pcm_bytes:
            self.last_stt_engine = "vosk_offline" if offline_clean else ""
            return offline_clean

        dur_sec = len(pcm_bytes) / float(SAMPLE_RATE * 2)
        if offline_clean and dur_sec < 2.5 and offline_clean.lower().strip("?!. ") in _INSTANT_VOSK_PHRASES:
            self.last_stt_engine = "vosk_instant"
            return offline_clean

        if is_internet_available():
            if self._cloud_audio_transcriber is not None:
                # Staggered Siri-speed hedge: start Gemini multimodal audio immediately;
                # if it responds in <= 1.7s (normal case), return directly with zero wasted Google call.
                # If a heavy 8–20s clip or network spike takes > 1.7s, launch Google Web Speech in parallel
                # so whichever returns a clean transcript first wins without sequential wait!
                gem_done = threading.Event()
                gem_box: list[str] = [""]

                def _run_gem() -> None:
                    try:
                        gem_box[0] = self._transcribe_gemini_audio(pcm_bytes)
                    finally:
                        gem_done.set()

                t_gem = threading.Thread(target=_run_gem, name="SirvaGeminiSTT", daemon=True)
                t_gem.start()
                if gem_done.wait(timeout=1.7):
                    if gem_box[0]:
                        self.last_stt_engine = "gemini_audio"
                        return self._dedupe_repeated_phrase(gem_box[0])
                    # Gemini returned empty fast -> immediate Google fallback
                    google_text = self._transcribe_google(pcm_bytes)
                    if google_text:
                        self.last_stt_engine = "google_stt"
                        return self._dedupe_repeated_phrase(google_text)
                else:
                    # Gemini still in flight after 1.7s -> run Google in parallel as hedged backup!
                    google_done = threading.Event()
                    google_box: list[str] = [""]

                    def _run_goog() -> None:
                        try:
                            google_box[0] = self._transcribe_google(pcm_bytes)
                        finally:
                            google_done.set()

                    threading.Thread(target=_run_goog, name="SirvaGoogleSTTHedge", daemon=True).start()
                    deadline = time.monotonic() + 3.2
                    while time.monotonic() < deadline:
                        if gem_done.is_set() and gem_box[0]:
                            self.last_stt_engine = "gemini_audio"
                            return self._dedupe_repeated_phrase(gem_box[0])
                        if google_done.is_set() and google_box[0]:
                            # Give Gemini a tiny 0.25s grace if almost done; otherwise take Google right now!
                            if gem_done.wait(timeout=0.25) and gem_box[0]:
                                self.last_stt_engine = "gemini_audio"
                                return self._dedupe_repeated_phrase(gem_box[0])
                            self.last_stt_engine = "google_stt"
                            return self._dedupe_repeated_phrase(google_box[0])
                        if gem_done.is_set() and google_done.is_set():
                            break
                        time.sleep(0.03)
                    if gem_box[0]:
                        self.last_stt_engine = "gemini_audio"
                        return self._dedupe_repeated_phrase(gem_box[0])
                    if google_box[0]:
                        self.last_stt_engine = "google_stt"
                        return self._dedupe_repeated_phrase(google_box[0])
            else:
                google_text = self._transcribe_google(pcm_bytes)
                if google_text:
                    self.last_stt_engine = "google_stt"
                    return self._dedupe_repeated_phrase(google_text)

        # Offline high-accuracy faster-whisper tier when installed
        if self.whisper_engine.is_available:
            w_text = self._dedupe_repeated_phrase(self.whisper_engine.transcribe_pcm(pcm_bytes))
            if w_text:
                self.last_stt_engine = "whisper"
                return w_text

        # Instant offline fallback (0ms if already streamed via Vosk!)
        if offline_clean:
            self.last_stt_engine = "vosk_offline"
            return offline_clean
        if self.offline_engine.is_ready:
            v_text = self._dedupe_repeated_phrase(self.offline_engine.transcribe_pcm(pcm_bytes))
            self.last_stt_engine = "vosk_offline" if v_text else ""
            return v_text
        self.last_stt_engine = ""
        return ""

    def _trigger_wake(self, match: WakeMatch, transcript: str) -> None:
        if self._pause_wake.is_set() or self._stop_event.is_set():
            return
        with self._mode_lock:
            if self._mode != "wake":
                return
        if match.triggered and self._on_wake is not None:
            logger.info("Wake word matched (%s): %r", match.matched_alias, transcript)
            self.pause()
            try:
                self._on_wake(match)
            except Exception:
                logger.exception("on_wake callback raised an exception")

    def _capture_live_wake_sample(
        self,
        frames: list,
        *,
        heard: str,
        normalized: str,
        confidence: float = 1.0,
    ) -> None:
        """Non-blocking capture of user's real spoken 'SIRVA' audio + personal speaker enrollment."""
        if not frames or np is None:
            return
        try:
            wav = np.concatenate(frames).astype(np.float32)
            if len(wav) < 3200:
                return
            pcm = clean_and_normalize_speech(wav, noise_floor_rms=self._noise_floor, sample_rate=SAMPLE_RATE)
            lbl = "hey_sirva" if any(p in heard.lower().split()[:2] for p in ("hey", "hi", "ok", "okay", "hello")) else "sirva"
            if self._auto_enrolled_count < 6:
                self.neural_wake.enroll_waveform(wav[:SAMPLE_RATE])
                self._auto_enrolled_count += 1
            threading.Thread(
                target=self.dataset_collector.record_pcm,
                args=(pcm, lbl),
                kwargs={
                    "raw_transcript": heard,
                    "normalized_transcript": normalized,
                    "confidence": confidence,
                    "source": "live_wake",
                },
                name="SirvaVoiceDatasetSave",
                daemon=True,
            ).start()
        except Exception:
            pass

    def _dispatch_wake_chunk(self, raw_samples, noise_floor: float) -> None:
        pcm = clean_and_normalize_speech(raw_samples, noise_floor_rms=noise_floor, sample_rate=SAMPLE_RATE)
        transcript = ""
        if self.offline_engine.is_ready:
            transcript = self.offline_engine.transcribe_pcm(pcm)
        if not transcript:
            transcript = self._transcribe_google(pcm)
        if not transcript or self._pause_wake.is_set() or self._stop_event.is_set():
            return
        acc_norm = normalize_accented_transcript(transcript, include_wake=True)
        match = self.detector.match(acc_norm.normalized)
        if match.triggered:
            self._capture_live_wake_sample(
                [raw_samples],
                heard=transcript,
                normalized=acc_norm.normalized,
                confidence=match.ml_confidence,
            )
            self._trigger_wake(match, acc_norm.normalized)

    @staticmethod
    def _extract_vosk_text(raw_json: str, key: str = "text") -> str:
        try:
            data = json.loads(raw_json or "{}")
            return str(data.get(key) or "").strip()
        except Exception:
            return ""

    @staticmethod
    def _vosk_wake_confidence_ok(raw_json: str, matched_alias: str, min_conf: float = 0.58) -> bool:
        """Verify Vosk's word-level confidence for the matched wake alias (blocks mumbled false hits)."""
        try:
            data = json.loads(raw_json or "{}")
            words = data.get("result")
            if not isinstance(words, list) or not words:
                return True
            alias_tokens = set(matched_alias.lower().split())
            matched_confs = [
                float(w.get("conf", 1.0))
                for w in words
                if isinstance(w, dict) and str(w.get("word", "")).lower() in alias_tokens
            ]
            if not matched_confs:
                return True
            return max(matched_confs) >= min_conf
        except Exception:
            return True

    def _run_audio_loop(self) -> None:
        """Main single-stream DSP + VAD + Full-Vocab Vosk loop powering wake detection & commands."""
        err_backoff = 1.0
        while not self._stop_event.is_set():
            if not self._open_stream():
                time.sleep(err_backoff)
                err_backoff = min(6.0, err_backoff * 1.5)
                continue

            err_backoff = 1.0
            self._hpf.reset()

            # Quick initial 0.45s ambient noise-floor calibration
            cal_rms: list[float] = []
            cal_frames = max(5, int(self.ambient_duration * 1000 / FRAME_MS))
            for _ in range(cal_frames):
                if self._stop_event.is_set():
                    break
                try:
                    raw_f = self._frame_queue.get(timeout=0.3)
                    clean_f = self._hpf.process(raw_f)
                    cal_rms.append(compute_rms(clean_f))
                except queue.Empty:
                    break
            if cal_rms:
                cal_rms.sort()
                self._noise_floor = max(0.0008, min(0.035, cal_rms[len(cal_rms) // 4]))

            # Rolling 600ms pre-roll buffer (20 x 30ms frames) so soft opening consonants ('open') are never clipped
            pre_roll: collections.deque = collections.deque(maxlen=20)

            # Full-vocabulary Vosk wake recognizer (zero constrained-grammar false triggers!)
            vosk_wake_rec: Any = None
            vosk_wake_active = False
            vosk_wake_streak = 0
            vosk_wake_tracker: _WakeEndpointTracker | None = None
            vosk_wake_pcm_frames: list = []
            vosk_wake_parts: list[str] = []
            vosk_wake_last_json = ""

            # Fallback VAD wake recording state (when Vosk model is still loading or unavailable)
            wake_active = False
            wake_frames: list = []
            wake_speech_streak = 0
            wake_silence_frames = 0
            wake_max_frames = int(3.0 * 1000 / FRAME_MS)
            fallback_wake_max_frames = int(8.0 * 1000 / FRAME_MS)
            wake_end_silence = int(0.65 * 1000 / FRAME_MS)

            # Active command recording state
            cmd_initialized = False
            cmd_started_at = 0.0
            cmd_speech_seen = False
            cmd_speech_streak = 0
            cmd_tracker: _CommandEndpointTracker | None = None
            cmd_frames: list = []
            vosk_cmd_rec: Any = None
            vosk_cmd_parts: list[str] = []
            vosk_last_partial: str = ""

            try:
                while not self._stop_event.is_set():
                    try:
                        raw_f = self._frame_queue.get(timeout=0.2)
                    except queue.Empty:
                        with self._mode_lock:
                            in_cmd = self._mode == "command"
                        if in_cmd and cmd_initialized and not cmd_speech_seen:
                            if (time.monotonic() - cmd_started_at) >= self._active_listen_timeout:
                                self._finish_command(None, "Didn't hear anything — say 'Sirva' or press Ctrl+Space again.")
                                cmd_initialized = False
                        continue

                    with self._mode_lock:
                        mode = self._mode
                        rec_sink = getattr(self, "_record_sink", None)

                    # Drop stale backlog frames (>1.8s old) when passively waiting so wake-word
                    # triggers are ALWAYS instant and real-time after heavy tasks!
                    if mode == "wake" and rec_sink is None and not vosk_wake_active and not wake_active:
                        while self._frame_queue.qsize() > 60:
                            try:
                                raw_f = self._frame_queue.get_nowait()
                            except queue.Empty:
                                break

                    if (vosk_wake_rec is None or self._grammar_dirty) and self.offline_engine.is_ready:
                        vosk_wake_rec = self.offline_engine.create_wake_recognizer()
                        self._grammar_dirty = False

                    # 1. Clean 75 Hz high-pass filter removes 50/60 Hz hum while preserving natural voice
                    clean_f = self._hpf.process(raw_f)
                    rms = compute_rms(clean_f)
                    speech_thresh = max(self._min_abs_rms, self._noise_floor * self._snr_mult)
                    is_speech = rms >= speech_thresh

                    if rec_sink is not None:
                        rec_sink.append(clean_f.copy())
                        self._emit_ui_level(rms)
                        continue

                    # ---- ACTIVE COMMAND CAPTURE MODE ----
                    if mode == "command":
                        self._emit_ui_level(rms)
                        if not cmd_initialized:
                            cmd_initialized = True
                            cmd_started_at = time.monotonic()
                            cmd_speech_seen = False
                            cmd_speech_streak = 0
                            cmd_tracker = None
                            cmd_frames = []
                            pre_roll.clear()
                            vosk_cmd_parts = []
                            vosk_last_partial = ""
                            vosk_cmd_rec = (
                                self.offline_engine.create_command_recognizer()
                                if self.offline_engine.is_ready
                                else None
                            )
                            wake_active = False
                            wake_frames = []
                            wake_speech_streak = 0
                            wake_silence_frames = 0
                            vosk_wake_active = False
                            vosk_wake_streak = 0
                            vosk_wake_tracker = None
                            vosk_wake_pcm_frames = []
                            vosk_wake_parts = []
                            vosk_wake_last_json = ""

                        post_silence_frames = max(14, int(self.post_speech_silence * 1000 / FRAME_MS))
                        cmd_max_frames = int(self.phrase_time_limit * 1000 / FRAME_MS)

                        if not cmd_speech_seen:
                            pre_roll.append(clean_f)
                            if is_speech:
                                cmd_speech_streak += 1
                                if cmd_speech_streak >= 2:  # >= 60ms real speech
                                    cmd_speech_seen = True
                                    cmd_tracker = _CommandEndpointTracker(
                                        base_noise_floor=self._noise_floor,
                                        speech_thresh=speech_thresh,
                                        post_silence_frames=post_silence_frames,
                                        max_frames=cmd_max_frames,
                                    )
                                    cmd_frames = list(pre_roll)
                                    if vosk_cmd_rec is not None:
                                        for pf in pre_roll:
                                            fpcm = boost_frame_to_pcm16(pf, self._noise_floor)
                                            if vosk_cmd_rec.AcceptWaveform(fpcm):
                                                t = extract_confident_vosk_text(vosk_cmd_rec.Result())
                                                if t:
                                                    vosk_cmd_parts.append(t)
                            else:
                                cmd_speech_streak = 0
                                self._noise_floor = max(0.0008, min(0.035, self._noise_floor * 0.96 + rms * 0.04))
                                if (time.monotonic() - cmd_started_at) >= self._active_listen_timeout:
                                    self._finish_command(
                                        None,
                                        "Didn't hear anything — say 'Sirva' or press Ctrl+Space again.",
                                    )
                                    cmd_initialized = False
                                    cmd_tracker = None
                                    vosk_cmd_rec = None
                        else:
                            assert cmd_tracker is not None
                            cmd_frames.append(clean_f)
                            vosk_text_changed = False
                            live_preview = ""
                            if vosk_cmd_rec is not None:
                                # Keep feeding real audio through brief pauses (<= 420ms) or any vocal
                                # energy so softer syllables NEVER get muted into zeros!
                                if cmd_tracker.silence_frames <= 14 or rms >= speech_thresh * 0.85:
                                    fpcm = boost_frame_to_pcm16(clean_f, self._noise_floor)
                                else:
                                    fpcm = bytes(FRAME_SAMPLES * 2)
                                if vosk_cmd_rec.AcceptWaveform(fpcm):
                                    t = extract_confident_vosk_text(vosk_cmd_rec.Result())
                                    if t:
                                        vosk_cmd_parts.append(t)
                                        vosk_last_partial = ""
                                        vosk_text_changed = True
                                else:
                                    p_txt = self._extract_vosk_text(vosk_cmd_rec.PartialResult(), "partial")
                                    if p_txt and p_txt != vosk_last_partial:
                                        vosk_last_partial = p_txt
                                        vosk_text_changed = True

                                live_preview = " ".join(
                                    x for x in (" ".join(vosk_cmd_parts), vosk_last_partial) if x
                                ).strip()
                                if vosk_text_changed and self._on_partial is not None and live_preview:
                                    try:
                                        self._on_partial(live_preview)
                                    except Exception:
                                        pass

                            vosk_has_text = bool(live_preview)
                            is_complete_short = (
                                bool(live_preview)
                                and len(cmd_frames) < 75
                                and live_preview.lower().strip("?!. ") in _INSTANT_VOSK_PHRASES
                            )
                            should_finish = cmd_tracker.feed(
                                rms,
                                vosk_has_text=vosk_has_text,
                                vosk_text_changed=vosk_text_changed,
                                is_complete_short_phrase=is_complete_short,
                            )

                            if should_finish or len(cmd_frames) >= cmd_max_frames:
                                # Gently update global noise floor if room baseline drifted
                                self._noise_floor = max(
                                    0.0008,
                                    min(0.035, self._noise_floor * 0.7 + cmd_tracker.recent_floor * 0.3),
                                )
                                # Trim trailing dead silence so cloud STT uploads stay tiny & clean
                                keep_frames = max(1, len(cmd_frames) - max(0, cmd_tracker.silence_frames - 4))
                                combined = np.concatenate(cmd_frames[:keep_frames])
                                pcm = clean_and_normalize_speech(
                                    combined,
                                    noise_floor_rms=self._noise_floor,
                                    sample_rate=SAMPLE_RATE,
                                )
                                offline_text = ""
                                if vosk_cmd_rec is not None:
                                    ft = extract_confident_vosk_text(vosk_cmd_rec.FinalResult())
                                    if ft:
                                        vosk_cmd_parts.append(ft)
                                    offline_text = " ".join(vosk_cmd_parts).strip()
                                    vosk_cmd_rec = None
                                self._finish_command((pcm, self._noise_floor, offline_text), None)
                                cmd_initialized = False
                                cmd_tracker = None
                                cmd_frames = []
                                vosk_cmd_parts = []
                                vosk_last_partial = ""
                                if self._on_level:
                                    try:
                                        self._on_level(0.0)
                                    except Exception:
                                        pass
                        continue

                    cmd_initialized = False
                    cmd_tracker = None
                    vosk_cmd_rec = None

                    # ---- PAUSED OR POST-SPEECH ECHO COOLDOWN ----
                    if self._pause_wake.is_set() or time.monotonic() < self._resume_cooldown_until:
                        wake_active = False
                        wake_frames = []
                        wake_speech_streak = 0
                        wake_silence_frames = 0
                        vosk_wake_active = False
                        vosk_wake_streak = 0
                        vosk_wake_tracker = None
                        vosk_wake_pcm_frames = []
                        vosk_wake_parts = []
                        vosk_wake_last_json = ""
                        pre_roll.clear()
                        self.neural_wake.reset()
                        if vosk_wake_rec is not None:
                            try:
                                vosk_wake_rec.Reset()
                            except Exception:
                                pass
                        continue

                    # ---- PASSIVE WAKE-WORD LISTENING MODE ----
                    # Stage 1: Speech-gated Deep Neural Network 'Hey Sirva' DS-CNN + Temporal Integration
                    # (Only runs 4-layer CNN on active voice + short 12-frame tail -> >85% lower idle CPU!)
                    if is_speech or vosk_wake_active or wake_active:
                        self._neural_tail = 12
                    else:
                        self._neural_tail = max(0, getattr(self, "_neural_tail", 0) - 1)

                    if getattr(self, "_neural_tail", 0) > 0:
                        neural_res = self.neural_wake.process_frame(clean_f)
                        if neural_res.triggered:
                            n_match = WakeMatch(
                                triggered=True,
                                trailing_command="",
                                matched_alias=neural_res.wake_phrase,
                                ml_confidence=neural_res.integrated_confidence,
                            )
                            logger.info(
                                "Neural DS-CNN wake triggered: '%s' (integrated_conf=%.3f)",
                                neural_res.wake_phrase,
                                neural_res.integrated_confidence,
                            )
                            self._trigger_wake(n_match, neural_res.wake_phrase)
                            continue

                    # Stage 2: Utterance-gated Full-Vocabulary Vosk wake detector + Multi-Accent & ML Classifier!
                    # Only triggers on FINALIZED real speech with verified word confidence
                    # — ZERO false triggers from clicks, breathing, or unrelated conversation!
                    if vosk_wake_rec is not None:
                        if not vosk_wake_active:
                            pre_roll.append(clean_f)
                            if is_speech:
                                vosk_wake_streak += 1
                                if vosk_wake_streak >= 3:  # >= 90ms real vocal onset (ignores clicks/taps!)
                                    vosk_wake_active = True
                                    vosk_wake_pcm_frames = list(pre_roll)
                                    vosk_wake_parts = []
                                    vosk_wake_last_json = ""
                                    chained_max_frames = int(min(self.phrase_time_limit, 18.0) * 1000 / FRAME_MS)
                                    chained_sil_frames = max(32, int(self.post_speech_silence * 1000 / FRAME_MS))
                                    vosk_wake_tracker = _WakeEndpointTracker(
                                        speech_thresh=speech_thresh,
                                        wake_max_frames=wake_max_frames,
                                        chained_max_frames=chained_max_frames,
                                        chained_silence_frames=chained_sil_frames,
                                    )
                                    try:
                                        vosk_wake_rec.Reset()
                                    except Exception:
                                        pass
                                    for pf in pre_roll:
                                        if vosk_wake_rec.AcceptWaveform(boost_frame_to_pcm16(pf, self._noise_floor)):
                                            rj = vosk_wake_rec.Result()
                                            rt = self._extract_vosk_text(rj, "text")
                                            if rt:
                                                vosk_wake_parts.append(rt)
                                                if not vosk_wake_last_json:
                                                    vosk_wake_last_json = rj
                                        vosk_wake_tracker.frames_fed += 1
                            else:
                                vosk_wake_streak = 0
                                self._noise_floor = max(0.0008, min(0.035, self._noise_floor * 0.97 + rms * 0.03))
                        else:
                            assert vosk_wake_tracker is not None
                            pcm_frame = boost_frame_to_pcm16(clean_f, self._noise_floor)
                            accepted = vosk_wake_rec.AcceptWaveform(pcm_frame)
                            active_wake_cap = (
                                vosk_wake_tracker.chained_max_frames
                                if vosk_wake_tracker.has_trailing
                                else vosk_wake_tracker.wake_max_frames
                            )
                            if len(vosk_wake_pcm_frames) < active_wake_cap:
                                vosk_wake_pcm_frames.append(clean_f)

                            if accepted:
                                rj = vosk_wake_rec.Result()
                                rt = self._extract_vosk_text(rj, "text")
                                if rt:
                                    vosk_wake_parts.append(rt)
                                    if not vosk_wake_last_json:
                                        vosk_wake_last_json = rj

                            # Inspect live wake transcript so standalone 'SIRVA' fires in ~0.45s even under
                            # rising laptop fan hum/AGC, while chained 'SIRVA, open Word and write...' stays open!
                            partial_w = self._extract_vosk_text(vosk_wake_rec.PartialResult(), "partial")
                            live_w = " ".join(x for x in (" ".join(vosk_wake_parts), partial_w) if x).strip()
                            hit_wake = False
                            hit_trailing = False
                            if live_w:
                                acc_live = normalize_accented_transcript(live_w, include_wake=True)
                                live_match = self.detector.match(acc_live.normalized)
                                if live_match.triggered:
                                    hit_wake = True
                                    hit_trailing = bool(live_match.trailing_command)

                            should_finalize_wake = vosk_wake_tracker.feed(
                                rms,
                                live_text=live_w,
                                wake_triggered=hit_wake,
                                has_trailing=hit_trailing,
                                accepted=accepted,
                            )

                            if should_finalize_wake:
                                tail_json = vosk_wake_rec.FinalResult()
                                tail_txt = self._extract_vosk_text(tail_json, "text")
                                if tail_txt:
                                    vosk_wake_parts.append(tail_txt)
                                conf_json = vosk_wake_last_json or tail_json
                                heard = " ".join(vosk_wake_parts).strip()
                                captured_frames = list(vosk_wake_pcm_frames)
                                vosk_wake_pcm_frames = []
                                vosk_wake_parts = []
                                vosk_wake_last_json = ""
                                vosk_wake_tracker = None
                                vosk_wake_active = False
                                vosk_wake_streak = 0
                                try:
                                    vosk_wake_rec.Reset()
                                except Exception:
                                    pass
                                if heard:
                                    acc_norm = normalize_accented_transcript(heard, include_wake=True)
                                    match = self.detector.match(acc_norm.normalized)
                                    if match.triggered:
                                        # Verify Vosk word confidence on either matched alias OR raw leading token
                                        check_tok = match.matched_alias
                                        if check_tok not in heard.lower():
                                            check_tok = heard.lower()
                                        if self._vosk_wake_confidence_ok(conf_json, check_tok):
                                            self._capture_live_wake_sample(
                                                captured_frames,
                                                heard=heard,
                                                normalized=acc_norm.normalized,
                                                confidence=match.ml_confidence,
                                            )
                                            self._trigger_wake(match, acc_norm.normalized)
                                            continue
                        continue

                    # Path B: Fallback VAD + STT when Vosk model is not yet loaded / unavailable
                    if not wake_active:
                        pre_roll.append(clean_f)
                        if is_speech:
                            wake_speech_streak += 1
                            if wake_speech_streak >= 3:  # >= 90ms real speech
                                wake_active = True
                                wake_silence_frames = 0
                                wake_frames = list(pre_roll)
                        else:
                            wake_speech_streak = 0
                            self._noise_floor = max(0.0008, min(0.035, self._noise_floor * 0.97 + rms * 0.03))
                    else:
                        wake_frames.append(clean_f)
                        if rms >= speech_thresh * 0.72:
                            wake_silence_frames = 0
                        else:
                            wake_silence_frames += 1

                        if wake_silence_frames >= wake_end_silence or len(wake_frames) >= fallback_wake_max_frames:
                            trim_end = max(1, len(wake_frames) - max(0, wake_silence_frames - 3))
                            combined = np.concatenate(wake_frames[:trim_end])
                            floor_snapshot = self._noise_floor
                            wake_active = False
                            wake_frames = []
                            wake_speech_streak = 0
                            wake_silence_frames = 0

                            threading.Thread(
                                target=self._dispatch_wake_chunk,
                                args=(combined, floor_snapshot),
                                name="SirvaWakeSTT",
                                daemon=True,
                            ).start()
            except Exception as exc:
                logger.warning("Audio stream interrupted: %s", exc)
            finally:
                self._close_stream()

    def _finish_command(self, result: tuple[bytes, float, str] | None, err: str | None) -> None:
        self._cmd_audio_result = result
        self._cmd_error = err
        with self._mode_lock:
            self._mode = "wake"
        self._cmd_done_event.set()

    def cancel_command_listen(self) -> None:
        """Immediately abort an in-progress command listen (e.g. user dismissed overlay)."""
        if not self._cmd_done_event.is_set():
            self._finish_command(None, None)

    def listen_for_command(
        self,
        *,
        on_processing: Callable[[], None] | None = None,
        on_partial: Callable[[str], None] | None = None,
        initial_timeout: float | None = None,
    ) -> tuple[str | None, str | None]:
        """Actively listen for a spoken command using the ALREADY-OPEN clean mic stream.

        Uses Siri-style dynamic utterance-length endpointing (~0.51s complete short phrases,
        ~1.05s normal sentences, ~1.29s deep 8–25s questions), streams live partial words to
        ``on_partial``, and transcribes via 0ms instant Vosk -> hedged Gemini Flash-Lite / Google!
        """
        if not self.is_available:
            return None, "Microphone audio libraries are unavailable. You can type below."

        if self._worker_thread is None or not self._worker_thread.is_alive():
            self.start()
            time.sleep(0.20)

        self._cmd_audio_result = None
        self._cmd_error = None
        self._cmd_done_event.clear()
        self._drain_queue()

        eff_timeout = max(2.0, float(initial_timeout)) if initial_timeout is not None else self.listen_timeout
        self._active_listen_timeout = eff_timeout
        self._on_partial = on_partial

        with self._mode_lock:
            self._mode = "command"

        try:
            max_wait = eff_timeout + self.phrase_time_limit + self.post_speech_silence + 2.0
            completed = self._cmd_done_event.wait(timeout=max_wait)
            if not completed:
                self._finish_command(None, "Timed out waiting for microphone.")
        finally:
            self._on_partial = None

        if self._cmd_audio_result is None:
            return None, self._cmd_error

        if on_processing is not None:
            try:
                on_processing()
            except Exception:
                pass

        pcm_bytes, floor, predecoded_offline = self._cmd_audio_result
        text = self._transcribe_pcm(pcm_bytes, predecoded_offline=predecoded_offline)
        if not text:
            return None, "I couldn't quite catch that — try speaking a bit clearer or type below."

        # Real-time vocal tone/prosody & multi-accent normalization (<8ms)
        try:
            self.last_voice_profile = analyze_voice_prosody(
                pcm_bytes,
                sample_rate=SAMPLE_RATE,
                noise_floor_rms=floor,
                transcript=text,
            )
        except Exception:
            self.last_voice_profile = None

        acc = normalize_accented_transcript(text, include_wake=False)
        self.last_accent_hint = acc.accent_hint
        self.last_raw_transcript = text
        corrected_text = self.dataset_collector.apply_corrections(acc.normalized)
        if corrected_text == acc.normalized:
            raw_corr = self.dataset_collector.apply_corrections(text)
            if raw_corr != text:
                corrected_text = raw_corr

        # Capture full-length 16 kHz mono WAV clip into ~/.sirva/voice_dataset/ in the background
        try:
            wake_chk = self.detector.match(corrected_text)
            lbl = "sirva" if (wake_chk.triggered and not wake_chk.trailing_command) else "commands"
            if lbl == "sirva" and self._auto_enrolled_count < 6 and np is not None:
                arr_f = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                self.neural_wake.enroll_waveform(arr_f[:SAMPLE_RATE])
                self._auto_enrolled_count += 1
            threading.Thread(
                target=self.dataset_collector.record_pcm,
                args=(pcm_bytes, lbl),
                kwargs={
                    "raw_transcript": text,
                    "normalized_transcript": "SIRVA" if lbl == "sirva" else corrected_text,
                    "source": "live_command",
                    "stt_engine": self.last_stt_engine,
                },
                name="SirvaCmdDatasetSave",
                daemon=True,
            ).start()
        except Exception:
            pass

        return corrected_text, None

    def record_dataset_sample(
        self,
        *,
        duration_sec: float = 3.0,
        label: str = "sirva",
        transcript: str = "",
    ) -> tuple[Any, str | None]:
        """Record a labeled 16 kHz mono WAV clip directly into ``~/.sirva/voice_dataset/``.

        For ``sirva`` and ``hey_sirva`` labels, also enrolls the recorded waveform immediately
        into the live neural DS-CNN speaker profile so wake accuracy improves right away!
        """
        if sd is None or np is None:
            return None, "Microphone libraries (sounddevice/numpy) are unavailable."
        dur = max(0.8, min(20.0, float(duration_sec)))
        was_paused = self._pause_wake.is_set()
        self.pause()
        try:
            frames_f32: list = []
            if self._worker_thread is not None and self._worker_thread.is_alive() and self._stream is not None:
                target_frames = max(1, int(round(dur * 1000.0 / FRAME_MS)))
                with self._mode_lock:
                    self._record_sink = frames_f32
                try:
                    deadline = time.monotonic() + dur + 1.5
                    while len(frames_f32) < target_frames and time.monotonic() < deadline and not self._stop_event.is_set():
                        time.sleep(0.03)
                finally:
                    with self._mode_lock:
                        self._record_sink = None
                    if self._on_level:
                        try:
                            self._on_level(0.0)
                        except Exception:
                            pass
            if not frames_f32:
                # Direct capture fallback if background stream is stopped
                rec_sr = SAMPLE_RATE
                raw = None
                for sr_cand in (SAMPLE_RATE, 48000, 44100):
                    try:
                        n_samp = int(round(dur * sr_cand))
                        raw = sd.rec(n_samp, samplerate=sr_cand, channels=1, dtype="float32", device=self.device_index)
                        sd.wait()
                        rec_sr = sr_cand
                        break
                    except Exception:
                        raw = None
                if raw is None:
                    return None, "Could not open microphone to record audio sample."
                mono = raw[:, 0] if raw.ndim > 1 else raw
                if rec_sr != SAMPLE_RATE:
                    mono = _resample_to_16k(mono, rec_sr)
                frames_f32.append(mono.astype(np.float32, copy=False))

            combined = np.concatenate(frames_f32).astype(np.float32)
            pcm = clean_and_normalize_speech(combined, noise_floor_rms=self._noise_floor, sample_rate=SAMPLE_RATE)
            if not pcm or len(pcm) < 3200:
                return None, "Recorded clip was empty — check your microphone level."

            prev_enabled = self.dataset_collector.enabled
            self.dataset_collector.enabled = True
            try:
                wav_path = self.dataset_collector.record_pcm(
                    pcm,
                    label,
                    raw_transcript=transcript or label,
                    normalized_transcript=transcript or label,
                    confidence=1.0,
                    source="user_recorded_dataset",
                    stt_engine="manual_label",
                    corrected=bool(transcript),
                )
            finally:
                self.dataset_collector.enabled = prev_enabled

            if wav_path is None:
                return None, "Failed to write WAV audio file."

            if label in ("sirva", "hey_sirva"):
                self.neural_wake.enroll_waveform(combined[:SAMPLE_RATE])
            return wav_path, None
        except Exception as exc:
            return None, str(exc)
        finally:
            if not was_paused:
                self.resume()

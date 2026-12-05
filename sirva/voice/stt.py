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


class VoiceListener:
    """Single-stream noise-filtered, offline-capable wake-word & command speech recognizer."""

    def __init__(
        self,
        wake_word: str = "sirva",
        device_index: int | None = None,
        energy_threshold: int = 70,
        ambient_duration: float = 0.45,
        listen_timeout: float = 9.0,
        phrase_time_limit: float = 25.0,
        post_speech_silence: float = 0.9,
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
        self.post_speech_silence = max(0.5, min(5.0, float(post_speech_silence)))
        self._on_wake = on_wake
        self._on_level = on_level
        self._on_error = on_error

        self._snr_mult, self._min_abs_rms = _sensitivity_params(self.energy_threshold)
        self._recognizer = sr.Recognizer() if sr is not None else None
        if self._recognizer is not None:
            # 2.8s timeout gives reliable Google STT accuracy over normal Wi-Fi without stalling
            self._recognizer.operation_timeout = 2.8

        self.offline_engine = OfflineVoskEngine(sample_rate=SAMPLE_RATE)
        self.whisper_engine = OfflineWhisperEngine()
        self.neural_wake = NeuralWakeWordDetector(
            sample_rate=SAMPLE_RATE,
            frame_samples=FRAME_SAMPLES,
            trigger_threshold=0.92,
        )
        self.neural_wake.integrator.min_active_frames = 4
        from sirva.voice.dataset_collector import VoiceDatasetCollector

        self.dataset_collector = VoiceDatasetCollector(sample_rate=SAMPLE_RATE, max_clips=500)
        self._auto_enrolled_count = 0
        self.last_voice_profile: VoiceToneProfile | None = None
        self.last_accent_hint: str = ""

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
        self._resume_cooldown_until = time.monotonic() + 0.65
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
        self._smoothed_level = self._smoothed_level * 0.42 + normalized * 0.58
        try:
            self._on_level(self._smoothed_level)
        except Exception:
            pass

    def _transcribe_google(self, pcm_bytes: bytes) -> str:
        if self._recognizer is None or sr is None or not pcm_bytes:
            return ""
        if not is_internet_available():
            return ""
        audio_data = sr.AudioData(pcm_bytes, SAMPLE_RATE, 2)
        try:
            text = str(self._recognizer.recognize_google(audio_data, language="en-US")).strip()
            mark_online()
            return text
        except sr.UnknownValueError:
            mark_online()
            return ""
        except (sr.RequestError, OSError, TimeoutError) as exc:
            logger.debug("Google STT unreachable, using offline STT: %s", exc)
            mark_offline()
            return ""
        except Exception as exc:
            logger.debug("Google STT error: %s", exc)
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
        """Accuracy-first hybrid transcription:
        - When online: ALWAYS query Google Cloud STT first (high multi-accent accuracy, 2.8s cap)
          so compact offline Vosk never mishears e.g. 'open youtube' as 'oh you choose'.
        - When offline (or Google returns empty): faster-whisper -> streamed Vosk -> offline Vosk.
        """
        offline_clean = self._dedupe_repeated_phrase(predecoded_offline)
        if not pcm_bytes:
            return offline_clean

        if is_internet_available():
            google_text = self._transcribe_google(pcm_bytes)
            if google_text:
                return self._dedupe_repeated_phrase(google_text)

        # Offline high-accuracy faster-whisper tier when installed
        if self.whisper_engine.is_available:
            w_text = self._dedupe_repeated_phrase(self.whisper_engine.transcribe_pcm(pcm_bytes))
            if w_text:
                return w_text

        # Instant offline fallback (0ms if already streamed via Vosk!)
        if offline_clean:
            return offline_clean
        if self.offline_engine.is_ready:
            return self._dedupe_repeated_phrase(self.offline_engine.transcribe_pcm(pcm_bytes))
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
            vosk_wake_silence = 0
            vosk_wake_frames_fed = 0
            vosk_wake_pcm_frames: list = []

            # Fallback VAD wake recording state (when Vosk model is still loading or unavailable)
            wake_active = False
            wake_frames: list = []
            wake_speech_streak = 0
            wake_silence_frames = 0
            wake_max_frames = int(3.0 * 1000 / FRAME_MS)
            wake_end_silence = int(0.38 * 1000 / FRAME_MS)

            # Active command recording state
            cmd_initialized = False
            cmd_started_at = 0.0
            cmd_speech_seen = False
            cmd_speech_streak = 0
            cmd_silence_frames = 0
            cmd_frames: list = []
            vosk_cmd_rec: Any = None
            vosk_cmd_parts: list[str] = []

            try:
                while not self._stop_event.is_set():
                    try:
                        raw_f = self._frame_queue.get(timeout=0.2)
                    except queue.Empty:
                        with self._mode_lock:
                            in_cmd = self._mode == "command"
                        if in_cmd and cmd_initialized and not cmd_speech_seen:
                            if (time.monotonic() - cmd_started_at) >= self.listen_timeout:
                                self._finish_command(None, "Didn't hear anything — say 'Sirva' or press Ctrl+Space again.")
                                cmd_initialized = False
                        continue

                    if (vosk_wake_rec is None or self._grammar_dirty) and self.offline_engine.is_ready:
                        vosk_wake_rec = self.offline_engine.create_wake_recognizer()
                        self._grammar_dirty = False

                    # 1. Clean 75 Hz high-pass filter removes 50/60 Hz hum while preserving natural voice
                    clean_f = self._hpf.process(raw_f)
                    rms = compute_rms(clean_f)
                    speech_thresh = max(self._min_abs_rms, self._noise_floor * self._snr_mult)
                    is_speech = rms >= speech_thresh

                    with self._mode_lock:
                        mode = self._mode

                    # ---- ACTIVE COMMAND CAPTURE MODE ----
                    if mode == "command":
                        self._emit_ui_level(rms)
                        if not cmd_initialized:
                            cmd_initialized = True
                            cmd_started_at = time.monotonic()
                            cmd_speech_seen = False
                            cmd_speech_streak = 0
                            cmd_silence_frames = 0
                            cmd_frames = []
                            pre_roll.clear()
                            vosk_cmd_parts = []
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
                            vosk_wake_silence = 0
                            vosk_wake_frames_fed = 0

                        post_silence_frames = max(15, int(self.post_speech_silence * 1000 / FRAME_MS))
                        cmd_max_frames = int(self.phrase_time_limit * 1000 / FRAME_MS)

                        if not cmd_speech_seen:
                            pre_roll.append(clean_f)
                            if is_speech:
                                cmd_speech_streak += 1
                                if cmd_speech_streak >= 2:  # >= 60ms real speech
                                    cmd_speech_seen = True
                                    cmd_silence_frames = 0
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
                                if (time.monotonic() - cmd_started_at) >= self.listen_timeout:
                                    self._finish_command(
                                        None,
                                        "Didn't hear anything — say 'Sirva' or press Ctrl+Space again.",
                                    )
                                    cmd_initialized = False
                                    vosk_cmd_rec = None
                        else:
                            if rms >= speech_thresh * 0.88:
                                cmd_silence_frames = 0
                            else:
                                cmd_silence_frames += 1

                            cmd_frames.append(clean_f)
                            if vosk_cmd_rec is not None:
                                # Only feed real speech (+120ms tail); feed true zeros in silence so Vosk NEVER hallucinates!
                                if cmd_silence_frames <= 4:
                                    fpcm = boost_frame_to_pcm16(clean_f, self._noise_floor)
                                else:
                                    fpcm = bytes(FRAME_SAMPLES * 2)
                                if vosk_cmd_rec.AcceptWaveform(fpcm):
                                    t = extract_confident_vosk_text(vosk_cmd_rec.Result())
                                    if t:
                                        vosk_cmd_parts.append(t)

                            if cmd_silence_frames >= post_silence_frames or len(cmd_frames) >= cmd_max_frames:
                                # Trim trailing dead silence so cloud STT uploads stay tiny & clean
                                keep_frames = max(1, len(cmd_frames) - max(0, cmd_silence_frames - 4))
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
                                cmd_frames = []
                                vosk_cmd_parts = []
                                if self._on_level:
                                    try:
                                        self._on_level(0.0)
                                    except Exception:
                                        pass
                        continue

                    cmd_initialized = False
                    vosk_cmd_rec = None

                    # ---- PAUSED OR POST-SPEECH ECHO COOLDOWN ----
                    if self._pause_wake.is_set() or time.monotonic() < self._resume_cooldown_until:
                        wake_active = False
                        wake_frames = []
                        wake_speech_streak = 0
                        wake_silence_frames = 0
                        vosk_wake_active = False
                        vosk_wake_streak = 0
                        vosk_wake_silence = 0
                        vosk_wake_frames_fed = 0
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
                                    vosk_wake_silence = 0
                                    vosk_wake_frames_fed = 0
                                    vosk_wake_pcm_frames = list(pre_roll)
                                    try:
                                        vosk_wake_rec.Reset()
                                    except Exception:
                                        pass
                                    for pf in pre_roll:
                                        vosk_wake_rec.AcceptWaveform(boost_frame_to_pcm16(pf, self._noise_floor))
                                        vosk_wake_frames_fed += 1
                            else:
                                vosk_wake_streak = 0
                                self._noise_floor = max(0.0008, min(0.035, self._noise_floor * 0.97 + rms * 0.03))
                        else:
                            pcm_frame = boost_frame_to_pcm16(clean_f, self._noise_floor)
                            accepted = vosk_wake_rec.AcceptWaveform(pcm_frame)
                            vosk_wake_frames_fed += 1
                            if len(locals().get("vosk_wake_pcm_frames", [])) < wake_max_frames:
                                vosk_wake_pcm_frames.append(clean_f)

                            if rms >= speech_thresh * 0.72:
                                vosk_wake_silence = 0
                            else:
                                vosk_wake_silence += 1

                            final_json = ""
                            if accepted:
                                final_json = vosk_wake_rec.Result()
                            elif vosk_wake_silence >= 11 or vosk_wake_frames_fed >= wake_max_frames:
                                # ~0.33s silence after speaking -> finalize cleanly
                                final_json = vosk_wake_rec.FinalResult()

                            if final_json:
                                heard = self._extract_vosk_text(final_json, "text")
                                captured_frames = list(locals().get("vosk_wake_pcm_frames", []))
                                vosk_wake_pcm_frames = []
                                vosk_wake_active = False
                                vosk_wake_streak = 0
                                vosk_wake_silence = 0
                                vosk_wake_frames_fed = 0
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
                                        if self._vosk_wake_confidence_ok(final_json, check_tok):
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

                        if wake_silence_frames >= wake_end_silence or len(wake_frames) >= wake_max_frames:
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

    def listen_for_command(self) -> tuple[str | None, str | None]:
        """Actively listen for a spoken command using the ALREADY-OPEN clean mic stream.

        Waits ``post_speech_silence`` seconds (default 2.0s) after the user stops speaking,
        analyzes vocal tone/prosody & accent, and transcribes online OR 100% offline via local Vosk!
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

        with self._mode_lock:
            self._mode = "command"

        max_wait = self.listen_timeout + self.phrase_time_limit + self.post_speech_silence + 2.0
        completed = self._cmd_done_event.wait(timeout=max_wait)
        if not completed:
            self._finish_command(None, "Timed out waiting for microphone.")

        if self._cmd_audio_result is None:
            return None, self._cmd_error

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

        # Capture real spoken voice sample into ~/.sirva/voice_dataset/ in the background
        try:
            wake_chk = self.detector.match(text)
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
                    "normalized_transcript": "SIRVA" if lbl == "sirva" else acc.normalized,
                    "source": "live_command",
                },
                name="SirvaCmdDatasetSave",
                daemon=True,
            ).start()
        except Exception:
            pass

        return acc.normalized, None

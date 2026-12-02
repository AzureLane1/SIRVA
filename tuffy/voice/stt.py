"""Unified single-stream sounddevice + DSP wake-word & command listener.

Fixes Windows dual-stream microphone conflicts (sounddevice vs PyAudio) by running ONE
clean 16 kHz PortAudio InputStream for:
- Real-time 60 FPS sound-wave amplitude visualization (`on_level`)
- 120 Hz high-pass filter + adaptive noise-floor Voice Activity Detection (clears fan/room noise)
- Continuous wake-word listening ("Tuffy" / "Taffy") with 450ms pre-roll buffer
- Active command recording with configurable 2–3 second post-speech silence wait (default 2.5s)
"""

from __future__ import annotations

import collections
import logging
import math
import queue
import threading
import time
from typing import Callable

from tuffy.personality import WakeMatch, WakePhraseDetector
from tuffy.voice.dsp import HighPassFilter, clean_and_normalize_speech, compute_rms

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
                # Skip duplicate Windows mapper aliases with identical names
                if name and name not in seen_names:
                    seen_names.add(name)
                    devices.append((idx, name))
    except Exception as exc:
        logger.debug("Could not enumerate input microphones: %s", exc)
    return devices


def _sensitivity_params(energy_threshold: int) -> tuple[float, float]:
    """Map user sensitivity setting (50..300) to (snr_multiplier, min_abs_rms)."""
    val = max(25, min(400, int(energy_threshold)))
    if val <= 65:
        return (1.75, 0.0040)  # Ultra Far-Field (quiet / across room)
    if val <= 115:
        return (2.10, 0.0065)  # Far-Field Recommended
    if val <= 190:
        return (2.65, 0.0100)  # Balanced Desk Distance
    return (3.30, 0.0160)      # Noisy Room


class VoiceListener:
    """Single-stream noise-filtered wake-word & command speech recognizer."""

    def __init__(
        self,
        wake_word: str = "tuffy",
        device_index: int | None = None,
        energy_threshold: int = 90,
        ambient_duration: float = 0.5,
        listen_timeout: float = 9.0,
        phrase_time_limit: float = 25.0,
        post_speech_silence: float = 2.5,
        on_wake: Callable[[WakeMatch], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)
        self.device_index = device_index
        self.energy_threshold = max(25, int(energy_threshold))
        self.ambient_duration = ambient_duration
        self.listen_timeout = listen_timeout
        self.phrase_time_limit = phrase_time_limit
        self.post_speech_silence = max(0.8, min(5.0, float(post_speech_silence)))
        self._on_wake = on_wake
        self._on_level = on_level
        self._on_error = on_error

        self._snr_mult, self._min_abs_rms = _sensitivity_params(self.energy_threshold)
        self._recognizer = sr.Recognizer() if sr is not None else None

        # Stream & state synchronization
        self._stop_event = threading.Event()
        self._pause_wake = threading.Event()
        self._mode_lock = threading.Lock()
        self._mode: str = "wake"  # "wake" | "command"
        self._stream = None
        self._worker_thread: threading.Thread | None = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=250)

        # Command capture coordination
        self._cmd_done_event = threading.Event()
        self._cmd_audio_result: tuple[bytes, float] | None = None
        self._cmd_error: str | None = None

        # DSP & adaptive noise-floor state
        self._hpf = HighPassFilter(cutoff_hz=120.0, sample_rate=SAMPLE_RATE)
        self._noise_floor: float = 0.006
        self._smoothed_level: float = 0.0

    @property
    def is_available(self) -> bool:
        return sd is not None and np is not None and sr is not None

    def update_wake_word(self, wake_word: str) -> None:
        self.detector = WakePhraseDetector(wake_word=wake_word)

    def set_sensitivity(self, energy_threshold: int) -> None:
        self.energy_threshold = max(25, min(400, int(energy_threshold)))
        self._snr_mult, self._min_abs_rms = _sensitivity_params(self.energy_threshold)

    def set_post_speech_silence(self, seconds: float) -> None:
        self.post_speech_silence = max(0.8, min(5.0, float(seconds)))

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
        """Pause passive wake-word triggers (e.g. while Tuffy speaks aloud)."""
        self._pause_wake.set()

    def resume(self) -> None:
        """Resume passive wake-word detection."""
        self._pause_wake.clear()

    def start(self) -> bool:
        """Start the single unified background microphone stream & VAD processor."""
        if not self.is_available:
            logger.warning("sounddevice/numpy/SpeechRecognition unavailable; mic listener disabled.")
            return False
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return True

        self._stop_event.clear()
        self._pause_wake.clear()
        self._hpf.reset()
        self._drain_queue()
        self._worker_thread = threading.Thread(
            target=self._run_audio_loop,
            name="TuffyAudioEngine",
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

        def _sd_callback(indata, _frames, _time_info, _status) -> None:
            if self._stop_event.is_set():
                return
            try:
                mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
                self._frame_queue.put_nowait(mono)
            except queue.Full:
                pass

        # Try user-selected device first, then fall back to system default if unplugged
        candidates = [self.device_index] if self.device_index is not None else [None]
        if self.device_index is not None:
            candidates.append(None)

        last_err: Exception | None = None
        for dev in candidates:
            try:
                stream = sd.InputStream(
                    device=dev,
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=FRAME_SAMPLES,
                    callback=_sd_callback,
                )
                stream.start()
                self._stream = stream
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
        # Subtract ambient noise floor so the visual wave stays calm in silence and jumps on voice
        net = max(0.0, rms - self._noise_floor * 0.85)
        normalized = min(1.0, math.pow(net * 16.0, 0.72)) if net > 0 else 0.0
        self._smoothed_level = self._smoothed_level * 0.42 + normalized * 0.58
        try:
            self._on_level(self._smoothed_level)
        except Exception:
            pass

    def _transcribe_pcm(self, pcm_bytes: bytes) -> str:
        if self._recognizer is None or sr is None or not pcm_bytes:
            return ""
        audio_data = sr.AudioData(pcm_bytes, SAMPLE_RATE, 2)
        try:
            return str(self._recognizer.recognize_google(audio_data)).strip()
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as exc:
            logger.debug("STT request error: %s", exc)
            return ""
        except Exception as exc:
            logger.debug("STT error: %s", exc)
            return ""

    def _dispatch_wake_chunk(self, raw_samples, noise_floor: float) -> None:
        pcm = clean_and_normalize_speech(raw_samples, noise_floor_rms=noise_floor, sample_rate=SAMPLE_RATE)
        transcript = self._transcribe_pcm(pcm)
        if not transcript or self._pause_wake.is_set() or self._stop_event.is_set():
            return
        with self._mode_lock:
            if self._mode != "wake":
                return
        match = self.detector.match(transcript)
        if match.triggered and self._on_wake is not None:
            logger.info("Wake word matched (%s): %r", match.matched_alias, transcript)
            self.pause()
            try:
                self._on_wake(match)
            except Exception:
                logger.exception("on_wake callback raised an exception")

    def _run_audio_loop(self) -> None:
        """Main single-stream DSP + VAD loop powering BOTH wake detection and command capture."""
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
                # Use 35th percentile so accidental bumps during startup don't inflate the floor
                cal_rms.sort()
                self._noise_floor = max(0.0015, min(0.05, cal_rms[len(cal_rms) // 3]))

            # Rolling 450ms pre-roll buffer (15 x 30ms frames) so start of words is never clipped
            pre_roll: collections.deque = collections.deque(maxlen=15)

            # Wake recording state
            wake_active = False
            wake_frames: list = []
            wake_speech_streak = 0
            wake_silence_frames = 0
            wake_max_frames = int(3.2 * 1000 / FRAME_MS)
            wake_end_silence = int(0.65 * 1000 / FRAME_MS)

            # Active command recording state
            cmd_initialized = False
            cmd_started_at = 0.0
            cmd_speech_seen = False
            cmd_speech_streak = 0
            cmd_silence_frames = 0
            cmd_frames: list = []

            try:
                while not self._stop_event.is_set():
                    try:
                        raw_f = self._frame_queue.get(timeout=0.2)
                    except queue.Empty:
                        # Still check command wait timeout even if frames stall
                        with self._mode_lock:
                            in_cmd = self._mode == "command"
                        if in_cmd and cmd_initialized and not cmd_speech_seen:
                            if (time.monotonic() - cmd_started_at) >= self.listen_timeout:
                                self._finish_command(None, "Didn't hear anything — say 'Tuffy' or press Ctrl+Space again.")
                                cmd_initialized = False
                        continue

                    # 1. Clean 120 Hz high-pass filter removes fan hum / AC / desk rumble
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
                            # Reset wake state so it's clean when we return
                            wake_active = False
                            wake_frames = []
                            wake_speech_streak = 0
                            wake_silence_frames = 0

                        post_silence_frames = max(15, int(self.post_speech_silence * 1000 / FRAME_MS))
                        cmd_max_frames = int(self.phrase_time_limit * 1000 / FRAME_MS)

                        if not cmd_speech_seen:
                            pre_roll.append(clean_f)
                            if is_speech:
                                cmd_speech_streak += 1
                                if cmd_speech_streak >= 3:  # >= 90ms real speech (ignores clicks!)
                                    cmd_speech_seen = True
                                    cmd_silence_frames = 0
                                    cmd_frames = list(pre_roll)
                            else:
                                cmd_speech_streak = 0
                                # Gently update noise floor while waiting for user to speak
                                self._noise_floor = max(0.0012, min(0.05, self._noise_floor * 0.96 + rms * 0.04))
                                if (time.monotonic() - cmd_started_at) >= self.listen_timeout:
                                    self._finish_command(
                                        None,
                                        "Didn't hear anything — say 'Tuffy' or press Ctrl+Space again.",
                                    )
                                    cmd_initialized = False
                        else:
                            cmd_frames.append(clean_f)
                            # Slightly lower sustain threshold so soft endings of sentences aren't clipped
                            if rms >= speech_thresh * 0.78:
                                cmd_silence_frames = 0
                            else:
                                cmd_silence_frames += 1

                            if cmd_silence_frames >= post_silence_frames or len(cmd_frames) >= cmd_max_frames:
                                combined = np.concatenate(cmd_frames)
                                pcm = clean_and_normalize_speech(
                                    combined,
                                    noise_floor_rms=self._noise_floor,
                                    sample_rate=SAMPLE_RATE,
                                )
                                self._finish_command((pcm, self._noise_floor), None)
                                cmd_initialized = False
                                cmd_frames = []
                                if self._on_level:
                                    try:
                                        self._on_level(0.0)
                                    except Exception:
                                        pass
                        continue

                    # If we left command mode externally, reset command flags
                    cmd_initialized = False

                    # ---- PAUSED (e.g. while Tuffy is speaking aloud) ----
                    if self._pause_wake.is_set():
                        wake_active = False
                        wake_frames = []
                        wake_speech_streak = 0
                        wake_silence_frames = 0
                        pre_roll.clear()
                        continue

                    # ---- PASSIVE WAKE-WORD LISTENING MODE ----
                    if not wake_active:
                        pre_roll.append(clean_f)
                        if is_speech:
                            wake_speech_streak += 1
                            if wake_speech_streak >= 3:  # >= 90ms real speech (ignores clicks/taps!)
                                wake_active = True
                                wake_silence_frames = 0
                                wake_frames = list(pre_roll)
                        else:
                            wake_speech_streak = 0
                            # Track ambient room noise smoothly so fans never trigger false speech
                            self._noise_floor = max(0.0012, min(0.05, self._noise_floor * 0.97 + rms * 0.03))
                    else:
                        wake_frames.append(clean_f)
                        if rms >= speech_thresh * 0.78:
                            wake_silence_frames = 0
                        else:
                            wake_silence_frames += 1

                        if wake_silence_frames >= wake_end_silence or len(wake_frames) >= wake_max_frames:
                            # Trim long trailing silence before STT
                            trim_end = max(1, len(wake_frames) - max(0, wake_silence_frames - 4))
                            combined = np.concatenate(wake_frames[:trim_end])
                            floor_snapshot = self._noise_floor
                            wake_active = False
                            wake_frames = []
                            wake_speech_streak = 0
                            wake_silence_frames = 0

                            threading.Thread(
                                target=self._dispatch_wake_chunk,
                                args=(combined, floor_snapshot),
                                name="TuffyWakeSTT",
                                daemon=True,
                            ).start()
            except Exception as exc:
                logger.warning("Audio stream interrupted: %s", exc)
            finally:
                self._close_stream()

    def _finish_command(self, result: tuple[bytes, float] | None, err: str | None) -> None:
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

        Waits ``post_speech_silence`` seconds (default 2.5s) after the user stops speaking
        so complex multi-step sentences are never cut off mid-thought!
        """
        if not self.is_available:
            return None, "Microphone audio libraries are unavailable. You can type below."

        # Ensure background single-stream engine is running (even if wake word was toggled off)
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self.start()
            time.sleep(0.25)

        self._cmd_audio_result = None
        self._cmd_error = None
        self._cmd_done_event.clear()

        with self._mode_lock:
            self._mode = "command"

        # Wait for speech capture + 2.5s post-speech silence to complete
        max_wait = self.listen_timeout + self.phrase_time_limit + self.post_speech_silence + 2.0
        completed = self._cmd_done_event.wait(timeout=max_wait)
        if not completed:
            self._finish_command(None, "Timed out waiting for microphone.")

        if self._cmd_audio_result is None:
            return None, self._cmd_error

        pcm_bytes, _floor = self._cmd_audio_result
        text = self._transcribe_pcm(pcm_bytes)
        if not text:
            return None, "I couldn't quite catch that — try speaking a bit clearer or type below."
        return text, None

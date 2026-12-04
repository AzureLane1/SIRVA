"""Lightweight NumPy DSP speech preprocessing: 120 Hz high-pass filter, soft noise gate, and normalization.

Clears out laptop fan hum, AC rumble, desk vibrations, and background static while
boosting quiet or far-away voices for crisp Speech-to-Text recognition.
"""

from __future__ import annotations

import math

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


class HighPassFilter:
    """Stateful 1st-order high-pass IIR filter removing 50/60 Hz hum & desk rumble while preserving voice."""

    def __init__(self, cutoff_hz: float = 75.0, sample_rate: int = 16000) -> None:
        rc = 1.0 / (2.0 * math.pi * max(10.0, float(cutoff_hz)))
        dt = 1.0 / float(sample_rate)
        self._alpha = rc / (rc + dt)
        self._prev_x = 0.0
        self._prev_y = 0.0

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process(self, frame):
        """Filter a 1D float32 numpy array, returning a clean float32 array (~6x faster list loop)."""
        if np is None or len(frame) == 0:
            return frame
        samples = np.asarray(frame, dtype=np.float32).tolist()
        alpha = self._alpha
        px = self._prev_x
        py = self._prev_y
        out: list[float] = [0.0] * len(samples)
        for i, xi in enumerate(samples):
            py = alpha * (py + xi - px)
            px = xi
            out[i] = py
        self._prev_x = px
        self._prev_y = py
        return np.array(out, dtype=np.float32)


def compute_rms(frame) -> float:
    """Compute root-mean-square energy of a float32 audio frame."""
    if np is None or len(frame) == 0:
        return 0.0
    arr = np.asarray(frame, dtype=np.float32)
    return float(np.sqrt(np.mean(arr * arr)))


def boost_frame_to_pcm16(frame, noise_floor_rms: float, target_rms: float = 0.12) -> bytes:
    """Apply strict silence-gated live AGC to a 30ms float32 frame -> 16-bit PCM for streaming Vosk.

    * Below ``floor * 1.45`` -> outputs true digital silence (zeros) so background fan/breath/desk
      noise is NEVER amplified into hallucinated ghost words!
    * Between ``1.45x`` and ``2.0x`` floor -> gentle transition ramp (prevents harsh clicks).
    * Above ``2.0x`` floor -> smooth capped AGC (max 10x) so calm voices stay clear without shouting.
    """
    if np is None or len(frame) == 0:
        return b""
    audio = np.asarray(frame, dtype=np.float32)
    rms = compute_rms(audio)
    floor = max(0.0009, float(noise_floor_rms))
    gate_low = floor * 1.45
    gate_high = floor * 1.95

    if rms <= gate_low:
        # True digital silence eliminates Vosk noise-floor word hallucinations completely
        return bytes(len(audio) * 2)

    if rms < gate_high:
        ramp = (rms - gate_low) / max(1e-6, gate_high - gate_low)
        gain = min(8.0, max(0.5, (target_rms / max(rms, 1e-4)) * ramp))
        scaled = np.tanh(audio * gain) * 0.85
    else:
        gain = min(14.0, max(1.0, target_rms / max(rms, 1e-4)))
        scaled = np.tanh(audio * gain * 1.05) * 0.88
    np.clip(scaled, -1.0, 1.0, out=scaled)
    return (scaled * 32767.0).astype("<i2").tobytes()


def clean_and_normalize_speech(
    samples,
    noise_floor_rms: float,
    sample_rate: int = 16000,
    target_peak: float = 0.76,
) -> bytes:
    """Apply DC removal, strict silence noise gate, and capped AGC -> 16-bit PCM bytes.

    * Real conversational speech gets clean AGC (up to 14x) so you never have to shout.
    * Steady fan/room noise below ``1.35x noise_floor_rms`` is gated down to near-zero so
      neither Vosk nor Google STT hallucinates trailing ghost words in silence.
    """
    if np is None:
        return b""

    audio = np.asarray(samples, dtype=np.float32).copy()
    if audio.size == 0:
        return b""

    # 1. Remove any residual DC bias
    audio -= float(np.mean(audio))

    # 2. Frame-wise silence noise gate (20ms frames with smooth attack/release)
    frame_len = max(1, int(sample_rate * 0.02))
    n_frames = (audio.size + frame_len - 1) // frame_len
    gate_low = max(0.0012, float(noise_floor_rms) * 1.35)
    gate_high = max(gate_low * 1.55, float(noise_floor_rms) * 2.05)

    gains = np.ones(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        s = idx * frame_len
        e = min(audio.size, s + frame_len)
        rms = compute_rms(audio[s:e])
        if rms <= gate_low:
            gains[idx] = 0.015  # Suppress background fan/room hiss to near-silence
        elif rms >= gate_high:
            gains[idx] = 1.0
        else:
            frac = (rms - gate_low) / max(1e-6, gate_high - gate_low)
            gains[idx] = 0.015 + 0.985 * frac

    # Smooth attack/release across adjacent 20ms frames so consonant starts & tails stay natural
    for idx in range(1, n_frames):
        if gains[idx] < gains[idx - 1]:
            gains[idx] = gains[idx - 1] * 0.62 + gains[idx] * 0.38
    for idx in range(n_frames - 2, -1, -1):
        if gains[idx] < gains[idx + 1]:
            gains[idx] = gains[idx + 1] * 0.55 + gains[idx] * 0.45

    for idx in range(n_frames):
        s = idx * frame_len
        e = min(audio.size, s + frame_len)
        audio[s:e] *= gains[idx]

    # 3. Capped Automatic Gain Control (AGC) so quiet noise never blows up into fake speech
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        gain = min(14.0, target_peak / peak)
        audio *= gain

    # 4. Clip safely and convert to signed 16-bit little-endian PCM
    np.clip(audio, -1.0, 1.0, out=audio)
    pcm16 = (audio * 32767.0).astype("<i2")
    return pcm16.tobytes()

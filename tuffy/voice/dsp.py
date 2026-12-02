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
    """Stateful 1st-order high-pass IIR filter removing low-frequency hum and DC rumble."""

    def __init__(self, cutoff_hz: float = 120.0, sample_rate: int = 16000) -> None:
        rc = 1.0 / (2.0 * math.pi * max(10.0, float(cutoff_hz)))
        dt = 1.0 / float(sample_rate)
        self._alpha = rc / (rc + dt)
        self._prev_x = 0.0
        self._prev_y = 0.0

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process(self, frame):
        """Filter a 1D float32 numpy array in-place-style, returning a clean float32 array."""
        if np is None or len(frame) == 0:
            return frame
        x = np.asarray(frame, dtype=np.float32)
        y = np.empty_like(x)
        alpha = self._alpha
        px = self._prev_x
        py = self._prev_y
        for i in range(len(x)):
            xi = float(x[i])
            yi = alpha * (py + xi - px)
            y[i] = yi
            px = xi
            py = yi
        self._prev_x = px
        self._prev_y = py
        return y


def compute_rms(frame) -> float:
    """Compute root-mean-square energy of a float32 audio frame."""
    if np is None or len(frame) == 0:
        return 0.0
    arr = np.asarray(frame, dtype=np.float32)
    return float(np.sqrt(np.mean(arr * arr)))


def clean_and_normalize_speech(
    samples,
    noise_floor_rms: float,
    sample_rate: int = 16000,
    target_peak: float = 0.72,
) -> bytes:
    """Apply DC removal, soft noise-floor gating, and automatic gain boost -> 16-bit PCM bytes.

    * Quiet/far-away speech gets automatically boosted up to ``target_peak`` (-2.8 dBFS)
      so Google STT hears it clearly.
    * Background fan/room noise near or below ``noise_floor_rms`` is smoothly attenuated
      by ~22 dB so unnecessary sounds don't confuse transcription.
    """
    if np is None:
        return b""

    audio = np.asarray(samples, dtype=np.float32).copy()
    if audio.size == 0:
        return b""

    # 1. Remove any residual DC bias
    audio -= float(np.mean(audio))

    # 2. Frame-wise soft noise gate (20ms frames with smoothed gain to prevent clicks)
    frame_len = max(1, int(sample_rate * 0.02))
    n_frames = (audio.size + frame_len - 1) // frame_len
    gate_low = max(0.0012, float(noise_floor_rms) * 1.15)
    gate_high = max(gate_low * 1.8, float(noise_floor_rms) * 2.1)

    gains = np.ones(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        s = idx * frame_len
        e = min(audio.size, s + frame_len)
        rms = compute_rms(audio[s:e])
        if rms <= gate_low:
            gains[idx] = 0.08  # -22 dB suppression of unnecessary background noise
        elif rms >= gate_high:
            gains[idx] = 1.0
        else:
            frac = (rms - gate_low) / max(1e-6, gate_high - gate_low)
            gains[idx] = 0.08 + 0.92 * frac

    # Smooth attack/release across adjacent 20ms frames so speech starts & tails stay natural
    for idx in range(1, n_frames):
        if gains[idx] < gains[idx - 1]:
            gains[idx] = gains[idx - 1] * 0.65 + gains[idx] * 0.35
    for idx in range(n_frames - 2, -1, -1):
        if gains[idx] < gains[idx + 1]:
            gains[idx] = gains[idx + 1] * 0.55 + gains[idx] * 0.45

    for idx in range(n_frames):
        s = idx * frame_len
        e = min(audio.size, s + frame_len)
        audio[s:e] *= gains[idx]

    # 3. Automatic Gain Control (AGC) / peak normalization for far-field voices
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        # Cap boost at 18x so pure room silence isn't amplified into loud hiss
        gain = min(18.0, target_peak / peak)
        audio *= gain

    # 4. Clip safely and convert to signed 16-bit little-endian PCM
    np.clip(audio, -1.0, 1.0, out=audio)
    pcm16 = (audio * 32767.0).astype("<i2")
    return pcm16.tobytes()

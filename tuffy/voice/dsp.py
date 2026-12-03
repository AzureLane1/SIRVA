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


def boost_frame_to_pcm16(frame, noise_floor_rms: float, target_rms: float = 0.14) -> bytes:
    """Apply smooth live AGC to a 30ms float32 frame and return 16-bit PCM for streaming Vosk.

    Boosts soft/normal conversational voices (so the user NEVER has to shout) while
    soft-limiting loud peaks with tanh so audio never distorts.
    """
    if np is None or len(frame) == 0:
        return b""
    audio = np.asarray(frame, dtype=np.float32)
    rms = compute_rms(audio)
    floor = max(0.0008, float(noise_floor_rms))
    if rms <= floor * 1.1:
        # Gently attenuate quiet room hiss so Vosk doesn't hallucinate words in silence
        scaled = audio * 0.35
    else:
        gain = min(22.0, max(1.0, target_rms / max(rms, 1e-4)))
        scaled = np.tanh(audio * gain * 1.15) * 0.88
    np.clip(scaled, -1.0, 1.0, out=scaled)
    return (scaled * 32767.0).astype("<i2").tobytes()


def clean_and_normalize_speech(
    samples,
    noise_floor_rms: float,
    sample_rate: int = 16000,
    target_peak: float = 0.78,
) -> bytes:
    """Apply DC removal, consonant-safe soft noise gate, and far-field AGC -> 16-bit PCM bytes.

    * Soft/normal conversational speech gets automatically boosted (up to 28x) with smooth
      limiting so you never have to shout.
    * Background fan/room noise below ``noise_floor_rms`` is smoothly attenuated while
      preserving quiet consonants like 'T' and 'f' in 'Tuffy'.
    """
    if np is None:
        return b""

    audio = np.asarray(samples, dtype=np.float32).copy()
    if audio.size == 0:
        return b""

    # 1. Remove any residual DC bias
    audio -= float(np.mean(audio))

    # 2. Frame-wise soft noise gate (20ms frames with smoothed gain to protect soft consonants)
    frame_len = max(1, int(sample_rate * 0.02))
    n_frames = (audio.size + frame_len - 1) // frame_len
    gate_low = max(0.0009, float(noise_floor_rms) * 1.08)
    gate_high = max(gate_low * 1.55, float(noise_floor_rms) * 1.75)

    gains = np.ones(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        s = idx * frame_len
        e = min(audio.size, s + frame_len)
        rms = compute_rms(audio[s:e])
        if rms <= gate_low:
            gains[idx] = 0.09  # Suppress steady background fan/room noise
        elif rms >= gate_high:
            gains[idx] = 1.0
        else:
            frac = (rms - gate_low) / max(1e-6, gate_high - gate_low)
            gains[idx] = 0.09 + 0.91 * frac

    # Smooth attack/release across adjacent 20ms frames so speech starts & tails stay natural
    for idx in range(1, n_frames):
        if gains[idx] < gains[idx - 1]:
            gains[idx] = gains[idx - 1] * 0.68 + gains[idx] * 0.32
    for idx in range(n_frames - 2, -1, -1):
        if gains[idx] < gains[idx + 1]:
            gains[idx] = gains[idx + 1] * 0.58 + gains[idx] * 0.42

    for idx in range(n_frames):
        s = idx * frame_len
        e = min(audio.size, s + frame_len)
        audio[s:e] *= gains[idx]

    # 3. Automatic Gain Control (AGC) / peak normalization for soft & far-field voices
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        gain = min(28.0, target_peak / peak)
        audio *= gain

    # 4. Clip safely and convert to signed 16-bit little-endian PCM
    np.clip(audio, -1.0, 1.0, out=audio)
    pcm16 = (audio * 32767.0).astype("<i2")
    return pcm16.tobytes()

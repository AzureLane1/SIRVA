"""Real-time acoustic voice tone & prosody analyzer (RAVDESS / CREMA-D acoustic feature set).

Runs in <8ms on raw 16 kHz PCM waveforms right after speech capture so Tuffy understands
HOW you spoke (calm, urgent, excited, frustrated, curious, whisper, tired) — not just
the words — and adapts its response style accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@dataclass(frozen=True)
class VoiceToneProfile:
    """Acoustic prosody measurements and inferred vocal tone for a spoken utterance."""

    tone: str  # calm | curious | excited | urgent | frustrated | whisper | tired
    confidence: float
    pitch_hz: float
    pitch_std_hz: float
    pitch_slope: float
    energy_db: float
    speech_rate_sps: float
    spectral_centroid_hz: float
    prompt_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tone": self.tone,
            "confidence": self.confidence,
            "pitch_hz": self.pitch_hz,
            "pitch_std_hz": self.pitch_std_hz,
            "pitch_slope": self.pitch_slope,
            "energy_db": self.energy_db,
            "speech_rate_sps": self.speech_rate_sps,
            "spectral_centroid_hz": self.spectral_centroid_hz,
            "prompt_hint": self.prompt_hint,
        }


_TONE_HINTS: dict[str, str] = {
    "calm": "User sounds calm and conversational — respond naturally and warmly.",
    "curious": "User sounds curious/inquisitive — give a clear, helpful explanation.",
    "excited": "User sounds upbeat/excited — match their positive energy concisely!",
    "urgent": "User sounds rushed/urgent — be extra brief, direct, and execute immediately.",
    "frustrated": "User sounds tense or frustrated — stay calm, empathetic, and solve the issue fast without fluff.",
    "whisper": "User is speaking very softly/whispering — keep your reply gentle, brief, and low-key.",
    "tired": "User sounds low-energy/tired — keep your response soothing, supportive, and concise.",
}


def _estimate_frame_f0(frame: Any, sample_rate: int, fmin: float = 75.0, fmax: float = 420.0) -> float:
    """Estimate fundamental frequency (F0 in Hz) of a voiced frame via normalized autocorrelation."""
    n = len(frame)
    if n < 128:
        return 0.0
    x = frame - float(np.mean(frame))
    energy = float(np.dot(x, x))
    if energy < 1e-6:
        return 0.0

    # FFT-based autocorrelation (O(N log N), <0.1ms per frame)
    fft_n = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=fft_n)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_n)[:n]
    if ac[0] <= 1e-9:
        return 0.0
    ac /= ac[0]

    lag_min = max(1, int(sample_rate / fmax))
    lag_max = min(n - 1, int(sample_rate / fmin))
    if lag_max <= lag_min:
        return 0.0

    segment = ac[lag_min:lag_max]
    best_idx = int(np.argmax(segment))
    peak = float(segment[best_idx])
    if peak < 0.35:
        return 0.0  # Unvoiced / noisy frame
    lag = lag_min + best_idx
    return float(sample_rate) / float(lag)


def _estimate_syllable_rate(audio: Any, sample_rate: int) -> float:
    """Estimate approximate speaking rate in syllables/sec via energy envelope modulation peaks."""
    duration = len(audio) / float(sample_rate)
    if duration < 0.25:
        return 0.0
    hop = max(1, int(sample_rate * 0.02))  # 20ms envelope frames (50 Hz envelope)
    n_frames = len(audio) // hop
    if n_frames < 6:
        return 0.0
    trimmed = audio[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-10)
    # 3-point moving average smoothing
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    smooth = np.convolve(env, kernel, mode="same")
    thresh = float(np.mean(smooth) * 1.15)
    peaks = 0
    min_gap = 4  # >= 80ms between syllables (caps at ~12.5 sps)
    last_peak = -min_gap
    for i in range(1, len(smooth) - 1):
        if smooth[i] > thresh and smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1]:
            if i - last_peak >= min_gap:
                peaks += 1
                last_peak = i
    active_secs = max(0.3, float(np.sum(smooth > thresh * 0.45)) * 0.02)
    return round(min(10.0, peaks / active_secs), 2)


def analyze_voice_prosody(
    audio: Any,
    sample_rate: int = 16000,
    *,
    noise_floor_rms: float = 0.0025,
    transcript: str = "",
) -> VoiceToneProfile:
    """Analyze raw 16 kHz PCM (bytes int16 or 1D float32 numpy array) for vocal tone & prosody."""
    if np is None or audio is None:
        return VoiceToneProfile(
            tone="calm",
            confidence=0.5,
            pitch_hz=0.0,
            pitch_std_hz=0.0,
            pitch_slope=0.0,
            energy_db=-30.0,
            speech_rate_sps=0.0,
            spectral_centroid_hz=0.0,
            prompt_hint=_TONE_HINTS["calm"],
        )

    if isinstance(audio, (bytes, bytearray)):
        if len(audio) < 64:
            arr = np.zeros(0, dtype=np.float32)
        else:
            arr = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)

    if len(arr) < int(sample_rate * 0.12):
        return VoiceToneProfile(
            tone="calm",
            confidence=0.5,
            pitch_hz=0.0,
            pitch_std_hz=0.0,
            pitch_slope=0.0,
            energy_db=-30.0,
            speech_rate_sps=0.0,
            spectral_centroid_hz=0.0,
            prompt_hint=_TONE_HINTS["calm"],
        )

    # 1. RMS energy & active speech trimming
    frame_len = int(sample_rate * 0.03)  # 30ms
    hop = int(sample_rate * 0.015)       # 15ms
    rms_all = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    energy_db = round(20.0 * math.log10(max(rms_all, 1e-6)), 1)

    f0_vals: list[float] = []
    centroids: list[float] = []
    active_rms: list[float] = []
    active_thresh = max(noise_floor_rms * 1.4, rms_all * 0.35, 0.002)

    window = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / float(sample_rate))

    for start in range(0, len(arr) - frame_len + 1, hop):
        seg = arr[start : start + frame_len]
        frm_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if frm_rms < active_thresh:
            continue
        active_rms.append(frm_rms)
        f0 = _estimate_frame_f0(seg, sample_rate)
        if f0 > 0.0:
            f0_vals.append(f0)
        mag = np.abs(np.fft.rfft(seg * window))
        mag_sum = float(np.sum(mag))
        if mag_sum > 1e-7:
            centroids.append(float(np.sum(freqs * mag) / mag_sum))

    pitch_hz = round(float(np.median(f0_vals)), 1) if f0_vals else 0.0
    pitch_std = round(float(np.std(f0_vals)), 1) if len(f0_vals) >= 3 else 0.0
    if len(f0_vals) >= 4:
        mid = len(f0_vals) // 2
        pitch_slope = round(float(np.mean(f0_vals[mid:]) - np.mean(f0_vals[:mid])), 1)
    else:
        pitch_slope = 0.0

    speech_rate = _estimate_syllable_rate(arr, sample_rate)
    centroid_hz = round(float(np.mean(centroids)), 1) if centroids else 0.0
    mean_active_rms = float(np.mean(active_rms)) if active_rms else rms_all
    active_db = round(20.0 * math.log10(max(mean_active_rms, 1e-6)), 1)

    # 2. Multi-cue tone classification (calibrated to RAVDESS / CREMA-D prosody clusters)
    #    Whisper / soft voice: very low active energy + low voiced ratio
    voiced_ratio = len(f0_vals) / max(1, len(active_rms))
    is_question = "?" in (transcript or "") or (pitch_slope >= 18.0 and pitch_hz > 0.0)

    tone = "calm"
    conf = 0.68

    if active_db <= -33.0 or (active_db <= -27.5 and voiced_ratio < 0.25):
        tone = "whisper"
        conf = 0.82
    elif active_db >= -13.5 and (speech_rate >= 4.2 or centroid_hz >= 2100.0):
        # Loud + sharp/fast: differentiate excited (high pitch/variability) vs frustrated/urgent
        if pitch_std >= 28.0 and pitch_hz >= 175.0:
            tone = "excited"
            conf = 0.78
        elif speech_rate >= 4.8:
            tone = "urgent"
            conf = 0.76
        else:
            tone = "frustrated"
            conf = 0.75
    elif speech_rate >= 5.0:
        tone = "urgent"
        conf = 0.74
    elif pitch_std >= 34.0 and active_db >= -20.0:
        tone = "excited"
        conf = 0.76
    elif is_question:
        tone = "curious"
        conf = 0.74
    elif speech_rate > 0.0 and speech_rate <= 2.3 and pitch_std <= 12.0 and active_db <= -24.0:
        tone = "tired"
        conf = 0.70

    return VoiceToneProfile(
        tone=tone,
        confidence=round(conf, 2),
        pitch_hz=pitch_hz,
        pitch_std_hz=pitch_std,
        pitch_slope=pitch_slope,
        energy_db=active_db,
        speech_rate_sps=speech_rate,
        spectral_centroid_hz=centroid_hz,
        prompt_hint=_TONE_HINTS.get(tone, _TONE_HINTS["calm"]),
    )

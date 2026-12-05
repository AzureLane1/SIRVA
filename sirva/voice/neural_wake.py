"""Deep Neural Network 'Hey Sirva' / 'Sirva' waveform wake-word engine with Temporal Integration.

Architecture (inspired by Hello Edge / Google DS-CNN keyword spotting):
  1. Raw 16 kHz PCM waveform frames (480 samples / 30 ms)
  2. 40-band Log-Mel Filterbank Frontend (512-pt Hann FFT, 60–7600 Hz, CMVN) -> (40, 32) tensor
  3. 4-Layer Depthwise-Separable 2D Convolutional Neural Network (DS-CNN) in pure NumPy float32:
       - Conv1 (3x3, stride 2, 16 ch, ReLU)
       - DS-Conv2 (3x3 depthwise + 1x1 pointwise, 24 ch, ReLU)
       - DS-Conv3 (3x3 depthwise + 1x1 pointwise, 32 ch, ReLU)
       - Global Average Pooling -> Dense(32 -> 24, ReLU) -> Dense(24 -> 4, Softmax)
       Classes: [background, other_speech, hey_sirva, sirva]
  4. Temporal Integration Engine (exponentially weighted leaky integrator + sliding-window
     mean + sustained-confidence gate + refractory cooldown) so single clicks/noise spikes
     never false-trigger while real 'Hey Sirva' utterances integrate smoothly to high confidence.
  5. Optional on-device voice enrollment over the 24-D neural embedding layer so Sirva adapts
     to your personal voice & accent!
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

logger = logging.getLogger(__name__)

WAKE_CLASSES: tuple[str, ...] = ("background", "other_speech", "hey_sirva", "sirva")
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hey_sirva_dscnn.npz"


@dataclass(frozen=True)
class NeuralWakeResult:
    """Output of a single temporal step of the 'Hey Sirva' neural wake detector."""

    triggered: bool
    wake_phrase: str  # "hey sirva" | "sirva" | ""
    frame_prob: float
    integrated_confidence: float
    hey_sirva_prob: float
    sirva_prob: float
    is_trained: bool


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 40,
    fmin: float = 60.0,
    fmax: float = 7600.0,
) -> Any:
    """Build a (n_mels, n_fft // 2 + 1) triangular Mel filterbank matrix."""
    n_bins = n_fft // 2 + 1
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(min(fmax, sample_rate / 2.0)), n_mels + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float32)
    bin_pts = np.floor((n_fft + 1) * hz_pts / float(sample_rate)).astype(int)
    bin_pts = np.clip(bin_pts, 0, n_bins - 1)

    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bin_pts[m - 1]), int(bin_pts[m]), int(bin_pts[m + 1])
        if center <= left:
            center = min(n_bins - 1, left + 1)
        if right <= center:
            right = min(n_bins - 1, center + 1)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / float(max(1, center - left))
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / float(max(1, right - center))
    return fb


class LogMelFrontend:
    """Streaming 40-band Log-Mel spectrogram extractor over raw 16 kHz waveform frames."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_samples: int = 480,
        n_fft: int = 512,
        n_mels: int = 40,
        window_frames: int = 32,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.window_frames = window_frames
        self._ready = np is not None
        if self._ready:
            self._window = np.hanning(frame_samples).astype(np.float32)
            self._mel_fb = build_mel_filterbank(sample_rate, n_fft, n_mels)
            self._ring = np.full((n_mels, window_frames), -10.0, dtype=np.float32)
            self._frames_seen = 0

    def reset(self) -> None:
        if self._ready:
            self._ring.fill(-10.0)
            self._frames_seen = 0

    def push_frame(self, frame: Any) -> Any:
        """Ingest one 1D float32 waveform frame (480 samples) and return normalized (n_mels, T) tensor."""
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if len(arr) < self.frame_samples:
            padded = np.zeros(self.frame_samples, dtype=np.float32)
            padded[: len(arr)] = arr
            arr = padded
        elif len(arr) > self.frame_samples:
            arr = arr[: self.frame_samples]

        # Pre-emphasis (0.97) sharpens voiceless consonants ("H" in "Hey", "T" and "F" in "Sirva")
        pre = np.empty_like(arr)
        pre[0] = arr[0]
        pre[1:] = arr[1:] - 0.97 * arr[:-1]

        spec = np.fft.rfft(pre * self._window, n=self.n_fft)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = self._mel_fb @ power
        log_mel = np.log(np.maximum(mel, 1e-6)).astype(np.float32)

        # Shift sliding spectrogram window left by 1 frame
        self._ring[:, :-1] = self._ring[:, 1:]
        self._ring[:, -1] = log_mel
        self._frames_seen += 1

        # Cepstral Mean-Variance Normalization (accent/mic-gain invariant!)
        mean = float(np.mean(self._ring))
        std = float(np.std(self._ring)) + 1e-5
        return (self._ring - mean) / std

    def extract_full(self, waveform: Any) -> Any:
        """Vectorized extraction of normalized (n_mels, window_frames) spectrogram from 1D float32 audio."""
        arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
        self.reset()
        hop = self.frame_samples
        if len(arr) < hop:
            return self.push_frame(arr)
        n_frames = len(arr) // hop
        use_frames = min(n_frames, self.window_frames)
        start = (n_frames - use_frames) * hop
        frames = arr[start : start + use_frames * hop].reshape(use_frames, hop)
        pre = np.empty_like(frames)
        pre[:, 0] = frames[:, 0]
        pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        spec = np.fft.rfft(pre * self._window[None, :], n=self.n_fft, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = power @ self._mel_fb.T  # (use_frames, n_mels)
        log_mel = np.log(np.maximum(mel, 1e-6)).T.astype(np.float32)
        self._ring[:, -use_frames:] = log_mel
        self._frames_seen = n_frames
        mean = float(np.mean(self._ring))
        std = float(np.std(self._ring)) + 1e-5
        return (self._ring - mean) / std


def _conv2d_3x3(x: Any, weight: Any, bias: Any, stride: int = 1) -> Any:
    """Fast vectorized 2D 3x3 convolution: x(C_in, H, W), weight(C_out, C_in, 3, 3) -> (C_out, H_o, W_o)."""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    patches = patches[:, ::stride, ::stride, :, :]  # (C_in, H_o, W_o, 3, 3)
    out = np.einsum("chwkl,ockl->ohw", patches, weight, optimize=True)
    return out + bias[:, None, None]


def _depthwise_conv2d_3x3(x: Any, dw_weight: Any, dw_bias: Any, stride: int = 1) -> Any:
    """Fast vectorized depthwise 3x3 conv: x(C, H, W), dw_weight(C, 3, 3) -> (C, H_o, W_o)."""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    patches = patches[:, ::stride, ::stride, :, :]
    out = np.einsum("chwkl,ckl->chw", patches, dw_weight, optimize=True)
    return out + dw_bias[:, None, None]


def _pointwise_conv2d_1x1(x: Any, pw_weight: Any, pw_bias: Any) -> Any:
    """Fast 1x1 pointwise conv: x(C_in, H, W), pw_weight(C_out, C_in) -> (C_out, H, W)."""
    return np.einsum("chw,oc->ohw", x, pw_weight, optimize=True) + pw_bias[:, None, None]


def _relu(x: Any) -> Any:
    return np.maximum(0.0, x)


def _softmax(logits: Any) -> Any:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    return exps / (float(np.sum(exps)) + 1e-12)


class HeySirvaDSCNN:
    """4-Layer Depthwise-Separable CNN for 'Hey Sirva' / 'Sirva' keyword spotting."""

    def __init__(self, weights_path: Path | None = None) -> None:
        self.weights_path = weights_path or DEFAULT_MODEL_PATH
        self.is_trained: bool = False
        self.weights: dict[str, Any] = {}
        self._enrolled_embeddings: list[Any] = []
        if np is not None:
            if not self._load_weights(self.weights_path):
                self._init_deterministic_base_weights()

    def _init_deterministic_base_weights(self, seed: int = 2026) -> None:
        """Initialize compact He-scaled DS-CNN weights (base acoustic feature extractor)."""
        rng = np.random.default_rng(seed)

        def he(shape: tuple[int, ...], fan_in: int) -> Any:
            return (rng.standard_normal(shape) * math.sqrt(2.0 / max(1, fan_in))).astype(np.float32)

        self.weights = {
            "c1_w": he((16, 1, 3, 3), 9),
            "c1_b": np.zeros(16, dtype=np.float32),
            "dw2_w": he((16, 3, 3), 9),
            "dw2_b": np.zeros(16, dtype=np.float32),
            "pw2_w": he((24, 16), 16),
            "pw2_b": np.zeros(24, dtype=np.float32),
            "dw3_w": he((24, 3, 3), 9),
            "dw3_b": np.zeros(24, dtype=np.float32),
            "pw3_w": he((32, 24), 24),
            "pw3_b": np.zeros(32, dtype=np.float32),
            "fc1_w": he((24, 32), 32),
            "fc1_b": np.zeros(24, dtype=np.float32),
            "fc2_w": he((4, 24), 24),
            "fc2_b": np.array([0.8, 0.4, -0.6, -0.6], dtype=np.float32),
        }
        self.is_trained = False

    def _load_weights(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            data = np.load(path, allow_pickle=False)
            required = ("c1_w", "c1_b", "dw2_w", "dw2_b", "pw2_w", "pw2_b", "dw3_w", "dw3_b", "pw3_w", "pw3_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")
            if not all(k in data for k in required):
                return False
            self.weights = {k: np.asarray(data[k], dtype=np.float32) for k in required}
            self.is_trained = bool(int(data["is_trained"][0])) if "is_trained" in data else True
            return True
        except Exception as exc:
            logger.debug("Could not load neural wake weights from %s: %s", path, exc)
            return False

    def save_weights(self, path: Path, *, trained: bool = True) -> None:
        """Persist trained DS-CNN weights to compressed `.npz`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self.weights)
        payload["is_trained"] = np.array([1 if trained else 0], dtype=np.int32)
        np.savez_compressed(path, **payload)
        self.is_trained = trained

    def export_json_weights(self, path: Path) -> None:
        """Export lightweight JSON weights shared directly with Sirva Android Kotlin DS-CNN."""
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "architecture": "HeySirvaDSCNN-v1",
            "classes": list(WAKE_CLASSES),
            "is_trained": self.is_trained,
            "weights": {k: np.round(v, 5).tolist() for k, v in self.weights.items()},
        }
        path.write_text(json.dumps(obj), encoding="utf-8")

    def forward(self, log_mel_2d: Any) -> tuple[Any, Any]:
        """Run 4-layer DS-CNN forward pass on a (40, 32) normalized log-mel patch.

        Returns ``(probs[4], embedding[24])``.
        """
        w = self.weights
        x = log_mel_2d[None, :, :].astype(np.float32)  # (1, 40, 32)
        h1 = _relu(_conv2d_3x3(x, w["c1_w"], w["c1_b"], stride=2))  # (16, 20, 16)
        h2 = _relu(_depthwise_conv2d_3x3(h1, w["dw2_w"], w["dw2_b"], stride=2))  # (16, 10, 8)
        h2 = _relu(_pointwise_conv2d_1x1(h2, w["pw2_w"], w["pw2_b"]))  # (24, 10, 8)
        h3 = _relu(_depthwise_conv2d_3x3(h2, w["dw3_w"], w["dw3_b"], stride=2))  # (24, 5, 4)
        h3 = _relu(_pointwise_conv2d_1x1(h3, w["pw3_w"], w["pw3_b"]))  # (32, 5, 4)

        pooled = np.mean(h3, axis=(1, 2))  # Global Average Pooling -> (32,)
        emb = _relu(w["fc1_w"] @ pooled + w["fc1_b"])  # (24,)
        logits = w["fc2_w"] @ emb + w["fc2_b"]  # (4,)
        probs = _softmax(logits)

        # Fuse personal speaker-enrollment cosine similarity if user enrolled 'Hey Sirva'
        if self._enrolled_embeddings:
            emb_norm = float(np.linalg.norm(emb)) + 1e-8
            best_sim = max(
                float(np.dot(emb, ref) / (emb_norm * (float(np.linalg.norm(ref)) + 1e-8)))
                for ref in self._enrolled_embeddings
            )
            if best_sim > 0.82:
                boost = min(0.55, (best_sim - 0.80) * 2.5)
                probs = probs.copy()
                probs[2] = min(0.99, float(probs[2]) + boost)
                probs = probs / (float(np.sum(probs)) + 1e-9)

        return probs, emb

    def enroll_embedding(self, embedding: Any) -> int:
        """Store a personal speaker embedding for 'Hey Sirva' adaptation."""
        self._enrolled_embeddings.append(np.asarray(embedding, dtype=np.float32).copy())
        if len(self._enrolled_embeddings) > 12:
            self._enrolled_embeddings = self._enrolled_embeddings[-12:]
        return len(self._enrolled_embeddings)


class TemporalIntegrator:
    """Computes smooth wake-word confidence via temporal integration over neural frame outputs.

    Combines:
      - Exponentially weighted leaky integrator: S_t = alpha * S_{t-1} + (1 - alpha) * p_t
      - Sliding-window temporal mean: M_t = (1 / W) * sum(p_{t-W+1..t})
      - Sustained-frame gate (requires >= min_active_frames above floor to ignore clicks)
      - Refractory cooldown so one 'Hey Sirva' fires exactly once.
    """

    def __init__(
        self,
        *,
        window_size: int = 8,
        alpha: float = 0.65,
        trigger_threshold: float = 0.72,
        min_active_frames: int = 3,
        cooldown_sec: float = 1.8,
    ) -> None:
        self.window_size = max(2, int(window_size))
        self.alpha = max(0.1, min(0.95, float(alpha)))
        self.trigger_threshold = max(0.3, min(0.99, float(trigger_threshold)))
        self.min_active_frames = max(1, int(min_active_frames))
        self.cooldown_sec = max(0.2, float(cooldown_sec))

        self._history: collections.deque[float] = collections.deque(maxlen=self.window_size)
        self._ema: float = 0.0
        self._active_streak: int = 0
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        self._history.clear()
        self._ema = 0.0
        self._active_streak = 0

    def update(self, frame_prob: float, *, now: float | None = None) -> tuple[float, bool]:
        """Integrate a new neural probability p_t in [0, 1] -> (integrated_confidence, triggered)."""
        p = max(0.0, min(1.0, float(frame_prob)))
        t = time.monotonic() if now is None else float(now)

        self._history.append(p)
        self._ema = self.alpha * self._ema + (1.0 - self.alpha) * p
        win_mean = sum(self._history) / float(len(self._history))
        confidence = round(0.55 * self._ema + 0.45 * win_mean, 4)

        if p >= self.trigger_threshold * 0.65:
            self._active_streak += 1
        else:
            self._active_streak = 0

        triggered = False
        if (
            t >= self._cooldown_until
            and len(self._history) >= self.min_active_frames
            and self._active_streak >= self.min_active_frames
            and confidence >= self.trigger_threshold
        ):
            triggered = True
            self._cooldown_until = t + self.cooldown_sec
            self.reset()

        return confidence, triggered


class NeuralWakeWordDetector:
    """Streaming 'Hey Sirva' / 'Sirva' waveform detector fusing DS-CNN + Temporal Integration."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_samples: int = 480,
        weights_path: Path | None = None,
        trigger_threshold: float = 0.74,
        infer_stride_frames: int = 3,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.infer_stride_frames = max(1, int(infer_stride_frames))
        self._step_counter = 0
        self._last_result = NeuralWakeResult(
            triggered=False,
            wake_phrase="",
            frame_prob=0.0,
            integrated_confidence=0.0,
            hey_sirva_prob=0.0,
            sirva_prob=0.0,
            is_trained=False,
        )

        self.frontend = LogMelFrontend(sample_rate=sample_rate, frame_samples=frame_samples)
        self.model = HeySirvaDSCNN(weights_path=weights_path)
        self.integrator = TemporalIntegrator(trigger_threshold=trigger_threshold)

    @property
    def is_available(self) -> bool:
        return np is not None

    @property
    def is_trained(self) -> bool:
        return self.model.is_trained

    @property
    def last_confidence(self) -> float:
        return self._last_result.integrated_confidence

    def reset(self) -> None:
        self.frontend.reset()
        self.integrator.reset()
        self._step_counter = 0

    def process_frame(self, frame: Any, *, now: float | None = None) -> NeuralWakeResult:
        """Process one 30ms waveform frame, running DS-CNN + Temporal Integration every N frames."""
        if not self.is_available:
            return self._last_result

        mel_patch = self.frontend.push_frame(frame)
        self._step_counter += 1
        if (self._step_counter % self.infer_stride_frames) != 0:
            return self._last_result

        probs, _emb = self.model.forward(mel_patch)
        p_hey = float(probs[2])
        p_sirva = float(probs[3])
        p_wake = min(1.0, p_hey + p_sirva)

        conf, fired = self.integrator.update(p_wake, now=now)
        # Standalone neural trigger only fires when trained/calibrated weights (or personal enrollment) are active
        can_fire_standalone = self.model.is_trained or bool(self.model._enrolled_embeddings)
        triggered = bool(fired and can_fire_standalone)
        wake_phrase = ("hey sirva" if p_hey >= p_sirva else "sirva") if triggered else ""

        self._last_result = NeuralWakeResult(
            triggered=triggered,
            wake_phrase=wake_phrase,
            frame_prob=round(p_wake, 4),
            integrated_confidence=conf,
            hey_sirva_prob=round(p_hey, 4),
            sirva_prob=round(p_sirva, 4),
            is_trained=self.model.is_trained,
        )
        return self._last_result

    def enroll_waveform(self, waveform: Any) -> int:
        """Enroll a user-spoken 'Hey Sirva' waveform sample into the neural embedding head."""
        if not self.is_available:
            return 0
        patch = self.frontend.extract_full(waveform)
        _probs, emb = self.model.forward(patch)
        return self.model.enroll_embedding(emb)

    def analyze_waveform(self, waveform: Any) -> NeuralWakeResult:
        """Run the full streaming pipeline over a 1D float32 waveform and return the peak/final result."""
        if not self.is_available:
            return self._last_result
        arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
        self.reset()
        best = self._last_result
        hop = self.frame_samples
        for i in range(0, max(1, len(arr) - hop + 1), hop):
            res = self.process_frame(arr[i : i + hop])
            if res.triggered:
                return res
            if res.integrated_confidence >= best.integrated_confidence:
                best = res
        return best

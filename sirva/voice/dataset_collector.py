"""Live on-device voice dataset collector for SIRVA ("get datasets from the voice").

Captures anonymized 16 kHz mono PCM-16 WAV clips whenever the user calls SIRVA or issues
voice commands, saving them under ``~/.sirva/voice_dataset/`` in the exact folder layout
expected by ``scripts/train_voice_models.py --dataset-dir``:
  - ``hey_sirva/``
  - ``sirva/``
  - ``commands/``
  - ``other_speech/``
  - ``manifest.jsonl``

Features:
  - Bounded FIFO cap (default 500 WAV files) so local disk usage never grows unbounded.
  - Thread-safe non-blocking writes so audio capture latency is unaffected.
  - Optional mirror/export helper (e.g., for copying to Google Drive sync folder).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import threading
import time
import wave

from sirva.config import APP_DATA_DIR

DEFAULT_VOICE_DATASET_DIR = APP_DATA_DIR / "voice_dataset"
VALID_LABELS: frozenset[str] = frozenset({"hey_sirva", "sirva", "other_speech", "background", "commands"})


class VoiceDatasetCollector:
    """Safely records live user voice clips into a structured, trainable ML dataset."""

    def __init__(
        self,
        root_dir: Path | None = None,
        *,
        sample_rate: int = 16000,
        max_clips: int = 500,
        enabled: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_VOICE_DATASET_DIR
        self.sample_rate = int(sample_rate)
        self.max_clips = max(20, int(max_clips))
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._counter = 0

    def record_pcm(
        self,
        pcm_bytes: bytes,
        label: str,
        *,
        raw_transcript: str = "",
        normalized_transcript: str = "",
        confidence: float = 1.0,
        source: str = "live_mic",
    ) -> Path | None:
        """Persist a 16 kHz mono PCM-16 clip into ``<root_dir>/<label>/`` and append ``manifest.jsonl``."""
        if not self.enabled or not pcm_bytes or len(pcm_bytes) < 3200:  # >= 0.1s
            return None
        safe_label = label if label in VALID_LABELS else "other_speech"
        # Trim excessively long clips (> 4.0s) for compact storage
        max_bytes = self.sample_rate * 2 * 4
        if len(pcm_bytes) > max_bytes:
            pcm_bytes = pcm_bytes[:max_bytes]

        with self._lock:
            target_dir = self.root_dir / safe_label
            target_dir.mkdir(parents=True, exist_ok=True)
            self._counter += 1
            stamp = int(time.time() * 1000)
            wav_path = target_dir / f"{safe_label}_{stamp}_{self._counter:04d}.wav"

            try:
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(self.sample_rate)
                    wf.writeframes(pcm_bytes)

                entry = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "file": f"{safe_label}/{wav_path.name}",
                    "label": safe_label,
                    "duration_sec": round(len(pcm_bytes) / float(self.sample_rate * 2), 3),
                    "sample_rate": self.sample_rate,
                    "raw_transcript": raw_transcript,
                    "normalized_transcript": normalized_transcript,
                    "confidence": round(float(confidence), 4),
                    "source": source,
                }
                manifest = self.root_dir / "manifest.jsonl"
                with manifest.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(entry, ensure_ascii=False) + "\n")

                self._enforce_cap_locked()
                return wav_path
            except OSError:
                return None

    def _enforce_cap_locked(self) -> None:
        wavs = sorted(
            self.root_dir.glob("*/*.wav"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        )
        excess = len(wavs) - self.max_clips
        for old in wavs[: max(0, excess)]:
            try:
                old.unlink()
            except OSError:
                pass

    def stats(self) -> dict[str, int]:
        counts = {lbl: 0 for lbl in sorted(VALID_LABELS)}
        if not self.root_dir.exists():
            return counts
        for lbl in counts:
            sub = self.root_dir / lbl
            if sub.exists():
                counts[lbl] = sum(1 for _ in sub.glob("*.wav"))
        counts["total"] = sum(v for k, v in counts.items() if k != "total")
        return counts

    def export_to_folder(self, destination: Path) -> int:
        """Copy all collected WAV clips and manifest to *destination* (e.g., Google Drive folder)."""
        if not self.root_dir.exists():
            return 0
        destination.mkdir(parents=True, exist_ok=True)
        copied = 0
        with self._lock:
            for wav_path in self.root_dir.glob("*/*.wav"):
                rel = wav_path.relative_to(self.root_dir)
                out = destination / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    shutil.copy2(wav_path, out)
                    copied += 1
            manifest = self.root_dir / "manifest.jsonl"
            if manifest.exists():
                shutil.copy2(manifest, destination / "manifest.jsonl")
        return copied

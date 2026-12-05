"""Live on-device voice audio dataset collector & personal ASR correction store for SIRVA.

Captures 16 kHz mono PCM-16 WAV clips whenever the user calls SIRVA, speaks commands, or
records calibration samples in the Memory → Voice Dataset tab, saving them under
``~/.sirva/voice_dataset/`` in the exact layout expected by
``scripts/train_voice_models.py --dataset-dir``:
  - ``hey_sirva/``
  - ``sirva/``
  - ``commands/``
  - ``other_speech/``
  - ``background/``
  - ``manifest.jsonl``
  - ``corrections.json`` (learned personal phrase corrections applied immediately!)

Features:
  - Full-length command recording (up to 25 s) so multi-clause questions are never truncated.
  - Bounded FIFO cap (default 1,000 WAV files) so local disk usage never grows unbounded.
  - Thread-safe writes, supervised transcript correction updates, and one-click ZIP export.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import threading
import time
import wave
import zipfile

from sirva.config import APP_DATA_DIR

DEFAULT_VOICE_DATASET_DIR = APP_DATA_DIR / "voice_dataset"
VALID_LABELS: frozenset[str] = frozenset({"hey_sirva", "sirva", "other_speech", "background", "commands"})


class VoiceDatasetCollector:
    """Records live user voice WAV clips and personal ASR corrections for ongoing accuracy gains."""

    def __init__(
        self,
        root_dir: Path | None = None,
        *,
        sample_rate: int = 16000,
        max_clips: int = 1000,
        enabled: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_VOICE_DATASET_DIR
        self.sample_rate = int(sample_rate)
        self.max_clips = max(20, int(max_clips))
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._counter = 0
        self.last_entry_file: str = ""
        self.last_raw_transcript: str = ""
        self._corrections_cache: dict[str, str] | None = None

    @property
    def manifest_path(self) -> Path:
        return self.root_dir / "manifest.jsonl"

    @property
    def corrections_path(self) -> Path:
        return self.root_dir / "corrections.json"

    def record_pcm(
        self,
        pcm_bytes: bytes,
        label: str,
        *,
        raw_transcript: str = "",
        normalized_transcript: str = "",
        confidence: float = 1.0,
        source: str = "live_mic",
        stt_engine: str = "",
        corrected: bool = False,
    ) -> Path | None:
        """Persist a 16 kHz mono PCM-16 clip into ``<root_dir>/<label>/`` and append ``manifest.jsonl``."""
        if not self.enabled or not pcm_bytes or len(pcm_bytes) < 3200:  # >= 0.1s
            return None
        safe_label = label if label in VALID_LABELS else "other_speech"
        # Full-length capture (up to 25 s) for real voice commands; compact 5 s cap for wake clips
        max_sec = 25 if safe_label in ("commands", "other_speech") else 5
        max_bytes = self.sample_rate * 2 * max_sec
        if len(pcm_bytes) > max_bytes:
            pcm_bytes = pcm_bytes[:max_bytes]

        with self._lock:
            target_dir = self.root_dir / safe_label
            target_dir.mkdir(parents=True, exist_ok=True)
            self._counter += 1
            stamp = int(time.time() * 1000)
            wav_path = target_dir / f"{safe_label}_{stamp}_{self._counter:04d}.wav"
            rel_file = f"{safe_label}/{wav_path.name}"

            try:
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(self.sample_rate)
                    wf.writeframes(pcm_bytes)

                entry = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "file": rel_file,
                    "label": safe_label,
                    "duration_sec": round(len(pcm_bytes) / float(self.sample_rate * 2), 3),
                    "sample_rate": self.sample_rate,
                    "raw_transcript": raw_transcript,
                    "normalized_transcript": normalized_transcript,
                    "confidence": round(float(confidence), 4),
                    "source": source,
                    "stt_engine": stt_engine,
                    "corrected": bool(corrected),
                }
                with self.manifest_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(entry, ensure_ascii=False) + "\n")

                self.last_entry_file = rel_file
                self.last_raw_transcript = raw_transcript
                self._enforce_cap_locked()
                return wav_path
            except OSError:
                return None

    # ------------------------------------------------------------------
    # Personal ASR Correction Memory (instant accuracy adaptation!)
    # ------------------------------------------------------------------
    def _load_corrections_locked(self) -> dict[str, str]:
        if self._corrections_cache is not None:
            return self._corrections_cache
        data: dict[str, str] = {}
        if self.corrections_path.exists():
            try:
                raw = json.loads(self.corrections_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        ks = str(k or "").strip().lower()
                        vs = str(v or "").strip()
                        if len(ks) >= 2 and vs:
                            data[ks] = vs
            except (OSError, json.JSONDecodeError):
                pass
        self._corrections_cache = data
        return data

    def load_corrections(self) -> dict[str, str]:
        """Return a copy of all learned personal mishearing → intended phrase pairs."""
        with self._lock:
            return dict(self._load_corrections_locked())

    def save_correction(self, heard: str, corrected: str, *, wav_file: str = "") -> bool:
        """Save a user phrase correction and re-label the corresponding audio clip in ``manifest.jsonl``."""
        heard_clean = re.sub(r"\s+", " ", (heard or "").strip()).lower()
        corr_clean = re.sub(r"\s+", " ", (corrected or "").strip())
        if len(heard_clean) < 2 or not corr_clean:
            return False

        with self._lock:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            corr = self._load_corrections_locked()
            corr[heard_clean] = corr_clean
            try:
                self.corrections_path.write_text(
                    json.dumps(corr, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except OSError:
                return False

            # Upgrade matching (or most recent) manifest row into a gold-standard supervised label
            target_file = wav_file or self.last_entry_file
            if self.manifest_path.exists():
                try:
                    lines = self.manifest_path.read_text(encoding="utf-8").splitlines()
                    updated_idx = -1
                    parsed: list[dict | None] = []
                    for i, ln in enumerate(lines):
                        try:
                            obj = json.loads(ln)
                        except json.JSONDecodeError:
                            parsed.append(None)
                            continue
                        parsed.append(obj)
                        if target_file and obj.get("file") == target_file:
                            updated_idx = i
                        elif updated_idx < 0 and str(obj.get("raw_transcript", "")).strip().lower() == heard_clean:
                            updated_idx = i
                    if updated_idx >= 0 and parsed[updated_idx] is not None:
                        row = parsed[updated_idx]
                        assert row is not None
                        row["normalized_transcript"] = corr_clean
                        row["corrected"] = True
                        row["corrected_at_utc"] = datetime.now(timezone.utc).isoformat()
                        lines[updated_idx] = json.dumps(row, ensure_ascii=False)
                        self.manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                except OSError:
                    pass
        return True

    def delete_correction(self, heard: str) -> bool:
        key = re.sub(r"\s+", " ", (heard or "").strip()).lower()
        with self._lock:
            corr = self._load_corrections_locked()
            if key not in corr:
                return False
            del corr[key]
            try:
                self.corrections_path.write_text(
                    json.dumps(corr, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                return True
            except OSError:
                return False

    def apply_corrections(self, text: str) -> str:
        """Apply learned user phrase corrections (longest phrase first, case-insensitive)."""
        raw = (text or "").strip()
        if not raw:
            return raw
        with self._lock:
            corr = dict(self._load_corrections_locked())
        if not corr:
            return raw

        low = re.sub(r"\s+", " ", raw).lower()
        if low in corr:
            return corr[low]

        out = raw
        for src in sorted(corr.keys(), key=len, reverse=True):
            if len(src) < 3:
                continue
            dst = corr[src]
            pat = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", re.I)
            out = pat.sub(lambda _m, r=dst: r, out)
        return re.sub(r"\s+", " ", out).strip()

    # ------------------------------------------------------------------
    # Inspection, Stats & Export
    # ------------------------------------------------------------------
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
            counts["total"] = 0
            counts["corrections"] = 0
            return counts
        for lbl in sorted(VALID_LABELS):
            sub = self.root_dir / lbl
            if sub.exists():
                counts[lbl] = sum(1 for _ in sub.glob("*.wav"))
        counts["total"] = sum(counts[lbl] for lbl in VALID_LABELS)
        counts["corrections"] = len(self.load_corrections())
        return counts

    def list_recent_clips(self, limit: int = 30) -> list[dict]:
        """Return up to *limit* newest manifest entries (newest first)."""
        if not self.manifest_path.exists():
            return []
        try:
            lines = self.manifest_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        items: list[dict] = []
        for ln in reversed(lines):
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    items.append(obj)
                    if len(items) >= limit:
                        break
            except json.JSONDecodeError:
                continue
        return items

    def total_duration_seconds(self) -> float:
        """Sum recorded WAV audio duration across all live dataset clips."""
        if not self.root_dir.exists():
            return 0.0
        total = 0.0
        for wav_path in self.root_dir.glob("*/*.wav"):
            try:
                sz = max(0, wav_path.stat().st_size - 44)
                total += sz / float(self.sample_rate * 2)
            except OSError:
                continue
        return round(total, 1)

    def export_to_folder(self, destination: Path) -> int:
        """Copy all collected WAV clips, manifest, and corrections to *destination* (e.g., Google Drive folder)."""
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
            for meta in (self.manifest_path, self.corrections_path):
                if meta.exists():
                    shutil.copy2(meta, destination / meta.name)
        return copied

    def export_zip(self, destination_zip: Path) -> tuple[int, Path]:
        """Package all recorded WAV clips, manifest.jsonl, and corrections.json into a portable ZIP archive."""
        dest = Path(destination_zip)
        dest.parent.mkdir(parents=True, exist_ok=True)
        wav_count = 0
        with self._lock:
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                if self.root_dir.exists():
                    for wav_path in sorted(self.root_dir.glob("*/*.wav")):
                        arc = wav_path.relative_to(self.root_dir).as_posix()
                        zf.write(wav_path, arcname=arc)
                        wav_count += 1
                    for meta in (self.manifest_path, self.corrections_path):
                        if meta.exists():
                            zf.write(meta, arcname=meta.name)
        return wav_count, dest

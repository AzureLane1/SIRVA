"""Comprehensive tests for SIRVA's Voice Datasets, ML Wake-Word Models, and VoiceDatasetCollector."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
import wave

import numpy as np

from sirva.personality import WakeMatch, WakePhraseDetector
from sirva.voice.dataset_collector import VoiceDatasetCollector
from sirva.voice.neural_wake import DEFAULT_MODEL_PATH, HeySirvaDSCNN, LogMelFrontend, WAKE_CLASSES
from sirva.voice.wake_ml import DEFAULT_WAKE_ML_PATH, SirvaWakeMLClassifier

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
ANDROID_WEIGHTS = ROOT / "android" / "app" / "src" / "main" / "assets" / "hey_sirva_weights.json"


def test_sirva_datasets_present_and_well_formed():
    """Verify all generated voice, Log-Mel, transcript, and intent datasets exist in the repo."""
    assert (DATASETS_DIR / "README.md").exists()
    meta_path = DATASETS_DIR / "metadata.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["sample_rate_hz"] == 16000
    assert meta["audio_clips_total"] >= 200
    for cls in WAKE_CLASSES:
        assert meta["audio_class_counts"][cls] >= 40

    # Audio manifest + sample WAV verification
    manifest_csv = DATASETS_DIR / "audio_manifest.csv"
    with manifest_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == meta["audio_clips_total"]
    sample_wav = DATASETS_DIR / rows[0]["file"]
    assert sample_wav.exists()
    with wave.open(str(sample_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000

    # Log-Mel feature NPZ
    npz = np.load(DATASETS_DIR / "sirva_logmel_features.npz", allow_pickle=False)
    assert npz["X_train"].ndim == 3 and npz["X_train"].shape[1:] == (40, 32)
    assert npz["X_val"].ndim == 3 and npz["X_val"].shape[1:] == (40, 32)
    assert len(npz["X_train"]) == len(npz["y_train"]) >= 600

    # Transcript dataset JSONL & CSV
    lines = (DATASETS_DIR / "sirva_wake_transcripts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2000
    assert (DATASETS_DIR / "sirva_wake_transcripts.csv").exists()

    # Intents JSONL
    ilines = (DATASETS_DIR / "sirva_commands_intents.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(ilines) >= 50


def test_sirva_wake_ml_recognizes_sarah_and_rejects_hard_negatives():
    """Trained Logistic Regression ML classifier fixes 'sarah' misrecognition with minimal false alarms."""
    assert DEFAULT_WAKE_ML_PATH.exists()
    clf = SirvaWakeMLClassifier(DEFAULT_WAKE_ML_PATH)
    assert clf.is_loaded is True
    assert clf.metadata.get("val_accuracy", 0.0) >= 0.94

    # Must trigger (real user calling SIRVA, incl. Vosk/Google STT confusions)
    positives = [
        ("sirva", ""),
        ("hey sirva", ""),
        ("sarah", ""),
        ("hey sarah", ""),
        ("sara open chrome", "open chrome"),
        ("sierra check weather", "check weather"),
        ("serva run diagnostics", "run diagnostics"),
        ("silva what time is it", "what time is it"),
        ("sirba check battery health", "check battery health"),
        ("ok server check system status", "check system status"),
        ("sarah anong oras na", "anong oras na"),
        ("hey servo toggle study mode", "toggle study mode"),
    ]
    for phrase, expected_trail in positives:
        pred = clf.predict(phrase)
        assert pred.is_wake is True, f"Expected wake=True for {phrase!r}, got prob={pred.probability}"
        assert pred.trailing_command.lower() == expected_trail

    # Must NOT trigger (everyday conversational hard negatives)
    negatives = [
        "my friend sarah went to the store",
        "tell sarah i'll be late",
        "sarah lives in cebu",
        "sarah bought a new laptop",
        "the web server crashed",
        "restart the server please",
        "customer service number",
        "take a survey today",
        "silver necklace",
        "sierra nevada mountains",
        "what is the surface area",
        "several people arrived",
        "good morning everyone",
        "hey alexa play jazz",
    ]
    for phrase in negatives:
        pred = clf.predict(phrase)
        assert pred.is_wake is False, f"Expected wake=False for {phrase!r}, got prob={pred.probability}"

    # Verify <1 ms average inference speed
    t0 = time.perf_counter()
    for _ in range(200):
        clf.predict("hey sarah check battery health")
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    assert avg_ms < 1.5, f"ML inference too slow: {avg_ms:.3f} ms"


def test_wake_phrase_detector_fuses_aliases_and_ml():
    """WakePhraseDetector matches exact, phonetic alias, and ML-scored ASR confusions cleanly."""
    det = WakePhraseDetector("sirva")
    assert det.match("sarah").triggered is True
    assert det.match("sarah").trailing_command == ""
    m_cmd = det.match("sarah check battery health")
    assert m_cmd.triggered is True
    assert m_cmd.trailing_command == "check battery health"
    assert det.match("my friend sarah went to school").triggered is False
    assert det.match("the web server crashed").triggered is False

    # Confirm WakeMatch supports ml_confidence without invalid kwargs
    wm = WakeMatch(triggered=True, matched_alias="sirva", trailing_command="", ml_confidence=0.92)
    assert wm.ml_confidence == 0.92


def test_dscnn_windows_and_android_weights_parity_and_fast_frontend():
    """Shared Windows .npz and Android .json DS-CNN weights load cleanly and match exact shapes."""
    assert DEFAULT_MODEL_PATH.exists()
    assert ANDROID_WEIGHTS.exists()

    model = HeySirvaDSCNN(DEFAULT_MODEL_PATH)
    android_obj = json.loads(ANDROID_WEIGHTS.read_text(encoding="utf-8"))
    assert android_obj["classes"] == list(WAKE_CLASSES)
    for k, arr in model.weights.items():
        assert k in android_obj["weights"]
        assert tuple(np.asarray(android_obj["weights"][k]).shape) == tuple(arr.shape)

    # Vectorized extract_full produces identical output to frame-by-frame push_frame
    rng = np.random.default_rng(7)
    wav = rng.normal(0.0, 0.1, 16000).astype(np.float32)
    fe_fast = LogMelFrontend()
    m_fast = fe_fast.extract_full(wav)
    fe_stream = LogMelFrontend()
    m_stream = None
    for i in range(0, len(wav) - 480 + 1, 480):
        m_stream = fe_stream.push_frame(wav[i : i + 480])
    assert np.allclose(m_fast, m_stream, atol=1e-4)


def test_live_voice_dataset_collector_fifo_cap_and_export(tmp_path: Path):
    """VoiceDatasetCollector records valid 16 kHz WAVs, enforces FIFO cap, and exports cleanly."""
    ds_root = tmp_path / "voice_ds"
    col = VoiceDatasetCollector(root_dir=ds_root, sample_rate=16000, max_clips=20)
    pcm = (np.sin(np.linspace(0, 200, 8000)) * 12000).astype(np.int16).tobytes()

    for i in range(25):
        lbl = "hey_sirva" if i % 2 == 0 else "sirva"
        p = col.record_pcm(pcm, lbl, raw_transcript="sarah", normalized_transcript="SIRVA", confidence=0.91)
        assert p is not None and p.exists()

    stats = col.stats()
    assert stats["total"] == 20  # FIFO cap enforced cleanly
    assert (ds_root / "manifest.jsonl").exists()

    export_dir = tmp_path / "gdrive_export"
    copied = col.export_to_folder(export_dir)
    assert copied == 20
    assert (export_dir / "manifest.jsonl").exists()

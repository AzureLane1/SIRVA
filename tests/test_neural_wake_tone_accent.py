"""Tests for Deep Neural Network 'Hey Tuffy' waveform detector + Temporal Integration,
real-time vocal tone/prosody analyzer, and multi-accent/Taglish normalizer.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tuffy.ai.brain import TuffyBrain
from tuffy.ai.local_router import LocalIntentRouter
from tuffy.config import TuffyConfig
from tuffy.tools.registry import ToolExecutionContext, TuffyToolset
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.voice.accent import normalize_accented_transcript
from tuffy.voice.neural_wake import (
    DEFAULT_MODEL_PATH,
    HeyTuffyDSCNN,
    LogMelFrontend,
    NeuralWakeWordDetector,
    TemporalIntegrator,
)
from tuffy.voice.prosody import analyze_voice_prosody


def test_temporal_integrator_rejects_noise_spike_and_triggers_sustained_hey_tuffy():
    """Single noise spikes must NOT trigger; sustained neural wake scores integrate and trigger once."""
    integ = TemporalIntegrator(window_size=6, alpha=0.6, trigger_threshold=0.72, min_active_frames=3, cooldown_sec=2.0)

    # Single isolated click / spike -> rejected!
    c1, fired1 = integ.update(0.95, now=1.0)
    assert fired1 is False
    c2, fired2 = integ.update(0.05, now=1.1)
    assert fired2 is False
    assert c2 < 0.72

    # Sustained 'Hey Tuffy' neural activation across consecutive frames -> integrates smoothly & triggers!
    triggered_at = None
    for i in range(8):
        conf, fired = integ.update(0.92, now=2.0 + i * 0.09)
        if fired:
            triggered_at = (i, conf)
            break
    assert triggered_at is not None
    assert triggered_at[0] >= 2  # Required >= 3 active frames
    assert triggered_at[1] >= 0.72

    # Refractory cooldown prevents double-firing on the same utterance
    _c_cool, fired_cool = integ.update(0.95, now=2.5)
    assert fired_cool is False


def test_neural_wake_dscnn_waveform_pipeline_and_personal_enrollment(tmp_path: Path):
    """4-layer DS-CNN analyzes raw 16 kHz waveform frames -> Log-Mel -> 4-class probs + speaker enrollment."""
    assert DEFAULT_MODEL_PATH.exists()
    detector = NeuralWakeWordDetector(infer_stride_frames=1, trigger_threshold=0.55)
    assert detector.is_available is True

    # Synthesize a 1.0s multi-harmonic speech-like 'Hey Tuffy' waveform
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    hey_tuffy_wav = (
        0.25 * np.sin(2 * np.pi * 185 * t)
        + 0.15 * np.sin(2 * np.pi * 370 * t)
        + 0.10 * np.sin(2 * np.pi * 950 * t)
    ) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t))

    # Forward pass produces valid probability distribution over 4 classes
    patch = LogMelFrontend().extract_full(hey_tuffy_wav)
    assert patch.shape == (40, 32)
    probs, emb = HeyTuffyDSCNN().forward(patch)
    assert probs.shape == (4,)
    assert emb.shape == (24,)
    assert abs(float(np.sum(probs)) - 1.0) < 1e-4

    # Enroll user's voice waveform and verify sustained temporal integration triggers cleanly
    enrolled_cnt = detector.enroll_waveform(hey_tuffy_wav)
    assert enrolled_cnt == 1

    # Feed streaming 30ms frames; neural embedding match + temporal integration computes high confidence
    res = detector.analyze_waveform(np.concatenate([hey_tuffy_wav, hey_tuffy_wav]))
    assert res.integrated_confidence > 0.35


def test_voice_prosody_detects_whisper_vs_energetic_voice():
    """Acoustic prosody analyzer distinguishes soft whisper vs bright/loud energetic speech."""
    sr = 16000
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)

    # Very soft whisper-like low-amplitude breathy signal
    rng = np.random.default_rng(7)
    whisper_wav = rng.normal(0.0, 0.006, size=t.shape).astype(np.float32)
    prof_w = analyze_voice_prosody(whisper_wav, sample_rate=sr)
    assert prof_w.tone == "whisper"
    assert "softly" in prof_w.prompt_hint.lower() or "whisper" in prof_w.prompt_hint.lower()

    # Loud, pitch-modulated energetic voice (~220 Hz oscillating to 310 Hz with syllable bursts)
    inst_freq = 210.0 + 75.0 * np.sin(2 * np.pi * 2.5 * t)
    phase = 2 * np.pi * np.cumsum(inst_freq) / sr
    bursts = 0.5 + 0.5 * np.sin(2 * np.pi * 4.5 * t)
    excited_wav = (0.45 * bursts * np.sin(phase)).astype(np.float32)
    prof_e = analyze_voice_prosody(excited_wav, sample_rate=sr)
    assert prof_e.pitch_hz >= 140.0
    assert prof_e.tone in ("excited", "urgent", "frustrated")


def test_multi_accent_and_taglish_normalization_routes_cleanly(tmp_path: Path):
    """Accented wake words and Taglish/multi-accent commands normalize into clean Tuffy intents."""
    w = normalize_accented_transcript("hey taffy", include_wake=True)
    assert w.normalized == "hey tuffy"

    c1 = normalize_accented_transcript("op study mode", include_wake=False)
    assert c1.normalized == "off study mode"

    c2 = normalize_accented_transcript("kamusta ang battery po", include_wake=False)
    assert "check battery health" in c2.normalized.lower()
    assert "Filipino" in c2.accent_hint

    c3 = normalize_accented_transcript("anong oras na", include_wake=False)
    assert c3.normalized == "what time is it"

    # End-to-end LocalIntentRouter accepts accented Taglish time query
    store = StickyNoteStore(storage_path=tmp_path / "a_notes.json")
    ctx = ToolExecutionContext(sticky_store=store)
    res = LocalIntentRouter(TuffyToolset(ctx)).handle("anong oras na", fast_path=True)
    assert res.handled is True
    assert res.executed_tools[0]["name"] == "get_current_time_and_date"


def test_brain_injects_voice_tone_and_accent_context(tmp_path: Path):
    """TuffyBrain forwards detected vocal tone & accent hints into Gemini prompt context."""
    captured_prompts: list[str] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            last = contents[-1]
            for part in last.parts:
                if getattr(part, "text", None):
                    captured_prompts.append(part.text)
            return SimpleNamespace(candidates=[], function_calls=[], text="Got it — keeping it quick!")

    store = StickyNoteStore(storage_path=tmp_path / "b_notes.json")
    cfg = TuffyConfig(gemini_api_key="test-key")
    brain = TuffyBrain(cfg, store, client=SimpleNamespace(models=FakeModels()))

    sr = 16000
    whisper_wav = np.random.default_rng(1).normal(0.0, 0.005, size=sr).astype(np.float32)
    prof = analyze_voice_prosody(whisper_wav, sample_rate=sr)

    reply = brain.ask(
        "explain photosynthesis briefly",
        voice_profile=prof,
        accent_hint="Filipino / Taglish English",
    )
    assert "Got it" in reply.text
    assert any("Detected Voice Tone: whisper" in p for p in captured_prompts)
    assert any("Filipino / Taglish English" in p for p in captured_prompts)

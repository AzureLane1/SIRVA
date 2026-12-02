"""Tests for Windows auto-startup, instant local fast-path, offline fallback, conversational mic, and offline Vosk."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tuffy.ai.brain import TuffyBrain
from tuffy.config import TuffyConfig
from tuffy.tools import startup
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.tools.timers import TimerManager
from tuffy.voice import offline_stt
from tuffy.voice.dsp import HighPassFilter, boost_frame_to_pcm16, compute_rms
from tuffy.voice.stt import SAMPLE_RATE, VoiceListener, _sensitivity_params


def test_startup_command_includes_quiet_flag():
    cmd = startup.get_startup_command()
    assert "--startup" in cmd
    res = startup.set_startup_enabled(True)
    assert res["ok"] is True
    assert res["enabled"] is True


def test_conversational_mic_sensitivity_no_shouting():
    # Normal recommended sensitivity (70 and 90) must be far more sensitive than old 0.0065/2.10
    snr_70, rms_70 = _sensitivity_params(70)
    assert snr_70 <= 1.60
    assert rms_70 <= 0.0025

    # 75 Hz default HPF preserves 110 Hz male vocal fundamental much better than 120 Hz
    hpf = HighPassFilter()  # default 75 Hz
    t = np.arange(SAMPLE_RATE // 2, dtype=np.float32) / SAMPLE_RATE
    male_voice = 0.01 * np.sin(2.0 * np.pi * 110.0 * t)
    out = hpf.process(male_voice)
    assert compute_rms(out) > compute_rms(male_voice) * 0.78

    # Live frame booster amplifies quiet normal speech cleanly for Vosk without clipping
    quiet_frame = (0.003 * np.sin(2.0 * np.pi * 400.0 * t[:480])).astype(np.float32)
    pcm = boost_frame_to_pcm16(quiet_frame, noise_floor_rms=0.001)
    assert len(pcm) == 480 * 2
    boosted = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32767.0
    assert compute_rms(boosted) > compute_rms(quiet_frame) * 10.0


def test_brain_fast_path_skips_cloud_for_instant_commands(tmp_path: Path):
    """Simple everyday commands execute locally in <30ms WITHOUT calling Gemini cloud."""
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    timers = TimerManager()
    cfg = TuffyConfig(gemini_api_key="test-key")

    cloud_calls = {"n": 0}

    class SpyModels:
        def generate_content(self, model, contents, config):
            cloud_calls["n"] += 1
            return SimpleNamespace(function_calls=[], candidates=[], text="From Gemini")

    brain = TuffyBrain(cfg, store, timers=timers, client=SimpleNamespace(models=SpyModels()))

    # Math, unit conversion, world clock, timer, creator -> ALL instant local fast-path!
    r1 = brain.ask("what is 15% of 840?")
    assert r1.rich_card is not None and r1.rich_card["value"] == "126"
    assert cloud_calls["n"] == 0

    r2 = brain.ask("convert 100 C to F")
    assert r2.rich_card is not None and "212.0°F" in r2.rich_card["value"]
    assert cloud_calls["n"] == 0

    r3 = brain.ask("what time is it in Tokyo?")
    assert r3.rich_card is not None
    assert cloud_calls["n"] == 0

    r4 = brain.ask("set a 2 minute timer for noodles")
    assert "timer" in r4.text.lower() or "2" in r4.text
    assert cloud_calls["n"] == 0
    timers.cancel_all()

    # Complex open-ended request STILL routes to Gemini cloud!
    r_ai = brain.ask("Write a short haiku about rain in Manila")
    assert r_ai.text == "From Gemini"
    assert cloud_calls["n"] == 1


def test_brain_automatic_offline_fallback_on_network_error(tmp_path: Path):
    """When offline or Gemini raises a ConnectionError, Tuffy falls back cleanly to LocalIntentRouter."""
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    timers = TimerManager()
    cfg = TuffyConfig(gemini_api_key="test-key")

    class FailingModels:
        def generate_content(self, model, contents, config):
            raise ConnectionError("Failed to establish a new connection: [Errno -3] Temporary failure in name resolution")

    brain = TuffyBrain(cfg, store, timers=timers, client=SimpleNamespace(models=FailingModels()))

    # Sticky note creation normally goes to Gemini online, but MUST work seamlessly offline!
    r_note = brain.ask("Place a sticky note for tomorrow: study math and finish slides")
    assert r_note.error is None
    assert len(store.list_notes()) == 1
    assert "sticky note" in r_note.text.lower()

    # Multi-step offline chaining ("and") also works cleanly when offline!
    r_multi = brain.ask("what is 25 * 4 and set a 1 minute timer for tea")
    assert r_multi.error is None
    assert "100" in r_multi.text
    timers.cancel_all()

    # Pure generative prompt offline gives a clear, helpful offline explanation instead of raw traceback
    r_essay = brain.ask("Write a 5-page essay on philosophy")
    assert r_essay.error is None
    assert "offline" in r_essay.text.lower()


def test_offline_vosk_engine_and_voice_listener_offline_fallback(monkeypatch):
    """VoiceListener falls back immediately to predecoded offline Vosk transcript when offline."""
    offline_stt.mark_offline()
    vl = VoiceListener(wake_word="tuffy")
    # Even if Google STT isn't reachable, predecoded offline Vosk text returns immediately
    out = vl._transcribe_pcm(b"\x01\x00" * 400, predecoded_offline="set brightness to 50")
    assert out == "set brightness to 50"

    # Also test OfflineVoskEngine.transcribe_pcm with a mocked KaldiRecognizer
    class FakeRec:
        def AcceptWaveform(self, _chunk):
            return True

        def Result(self):
            return json.dumps({"text": "open spotify"})

        def FinalResult(self):
            return json.dumps({"text": ""})

    monkeypatch.setattr(vl.offline_engine, "create_command_recognizer", lambda: FakeRec())
    assert vl.offline_engine.transcribe_pcm(b"\x01\x00" * 1600) == "open spotify"
    offline_stt.mark_online()

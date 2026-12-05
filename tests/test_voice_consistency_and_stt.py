"""Regression tests for consistent female TTS voice, STT accuracy priority,
native microphone sample-rate resampling, offline ASR repair, and YouTube routing.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sirva.ai.local_router import LocalIntentRouter
from sirva.config import SirvaConfig
from sirva.tools.registry import SirvaToolset, ToolExecutionContext
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.ui.settings_dialog import EDGE_VOICES
from sirva.voice import stt as stt_mod
from sirva.voice.accent import normalize_accented_transcript
from sirva.voice.stt import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    VoiceListener,
    _build_wake_grammar_phrases,
    _resample_to_16k,
)
from sirva.voice.tts import (
    DEFAULT_FEMALE_VOICE,
    SpeechEngine,
    StreamingSpeechSession,
    _select_female_sapi_voice,
    enforce_female_voice,
    is_male_voice_name,
)


def test_enforce_female_voice_blocks_male_and_preserves_female():
    for male in (
        "en-US-GuyNeural",
        "en-GB-RyanNeural",
        "en-PH-JamesNeural",
        "Microsoft David Desktop",
        "Microsoft Mark - English (United States)",
        "Microsoft George - English (United Kingdom)",
        "",
        None,
    ):
        assert enforce_female_voice(male) == DEFAULT_FEMALE_VOICE

    for female in (
        "en-US-AriaNeural",
        "en-US-JennyNeural",
        "en-US-AvaNeural",
        "en-GB-SoniaNeural",
        "en-AU-NatashaNeural",
        "en-PH-RosaNeural",
    ):
        assert is_male_voice_name(female) is False
        assert enforce_female_voice(female) == female

    eng = SpeechEngine(voice="en-US-GuyNeural", enabled=True)
    assert eng.voice == DEFAULT_FEMALE_VOICE
    eng.configure(voice="en-GB-RyanNeural", rate="+4%", enabled=True)
    assert eng.voice == DEFAULT_FEMALE_VOICE
    eng.configure(voice="en-PH-RosaNeural", rate="+2%", enabled=True)
    assert eng.voice == "en-PH-RosaNeural"


def test_settings_dialog_offers_only_female_voices():
    assert len(EDGE_VOICES) >= 5
    for label, voice_id in EDGE_VOICES:
        assert "male" not in label.lower().replace("female", "")
        assert is_male_voice_name(voice_id) is False


def test_select_female_sapi_voice_prefers_zira_over_david_and_mark():
    class FakeSapiEngine:
        def __init__(self, voices):
            self._voices = voices
            self.selected_voice = None

        def getProperty(self, prop):
            if prop == "voices":
                return self._voices
            return None

        def setProperty(self, prop, value):
            if prop == "voice":
                self.selected_voice = value

    voices = [
        SimpleNamespace(id="HKEY_DAVID", name="Microsoft David Desktop - English (United States)", gender="VoiceGenderMale"),
        SimpleNamespace(id="HKEY_MARK", name="Microsoft Mark - English (United States)", gender="VoiceGenderMale"),
        SimpleNamespace(id="HKEY_ZIRA", name="Microsoft Zira Desktop - English (United States)", gender="VoiceGenderFemale"),
    ]
    fake = FakeSapiEngine(voices)
    chosen = _select_female_sapi_voice(fake)
    assert chosen == "HKEY_ZIRA"
    assert fake.selected_voice == "HKEY_ZIRA"

    # Never explicitly pick a male voice when no female voice is listed
    male_only = FakeSapiEngine(voices[:2])
    assert _select_female_sapi_voice(male_only) is None
    assert male_only.selected_voice is None


def test_streaming_speech_session_locks_backend_per_reply(monkeypatch):
    eng = SpeechEngine(voice="en-US-AriaNeural", enabled=True)
    synth_calls: list[str] = []
    sapi_calls: list[str] = []

    def fake_synth(text: str):
        synth_calls.append(text)
        return None  # Simulate offline / edge failure on sentence 1

    monkeypatch.setattr(eng, "_synthesize_to_file", fake_synth)
    monkeypatch.setattr(eng, "_speak_pyttsx3", lambda text: sapi_calls.append(text))

    sess = StreamingSpeechSession(eng)
    sess.push_sentence("First sentence.")
    sess.push_sentence("Second sentence.")
    sess.push_sentence("Third sentence.")
    sess.finish_and_wait(timeout=5.0)

    assert len(synth_calls) == 1  # Locked to SAPI5 after sentence 1 — zero mid-reply voice flip-flop
    assert sapi_calls == ["First sentence.", "Second sentence.", "Third sentence."]


def test_edge_tts_retries_once_and_requires_two_failures_before_cooldown(tmp_path: Path, monkeypatch):
    eng = SpeechEngine(voice="en-US-AriaNeural", enabled=True)
    eng._piper_info = None
    monkeypatch.setattr("sirva.voice.offline_stt.is_internet_available", lambda force_check=False: True)
    monkeypatch.setattr("sirva.voice.tts.TTS_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    attempts = {"count": 0, "fail_until": 1}

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, rate: str):
            self.voice = voice

        async def save(self, out_path: str):
            attempts["count"] += 1
            if attempts["count"] <= attempts["fail_until"]:
                raise TimeoutError("transient hiccup")
            Path(out_path).write_bytes(b"ID3" + b"\x00" * 400)

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=FakeCommunicate))
    monkeypatch.setitem(sys.modules, "pygame", SimpleNamespace())

    # Fails attempt 1, succeeds on retry attempt 2 -> no cooldown!
    res = eng._synthesize_to_file("Hello there, systems online.")
    assert res is not None and res[0] == "file"
    assert attempts["count"] == 2
    assert eng._edge_consec_failures == 0
    assert eng._edge_offline_until == 0.0

    # Now fail BOTH attempts once -> consec_failures=1, still NOT locked out
    attempts["count"] = 0
    attempts["fail_until"] = 99
    assert eng._synthesize_to_file("A brand new longer uncached test sentence that exceeds nothing.") is None
    assert eng._edge_consec_failures == 1
    assert eng._edge_offline_until == 0.0

    # Second consecutive full failure -> triggers short 20s cooldown
    assert eng._synthesize_to_file("Another uncached sentence failing consecutively right now.") is None
    assert eng._edge_consec_failures == 2
    assert eng._edge_offline_until > time.monotonic()


def test_config_load_migrates_legacy_wake_word_and_male_voice(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr("sirva.config.APP_DATA_DIR", tmp_path)
    monkeypatch.setattr("sirva.config.CONFIG_FILE", cfg_file)

    for legacy_wake in ("tuffy", "taffy", ""):
        cfg_file.write_text(
            json.dumps({"wake_word": legacy_wake, "tts_voice": "en-US-GuyNeural"}),
            encoding="utf-8",
        )
        loaded = SirvaConfig.load()
        assert loaded.wake_word == "sirva"
        assert loaded.tts_voice == DEFAULT_FEMALE_VOICE


def test_stt_prefers_google_over_vosk_when_online(monkeypatch):
    vl = VoiceListener(wake_word="sirva")
    pcm = b"\x01\x02" * 4000

    # Online: must query Google STT instead of returning Vosk's misheard "oh you choose"
    monkeypatch.setattr(stt_mod, "is_internet_available", lambda force_check=False: True)
    monkeypatch.setattr(vl, "_transcribe_google", lambda _pcm: "open youtube")
    assert vl._transcribe_pcm(pcm, predecoded_offline="oh you choose") == "open youtube"

    # Offline: cleanly falls back to predecoded Vosk string
    monkeypatch.setattr(stt_mod, "is_internet_available", lambda force_check=False: False)
    assert vl._transcribe_pcm(pcm, predecoded_offline="open spotify") == "open spotify"


def test_accent_normalizer_repairs_oh_you_choose_without_false_positives():
    assert normalize_accented_transcript("oh you choose", include_wake=False).normalized == "open youtube"
    assert normalize_accented_transcript("open you tube", include_wake=False).normalized == "open youtube"
    assert normalize_accented_transcript("hope and youtube", include_wake=False).normalized == "open youtube"
    assert normalize_accented_transcript("spot if i", include_wake=False).normalized == "spotify"
    assert normalize_accented_transcript("power point", include_wake=False).normalized == "powerpoint"
    assert normalize_accented_transcript("this cord", include_wake=False).normalized == "discord"
    assert normalize_accented_transcript("row blocks", include_wake=False).normalized == "roblox"

    # Must NOT rewrite casual "oh you too" into "open youtube"
    assert normalize_accented_transcript("oh you too", include_wake=False).normalized == "oh you too"

    # Legacy "hey taffy" is no longer rewritten to "hey sirva"
    assert normalize_accented_transcript("hey taffy", include_wake=True).normalized == "hey taffy"


def test_resample_to_16k_converts_48k_and_44k1_accurately():
    # 30ms @ 48000 Hz -> 480 samples @ 16000 Hz
    t48 = np.arange(1440, dtype=np.float32) / 48000.0
    sig48 = np.sin(2.0 * np.pi * 440.0 * t48).astype(np.float32)
    out16 = _resample_to_16k(sig48, 48000)
    assert out16.shape == (FRAME_SAMPLES,)
    assert out16.dtype == np.float32

    # 1.0s @ 44100 Hz -> 16000 samples @ 16000 Hz with dominant frequency near 440 Hz
    t44 = np.arange(44100, dtype=np.float32) / 44100.0
    sig44 = np.sin(2.0 * np.pi * 440.0 * t44).astype(np.float32)
    out44 = _resample_to_16k(sig44, 44100)
    assert out44.shape == (SAMPLE_RATE,)
    freqs = np.fft.rfftfreq(len(out44), d=1.0 / SAMPLE_RATE)
    peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(out44))))])
    assert abs(peak_hz - 440.0) < 3.0


def test_open_stream_falls_back_to_48k_and_emits_480_sample_frames(monkeypatch):
    captured_callback = {}

    class FakeStream:
        def __init__(self, device, samplerate, channels, dtype, blocksize, callback):
            if samplerate == 16000:
                raise RuntimeError("Invalid sample rate 16000 on Bluetooth/USB mic")
            self.samplerate = samplerate
            self.blocksize = blocksize
            captured_callback["fn"] = callback

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    fake_sd = SimpleNamespace(
        query_devices=lambda *a, **kw: {"default_samplerate": 48000.0},
        InputStream=FakeStream,
    )
    monkeypatch.setattr(stt_mod, "sd", fake_sd)

    vl = VoiceListener(wake_word="sirva")
    assert vl._open_stream() is True
    assert vl._active_samplerate == 48000

    # Push one 30ms stereo-shaped 48 kHz callback frame (1440 samples)
    indata = np.ones((1440, 1), dtype=np.float32) * 0.25
    captured_callback["fn"](indata, 1440, None, None)
    frame = vl._frame_queue.get_nowait()
    assert frame.shape == (FRAME_SAMPLES,)
    assert np.allclose(frame, 0.25, atol=1e-4)


def test_local_router_opens_youtube_directly_including_offline_repair(tmp_path: Path, monkeypatch):
    opened_urls: list[str] = []
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    ctx = ToolExecutionContext(sticky_store=store)
    toolset = SirvaToolset(ctx)
    monkeypatch.setattr(
        toolset,
        "open_website",
        lambda url: (opened_urls.append(url) or {"ok": True, "message": f"Opened {url}."}),
    )
    router = LocalIntentRouter(toolset)

    r1 = router.handle("open youtube", fast_path=True)
    assert r1.handled is True
    assert opened_urls[-1] == "https://www.youtube.com"

    r2 = router.handle("oh you choose", fast_path=True)
    assert r2.handled is True
    assert opened_urls[-1] == "https://www.youtube.com"


def test_wake_grammar_has_no_legacy_taffy():
    phrases = _build_wake_grammar_phrases("sirva")
    assert "hey sirva" in phrases
    assert "hey serva" in phrases
    assert "hey silva" in phrases
    assert "hey sirba" in phrases
    assert all("taffy" not in p and "toffee" not in p for p in phrases)

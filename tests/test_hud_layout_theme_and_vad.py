"""Tests for HUD non-clipping geometry, Yellow->Light Blue tech theme switch, and fast AGC-proof VAD endpointing."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication

from sirva.ui.edge_glow import SiriEdgeGlowOverlay
from sirva.ui.jarvis_hud import HUD_BLUE, HUD_GOLD, JarvisHudWindow
from sirva.ui.waveform import WaveState
from sirva.voice.stt import _CommandEndpointTracker


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_jarvis_hud_never_clips_any_widget_or_button():
    """Every wing, button (MEM/NEW/⚙/✕), weather box, chat feed, and EXEC bar fits inside the HUD."""
    app = _app()
    hud = JarvisHudWindow()
    try:
        hud.show_hud()
        app.processEvents()

        w, h = hud.width(), hud.height()
        assert w >= 860 and h >= 520

        widgets_to_check = [
            ("top_title", hud._top_title),
            ("mem_btn", hud._mem_btn),
            ("new_btn", hud._new_btn),
            ("set_btn", hud._set_btn),
            ("close_btn", hud._close_btn),
            ("left_panel", hud._left_panel),
            ("right_panel", hud._right_panel),
            ("reactor", hud.reactor),
            ("hud_feed", hud._hud_feed),
            ("cmd_input", hud._cmd_input),
            ("send_btn", hud._send_btn),
            ("clock_label", hud._clock_label),
            ("weather_label", hud._weather_label),
        ] + [(f"tact_{i}", b) for i, b in enumerate(hud._tact_buttons)]

        for name, widget in widgets_to_check:
            top_left = widget.mapTo(hud, QPoint(0, 0))
            right = top_left.x() + widget.width()
            bottom = top_left.y() + widget.height()
            assert top_left.x() >= 0, f"{name} clips left edge ({top_left.x()})"
            assert top_left.y() >= 0, f"{name} clips top edge ({top_left.y()})"
            assert right <= w, f"{name} clips right edge ({right} > {w})"
            assert bottom <= h, f"{name} clips bottom edge ({bottom} > {h})"
    finally:
        hud.hide_hud()
        hud.deleteLater()
        app.processEvents()


def test_jarvis_hud_switches_yellow_idle_to_light_blue_tech_when_called():
    """Standby/idle HUD is Golden Yellow; calling SIRVA switches HUD & sphere to Light Blue Tech J.A.R.V.I.S."""
    app = _app()
    hud = JarvisHudWindow()
    try:
        hud.show_hud()
        app.processEvents()

        # 1. Idle (not called) -> Golden Yellow
        assert hud.is_tech_blue_active is False
        assert HUD_GOLD in hud._top_title.styleSheet()
        p_idle, _ = hud.reactor._active_palette()
        assert p_idle.name().lower() == "#ffb81c"

        # 2. Called / Listening -> Futuristic Light Blue Tech J.A.R.V.I.S.
        hud.set_state(WaveState.LISTENING, "Listening...")
        app.processEvents()
        assert hud.is_tech_blue_active is True
        assert HUD_BLUE in hud._top_title.styleSheet()
        assert hud._cpu_gauge._tech_active is True
        assert hud._cpu_spark._tech_active is True
        p_listen, b_listen = hud.reactor._active_palette()
        assert p_listen.name().lower() == "#38bdf8"
        assert b_listen.name().lower() == "#00e5ff"
        hud.repaint()

        # 3. Thinking & Speaking remain Light Blue Tech J.A.R.V.I.S.
        for active_state in (WaveState.THINKING, WaveState.SPEAKING, WaveState.VISION):
            hud.set_state(active_state, active_state.name)
            assert hud.is_tech_blue_active is True
            hud.repaint()

        # 4. Back to Idle -> returns smoothly to Golden Yellow
        hud.set_state(WaveState.IDLE, "Ready")
        app.processEvents()
        assert hud.is_tech_blue_active is False
        assert HUD_GOLD in hud._top_title.styleSheet()
        assert hud._cpu_gauge._tech_active is False
        assert hud._cpu_spark._tech_active is False
        hud.repaint()

        # 5. Edge glow paints cleanly in active Light Blue Tech mode
        glow = SiriEdgeGlowOverlay()
        glow.set_active_state(WaveState.LISTENING, enabled=True)
        glow.repaint()
        glow.force_hide()
        glow.deleteLater()
    finally:
        hud.hide_hud()
        hud.deleteLater()
        app.processEvents()


def test_command_endpoint_tracker_finishes_good_morning_fast_under_agc_noise():
    """Saying 'Good morning' followed by laptop fan/AGC noise rising 2x+ finishes in ~1s, NEVER 20s."""
    tracker = _CommandEndpointTracker(
        base_noise_floor=0.005,
        speech_thresh=0.0074,  # 0.005 * 1.48 (exact default normal-voice threshold)
        post_silence_frames=28,  # 0.84s at 30ms/frame
        max_frames=600,  # 18s cap
    )

    # 25 frames (~0.75s) of user saying "Good morning" at normal volume
    finished_during_speech = False
    for _ in range(25):
        if tracker.feed(0.062):
            finished_during_speech = True
    assert finished_during_speech is False

    # User stops speaking, and Windows Mic AGC boosts laptop fan hum from 0.005 -> 0.012 (> speech_thresh!)
    frames_after_speech = 0
    finished = False
    for _ in range(100):  # max 3 seconds
        frames_after_speech += 1
        if tracker.feed(0.012):
            finished = True
            break

    assert finished is True
    assert frames_after_speech <= 45, f"Expected fast end-of-speech (~0.85–1.3s), took {frames_after_speech * 30}ms"


def test_command_endpoint_tracker_ignores_single_click_and_preserves_mid_sentence_pause():
    """Single 30ms click doesn't reset silence; real 0.45s mid-sentence pause stays open."""
    tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=28,
        max_frames=600,
    )

    # First clause: 20 frames of speech
    for _ in range(20):
        assert tracker.feed(0.055) is False

    # Brief 0.45s pause (15 frames) mid-sentence -> must NOT cut off!
    for _ in range(15):
        assert tracker.feed(0.0045) is False

    # Second clause resumes -> resets silence cleanly!
    for _ in range(20):
        assert tracker.feed(0.052) is False
    assert tracker.silence_frames == 0

    # End of sentence with one stray 30ms desk click in the middle of silence
    finished_at = None
    for i in range(45):
        rms = 0.04 if i == 12 else 0.0045
        if tracker.feed(rms):
            finished_at = i + 1
            break

    assert finished_at is not None
    assert finished_at <= 32


def test_siri_speed_config_migration_instant_stt_and_zero_tool_chat_fast_lane(tmp_path, monkeypatch):
    """Verify sub-second Siri-speed optimizations across config migration, 0ms STT, and zero-tool chat."""
    import json
    from types import SimpleNamespace
    from sirva.ai.brain import SirvaBrain
    from sirva.config import SirvaConfig
    from sirva.tools.sticky_notes_store import StickyNoteStore
    from sirva.voice import stt as stt_mod
    from sirva.voice.stt import SAMPLE_RATE, VoiceListener

    # 1. Existing users with saved 1.1s / 2.0s post_speech_silence auto-upgrade to Siri-fast 0.55s
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"post_speech_silence": 1.1}), encoding="utf-8")
    loaded = SirvaConfig.load(config_path=cfg_file)
    assert abs(loaded.post_speech_silence - 0.55) < 0.01

    # 2. 0ms instant Vosk fast-accept for unambiguous crisp phrases ('good morning', 'how are you', 'thanks')
    vl = VoiceListener(wake_word="sirva")
    cloud_calls = {"n": 0}
    vl.set_cloud_audio_transcriber(lambda _p, _sr, hint_vocab=None: (cloud_calls.__setitem__("n", cloud_calls["n"] + 1) or "x"))
    monkeypatch.setattr(stt_mod, "is_internet_available", lambda force_check=False: True)
    short_pcm = b"\x02\x00" * int(SAMPLE_RATE * 0.9)
    assert vl._transcribe_pcm(short_pcm, predecoded_offline="good morning") == "good morning"
    assert vl.last_stt_engine == "vosk_instant"
    assert cloud_calls["n"] == 0

    # 3. Zero-tool conversational fast-lane + Flash-Lite quick banter routing in SirvaBrain
    seen: list[tuple[str, object]] = []

    class _FastModels:
        def generate_content(self, *, model, contents, config):
            seen.append((model, getattr(config, "tools", None)))
            return SimpleNamespace(
                text="Doing great! How's your morning going?",
                function_calls=[],
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))],
            )

    brain = SirvaBrain(
        SirvaConfig(),
        StickyNoteStore(storage_path=tmp_path / "notes.json"),
        client=SimpleNamespace(models=_FastModels()),
    )
    r_chat = brain.ask("Hey, how are you?")
    assert "morning" in r_chat.text.lower()
    assert seen[-1][0] == "gemini-3.5-flash-lite"
    assert seen[-1][1] is None  # ZERO tool schemas sent for pure casual conversation!

    # Action commands still include tools and run on primary model
    brain.ask("Open Word, write me a 4 paragraph essay about AI")
    assert seen[-1][0] == "gemini-4-hydrogen"
    assert seen[-1][1] is not None and len(seen[-1][1]) >= 20


def test_siri_dynamic_endpointing_captures_full_8_second_deep_speech_without_cutoff():
    """Short 'Good morning' finishes in ~0.55s, while an 8s deep query survives 0.85s thinking breaths."""
    # 1. Short phrase (<1.8s spoken) -> finishes in ~0.54s (18 frames)
    short_tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=18,
        max_frames=833,
    )
    for _ in range(25):  # 0.75s speech
        assert short_tracker.feed(0.06) is False
    short_end = 0
    for i in range(40):
        short_end = i + 1
        if short_tracker.feed(0.004):
            break
    assert short_end <= 20

    # 2. Deep 8-second query (>=4.5s spoken) with a 0.84s (28-frame) thinking pause mid-sentence!
    deep_tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=18,
        max_frames=833,  # 25s
    )
    # 5.5s (184 frames) of continuous deep speech
    for _ in range(184):
        assert deep_tracker.feed(0.055) is False
    # 0.84s (28 frames) thinking breath -> MUST NOT cut off an 8s deep query!
    for _ in range(28):
        assert deep_tracker.feed(0.0045) is False
    # Remaining 2.5s (83 frames) of speech -> resets silence cleanly
    for _ in range(83):
        assert deep_tracker.feed(0.052) is False
    assert deep_tracker.silence_frames == 0

    # User finishes speaking -> completes cleanly in ~1.02s (34 frames)
    deep_end = 0
    for i in range(50):
        deep_end = i + 1
        if deep_tracker.feed(0.0045):
            break
    assert 30 <= deep_end <= 38


def test_cloudflare_worker_v2_optimizations_present():
    """Verify server worker.js includes edge failover, zero-buffering SSE, and Smart Placement."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    worker_js = (root / "backend" / "cloudflare-worker" / "worker.js").read_text(encoding="utf-8")
    wrangler_toml = (root / "backend" / "cloudflare-worker" / "wrangler.toml").read_text(encoding="utf-8")

    assert "MODEL_FAILOVER_CHAIN" in worker_js
    assert "X-Accel-Buffering" in worker_js
    assert "AbortController" in worker_js
    assert "x-sirva-model-used" in worker_js
    assert "mode = \"smart\"" in wrangler_toml



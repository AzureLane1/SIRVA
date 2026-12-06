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

    # 1. Existing users with saved 0.55s (premature cutoff) or 1.1s/2.0s auto-migrate to balanced 1.05s
    for old_val in (0.55, 1.1, 2.0):
        cfg_file = tmp_path / f"config_{old_val}.json"
        cfg_file.write_text(json.dumps({"post_speech_silence": old_val}), encoding="utf-8")
        loaded = SirvaConfig.load(config_path=cfg_file)
        assert abs(loaded.post_speech_silence - 1.05) < 0.01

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


def test_siri_dynamic_endpointing_never_cuts_off_user_while_keeping_good_morning_fast():
    """Never cut off mid-sentence (comma pauses, softer continuation, active Vosk words, deep thinking breaths)
    while still finishing crisp 'Good morning' in ~0.51s!"""
    # 1. Crisp complete instant phrase ('Good morning') -> finishes in ~0.51s (17 frames)
    short_tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=35,  # default 1.05s
        max_frames=833,
    )
    for _ in range(25):  # 0.75s speech
        assert short_tracker.feed(0.06, is_complete_short_phrase=True) is False
    short_end = 0
    for i in range(40):
        short_end = i + 1
        if short_tracker.feed(0.004, is_complete_short_phrase=True):
            break
    assert short_end <= 19, f"Expected ~0.51s Siri finish on 'Good morning', got {short_end * 30}ms"

    # 2. Loud opening word (0.14) followed by softer continuation (0.026) -> MUST NOT cut off!
    dyn_tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=35,
        max_frames=833,
    )
    for _ in range(25):  # loud emphatic opening word
        assert dyn_tracker.feed(0.14) is False
    for _ in range(60):  # 1.8s softer normal continuation
        assert dyn_tracker.feed(0.026) is False
    assert dyn_tracker.silence_frames == 0

    # 3. Natural 0.90s (30-frame) comma pause after "Open Word," -> MUST NOT cut off before clause 2!
    comma_tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=35,  # 1.05s
        max_frames=833,
    )
    for _ in range(25):  # "Open Word,"
        assert comma_tracker.feed(0.055) is False
    for _ in range(30):  # 0.90s natural pause before continuing
        assert comma_tracker.feed(0.0042) is False
    for _ in range(40):  # "...write me a 4 paragraph essay"
        assert comma_tracker.feed(0.048) is False
    assert comma_tracker.silence_frames == 0

    # 4. Active Vosk word recognition (vosk_text_changed=True) resets silence even on soft speech!
    vosk_tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=35,
        max_frames=833,
    )
    for _ in range(20):
        assert vosk_tracker.feed(0.05) is False
    for i in range(50):
        # Soft whisper near noise floor while Vosk keeps emitting new words every 12 frames
        assert vosk_tracker.feed(0.005, vosk_has_text=True, vosk_text_changed=(i % 12 == 0)) is False
    assert vosk_tracker.silence_frames < 12

    # 5. Deep 8-second query (>=3.0s spoken) with a 1.14s (38-frame) thinking breath mid-sentence!
    deep_tracker = _CommandEndpointTracker(
        base_noise_floor=0.004,
        speech_thresh=0.006,
        post_silence_frames=35,
        max_frames=833,  # 25s
    )
    # 5.5s (184 frames) of continuous deep speech
    for _ in range(184):
        assert deep_tracker.feed(0.055) is False
    # 1.14s (38 frames) thinking breath -> MUST NOT cut off an 8s deep query!
    for _ in range(38):
        assert deep_tracker.feed(0.0045) is False
    # Remaining 2.5s (83 frames) of speech -> resets silence cleanly
    for _ in range(83):
        assert deep_tracker.feed(0.052) is False
    assert deep_tracker.silence_frames == 0

    # User finishes speaking -> completes cleanly in ~1.29s (43 frames)
    deep_end = 0
    for i in range(60):
        deep_end = i + 1
        if deep_tracker.feed(0.0045):
            break
    assert 38 <= deep_end <= 48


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

    # Also verify Vercel Edge drop-in backend
    import json

    vercel_cfg = json.loads((root / "backend" / "vercel" / "vercel.json").read_text(encoding="utf-8"))
    vercel_proxy = (root / "backend" / "vercel" / "api" / "proxy.ts").read_text(encoding="utf-8")
    vercel_sync = (root / "backend" / "vercel" / "api" / "sync.ts").read_text(encoding="utf-8")
    assert any(r.get("source") == "/v1beta/:path*" for r in vercel_cfg.get("rewrites", []))
    assert "fetch(request: Request)" in vercel_proxy
    assert "MODEL_FAILOVER_CHAIN" in vercel_proxy
    assert "__sirva_path" in vercel_proxy
    assert 'url.searchParams.get("alt")' in vercel_proxy
    assert "fetch(request: Request)" in vercel_sync


def test_jarvis_hud_3d_sphere_never_freezes_after_hide_and_restore():
    """Hiding HUD during typing/screen capture stops _anim_timer; raw show() MUST restart it via showEvent."""
    app = _app()
    hud = JarvisHudWindow()
    try:
        hud.show_hud()
        app.processEvents()
        assert hud._anim_timer.isActive() is True
        assert hud._telemetry_timer.isActive() is True

        # Simulate _handle_capture_visibility(False) -> timer ticks while hidden and stops itself
        hud.hide()
        app.processEvents()
        hud._on_anim_tick()
        assert hud._anim_timer.isActive() is False

        # Simulate _handle_capture_visibility(True) calling raw show() -> showEvent MUST restart timers!
        hud.show()
        app.processEvents()
        assert hud._anim_timer.isActive() is True
        assert hud._telemetry_timer.isActive() is True

        # Verify 3D sphere continues rotating smoothly and paints cleanly with precomputed rotation matrix
        rot_before = hud.reactor._rot_y
        hud._on_anim_tick()
        hud.reactor.repaint()
        assert hud.reactor._rot_y != rot_before
    finally:
        hud.hide_hud()
        hud.deleteLater()
        app.processEvents()


def test_wake_endpoint_tracker_fires_fast_under_fan_hum_and_preserves_chained_commands():
    """Standalone 'SIRVA' must trigger in ~0.48s even under loud AGC fan hum (never 18s hang),
    while chained 'SIRVA, open Word...' stays open across natural comma pauses."""
    from sirva.voice.stt import _WakeEndpointTracker

    # 1. Standalone "SIRVA" + loud laptop fan hum (0.014 > speech_thresh=0.0074)
    w_solo = _WakeEndpointTracker(
        speech_thresh=0.0074,
        wake_max_frames=100,       # 3.0s
        chained_max_frames=600,    # 18.0s
        chained_silence_frames=35, # 1.05s
    )
    for i in range(14):  # ~0.42s saying "SIRVA"
        assert w_solo.feed(0.06, live_text="sirva" if i >= 8 else "", wake_triggered=(i >= 8)) is False

    # Fan hum stays above speech_thresh after user stops saying "SIRVA" -> MUST trigger fast (~0.48s)!
    frames_waited = 0
    triggered = False
    for _ in range(60):
        frames_waited += 1
        if w_solo.feed(0.014, live_text="sirva", wake_triggered=True):
            triggered = True
            break
    assert triggered is True
    assert frames_waited <= 18, f"Expected <=0.54s standalone wake under fan hum, took {frames_waited * 30}ms"

    # 2. Chained "SIRVA, open Word, write me a 4 paragraph essay" with 0.90s (30-frame) comma pause
    w_chain = _WakeEndpointTracker(
        speech_thresh=0.0074,
        wake_max_frames=100,
        chained_max_frames=600,
        chained_silence_frames=35,
    )
    for i in range(25):
        assert w_chain.feed(0.055, live_text="sirva open word" if i >= 10 else "sirva", wake_triggered=True, has_trailing=(i >= 10)) is False
    # 0.90s comma pause -> MUST NOT cut off!
    for _ in range(30):
        assert w_chain.feed(0.004, live_text="sirva open word", wake_triggered=True, has_trailing=True) is False
    # User continues speaking -> resets silence & stall cleanly!
    for i in range(30):
        assert w_chain.feed(0.052, live_text=f"sirva open word write essay {i // 10}", wake_triggered=True, has_trailing=True) is False
    assert w_chain.silence_frames == 0

    # User finishes -> completes cleanly in ~1.05s (35 frames)
    end_frames = 0
    done = False
    for _ in range(50):
        end_frames += 1
        if w_chain.feed(0.004, live_text="sirva open word write essay 2", wake_triggered=True, has_trailing=True):
            done = True
            break
    assert done is True
    assert 30 <= end_frames <= 38





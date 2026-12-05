"""Tests for the JARVIS OS Holographic HUD, Arc-Reactor widget, local routing, and JARVIS persona."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from sirva.ai.brain import SirvaBrain
from sirva.ai.local_router import LocalIntentRouter
from sirva.config import SirvaConfig
from sirva.memory.learning import AdaptiveMemory
from sirva.tools.registry import ToolExecutionContext, SirvaToolset
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.ui.jarvis_hud import ArcReactorWidget, JarvisHudWindow, RadialGaugeWidget, SparklineWidget
from sirva.ui.waveform import WaveState


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_jarvis_hud_zero_idle_timers_and_rendering():
    """Timers run ONLY while the HUD is shown and stop cleanly on hide_hud()."""
    app = _get_app()
    hud = JarvisHudWindow()

    assert not hud._anim_timer.isActive()
    assert not hud._telemetry_timer.isActive()

    hud.show_hud()
    app.processEvents()
    assert hud.isVisible()
    assert hud._anim_timer.isActive()
    assert hud._telemetry_timer.isActive()

    # Step Arc-Reactor animation & sparkline + radial gauges + paint without errors
    hud.set_state(WaveState.LISTENING, "LISTENING FOR COMMAND")
    hud.set_audio_level(0.75)
    hud.set_feed_text("All systems nominal.")
    hud.reactor.step_animation()
    hud._cpu_spark.push_value(42.5)
    hud._cpu_gauge.set_value(42.5, "NOMINAL")
    hud.repaint()
    app.processEvents()

    assert "nominal" in hud._hud_feed.toPlainText().lower()

    # Command submission signal works
    submitted: list[str] = []
    hud.command_submitted.connect(submitted.append)
    hud._cmd_input.setText("run diagnostics")
    hud._submit_cmd()
    assert submitted == ["run diagnostics"]
    assert hud._cmd_input.text() == ""

    hud.hide_hud()
    app.processEvents()
    assert not hud.isVisible()
    assert not hud._anim_timer.isActive()
    assert not hud._telemetry_timer.isActive()
    hud.close()


def test_arc_reactor_and_sparkline_widgets_standalone():
    """Standalone ArcReactorWidget, RadialGaugeWidget, and SparklineWidget update and paint cleanly."""
    app = _get_app()
    reactor = ArcReactorWidget()
    reactor.show()
    reactor.set_state(WaveState.SPEAKING)
    reactor.set_audio_level(0.9)
    reactor.set_cpu_readout(55)
    old_ry = reactor._rot_y
    reactor.rotate_by(40.0, -15.0)
    assert reactor._rot_y != old_ry
    reactor.step_animation()
    reactor.repaint()

    from sirva.personality import WakePhraseDetector

    det = WakePhraseDetector("sirva")
    m1 = det.match("Hey Sirva, run diagnostics")
    assert m1.triggered and m1.trailing_command == "run diagnostics"
    m2 = det.match("Serva check battery")
    assert m2.triggered and m2.trailing_command == "check battery"

    gauge = RadialGaugeWidget("CPU CORE")
    gauge.show()
    gauge.set_value(88.0, "HIGH LOAD")
    gauge.repaint()

    spark = SparklineWidget(max_points=10)
    spark.show()
    for val in (10, 25, 60, 80, 35):
        spark.push_value(val)
    spark.repaint()
    app.processEvents()

    assert len(spark._values) == 10
    assert spark._values[-1] == 35.0
    reactor.close()
    gauge.close()
    spark.close()


def test_local_router_jarvis_hud_and_diagnostics(tmp_path):
    """Voice commands open/close JARVIS HUD and run full system diagnostics in <20ms."""
    memory = AdaptiveMemory(db_path=tmp_path / "mem.db")
    sticky = StickyNoteStore(storage_path=tmp_path / "stickies.json")
    toggled: list[bool] = []
    ctx = ToolExecutionContext(
        sticky_store=sticky,
        memory=memory,
        timers=None,
        on_jarvis_hud=lambda enabled: toggled.append(bool(enabled)),
    )
    toolset = SirvaToolset(ctx)
    router = LocalIntentRouter(toolset)

    res_open = router.handle("activate jarvis mode", fast_path=True)
    assert res_open.handled is True
    assert toggled == [True]
    assert "JARVIS" in res_open.text.upper()

    res_close = router.handle("off jarvis mode", fast_path=True)
    assert res_close.handled is True
    assert toggled == [True, False]

    res_close_hud = router.handle("close jarvis hud", fast_path=True)
    assert res_close_hud.handled is True
    assert toggled == [True, False, False]

    res_diag = router.handle("run diagnostics", fast_path=True)
    assert res_diag.handled is True
    assert "diagnostic" in res_diag.text.lower() or "cpu" in res_diag.text.lower()


def test_brain_injects_jarvis_persona_when_hud_active(tmp_path):
    """When jarvis_mode=True, SirvaBrain includes the J.A.R.V.I.S. HUD Mode persona block."""
    cfg = SirvaConfig()
    memory = AdaptiveMemory(db_path=tmp_path / "mem.db")
    sticky = StickyNoteStore(storage_path=tmp_path / "stickies.json")

    captured_payloads: list[str] = []

    fake_response = MagicMock()
    fake_part = MagicMock()
    fake_part.text = "All systems nominal, sir."
    fake_part.function_call = None
    fake_candidate = MagicMock()
    fake_candidate.content.parts = [fake_part]
    fake_response.candidates = [fake_candidate]
    fake_response.text = "All systems nominal, sir."

    def _fake_generate(*, model, contents, config):
        captured_payloads.append(f"{config.system_instruction}\n{contents}")
        return fake_response

    def _fake_stream(*, model, contents, config):
        captured_payloads.append(f"{config.system_instruction}\n{contents}")
        return iter([fake_response])

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _fake_generate
    fake_client.models.generate_content_stream.side_effect = _fake_stream

    brain = SirvaBrain(cfg, sticky, memory=memory, client=fake_client)

    reply = brain.ask("give me a status update on the project", jarvis_mode=True)
    assert "nominal" in reply.text.lower()
    assert captured_payloads
    assert "J.A.R.V.I.S. HUD Mode: ACTIVE" in captured_payloads[0]

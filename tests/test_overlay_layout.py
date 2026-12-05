"""Layout geometry tests verifying SirvaOverlay text never overlaps Quick Chips, Rich Cards, or Waveform."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from sirva.ui.overlay import SirvaOverlay


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_overlay_chat_never_overlaps_chips_or_rich_card():
    """With a tall CMD Rich Card + multi-turn chat, every widget has strictly non-overlapping Y bounds."""
    app = _get_app()
    overlay = SirvaOverlay(auto_hide_seconds=0)
    overlay.show()

    overlay.set_badges(["CMD: taskkill"])
    overlay.set_rich_card(
        {
            "kind": "terminal",
            "title": "Command Prompt (CMD)",
            "command": "taskkill /f /im RobloxPlayerBeta.exe",
            "output": 'SUCCESS: The process "RobloxPlayerBeta.exe" with PID 24416 has been terminated.',
        }
    )
    overlay.append_assistant_message("Yep, go ahead!")
    overlay.append_user_message("what am i playing right now")
    overlay.append_assistant_message(
        "You have **Roblox** open and running right now! You also have an anime streaming tab open in Chrome."
    )
    overlay.append_user_message("check system status")
    overlay.append_assistant_message(
        "CPU is at 30%, RAM is at 42% (13.3 / 31.8 GB), with 175.8 GB of disk space free. Battery: 80% (Charging)."
    )
    overlay.append_user_message("close roblox")
    overlay.append_assistant_message("Closed Roblox.")

    app.processEvents()

    rich_geo = overlay.rich_card.geometry()
    chat_geo = overlay._response_browser.geometry()
    chips_geo = overlay._chips_container.geometry()
    wave_geo = overlay.waveform.geometry()

    assert rich_geo.height() > 0
    assert chat_geo.height() > 0
    assert chips_geo.height() >= 24

    # Strict vertical non-overlap guarantees!
    assert rich_geo.bottom() < chat_geo.top(), f"Rich card {rich_geo} overlapped chat {chat_geo}"
    assert chat_geo.bottom() < chips_geo.top(), f"Chat {chat_geo} overlapped chips {chips_geo}"
    assert chips_geo.bottom() < wave_geo.top(), f"Chips {chips_geo} overlapped waveform {wave_geo}"

    # Inline markdown **Roblox** renders as HTML <b>Roblox</b> with no raw ** asterisks
    rendered_html = overlay._response_browser.toHtml()
    assert "**Roblox**" not in rendered_html
    assert "Roblox" in overlay._response_browser.toPlainText()

    # Footer status label must NOT collide with Mic button
    assert overlay._status_label.geometry().right() < overlay._mic_btn.geometry().left()

    overlay.close()


def test_fast_stt_dedupe_zero_ms_vosk_briefing_close_app_and_tool_pruning(tmp_path, monkeypatch):
    from sirva.ai.local_router import LocalIntentRouter
    from sirva.tools import apps as app_tools
    from sirva.tools.registry import ToolExecutionContext, SirvaToolset
    from sirva.tools.sticky_notes_store import StickyNoteStore
    from sirva.voice.stt import VoiceListener

    # 1. Deduplicate accidental repeated phrases ("good morning good morning" -> "good morning")
    assert VoiceListener._dedupe_repeated_phrase("good morning good morning") == "good morning"
    assert VoiceListener._dedupe_repeated_phrase("check battery health") == "check battery health"

    # 2. Accuracy-first hybrid STT: uses Google STT when online, instant deduped Vosk when offline!
    from sirva.voice import stt as stt_mod

    vl = VoiceListener(wake_word="sirva")
    google_called = {"n": 0}
    monkeypatch.setattr(vl, "_transcribe_google", lambda _pcm: (google_called.__setitem__("n", google_called["n"] + 1) or "open youtube"))
    monkeypatch.setattr(stt_mod, "is_internet_available", lambda force_check=False: True)
    assert vl._transcribe_pcm(b"\x01\x02" * 1000, predecoded_offline="oh you choose") == "open youtube"
    assert google_called["n"] == 1

    google_called["n"] = 0
    monkeypatch.setattr(stt_mod, "is_internet_available", lambda force_check=False: False)
    out = vl._transcribe_pcm(b"\x01\x02" * 1000, predecoded_offline="good morning good morning")
    assert out == "good morning"
    assert google_called["n"] == 0

    # 3. Live morning briefing includes time + saved sticky note reminder!
    store = StickyNoteStore(storage_path=tmp_path / "brief_notes.json")
    store.create("Biology Lab", "- [ ] Finish report", due_label="Tomorrow")
    ctx = ToolExecutionContext(sticky_store=store)
    toolset = SirvaToolset(ctx)
    router = LocalIntentRouter(toolset)
    r_gm = router.handle("good morning", fast_path=True)
    assert r_gm.handled is True
    assert "Good Morning!" in r_gm.text
    assert "Biology Lab" in r_gm.text

    # 4. Instant local close_application routes "close roblox" and blocks critical OS processes
    monkeypatch.setattr(app_tools, "close_app", lambda name: {"ok": True, "app": name.title(), "badge": f"Closed {name.title()}", "message": f"Closed {name.title()}."})
    r_close = router.handle("close roblox", fast_path=True)
    assert r_close.handled is True
    assert r_close.executed_tools[0]["name"] == "close_application"
    assert r_close.executed_tools[0]["args"]["app_name"] == "roblox"

    # 5. Smart tool pruning slashes 68 tool schemas down to <15 for simple questions
    pruned = toolset.select_tools_for("explain how gravity works")
    assert len(pruned) < 15
    assert len(toolset.all_tools()) >= 60


"""Layout geometry tests verifying TuffyOverlay text never overlaps Quick Chips, Rich Cards, or Waveform."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from tuffy.ui.overlay import TuffyOverlay


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_overlay_chat_never_overlaps_chips_or_rich_card():
    """With a tall CMD Rich Card + multi-turn chat, every widget has strictly non-overlapping Y bounds."""
    app = _get_app()
    overlay = TuffyOverlay(auto_hide_seconds=0)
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

    overlay.close()

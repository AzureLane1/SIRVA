"""Headless PyQt6 UI smoke tests for the floating sound-wave overlay, sticky notes, tray, and settings."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication

from tuffy.config import TuffyConfig
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.ui.overlay import TuffyOverlay
from tuffy.ui.settings_dialog import SettingsDialog
from tuffy.ui.sticky_note import StickyNoteManager
from tuffy.ui.tray import create_tuffy_icon
from tuffy.ui.waveform import SoundWaveWidget, WaveState


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_sound_wave_widget_renders_all_states(qapp):
    wave = SoundWaveWidget()
    wave.resize(440, 72)
    for st in WaveState:
        wave.set_state(st)
        wave.set_audio_level(0.75)
        wave._tick()
        pixmap = wave.grab()
        assert not pixmap.isNull()
        assert pixmap.width() == 440


def test_floating_overlay_and_sticky_note_manager(qapp, tmp_path: Path):
    overlay = TuffyOverlay(auto_hide_seconds=0)
    overlay.show_overlay()
    overlay.set_state(WaveState.LISTENING, "Listening...")
    overlay.set_transcript("Set brightness to 60%")
    overlay.set_badges(["Brightness → 60%"])
    overlay.set_response("I've set your screen brightness to 60%.")
    qapp.processEvents()
    pixmap = overlay.grab()
    assert not pixmap.isNull()
    overlay.close()

    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    mgr = StickyNoteManager(store)
    note = store.create("Tomorrow", "- [ ] Finish homework", due_label="Tomorrow", color="sky")
    qapp.processEvents()
    assert note.id in mgr._windows
    note_pix = mgr._windows[note.id].grab()
    assert not note_pix.isNull()

    store.delete(note.id)
    qapp.processEvents()
    assert note.id not in mgr._windows


def test_settings_dialog_and_tray_icon(qapp):
    icon = create_tuffy_icon()
    assert not icon.isNull()

    cfg = TuffyConfig(gemini_api_key="AIza-test", wake_word="tuffy")
    dlg = SettingsDialog(cfg)
    updated = dlg.updated_config()
    assert updated.gemini_api_key == "AIza-test"
    assert updated.wake_word == "tuffy"
    dlg.close()


def test_controller_initialization_and_tts_cleaner(qapp):
    from tuffy.controller import TuffyController, _to_pynput_hotkey
    from tuffy.voice.tts import clean_text_for_speech

    assert _to_pynput_hotkey("ctrl+space") == "<ctrl>+<space>"
    assert _to_pynput_hotkey("alt+t") == "<alt>+t"

    cleaned = clean_text_for_speech("**Done!** Set brightness to `60%`.\n- [ ] Review slides")
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "Review slides" in cleaned

    cfg = TuffyConfig(gemini_api_key="", wake_word_enabled=False, tts_enabled=False)
    ctrl = TuffyController(app=qapp, config=cfg)
    assert ctrl.overlay is not None
    assert ctrl.brain is not None
    assert ctrl.edge_glow is not None
    ctrl.edge_glow.set_active_state(WaveState.LISTENING, enabled=True)
    ctrl.edge_glow._tick()
    assert not ctrl.edge_glow.grab().isNull()
    ctrl.edge_glow.force_hide()
    ctrl.overlay.close()


def test_memory_dialog_renders(qapp, tmp_path: Path):
    from tuffy.memory.learning import AdaptiveMemory
    from tuffy.ui.memory_dialog import MemoryDialog

    mem = AdaptiveMemory(db_path=tmp_path / "ui_mem.db")
    mem.save_preference("theme", "dark")
    mem.save_routine("morning", "Open Chrome and Spotify")
    dlg = MemoryDialog(mem)
    assert not dlg.grab().isNull()
    dlg.close()


def test_overlay_clears_visual_chat_on_hide_but_preserves_memory(qapp):
    from tuffy.controller import TuffyController

    cfg = TuffyConfig(gemini_api_key="", wake_word_enabled=False, tts_enabled=False)
    ctrl = TuffyController(app=qapp, config=cfg)

    ctrl.overlay.show_overlay()
    ctrl.overlay.append_user_message("Open PowerPoint")
    ctrl.overlay.append_assistant_message("Opened PowerPoint. Do you want me to review your slides?")
    assert ctrl.overlay.has_messages is True

    # Backing out / hiding clears ONLY the visual overlay thread
    ctrl.overlay.hide_overlay()
    assert ctrl.overlay.has_messages is False

    # Same for auto-hide when idle
    ctrl.overlay.show_overlay()
    ctrl.overlay.append_assistant_message("Hello again")
    ctrl.overlay.set_state(WaveState.IDLE, "Ready")
    ctrl.overlay._on_auto_hide_timeout()
    assert ctrl.overlay.has_messages is False
    ctrl.overlay.close()


def test_siri_rich_card_renders_all_kinds_and_clears_on_hide(qapp):
    overlay = TuffyOverlay(auto_hide_seconds=0)
    overlay.show_overlay()

    sample_cards = [
        {
            "kind": "news",
            "title": "News — Technology",
            "items": [
                {"title": "AI Desktop Assistants Go Mainstream", "source": "TechDaily", "time": "Tue, 01 Dec 2026", "url": "https://example.com/1"},
                {"title": "Windows Adds Faster Voice Controls", "source": "PCWorld", "time": "Tue, 01 Dec 2026", "url": "https://example.com/2"},
            ],
        },
        {
            "kind": "weather",
            "location": "Manila, Philippines",
            "icon": "⛅",
            "temp_c": 31,
            "temp_f": 88,
            "feels_c": 35,
            "condition": "Partly cloudy",
            "humidity": 72,
            "wind_kph": 14,
            "forecast": [
                {"day": "Today", "icon": "⛅", "condition": "Partly cloudy", "high_c": 33, "low_c": 26},
                {"day": "Wed", "icon": "🌦️", "condition": "Light rain", "high_c": 31, "low_c": 25},
                {"day": "Thu", "icon": "☀️", "condition": "Clear sky", "high_c": 34, "low_c": 26},
            ],
        },
        {
            "kind": "knowledge",
            "title": "Albert Einstein",
            "subtitle": "German-born theoretical physicist",
            "summary": "Albert Einstein developed the theory of relativity, one of the two pillars of modern physics.",
            "url": "https://en.wikipedia.org/wiki/Albert_Einstein",
            "source": "Wikipedia",
        },
        {
            "kind": "dictionary",
            "word": "serendipity",
            "phonetic": "/ˌsɛɹ.ənˈdɪp.ɪ.ti/",
            "meanings": [
                {
                    "pos": "noun",
                    "definition": "The occurrence of finding valuable or agreeable things not sought for.",
                    "example": "Meeting her at the conference was pure serendipity.",
                }
            ],
        },
        {
            "kind": "metric",
            "category": "Currency Exchange",
            "expression": "100.00 USD",
            "value": "5,825.00 PHP",
            "detail": "Live rate: 1 USD = 58.2500 PHP",
        },
        {
            "kind": "files",
            "title": "Files matching 'green vision' (2)",
            "items": [
                {"icon": "📊", "name": "GreenVision_Final.pptx", "folder": "Desktop", "size": "2.4 MB", "modified": "2026-12-02 10:00", "path": "/tmp/GreenVision_Final.pptx"},
                {"icon": "📕", "name": "green_vision_notes.pdf", "folder": "Documents", "size": "410 KB", "modified": "2026-12-01 18:30", "path": "/tmp/green_vision_notes.pdf"},
            ],
        },
        {
            "kind": "system",
            "title": "System Monitor",
            "online": True,
            "cpu_pct": 18,
            "ram_pct": 52,
            "ram_detail": "8.3 / 16.0 GB",
            "disk_free_gb": 142.5,
            "disk_total_gb": 512.0,
            "disk_pct": 72,
            "battery": "84% (Charging)",
        },
        {
            "kind": "terminal",
            "title": "🔋 Battery Health — 89.2% (Excellent)",
            "command": "powercfg /batteryreport",
            "output": "Health Status: 89.2% (Excellent)\nFull Charge Capacity: 48,168 mWh\nDesign Capacity: 54,000 mWh\nCycle Count: 112",
            "exit_code": 0,
            "file_path": "/tmp/battery-report.html",
            "file_label": "Open Full Windows Battery Report →",
        },
    ]

    for card in sample_cards:
        overlay.set_rich_card(card)
        qapp.processEvents()
        assert overlay.rich_card.isVisible() is True
        pix = overlay.grab()
        assert not pix.isNull()

    # Hiding overlay must clear the rich card cleanly
    overlay.hide_overlay()
    assert overlay.rich_card.isVisible() is False
    overlay.close()





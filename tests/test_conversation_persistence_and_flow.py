"""Tests for persistent conversation across close/restart AND natural conversational flow."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


def _make_fake_gemini_client(reply_text: str):
    class _FakeModels:
        def __init__(self) -> None:
            self.seen_contents: list = []

        def generate_content(self, *, model, contents, config):
            self.seen_contents.append(list(contents))
            return SimpleNamespace(
                text=reply_text,
                function_calls=[],
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))],
            )

    models = _FakeModels()
    return SimpleNamespace(models=models), models


def test_active_conversation_store_persists_and_clears(tmp_path: Path):
    from sirva.memory.conversation_store import ActiveConversationStore

    store_path = tmp_path / "active_conversation.json"
    store = ActiveConversationStore(store_path, max_messages=6)
    assert store.exists() is False
    assert store.ui_pairs() == []

    store.append_turn("Hey SIRVA, I'm building a microgreens project", "That sounds awesome! What sensors are you using?")
    assert store.exists() is True
    assert store.ui_pairs() == [
        ("user", "Hey SIRVA, I'm building a microgreens project"),
        ("sirva", "That sounds awesome! What sensors are you using?"),
    ]

    # Reload from a brand-new store instance (simulating full app close & reopen)
    reloaded = ActiveConversationStore(store_path, max_messages=6)
    assert reloaded.ui_pairs() == store.ui_pairs()

    # Clear writes explicit empty session file (exists() stays True so old DB rows aren't resurrected)
    reloaded.clear()
    assert reloaded.exists() is True
    assert reloaded.ui_pairs() == []


def test_brain_restores_conversation_across_restarts_and_respects_new(tmp_path: Path):
    from sirva.ai.brain import SirvaBrain
    from sirva.config import SirvaConfig
    from sirva.memory.learning import AdaptiveMemory
    from sirva.tools.sticky_notes_store import StickyNoteStore

    cfg = SirvaConfig()
    mem = AdaptiveMemory(db_path=tmp_path / "memory.db")
    stickies = StickyNoteStore(storage_path=tmp_path / "stickies.json")

    # Session 1: User has a real conversation with SIRVA
    client1, _models1 = _make_fake_gemini_client("Microgreens with computer vision sounds super interesting — what crop are you testing first?")
    brain1 = SirvaBrain(cfg, stickies, memory=mem, client=client1)
    r1 = brain1.ask("I'm working on an AI microgreens thesis")
    assert "Microgreens" in r1.text
    assert r1.expects_reply is True

    # Simulate FULL APP CLOSE & REOPEN (new SirvaBrain instance reading same data dir)
    client2, models2 = _make_fake_gemini_client("Radish sprouts grow super fast — great choice for your dataset!")
    brain2 = SirvaBrain(cfg, stickies, memory=mem, client=client2)

    # UI messages AND Gemini LLM history are both restored automatically!
    ui_before = brain2.get_ui_conversation()
    assert len(ui_before) == 2
    assert ui_before[0] == ("user", "I'm working on an AI microgreens thesis")
    assert "Microgreens" in ui_before[1][1]

    # Next turn sends prior history directly to Gemini so continuity is seamless
    r2 = brain2.ask("Probably radish sprouts")
    assert "Radish" in r2.text
    assert len(models2.seen_contents) == 1
    sent_contents = models2.seen_contents[0]
    assert len(sent_contents) == 3  # prior user + prior model + new user
    assert len(brain2.get_ui_conversation()) == 4

    # Now user explicitly clicks NEW -> clears active conversation
    brain2.clear_history()
    assert brain2.get_ui_conversation() == []

    # Simulate another restart AFTER clicking NEW -> MUST stay fresh (not resurrect old memory.db rows!)
    client3, _models3 = _make_fake_gemini_client("Hey! Fresh start.")
    brain3 = SirvaBrain(cfg, stickies, memory=mem, client=client3)
    assert brain3.get_ui_conversation() == []


def test_casual_conversation_routes_to_gemini_online_and_works_offline(tmp_path: Path):
    from sirva.ai.local_router import LocalIntentRouter
    from sirva.tools.registry import SirvaToolset, ToolExecutionContext
    from sirva.tools.sticky_notes_store import StickyNoteStore

    ctx = ToolExecutionContext(sticky_store=StickyNoteStore(storage_path=tmp_path / "notes.json"))
    router = LocalIntentRouter(SirvaToolset(ctx))

    # Online fast_path=True: casual chat must NOT be hijacked by flat canned strings!
    for phrase in ("hey", "hi", "how are you", "what's up", "thank you", "good night"):
        res_online = router.handle(phrase, fast_path=True)
        assert res_online.handled is False, f"Expected '{phrase}' to route to Gemini when online"

    # Offline fast_path=False: still gives warm conversational replies locally!
    for phrase in ("hey", "how are you", "thank you", "good night"):
        res_offline = router.handle(phrase, fast_path=False)
        assert res_offline.handled is True
        assert res_offline.text

    # Creator attribution stays instant & accurate both online and offline
    r_creator = router.handle("who created you", fast_path=True)
    assert r_creator.handled is True
    assert "Vivencio Michael Araneta" in r_creator.text


def test_jarvis_hud_preserves_conversation_across_close_hide_and_restore(tmp_path: Path):
    from PyQt6.QtCore import QEvent
    from PyQt6.QtGui import QCloseEvent
    from PyQt6.QtWidgets import QApplication
    from sirva.ui.jarvis_hud import JarvisHudWindow

    app = QApplication.instance() or QApplication([])
    hud = JarvisHudWindow()
    try:
        hud.load_messages(
            [
                ("user", "Hey SIRVA, how's it going?"),
                ("sirva", "Doing great! What are we diving into today?"),
            ]
        )
        assert hud.has_messages is True
        assert len(hud._messages) == 2

        # Hide HUD (clicking ✕ or pressing Esc) must NOT erase messages!
        hud.show_hud()
        hud.hide_hud()
        assert hud.has_messages is True
        assert len(hud._messages) == 2

        # OS / Alt+F4 closeEvent must hide rather than wipe the chat!
        ev = QCloseEvent()
        hud.closeEvent(ev)
        assert ev.isAccepted() is False
        assert hud.has_messages is True
        assert len(hud._messages) == 2

        # Reopening HUD still displays the exact conversation!
        hud.show_hud()
        assert "how's it going" in hud._hud_feed.toPlainText()

        # Only explicit NEW (reset_conversation) clears messages!
        hud.reset_conversation()
        assert hud.has_messages is False
    finally:
        hud.hide_hud()
        hud.deleteLater()
        app.processEvents()


def test_conversational_follow_up_and_natural_closings():
    from sirva.controller import MAX_FOLLOW_UP_TURNS, SirvaController
    from sirva.personality import expects_follow_up, is_conversation_end

    assert MAX_FOLLOW_UP_TURNS >= 10
    assert expects_follow_up("How's your thesis going? Sounds like a fun build!") is True
    assert expects_follow_up("I'd love to hear more — tell me more about your setup.") is True
    assert expects_follow_up("Done — volume is set to 40%.") is False

    for bye in ("bye", "goodbye", "thanks sirva", "okay thanks", "stop listening", "that's all for now"):
        assert is_conversation_end(bye) is True
    assert is_conversation_end("no, actually I want to open YouTube") is False

    assert SirvaController._is_new_chat_request("start a new conversation") is True
    assert SirvaController._is_new_chat_request("new chat") is True
    assert SirvaController._is_new_chat_request("how are you") is False

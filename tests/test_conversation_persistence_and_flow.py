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


def test_active_conversation_store_archives_to_memory_and_resets_cleanly(tmp_path: Path):
    from sirva.memory.conversation_store import ActiveConversationStore

    store_path = tmp_path / "active_conversation.json"
    store = ActiveConversationStore(store_path, max_messages=6)
    assert store.exists() is False
    assert store.ui_pairs() == []
    assert store.list_archived_conversations() == []

    store.append_turn("Hey SIRVA, I'm building a microgreens project", "That sounds awesome! What sensors are you using?")
    assert store.exists() is True
    assert len(store.ui_pairs()) == 2

    # Closing SIRVA archives the conversation into memory and resets active session to a fresh chat!
    archived = store.archive_current_and_reset()
    assert archived is not None
    assert "microgreens" in archived["title"].lower()
    assert store.ui_pairs() == []

    # Reload from a brand-new store instance -> active chat is fresh, archived memory is preserved!
    reloaded = ActiveConversationStore(store_path, max_messages=6)
    assert reloaded.ui_pairs() == []
    saved_sessions = reloaded.list_archived_conversations()
    assert len(saved_sessions) == 1
    assert "microgreens" in saved_sessions[0]["summary"].lower()

    mem_ctx = reloaded.build_memory_context("How is my microgreens project doing?")
    assert "[Saved Past Conversations in Memory" in mem_ctx
    assert "microgreens" in mem_ctx.lower()


def test_brain_archives_previous_chat_to_memory_on_close_and_recalls_in_fresh_chat(tmp_path: Path):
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
    assert len(brain1.get_ui_conversation()) == 2

    # Simulate FULL APP CLOSE & REOPEN (new SirvaBrain instance reading same data dir)
    client2, models2 = _make_fake_gemini_client("Yes! You told me you're building an AI microgreens thesis with computer vision.")
    brain2 = SirvaBrain(cfg, stickies, memory=mem, client=client2)

    # Fresh clean conversation on screen, while Session 1 is safely archived into memory!
    assert brain2.get_ui_conversation() == []
    archived = brain2.list_archived_conversations()
    assert len(archived) == 1
    assert "microgreens" in archived[0]["summary"].lower()

    # In the brand-new conversation, asking about the previous chat automatically injects archived memory!
    r2 = brain2.ask("Do you remember my microgreens thesis?")
    assert "microgreens" in r2.text.lower()
    assert len(models2.seen_contents) == 1
    sent_contents = models2.seen_contents[0]
    assert len(sent_contents) == 1  # fresh active conversation turn
    sent_prompt = " ".join(getattr(p, "text", "") for p in sent_contents[0].parts)
    assert "[Saved Past Conversations in Memory" in sent_prompt
    assert "AI microgreens thesis" in sent_prompt

    # Closing/archiving Session 2 saves BOTH sessions into memory and starts fresh again!
    brain2.archive_and_start_new_conversation()
    assert brain2.get_ui_conversation() == []
    assert len(brain2.list_archived_conversations()) == 2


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


def test_jarvis_hud_close_and_memory_dialog_saved_chats(tmp_path: Path):
    from PyQt6.QtGui import QCloseEvent
    from PyQt6.QtWidgets import QApplication
    from sirva.ai.brain import SirvaBrain
    from sirva.config import SirvaConfig
    from sirva.memory.learning import AdaptiveMemory
    from sirva.tools.sticky_notes_store import StickyNoteStore
    from sirva.ui.jarvis_hud import JarvisHudWindow
    from sirva.ui.memory_dialog import MemoryDialog

    app = QApplication.instance() or QApplication([])
    mem = AdaptiveMemory(db_path=tmp_path / "mem.db")
    stickies = StickyNoteStore(storage_path=tmp_path / "stickies.json")
    client, _ = _make_fake_gemini_client("Sure! Let's plan your robotics project.")
    brain = SirvaBrain(SirvaConfig(), stickies, memory=mem, client=client)
    brain.ask("Help me plan my robotics project")

    hud = JarvisHudWindow()
    closed_fired = {"n": 0}
    hud.closed.connect(lambda: (closed_fired.__setitem__("n", closed_fired["n"] + 1), brain.archive_and_start_new_conversation(), hud.reset_conversation()))
    try:
        hud.load_messages(brain.get_ui_conversation())
        assert hud.has_messages is True

        # Closing HUD (✕ / Esc / Alt+F4) fires closed -> archives chat to memory & resets to a fresh chat!
        ev = QCloseEvent()
        hud.closeEvent(ev)
        assert ev.isAccepted() is False
        assert closed_fired["n"] == 1
        assert hud.has_messages is False
        assert brain.get_ui_conversation() == []
        assert len(brain.list_archived_conversations()) == 1

        # Saved Chats tab in MemoryDialog shows the archived conversation + full transcript
        dlg = MemoryDialog(mem, brain=brain)
        try:
            assert dlg._saved_chats_list.count() == 1
            assert "robotics project" in dlg._saved_chat_preview.toPlainText().lower()
        finally:
            dlg.deleteLater()
            app.processEvents()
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

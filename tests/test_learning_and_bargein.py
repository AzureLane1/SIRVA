"""Tests for AdaptiveMemory (SQLite + TF-IDF + habit ML), multi-step tool chaining, timers, and barge-in cancellation."""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

from google.genai import types

from sirva.ai.brain import SirvaBrain
from sirva.config import SirvaConfig
from sirva.memory.learning import AdaptiveMemory
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.tools.timers import TimerManager


def test_adaptive_memory_learns_habits_routines_preferences_and_tfidf(tmp_path: Path):
    db = tmp_path / "memory.db"
    mem = AdaptiveMemory(db_path=db)

    # Save explicit preference and custom multi-step routine
    pref_res = mem.save_preference("design_style", "minimal dark slides with bold metrics", category="design")
    assert pref_res["ok"] is True

    rout_res = mem.save_routine("study mode", "Set brightness to 40%, open Spotify, and open VS Code")
    assert rout_res["ok"] is True

    # Record interactions with tool outcomes so online ML learners update
    mem.record_interaction(
        "Dim brightness to 40% and open Spotify for study mode",
        "Done! Brightness is at 40% and Spotify is open.",
        active_window="Visual Studio Code",
        tools_used=[
            {"name": "set_screen_brightness", "args": {"level": "40%"}, "result": {"ok": True, "brightness": 40}},
            {"name": "open_application", "args": {"app_name": "Spotify"}, "result": {"ok": True, "app": "Spotify"}},
        ],
        badges=["Brightness → 40%", "Opened Spotify"],
        success=True,
    )
    mem.record_interaction(
        "Turn brightness to 60%",
        "Set brightness to 60%.",
        tools_used=[
            {"name": "set_screen_brightness", "args": {"level": "60%"}, "result": {"ok": True, "brightness": 60}},
        ],
        badges=["Brightness → 60%"],
        success=True,
    )

    # Re-open from disk to prove full persistence across restarts
    reloaded = AdaptiveMemory(db_path=db)
    habits = reloaded.get_learned_habits_summary()
    assert habits["total_interactions"] == 2
    assert len(habits["brightness_by_time"]) == 1
    learned_b = next(iter(habits["brightness_by_time"].values()))
    assert 44 <= learned_b <= 50  # EMA of 40 then 60 (alpha=0.35 -> 47)
    assert any("Spotify" in a for a in habits["frequent_apps"])

    # TF-IDF similarity search finds the Spotify / study mode episode
    similar = reloaded.retrieve_similar_episodes("Spotify study mode brightness", top_k=2)
    assert len(similar) >= 1
    assert "Spotify" in similar[0][1].user_text

    # Adaptive context block includes routines, preferences, habits, and similar episodes
    ctx_block = reloaded.build_adaptive_context("activate study mode")
    assert "[Sirva Adaptive Memory]" in ctx_block
    assert "study mode" in ctx_block
    assert "minimal dark slides" in ctx_block


def test_brain_complex_multi_step_chain_and_persistent_learning(tmp_path: Path):
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    mem = AdaptiveMemory(db_path=tmp_path / "memory.db")
    timers = TimerManager()
    cfg = SirvaConfig(gemini_api_key="AQ.test-key")

    step = {"n": 0}

    class FakeMultiStepModels:
        def generate_content(self, model, contents, config):
            for c in contents:
                assert c.role in ("user", "model")
            step["n"] += 1
            if step["n"] == 1:
                return SimpleNamespace(
                    function_calls=[
                        SimpleNamespace(
                            name="learn_routine",
                            args={"trigger_phrase": "exam prep", "steps_description": "Place sticky note and start 25m timer"},
                        ),
                        SimpleNamespace(
                            name="create_sticky_note",
                            args={"title": "Exam Prep", "content": "- [ ] Review chapters 4-6", "due_label": "Tomorrow", "color": "mint"},
                        ),
                        SimpleNamespace(
                            name="set_timer",
                            args={"minutes": 25, "label": "Exam Prep"},
                        ),
                    ],
                    candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
                    text="",
                )
            return SimpleNamespace(
                function_calls=[],
                candidates=[],
                text="All set! I learned your exam prep routine, placed your sticky note, and started a 25-minute timer.",
            )

    brain = SirvaBrain(cfg, store, memory=mem, timers=timers, client=SimpleNamespace(models=FakeMultiStepModels()))
    reply = brain.ask("Learn my exam prep routine, place an exam prep sticky note for tomorrow, and set a 25 minute timer")
    timers.cancel_all()

    assert reply.cancelled is False
    assert reply.error is None
    assert len(store.list_notes()) == 1
    assert len(mem.list_routines()) == 1
    assert mem.get_learned_habits_summary()["total_interactions"] == 1


def test_brain_barge_in_cancellation_while_thinking(tmp_path: Path):
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    cfg = SirvaConfig(gemini_api_key="AQ.test-key")
    cancel_ev = threading.Event()

    class SlowModels:
        def generate_content(self, model, contents, config):
            # Simulate user calling out "Sirva!" / "Taffy!" while Gemini is thinking
            cancel_ev.set()
            return SimpleNamespace(
                function_calls=[],
                candidates=[],
                text="This stale response should be discarded.",
            )

    brain = SirvaBrain(cfg, store, client=SimpleNamespace(models=SlowModels()))
    reply = brain.ask("Long complex query", cancel_event=cancel_ev)
    assert reply.cancelled is True
    assert reply.text == ""


def test_timer_manager_fires_callback():
    fired: list[str] = []
    ev = threading.Event()

    def _on_done(label: str) -> None:
        fired.append(label)
        ev.set()

    tm = TimerManager(on_timer_finished=_on_done)
    res = tm.create_timer(seconds=1, label="Quick Check")
    assert res["ok"] is True
    assert ev.wait(timeout=3.0) is True
    assert fired == ["Quick Check"]


def test_brain_preserves_tool_findings_for_follow_up_answer(tmp_path: Path):
    """When Turn 1 finds a file and asks 'Do you want me to open it?', Turn 2 keeps exact file path in history."""
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    sample = tmp_path / "BiologyDeck.pptx"
    sample.write_text("slides", encoding="utf-8")
    cfg = SirvaConfig(gemini_api_key="AQ.test-key")

    seen_turn2_history: list[str] = []
    call_idx = {"n": 0}

    class FakeTwoTurnModels:
        def generate_content(self, model, contents, config):
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                fc = SimpleNamespace(
                    name="search_laptop_files",
                    args={"query": "BiologyDeck", "folder": str(tmp_path)},
                )
                return SimpleNamespace(
                    function_calls=[fc],
                    candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
                    text="",
                )
            if call_idx["n"] == 2:
                return SimpleNamespace(
                    function_calls=[],
                    candidates=[],
                    text="I found BiologyDeck.pptx. Do you want me to open it?",
                )
            # Turn 2: capture all prior model history text sent to Gemini
            for c in contents:
                if c.role == "model":
                    for p in c.parts or []:
                        if getattr(p, "text", None):
                            seen_turn2_history.append(p.text)
            return SimpleNamespace(
                function_calls=[],
                candidates=[],
                text="Opening BiologyDeck.pptx now!",
            )

    brain = SirvaBrain(cfg, store, client=SimpleNamespace(models=FakeTwoTurnModels()))
    r1 = brain.ask("Find my BiologyDeck presentation")
    assert r1.expects_reply is True
    assert "Do you want me to open it?" in r1.text

    r2 = brain.ask("Yes, open it")
    assert "Opening BiologyDeck.pptx" in r2.text
    assert any(str(sample) in h for h in seen_turn2_history)


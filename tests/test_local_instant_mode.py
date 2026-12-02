"""Tests for zero-API-key Local Instant Mode and Hosted Tuffy Cloud Backend URL routing."""

from pathlib import Path
from types import SimpleNamespace

from tuffy.ai.brain import TuffyBrain
from tuffy.config import TuffyConfig
from tuffy.memory.learning import AdaptiveMemory
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.tools.timers import TimerManager


def test_zero_api_key_local_instant_mode_works_out_of_the_box(tmp_path: Path):
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    mem = AdaptiveMemory(db_path=tmp_path / "memory.db")
    timers = TimerManager()
    cfg = TuffyConfig(gemini_api_key="", backend_url="")
    assert cfg.has_ai_access is False

    brain = TuffyBrain(cfg, store, memory=mem, timers=timers)

    # Creator identity works immediately without any API key
    r_creator = brain.ask("Who created you?")
    assert "Vivencio Michael Araneta" in r_creator.text

    # Sticky notes work immediately without any API key
    r_note = brain.ask("Place a sticky note for tomorrow: finish physics lab and buy notebook")
    assert len(store.list_notes()) == 1
    assert store.list_notes()[0].due_label == "Tomorrow"
    assert "finish physics lab" in store.list_notes()[0].content.lower()
    assert r_note.error is None

    # Timers work immediately without any API key
    r_timer = brain.ask("Set a 1 minute timer for tea")
    assert "1 min" in r_timer.text
    timers.cancel_all()

    # Time & Date work immediately without any API key
    r_time = brain.ask("What time is it?")
    assert "It's" in r_time.text

    # Adaptive learning still records interactions in Instant Mode
    r_pref = brain.ask("Remember that favorite color is blue")
    assert "blue" in r_pref.text.lower()
    assert mem.get_learned_habits_summary()["total_interactions"] >= 4

    # Deep AI query politely explains Instant Mode without crashing
    r_deep = brain.ask("Write a 5-page philosophical essay about quantum consciousness")
    assert "Instant Mode" in r_deep.text


def test_hosted_cloud_backend_url_configures_genai_client(tmp_path: Path, monkeypatch):
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr("tuffy.ai.brain.genai.Client", fake_client)

    cfg = TuffyConfig(gemini_api_key="", backend_url="https://tuffy-cloud-backend.example.workers.dev/")
    assert cfg.has_cloud_backend is True
    assert cfg.has_ai_access is True

    brain = TuffyBrain(cfg, store)
    client = brain._get_client()
    assert client is not None
    assert captured["vertexai"] is False
    assert captured["http_options"].base_url == "https://tuffy-cloud-backend.example.workers.dev"

    # Default fresh config is ready out-of-the-box with the hosted Tuffy Cloud backend
    default_cfg = TuffyConfig()
    assert default_cfg.has_cloud_backend is True
    assert default_cfg.has_ai_access is True
    assert "tuffy-cloud-backend.michaelaraneta457.workers.dev" in default_cfg.backend_url


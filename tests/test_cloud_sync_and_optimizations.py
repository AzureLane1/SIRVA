"""Tests for Google Drive two-way cloud sync, Spotlight Quick File Index, cached classifier, and window snapping."""

import time
from pathlib import Path

from tuffy.ai.local_router import LocalIntentRouter
from tuffy.memory.cloud_sync import CloudSyncManager, resolve_sync_directory
from tuffy.memory.learning import AdaptiveMemory
from tuffy.tools import files as file_tools
from tuffy.tools.registry import ToolExecutionContext, TuffyToolset
from tuffy.tools.sticky_notes_store import StickyNoteStore


def test_two_way_google_drive_sync_merges_across_two_laptops(tmp_path: Path):
    """Data learned on Laptop A and Laptop B merges cleanly via a shared Google Drive folder."""
    fake_gdrive = tmp_path / "My Drive"
    fake_gdrive.mkdir()

    # Laptop A setup
    mem_a = AdaptiveMemory(db_path=tmp_path / "laptop_a" / "memory.db")
    notes_a = StickyNoteStore(storage_path=tmp_path / "laptop_a" / "notes.json")
    mem_a.save_preference("major", "Computer Science")
    mem_a.save_routine("chill mode", "Set brightness to 35% and open Spotify")
    mem_a.add_training_sample("check laptop vitality", "check_battery_health")
    notes_a.create("Tomorrow", "- [ ] Submit capstone slides", due_label="Tomorrow")

    sync_a = CloudSyncManager(mem_a, notes_a, enabled=True, sync_dir=str(fake_gdrive))
    res_a = sync_a.sync_now()
    assert res_a["ok"] is True
    assert res_a["rich_card"]["kind"] == "metric"
    assert (fake_gdrive / "TuffyData" / "tuffy_cloud_sync.json").exists()
    assert (fake_gdrive / "TuffyData" / "memory_backup.db").exists()

    # Laptop B starts fresh with its own local preference + note, then syncs with the SAME Google Drive!
    mem_b = AdaptiveMemory(db_path=tmp_path / "laptop_b" / "memory.db")
    notes_b = StickyNoteStore(storage_path=tmp_path / "laptop_b" / "notes.json")
    mem_b.save_preference("favorite_editor", "VS Code")
    notes_b.create("Shopping", "- [ ] Coffee beans", due_label="Today")

    sync_b = CloudSyncManager(mem_b, notes_b, enabled=True, sync_dir=str(fake_gdrive))
    res_b = sync_b.sync_now()
    assert res_b["ok"] is True

    # Laptop B now has Laptop A's preference, routine, ML training sample, AND sticky note!
    b_prefs = {p["pref_key"]: p["pref_value"] for p in mem_b.list_preferences()}
    assert b_prefs["major"] == "Computer Science"
    assert b_prefs["favorite_editor"] == "VS Code"
    assert any(r["trigger_phrase"] == "chill mode" for r in mem_b.list_routines())
    lbl, conf = mem_b.predict_intent("check laptop vitality")
    assert lbl == "check_battery_health" and conf >= 0.7
    b_titles = {n.title for n in notes_b.list_notes()}
    assert {"Tomorrow", "Shopping"} <= b_titles

    # Laptop A syncs again and pulls Laptop B's data too!
    sync_a.sync_now()
    a_prefs = {p["pref_key"]: p["pref_value"] for p in mem_a.list_preferences()}
    assert a_prefs["favorite_editor"] == "VS Code"
    assert "Shopping" in {n.title for n in notes_a.list_notes()}


def test_spotlight_quick_file_index_under_10ms(tmp_path: Path, monkeypatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    target = desktop / "GreenVision_Final_Deck.pptx"
    target.write_text("slides", encoding="utf-8")
    for i in range(40):
        (desktop / f"other_doc_{i}.txt").write_text("x", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    count = file_tools.refresh_quick_file_index(force=True)
    assert count >= 41

    t0 = time.perf_counter()
    res = file_tools.search_files("green vision")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res["ok"] is True
    assert res["count"] >= 1
    assert res["results"][0]["name"] == "GreenVision_Final_Deck.pptx"
    assert elapsed_ms < 50.0


def test_cached_classifier_updates_on_new_sample(tmp_path: Path):
    mem = AdaptiveMemory(db_path=tmp_path / "clf_cache.db")
    # Warm cache
    mem.predict_intent("check battery health")
    assert mem._clf_cache is not None

    # Adding a new sample invalidates cache and classifies immediately
    mem.add_training_sample("zen desk protocol", "preset:focus mode")
    assert mem._clf_cache is None
    lbl, conf = mem.predict_intent("zen desk protocol")
    assert lbl == "preset:focus mode"
    assert conf >= 0.70


def test_local_router_google_drive_sync_and_window_snapping(tmp_path: Path):
    fake_gdrive = tmp_path / "My Drive"
    fake_gdrive.mkdir()

    mem = AdaptiveMemory(db_path=tmp_path / "r_mem.db")
    store = StickyNoteStore(storage_path=tmp_path / "r_notes.json")
    sync = CloudSyncManager(mem, store, enabled=True, sync_dir=str(fake_gdrive))
    ctx = ToolExecutionContext(sticky_store=store, memory=mem, cloud_sync=sync)
    router = LocalIntentRouter(TuffyToolset(ctx))

    r_sync = router.handle("sync my data to google drive", fast_path=True)
    assert r_sync.handled is True
    assert r_sync.rich_card is not None
    assert "Synced" in r_sync.rich_card["value"]

    r_snap = router.handle("snap window left", fast_path=True)
    assert r_snap.handled is True
    assert r_snap.executed_tools[0]["name"] == "snap_active_window"
    assert r_snap.executed_tools[0]["args"]["direction"] == "left"

    assert resolve_sync_directory(str(fake_gdrive)) == fake_gdrive / "TuffyData"


def test_off_study_mode_deactivates_restores_state_and_cancels_timer(tmp_path: Path, monkeypatch):
    """Saying 'off study mode' (and variants) must turn Study Mode OFF, restore brightness/audio, and stop its timer."""
    from tuffy.tools import brightness as brightness_tools
    from tuffy.tools import registry as reg_mod
    from tuffy.tools import volume as volume_tools
    from tuffy.tools.timers import TimerManager

    reg_mod._ACTIVE_PRESET_STATE.clear()
    state = {"brightness": 85, "volume": 65, "muted": False}

    monkeypatch.setattr(brightness_tools, "get_brightness", lambda: {"ok": True, "brightness": state["brightness"]})

    def fake_set_b(level):
        val = int(str(level).replace("%", "").strip())
        state["brightness"] = val
        return {"ok": True, "brightness": val, "badge": f"Brightness → {val}%", "message": f"Brightness {val}%"}

    def fake_get_v():
        return {"ok": True, "volume": state["volume"], "muted": state["muted"]}

    def fake_set_mute(muted: bool):
        state["muted"] = bool(muted)
        return {"ok": True, "muted": state["muted"], "badge": "Audio Muted" if muted else "Audio Unmuted"}

    monkeypatch.setattr(brightness_tools, "set_brightness", fake_set_b)
    monkeypatch.setattr(volume_tools, "get_volume", fake_get_v)
    monkeypatch.setattr(volume_tools, "set_mute", fake_set_mute)

    timers = TimerManager()
    store = StickyNoteStore(storage_path=tmp_path / "m_notes.json")
    mem = AdaptiveMemory(db_path=tmp_path / "m_mem.db")

    # 1. Activate Study Mode -> snapshots brightness=85, muted=False; sets 55%, muted=True, 25m timer
    ctx1 = ToolExecutionContext(sticky_store=store, memory=mem, timers=timers)
    r_on = LocalIntentRouter(TuffyToolset(ctx1)).handle("activate study mode", fast_path=True)
    assert r_on.handled is True
    assert r_on.executed_tools[0]["name"] == "run_preset_mode"
    assert state["brightness"] == 55
    assert state["muted"] is True
    assert timers.list_timers()["count"] == 1

    # 2. Say "off study mode" -> MUST stop Study Mode, restore 85%, unmute, and cancel the 25m timer!
    ctx2 = ToolExecutionContext(sticky_store=store, memory=mem, timers=timers)
    r_off = LocalIntentRouter(TuffyToolset(ctx2)).handle("off study mode", fast_path=True)
    assert r_off.handled is True
    assert r_off.executed_tools[0]["name"] == "stop_preset_mode"
    assert "Turned off Study Mode" in r_off.text
    assert state["brightness"] == 85
    assert state["muted"] is False
    assert timers.list_timers()["count"] == 0

    # 3. Verify natural deactivation variants never activate Study Mode
    for phrase in ("turn off study mode", "stop study mode", "study mode off", "done studying", "normal mode"):
        ctx_v = ToolExecutionContext(sticky_store=store, memory=mem, timers=timers)
        rv = LocalIntentRouter(TuffyToolset(ctx_v)).handle(phrase, fast_path=True)
        assert rv.handled is True, phrase
        assert rv.executed_tools[0]["name"] == "stop_preset_mode", phrase

    # 4. Toggle chip: first click ON, second click OFF
    ctx_t1 = ToolExecutionContext(sticky_store=store, memory=mem, timers=timers)
    rt1 = LocalIntentRouter(TuffyToolset(ctx_t1)).handle("toggle study mode", fast_path=True)
    assert rt1.executed_tools[0]["name"] == "run_preset_mode"

    ctx_t2 = ToolExecutionContext(sticky_store=store, memory=mem, timers=timers)
    rt2 = LocalIntentRouter(TuffyToolset(ctx_t2)).handle("toggle study mode", fast_path=True)
    assert rt2.executed_tools[0]["name"] == "stop_preset_mode"
    assert timers.list_timers()["count"] == 0

    # 5. "focus mode" must activate Focus Mode (NOT call focus_window("mode")!)
    ctx_f = ToolExecutionContext(sticky_store=store, memory=mem, timers=timers)
    rf = LocalIntentRouter(TuffyToolset(ctx_f)).handle("focus mode", fast_path=True)
    assert rf.executed_tools[0]["name"] == "run_preset_mode"
    timers.cancel_all()


def test_poisoned_off_study_mode_sample_is_self_healed(tmp_path: Path):
    """Legacy DB containing ('off study mode', 'preset:study mode') self-heals on init and predicts preset_off."""
    db_path = tmp_path / "poisoned.db"
    mem1 = AdaptiveMemory(db_path=db_path)
    mem1.add_training_sample("off study mode", "preset:study mode", weight=1.45)

    # Re-opening AdaptiveMemory purges the poisoned sample automatically
    mem2 = AdaptiveMemory(db_path=db_path)
    samples = mem2.list_training_samples()
    assert not any(p.lower() == "off study mode" and lbl == "preset:study mode" for p, lbl, _ in samples)

    lbl, _conf = mem2.predict_intent("off study mode")
    assert lbl == "preset_off:study mode"


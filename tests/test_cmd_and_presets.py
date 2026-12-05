"""Tests for Windows CMD access, Battery Health HTML parsing, Trained Presets, and Online Self-Training ML."""

from pathlib import Path

import pytest

from sirva.ai.local_router import LocalIntentRouter
from sirva.memory.learning import AdaptiveMemory
from sirva.memory.presets import DEFAULT_SMART_PRESETS, OnlineIntentClassifier
from sirva.tools import cmd_tools
from sirva.tools.registry import ToolExecutionContext, SirvaToolset
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.tools.timers import TimerManager


SAMPLE_WINDOWS_BATTERY_HTML = """
<html><body>
<h2>Installed batteries</h2>
<table>
  <tr><td><span class="label">NAME</span></td><td>L21M3PF0</td></tr>
  <tr><td><span class="label">CHEMISTRY</span></td><td>LiP</td></tr>
  <tr><td><span class="label">DESIGN CAPACITY</span></td><td>54,000 mWh</td></tr>
  <tr><td><span class="label">FULL CHARGE CAPACITY</span></td><td>48,600 mWh</td></tr>
  <tr><td><span class="label">CYCLE COUNT</span></td><td>128</td></tr>
</table>
</body></html>
"""


def test_parse_windows_battery_report_html():
    parsed = cmd_tools.parse_battery_report_html(SAMPLE_WINDOWS_BATTERY_HTML)
    assert parsed["design_mwh"] == 54000
    assert parsed["full_charge_mwh"] == 48600
    assert parsed["health_pct"] == pytest.approx(90.0)
    assert parsed["cycle_count"] == 128
    assert parsed["battery_name"] == "L21M3PF0"
    assert parsed["chemistry"] == "LiP"


def test_cmd_safety_guardrails_and_execution():
    # Safe diagnostic commands are allowed
    for safe_cmd in ("ipconfig", "systeminfo", "powercfg /batteryreport", "ping google.com -n 2", "tasklist", "echo hello sirva"):
        ok, _reason = cmd_tools.is_safe_cmd(safe_cmd)
        assert ok is True, f"Expected safe CMD '{safe_cmd}' to be allowed"

    # Catastrophic destructive commands are blocked
    for bad_cmd in ("format c: /q", "diskpart", "rd /s /q C:\\Windows", "reg delete HKLM\\Software\\Test", "cipher /w:C"):
        ok, reason = cmd_tools.is_safe_cmd(bad_cmd)
        assert ok is False and reason, f"Expected destructive CMD '{bad_cmd}' to be blocked"

    res = cmd_tools.run_cmd_command("echo Sirva CMD Ready")
    assert res["ok"] is True
    assert "Sirva CMD Ready" in res["output"]
    assert res["rich_card"]["kind"] == "terminal"


def test_network_info_and_top_processes():
    net = cmd_tools.get_network_info()
    assert net["ok"] is True
    assert net["rich_card"]["kind"] == "terminal"
    assert net["local_ip"]

    procs = cmd_tools.list_top_processes(limit=5)
    assert procs["ok"] is True
    assert procs["rich_card"]["kind"] == "terminal"


def test_pretrained_presets_and_continuous_online_self_training(tmp_path: Path):
    mem = AdaptiveMemory(db_path=tmp_path / "train.db")
    stats0 = mem.get_training_stats()
    assert stats0["pretrained_samples"] >= 60
    assert stats0["builtin_presets"] == len(DEFAULT_SMART_PRESETS)

    # Pre-trained classifier understands natural phrasings on Day 1!
    lbl1, conf1 = mem.predict_intent("is my laptop battery degraded")
    assert lbl1 == "check_battery_health"
    assert conf1 >= 0.45

    lbl2, conf2 = mem.predict_intent("why is my laptop lagging")
    assert lbl2 == "list_top_processes"
    assert conf2 >= 0.45

    # Continuous self-training: recording a brand-new user slang phrase teaches Sirva immediately!
    mem.record_interaction(
        "juice vitality audit",
        "Your battery health is 90%.",
        tools_used=[{"name": "check_battery_health", "args": {}, "result": {"ok": True}}],
        success=True,
    )
    stats1 = mem.get_training_stats()
    assert stats1["user_trained_samples"] == 1

    # Also learns volume EMA habits
    mem.record_interaction(
        "set volume to 40",
        "Volume set to 40%",
        tools_used=[{"name": "set_system_volume", "args": {"level": 40}, "result": {"ok": True, "volume": 40}}],
        success=True,
    )
    habits = mem.get_learned_habits_summary()
    assert len(habits["volume_by_time"]) == 1

    # After learning "juice vitality audit", the local ML model now classifies it directly!
    lbl3, conf3 = mem.predict_intent("juice vitality audit")
    assert lbl3 == "check_battery_health"
    assert conf3 >= 0.70


def test_local_router_cmd_battery_health_and_smart_presets(tmp_path: Path, monkeypatch):
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    mem = AdaptiveMemory(db_path=tmp_path / "router_mem.db")
    timers = TimerManager()
    ctx = ToolExecutionContext(sticky_store=store, memory=mem, timers=timers)
    router = LocalIntentRouter(SirvaToolset(ctx))

    # Direct CMD command
    r_cmd = router.handle("run cmd echo Hello from CMD", fast_path=True)
    assert r_cmd.handled is True
    assert r_cmd.rich_card is not None and r_cmd.rich_card["kind"] == "terminal"
    assert "Hello from CMD" in r_cmd.rich_card["output"]

    # Battery health intent
    monkeypatch.setattr(
        cmd_tools,
        "check_battery_health",
        lambda: {
            "ok": True,
            "health_pct": 88.5,
            "rich_card": {"kind": "terminal", "title": "Battery Health", "command": "powercfg /batteryreport", "output": "88.5%"},
            "badge": "🔋 Health 89%",
            "message": "Your battery health is 88.5% (Excellent).",
        },
    )
    r_bh = router.handle("check battery health", fast_path=True)
    assert r_bh.handled is True
    assert "88.5%" in r_bh.text
    assert r_bh.rich_card["kind"] == "terminal"

    # Built-in Smart Preset ("study mode") runs offline with zero API calls!
    monkeypatch.setattr("sirva.tools.brightness.set_brightness", lambda lvl: {"ok": True, "brightness": 55, "badge": "Brightness 55%", "message": "Set brightness to 55%"})
    monkeypatch.setattr("sirva.tools.volume.set_mute", lambda muted: {"ok": True, "muted": muted, "badge": "Muted", "message": "Muted"})

    r_preset = router.handle("activate study mode", fast_path=True)
    assert r_preset.handled is True
    assert "Study Mode" in r_preset.text
    assert any("Study Mode" in b for b in r_preset.badges)
    timers.cancel_all()

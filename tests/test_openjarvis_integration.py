"""End-to-end tests for Stanford OpenJarvis integration inside SIRVA:
- Local-First Engine Bridge (OpenJarvis Server / Ollama detection, Qwen /think stripping, hybrid/local_first routing)
- SQLite FTS5 LocalKnowledgeStore (chunked indexing & ranked retrieval)
- OpenJarvis TOML SkillManager (loading bundled + custom skills & multi-step execution)
- OpenJarvisTraceStore (Intelligence-Per-Watt telemetry & local/cloud ratio)
- DeepResearchAgent (local FTS5 + academic papers) & MorningDigestAgent
- LocalIntentRouter voice routing, SirvaBrain integration, SettingsDialog & MemoryDialog OpenJarvis tab
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from sirva.ai.brain import SirvaBrain
from sirva.ai.local_router import LocalIntentRouter
from sirva.config import SirvaConfig
from sirva.openjarvis import (
    DeepResearchAgent,
    LocalEngineStatus,
    LocalGenerationResult,
    LocalKnowledgeStore,
    MorningDigestAgent,
    OpenJarvisEngineBridge,
    OpenJarvisSkillManager,
    OpenJarvisTraceStore,
)
from sirva.tools.registry import SirvaToolset, ToolExecutionContext
from sirva.tools.sticky_notes_store import StickyNoteStore


def test_openjarvis_knowledge_store_indexes_and_retrieves_cited_chunks(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "microgreens_ai.md").write_text(
        "Automated microgreens cultivation combines IoT humidity sensors, computer vision growth tracking, "
        "and AI-driven LED photoperiod control to boost radish and broccoli microgreen yields by 32%.",
        encoding="utf-8",
    )
    (docs_dir / "notes.txt").write_text(
        "Weekly project reminder: review robotics lab budget and order peristaltic pumps.",
        encoding="utf-8",
    )

    store = LocalKnowledgeStore(db_path=tmp_path / "kb.db")
    res = store.index_path(docs_dir)
    assert res["ok"] is True
    assert res["files_indexed"] == 2
    assert res["chunks_indexed"] >= 2

    hits = store.search("microgreens AI automation LED", top_k=3)
    assert len(hits) >= 1
    assert "microgreens_ai.md" in hits[0].source
    assert "32%" in hits[0].content

    stats = store.stats()
    assert stats["documents"] == 2
    assert stats["chunks"] >= 2


def test_openjarvis_toml_skills_load_and_execute(tmp_path: Path, monkeypatch):
    # Custom user skill override/addition
    custom_dir = tmp_path / "user_skills"
    custom_dir.mkdir()
    (custom_dir / "quick-note.toml").write_text(
        """
[skill]
name = "quick-note"
description = "Save a quick note to local OpenJarvis knowledge"
version = "0.1.0"
author = "tester"

[[skill.steps]]
tool_name = "knowledge_store"
arguments_template = '{"content": "Remember: {query}", "source": "skill:quick-note"}'
output_key = "stored"
""",
        encoding="utf-8",
    )

    mgr = OpenJarvisSkillManager(extra_dirs=[custom_dir])
    skills = mgr.list_skills()
    names = {s.name for s in skills}
    assert {"topic-research", "daily-digest", "knowledge-extract", "todo-from-notes", "pdf-summarize", "quick-note"}.issubset(names)

    kb = LocalKnowledgeStore(db_path=tmp_path / "skill_kb.db")
    res = mgr.execute_skill("quick-note", query="check microgreen hydroponic trays", knowledge=kb)
    assert res["ok"] is True
    assert kb.search("hydroponic trays", top_k=2)


def test_openjarvis_engine_bridge_detects_server_and_ollama(monkeypatch):
    bridge = OpenJarvisEngineBridge(server_url="http://localhost:8000", ollama_url="http://localhost:11434")

    # 1. Detects OpenJarvis Server first when running
    monkeypatch.setattr(
        bridge,
        "_http_get_json",
        lambda url, timeout=0.35: {"data": [{"id": "qwen3:8b"}]} if ":8000/v1/models" in url else None,
    )
    st = bridge.detect_local_engine(force_refresh=True)
    assert st.available is True
    assert st.backend == "openjarvis_server"
    assert st.model == "qwen3:8b"

    # 2. Falls back to Ollama detection when OpenJarvis Server isn't running
    monkeypatch.setattr(
        bridge,
        "_http_get_json",
        lambda url, timeout=0.35: {"models": [{"name": "nomic-embed-text"}, {"name": "gemma3:4b"}]}
        if ":11434/api/tags" in url
        else None,
    )
    st2 = bridge.detect_local_engine(force_refresh=True)
    assert st2.available is True
    assert st2.backend == "ollama"
    assert st2.model == "gemma3:4b"

    # 3. Strips Qwen3 <think>...</think> and /no_think tokens cleanly
    assert bridge._strip_reasoning_tokens("<think>internal chain</think>Hello SIRVA! /no_think") == "Hello SIRVA!"


def test_openjarvis_deep_research_and_morning_digest_agents(tmp_path: Path, monkeypatch):
    from sirva.openjarvis import agents as oj_agents

    monkeypatch.setattr(
        oj_agents,
        "search_academic_papers",
        lambda query, limit=5, timeout=5.0: [
            {
                "title": "AI-Controlled Indoor Microgreens Hydroponic Automation",
                "authors": "A. Santos, M. Reyes",
                "year": "2025",
                "venue": "Smart Agricultural Technology",
                "cited_by": 42,
                "url": "https://doi.org/10.1016/j.atech.2025.00001",
                "source": "OpenAlex",
            }
        ],
    )

    kb = LocalKnowledgeStore(db_path=tmp_path / "dr_kb.db")
    kb.store_text("Local lab note: basil and radish microgreens germinate in 3 days.", source="lab_notes.md")

    agent = DeepResearchAgent(kb)
    res = agent.run("microgreens AI automation")
    assert res["ok"] is True
    assert len(res["papers"]) == 1
    assert "Smart Agricultural Technology" in res["message"]
    assert "scholar.google.com" in res["scholar_url"]
    # Persisted into FTS5 knowledge base for offline recall!
    assert kb.search("Smart Agricultural Technology", top_k=2)

    # MorningDigestAgent works offline cleanly
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    store.create("Thesis", "- [ ] Read microgreens paper", due_label="Today")
    ctx = ToolExecutionContext(sticky_store=store, openjarvis_knowledge=kb)
    toolset = SirvaToolset(ctx)
    monkeypatch.setattr(toolset, "get_weather", lambda city="": {"ok": True, "message": "26°C partly cloudy."})
    monkeypatch.setattr(toolset, "get_news", lambda topic="": {"ok": True, "headlines": [{"title": "AI advances"}]})
    monkeypatch.setattr(toolset, "get_laptop_battery", lambda: {"ok": True, "percent": 88, "plugged_in": True})

    digest = MorningDigestAgent(toolset).run()
    assert digest["ok"] is True
    assert "OpenJarvis Daily Digest" in digest["message"]
    assert "Thesis" in digest["message"]


def test_brain_openjarvis_local_first_mode_503_fallback_and_traces(tmp_path: Path, monkeypatch):
    store = StickyNoteStore(storage_path=tmp_path / "b_notes.json")
    cfg = SirvaConfig(gemini_api_key="test-key", openjarvis_mode="local_first")
    cloud_called = {"n": 0}

    class FakeCloudModels:
        def generate_content(self, model, contents, config):
            cloud_called["n"] += 1
            return SimpleNamespace(candidates=[], function_calls=[], text="Cloud reply")

    brain = SirvaBrain(cfg, store, client=SimpleNamespace(models=FakeCloudModels()))
    brain.openjarvis_knowledge = LocalKnowledgeStore(db_path=tmp_path / "b_kb.db")
    brain.openjarvis_traces = OpenJarvisTraceStore(db_path=tmp_path / "b_traces.db")

    monkeypatch.setattr(
        brain.openjarvis_engine,
        "chat",
        lambda *a, **kw: LocalGenerationResult(
            text="Answered 100% locally via OpenJarvis Ollama!",
            backend="ollama",
            model="qwen3:8b",
            latency_seconds=0.42,
            estimated_tokens=18,
        ),
    )

    r1 = brain.ask("Explain vertical microgreen farming briefly")
    assert "OpenJarvis Ollama" in r1.text
    assert cloud_called["n"] == 0  # Local-First handled it with ZERO cloud calls!
    tsum = brain.openjarvis_traces.summary()
    assert tsum["total_traces"] == 1
    assert tsum["local_ratio_pct"] == 100.0

    # Hybrid mode: when cloud hits 503, falls back automatically to local OpenJarvis LLM!
    cfg2 = SirvaConfig(gemini_api_key="test-key", openjarvis_mode="hybrid")

    class Always503:
        def generate_content(self, model, contents, config):
            raise RuntimeError("503 UNAVAILABLE")

    brain2 = SirvaBrain(cfg2, store, client=SimpleNamespace(models=Always503()))
    brain2.openjarvis_knowledge = LocalKnowledgeStore(db_path=tmp_path / "b2_kb.db")
    brain2.openjarvis_traces = OpenJarvisTraceStore(db_path=tmp_path / "b2_traces.db")
    monkeypatch.setattr(
        brain2.openjarvis_engine,
        "chat",
        lambda *a, **kw: LocalGenerationResult(
            text="Local OpenJarvis backup handled 503 seamlessly!",
            backend="openjarvis_server",
            model="gemma3:4b",
            latency_seconds=0.51,
            estimated_tokens=15,
        ),
    )
    r2 = brain2.ask("Write a short haiku about rain")
    assert r2.error is None
    assert "Local OpenJarvis backup" in r2.text


def test_local_router_openjarvis_commands_and_ui_tabs(tmp_path: Path, monkeypatch):
    from PyQt6.QtWidgets import QApplication
    from sirva.memory.learning import AdaptiveMemory
    from sirva.ui.memory_dialog import MemoryDialog
    from sirva.ui.settings_dialog import SettingsDialog

    store = StickyNoteStore(storage_path=tmp_path / "r_notes.json")
    kb = LocalKnowledgeStore(db_path=tmp_path / "r_kb.db")
    traces = OpenJarvisTraceStore(db_path=tmp_path / "r_traces.db")
    bridge = OpenJarvisEngineBridge()
    monkeypatch.setattr(bridge, "detect_local_engine", lambda force_refresh=False: LocalEngineStatus(available=False))

    ctx = ToolExecutionContext(
        sticky_store=store,
        openjarvis_engine=bridge,
        openjarvis_knowledge=kb,
        openjarvis_traces=traces,
    )
    router = LocalIntentRouter(SirvaToolset(ctx))

    r_status = router.handle("openjarvis status", fast_path=True)
    assert r_status.handled is True
    assert "OpenJarvis Integration Status" in r_status.text

    r_skills = router.handle("list openjarvis skills", fast_path=True)
    assert r_skills.handled is True
    assert "topic-research" in r_skills.text

    app = QApplication.instance() or QApplication([])
    assert app is not None
    mem = AdaptiveMemory(db_path=tmp_path / "ui_mem.db")
    fake_brain = SimpleNamespace(
        openjarvis_engine=bridge,
        openjarvis_knowledge=kb,
        openjarvis_traces=traces,
    )
    mdlg = MemoryDialog(mem, brain=fake_brain)
    tabs = [mdlg._tabs.tabText(i) for i in range(mdlg._tabs.count())]
    assert "OpenJarvis" in tabs
    mdlg.close()

    sdlg = SettingsDialog(SirvaConfig(openjarvis_mode="local_first", openjarvis_local_model="qwen3:8b"))
    updated = sdlg.updated_config()
    assert updated.openjarvis_mode == "local_first"
    assert updated.openjarvis_local_model == "qwen3:8b"
    sdlg.close()

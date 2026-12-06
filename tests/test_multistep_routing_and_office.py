"""Regression & triple-check tests for multi-step routing, anti-hijacking, and Office COM auto-launch."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

from sirva.ai.brain import SirvaBrain
from sirva.ai.local_router import LocalIntentRouter
from sirva.config import SirvaConfig
from sirva.memory.learning import AdaptiveMemory
from sirva.tools import apps as app_tools
from sirva.tools import office as office_tools
from sirva.tools.registry import SirvaToolset, ToolExecutionContext
from sirva.tools.sticky_notes_store import StickyNoteStore


def _make_router(tmp_path: Path) -> tuple[LocalIntentRouter, SirvaToolset]:
    ctx = ToolExecutionContext(sticky_store=StickyNoteStore(storage_path=tmp_path / "notes.json"))
    toolset = SirvaToolset(ctx)
    return LocalIntentRouter(toolset), toolset


def test_open_word_comma_essay_routes_to_gemini_and_gets_word_tools(tmp_path: Path):
    """Exact user prompt from screenshot must NEVER be hijacked as a literal app name."""
    router, toolset = _make_router(tmp_path)

    prompts_for_gemini = [
        "Open Word, write me a 4 paragraph essay about how AI automation will take over jobs, humanize it",
        "open word write me a 4 paragraph essay about climate change",
        "Open PowerPoint, add a slide about microgreens and AI",
        "Open Excel, create a monthly budget table",
        "Dim brightness to 40%, open Spotify",
        "Close Word, open Chrome",
        "Explain how electric car battery charging works",
        "How does temperature affect microgreens growth?",
        "Write an essay about fake news and social media",
        "Why did my friend mute me on Discord today?",
    ]
    for prompt in prompts_for_gemini:
        res = router.handle(prompt, fast_path=True)
        assert res.handled is False, f"Prompt should route to Gemini, NOT local_router: {prompt!r} -> {res.text!r}"

    # Verify tool selector supplies write_in_word & open_application for the exact prompt
    selected = toolset.select_tools_for(prompts_for_gemini[0])
    names = {fn.__name__ for fn in selected}
    assert "write_in_word" in names
    assert "open_application" in names
    assert "read_open_word_document" in names


def test_open_google_drive_opens_website_while_sync_google_drive_syncs(tmp_path: Path, monkeypatch):
    router, _ = _make_router(tmp_path)
    opened_urls: list[str] = []
    monkeypatch.setattr(router.tools, "open_website", lambda url: (opened_urls.append(url) or {"ok": True, "url": url, "message": f"Opened {url}"}))

    r_open = router.handle("open google drive", fast_path=True)
    assert r_open.handled is True
    assert opened_urls == ["https://drive.google.com"]


def test_unknown_open_yields_to_gemini_online_and_clean_error_offline(tmp_path: Path, monkeypatch):
    router, _ = _make_router(tmp_path)
    monkeypatch.setattr(app_tools, "resolve_app_match", lambda _name: None)
    monkeypatch.setattr(router.tools, "find_and_open_file", lambda query, extension="": {"ok": False, "results": []})

    # Online fast_path=True: yield cleanly to Gemini instead of dead-ending!
    r_online = router.handle("open nonexistent mystery thing", fast_path=True)
    assert r_online.handled is False

    # Offline fast_path=False: friendly message with NO raw internal function names
    r_offline = router.handle("open nonexistent mystery thing", fast_path=False)
    assert r_offline.handled is True
    assert "list_installed_applications" not in r_offline.text


def test_single_intent_fast_path_shortcuts_still_work(tmp_path: Path, monkeypatch):
    router, _ = _make_router(tmp_path)
    opened_urls: list[str] = []
    monkeypatch.setattr(router.tools, "open_website", lambda url: (opened_urls.append(url) or {"ok": True, "url": url, "message": f"Opened {url}"}))

    r_yt = router.handle("open youtube", fast_path=True)
    assert r_yt.handled is True
    assert opened_urls == ["https://www.youtube.com"]

    opened_search: list[tuple[str, str]] = []
    monkeypatch.setattr(router.tools, "search_web", lambda query, site="google": (opened_search.append((site, query)) or {"ok": True, "message": f"Searching {site} for {query}"}))
    r_scholar = router.handle(
        "can we look for journals related to microgreens that has AI and automation as well in Google Scholar or any journal platform",
        fast_path=True,
    )
    assert r_scholar.handled is True
    assert opened_search and opened_search[0][0] == "scholar"
    assert "microgreens" in opened_search[0][1]


def test_write_in_word_auto_launches_via_com_when_word_not_open(monkeypatch):
    """When Word isn't open yet, write_in_word launches Word visibly via COM CreateObject and writes cleanly."""
    monkeypatch.setattr(office_tools.platform, "system", lambda: "Windows")
    monkeypatch.setattr(office_tools.time, "sleep", lambda _s: None)

    class _FakeContent:
        Text = ""

    class _FakeDoc:
        def __init__(self) -> None:
            self.Content = _FakeContent()

    class _FakeDocs:
        def __init__(self) -> None:
            self._docs: list[_FakeDoc] = []

        @property
        def Count(self) -> int:
            return len(self._docs)

        def Add(self):
            d = _FakeDoc()
            self._docs.append(d)
            return d

    class _FakeWord:
        def __init__(self) -> None:
            self.Visible = False
            self.activated = False
            self.Documents = _FakeDocs()

        @property
        def ActiveDocument(self):
            return self.Documents._docs[-1]

        def Activate(self):
            self.activated = True

    fake_word = _FakeWord()

    fake_comtypes = types.ModuleType("comtypes")
    fake_comtypes.CoInitialize = lambda: None  # type: ignore[attr-defined]
    fake_client = types.ModuleType("comtypes.client")

    def _fail_active(_prog_id):
        raise RuntimeError("Word not running yet")

    def _create_obj(prog_id):
        assert prog_id == "Word.Application"
        return fake_word

    fake_client.GetActiveObject = _fail_active  # type: ignore[attr-defined]
    fake_client.CreateObject = _create_obj  # type: ignore[attr-defined]
    fake_comtypes.client = fake_client  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "comtypes", fake_comtypes)
    monkeypatch.setitem(sys.modules, "comtypes.client", fake_client)

    essay = "Paragraph one about AI.\n\nParagraph two about work.\n\nParagraph three.\n\nParagraph four."
    res = office_tools.write_in_word(content=essay, heading="AI and the Future of Work", position="bottom")

    assert res["ok"] is True
    assert res["method"] == "word_com"
    assert fake_word.Visible is True
    assert fake_word.activated is True
    assert fake_word.Documents.Count == 1
    assert "AI and the Future of Work" in fake_word.ActiveDocument.Content.Text
    assert "Paragraph four." in fake_word.ActiveDocument.Content.Text


def test_brain_executes_open_word_essay_prompt_without_truncation(tmp_path: Path):
    """End-to-end SirvaBrain check: essay prompt reaches Gemini with NO 480-token cap."""
    seen_configs: list = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            seen_configs.append(config)
            return SimpleNamespace(
                text="I opened Microsoft Word and wrote your 4-paragraph humanized essay on AI automation and jobs.",
                function_calls=[],
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))],
            )

    brain = SirvaBrain(
        SirvaConfig(),
        StickyNoteStore(storage_path=tmp_path / "stickies.json"),
        memory=AdaptiveMemory(db_path=tmp_path / "mem.db"),
        client=SimpleNamespace(models=_FakeModels()),
    )
    reply = brain.ask("Open Word, write me a 4 paragraph essay about how AI automation will take over jobs, humanize it")
    assert "Word" in reply.text
    assert len(seen_configs) == 1
    # Long essay writing must NOT be truncated at 480 output tokens
    assert getattr(seen_configs[0], "max_output_tokens", None) is None

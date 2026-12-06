"""Regression tests for ASR ghost-word hallucination fixes, ML misfire prevention,
long-run loop/resource stability, and integrated AI datasets hub.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from sirva.ai.brain import SirvaBrain
from sirva.ai.knowledge_datasets import (
    AI_DATASET_CATALOG,
    THINKING_AND_RESPONSE_CALIBRATION,
    lookup_offline_knowledge,
    summarize_integrated_datasets,
)
from sirva.ai.local_router import LocalIntentRouter
from sirva.config import SirvaConfig
from sirva.memory.presets import OnlineIntentClassifier
from sirva.tools.registry import ToolExecutionContext, SirvaToolset
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.ui.overlay import SirvaOverlay
from sirva.voice.dsp import boost_frame_to_pcm16
from sirva.voice.offline_stt import extract_confident_vosk_text


def test_boost_frame_outputs_true_digital_silence_on_room_noise():
    """Room noise below 1.45x noise floor MUST become pure zeros so Vosk never hallucinates ghost words."""
    rng = np.random.default_rng(11)
    room_hiss = rng.normal(0.0, 0.0025, size=480).astype(np.float32)
    pcm = boost_frame_to_pcm16(room_hiss, noise_floor_rms=0.0025)
    assert pcm == bytes(480 * 2)

    # Real spoken voice above 2.1x floor passes through cleanly
    speech = (0.04 * np.sin(2 * np.pi * 200 * np.linspace(0, 0.03, 480))).astype(np.float32)
    pcm_speech = boost_frame_to_pcm16(speech, noise_floor_rms=0.0025)
    assert pcm_speech != bytes(480 * 2)


def test_vosk_ghost_word_confidence_filter_drops_hallucinated_tail():
    """Low-confidence ghost words like 'yeah ... you you fish' are stripped while clear words stay."""
    raw = json.dumps(
        {
            "result": [
                {"word": "are", "conf": 0.96},
                {"word": "you", "conf": 0.94},
                {"word": "online", "conf": 0.97},
                {"word": "or", "conf": 0.92},
                {"word": "offline", "conf": 0.98},
                {"word": "yeah", "conf": 0.41},
                {"word": "probably", "conf": 0.38},
                {"word": "you", "conf": 0.35},
                {"word": "fish", "conf": 0.29},
            ],
            "text": "are you online or offline yeah probably you fish",
        }
    )
    cleaned = extract_confident_vosk_text(raw)
    assert cleaned == "are you online or offline"


def test_online_or_offline_never_misfires_media_pause(tmp_path: Path):
    """Asking 'are you online or offline ...' must NEVER trigger media play/pause!"""
    clf = OnlineIntentClassifier()
    lbl, _score = clf.predict("are you online or offline yeah right now yeah is probably you you fish", min_confidence=0.45)
    assert lbl is None

    store = StickyNoteStore(storage_path=tmp_path / "s_notes.json")
    ctx = ToolExecutionContext(sticky_store=store)
    router = LocalIntentRouter(SirvaToolset(ctx))
    res = router.handle("are you online or offline yeah right now", fast_path=True)
    assert res.handled is True
    assert "play / pause" not in res.text.lower()
    assert ("online" in res.text.lower()) or ("offline" in res.text.lower())


def test_brain_repeated_tool_call_infinite_loop_circuit_breaker(tmp_path: Path):
    """If Gemini ever tries to call the same tool infinitely, SirvaBrain breaks cleanly instead of hanging."""
    call_counter = {"n": 0}

    class LoopingModels:
        def generate_content(self, model, contents, config):
            call_counter["n"] += 1
            fc = SimpleNamespace(name="get_current_time_and_date", args={})
            return SimpleNamespace(candidates=[], function_calls=[fc], text="")

    store = StickyNoteStore(storage_path=tmp_path / "loop_notes.json")
    cfg = SirvaConfig(gemini_api_key="test-key")
    brain = SirvaBrain(cfg, store, client=SimpleNamespace(models=LoopingModels()))
    reply = brain.ask("do a complicated loop test please")
    assert reply.text
    assert call_counter["n"] <= 3


def test_overlay_stops_idle_timer_when_hidden_and_caps_messages():
    """Overlay must not spin its 42 FPS rim timer while hidden, and _messages must stay bounded."""
    app = QApplication.instance() or QApplication([])
    overlay = SirvaOverlay(auto_hide_seconds=0)
    assert not overlay._rim_timer.isActive()

    overlay.show_overlay()
    assert overlay._rim_timer.isActive()

    for i in range(60):
        overlay.append_user_message(f"msg {i}")
    assert len(overlay._messages) <= 40

    overlay.hide_overlay()
    assert not overlay._rim_timer.isActive()
    app.processEvents()


def test_integrated_ai_datasets_catalog_and_offline_knowledge():
    summary = summarize_integrated_datasets()
    assert summary["total_datasets"] >= 15
    assert set(summary["by_pillar"].keys()) == {"listening", "thinking", "tool_calling", "response"}
    assert "BFCL" in THINKING_AND_RESPONSE_CALIBRATION
    assert "neural" in (lookup_offline_knowledge("what is deep learning") or "").lower()
    assert len(AI_DATASET_CATALOG) >= 15


def test_word_header_auto_top_and_real_date_injection(tmp_path: Path, monkeypatch):
    """Name/Section/Date headers must auto-place at TOP (never split words like 'visi|ble') and Brain injects real date."""
    from datetime import datetime
    from sirva.tools import office

    assert office._looks_like_document_header("Name: Student\nSection: BSIT 3-A\nDate: Today") is True
    assert office._looks_like_document_header("The practical applications of AI automation are already visible.") is False

    # Verify fallback write_in_word auto-upgrades Name/Section/Date header to position='top'
    captured = {}
    monkeypatch.setattr(office.platform, "system", lambda: "Windows")
    monkeypatch.setattr(office, "type_into_app", lambda text, **kw: (captured.update({"text": text, **kw}) or {"ok": True}))
    res = office.write_in_word("Name: Michael\nSection: BSIT 3-A\nDate: Today", position="cursor")
    assert res["ok"] is True
    assert captured["position"] == "top"

    # Verify select_tools_for includes read_open_word_document & write_in_word for 'humanize it' and 'Put a name, section and date'
    store = StickyNoteStore(storage_path=tmp_path / "w_notes.json")
    toolset = SirvaToolset(ToolExecutionContext(sticky_store=store))
    for q in ("humanize it", "Put a name, section and date"):
        names = {fn.__name__ for fn in toolset.select_tools_for(q)}
        assert "read_open_word_document" in names
        assert "write_in_word" in names

    # Verify SirvaBrain injects the REAL current local year/date into Gemini prompts
    prompts: list[str] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            for p in contents[-1].parts:
                if getattr(p, "text", None):
                    prompts.append(p.text)
            return SimpleNamespace(candidates=[], function_calls=[], text="Done!")

    brain = SirvaBrain(SirvaConfig(gemini_api_key="test-key"), store, client=SimpleNamespace(models=FakeModels()))
    brain.ask("Put a name, section and date in Word")
    cur_year = str(datetime.now().year)
    assert any("Current Local Date & Time:" in p and cur_year in p for p in prompts)


def test_word_unescapes_literal_newlines_and_applies_a4_narrow_margins(tmp_path: Path, monkeypatch):
    """Literal '\\n\\n' escapes from LLM tool calls must become real Word paragraphs, and A4 + Narrow margins must apply via Word COM."""
    from sirva.tools import office

    # 1. Exact literal \n\n essay bug -> real paragraph breaks, while preserving Windows file paths
    raw_essay = (
        "The baseline is shifting upward.\\n\\n"
        "What makes this wave different is its reach.\\n\\n"
        "Saved copy at C:\\Users\\new_folder\\temp.docx\\n\\n"
        "Ultimately, human ingenuity wins."
    )
    cleaned = office._normalize_document_text(raw_essay)
    assert "\\n\\n" not in cleaned
    assert "C:\\Users\\new_folder\\temp.docx" in cleaned
    assert "\\n" not in cleaned.replace("C:\\Users\\new_folder\\temp.docx", "")
    assert len(cleaned.split("\n\n")) == 4

    # 2. Fake Word COM document verifies A4 paper size, Narrow margins (0.5in = 36pt), and clean \r\r paragraphs
    class _FakePageSetup:
        Orientation = 0
        PaperSize = 2
        PageWidth = 612.0
        PageHeight = 792.0
        TopMargin = 72.0
        BottomMargin = 72.0
        LeftMargin = 72.0
        RightMargin = 72.0

    class _FakeFont:
        Name = "Calibri"
        Size = 11.0

    class _FakeParagraphFormat:
        LineSpacingRule = 0
        LineSpacing = 12.0

    class _FakeContent:
        Text = ""
        Font = _FakeFont()
        ParagraphFormat = _FakeParagraphFormat()

        def InsertAfter(self, s: str) -> None:
            self.Text += s

    class _FakeDoc:
        def __init__(self) -> None:
            self.PageSetup = _FakePageSetup()
            self.Content = _FakeContent()

    class _FakeDocs:
        def __init__(self, doc: _FakeDoc) -> None:
            self._doc = doc
            self.Count = 1

        def Add(self) -> _FakeDoc:
            self.Count += 1
            return self._doc

    class _FakeWord:
        def __init__(self) -> None:
            self.ActiveDocument = _FakeDoc()
            self.Documents = _FakeDocs(self.ActiveDocument)
            self.activated = False

        def Activate(self) -> None:
            self.activated = True

    fake_word = _FakeWord()
    monkeypatch.setattr(office.platform, "system", lambda: "Windows")
    monkeypatch.setattr(office, "_get_or_create_office_app", lambda prog_id, retries=2: fake_word)

    res = office.write_in_word(
        content="Paragraph one.\\n\\nParagraph two.",
        heading="The Evolution of Work",
        position="bottom",
        paper_size="A4",
        margins="narrow",
    )
    assert res["ok"] is True
    assert res["method"] == "word_com"
    assert "\\n" not in fake_word.ActiveDocument.Content.Text
    assert "The Evolution of Work\r\rParagraph one.\r\rParagraph two." in fake_word.ActiveDocument.Content.Text
    assert fake_word.ActiveDocument.PageSetup.PaperSize == 7  # wdPaperA4
    assert abs(fake_word.ActiveDocument.PageSetup.PageWidth - 595.3) < 0.2
    assert abs(fake_word.ActiveDocument.PageSetup.PageHeight - 841.9) < 0.2
    assert fake_word.ActiveDocument.PageSetup.TopMargin == 36.0
    assert fake_word.ActiveDocument.PageSetup.LeftMargin == 36.0
    assert "Paper: A4" in res["applied_formatting"]
    assert "Margins: Narrow (0.5 in)" in res["applied_formatting"]

    # 3. Dedicated format_word_document applies landscape + custom cm margin + typography
    fmt_res = office.format_word_document(
        paper_size="A4",
        margins="1.5 cm",
        orientation="landscape",
        font_name="Times New Roman",
        font_size=12,
        line_spacing=2.0,
    )
    assert fmt_res["ok"] is True
    assert fake_word.ActiveDocument.PageSetup.Orientation == 1
    assert fake_word.ActiveDocument.PageSetup.PageWidth > fake_word.ActiveDocument.PageSetup.PageHeight
    assert abs(fake_word.ActiveDocument.PageSetup.TopMargin - (1.5 * 28.3465)) < 0.2
    assert fake_word.ActiveDocument.Content.Font.Name == "Times New Roman"
    assert fake_word.ActiveDocument.Content.Font.Size == 12.0
    assert fake_word.ActiveDocument.Content.ParagraphFormat.LineSpacingRule == 2

    # 4. Tool selector always includes format_word_document & write_in_word for paper/margin requests
    store = StickyNoteStore(storage_path=tmp_path / "fmt_notes.json")
    toolset = SirvaToolset(ToolExecutionContext(sticky_store=store))
    names = {fn.__name__ for fn in toolset.select_tools_for("set A4 paper size with narrow margins")}
    assert "format_word_document" in names
    assert "write_in_word" in names


def test_end_to_end_hardening_word_markdown_com_retry_files_and_settings_scroll(tmp_path: Path, monkeypatch):
    """Verify Word Markdown cleanup, string float coercion ('12pt'/'double'), COM busy retry,
    prose vs code file newline handling, and scrollable SettingsDialog."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication, QScrollArea
    from sirva.config import SirvaConfig
    from sirva.tools import files as files_mod
    from sirva.tools import office
    from sirva.ui.settings_dialog import SettingsDialog

    # 1. Word Markdown stripping + string float coercion ('12pt', 'double', '')
    assert office._strip_word_markdown("### **AI Automation**\n\nThis is *vital* with `tools`.") == "AI Automation\n\nThis is vital with tools."
    assert office._parse_float_setting("12pt") == 12.0
    assert office._parse_float_setting("double", named=office._LINE_SPACING_NAMES) == 2.0
    assert office._parse_float_setting("") == 0.0

    # 2. Word COM busy error (RPC_E_CALL_REJECTED = -2147418111) retries cleanly and succeeds!
    calls = {"n": 0}

    class _BusyPageSetup:
        Orientation = 0
        PaperSize = 2
        PageWidth = 612.0
        PageHeight = 792.0
        TopMargin = 72.0
        BottomMargin = 72.0
        LeftMargin = 72.0
        RightMargin = 72.0

    class _BusyContent:
        Text = ""
        Font = SimpleNamespace(Name="Calibri", Size=11.0)
        ParagraphFormat = SimpleNamespace(LineSpacingRule=0, LineSpacing=12.0)

    class _BusyDoc:
        def __init__(self) -> None:
            self.PageSetup = _BusyPageSetup()
            self.Content = _BusyContent()

    class _BusyWord:
        def __init__(self) -> None:
            self.ActiveDocument = _BusyDoc()
            self.Documents = SimpleNamespace(Count=1, Add=lambda: self.ActiveDocument)

        def Activate(self) -> None:
            pass

    busy_word = _BusyWord()

    def _flaky_get_word(_prog_id, retries=2):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("(-2147418111, 'Call was rejected by callee.')")
        return busy_word

    monkeypatch.setattr(office.platform, "system", lambda: "Windows")
    monkeypatch.setattr(office.time, "sleep", lambda _s: None)
    monkeypatch.setattr(office, "_get_or_create_office_app", _flaky_get_word)

    w_res = office.write_in_word(
        content="**First** paragraph.\\n\\nSecond paragraph.",
        heading="### Essay Title",
        paper_size="A4",
        margins="narrow",
        font_size="12pt",  # type: ignore[arg-type]
        line_spacing="double",  # type: ignore[arg-type]
    )
    assert w_res["ok"] is True and calls["n"] == 2
    assert "###" not in busy_word.ActiveDocument.Content.Text
    assert "**" not in busy_word.ActiveDocument.Content.Text
    assert busy_word.ActiveDocument.Content.Font.Size == 12.0
    assert busy_word.ActiveDocument.Content.ParagraphFormat.LineSpacingRule == 2

    # 3. create_text_file unescapes literal \n\n in .txt files but preserves Python code files untouched!
    txt_file = tmp_path / "essay.txt"
    py_file = tmp_path / "script.py"
    assert files_mod.create_text_file(str(txt_file), "Para 1\\n\\nPara 2")["ok"] is True
    assert txt_file.read_text(encoding="utf-8") == "Para 1\n\nPara 2"
    assert files_mod.create_text_file(str(py_file), 'x = "a\\nb"\\n')["ok"] is True
    assert '\\n' in py_file.read_text(encoding="utf-8")

    # 4. SettingsDialog contains a QScrollArea so Save Settings never clips at high DPI
    app = QApplication.instance() or QApplication([])
    dlg = SettingsDialog(SirvaConfig())
    try:
        assert len(dlg.findChildren(QScrollArea)) >= 1
    finally:
        dlg.deleteLater()
        app.processEvents()




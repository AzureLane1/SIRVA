"""Tests for SirvaBrain Gemini function-calling loop, tool schemas, and screen vision."""

from pathlib import Path
from types import SimpleNamespace

from google.genai import types

from sirva.ai.brain import SirvaBrain
from sirva.config import SirvaConfig
from sirva.tools.registry import ToolExecutionContext, SirvaToolset
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.tools.vision import ScreenCapture


def test_all_tool_declarations_valid_for_google_genai(tmp_path: Path):
    """Verify every bound tool method converts cleanly into a Gemini FunctionDeclaration."""
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    ctx = ToolExecutionContext(sticky_store=store)
    toolset = SirvaToolset(ctx)

    decls = [types.FunctionDeclaration.from_callable_with_api_option(callable=fn) for fn in toolset.all_tools()]
    names = {d.name for d in decls}
    for expected in (
        "set_screen_brightness",
        "open_application",
        "update_application",
        "check_app_updates",
        "type_text_into_app",
        "write_in_word",
        "add_powerpoint_slide",
        "write_in_excel",
        "write_in_onenote",
        "press_keyboard_shortcut",
        "search_laptop_files",
        "create_sticky_note",
        "inspect_screen",
        "get_news",
        "get_weather",
        "web_lookup",
        "define_word",
        "calculate_math",
        "convert_currency_or_units",
        "get_world_clock",
        "control_media",
        "flip_coin_or_roll_dice",
        "tell_joke",
        "set_alarm",
    ):
        assert expected in names


def test_brain_executes_sticky_note_tool_call(tmp_path: Path):
    """End-to-end tool loop: Gemini calls create_sticky_note -> note created -> final answer."""
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    cfg = SirvaConfig(gemini_api_key="test-key")

    call_count = {"n": 0}

    class FakeModels:
        def generate_content(self, model, contents, config):
            for c in contents:
                assert c.role in ("user", "model"), f"Invalid Gemini role: {c.role}"
            call_count["n"] += 1
            if call_count["n"] == 1:
                fc = SimpleNamespace(
                    name="create_sticky_note",
                    args={
                        "title": "Tomorrow's Tasks",
                        "content": "- [ ] Finish math assignment\n- [ ] Review PPT",
                        "due_label": "Tomorrow",
                        "color": "yellow",
                    },
                )
                return SimpleNamespace(
                    function_calls=[fc],
                    candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
                    text="",
                )
            return SimpleNamespace(
                function_calls=[],
                candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
                text="Done! I placed a sticky note on your desktop for tomorrow's tasks.",
            )

    fake_client = SimpleNamespace(models=FakeModels())
    brain = SirvaBrain(cfg, store, client=fake_client)

    reply = brain.ask("Place a sticky note with what I need to do tomorrow")
    assert reply.error is None
    assert "sticky note" in reply.text.lower()
    assert len(store.list_notes()) == 1
    assert store.list_notes()[0].title == "Tomorrow's Tasks"
    assert any("Sticky Note:" in b for b in reply.badges)


def test_brain_proactively_attaches_screenshot_for_ppt_review(tmp_path: Path, monkeypatch):
    """Asking 'how is this design?' automatically captures screen and sends JPEG bytes to Gemini."""
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    cfg = SirvaConfig(gemini_api_key="test-key")

    fake_shot = ScreenCapture(
        image_bytes=b"\xff\xd8\xff\xe0FAKEJPEG",
        mime_type="image/jpeg",
        width=1280,
        height=720,
        active_window_title="Microsoft PowerPoint - PitchDeck.pptx",
    )
    monkeypatch.setattr("sirva.ai.brain.capture_screen", lambda **kwargs: fake_shot)

    captured_contents = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            captured_contents.extend(contents)
            return SimpleNamespace(
                function_calls=[],
                candidates=[],
                text="Your slide has a clean title, but try increasing contrast on the subtitle.",
            )

    brain = SirvaBrain(cfg, store, client=SimpleNamespace(models=FakeModels()))
    reply = brain.ask("How is this design?")

    assert reply.used_vision is True
    assert "contrast" in reply.text.lower()
    assert any("Viewed:" in b for b in reply.badges)
    # Verify image bytes were actually attached to Gemini's request
    user_parts = captured_contents[0].parts
    assert any(getattr(p, "inline_data", None) is not None for p in user_parts)


def test_brain_routes_ai_studio_aq_keys_by_default_and_supports_vertex_opt_in(tmp_path: Path, monkeypatch):
    """Google AI Studio AQ.* keys must default to vertexai=False; Vertex AI is explicit opt-in."""
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    calls: list[dict] = []

    def fake_client(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr("sirva.ai.brain.genai.Client", fake_client)

    brain_studio_aq = SirvaBrain(SirvaConfig(gemini_api_key="AQ.fake-ai-studio-key"), store)
    brain_studio_aq._get_client()
    assert calls[-1]["vertexai"] is False

    brain_vertex = SirvaBrain(
        SirvaConfig(gemini_api_key="AQ.fake-vertex-key", use_vertex_ai=True),
        store,
    )
    brain_vertex._get_client()
    assert calls[-1]["vertexai"] is True


def test_config_default_and_legacy_model_migration(tmp_path: Path):
    """Default model should be gemini-4-hydrogen, and saved gemini-2.5-flash configs auto-upgrade."""
    assert SirvaConfig().model == "gemini-4-hydrogen"

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text('{"model": "gemini-2.5-flash", "gemini_api_key": "AQ.test"}', encoding="utf-8")
    loaded = SirvaConfig.load(config_path=cfg_path)
    assert loaded.model == "gemini-4-hydrogen"



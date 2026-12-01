"""Gemini 2.5 Flash multimodal agent with native function calling and screen vision."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from google import genai
from google.genai import types

from tuffy.config import TuffyConfig
from tuffy.personality import SYSTEM_PROMPT, should_attach_screen
from tuffy.tools.registry import ToolExecutionContext, TuffyToolset
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.tools.vision import capture_screen

logger = logging.getLogger(__name__)


TOOL_STATUS_LABELS: dict[str, str] = {
    "set_screen_brightness": "Adjusting brightness...",
    "get_screen_brightness": "Checking brightness...",
    "adjust_screen_brightness": "Adjusting brightness...",
    "set_system_volume": "Adjusting volume...",
    "mute_system_audio": "Updating audio...",
    "open_application": "Opening app...",
    "list_installed_applications": "Checking installed apps...",
    "open_website": "Opening browser...",
    "search_laptop_files": "Searching your files...",
    "list_folder_contents": "Checking folder...",
    "read_laptop_file": "Reading file...",
    "open_laptop_file": "Opening file...",
    "save_text_file": "Saving file...",
    "create_sticky_note": "Placing sticky note...",
    "list_sticky_notes": "Checking sticky notes...",
    "update_sticky_note": "Updating sticky note...",
    "delete_sticky_note": "Removing sticky note...",
    "inspect_screen": "Looking at your screen...",
    "get_active_window": "Checking active window...",
    "get_current_time_and_date": "Checking time...",
    "get_laptop_battery": "Checking battery...",
    "save_desktop_screenshot": "Saving screenshot...",
}


@dataclass
class BrainResponse:
    """Structured result returned by TuffyBrain for a single user command."""

    text: str
    badges: list[str] = field(default_factory=list)
    used_vision: bool = False
    error: str | None = None


class TuffyBrain:
    """Conversational multimodal agent backed by Google Gemini."""

    def __init__(
        self,
        config: TuffyConfig,
        sticky_store: StickyNoteStore,
        client: Any | None = None,
        max_history_turns: int = 12,
    ) -> None:
        self.config = config
        self.sticky_store = sticky_store
        self._client = client
        self._max_history_turns = max_history_turns
        self._history: list[types.Content] = []

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.config.has_api_key:
            raise ValueError(
                "Gemini API key is not set yet. Open Tuffy Settings (tray icon or gear button) "
                "or set GEMINI_API_KEY in your .env file."
            )
        key = self.config.gemini_api_key.strip()
        use_vertex = key.startswith("AQ.")
        self._client = genai.Client(api_key=key, vertexai=use_vertex)
        return self._client

    def reconfigure(self, config: TuffyConfig) -> None:
        """Apply updated settings (e.g. new API key or model)."""
        self.config = config
        self._client = None

    def clear_history(self) -> None:
        """Reset conversational memory."""
        self._history.clear()

    def _trim_history(self) -> None:
        max_items = self._max_history_turns * 2
        if len(self._history) > max_items:
            self._history = self._history[-max_items:]

    def ask(
        self,
        user_text: str,
        *,
        force_vision: bool = False,
        before_capture: Callable[[], None] | None = None,
        after_capture: Callable[[], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> BrainResponse:
        """Process a user request with tools, screen vision, and short-term memory."""
        cleaned_input = user_text.strip()
        if not cleaned_input:
            return BrainResponse(text="I didn't catch that — could you say it again?")

        try:
            client = self._get_client()
        except ValueError as exc:
            return BrainResponse(text=str(exc), error=str(exc))

        ctx = ToolExecutionContext(
            sticky_store=self.sticky_store,
            before_capture=before_capture,
            after_capture=after_capture,
        )
        toolset = TuffyToolset(ctx)
        tool_map = toolset.by_name()

        used_vision = False
        user_parts: list[types.Part] = []

        # Proactively capture screen when the user asks to check an assignment, PPT, or desktop tab
        if force_vision or should_attach_screen(cleaned_input):
            if on_status:
                on_status("Looking at your screen...")
            try:
                shot = capture_screen(
                    before_capture=before_capture,
                    after_capture=after_capture,
                )
                used_vision = True
                ctx.record_badge({"badge": f"Viewed: {shot.active_window_title[:28]}"})
                user_parts.append(
                    types.Part.from_text(
                        text=(
                            f"{cleaned_input}\n\n"
                            f"[Desktop Context: Active window is '{shot.active_window_title}'. "
                            f"A screenshot of the user's screen is attached.]"
                        )
                    )
                )
                user_parts.append(
                    types.Part.from_bytes(
                        data=shot.image_bytes,
                        mime_type=shot.mime_type,
                    )
                )
            except Exception as exc:
                logger.warning("Proactive screen capture failed: %s", exc)
                user_parts.append(types.Part.from_text(text=cleaned_input))
        else:
            user_parts.append(types.Part.from_text(text=cleaned_input))

        if on_status:
            on_status("Thinking...")

        # Working conversation copy (keeps full multimodal turns inside the loop, stores lean text in history)
        working_contents: list[types.Content] = list(self._history)
        working_contents.append(types.Content(role="user", parts=user_parts))

        gen_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=toolset.all_tools(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.45,
        )

        final_text = ""
        try:
            for _round in range(8):
                response = client.models.generate_content(
                    model=self.config.model,
                    contents=working_contents,
                    config=gen_config,
                )

                candidates = getattr(response, "candidates", None) or []
                model_content = candidates[0].content if candidates else None
                function_calls = getattr(response, "function_calls", None) or []

                if not function_calls:
                    final_text = (getattr(response, "text", None) or "").strip()
                    break

                if model_content is not None:
                    working_contents.append(model_content)

                response_parts: list[types.Part] = []
                pending_screen = None

                for fc in function_calls:
                    fn_name = fc.name
                    fn_args = dict(fc.args) if fc.args else {}
                    if on_status:
                        on_status(TOOL_STATUS_LABELS.get(fn_name, f"Running {fn_name}..."))

                    fn = tool_map.get(fn_name)
                    if fn is None:
                        result: dict[str, Any] = {
                            "ok": False,
                            "error": f"Unknown tool '{fn_name}'.",
                        }
                    else:
                        try:
                            result = fn(**fn_args)
                        except Exception as exc:
                            result = {"ok": False, "error": f"Tool '{fn_name}' failed: {exc}"}

                    if fn_name == "inspect_screen" and ctx.captured_screen is not None:
                        pending_screen = ctx.captured_screen
                        ctx.captured_screen = None
                        used_vision = True

                    response_parts.append(
                        types.Part.from_function_response(
                            name=fn_name,
                            response={"result": result},
                        )
                    )

                working_contents.append(types.Content(role="tool", parts=response_parts))

                # If Gemini invoked `inspect_screen`, attach the freshly captured pixels right away
                if pending_screen is not None:
                    working_contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        f"Here is the screenshot you requested "
                                        f"(Active window: '{pending_screen.active_window_title}'). "
                                        f"Please analyze it carefully to answer the user."
                                    )
                                ),
                                types.Part.from_bytes(
                                    data=pending_screen.image_bytes,
                                    mime_type=pending_screen.mime_type,
                                ),
                            ],
                        )
                    )

                if on_status:
                    on_status("Thinking...")
            else:
                final_text = "I finished running the tools, let me know if you need anything else!"

        except Exception as exc:
            logger.exception("Gemini request failed")
            err_msg = str(exc)
            friendly = f"Sorry, I ran into an issue reaching Gemini: {err_msg}"
            return BrainResponse(text=friendly, badges=ctx.badges, used_vision=used_vision, error=err_msg)

        if not final_text:
            final_text = "Done!"

        # Persist compact text-only turn in conversation history (avoids bloating memory with old screenshots)
        self._history.append(types.Content(role="user", parts=[types.Part.from_text(text=cleaned_input)]))
        self._history.append(types.Content(role="model", parts=[types.Part.from_text(text=final_text)]))
        self._trim_history()

        return BrainResponse(
            text=final_text,
            badges=ctx.badges,
            used_vision=used_vision,
        )

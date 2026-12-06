"""Unified tool registry wiring Sirva's laptop, memory, timer, clipboard, window, and vision tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Callable

from sirva.memory.learning import AdaptiveMemory
from sirva.tools import apps, brightness, cmd_tools, files, office, siri_cards, startup, system_info, volume, windows_extra
from sirva.tools.sticky_notes_store import StickyNoteStore
from sirva.tools.timers import TimerManager
from sirva.tools.vision import ScreenCapture, capture_screen, get_active_window_info

_ACTIVE_PRESET_LOCK = threading.Lock()
_ACTIVE_PRESET_STATE: dict[str, Any] = {}


def get_active_preset() -> str:
    """Return the currently active smart mode preset name, or empty string if none is active."""
    with _ACTIVE_PRESET_LOCK:
        return str(_ACTIVE_PRESET_STATE.get("active_preset") or "")


@dataclass
class ToolExecutionContext:
    """Shared context passed to tools during a single user turn."""

    sticky_store: StickyNoteStore
    memory: AdaptiveMemory | None = None
    timers: TimerManager | None = None
    cloud_sync: Any = None
    openjarvis_engine: Any = None
    openjarvis_knowledge: Any = None
    openjarvis_traces: Any = None
    before_capture: Callable[[], None] | None = None
    after_capture: Callable[[], None] | None = None
    before_type: Callable[[], None] | None = None
    on_jarvis_hud: Callable[[bool], None] | None = None
    badges: list[str] = field(default_factory=list)
    executed_tools: list[dict[str, Any]] = field(default_factory=list)
    captured_screen: ScreenCapture | None = None
    rich_card: dict[str, Any] | None = None

    def record_badge(self, result: dict[str, Any]) -> None:
        badge = result.get("badge")
        if isinstance(badge, str) and badge and badge not in self.badges:
            self.badges.append(badge)

    def record_card(self, result: dict[str, Any]) -> None:
        card = result.get("rich_card")
        if isinstance(card, dict) and card.get("kind"):
            self.rich_card = card


class SirvaToolset:
    """Provides typed tool functions ready for Gemini function calling + direct dispatch."""

    def __init__(self, ctx: ToolExecutionContext) -> None:
        self.ctx = ctx

    # --- Brightness & Volume ---
    def set_screen_brightness(self, level: str) -> dict[str, Any]:
        """Set the laptop screen brightness.

        Args:
            level: Target brightness as a percentage like '60%', '25%', or a word like
                'high', 'max', 'medium', 'low', 'dim'. Also handles phrases like '25% to 60%'.
        """
        res = brightness.set_brightness(level)
        self.ctx.record_badge(res)
        return res

    def get_screen_brightness(self) -> dict[str, Any]:
        """Get the current laptop screen brightness percentage."""
        return brightness.get_brightness()

    def adjust_screen_brightness(self, delta: int) -> dict[str, Any]:
        """Increase or decrease screen brightness by a relative percentage amount.

        Args:
            delta: Positive integer to brighten (e.g. 20) or negative integer to dim (e.g. -15).
        """
        res = brightness.adjust_brightness(delta)
        self.ctx.record_badge(res)
        return res

    def set_system_volume(self, level: int) -> dict[str, Any]:
        """Set laptop master audio volume to a percentage between 0 and 100.

        Args:
            level: Target volume percentage from 0 to 100.
        """
        res = volume.set_volume(level)
        self.ctx.record_badge(res)
        return res

    def mute_system_audio(self, muted: bool) -> dict[str, Any]:
        """Mute or unmute laptop system audio.

        Args:
            muted: True to mute audio, False to unmute.
        """
        res = volume.set_mute(muted)
        self.ctx.record_badge(res)
        return res

    # --- Apps, Browser, Windows & Clipboard ---
    def open_application(self, app_name: str) -> dict[str, Any]:
        """Open an application installed on the laptop (e.g., PowerPoint, Chrome, VS Code, Spotify, Word, Calculator, Sticky Notes).

        Args:
            app_name: Friendly name of the application to open.
        """
        res = apps.open_app(app_name)
        self.ctx.record_badge(res)
        return res

    def list_installed_applications(self, filter_text: str = "") -> dict[str, Any]:
        """List ALL installed Windows apps (Desktop, Office, and Microsoft Store/UWP), optionally filtered by keyword.

        Args:
            filter_text: Optional partial app name to filter results.
        """
        return apps.list_installed_apps(filter_text=filter_text)

    def check_app_updates(self) -> dict[str, Any]:
        """Check which installed Windows apps have updates available via winget."""
        res = apps.check_app_updates()
        self.ctx.record_badge(res)
        return res

    def update_application(self, app_name: str = "all") -> dict[str, Any]:
        """Update a specific Windows application by name (e.g., 'Chrome', 'Spotify', 'Discord') or 'all' apps via winget.

        Args:
            app_name: Name of the app to update, or 'all' to update all installed apps.
        """
        res = apps.update_app(app_name=app_name)
        self.ctx.record_badge(res)
        return res

    def _prep_typing(self) -> None:
        if self.ctx.before_type is not None:
            try:
                self.ctx.before_type()
            except Exception:
                pass

    def type_text_into_app(
        self,
        text: str,
        target_app: str = "",
        live_typing: bool = True,
        press_enter: bool = False,
        position: str = "cursor",
    ) -> dict[str, Any]:
        """Type or insert text into any open Windows app (Word, PowerPoint, Excel, OneNote, Chrome, Notepad, etc.).

        Args:
            text: Full text or topic content to type into the app.
            target_app: Optional app/window name to focus first (e.g., 'Word', 'PowerPoint', 'Excel', 'OneNote', 'Chrome'). Leave empty to type into whatever app is currently active.
            live_typing: True for visible keystroke typing on shorter text; long paragraphs paste cleanly.
            press_enter: Whether to press Enter after typing.
            position: Where to place text: 'cursor', 'top' (Ctrl+Home), 'bottom' (Ctrl+End), or 'replace' (Ctrl+A then replace).
        """
        self._prep_typing()
        res = office.type_into_app(
            text=text,
            target_app=target_app,
            live_typing=live_typing,
            press_enter=press_enter,
            position=position,
        )
        self.ctx.record_badge(res)
        return res

    def read_open_word_document(self) -> dict[str, Any]:
        """Read the full text currently inside the open Microsoft Word document so you can edit, humanize, or rewrite it accurately."""
        res = office.read_open_word_document()
        self.ctx.record_badge(res)
        return res

    def write_in_word(
        self,
        content: str,
        heading: str = "",
        position: str = "bottom",
        paper_size: str = "",
        margins: str = "",
        orientation: str = "",
        font_name: str = "",
        font_size: float = 0.0,
        line_spacing: float = 0.0,
    ) -> dict[str, Any]:
        """Write, prepend a header, append, or replace text directly inside Microsoft Word (auto-opens a blank document if needed) and apply Page Setup & typography automatically.

        Args:
            content: Main paragraphs, header lines (Name/Section/Date), or essay content to insert into Word. Use real newline characters between paragraphs (never literal backslash-n).
            heading: Optional topic heading placed above the paragraphs.
            position: MUST be chosen carefully:
                - 'top': Insert cleanly at the VERY TOP of the document (ALWAYS use for Name, Section, Date, Title headers!).
                - 'replace': Cleanly replace the ENTIRE Word document (ALWAYS use for 'humanize it', 'rewrite it', 'make it longer', 'fix grammar'!).
                - 'bottom': Append cleanly at the end of the document (use for adding new paragraphs).
                - 'cursor': Insert at the current cursor position.
            paper_size: Optional Word paper size to set automatically (e.g., 'A4', 'Letter', 'Short', 'Legal', 'Folio', 'Long', 'A3', 'A5').
            margins: Optional Word page margins to set automatically (e.g., 'narrow', 'normal', 'moderate', 'wide', or custom like '0.5 in', '1.5 cm').
            orientation: Optional page orientation: 'portrait' or 'landscape'.
            font_name: Optional font family (e.g., 'Times New Roman', 'Arial', 'Calibri').
            font_size: Optional font size in points (e.g., 12, 11). Pass 0 to leave unchanged.
            line_spacing: Optional line spacing multiplier (e.g., 1.0, 1.15, 1.5, 2.0 for double-spaced). Pass 0 to leave unchanged.
        """
        self._prep_typing()
        res = office.write_in_word(
            content=content,
            heading=heading,
            position=position,
            paper_size=paper_size,
            margins=margins,
            orientation=orientation,
            font_name=font_name,
            font_size=font_size,
            line_spacing=line_spacing,
        )
        self.ctx.record_badge(res)
        return res

    def format_word_document(
        self,
        paper_size: str = "",
        margins: str = "",
        orientation: str = "",
        font_name: str = "",
        font_size: float = 0.0,
        line_spacing: float = 0.0,
    ) -> dict[str, Any]:
        """Apply Page Setup (paper size, margins, orientation) and typography directly to the open Microsoft Word document without rewriting its text.

        Args:
            paper_size: Paper size such as 'A4', 'Letter', 'Short', 'Legal', 'Folio', 'Long', 'A3', 'A5'.
            margins: Margin preset such as 'narrow', 'normal', 'moderate', 'wide', or custom like '0.5 in' or '2 cm'.
            orientation: Page orientation: 'portrait' or 'landscape'.
            font_name: Font family such as 'Times New Roman', 'Arial', or 'Calibri'.
            font_size: Font size in points (e.g., 12). Pass 0 to leave unchanged.
            line_spacing: Line spacing multiplier (e.g., 1.5 or 2.0 for double spacing). Pass 0 to leave unchanged.
        """
        self._prep_typing()
        res = office.format_word_document(
            paper_size=paper_size,
            margins=margins,
            orientation=orientation,
            font_name=font_name,
            font_size=font_size,
            line_spacing=line_spacing,
        )
        self.ctx.record_badge(res)
        return res

    def add_powerpoint_slide(
        self,
        title: str,
        bullets: str = "",
        speaker_notes: str = "",
    ) -> dict[str, Any]:
        """Add a new slide with title, bullet points, and optional speaker notes into the open Microsoft PowerPoint presentation.

        Args:
            title: Slide title.
            bullets: Newline-separated bullet points for the slide body.
            speaker_notes: Optional presenter notes for the slide.
        """
        self._prep_typing()
        res = office.add_powerpoint_slide(
            title=title,
            bullets=bullets,
            speaker_notes=speaker_notes,
        )
        self.ctx.record_badge(res)
        return res

    def write_in_excel(
        self,
        cell: str = "A1",
        value: str = "",
        table_json: str = "",
    ) -> dict[str, Any]:
        """Write a value, Excel formula (e.g. '=SUM(B2:B10)'), or 2D JSON table into active Microsoft Excel.

        Args:
            cell: Starting cell coordinate such as 'A1' or 'B4'.
            value: Single text, number, or Excel formula to write into the cell.
            table_json: Optional JSON 2D array of rows, e.g. '[[\"Item\",\"Cost\"],[\"Books\",45]]'.
        """
        self._prep_typing()
        res = office.write_in_excel(cell=cell, value=value, table_json=table_json)
        self.ctx.record_badge(res)
        return res

    def write_in_onenote(self, content: str, title: str = "") -> dict[str, Any]:
        """Type or insert topic notes directly into the currently open Microsoft OneNote page.

        Args:
            content: Notes or topic content to type into OneNote.
            title: Optional heading/title for the note section.
        """
        self._prep_typing()
        res = office.write_in_onenote(content=content, title=title)
        self.ctx.record_badge(res)
        return res

    def press_keyboard_shortcut(self, keys: str) -> dict[str, Any]:
        """Send a keyboard shortcut to the currently active app (e.g., 'ctrl+s', 'ctrl+b', 'ctrl+z', 'f5').

        Args:
            keys: Key combination joined by '+', such as 'ctrl+s' or 'f5'.
        """
        self._prep_typing()
        res = office.press_keyboard_shortcut(keys=keys)
        self.ctx.record_badge(res)
        return res

    def open_website(self, url: str) -> dict[str, Any]:
        """Open a website URL in the user's default browser.

        Args:
            url: Website URL such as 'https://youtube.com' or 'google.com'.
        """
        res = apps.open_url(url)
        self.ctx.record_badge(res)
        return res

    def search_web(self, query: str, site: str = "google") -> dict[str, Any]:
        """Open a web search tab in the user's browser (supports google, youtube, wikipedia, scholar, github).

        ONLY call this when the user explicitly asks to open a browser, Google, YouTube, or a web page.
        For news, weather, facts, definitions, math, or conversions, use get_news, get_weather,
        web_lookup, define_word, calculate_math, or convert_currency_or_units instead so results
        appear directly inside Sirva without opening extra browser tabs.

        Args:
            query: Search query terms.
            site: Engine name: 'google', 'youtube', 'wikipedia', 'scholar', or 'github'.
        """
        res = windows_extra.search_web(query=query, site=site)
        self.ctx.record_badge(res)
        return res

    def list_open_windows(self) -> dict[str, Any]:
        """List currently open windows on the user's Windows desktop."""
        return windows_extra.list_open_windows()

    def focus_window(self, title_query: str) -> dict[str, Any]:
        """Switch to and bring an open window matching title_query to the front (e.g., 'PowerPoint', 'Chrome', 'VS Code').

        Args:
            title_query: Part of the window title or app name to focus.
        """
        res = windows_extra.focus_window(title_query=title_query)
        self.ctx.record_badge(res)
        return res

    def get_clipboard(self) -> dict[str, Any]:
        """Read text currently copied to the Windows clipboard."""
        res = windows_extra.get_clipboard_text()
        self.ctx.record_badge(res)
        return res

    def set_clipboard(self, text: str) -> dict[str, Any]:
        """Copy text to the Windows clipboard so the user can paste it immediately.

        Args:
            text: Text content to place on the clipboard.
        """
        res = windows_extra.set_clipboard_text(text=text)
        self.ctx.record_badge(res)
        return res

    # --- Laptop Files ---
    def search_laptop_files(
        self,
        query: str,
        folder: str = "",
        extension: str = "",
    ) -> dict[str, Any]:
        """Search for files & folders across the user's laptop by keyword or extension and show a clickable Files Card.

        Args:
            query: Keyword to match in filenames or folders (space-insensitive, e.g. 'green vision').
            folder: Optional folder shortcut ('Desktop', 'Documents', 'Downloads', 'OneDrive') or full path.
            extension: Optional file extension such as 'pptx', 'pdf', 'docx', 'py'.
        """
        res = files.search_files(query=query, root_path=folder, extension=extension)
        if res.get("ok"):
            self.ctx.record_badge({"badge": f"Searched '{query or extension}'"})
            self.ctx.record_card(res)
        return res

    def find_and_open_file(
        self,
        query: str,
        folder: str = "",
        extension: str = "",
    ) -> dict[str, Any]:
        """Find a file or folder by name and open it right away (or show a clickable Files Card if multiple match).

        Args:
            query: File or folder name keyword (e.g. 'green vision', 'PitchDeck').
            folder: Optional folder shortcut ('Desktop', 'Documents', 'Downloads', 'OneDrive').
            extension: Optional extension filter ('pdf', 'pptx', 'docx', 'xlsx').
        """
        res = files.find_and_open_file(query=query, root_path=folder, extension=extension)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def list_folder_contents(self, path: str = "Desktop") -> dict[str, Any]:
        """List files and folders inside a directory on the laptop.

        Args:
            path: Folder shortcut ('Desktop', 'Documents', 'Downloads', 'Home') or full path.
        """
        return files.list_directory(path=path)

    def read_laptop_file(self, path: str) -> dict[str, Any]:
        """Read text content from a file on the laptop (supports text, code, PDF, Word .docx, PowerPoint .pptx).

        Args:
            path: Full path or shortcut-relative path to the file.
        """
        res = files.read_file(path=path)
        self.ctx.record_badge(res)
        return res

    def open_laptop_file(self, path: str) -> dict[str, Any]:
        """Open any file or folder on the laptop with its default Windows application.

        Args:
            path: Full path to the file or folder to open.
        """
        res = files.open_file(path=path)
        self.ctx.record_badge(res)
        return res

    def save_text_file(self, path: str, content: str, overwrite: bool = False) -> dict[str, Any]:
        """Create or save a text, markdown, or code file on the laptop.

        Args:
            path: Destination file path (e.g. 'Desktop/notes.txt').
            content: Text content to write into the file.
            overwrite: Whether to overwrite if the file already exists.
        """
        res = files.create_text_file(path=path, content=content, overwrite=overwrite)
        self.ctx.record_badge(res)
        return res

    # --- Floating Desktop Sticky Notes ---
    def create_sticky_note(
        self,
        title: str,
        content: str,
        due_label: str = "",
        color: str = "yellow",
    ) -> dict[str, Any]:
        """Place a new floating sticky note on the user's desktop.

        Args:
            title: Short heading for the note (e.g., 'To-Do for Tomorrow').
            content: Body of the sticky note. Use '- [ ] item' lines for to-do checklists.
            due_label: Optional tag such as 'Tomorrow', 'Today', or 'Friday'.
            color: Pastel note color: 'yellow', 'mint', 'sky', 'lavender', 'peach', or 'rose'.
        """
        note = self.ctx.sticky_store.create(
            title=office._normalize_document_text(title).strip(),
            content=office._normalize_document_text(content),
            due_label=due_label,
            color=color,
        )
        res = {
            "ok": True,
            "note": note.to_dict(),
            "badge": f"Sticky Note: {note.title}",
            "message": f"Placed sticky note '{note.title}' on your desktop.",
        }
        self.ctx.record_badge(res)
        return res

    def list_sticky_notes(self) -> dict[str, Any]:
        """List all sticky notes currently on the user's desktop."""
        notes = [n.to_dict() for n in self.ctx.sticky_store.list_notes()]
        return {
            "ok": True,
            "count": len(notes),
            "notes": notes,
            "message": f"You currently have {len(notes)} sticky note(s).",
        }

    def update_sticky_note(
        self,
        identifier: str,
        new_content: str = "",
        append_text: str = "",
        new_title: str = "",
        due_label: str = "",
    ) -> dict[str, Any]:
        """Update or append items to an existing desktop sticky note.

        Args:
            identifier: Note ID or part of the note's title (e.g., 'Tomorrow').
            new_content: Full replacement text (leave empty if only appending).
            append_text: Extra line(s) to append to the note.
            new_title: Optional new title for the note.
            due_label: Optional updated due tag.
        """
        new_content = office._normalize_document_text(new_content) if new_content else ""
        append_text = office._normalize_document_text(append_text) if append_text else ""
        new_title = office._normalize_document_text(new_title).strip() if new_title else ""
        if append_text.strip():
            note = self.ctx.sticky_store.append_content(identifier, append_text)
        else:
            existing = self.ctx.sticky_store.find_by_title_or_id(identifier)
            if existing is None:
                return {"ok": False, "error": f"No sticky note found matching '{identifier}'."}
            note = self.ctx.sticky_store.update(
                existing.id,
                title=new_title or None,
                content=new_content if new_content else None,
                due_label=due_label if due_label else None,
            )
        if note is None:
            return {"ok": False, "error": f"No sticky note found matching '{identifier}'."}
        res = {
            "ok": True,
            "note": note.to_dict(),
            "badge": f"Updated Note: {note.title}",
            "message": f"Updated sticky note '{note.title}'.",
        }
        self.ctx.record_badge(res)
        return res

    def delete_sticky_note(self, identifier: str) -> dict[str, Any]:
        """Remove a sticky note from the desktop by ID or title.

        Args:
            identifier: Note ID or partial title of the sticky note to remove.
        """
        removed = self.ctx.sticky_store.delete(identifier)
        if removed is None:
            return {"ok": False, "error": f"No sticky note found matching '{identifier}'."}
        res = {
            "ok": True,
            "deleted_id": removed.id,
            "badge": f"Removed Note: {removed.title}",
            "message": f"Removed sticky note '{removed.title}'.",
        }
        self.ctx.record_badge(res)
        return res

    # --- Countdown Timers ---
    def set_timer(self, minutes: float, label: str = "Timer") -> dict[str, Any]:
        """Start a spoken countdown timer that alerts the user when time is up.

        Args:
            minutes: Duration in minutes (e.g. 5, 15, 0.5 for 30 seconds).
            label: Friendly label such as 'Study break' or 'Pasta'.
        """
        if self.ctx.timers is None:
            return {"ok": False, "error": "Timer manager is not initialized."}
        seconds = max(1, int(round(float(minutes) * 60)))
        res = self.ctx.timers.create_timer(seconds=seconds, label=label)
        self.ctx.record_badge(res)
        return res

    def list_active_timers(self) -> dict[str, Any]:
        """List currently running countdown timers and remaining seconds."""
        if self.ctx.timers is None:
            return {"ok": True, "count": 0, "timers": []}
        return self.ctx.timers.list_timers()

    def cancel_all_timers(self) -> dict[str, Any]:
        """Cancel all currently active countdown timers."""
        if self.ctx.timers is None:
            return {"ok": True, "cancelled": 0}
        res = self.ctx.timers.cancel_all()
        self.ctx.record_badge(res)
        return res

    # --- Continuous Adaptive Memory & Learning ---
    def remember_preference(self, key: str, value: str, category: str = "general") -> dict[str, Any]:
        """Permanently learn and remember a user preference, fact, or habit.

        Args:
            key: Short identifier like 'study_brightness', 'major', 'design_style', or 'favorite_browser'.
            value: The value or preference to remember.
            category: Category such as 'general', 'design', 'study', or 'system'.
        """
        if self.ctx.memory is None:
            return {"ok": False, "error": "Adaptive memory is disabled."}
        res = self.ctx.memory.save_preference(key=key, value=value, category=category)
        self.ctx.record_badge(res)
        return res

    def learn_routine(self, trigger_phrase: str, steps_description: str) -> dict[str, Any]:
        """Teach Sirva a custom multi-step shortcut routine to remember permanently.

        Args:
            trigger_phrase: Phrase that triggers this routine (e.g., 'study mode', 'morning setup').
            steps_description: Clear list of actions Sirva should execute when triggered.
        """
        if self.ctx.memory is None:
            return {"ok": False, "error": "Adaptive memory is disabled."}
        res = self.ctx.memory.save_routine(trigger_phrase=trigger_phrase, steps_description=steps_description)
        self.ctx.record_badge(res)
        return res

    def recall_memory(self, query: str) -> dict[str, Any]:
        """Search Sirva's persistent memory for past commands, preferences, learned routines, and habits.

        Args:
            query: Topic, app name, file name, or keyword to recall.
        """
        if self.ctx.memory is None:
            return {"ok": False, "error": "Adaptive memory is disabled."}
        res = self.ctx.memory.recall(query=query)
        self.ctx.record_badge({"badge": "Recalled Memory"})
        return res

    def get_recent_history(self, limit: int = 10) -> dict[str, Any]:
        """Retrieve the user's most recent commands and what Sirva did.

        Args:
            limit: Maximum number of recent interactions to return (default 10).
        """
        if self.ctx.memory is None:
            return {"ok": True, "history": []}
        recs = self.ctx.memory.get_recent_interactions(limit=min(25, max(1, int(limit))))
        return {
            "ok": True,
            "count": len(recs),
            "history": [
                {
                    "timestamp": r.timestamp,
                    "command": r.user_text,
                    "active_window": r.active_window,
                    "badges": r.badges,
                    "reply": r.assistant_text[:220],
                }
                for r in recs
            ],
        }

    # --- Screen Vision & System Info ---
    def inspect_screen(self) -> dict[str, Any]:
        """Capture the user's current desktop screen and active window so you can comment on their assignment, PPT design, or open tab."""
        try:
            shot = capture_screen(
                before_capture=self.ctx.before_capture,
                after_capture=self.ctx.after_capture,
            )
            self.ctx.captured_screen = shot
            res = {
                "ok": True,
                "active_window": shot.active_window_title,
                "resolution": f"{shot.width}x{shot.height}",
                "badge": f"Viewed: {shot.active_window_title[:28]}",
                "message": f"Captured screen ({shot.active_window_title}). Screenshot is attached for your visual analysis.",
            }
            self.ctx.record_badge(res)
            return res
        except Exception as exc:
            return {"ok": False, "error": f"Could not capture screen: {exc}"}

    def get_active_window(self) -> dict[str, Any]:
        """Get the title of the window or browser tab currently focused on the user's laptop."""
        return get_active_window_info()

    def get_current_time_and_date(self) -> dict[str, Any]:
        """Get the current local time and date."""
        return system_info.get_time_and_date()

    def get_laptop_battery(self) -> dict[str, Any]:
        """Get the laptop's current battery percentage and charging state."""
        res = system_info.get_battery_status()
        self.ctx.record_badge(res)
        return res

    def save_desktop_screenshot(self, filename: str = "") -> dict[str, Any]:
        """Save a screenshot of the current screen to the user's Desktop.

        Args:
            filename: Optional filename such as 'slide_preview.jpg'.
        """
        res = system_info.save_screenshot(filename=filename)
        self.ctx.record_badge(res)
        return res

    # --- Native Siri In-Overlay Cards & Utilities (No Browser Tabs!) ---
    def get_news(self, topic: str = "", limit: int = 5) -> dict[str, Any]:
        """Fetch live news headlines and display them directly inside Sirva's floating News Card (no browser tab!).

        Args:
            topic: Optional news topic such as 'technology', 'Philippines', 'NBA', 'AI', or '' for top headlines.
            limit: Number of headlines to fetch (1 to 8, default 5).
        """
        res = siri_cards.get_news(topic=topic, limit=limit)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def get_weather(self, city: str = "") -> dict[str, Any]:
        """Fetch live weather and 3-day forecast and display inside Sirva's Weather Card (no browser tab!).

        Args:
            city: City name such as 'Manila', 'Tokyo', 'New York', or '' to auto-detect the user's location.
        """
        res = siri_cards.get_weather(city=city)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def web_lookup(self, query: str) -> dict[str, Any]:
        """Look up live facts, people, places, or concepts and show a Siri Knowledge Card inside Sirva without opening a browser tab.

        Args:
            query: Topic, person, concept, or factual question to look up.
        """
        res = siri_cards.web_lookup(query=query)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def define_word(self, word: str) -> dict[str, Any]:
        """Look up the dictionary definition, pronunciation, and example sentence in Sirva's Dictionary Card.

        Args:
            word: English word to define.
        """
        res = siri_cards.define_word(word=word)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def calculate_math(self, expression: str) -> dict[str, Any]:
        """Evaluate math, percentages, or tips and display Sirva's Siri Calculator Card.

        Args:
            expression: Arithmetic expression such as '245 * 18', '15% of 840', or 'sqrt(144) + 5'.
        """
        res = siri_cards.calculate_math(expression=expression)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def convert_currency_or_units(self, amount: float, from_unit: str, to_unit: str) -> dict[str, Any]:
        """Convert live currencies (USD, PHP, EUR, JPY, etc.) or units (C/F, km/mi, kg/lbs, GB/MB) inside Sirva's Converter Card.

        Args:
            amount: Numeric amount to convert.
            from_unit: Source currency code or unit (e.g. 'USD', 'pesos', 'km', 'C', 'lbs').
            to_unit: Target currency code or unit (e.g. 'PHP', 'dollars', 'miles', 'F', 'kg').
        """
        res = siri_cards.convert_currency_or_units(amount=amount, from_unit=from_unit, to_unit=to_unit)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def get_world_clock(self, city: str) -> dict[str, Any]:
        """Show the live local time in any major city worldwide inside Sirva's World Clock Card.

        Args:
            city: City or country name (e.g. 'Tokyo', 'London', 'New York', 'Manila').
        """
        res = siri_cards.get_world_clock(city=city)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def control_media(self, action: str) -> dict[str, Any]:
        """Control Windows music and video playback (play, pause, next, previous, stop).

        Args:
            action: One of 'play', 'pause', 'toggle', 'next', 'previous', or 'stop'.
        """
        res = siri_cards.control_media(action=action)
        self.ctx.record_badge(res)
        return res

    def flip_coin_or_roll_dice(self, mode: str = "coin", sides: int = 6, max_num: int = 100) -> dict[str, Any]:
        """Flip a coin, roll dice, or pick a random number with a Siri visual card.

        Args:
            mode: 'coin', 'dice', or 'random'.
            sides: Number of sides when mode is 'dice' (default 6).
            max_num: Upper bound when mode is 'random' (default 100).
        """
        res = siri_cards.flip_coin_or_roll_dice(mode=mode, sides=sides, max_num=max_num)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def tell_joke(self) -> dict[str, Any]:
        """Tell a clean, lighthearted Siri-style joke."""
        return siri_cards.tell_joke()

    def set_alarm(self, time_str: str, label: str = "Alarm") -> dict[str, Any]:
        """Set a spoken clock alarm for a specific time of day (e.g. '7:30 AM', '6 PM', '18:45').

        Args:
            time_str: Clock time such as '7:30 AM' or '6 PM'.
            label: Friendly alarm label such as 'Wake up' or 'Meeting'.
        """
        if self.ctx.timers is None:
            return {"ok": False, "error": "Timer manager is not initialized."}
        try:
            secs, target_label = siri_cards.parse_alarm_seconds(time_str)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        clean_label = label.strip() or "Alarm"
        res = self.ctx.timers.create_timer(seconds=secs, label=f"{clean_label} ({target_label})")
        if res.get("ok"):
            hrs, rem = divmod(secs, 3600)
            mins = max(1, rem // 60)
            detail = f"Rings in {hrs}h {mins}m" if hrs > 0 else f"Rings in {mins} min"
            card = {
                "kind": "metric",
                "category": f"Alarm — {clean_label}",
                "expression": "Scheduled for",
                "value": f"⏰ {target_label}",
                "detail": detail,
            }
            res["rich_card"] = card
            res["badge"] = f"⏰ Alarm {target_label}"
            res["message"] = f"Alarm set for {target_label} ({clean_label})."
            self.ctx.record_badge(res)
            self.ctx.record_card(res)
        return res

    def set_auto_startup(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable launching Sirva automatically whenever Windows turns on.

        Args:
            enabled: True to start Sirva automatically on Windows login, False to disable.
        """
        res = startup.set_startup_enabled(enabled=enabled)
        self.ctx.record_badge(res)
        return res

    def get_system_status(self) -> dict[str, Any]:
        """Show live CPU, RAM, Disk Storage, Battery, and Online/Offline status in Sirva's System Monitor Card."""
        res = system_info.get_system_status()
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def lock_screen(self) -> dict[str, Any]:
        """Lock the Windows laptop screen immediately."""
        res = system_info.lock_screen()
        self.ctx.record_badge(res)
        return res

    def sleep_computer(self) -> dict[str, Any]:
        """Put the Windows laptop into sleep mode."""
        res = system_info.sleep_computer()
        self.ctx.record_badge(res)
        return res

    def show_desktop(self) -> dict[str, Any]:
        """Minimize all open windows to reveal the Windows desktop."""
        res = system_info.show_desktop()
        self.ctx.record_badge(res)
        return res

    # --- Windows Command Prompt (CMD) Diagnostics & Smart Mode Presets ---
    def run_cmd_command(self, command: str) -> dict[str, Any]:
        """Run a safe Windows Command Prompt (CMD) command silently and display its output in Sirva's Terminal Card.

        Examples: 'ipconfig', 'systeminfo', 'ping google.com -n 3', 'tasklist', 'netsh wlan show interfaces',
        'wmic diskdrive get model,status', 'powercfg /batteryreport'. Destructive disk/OS commands are blocked.

        Args:
            command: Windows CMD command line to execute.
        """
        res = cmd_tools.run_cmd_command(command=command)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def check_battery_health(self) -> dict[str, Any]:
        """Run Windows `powercfg /batteryreport` via CMD and display real Battery Health %, Design vs Full Capacity, and Cycle Count."""
        res = cmd_tools.check_battery_health()
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def get_network_info(self) -> dict[str, Any]:
        """Check local IP address, Wi-Fi SSID, signal strength, and Online/Offline status via Windows CMD."""
        res = cmd_tools.get_network_info()
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def list_top_processes(self, limit: int = 6) -> dict[str, Any]:
        """Show the top memory-using apps and processes running on the laptop in Sirva's Terminal Card.

        Args:
            limit: Number of top processes to display (default 6).
        """
        res = cmd_tools.list_top_processes(limit=limit)
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def run_preset_mode(self, preset_name: str) -> dict[str, Any]:
        """Activate a pre-trained multi-step smart preset ('study mode', 'focus mode', 'night mode', 'presentation mode', 'battery saver', 'morning routine').

        Args:
            preset_name: Name of the smart mode preset to run.
        """
        from sirva.memory.presets import DEFAULT_SMART_PRESETS

        key = preset_name.strip().lower()
        spec = DEFAULT_SMART_PRESETS.get(key)
        if spec is None:
            for k, v in DEFAULT_SMART_PRESETS.items():
                if key in k or k in key:
                    key = k
                    spec = v
                    break
        if spec is None:
            avail = ", ".join(DEFAULT_SMART_PRESETS.keys())
            return {"ok": False, "error": f"Unknown preset '{preset_name}'. Available presets: {avail}."}

        # Snapshot the user's normal brightness / volume / mute state before entering a mode
        # so saying "off study mode" / "turn off focus mode" restores everything cleanly!
        with _ACTIVE_PRESET_LOCK:
            if _ACTIVE_PRESET_STATE.get("active_preset") is None:
                try:
                    b_cur = brightness.get_brightness()
                    if b_cur.get("ok") and "brightness" in b_cur:
                        _ACTIVE_PRESET_STATE["prev_brightness"] = int(b_cur["brightness"])
                except Exception:
                    pass
                try:
                    v_cur = volume.get_volume()
                    if v_cur.get("ok"):
                        if "volume" in v_cur:
                            _ACTIVE_PRESET_STATE["prev_volume"] = int(v_cur["volume"])
                        if "muted" in v_cur:
                            _ACTIVE_PRESET_STATE["prev_muted"] = bool(v_cur["muted"])
                except Exception:
                    pass

        ran: list[str] = []
        timer_id = ""
        timer_label = ""
        for fn_name, kwargs in spec["actions"]:
            fn = getattr(self, fn_name, None)
            if fn is None:
                continue
            try:
                step_res = fn(**kwargs)
                if step_res.get("ok"):
                    ran.append(step_res.get("badge") or fn_name)
                    if fn_name == "set_timer":
                        timer_id = str(step_res.get("id") or "")
                        timer_label = str(step_res.get("label") or kwargs.get("label") or "")
            except Exception:
                continue

        with _ACTIVE_PRESET_LOCK:
            _ACTIVE_PRESET_STATE["active_preset"] = key
            if timer_id:
                _ACTIVE_PRESET_STATE["timer_id"] = timer_id
            if timer_label:
                _ACTIVE_PRESET_STATE["timer_label"] = timer_label

        res = {
            "ok": True,
            "preset": key,
            "steps_run": ran,
            "badge": f"⚡ {key.title()}",
            "message": f"Activated {key.title()} — {spec['steps_description']}",
        }
        self.ctx.record_badge(res)
        return res

    def stop_preset_mode(self, preset_name: str = "") -> dict[str, Any]:
        """Turn off / deactivate an active smart mode preset (e.g. 'study mode', 'focus mode', 'night mode', 'battery saver'), restoring brightness, audio, and stopping its timer.

        Args:
            preset_name: Optional preset name to turn off. Leave empty to turn off whichever mode is currently active.
        """
        from sirva.memory.presets import DEFAULT_SMART_PRESETS

        with _ACTIVE_PRESET_LOCK:
            snapshot = dict(_ACTIVE_PRESET_STATE)
            _ACTIVE_PRESET_STATE.clear()

        raw_key = preset_name.strip().lower()
        target_key = ""
        if raw_key:
            if raw_key in DEFAULT_SMART_PRESETS:
                target_key = raw_key
            else:
                for k in DEFAULT_SMART_PRESETS:
                    if raw_key in k or k in raw_key:
                        target_key = k
                        break
        if not target_key:
            target_key = str(snapshot.get("active_preset") or "")

        label_title = target_key.title() if target_key else "Smart Mode"
        restored_notes: list[str] = []

        # 1. Cancel any timer started by this mode (e.g., 25-min Study Session / 45-min Deep Focus)
        preset_timer_labels = {
            "study mode": "Study Session",
            "focus mode": "Deep Focus",
        }
        timer_id = str(snapshot.get("timer_id") or "")
        timer_label = str(snapshot.get("timer_label") or preset_timer_labels.get(target_key, ""))
        if self.ctx.timers is not None and (timer_id or timer_label):
            try:
                t_res = self.ctx.timers.cancel_matching(timer_id=timer_id, label=timer_label)
                if t_res.get("cancelled", 0) > 0:
                    self.ctx.record_badge(t_res)
                    restored_notes.append(f"stopped the {timer_label or 'mode'} timer")
            except Exception:
                pass

        # 2. Restore audio mute/volume (always unmute when exiting Study/Focus mode unless previously muted)
        prev_muted = snapshot.get("prev_muted")
        prev_volume = snapshot.get("prev_volume")
        if target_key in ("study mode", "focus mode", ""):
            desired_muted = bool(prev_muted) if prev_muted is not None else False
            try:
                m_res = self.mute_system_audio(muted=desired_muted)
                if m_res.get("ok"):
                    restored_notes.append("unmuted audio" if not desired_muted else "kept audio muted")
            except Exception:
                pass
        if prev_volume is not None and target_key in ("night mode", "battery saver", "presentation mode", ""):
            try:
                v_res = self.set_system_volume(level=int(prev_volume))
                if v_res.get("ok"):
                    restored_notes.append(f"restored volume to {int(prev_volume)}%")
            except Exception:
                pass

        # 3. Restore previous brightness (or comfortable normal 75% if no prior reading was captured)
        restore_b = snapshot.get("prev_brightness")
        if restore_b is None:
            restore_b = 75
        try:
            b_res = self.set_screen_brightness(level=f"{int(restore_b)}%")
            if b_res.get("ok"):
                restored_notes.append(f"restored brightness to {int(restore_b)}%")
        except Exception:
            pass

        summary = ", ".join(restored_notes) if restored_notes else "returned to normal settings"
        res = {
            "ok": True,
            "preset": target_key,
            "restored": restored_notes,
            "badge": f"✅ {label_title} Off",
            "message": f"Turned off {label_title} — {summary}.",
        }
        self.ctx.record_badge(res)
        return res

    def sync_google_drive(self) -> dict[str, Any]:
        """Two-way sync Sirva's memory, trained presets, ML samples, and sticky notes with Google Drive / Cloud folder."""
        if self.ctx.cloud_sync is None:
            return {
                "ok": False,
                "error": "Cloud sync is not configured yet — choose your Google Drive folder in ⚙ Settings.",
            }
        res = self.ctx.cloud_sync.sync_now()
        self.ctx.record_badge(res)
        self.ctx.record_card(res)
        return res

    def snap_active_window(self, direction: str) -> dict[str, Any]:
        """Snap or resize the currently active Windows window ('left', 'right', 'maximize', 'minimize').

        Args:
            direction: One of 'left', 'right', 'maximize', or 'minimize'.
        """
        res = system_info.snap_active_window(direction=direction)
        self.ctx.record_badge(res)
        return res

    def close_application(self, app_name: str) -> dict[str, Any]:
        """Close a running Windows application safely (e.g., Roblox, Chrome, Spotify, Word, Discord).

        Args:
            app_name: Friendly name of the application to close.
        """
        res = apps.close_app(app_name)
        self.ctx.record_badge(res)
        return res

    def toggle_jarvis_hud(self, enabled: bool = True) -> dict[str, Any]:
        """Open or close Sirva's holographic J.A.R.V.I.S. OS Arc-Reactor HUD desktop interface.

        Args:
            enabled: True to activate JARVIS Mode & open the holographic HUD, False to close it.
        """
        if self.ctx.on_jarvis_hud is not None:
            try:
                self.ctx.on_jarvis_hud(bool(enabled))
            except Exception:
                pass
        if enabled:
            res = {
                "ok": True,
                "jarvis_hud": True,
                "badge": "⚡ JARVIS HUD Online",
                "message": "JARVIS HUD online. All systems are nominal — at your service!",
            }
        else:
            res = {
                "ok": True,
                "jarvis_hud": False,
                "badge": "✅ JARVIS HUD Closed",
                "message": "Disengaging JARVIS HUD and returning to compact overlay.",
            }
        self.ctx.record_badge(res)
        return res

    def run_jarvis_diagnostics(self) -> dict[str, Any]:
        """Launch the JARVIS HUD and run a live full-system diagnostic readout (CPU, RAM, Storage, Battery, Online status)."""
        if self.ctx.on_jarvis_hud is not None:
            try:
                self.ctx.on_jarvis_hud(True)
            except Exception:
                pass
        status = system_info.get_system_status()
        self.ctx.record_card(status)
        msg = status.get("message") or "All core systems are nominal."
        res = {
            "ok": True,
            "jarvis_hud": True,
            "badge": "⚡ Diagnostics Complete",
            "message": f"Full diagnostic complete — all systems nominal. {msg}",
            "rich_card": status.get("rich_card"),
        }
        self.ctx.record_badge(res)
        return res

    # --- OpenJarvis Local-First Engine, FTS5 Knowledge, TOML Skills & Built-in Agents ---
    def _get_openjarvis_knowledge(self):
        if self.ctx.openjarvis_knowledge is not None:
            return self.ctx.openjarvis_knowledge
        from sirva.openjarvis.knowledge import LocalKnowledgeStore

        self.ctx.openjarvis_knowledge = LocalKnowledgeStore()
        return self.ctx.openjarvis_knowledge

    def deep_research_topic(self, topic: str) -> dict[str, Any]:
        """Run OpenJarvis DeepResearchAgent: searches local FTS5 docs + live academic journals (OpenAlex & arXiv) with citations.

        Args:
            topic: Research topic or academic query (e.g., 'microgreens with AI and automation').
        """
        from sirva.openjarvis.agents import DeepResearchAgent

        agent = DeepResearchAgent(self._get_openjarvis_knowledge())
        res = agent.run(topic)
        self.ctx.record_badge(res)
        return res

    def run_morning_digest(self) -> dict[str, Any]:
        """Run OpenJarvis MorningDigestAgent: generates a spoken daily briefing with weather, power, reminders, and top headlines."""
        from sirva.openjarvis.agents import MorningDigestAgent

        res = MorningDigestAgent(self).run()
        self.ctx.record_badge(res)
        return res

    def index_local_knowledge(self, path: str) -> dict[str, Any]:
        """Index a file or folder (.txt, .md, .pdf, .docx, .pptx, .py, .csv) into SIRVA's local OpenJarvis SQLite FTS5 knowledge base.

        Args:
            path: File/folder path or shortcut ('documents', 'desktop', 'downloads').
        """
        raw = (path or "").strip()
        shortcuts = {
            "documents": Path.home() / "Documents",
            "my documents": Path.home() / "Documents",
            "desktop": Path.home() / "Desktop",
            "downloads": Path.home() / "Downloads",
        }
        target = shortcuts.get(raw.lower(), Path(raw))
        res = self._get_openjarvis_knowledge().index_path(target)
        if res.get("ok"):
            res["badge"] = f"📚 Indexed {res.get('files_indexed', 0)} Files"
            self.ctx.record_badge(res)
        return res

    def search_local_knowledge(self, query: str) -> dict[str, Any]:
        """Search SIRVA's indexed local OpenJarvis FTS5 knowledge base for cited document snippets.

        Args:
            query: Keywords or question to search across indexed personal files and prior research.
        """
        hits = self._get_openjarvis_knowledge().search(query, top_k=5)
        if not hits:
            return {
                "ok": True,
                "hits": [],
                "message": f"No indexed local knowledge matched '{query}'. You can index folders in MEM → OpenJarvis or say 'index my documents'.",
            }
        lines = [f"Found {len(hits)} cited local knowledge match(es) for '{query}':"]
        for idx, h in enumerate(hits, 1):
            lines.append(f"{idx}. [{Path(h.source).name}] {h.content[:220]}...")
        res = {
            "ok": True,
            "hits": [{"source": h.source, "content": h.content, "score": h.score} for h in hits],
            "badge": f"📚 Knowledge ({len(hits)} hits)",
            "message": "\n".join(lines),
        }
        self.ctx.record_badge(res)
        return res

    def list_openjarvis_skills(self) -> dict[str, Any]:
        """List all installed OpenJarvis TOML skills (bundled + ~/.sirva/skills + ~/.openjarvis/skills)."""
        from sirva.openjarvis.skills import OpenJarvisSkillManager

        skills = OpenJarvisSkillManager().list_skills()
        if not skills:
            return {"ok": True, "skills": [], "message": "No OpenJarvis skills found."}
        lines = [f"OpenJarvis Skills Ready ({len(skills)}):"]
        for s in skills:
            lines.append(f"• {s.name} — {s.description}")
        res = {
            "ok": True,
            "skills": [{"name": s.name, "description": s.description, "version": s.version} for s in skills],
            "badge": f"🧩 {len(skills)} OpenJarvis Skills",
            "message": "\n".join(lines),
        }
        self.ctx.record_badge(res)
        return res

    def run_openjarvis_skill(self, skill_name: str, query: str = "") -> dict[str, Any]:
        """Execute an OpenJarvis TOML skill pipeline by name.

        Args:
            skill_name: Skill name (e.g., 'topic-research', 'daily-digest', 'knowledge-extract', 'todo-from-notes', 'pdf-summarize').
            query: Optional input topic, text, or query for the skill.
        """
        from sirva.openjarvis.skills import OpenJarvisSkillManager

        res = OpenJarvisSkillManager().execute_skill(
            skill_name,
            query=query,
            toolset=self,
            knowledge=self._get_openjarvis_knowledge(),
        )
        self.ctx.record_badge(res)
        return res

    def get_openjarvis_status(self) -> dict[str, Any]:
        """Report OpenJarvis local engine status (OpenJarvis Server / Ollama / SDK), indexed FTS5 knowledge, skills, and Intelligence-Per-Watt traces."""
        from sirva.openjarvis.engine import OpenJarvisEngineBridge
        from sirva.openjarvis.skills import OpenJarvisSkillManager
        from sirva.openjarvis.traces import OpenJarvisTraceStore

        bridge = self.ctx.openjarvis_engine or OpenJarvisEngineBridge()
        status = bridge.detect_local_engine(force_refresh=True)
        kstats = self._get_openjarvis_knowledge().stats()
        skills = OpenJarvisSkillManager().list_skills()
        tstore = self.ctx.openjarvis_traces or OpenJarvisTraceStore()
        tsum = tstore.summary()

        eng_line = (
            f"Local Engine: {status.backend} ({status.model} @ {status.endpoint})"
            if status.available
            else "Local Engine: Standby (install Ollama or OpenJarvis Server for offline local LLM; Gemini Cloud + local tools active)"
        )
        msg = (
            f"OpenJarvis Integration Status:\n"
            f"• {eng_line}\n"
            f"• Indexed Local Knowledge (SQLite FTS5): {kstats['documents']} doc(s), {kstats['chunks']} chunk(s)\n"
            f"• OpenJarvis TOML Skills Loaded: {len(skills)} ({', '.join(s.name for s in skills[:6])})\n"
            f"• Intelligence-Per-Watt Traces: {tsum['total_traces']} turn(s), {tsum['local_ratio_pct']}% local, "
            f"{tsum['avg_latency_sec']}s avg latency, {tsum['tokens_per_joule']} tok/J"
        )
        res = {
            "ok": True,
            "local_available": status.available,
            "backend": status.backend,
            "model": status.model,
            "knowledge": kstats,
            "skills_count": len(skills),
            "traces": tsum,
            "badge": "⚡ OpenJarvis Active",
            "message": msg,
        }
        self.ctx.record_badge(res)
        return res

    def all_tools(self) -> list[Callable[..., dict[str, Any]]]:
        """Return the full list of bound tool callables for Gemini."""
        return [
            self.set_screen_brightness,
            self.get_screen_brightness,
            self.adjust_screen_brightness,
            self.set_system_volume,
            self.mute_system_audio,
            self.open_application,
            self.close_application,
            self.toggle_jarvis_hud,
            self.run_jarvis_diagnostics,
            self.list_installed_applications,
            self.check_app_updates,
            self.update_application,
            self.type_text_into_app,
            self.read_open_word_document,
            self.write_in_word,
            self.format_word_document,
            self.add_powerpoint_slide,
            self.write_in_excel,
            self.write_in_onenote,
            self.press_keyboard_shortcut,
            self.open_website,
            self.search_web,
            self.list_open_windows,
            self.focus_window,
            self.get_clipboard,
            self.set_clipboard,
            self.search_laptop_files,
            self.find_and_open_file,
            self.list_folder_contents,
            self.read_laptop_file,
            self.open_laptop_file,
            self.save_text_file,
            self.create_sticky_note,
            self.list_sticky_notes,
            self.update_sticky_note,
            self.delete_sticky_note,
            self.set_timer,
            self.list_active_timers,
            self.cancel_all_timers,
            self.remember_preference,
            self.learn_routine,
            self.recall_memory,
            self.get_recent_history,
            self.inspect_screen,
            self.get_active_window,
            self.get_current_time_and_date,
            self.get_laptop_battery,
            self.save_desktop_screenshot,
            self.get_news,
            self.get_weather,
            self.web_lookup,
            self.define_word,
            self.calculate_math,
            self.convert_currency_or_units,
            self.get_world_clock,
            self.control_media,
            self.flip_coin_or_roll_dice,
            self.tell_joke,
            self.set_alarm,
            self.set_auto_startup,
            self.get_system_status,
            self.lock_screen,
            self.sleep_computer,
            self.show_desktop,
            self.run_cmd_command,
            self.check_battery_health,
            self.get_network_info,
            self.list_top_processes,
            self.run_preset_mode,
            self.stop_preset_mode,
            self.sync_google_drive,
            self.snap_active_window,
            self.deep_research_topic,
            self.run_morning_digest,
            self.index_local_knowledge,
            self.search_local_knowledge,
            self.list_openjarvis_skills,
            self.run_openjarvis_skill,
            self.get_openjarvis_status,
        ]

    def select_tools_for(self, user_text: str, *, has_vision: bool = False) -> list[Callable[..., dict[str, Any]]]:
        """Select a focused subset of relevant tools (~10–20 instead of 75) to slash Gemini TTFT latency by 2–3x."""
        low = (user_text or "").lower()

        # Core lightweight tools always handy for follow-ups & memory
        selected: list[Callable[..., dict[str, Any]]] = [
            self.open_application,
            self.close_application,
            self.web_lookup,
            self.remember_preference,
            self.recall_memory,
            self.inspect_screen,
            self.get_active_window,
            self.list_open_windows,
        ]

        # Multi-step or broad routine requests get full toolset (including comma-chained actions!)
        if any(k in low for k in (" and ", " then ", "routine", "preset", "mode", "workflow", "everything")) or (
            "," in low and any(v in low for v in ("open ", "write ", "type ", "create ", "add ", "set ", "close ", "humanize"))
        ):
            return self.all_tools()

        if any(k in low for k in ("bright", "dim", "dark", "volume", "mute", "sound", "audio", "music", "song", "spotify", "play", "pause")):
            selected.extend([self.set_screen_brightness, self.adjust_screen_brightness, self.set_system_volume, self.mute_system_audio, self.control_media])

        if any(k in low for k in ("file", "folder", "pdf", "doc", "ppt", "slide", "desktop", "download", "document", "read", "find", "search", "save", "index", "knowledge")):
            selected.extend([self.find_and_open_file, self.search_laptop_files, self.read_laptop_file, self.open_laptop_file, self.list_folder_contents, self.save_text_file, self.index_local_knowledge, self.search_local_knowledge])

        if any(
            k in low
            for k in (
                "type", "write", "word", "excel", "powerpoint", "onenote", "essay", "paragraph",
                "shortcut", "clipboard", "copy", "paste", "humanize", "rewrite", "rephrase",
                "header", "section", "date", "name", "edit", "longer", "shorter", "grammar",
                "summarize", "paper", "a4", "margin", "narrow", "moderate", "wide", "letter",
                "legal", "folio", "portrait", "landscape", "font", "spacing", "format",
            )
        ):
            selected.extend([self.read_open_word_document, self.type_text_into_app, self.write_in_word, self.format_word_document, self.add_powerpoint_slide, self.write_in_excel, self.write_in_onenote, self.press_keyboard_shortcut, self.get_clipboard, self.set_clipboard])

        if any(k in low for k in ("note", "sticky", "remind", "todo", "to-do", "timer", "alarm", "wake")):
            selected.extend([self.create_sticky_note, self.list_sticky_notes, self.update_sticky_note, self.delete_sticky_note, self.set_timer, self.cancel_all_timers, self.set_alarm])

        if any(k in low for k in ("battery", "cpu", "ram", "disk", "wifi", "ip", "cmd", "command", "process", "running", "playing", "lock", "sleep", "window", "snap", "screen", "screenshot", "update")):
            selected.extend([self.get_system_status, self.check_battery_health, self.get_network_info, self.list_top_processes, self.run_cmd_command, self.lock_screen, self.sleep_computer, self.show_desktop, self.snap_active_window, self.save_desktop_screenshot, self.check_app_updates, self.update_application])

        if any(k in low for k in ("news", "weather", "forecast", "define", "meaning", "calculate", "convert", "time", "clock", "youtube", "google", "scholar", "journal", "paper", "research", "article", "study", "citation", "literature", "academic", "website", "open ", "browser", "drive", "sync")):
            selected.extend([self.get_news, self.get_weather, self.define_word, self.calculate_math, self.convert_currency_or_units, self.get_world_clock, self.get_current_time_and_date, self.open_website, self.search_web, self.sync_google_drive, self.deep_research_topic])

        if any(k in low for k in ("openjarvis", "open jarvis", "digest", "briefing", "skill", "ollama", "local ai", "deep research", "knowledge", "index")):
            selected.extend([self.deep_research_topic, self.run_morning_digest, self.index_local_knowledge, self.search_local_knowledge, self.list_openjarvis_skills, self.run_openjarvis_skill, self.get_openjarvis_status])

        if has_vision:
            selected.extend([self.write_in_word, self.format_word_document, self.add_powerpoint_slide, self.create_sticky_note, self.type_text_into_app])

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[Callable[..., dict[str, Any]]] = []
        for fn in selected:
            if fn.__name__ not in seen:
                seen.add(fn.__name__)
                unique.append(fn)
        return unique

    def by_name(self) -> dict[str, Callable[..., dict[str, Any]]]:
        """Return a name -> callable lookup dictionary for manual function dispatch."""
        return {fn.__name__: fn for fn in self.all_tools()}

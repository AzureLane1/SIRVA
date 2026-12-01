"""Unified tool registry wiring Tuffy's laptop tools to Gemini function calling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from tuffy.tools import apps, brightness, files, system_info, volume
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.tools.vision import ScreenCapture, capture_screen, get_active_window_info


@dataclass
class ToolExecutionContext:
    """Shared context passed to tools during a single user turn."""

    sticky_store: StickyNoteStore
    before_capture: Callable[[], None] | None = None
    after_capture: Callable[[], None] | None = None
    badges: list[str] = field(default_factory=list)
    captured_screen: ScreenCapture | None = None

    def record_badge(self, result: dict[str, Any]) -> None:
        badge = result.get("badge")
        if isinstance(badge, str) and badge and badge not in self.badges:
            self.badges.append(badge)


class TuffyToolset:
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

    # --- Apps & Browser ---
    def open_application(self, app_name: str) -> dict[str, Any]:
        """Open an application installed on the laptop (e.g., PowerPoint, Chrome, VS Code, Spotify, Word, Calculator).

        Args:
            app_name: Friendly name of the application to open.
        """
        res = apps.open_app(app_name)
        self.ctx.record_badge(res)
        return res

    def list_installed_applications(self, filter_text: str = "") -> dict[str, Any]:
        """List installed Windows Start Menu apps, optionally filtered by keyword.

        Args:
            filter_text: Optional partial app name to filter results.
        """
        return apps.list_installed_apps(filter_text=filter_text)

    def open_website(self, url: str) -> dict[str, Any]:
        """Open a website URL in the user's default browser.

        Args:
            url: Website URL such as 'https://youtube.com' or 'google.com'.
        """
        res = apps.open_url(url)
        self.ctx.record_badge(res)
        return res

    # --- Laptop Files ---
    def search_laptop_files(
        self,
        query: str,
        folder: str = "",
        extension: str = "",
    ) -> dict[str, Any]:
        """Search for files across the user's laptop by filename keyword or extension.

        Args:
            query: Substring to match in filenames (can be empty if filtering by extension).
            folder: Optional folder shortcut ('Desktop', 'Documents', 'Downloads') or drive/path (e.g. 'C:\\Users').
            extension: Optional file extension such as 'pptx', 'pdf', 'docx', 'py'.
        """
        res = files.search_files(query=query, root_path=folder, extension=extension)
        if res.get("ok"):
            self.ctx.record_badge({"badge": f"Searched '{query or extension}'"})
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
            title=title,
            content=content,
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

    def all_tools(self) -> list[Callable[..., dict[str, Any]]]:
        """Return the full list of bound tool callables for Gemini."""
        return [
            self.set_screen_brightness,
            self.get_screen_brightness,
            self.adjust_screen_brightness,
            self.set_system_volume,
            self.mute_system_audio,
            self.open_application,
            self.list_installed_applications,
            self.open_website,
            self.search_laptop_files,
            self.list_folder_contents,
            self.read_laptop_file,
            self.open_laptop_file,
            self.save_text_file,
            self.create_sticky_note,
            self.list_sticky_notes,
            self.update_sticky_note,
            self.delete_sticky_note,
            self.inspect_screen,
            self.get_active_window,
            self.get_current_time_and_date,
            self.get_laptop_battery,
            self.save_desktop_screenshot,
        ]

    def by_name(self) -> dict[str, Callable[..., dict[str, Any]]]:
        """Return a name -> callable lookup dictionary for manual function dispatch."""
        return {fn.__name__: fn for fn in self.all_tools()}

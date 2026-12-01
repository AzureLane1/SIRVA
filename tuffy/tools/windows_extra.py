"""Power desktop tools for complex multi-step commands: clipboard, web search, and window switching."""

from __future__ import annotations

import platform
import subprocess
import urllib.parse
import webbrowser
from typing import Any


SEARCH_ENGINES: dict[str, str] = {
    "google": "https://www.google.com/search?q={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "scholar": "https://scholar.google.com/scholar?q={q}",
    "github": "https://github.com/search?q={q}",
}


def search_web(query: str, site: str = "google") -> dict[str, Any]:
    """Open a web search in the default browser (google, youtube, wikipedia, scholar, github)."""
    cleaned = query.strip()
    if not cleaned:
        return {"ok": False, "error": "Search query cannot be empty."}
    engine = site.strip().lower() or "google"
    template = SEARCH_ENGINES.get(engine, SEARCH_ENGINES["google"])
    url = template.format(q=urllib.parse.quote_plus(cleaned))
    try:
        webbrowser.open(url)
        return {
            "ok": True,
            "url": url,
            "engine": engine,
            "badge": f"Searched {engine.title()}",
            "message": f"Opened {engine.title()} search for '{cleaned}'.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not open search: {exc}"}


def get_clipboard_text() -> dict[str, Any]:
    """Read the current plain-text content from the Windows clipboard."""
    if platform.system() == "Windows":
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            text = res.stdout or ""
            return {
                "ok": True,
                "text": text[:12000],
                "length": len(text),
                "badge": "Read Clipboard",
                "message": f"Read {len(text)} characters from clipboard." if text else "Clipboard is empty.",
            }
        except Exception as exc:
            return {"ok": False, "error": f"Could not read clipboard: {exc}"}
    return {"ok": False, "error": "Clipboard reading is configured for Windows."}


def set_clipboard_text(text: str) -> dict[str, Any]:
    """Copy text onto the Windows clipboard so the user can paste it anywhere."""
    if platform.system() == "Windows":
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
                input=text,
                text=True,
                timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=True,
            )
            return {
                "ok": True,
                "length": len(text),
                "badge": "Copied to Clipboard",
                "message": "Copied text to your clipboard.",
            }
        except Exception as exc:
            return {"ok": False, "error": f"Could not write to clipboard: {exc}"}
    return {"ok": False, "error": "Clipboard writing is configured for Windows."}


def list_open_windows() -> dict[str, Any]:
    """List currently open visible windows on the Windows desktop."""
    if platform.system() != "Windows":
        return {"ok": True, "windows": [], "message": "Window listing is only available on Windows."}
    try:
        import ctypes

        user32 = ctypes.windll.user32
        titles: list[str] = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def _enum_cb(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value.strip()
                    if title and title not in ("Program Manager", "Tuffy"):
                        titles.append(title)
            return True

        user32.EnumWindows(_enum_cb, 0)
        return {
            "ok": True,
            "count": len(titles),
            "windows": titles[:30],
            "message": f"Found {len(titles)} open window(s).",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not list open windows: {exc}"}


def focus_window(title_query: str) -> dict[str, Any]:
    """Bring an open desktop window matching *title_query* to the front."""
    needle = title_query.strip().lower()
    if not needle:
        return {"ok": False, "error": "Window title query cannot be empty."}
    if platform.system() != "Windows":
        return {"ok": False, "error": "Window switching is configured for Windows."}
    try:
        import ctypes

        user32 = ctypes.windll.user32
        matched: list[tuple[int, str]] = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def _enum_cb(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value.strip()
                    if needle in title.lower():
                        matched.append((int(hwnd), title))
            return True

        user32.EnumWindows(_enum_cb, 0)
        if not matched:
            return {"ok": False, "error": f"No open window found matching '{title_query}'."}

        hwnd, title = matched[0]
        SW_RESTORE = 9
        user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        return {
            "ok": True,
            "title": title,
            "badge": f"Switched: {title[:24]}",
            "message": f"Switched to '{title}'.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not focus window '{title_query}': {exc}"}

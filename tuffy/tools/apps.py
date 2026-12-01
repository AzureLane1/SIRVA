"""Smart Windows application launcher & URL opener.

Combines:
1. Curated aliases for popular Windows & Office apps (PowerPoint/PPT, Word, Excel,
   Chrome, Edge, VS Code, Spotify, Discord, Calculator, Settings, Sticky Notes, etc.).
2. Live indexing of Windows Start Menu shortcuts (``.lnk``).
3. ``PATH`` executables and fuzzy name matching.
"""

from __future__ import annotations

import difflib
import os
import platform
import shutil
import subprocess
import webbrowser
from pathlib import Path
from typing import Any


# Maps spoken/friendly names -> Windows launch command, URI, or executable name
KNOWN_WINDOWS_APPS: dict[str, tuple[str, list[str]]] = {
    "notepad": ("Notepad", ["notepad.exe"]),
    "calculator": ("Calculator", ["calc.exe"]),
    "calc": ("Calculator", ["calc.exe"]),
    "paint": ("Paint", ["mspaint.exe"]),
    "snipping tool": ("Snipping Tool", ["snippingtool.exe"]),
    "file explorer": ("File Explorer", ["explorer.exe"]),
    "explorer": ("File Explorer", ["explorer.exe"]),
    "files": ("File Explorer", ["explorer.exe"]),
    "task manager": ("Task Manager", ["taskmgr.exe"]),
    "command prompt": ("Command Prompt", ["cmd.exe"]),
    "cmd": ("Command Prompt", ["cmd.exe"]),
    "powershell": ("PowerShell", ["powershell.exe"]),
    "terminal": ("Windows Terminal", ["wt.exe", "powershell.exe"]),
    "settings": ("Windows Settings", ["ms-settings:"]),
    "control panel": ("Control Panel", ["control.exe"]),
    "sticky notes": ("Windows Sticky Notes", ["shell:AppsFolder\\Microsoft.MicrosoftStickyNotes_8wekyb3d8bbwe!App"]),
    "windows sticky notes": ("Windows Sticky Notes", ["shell:AppsFolder\\Microsoft.MicrosoftStickyNotes_8wekyb3d8bbwe!App"]),
    "microsoft store": ("Microsoft Store", ["ms-windows-store:"]),
    "camera": ("Camera", ["microsoft.windows.camera:"]),
    "clock": ("Clock", ["ms-clock:"]),
    "calendar": ("Calendar", ["outlookcal:"]),
    "mail": ("Mail", ["outlookmail:"]),
    "chrome": ("Google Chrome", ["chrome"]),
    "google chrome": ("Google Chrome", ["chrome"]),
    "edge": ("Microsoft Edge", ["msedge"]),
    "microsoft edge": ("Microsoft Edge", ["msedge"]),
    "firefox": ("Mozilla Firefox", ["firefox"]),
    "brave": ("Brave Browser", ["brave"]),
    "powerpoint": ("Microsoft PowerPoint", ["powerpnt"]),
    "ppt": ("Microsoft PowerPoint", ["powerpnt"]),
    "microsoft powerpoint": ("Microsoft PowerPoint", ["powerpnt"]),
    "word": ("Microsoft Word", ["winword"]),
    "microsoft word": ("Microsoft Word", ["winword"]),
    "excel": ("Microsoft Excel", ["excel"]),
    "microsoft excel": ("Microsoft Excel", ["excel"]),
    "outlook": ("Microsoft Outlook", ["outlook"]),
    "onenote": ("Microsoft OneNote", ["onenote"]),
    "teams": ("Microsoft Teams", ["ms-teams:", "msteams"]),
    "vs code": ("Visual Studio Code", ["code"]),
    "vscode": ("Visual Studio Code", ["code"]),
    "visual studio code": ("Visual Studio Code", ["code"]),
    "spotify": ("Spotify", ["spotify:", "spotify"]),
    "discord": ("Discord", ["discord"]),
    "whatsapp": ("WhatsApp", ["whatsapp:"]),
    "telegram": ("Telegram", ["telegram"]),
    "zoom": ("Zoom", ["zoom"]),
    "slack": ("Slack", ["slack"]),
    "vlc": ("VLC Media Player", ["vlc"]),
    "obs": ("OBS Studio", ["obs64", "obs"]),
    "steam": ("Steam", ["steam:"]),
    "notion": ("Notion", ["notion"]),
    "figma": ("Figma", ["figma"]),
}


def _start_menu_dirs() -> list[Path]:
    """Return Windows Start Menu program directories."""
    dirs: list[Path] = []
    program_data = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
    appdata = os.environ.get("APPDATA", "")
    local_appdata = os.environ.get("LOCALAPPDATA", "")

    candidates = [
        Path(program_data) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" if appdata else None,
        Path(local_appdata) / "Programs" if local_appdata else None,
    ]
    for p in candidates:
        if p and p.exists():
            dirs.append(p)
    return dirs


def index_start_menu_apps(extra_dirs: list[Path] | None = None) -> dict[str, Path]:
    """Scan Start Menu shortcuts (.lnk) and return lowercase name -> Path mapping."""
    shortcuts: dict[str, Path] = {}
    search_dirs = list(extra_dirs) if extra_dirs is not None else _start_menu_dirs()
    for base in search_dirs:
        if not base.exists():
            continue
        try:
            for item in base.rglob("*.lnk"):
                stem = item.stem.strip().lower()
                if stem and "uninstall" not in stem and stem not in shortcuts:
                    shortcuts[stem] = item
        except OSError:
            continue
    return shortcuts


def resolve_app_match(
    app_name: str,
    start_menu_index: dict[str, Path] | None = None,
) -> tuple[str, str, str] | None:
    """Resolve *app_name* to ``(display_name, target, launch_kind)``.

    ``launch_kind`` is one of ``"uri"``, ``"shortcut"``, ``"start"``, or ``"exec"``.
    """
    query = app_name.strip().lower()
    if not query:
        return None

    # 1. Exact alias lookup
    if query in KNOWN_WINDOWS_APPS:
        display, cmds = KNOWN_WINDOWS_APPS[query]
        cmd = cmds[0]
        kind = "uri" if (":" in cmd and not cmd.lower().endswith(".exe")) else "start"
        return (display, cmd, kind)

    # 2. Exact Start Menu shortcut lookup
    index = start_menu_index if start_menu_index is not None else index_start_menu_apps()
    if query in index:
        path = index[query]
        return (path.stem, str(path), "shortcut")

    # 3. Substring match in Start Menu shortcuts (e.g. "powerpoint" -> "powerpoint 2019")
    for name, path in index.items():
        if query in name:
            return (path.stem, str(path), "shortcut")

    # 4. Fuzzy match across known aliases + Start Menu shortcuts
    all_keys = list(KNOWN_WINDOWS_APPS.keys()) + list(index.keys())
    close = difflib.get_close_matches(query, all_keys, n=1, cutoff=0.68)
    if close:
        best = close[0]
        if best in KNOWN_WINDOWS_APPS:
            display, cmds = KNOWN_WINDOWS_APPS[best]
            cmd = cmds[0]
            kind = "uri" if (":" in cmd and not cmd.lower().endswith(".exe")) else "start"
            return (display, cmd, kind)
        path = index[best]
        return (path.stem, str(path), "shortcut")

    # 5. Executable directly on PATH
    found_exec = shutil.which(query) or shutil.which(f"{query}.exe")
    if found_exec:
        return (app_name.strip(), found_exec, "exec")

    return None


def _launch_windows_target(target: str, kind: str) -> None:
    """Launch a resolved Windows shortcut, URI, or executable."""
    if kind in ("shortcut", "uri"):
        os.startfile(target)  # type: ignore[attr-defined]
    elif kind == "exec":
        subprocess.Popen([target], close_fds=True)
    else:
        # Windows `start "" <target>` handles App Paths registry entries like powerpnt/winword/chrome!
        subprocess.Popen(
            ["cmd", "/c", "start", "", target],
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def open_app(app_name: str) -> dict[str, Any]:
    """Open an application installed on the laptop by its friendly name."""
    match = resolve_app_match(app_name)
    if match is None:
        return {
            "ok": False,
            "error": f"I couldn't find an installed app matching '{app_name}'.",
        }

    display_name, target, kind = match
    system = platform.system()

    try:
        if system == "Windows":
            _launch_windows_target(target, kind)
        elif system == "Darwin":
            subprocess.Popen(["open", "-a", display_name])
        else:
            exe = shutil.which(target) or shutil.which(app_name.lower())
            if not exe:
                return {
                    "ok": False,
                    "error": f"Resolved '{display_name}' ({target}), which is a Windows target.",
                }
            subprocess.Popen([exe])

        return {
            "ok": True,
            "app": display_name,
            "target": target,
            "badge": f"Opened {display_name}",
            "message": f"Opened {display_name}.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Found {display_name} but failed to launch it: {exc}",
        }


def list_installed_apps(filter_text: str = "", limit: int = 40) -> dict[str, Any]:
    """List apps found in the Windows Start Menu (optionally filtered by keyword)."""
    index = index_start_menu_apps()
    names = sorted({p.stem for p in index.values()}, key=str.lower)
    if filter_text.strip():
        needle = filter_text.strip().lower()
        names = [n for n in names if needle in n.lower()]
    return {
        "ok": True,
        "count": len(names),
        "apps": names[:limit],
        "message": f"Found {len(names)} Start Menu apps.",
    }


def open_url(url: str) -> dict[str, Any]:
    """Open a website URL in the default browser."""
    cleaned = url.strip()
    if not cleaned:
        return {"ok": False, "error": "URL cannot be empty."}
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    try:
        webbrowser.open(cleaned)
        return {
            "ok": True,
            "url": cleaned,
            "badge": f"Opened {cleaned}",
            "message": f"Opened {cleaned} in your browser.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not open URL '{cleaned}': {exc}"}

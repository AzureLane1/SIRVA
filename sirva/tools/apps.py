"""Universal Windows application discovery, launcher (ALL desktop + Store/UWP apps), and winget app updater."""

from __future__ import annotations

import difflib
import json
import os
import platform
import shutil
import subprocess
import time
import webbrowser
from pathlib import Path
from typing import Any


# Curated fast aliases for popular built-in, Office, and third-party Windows apps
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
    "store": ("Microsoft Store", ["ms-windows-store:"]),
    "camera": ("Camera", ["microsoft.windows.camera:"]),
    "photos": ("Photos", ["ms-photos:"]),
    "clock": ("Clock", ["ms-clock:"]),
    "calendar": ("Calendar", ["outlookcal:"]),
    "mail": ("Mail", ["outlookmail:"]),
    "chrome": ("Google Chrome", ["chrome"]),
    "google chrome": ("Google Chrome", ["chrome"]),
    "edge": ("Microsoft Edge", ["msedge"]),
    "microsoft edge": ("Microsoft Edge", ["msedge"]),
    "firefox": ("Mozilla Firefox", ["firefox"]),
    "brave": ("Brave Browser", ["brave"]),
    "opera": ("Opera", ["opera"]),
    "powerpoint": ("Microsoft PowerPoint", ["powerpnt"]),
    "ppt": ("Microsoft PowerPoint", ["powerpnt"]),
    "microsoft powerpoint": ("Microsoft PowerPoint", ["powerpnt"]),
    "word": ("Microsoft Word", ["winword"]),
    "microsoft word": ("Microsoft Word", ["winword"]),
    "excel": ("Microsoft Excel", ["excel"]),
    "microsoft excel": ("Microsoft Excel", ["excel"]),
    "outlook": ("Microsoft Outlook", ["outlook"]),
    "onenote": ("Microsoft OneNote", ["onenote:", "onenote"]),
    "microsoft onenote": ("Microsoft OneNote", ["onenote:", "onenote"]),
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
    "canva": ("Canva", ["canva"]),
}

# In-memory cache of ALL Windows apps from Get-StartApps (desktop + Microsoft Store / UWP)
_START_APPS_CACHE: dict[str, tuple[str, str]] = {}  # lower_name -> (display_name, AppID)
_START_APPS_CACHE_TS: float = 0.0
_CACHE_TTL_SECONDS: float = 180.0


def _start_menu_dirs() -> list[Path]:
    """Return Windows Start Menu, Desktop, and local program directories."""
    dirs: list[Path] = []
    program_data = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
    appdata = os.environ.get("APPDATA", "")
    local_appdata = os.environ.get("LOCALAPPDATA", "")
    home = Path.home()

    candidates = [
        Path(program_data) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" if appdata else None,
        Path(local_appdata) / "Programs" if local_appdata else None,
        home / "Desktop",
        Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "Desktop",
    ]
    for p in candidates:
        if p and p.exists():
            dirs.append(p)
    return dirs


def index_start_menu_apps(extra_dirs: list[Path] | None = None) -> dict[str, Path]:
    """Scan Start Menu & Desktop shortcuts (.lnk) and return lowercase name -> Path mapping."""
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


def index_all_windows_start_apps(force_refresh: bool = False) -> dict[str, tuple[str, str]]:
    """Query PowerShell Get-StartApps to index EVERY installed Windows Desktop + Microsoft Store/UWP app."""
    global _START_APPS_CACHE, _START_APPS_CACHE_TS

    if platform.system() != "Windows":
        return {}

    now = time.time()
    if not force_refresh and _START_APPS_CACHE and (now - _START_APPS_CACHE_TS) < _CACHE_TTL_SECONDS:
        return _START_APPS_CACHE

    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
        raw = (res.stdout or "").strip()
        if not raw:
            return _START_APPS_CACHE
        data = json.loads(raw)
        if isinstance(data, dict):
            data = [data]
        parsed: dict[str, tuple[str, str]] = {}
        for item in data:
            if not isinstance(item, dict):
                continue
            name = str(item.get("Name", "")).strip()
            app_id = str(item.get("AppID", "")).strip()
            if name and app_id and "uninstall" not in name.lower():
                parsed[name.lower()] = (name, app_id)
        if parsed:
            _START_APPS_CACHE = parsed
            _START_APPS_CACHE_TS = now
    except Exception:
        pass
    return _START_APPS_CACHE


def resolve_app_match(
    app_name: str,
    start_menu_index: dict[str, Path] | None = None,
    start_apps_index: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, str, str] | None:
    """Resolve *app_name* to ``(display_name, target, launch_kind)``.

    ``launch_kind`` is one of ``"uri"``, ``"uwp"``, ``"shortcut"``, ``"start"``, or ``"exec"``.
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

    # 2. Exact match in ALL Windows Start Apps (Desktop + Microsoft Store/UWP)
    uwp_idx = start_apps_index if start_apps_index is not None else index_all_windows_start_apps()
    if query in uwp_idx:
        display, app_id = uwp_idx[query]
        return (display, f"shell:AppsFolder\\{app_id}", "uwp")

    # 3. Exact Start Menu / Desktop shortcut lookup
    index = start_menu_index if start_menu_index is not None else index_start_menu_apps()
    if query in index:
        path = index[query]
        return (path.stem, str(path), "shortcut")

    # 4. Substring match across ALL Windows Start Apps & Start Menu shortcuts
    for name, (display, app_id) in uwp_idx.items():
        if query in name:
            return (display, f"shell:AppsFolder\\{app_id}", "uwp")

    for name, path in index.items():
        if query in name:
            return (path.stem, str(path), "shortcut")

    # 5. Fuzzy match across known aliases + ALL Start Apps + Start Menu shortcuts
    all_keys = list(KNOWN_WINDOWS_APPS.keys()) + list(uwp_idx.keys()) + list(index.keys())
    close = difflib.get_close_matches(query, all_keys, n=1, cutoff=0.62)
    if close:
        best = close[0]
        if best in KNOWN_WINDOWS_APPS:
            display, cmds = KNOWN_WINDOWS_APPS[best]
            cmd = cmds[0]
            kind = "uri" if (":" in cmd and not cmd.lower().endswith(".exe")) else "start"
            return (display, cmd, kind)
        if best in uwp_idx:
            display, app_id = uwp_idx[best]
            return (display, f"shell:AppsFolder\\{app_id}", "uwp")
        path = index[best]
        return (path.stem, str(path), "shortcut")

    # 6. Executable directly on PATH
    found_exec = shutil.which(query) or shutil.which(f"{query}.exe")
    if found_exec:
        return (app_name.strip(), found_exec, "exec")

    return None


def _launch_windows_target(target: str, kind: str) -> None:
    """Launch a resolved Windows shortcut, URI, UWP AppID, or executable."""
    if kind == "uwp":
        subprocess.Popen(
            ["explorer.exe", target],
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    elif kind in ("shortcut", "uri"):
        os.startfile(target)  # type: ignore[attr-defined]
    elif kind == "exec":
        subprocess.Popen([target], close_fds=True)
    else:
        subprocess.Popen(
            ["cmd", "/c", "start", "", target],
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def open_app(app_name: str) -> dict[str, Any]:
    """Open ANY application installed on the Windows laptop (Desktop, Office, or Microsoft Store/UWP)."""
    match = resolve_app_match(app_name)
    if match is None and platform.system() == "Windows" and not _START_APPS_CACHE:
        fresh = index_all_windows_start_apps(force_refresh=True)
        match = resolve_app_match(app_name, start_apps_index=fresh)
    if match is None:
        return {
            "ok": False,
            "error": f"I couldn't find an installed app matching '{app_name}'. Try the exact app name or ask me to list your installed apps.",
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


def list_installed_apps(filter_text: str = "", limit: int = 80) -> dict[str, Any]:
    """List ALL installed Windows apps (Start Apps + Store/UWP + Start Menu), optionally filtered."""
    uwp_idx = index_all_windows_start_apps()
    lnk_idx = index_start_menu_apps()

    names_set = {display for display, _ in uwp_idx.values()} | {p.stem for p in lnk_idx.values()}
    names = sorted(names_set, key=str.lower)
    if filter_text.strip():
        needle = filter_text.strip().lower()
        names = [n for n in names if needle in n.lower()]
    return {
        "ok": True,
        "count": len(names),
        "apps": names[:limit],
        "message": f"Found {len(names)} installed app(s).",
    }


def check_app_updates() -> dict[str, Any]:
    """Check which installed Windows apps have updates available via winget."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "App update checking via winget is only available on Windows."}
    if not shutil.which("winget"):
        return {"ok": False, "error": "winget (Windows App Installer) was not found on this PC."}
    try:
        res = subprocess.run(
            ["winget", "upgrade", "--accept-source-agreements"],
            capture_output=True,
            text=True,
            timeout=25,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
        output = (res.stdout or res.stderr or "").strip()
        return {
            "ok": True,
            "output": output[:4000],
            "badge": "Checked App Updates",
            "message": "Checked Windows apps for available updates.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to check app updates: {exc}"}


def update_app(app_name: str = "all") -> dict[str, Any]:
    """Update a specific Windows app by name (e.g. 'Chrome', 'Spotify') or 'all' apps via winget."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "App updating via winget is only available on Windows."}
    if not shutil.which("winget"):
        return {"ok": False, "error": "winget (Windows App Installer) was not found on this PC."}

    target = app_name.strip()
    if not target or target.lower() in ("all", "everything", "all apps"):
        cmd = [
            "winget", "upgrade", "--all",
            "--accept-package-agreements", "--accept-source-agreements",
        ]
        label = "All Apps"
    else:
        cmd = [
            "winget", "upgrade", "--name", target,
            "--accept-package-agreements", "--accept-source-agreements",
        ]
        label = target

    try:
        # Launch update cleanly in background terminal window if updating all, or wait briefly for single app
        if label == "All Apps":
            subprocess.Popen(
                ["cmd", "/c", "start", "Sirva App Updater", *cmd],
                shell=False,
            )
            return {
                "ok": True,
                "target": label,
                "badge": "Updating All Apps",
                "message": "Started updating all your Windows apps via winget.",
            }

        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
        out = (res.stdout or res.stderr or "").strip()
        ok = res.returncode == 0 or "No available upgrade found" in out or "already installed" in out.lower()
        return {
            "ok": ok,
            "target": label,
            "output": out[-1200:],
            "badge": f"Updated {label}",
            "message": out.splitlines()[-1] if out else f"Finished updating {label}.",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": True,
            "target": label,
            "badge": f"Updating {label}",
            "message": f"Update for {label} is still running in the background.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to update '{label}': {exc}"}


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


_PROTECTED_PROCESSES: frozenset[str] = frozenset(
    {
        "explorer.exe",
        "svchost.exe",
        "csrss.exe",
        "winlogon.exe",
        "wininit.exe",
        "lsass.exe",
        "services.exe",
        "smss.exe",
        "system",
        "dwm.exe",
        "sirva.exe",
    }
)

_CLOSE_PROCESS_MAP: dict[str, tuple[str, list[str]]] = {
    "roblox": ("Roblox", ["RobloxPlayerBeta.exe", "RobloxStudioBeta.exe"]),
    "chrome": ("Google Chrome", ["chrome.exe"]),
    "google chrome": ("Google Chrome", ["chrome.exe"]),
    "edge": ("Microsoft Edge", ["msedge.exe"]),
    "microsoft edge": ("Microsoft Edge", ["msedge.exe"]),
    "firefox": ("Firefox", ["firefox.exe"]),
    "brave": ("Brave", ["brave.exe"]),
    "opera": ("Opera", ["opera.exe"]),
    "spotify": ("Spotify", ["Spotify.exe"]),
    "discord": ("Discord", ["Discord.exe"]),
    "steam": ("Steam", ["steam.exe"]),
    "valorant": ("Valorant", ["VALORANT-Win64-Shipping.exe", "VALORANT.exe"]),
    "minecraft": ("Minecraft", ["Minecraft.Windows.exe", "javaw.exe"]),
    "word": ("Microsoft Word", ["WINWORD.EXE"]),
    "powerpoint": ("Microsoft PowerPoint", ["POWERPNT.EXE"]),
    "ppt": ("Microsoft PowerPoint", ["POWERPNT.EXE"]),
    "excel": ("Microsoft Excel", ["EXCEL.EXE"]),
    "notepad": ("Notepad", ["notepad.exe"]),
    "calculator": ("Calculator", ["CalculatorApp.exe", "calc.exe"]),
    "paint": ("Paint", ["mspaint.exe"]),
    "vs code": ("VS Code", ["Code.exe"]),
    "vscode": ("VS Code", ["Code.exe"]),
    "vlc": ("VLC", ["vlc.exe"]),
    "obs": ("OBS Studio", ["obs64.exe"]),
    "zoom": ("Zoom", ["Zoom.exe"]),
    "teams": ("Microsoft Teams", ["ms-teams.exe", "Teams.exe"]),
    "slack": ("Slack", ["slack.exe"]),
    "whatsapp": ("WhatsApp", ["WhatsApp.exe"]),
    "telegram": ("Telegram", ["Telegram.exe"]),
    "task manager": ("Task Manager", ["Taskmgr.exe"]),
}


def close_app(app_name: str) -> dict[str, Any]:
    """Close a running Windows application quickly and safely (blocks critical OS processes)."""
    raw = (app_name or "").strip()
    key = raw.lower()
    if not key:
        return {"ok": False, "error": "Please specify which app to close."}

    display = raw.title()
    candidates: list[str] = []
    if key in _CLOSE_PROCESS_MAP:
        display, candidates = _CLOSE_PROCESS_MAP[key]
    elif key in KNOWN_WINDOWS_APPS:
        display, cmds = KNOWN_WINDOWS_APPS[key]
        for c in cmds:
            if not c.endswith(":") and not c.startswith("shell:"):
                exe = c if c.lower().endswith(".exe") else f"{c}.exe"
                candidates.append(exe)
    if not candidates:
        safe_base = "".join(ch for ch in key if ch.isalnum() or ch in ("_", "-", "."))
        if not safe_base:
            return {"ok": False, "error": f"Could not identify a process name for '{raw}'."}
        candidates = [safe_base if safe_base.endswith(".exe") else f"{safe_base}.exe"]

    for exe in candidates:
        if exe.lower() in _PROTECTED_PROCESSES:
            return {"ok": False, "error": f"I won't terminate critical system process '{exe}' for safety."}

    if platform.system() != "Windows":
        return {"ok": False, "error": f"Closing '{display}' is configured for Windows."}

    closed_any = False
    for exe in candidates:
        try:
            res = subprocess.run(
                ["taskkill", "/f", "/im", exe],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            if res.returncode == 0:
                closed_any = True
        except Exception:
            continue

    if closed_any:
        return {
            "ok": True,
            "app": display,
            "badge": f"Closed {display}",
            "message": f"Closed {display}.",
        }
    return {
        "ok": False,
        "app": display,
        "message": f"{display} doesn't appear to be running right now.",
    }


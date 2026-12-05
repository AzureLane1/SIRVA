"""Windows auto-startup registration (HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run).

Enables Sirva to launch automatically whenever the user turns on / logs into Windows
with ZERO Administrator privileges required. Works for both standalone `Sirva.exe`
(PyInstaller frozen build) and running from Python source.
"""

from __future__ import annotations

import logging
import platform
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_REG_NAME = "Sirva"


def get_startup_command() -> str:
    """Build the exact Windows command line used to start Sirva quietly on login."""
    if getattr(sys, "frozen", False):
        exe_path = Path(sys.executable).resolve()
        return f'"{exe_path}" --startup'

    py_exe = Path(sys.executable).resolve()
    pythonw = py_exe.with_name("pythonw.exe")
    runner = pythonw if pythonw.exists() else py_exe
    repo_root = Path(__file__).resolve().parents[2]
    launcher = repo_root / "launcher.py"
    if launcher.exists():
        return f'"{runner}" "{launcher}" --startup'
    return f'"{runner}" -m sirva --startup'


def is_startup_enabled() -> bool:
    """Return True if Sirva is currently registered to run on Windows startup."""
    if platform.system() != "Windows":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_READ) as key:
            val, _reg_type = winreg.QueryValueEx(key, APP_REG_NAME)
            return bool(str(val).strip())
    except FileNotFoundError:
        return False
    except Exception as exc:
        logger.debug("Could not read Windows startup registry key: %s", exc)
        return False


def set_startup_enabled(enabled: bool) -> dict[str, Any]:
    """Enable or disable launching Sirva automatically when Windows starts."""
    if platform.system() != "Windows":
        return {
            "ok": True,
            "enabled": bool(enabled),
            "badge": f"Auto-Start: {'On' if enabled else 'Off'}",
            "message": f"Auto-start on login preference saved ({'enabled' if enabled else 'disabled'}).",
        }

    try:
        import winreg

        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            RUN_REG_PATH,
            0,
            winreg.KEY_SET_VALUE | winreg.KEY_READ,
        ) as key:
            if enabled:
                cmd = get_startup_command()
                winreg.SetValueEx(key, APP_REG_NAME, 0, winreg.REG_SZ, cmd)
                return {
                    "ok": True,
                    "enabled": True,
                    "command": cmd,
                    "badge": "Auto-Start: On",
                    "message": "Sirva will now start automatically whenever you turn on your laptop.",
                }
            else:
                try:
                    winreg.DeleteValue(key, APP_REG_NAME)
                except FileNotFoundError:
                    pass
                return {
                    "ok": True,
                    "enabled": False,
                    "badge": "Auto-Start: Off",
                    "message": "Turned off automatic startup on Windows login.",
                }
    except Exception as exc:
        logger.warning("Failed to update Windows auto-startup key: %s", exc)
        return {"ok": False, "error": f"Could not update Windows startup setting: {exc}"}


def sync_startup_registration(enabled: bool) -> None:
    """Ensure the Windows Run registry entry matches the user's current config & Sirva.exe path."""
    if platform.system() != "Windows":
        return
    try:
        set_startup_enabled(bool(enabled))
    except Exception as exc:
        logger.debug("Startup sync skipped: %s", exc)

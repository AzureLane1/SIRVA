"""Screen brightness control for Windows laptops and external monitors."""

from __future__ import annotations

import platform
import re
import subprocess
from typing import Any

try:
    import screen_brightness_control as sbc
except ImportError:  # pragma: no cover
    sbc = None


BRIGHTNESS_PRESETS: dict[str, int] = {
    "max": 100,
    "maximum": 100,
    "full": 100,
    "highest": 100,
    "high": 90,
    "bright": 85,
    "medium": 55,
    "mid": 55,
    "normal": 60,
    "half": 50,
    "low": 25,
    "dim": 15,
    "dark": 10,
    "min": 5,
    "minimum": 5,
    "lowest": 5,
}


def parse_brightness_level(level: str | int | float) -> int:
    """Parse a numeric percentage or natural preset word into an integer 0–100.

    Handles inputs like ``60``, ``"60%"``, ``"high"``, ``"low"``, or phrases like
    ``"from 25% to 60%"`` (takes the target value ``60``).
    """
    if isinstance(level, (int, float)):
        return max(0, min(100, int(round(level))))

    text = str(level).strip().lower()
    if not text:
        raise ValueError("Brightness level cannot be empty.")

    # Direct preset match (e.g., "high", "low", "medium", "dim")
    if text in BRIGHTNESS_PRESETS:
        return BRIGHTNESS_PRESETS[text]

    # Handle "from 25% to 60%" -> extract the destination number after "to"
    range_match = re.search(r"\bto\s+(\d{1,3})\s*%?", text)
    if range_match:
        return max(0, min(100, int(range_match.group(1))))

    # Extract standalone number / percentage
    num_match = re.search(r"(\d{1,3})\s*%?", text)
    if num_match:
        return max(0, min(100, int(num_match.group(1))))

    # Check if any preset word appears inside the phrase (e.g., "very high")
    for word, val in BRIGHTNESS_PRESETS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            return val

    raise ValueError(
        f"Could not understand brightness level '{level}'. Use a percentage (0–100) or high/medium/low."
    )


def _powershell_set_brightness(value: int) -> tuple[bool, str]:
    """Windows WMI fallback via PowerShell if screen-brightness-control is unavailable."""
    if platform.system() != "Windows":
        return False, "PowerShell brightness fallback is only available on Windows."
    cmd = (
        f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods)"
        f".WmiSetBrightness(1, {value})"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return True, f"Brightness set to {value}%."
        return False, res.stderr.strip() or "WMI brightness command failed."
    except Exception as exc:
        return False, str(exc)


def get_brightness() -> dict[str, Any]:
    """Return current screen brightness percentage(s)."""
    if sbc is not None:
        try:
            levels = sbc.get_brightness()
            if isinstance(levels, list) and levels:
                return {
                    "ok": True,
                    "brightness": levels[0],
                    "monitors": levels,
                    "message": f"Current screen brightness is {levels[0]}%.",
                }
            if isinstance(levels, (int, float)):
                return {
                    "ok": True,
                    "brightness": int(levels),
                    "monitors": [int(levels)],
                    "message": f"Current screen brightness is {int(levels)}%.",
                }
        except Exception as exc:
            return {"ok": False, "error": f"Could not read screen brightness: {exc}"}

    return {
        "ok": False,
        "error": "screen-brightness-control is not installed or no controllable display was found.",
    }


def set_brightness(level: str | int) -> dict[str, Any]:
    """Set screen brightness to a percentage (0–100) or preset ('high', 'low', etc.)."""
    try:
        target = parse_brightness_level(level)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    if sbc is not None:
        try:
            sbc.set_brightness(target)
            return {
                "ok": True,
                "brightness": target,
                "badge": f"Brightness → {target}%",
                "message": f"Set screen brightness to {target}%.",
            }
        except Exception as exc:
            # Try Windows WMI fallback before giving up
            ok, msg = _powershell_set_brightness(target)
            if ok:
                return {
                    "ok": True,
                    "brightness": target,
                    "badge": f"Brightness → {target}%",
                    "message": msg,
                }
            return {
                "ok": False,
                "error": f"Failed to change brightness to {target}%: {exc}",
            }

    ok, msg = _powershell_set_brightness(target)
    if ok:
        return {
            "ok": True,
            "brightness": target,
            "badge": f"Brightness → {target}%",
            "message": msg,
        }
    return {
        "ok": False,
        "error": "Brightness control requires 'screen-brightness-control' on Windows.",
    }


def adjust_brightness(delta: int) -> dict[str, Any]:
    """Increase (positive delta) or decrease (negative delta) screen brightness."""
    current = get_brightness()
    if not current.get("ok"):
        return current
    new_level = max(0, min(100, int(current["brightness"]) + int(delta)))
    return set_brightness(new_level)

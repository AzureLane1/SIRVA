"""Everyday laptop utility tools (time/date, battery status, save screenshot)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from tuffy.tools.vision import capture_screen

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


def get_time_and_date() -> dict[str, Any]:
    """Return the current local date, day of week, and time."""
    now = datetime.now()
    return {
        "ok": True,
        "date": now.strftime("%A, %B %d, %Y"),
        "time": now.strftime("%I:%M %p").lstrip("0"),
        "iso": now.isoformat(timespec="seconds"),
        "message": f"It's {now.strftime('%I:%M %p').lstrip('0')} on {now.strftime('%A, %B %d, %Y')}.",
    }


def get_battery_status() -> dict[str, Any]:
    """Return laptop battery percentage and charging status."""
    if psutil is None:
        return {"ok": False, "error": "psutil is not installed."}
    try:
        batt = psutil.sensors_battery()
        if batt is None:
            return {"ok": True, "has_battery": False, "message": "No battery detected (desktop power)."}
        pct = int(round(batt.percent))
        plugged = bool(batt.power_plugged)
        status = "charging" if plugged else "on battery"
        return {
            "ok": True,
            "has_battery": True,
            "percent": pct,
            "plugged_in": plugged,
            "badge": f"Battery {pct}%",
            "message": f"Battery is at {pct}% and currently {status}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not read battery status: {exc}"}


def save_screenshot(filename: str = "") -> dict[str, Any]:
    """Save a screenshot of the current desktop to the Desktop folder."""
    try:
        shot = capture_screen(max_dimension=3840)
        desktop = Path.home() / "Desktop"
        out_dir = desktop if desktop.exists() else Path.home()
        if not filename.strip():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = f"Tuffy_Screenshot_{stamp}.jpg"
        else:
            name = filename.strip()
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                name += ".jpg"
        out_path = out_dir / name
        out_path.write_bytes(shot.image_bytes)
        return {
            "ok": True,
            "path": str(out_path),
            "badge": f"Saved {out_path.name}",
            "message": f"Saved screenshot to {out_path}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to save screenshot: {exc}"}

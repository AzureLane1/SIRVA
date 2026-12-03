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


def get_system_status() -> dict[str, Any]:
    """Return live CPU, RAM, Disk, Battery, and Network status rendered inside Tuffy's System Card."""
    import platform
    import shutil

    from tuffy.voice.offline_stt import is_internet_available

    cpu_pct = 0.0
    ram_pct = 0.0
    ram_detail = "N/A"
    if psutil is not None:
        try:
            cpu_pct = float(psutil.cpu_percent(interval=0.08))
            vm = psutil.virtual_memory()
            ram_pct = float(vm.percent)
            used_gb = vm.used / (1024 ** 3)
            tot_gb = vm.total / (1024 ** 3)
            ram_detail = f"{used_gb:.1f} / {tot_gb:.1f} GB"
        except Exception:
            pass

    disk_free_gb = 0.0
    disk_total_gb = 0.0
    disk_pct = 0.0
    try:
        root = "C:\\" if platform.system() == "Windows" else "/"
        usage = shutil.disk_usage(root)
        disk_free_gb = usage.free / (1024 ** 3)
        disk_total_gb = usage.total / (1024 ** 3)
        disk_pct = (usage.used / max(1, usage.total)) * 100.0
    except Exception:
        pass

    batt = get_battery_status()
    batt_text = f"{batt['percent']}% ({'Charging' if batt.get('plugged_in') else 'Battery'})" if batt.get("has_battery") else "Plugged In"
    online = is_internet_available()

    card = {
        "kind": "system",
        "title": "System Monitor",
        "online": online,
        "cpu_pct": round(cpu_pct),
        "ram_pct": round(ram_pct),
        "ram_detail": ram_detail,
        "disk_free_gb": round(disk_free_gb, 1),
        "disk_total_gb": round(disk_total_gb, 1),
        "disk_pct": round(disk_pct),
        "battery": batt_text,
    }
    return {
        "ok": True,
        "cpu_pct": round(cpu_pct),
        "ram_pct": round(ram_pct),
        "disk_free_gb": round(disk_free_gb, 1),
        "online": online,
        "rich_card": card,
        "badge": f"CPU {round(cpu_pct)}% · RAM {round(ram_pct)}%",
        "message": (
            f"CPU is at {round(cpu_pct)}%, RAM is at {round(ram_pct)}% ({ram_detail}), "
            f"with {disk_free_gb:.1f} GB of disk space free. Battery: {batt_text}."
        ),
    }


def lock_screen() -> dict[str, Any]:
    """Lock the Windows workstation immediately."""
    import platform

    if platform.system() != "Windows":
        return {"ok": False, "error": "Lock screen is configured for Windows."}
    try:
        import ctypes

        ctypes.windll.user32.LockWorkStation()
        return {"ok": True, "badge": "🔒 Locked Screen", "message": "Locking your laptop now."}
    except Exception as exc:
        return {"ok": False, "error": f"Could not lock screen: {exc}"}


def sleep_computer() -> dict[str, Any]:
    """Put the Windows laptop to sleep."""
    import platform

    if platform.system() != "Windows":
        return {"ok": False, "error": "Sleep mode is configured for Windows."}
    try:
        import ctypes

        ctypes.windll.powrprof.SetSuspendState(0, 1, 0)
        return {"ok": True, "badge": "🌙 Sleep Mode", "message": "Putting your laptop to sleep."}
    except Exception as exc:
        return {"ok": False, "error": f"Could not enter sleep mode: {exc}"}


def show_desktop() -> dict[str, Any]:
    """Minimize all open windows to show the Windows desktop (Win+D)."""
    import platform

    if platform.system() != "Windows":
        return {"ok": False, "error": "Show desktop is configured for Windows."}
    try:
        import ctypes

        user32 = ctypes.windll.user32
        VK_LWIN = 0x5B
        VK_D = 0x44
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(VK_LWIN, 0, 0, 0)
        user32.keybd_event(VK_D, 0, 0, 0)
        user32.keybd_event(VK_D, 0, KEYEVENTF_KEYUP, 0)
        user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
        return {"ok": True, "badge": "🖥️ Desktop", "message": "Showing your desktop."}
    except Exception as exc:
        return {"ok": False, "error": f"Could not show desktop: {exc}"}


def snap_active_window(direction: str) -> dict[str, Any]:
    """Snap or resize the active Windows window ('left', 'right', 'maximize', 'minimize')."""
    import platform

    d = direction.strip().lower()
    vk_map = {
        "left": (0x25, "Snapped Left"),
        "right": (0x27, "Snapped Right"),
        "maximize": (0x26, "Maximized Window"),
        "up": (0x26, "Maximized Window"),
        "minimize": (0x28, "Minimized Window"),
        "down": (0x28, "Minimized Window"),
    }
    entry = vk_map.get(d)
    if entry is None:
        return {"ok": False, "error": "Use 'left', 'right', 'maximize', or 'minimize'."}
    if platform.system() != "Windows":
        return {"ok": False, "error": "Window snapping is configured for Windows."}
    try:
        import ctypes

        vk_arrow, label = entry
        user32 = ctypes.windll.user32
        VK_LWIN = 0x5B
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(VK_LWIN, 0, 0, 0)
        user32.keybd_event(vk_arrow, 0, 0, 0)
        user32.keybd_event(vk_arrow, 0, KEYEVENTF_KEYUP, 0)
        user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
        return {"ok": True, "badge": f"🪟 {label}", "message": f"Done — {label.lower()}."}
    except Exception as exc:
        return {"ok": False, "error": f"Could not snap window: {exc}"}

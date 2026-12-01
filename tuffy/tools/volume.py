"""Windows system audio volume control."""

from __future__ import annotations

import platform
from typing import Any


def _get_windows_volume_interface():
    """Return the Windows Core Audio IAudioEndpointVolume COM interface via pycaw."""
    from ctypes import POINTER, cast
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume))


def get_volume() -> dict[str, Any]:
    """Get current system volume percentage and mute state."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "Volume control is currently configured for Windows."}
    try:
        vol = _get_windows_volume_interface()
        pct = int(round(vol.GetMasterVolumeLevelScalar() * 100))
        muted = bool(vol.GetMute())
        return {
            "ok": True,
            "volume": pct,
            "muted": muted,
            "message": f"Volume is at {pct}% ({'muted' if muted else 'unmuted'}).",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not read system volume: {exc}"}


def set_volume(level: int) -> dict[str, Any]:
    """Set master volume to an integer percentage 0–100."""
    target = max(0, min(100, int(level)))
    if platform.system() != "Windows":
        return {"ok": False, "error": "Volume control is currently configured for Windows."}
    try:
        vol = _get_windows_volume_interface()
        vol.SetMasterVolumeLevelScalar(target / 100.0, None)
        if target > 0:
            vol.SetMute(0, None)
        return {
            "ok": True,
            "volume": target,
            "badge": f"Volume → {target}%",
            "message": f"Set system volume to {target}%.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not set system volume: {exc}"}


def set_mute(muted: bool) -> dict[str, Any]:
    """Mute or unmute system audio."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "Volume control is currently configured for Windows."}
    try:
        vol = _get_windows_volume_interface()
        vol.SetMute(1 if muted else 0, None)
        state = "Muted" if muted else "Unmuted"
        return {
            "ok": True,
            "muted": muted,
            "badge": f"Audio {state}",
            "message": f"{state} system audio.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not change mute state: {exc}"}

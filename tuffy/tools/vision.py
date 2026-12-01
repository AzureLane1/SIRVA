"""Screen capture and active desktop window inspection for Tuffy Vision."""

from __future__ import annotations

import io
import platform
from dataclasses import dataclass
from typing import Any, Callable

from PIL import Image

try:
    import mss
except ImportError:  # pragma: no cover
    mss = None


@dataclass
class ScreenCapture:
    """Captured screenshot bytes plus active window context."""

    image_bytes: bytes
    mime_type: str
    width: int
    height: int
    active_window_title: str


def get_active_window_info() -> dict[str, Any]:
    """Return the title (and bounding box when available) of the currently focused window."""
    system = platform.system()

    if system == "Windows":
        # Prefer Win32 API via ctypes (zero extra dependencies, instant)
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()

            rect = wintypes.RECT()
            bbox = None
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                bbox = {
                    "left": rect.left,
                    "top": rect.top,
                    "width": max(0, rect.right - rect.left),
                    "height": max(0, rect.bottom - rect.top),
                }
            return {"ok": True, "title": title or "Desktop", "bbox": bbox}
        except Exception:
            pass

        # Secondary Windows fallback via pygetwindow
        try:
            import pygetwindow as gw

            win = gw.getActiveWindow()
            if win is not None:
                return {
                    "ok": True,
                    "title": (win.title or "Desktop").strip(),
                    "bbox": {
                        "left": win.left,
                        "top": win.top,
                        "width": win.width,
                        "height": win.height,
                    },
                }
        except Exception:
            pass

    return {"ok": True, "title": "Desktop", "bbox": None}


def capture_screen(
    max_dimension: int = 1600,
    before_capture: Callable[[], None] | None = None,
    after_capture: Callable[[], None] | None = None,
) -> ScreenCapture:
    """Capture the primary monitor as a sharp JPEG image for Gemini Vision.

    ``before_capture`` / ``after_capture`` hooks let the floating overlay hide
    itself briefly so Tuffy never blocks the user's assignment or PPT slide.
    """
    if mss is None:
        raise RuntimeError("Screen capture requires the 'mss' package.")

    window_info = get_active_window_info()
    title = window_info.get("title", "Desktop")

    if before_capture is not None:
        try:
            before_capture()
        except Exception:
            pass

    try:
        with mss.mss() as sct:
            # monitors[1] is the primary display; monitors[0] is virtual all-monitors
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(monitor)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    finally:
        if after_capture is not None:
            try:
                after_capture()
            except Exception:
                pass

    # Resize large 4K screens slightly to keep Gemini latency fast while preserving crisp text
    w, h = img.size
    if max(w, h) > max_dimension:
        scale = max_dimension / float(max(w, h))
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88, optimize=True)
    return ScreenCapture(
        image_bytes=buf.getvalue(),
        mime_type="image/jpeg",
        width=img.width,
        height=img.height,
        active_window_title=title,
    )

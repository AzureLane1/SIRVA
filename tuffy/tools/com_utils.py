"""Windows COM thread initialization helper to prevent background-thread COM glitches."""

from __future__ import annotations

import platform
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def windows_com_context() -> Iterator[None]:
    """Safely initialize and uninitialize COM on Windows worker threads.

    Prevents intermittent 'CoInitialize has not been called' errors when pycaw,
    pyttsx3 (SAPI5), or WMI brightness tools execute from background threads.
    """
    if platform.system() != "Windows":
        yield
        return

    initialized = False
    ole32 = None
    try:
        import ctypes

        ole32 = ctypes.windll.ole32
        # S_OK (0) or S_FALSE (1) both require a matching CoUninitialize()
        hr = ole32.CoInitialize(None)
        if hr in (0, 1):
            initialized = True
    except Exception:
        initialized = False

    try:
        yield
    finally:
        if initialized and ole32 is not None:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass

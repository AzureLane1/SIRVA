"""Real-time microphone RMS amplitude monitor driving Tuffy's floating sound wave."""

from __future__ import annotations

import logging
import math
import threading
from typing import Callable

logger = logging.getLogger(__name__)

try:
    import numpy as np
    import sounddevice as sd
except ImportError:  # pragma: no cover
    np = None
    sd = None


class AudioLevelMonitor:
    """Streams lightweight microphone RMS amplitude (0.0–1.0) to a UI callback."""

    def __init__(
        self,
        on_level: Callable[[float], None],
        device_index: int | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self._on_level = on_level
        self._device_index = device_index
        self._sample_rate = sample_rate
        self._stream = None
        self._lock = threading.Lock()
        self._running = False
        self._smoothed = 0.0

    def start(self) -> bool:
        """Start monitoring microphone levels. Returns False if audio hardware/libs unavailable."""
        with self._lock:
            if self._running:
                return True
            if sd is None or np is None:
                return False
            try:
                def _callback(indata, _frames, _time_info, _status) -> None:
                    if not self._running:
                        return
                    rms = float(np.sqrt(np.mean(np.square(indata))))
                    # Perceptual boost so normal speaking voice fills 0.25–0.90 nicely
                    normalized = min(1.0, math.pow(rms * 14.0, 0.72))
                    self._smoothed = self._smoothed * 0.45 + normalized * 0.55
                    try:
                        self._on_level(self._smoothed)
                    except Exception:
                        pass

                self._stream = sd.InputStream(
                    device=self._device_index,
                    channels=1,
                    samplerate=self._sample_rate,
                    blocksize=512,
                    callback=_callback,
                )
                self._stream.start()
                self._running = True
                return True
            except Exception as exc:
                logger.debug("AudioLevelMonitor could not open mic stream: %s", exc)
                self._stream = None
                self._running = False
                return False

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._smoothed = 0.0
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
        try:
            self._on_level(0.0)
        except Exception:
            pass

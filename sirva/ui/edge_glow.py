"""Click-through Siri-style glowing iridescent screen-edge aura for Windows."""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QConicalGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QApplication, QWidget

from sirva.ui.waveform import WaveState


class SiriEdgeGlowOverlay(QWidget):
    """Translucent, 100% click-through animated glow around the screen border when Sirva is active."""

    def __init__(self) -> None:
        super().__init__()
        self._angle: float = 0.0
        self._pulse: float = 0.0
        self._state: WaveState = WaveState.IDLE
        self._target_alpha: float = 0.0
        self._alpha: float = 0.0

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._timer = QTimer(self)
        self._timer.setInterval(24)  # ~42 FPS smooth low-CPU aura
        self._timer.timeout.connect(self._tick)

    def _fit_primary_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

    def set_active_state(self, state: WaveState, enabled: bool = True) -> None:
        self._state = state
        if not enabled or state == WaveState.IDLE:
            self._target_alpha = 0.0
            if self._alpha <= 0.02 and self.isVisible():
                self._timer.stop()
                self.hide()
            return

        self._fit_primary_screen()
        self._target_alpha = 0.92 if state in (WaveState.LISTENING, WaveState.VISION) else 0.72
        if not self.isVisible():
            self.show()
        if not self._timer.isActive():
            self._timer.start()

    def force_hide(self) -> None:
        self._target_alpha = 0.0
        self._alpha = 0.0
        self._timer.stop()
        self.hide()

    def _tick(self) -> None:
        speed = 2.6 if self._state in (WaveState.LISTENING, WaveState.VISION) else 1.7
        self._angle = (self._angle + speed) % 360.0
        self._pulse = (self._pulse + 0.08) % (math.pi * 2.0)
        self._alpha += (self._target_alpha - self._alpha) * 0.16

        if self._target_alpha == 0.0 and self._alpha < 0.02:
            self._alpha = 0.0
            self._timer.stop()
            self.hide()
            return

        if self.isVisible():
            self.update()

    def paintEvent(self, _event) -> None:
        if self._alpha <= 0.01:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        cx, cy = w / 2.0, h / 2.0

        grad = QConicalGradient(cx, cy, self._angle)
        if self._state == WaveState.VISION:
            colors = ["#34D399", "#FFB81C", "#6EE7B7", "#0EA5E9", "#34D399"]
        elif self._state == WaveState.THINKING:
            colors = ["#FFB81C", "#FFE066", "#F59E0B", "#D97706", "#FFB81C"]
        elif self._state == WaveState.LISTENING:
            colors = ["#FFB81C", "#00F0FF", "#FFE066", "#FFB81C"]
        else:
            colors = ["#FFB81C", "#FFE066", "#F59E0B", "#B45309", "#FFB81C"]

        n = len(colors) - 1
        for i, hex_col in enumerate(colors):
            grad.setColorAt(i / float(n), QColor(hex_col))

        breath = 0.85 + 0.15 * math.sin(self._pulse)
        # Layered soft outer-to-inner feathered Stark visor glow strokes along screen edges
        layers = [
            (22.0, 0.10),
            (14.0, 0.16),
            (8.0, 0.28),
            (3.0, 0.65),
        ]
        for pen_w, opacity in layers:
            painter.setOpacity(min(1.0, self._alpha * opacity * breath))
            inset = pen_w / 2.0
            rect_path = QPainterPath()
            rect_path.addRoundedRect(inset, inset, max(1.0, w - pen_w), max(1.0, h - pen_w), 12.0, 12.0)
            painter.setPen(QPen(grad, pen_w))
            painter.drawPath(rect_path)

        # Iron Man helmet visor L-shaped corner targeting brackets
        painter.setOpacity(min(1.0, self._alpha * 0.78 * breath))
        if self._state == WaveState.VISION:
            bracket_col = QColor("#34D399")
        elif self._state == WaveState.LISTENING:
            bracket_col = QColor("#00F0FF")
        else:
            bracket_col = QColor("#FFB81C")
        painter.setPen(QPen(bracket_col, 2.6))
        m = 16.0
        arm = 42.0
        # Top-Left
        painter.drawLine(int(m), int(m), int(m + arm), int(m))
        painter.drawLine(int(m), int(m), int(m), int(m + arm))
        # Top-Right
        painter.drawLine(int(w - m), int(m), int(w - m - arm), int(m))
        painter.drawLine(int(w - m), int(m), int(w - m), int(m + arm))
        # Bottom-Left
        painter.drawLine(int(m), int(h - m), int(m + arm), int(h - m))
        painter.drawLine(int(m), int(h - m), int(m), int(h - m - arm))
        # Bottom-Right
        painter.drawLine(int(w - m), int(h - m), int(w - m - arm), int(h - m))
        painter.drawLine(int(w - m), int(h - m), int(w - m), int(h - m - arm))
        painter.end()

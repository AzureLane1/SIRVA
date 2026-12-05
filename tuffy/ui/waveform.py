"""60 FPS Siri-inspired floating sound recording wave visualizer widget."""

from __future__ import annotations

import math
from enum import Enum

from PyQt6.QtCore import Qt, QTimer, QPointF
from PyQt6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import QWidget


class WaveState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    VISION = "vision"
    SPEAKING = "speaking"


class SoundWaveWidget(QWidget):
    """Animated sound-recording waveform widget with luminous layered ribbons + voice bars.

    Instead of a static orb, Tuffy displays a sleek audio recording wave that reacts
    dynamically to real-time microphone amplitude, AI thinking/screen-scanning, and speech.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.setMaximumHeight(82)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._state: WaveState = WaveState.IDLE
        self._phase: float = 0.0
        self._target_level: float = 0.12
        self._display_level: float = 0.12
        self._bar_count: int = 33
        self._bars: list[float] = [0.08] * self._bar_count

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 FPS
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    @property
    def state(self) -> WaveState:
        return self._state

    def set_state(self, state: WaveState) -> None:
        self._state = state
        if state == WaveState.IDLE:
            self._target_level = 0.12
        elif state == WaveState.LISTENING:
            self._target_level = max(self._target_level, 0.28)
        elif state in (WaveState.THINKING, WaveState.VISION):
            self._target_level = 0.42
        elif state == WaveState.SPEAKING:
            self._target_level = 0.52
        self.update()

    def set_audio_level(self, level: float) -> None:
        """Update instantaneous voice/mic level in [0.0, 1.0]."""
        clamped = max(0.0, min(1.0, float(level)))
        if self._state == WaveState.LISTENING:
            self._target_level = max(0.14, clamped)
        elif self._state == WaveState.SPEAKING:
            self._target_level = max(0.18, clamped)

    def _tick(self) -> None:
        speed = {
            WaveState.IDLE: 0.045,
            WaveState.LISTENING: 0.145,
            WaveState.THINKING: 0.115,
            WaveState.VISION: 0.135,
            WaveState.SPEAKING: 0.165,
        }[self._state]
        self._phase += speed

        # Smooth envelope follower
        if self._state == WaveState.IDLE:
            desired = 0.11 + 0.04 * math.sin(self._phase * 0.9)
        elif self._state == WaveState.THINKING:
            desired = 0.34 + 0.12 * math.sin(self._phase * 1.4)
        elif self._state == WaveState.VISION:
            desired = 0.40 + 0.14 * abs(math.sin(self._phase * 1.8))
        else:
            desired = self._target_level

        self._display_level += (desired - self._display_level) * 0.24

        # Update symmetric equalizer bars
        mid = (self._bar_count - 1) / 2.0
        for i in range(self._bar_count):
            dist = abs(i - mid) / max(1.0, mid)
            # Gaussian bell window so center bars rise tallest like a recording wave
            envelope = math.exp(-3.2 * dist * dist)
            harmonic = (
                0.55
                + 0.28 * math.sin(self._phase * 1.9 + i * 0.55)
                + 0.17 * math.cos(self._phase * 3.1 - i * 0.82)
            )
            target_h = max(0.06, min(1.0, self._display_level * envelope * (0.65 + harmonic * 0.85)))
            self._bars[i] += (target_h - self._bars[i]) * 0.32

        if self.isVisible():
            self.update()

    def _palette_colors(self) -> tuple[QColor, QColor, QColor]:
        if self._state == WaveState.VISION:
            return QColor("#00F0FF"), QColor("#34D399"), QColor("#7DD3FC")
        if self._state == WaveState.THINKING:
            return QColor("#00F0FF"), QColor("#FFB020"), QColor("#38BDF8")
        if self._state == WaveState.SPEAKING:
            return QColor("#00F0FF"), QColor("#7DD3FC"), QColor("#E0F2FE")
        if self._state == WaveState.LISTENING:
            return QColor("#FFB020"), QColor("#00F0FF"), QColor("#7DD3FC")
        return QColor("#0EA5E9"), QColor("#00F0FF"), QColor("#38BDF8")

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        if w <= 4 or h <= 4:
            return

        cy = h / 2.0
        max_amp = (h * 0.42) * max(0.18, self._display_level)
        c1, c2, c3 = self._palette_colors()

        # 1. Soft horizontal baseline glow
        base_grad = QLinearGradient(0, cy, w, cy)
        base_grad.setColorAt(0.0, QColor(c1.red(), c1.green(), c1.blue(), 0))
        base_grad.setColorAt(0.5, QColor(c2.red(), c2.green(), c2.blue(), 75))
        base_grad.setColorAt(1.0, QColor(c3.red(), c3.green(), c3.blue(), 0))
        painter.setPen(QPen(base_grad, 1.2))
        painter.drawLine(QPointF(16, cy), QPointF(w - 16, cy))

        # 2. Three smooth Siri-like luminous harmonic sine wave ribbons
        wave_specs = [
            (1.00, 1.00, 0.0, c1, 210, 2.2),
            (0.76, 1.45, 1.7, c2, 175, 1.8),
            (0.55, 2.05, 3.2, c3, 150, 1.5),
        ]
        samples = 72
        margin = 14.0
        span = max(10.0, w - 2.0 * margin)

        for amp_scale, freq_scale, phase_off, color, alpha, pen_w in wave_specs:
            path_top = QPainterPath()
            path_fill = QPainterPath()

            points_top: list[QPointF] = []
            points_bot: list[QPointF] = []

            for s in range(samples + 1):
                t = s / float(samples)
                x = margin + t * span
                # Taper smoothly to 0 at left/right edges
                edge_env = math.sin(math.pi * t) ** 1.65
                wave = (
                    math.sin(t * math.pi * 4.0 * freq_scale + self._phase + phase_off)
                    + 0.45 * math.sin(t * math.pi * 7.0 * freq_scale - self._phase * 1.3 + phase_off)
                ) / 1.45
                dy = wave * max_amp * amp_scale * edge_env
                points_top.append(QPointF(x, cy - dy))
                points_bot.append(QPointF(x, cy + dy * 0.65))

            path_top.moveTo(points_top[0])
            for pt in points_top[1:]:
                path_top.lineTo(pt)

            # Soft ribbon glow fill
            path_fill.moveTo(points_top[0])
            for pt in points_top[1:]:
                path_fill.lineTo(pt)
            for pt in reversed(points_bot):
                path_fill.lineTo(pt)
            path_fill.closeSubpath()

            fill_color = QColor(color.red(), color.green(), color.blue(), int(alpha * 0.16))
            painter.fillPath(path_fill, fill_color)

            stroke_grad = QLinearGradient(margin, cy, w - margin, cy)
            stroke_grad.setColorAt(0.0, QColor(color.red(), color.green(), color.blue(), 0))
            stroke_grad.setColorAt(0.2, QColor(color.red(), color.green(), color.blue(), alpha))
            stroke_grad.setColorAt(0.8, QColor(color.red(), color.green(), color.blue(), alpha))
            stroke_grad.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))
            painter.setPen(QPen(stroke_grad, pen_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(path_top)

        # 3. Crisp symmetrical sound-recording bars in the center
        bar_area_w = min(w - 48.0, 320.0)
        start_x = (w - bar_area_w) / 2.0
        step = bar_area_w / max(1, self._bar_count - 1)
        bar_w = max(2.2, min(4.2, step * 0.42))

        bar_grad = QLinearGradient(start_x, 0, start_x + bar_area_w, 0)
        bar_grad.setColorAt(0.0, QColor(c1.red(), c1.green(), c1.blue(), 220))
        bar_grad.setColorAt(0.5, QColor(c2.red(), c2.green(), c2.blue(), 235))
        bar_grad.setColorAt(1.0, QColor(c3.red(), c3.green(), c3.blue(), 220))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bar_grad)
        for i, level in enumerate(self._bars):
            bx = start_x + i * step - bar_w / 2.0
            bh = max(4.0, level * (h * 0.72))
            by = cy - bh / 2.0
            painter.drawRoundedRect(
                int(round(bx)),
                int(round(by)),
                int(round(bar_w)),
                int(round(bh)),
                bar_w / 2.0,
                bar_w / 2.0,
            )

        painter.end()

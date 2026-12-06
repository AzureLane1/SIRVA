"""SIRVA 3D Holographic J.A.R.V.I.S. OS HUD — Interactive 3D Rotating Golden Neural Matrix.

Inspired by Iron Man's golden 3D holographic J.A.R.V.I.S. sphere:
- Centerpiece interactive 3D Golden Neural Matrix Sphere rendered in true perspective projection:
  * 76 Fibonacci-sphere 3D neural nodes + synaptic filament web, depth-sorted back-to-front.
  * 3 tilted 3D segmented golden orbital rings with volumetric glow & audio-reactive plasma core.
  * Slowly rotates automatically in 3D; click & drag to orbit/spin freely with smooth inertia,
    scroll wheel to zoom, single-click to speak to SIRVA!
- Left Tactical Wing: 2x2 Circular Radial Arc Gauges (CPU, RAM, Storage, Power), live CPU oscilloscope,
  and live Network I/O.
- Right Tactical Wing: Live Digital Clock & Date, thread-safe Live Weather, and 6 Tactical Commands.
- Zero idle CPU when hidden: animation & telemetry timers run ONLY while the HUD is visible.
"""

from __future__ import annotations

import collections
from datetime import datetime
import html
import math
import re
import threading
from typing import Any

from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from sirva.ui.waveform import WaveState

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


HUD_GOLD = "#FFB81C"
HUD_GOLD_BRIGHT = "#FFE066"
HUD_GOLD_PALE = "#FFF3C4"
HUD_AMBER = "#F59E0B"
HUD_CYAN = "#22D3EE"
HUD_EMERALD = "#34D399"
HUD_MONO = "'Consolas', 'Cascadia Mono', 'Courier New', monospace"


def _rotate_3d(x: float, y: float, z: float, rx: float, ry: float, rz: float) -> tuple[float, float, float]:
    """Rotate a 3D point around X, Y, then Z axes (radians)."""
    # Rotate Y
    cy, sy = math.cos(ry), math.sin(ry)
    x1 = x * cy + z * sy
    z1 = -x * sy + z * cy
    # Rotate X
    cx, sx = math.cos(rx), math.sin(rx)
    y2 = y * cx - z1 * sx
    z2 = y * sx + z1 * cx
    # Rotate Z
    cz, sz = math.cos(rz), math.sin(rz)
    x3 = x1 * cz - y2 * sz
    y3 = x1 * sz + y2 * cz
    return x3, y3, z2


class SparklineWidget(QWidget):
    """Real-time glowing golden telemetry oscilloscope graph (CPU load)."""

    def __init__(self, max_points: int = 36, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values: collections.deque[float] = collections.deque([0.0] * max_points, maxlen=max_points)
        self.setFixedHeight(44)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def push_value(self, pct: float) -> None:
        self._values.append(max(0.0, min(100.0, float(pct))))
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        if w <= 4 or h <= 4:
            painter.end()
            return

        painter.setPen(QPen(QColor(255, 184, 28, 36), 1.0))
        painter.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))
        painter.drawLine(QPointF(0, h * 0.5), QPointF(w, h * 0.5))

        vals = list(self._values)
        n = len(vals)
        if n < 2:
            painter.end()
            return

        step = (w - 4.0) / float(n - 1)
        poly_path = QPainterPath()
        fill_path = QPainterPath()
        for idx, v in enumerate(vals):
            x = 2.0 + idx * step
            y = h - 3.0 - (v / 100.0) * (h - 7.0)
            if idx == 0:
                poly_path.moveTo(x, y)
                fill_path.moveTo(x, h - 2.0)
                fill_path.lineTo(x, y)
            else:
                poly_path.lineTo(x, y)
                fill_path.lineTo(x, y)
        fill_path.lineTo(2.0 + (n - 1) * step, h - 2.0)
        fill_path.closeSubpath()

        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor(255, 184, 28, 105))
        grad.setColorAt(1.0, QColor(255, 184, 28, 10))
        painter.fillPath(fill_path, grad)

        painter.setPen(QPen(QColor(255, 224, 102, 235), 1.6))
        painter.drawPath(poly_path)
        painter.end()


class RadialGaugeWidget(QWidget):
    """Iron Man suit-style circular glowing golden arc gauge with red/amber high-load alert."""

    def __init__(self, label: str, accent: str = HUD_GOLD, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self._accent = accent
        self._value: float = 0.0
        self._subtext: str = "--"
        self.setFixedSize(116, 94)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_value(self, pct: float, subtext: str = "") -> None:
        self._value = max(0.0, min(100.0, float(pct)))
        self._subtext = subtext or f"{int(round(self._value))}%"
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h * 0.43
        r = min(w, h) * 0.34

        rect = QRectF(cx - r, cy - r, r * 2.0, r * 2.0)
        track_pen = QPen(QColor(255, 184, 28, 40), 5.0)
        track_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(track_pen)
        painter.drawArc(rect, 210 * 16, -240 * 16)

        is_warn = self._value >= 85.0 and self._label != "POWER"
        col = QColor("#FB7185") if is_warn else QColor(self._accent)
        arc_pen = QPen(col, 5.2)
        arc_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(arc_pen)
        span = int(round(-240.0 * (self._value / 100.0) * 16.0))
        painter.drawArc(rect, 210 * 16, span)

        painter.setPen(QPen(QColor(255, 224, 102, 75), 1.0))
        painter.drawEllipse(QPointF(cx, cy), r - 6.5, r - 6.5)

        painter.setPen(QColor("#FFFBEB"))
        painter.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        painter.drawText(QRectF(cx - r, cy - 10, r * 2.0, 20), Qt.AlignmentFlag.AlignCenter, f"{int(round(self._value))}%")

        painter.setPen(QColor(HUD_GOLD))
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        painter.drawText(QRectF(0, h - 25, w, 13), Qt.AlignmentFlag.AlignCenter, self._label)
        painter.setPen(QColor(HUD_GOLD_PALE))
        painter.setFont(QFont("Consolas", 7))
        painter.drawText(QRectF(0, h - 13, w, 12), Qt.AlignmentFlag.AlignCenter, self._subtext)
        painter.end()


class ArcReactorWidget(QWidget):
    """Interactive 3D Golden J.A.R.V.I.S. Holographic Neural Matrix Sphere for SIRVA.

    - Slowly rotates in true 3D perspective when hands-off.
    - Drag with the mouse to spin & tilt freely in 3D space with smooth momentum.
    - Scroll mouse wheel to zoom in/out.
    - Single-click (without dragging) triggers Voice Listen.
    """

    clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(276, 276)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag to rotate 3D SIRVA Matrix • Scroll to zoom • Click to speak")

        self._state: WaveState = WaveState.IDLE
        self._rot_x: float = 0.28
        self._rot_y: float = 0.0
        self._rot_z: float = 0.14
        self._ring_phase: float = 0.0
        self._vel_x: float = 0.0
        self._vel_y: float = 0.0
        self._zoom: float = 1.0
        self._dragging: bool = False
        self._drag_start: QPointF | None = None
        self._last_pos: QPointF | None = None
        self._drag_distance: float = 0.0

        self._level: float = 0.0
        self._smooth_level: float = 0.12
        self._pulse: float = 0.0
        self._cpu_readout: int = 0

        # Precompute 76 Fibonacci-sphere 3D neural nodes + nearest-neighbor synaptic edges
        self._nodes: list[tuple[float, float, float]] = []
        n_nodes = 76
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(n_nodes):
            y = 1.0 - (i / float(n_nodes - 1)) * 2.0
            radius = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden_angle * i
            self._nodes.append((math.cos(theta) * radius, y, math.sin(theta) * radius))

        self._edges: list[tuple[int, int]] = []
        for i in range(n_nodes):
            xi, yi, zi = self._nodes[i]
            for j in range(i + 1, n_nodes):
                xj, yj, zj = self._nodes[j]
                d2 = (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2
                if d2 < 0.28:
                    self._edges.append((i, j))

    def set_state(self, state: WaveState) -> None:
        self._state = state
        self.update()

    def set_audio_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, float(level)))

    def set_cpu_readout(self, pct: int) -> None:
        self._cpu_readout = max(0, min(100, int(pct)))

    def rotate_by(self, dx: float, dy: float) -> None:
        """Programmatically or interactively orbit the 3D hologram."""
        self._rot_y += dx * 0.012
        self._rot_x = max(-1.35, min(1.35, self._rot_x + dy * 0.012))
        self.update()

    def step_animation(self) -> None:
        speed = {
            WaveState.IDLE: 0.65,
            WaveState.LISTENING: 1.9,
            WaveState.THINKING: 2.6,
            WaveState.VISION: 2.0,
            WaveState.SPEAKING: 1.75,
        }.get(self._state, 0.8)

        if not self._dragging:
            # Slow continuous 3D orbital rotation + smooth user drag inertia decay
            self._rot_y = (self._rot_y + 0.0085 * speed + self._vel_y) % (2.0 * math.pi)
            self._rot_x = max(-1.35, min(1.35, self._rot_x + self._vel_x))
            self._rot_z = (self._rot_z + 0.0028 * speed) % (2.0 * math.pi)
            self._vel_x *= 0.91
            self._vel_y *= 0.91

        self._ring_phase = (self._ring_phase + 0.016 * speed) % (2.0 * math.pi)
        self._pulse = (self._pulse + 0.065 * speed) % (2.0 * math.pi)

        target = {
            WaveState.IDLE: 0.16 + 0.06 * math.sin(self._pulse),
            WaveState.LISTENING: 0.32 + self._level * 0.68,
            WaveState.THINKING: 0.54 + 0.22 * math.sin(self._pulse * 2.0),
            WaveState.VISION: 0.56 + 0.18 * math.sin(self._pulse * 1.8),
            WaveState.SPEAKING: 0.45 + max(self._level * 0.55, 0.24 * abs(math.sin(self._pulse * 2.3))),
        }.get(self._state, 0.16)
        self._smooth_level += (target - self._smooth_level) * 0.22
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_start = event.position()
            self._last_pos = event.position()
            self._drag_distance = 0.0
            self._vel_x = 0.0
            self._vel_y = 0.0
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and self._last_pos is not None:
            pos = event.position()
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            self._drag_distance += math.hypot(dx, dy)
            self._rot_y += dx * 0.012
            self._rot_x = max(-1.35, min(1.35, self._rot_x + dy * 0.012))
            self._vel_y = dx * 0.0045
            self._vel_x = dy * 0.0045
            self._last_pos = pos
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            if self._drag_distance < 6.0:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self._zoom = max(0.72, min(1.35, self._zoom + (0.06 if delta > 0 else -0.06)))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def _project(self, x: float, y: float, z: float, cx: float, cy: float, radius: float) -> tuple[float, float, float]:
        focal = 3.2
        scale = focal / max(0.8, focal - z)
        return cx + x * radius * scale, cy + y * radius * scale, scale

    def _draw_3d_ring(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        radius: float,
        tilt_x: float,
        tilt_y: float,
        spin: float,
        segments: int,
        arc_ratio: float,
        base_col: QColor,
        pen_width: float,
    ) -> None:
        """Project and render a segmented 3D orbital ring in perspective."""
        steps_per_seg = 10
        seg_angle = (2.0 * math.pi) / float(segments)
        for seg in range(segments):
            start_a = spin + seg * seg_angle
            span_a = seg_angle * arc_ratio
            prev: tuple[float, float, float] | None = None
            for k in range(steps_per_seg + 1):
                a = start_a + (span_a * k) / float(steps_per_seg)
                px, py, pz = math.cos(a), math.sin(a), 0.0
                # Ring local tilt + global user 3D orientation
                px, py, pz = _rotate_3d(px, py, pz, tilt_x, tilt_y, 0.0)
                px, py, pz = _rotate_3d(px, py, pz, self._rot_x, self._rot_y, self._rot_z)
                sx, sy, sc = self._project(px, py, pz, cx, cy, radius)
                if prev is not None:
                    depth = max(0.0, min(1.0, (pz + 1.15) / 2.3))
                    col = QColor(base_col)
                    col.setAlpha(int(48 + 195 * depth))
                    painter.setPen(QPen(col, pen_width * (0.65 + 0.55 * depth)))
                    painter.drawLine(QPointF(prev[0], prev[1]), QPointF(sx, sy))
                prev = (sx, sy, pz)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0
        base_r = (min(w, h) * 0.34) * self._zoom

        # Golden J.A.R.V.I.S. 3D Matrix palette (state-reactive)
        primary = QColor("#FFB81C")
        bright = QColor("#FFE580")
        if self._state == WaveState.VISION:
            primary = QColor("#34D399")
            bright = QColor("#A7F3D0")
        elif self._state == WaveState.LISTENING:
            primary = QColor("#FFC82C")
            bright = QColor("#00F0FF")
        elif self._state == WaveState.THINKING:
            primary = QColor("#FFA500")
            bright = QColor("#FFFBEB")

        # 1. Volumetric golden holographic ambient aura
        aura_r = base_r * (1.35 + 0.14 * self._smooth_level)
        aura = QRadialGradient(cx, cy, aura_r)
        c0 = QColor(bright)
        c0.setAlpha(int(85 + 95 * self._smooth_level))
        c1 = QColor(primary)
        c1.setAlpha(42)
        aura.setColorAt(0.0, c0)
        aura.setColorAt(0.42, c1)
        aura.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(aura)
        painter.drawEllipse(QPointF(cx, cy), aura_r, aura_r)

        # 2. Outer 3D tilted heavy segmented golden matrix rings (Age of Ultron JARVIS look)
        self._draw_3d_ring(
            painter, cx, cy, base_r * 1.18,
            tilt_x=0.38, tilt_y=0.22, spin=self._ring_phase,
            segments=6, arc_ratio=0.72, base_col=primary, pen_width=4.6,
        )
        self._draw_3d_ring(
            painter, cx, cy, base_r * 1.06,
            tilt_x=-0.52, tilt_y=0.45, spin=-self._ring_phase * 1.35,
            segments=8, arc_ratio=0.58, base_col=bright, pen_width=2.4,
        )
        self._draw_3d_ring(
            painter, cx, cy, base_r * 0.90,
            tilt_x=1.05, tilt_y=-0.35, spin=self._ring_phase * 1.85,
            segments=12, arc_ratio=0.48, base_col=primary, pen_width=1.8,
        )

        # 3. Project all 76 3D Fibonacci neural nodes
        pulse_scale = 0.72 * (1.0 + 0.08 * self._smooth_level)
        projected: list[tuple[float, float, float, float]] = []  # (sx, sy, pz, sc)
        for nx, ny, nz in self._nodes:
            rx, ry, rz = _rotate_3d(nx, ny, nz, self._rot_x, self._rot_y, self._rot_z)
            sx, sy, sc = self._project(rx, ry, rz, cx, cy, base_r * pulse_scale)
            projected.append((sx, sy, rz, sc))

        # 4. Draw 3D synaptic filament web (depth-faded golden threads)
        for i, j in self._edges:
            x1, y1, z1, _ = projected[i]
            x2, y2, z2, _ = projected[j]
            avg_z = 0.5 * (z1 + z2)
            depth = max(0.0, min(1.0, (avg_z + 1.0) * 0.5))
            col = QColor(bright if depth > 0.62 else primary)
            col.setAlpha(int(24 + 135 * depth))
            painter.setPen(QPen(col, 0.7 + 1.1 * depth))
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 5. Depth-sorted glowing 3D neural nodes (back-to-front)
        order = sorted(range(len(projected)), key=lambda idx: projected[idx][2])
        painter.setPen(Qt.PenStyle.NoPen)
        for idx in order:
            sx, sy, rz, sc = projected[idx]
            depth = max(0.0, min(1.0, (rz + 1.0) * 0.5))
            nr = (1.4 + 2.4 * depth) * (0.9 + 0.25 * self._smooth_level)
            col = QColor(bright if depth > 0.58 else primary)
            col.setAlpha(int(70 + 185 * depth))
            painter.setBrush(col)
            painter.drawEllipse(QPointF(sx, sy), nr, nr)

        # 6. Inner glowing golden plasma core + dark backing pill for razor-sharp SIRVA label
        core_r = base_r * (0.36 + 0.06 * self._smooth_level)
        core_grad = QRadialGradient(cx, cy, core_r)
        core_grad.setColorAt(0.0, QColor(255, 251, 235, 215))
        core_grad.setColorAt(0.5, QColor(primary.red(), primary.green(), primary.blue(), 130))
        core_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(core_grad)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

        painter.setBrush(QColor(12, 8, 2, 165))
        painter.drawEllipse(QPointF(cx, cy), 34.0, 21.0)

        painter.setPen(QColor("#FFFBEB"))
        painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        state_lbl = {
            WaveState.IDLE: "SIRVA",
            WaveState.LISTENING: "LISTEN",
            WaveState.THINKING: "THINK",
            WaveState.VISION: "SCAN",
            WaveState.SPEAKING: "SPEAK",
        }.get(self._state, "SIRVA")
        painter.drawText(QRectF(cx - 46, cy - 18, 92, 19), Qt.AlignmentFlag.AlignCenter, state_lbl)

        painter.setPen(QColor(HUD_GOLD_BRIGHT))
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        painter.drawText(QRectF(cx - 46, cy + 1, 92, 15), Qt.AlignmentFlag.AlignCenter, f"CPU {self._cpu_readout}%")
        painter.end()


class JarvisHudWindow(QWidget):
    """Frameless translucent 3D Golden J.A.R.V.I.S. OS Desktop HUD — SIRVA's sole primary UI."""

    mic_clicked = pyqtSignal()
    vision_clicked = pyqtSignal()
    memory_clicked = pyqtSignal()
    new_chat_clicked = pyqtSignal()
    settings_clicked = pyqtSignal()
    command_submitted = pyqtSignal(str)
    closed = pyqtSignal()
    _sig_weather_ready = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._drag_offset: QPoint | None = None
        self._last_net_io: tuple[float, int, int] | None = None
        self._weather_loaded = False
        self._messages: list[tuple[str, str]] = []
        self._streaming_active = False

        self.setWindowTitle("SIRVA // 3D NEURAL OS")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(950, 568)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(28)  # ~36 FPS smooth low-CPU 3D holographic rotation
        self._anim_timer.timeout.connect(self._on_anim_tick)

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1000)  # 1 Hz live CPU/RAM/Disk/Battery/Clock/Net
        self._telemetry_timer.timeout.connect(self._refresh_telemetry)

        self._sig_weather_ready.connect(self._apply_weather_text)
        self._build_ui()

    def _panel_style(self) -> str:
        return (
            "QFrame#hudPanel {"
            "  background-color: rgba(16, 11, 4, 210);"
            "  border: 1px solid rgba(255, 184, 28, 110);"
            "  border-radius: 12px;"
            "}"
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        # --- Top Golden SIRVA OS Telemetry Header Bar ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        top_title = QLabel("◈  SIRVA // 3D NEURAL OS   v5.0")
        top_title.setStyleSheet(
            f"color: {HUD_GOLD}; font-family: {HUD_MONO}; font-size: 13px; "
            f"font-weight: 700; letter-spacing: 1.5px; background: transparent;"
        )
        top_bar.addWidget(top_title)
        top_bar.addStretch(1)

        user_tag = QLabel("OPERATOR: VIVENCIO MICHAEL ARANETA  |  GEMINI 4 HYDROGEN")
        user_tag.setStyleSheet(
            f"color: {HUD_GOLD_PALE}; font-family: {HUD_MONO}; font-size: 10px; background: transparent;"
        )
        top_bar.addWidget(user_tag)

        top_btn_style = (
            "QPushButton { background: rgba(255, 184, 28, 26); color: #FFE066; "
            "border: 1px solid rgba(255, 184, 28, 115); border-radius: 6px; "
            f"font-family: {HUD_MONO}; font-size: 10px; font-weight: 700; padding: 3px 8px; }}"
            "QPushButton:hover { background: #FFB81C; color: #0A0702; }"
        )
        mem_btn = QPushButton("MEM")
        mem_btn.setToolTip("View learned memory & routines")
        mem_btn.setStyleSheet(top_btn_style)
        mem_btn.clicked.connect(self.memory_clicked.emit)
        top_bar.addWidget(mem_btn)

        new_btn = QPushButton("NEW")
        new_btn.setToolTip("Start fresh conversation")
        new_btn.setStyleSheet(top_btn_style)
        new_btn.clicked.connect(self.new_chat_clicked.emit)
        top_bar.addWidget(new_btn)

        set_btn = QPushButton("⚙")
        set_btn.setFixedSize(26, 26)
        set_btn.setToolTip("SIRVA Settings")
        set_btn.setStyleSheet(top_btn_style)
        set_btn.clicked.connect(self.settings_clicked.emit)
        top_bar.addWidget(set_btn)

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(26, 26)
        close_btn.setToolTip("Minimize SIRVA HUD to tray (Esc)")
        close_btn.setStyleSheet(
            "QPushButton { background: rgba(255, 184, 28, 30); color: #FFF3C4; "
            "border: 1px solid rgba(255, 184, 28, 130); border-radius: 13px; font-weight: 700; }"
            "QPushButton:hover { background: rgba(244, 63, 94, 185); color: white; border-color: #FB7185; }"
        )
        close_btn.clicked.connect(self.hide_hud)
        top_bar.addWidget(close_btn)
        root.addLayout(top_bar)

        # --- Main 3-Column Holographic Deck (Left Telemetry | Center 3D Sphere | Right Tactical) ---
        deck = QHBoxLayout()
        deck.setSpacing(14)

        # LEFT WING: System Telemetry
        left_panel = QFrame(self)
        left_panel.setObjectName("hudPanel")
        left_panel.setFixedWidth(268)
        left_panel.setStyleSheet(self._panel_style())
        l_lay = QVBoxLayout(left_panel)
        l_lay.setContentsMargins(12, 10, 12, 10)
        l_lay.setSpacing(7)

        l_hdr = QLabel("◈ SYSTEM TELEMETRY")
        l_hdr.setStyleSheet(f"color: {HUD_GOLD}; font-family: {HUD_MONO}; font-size: 11px; font-weight: 700; letter-spacing: 1px;")
        l_lay.addWidget(l_hdr)

        g_row1 = QHBoxLayout()
        g_row1.setSpacing(6)
        self._cpu_gauge = RadialGaugeWidget("CPU CORE", HUD_GOLD, parent=left_panel)
        self._ram_gauge = RadialGaugeWidget("MEMORY", HUD_GOLD_BRIGHT, parent=left_panel)
        g_row1.addWidget(self._cpu_gauge)
        g_row1.addWidget(self._ram_gauge)
        l_lay.addLayout(g_row1)

        g_row2 = QHBoxLayout()
        g_row2.setSpacing(6)
        self._disk_gauge = RadialGaugeWidget("STORAGE", HUD_CYAN, parent=left_panel)
        self._bat_gauge = RadialGaugeWidget("POWER", HUD_EMERALD, parent=left_panel)
        g_row2.addWidget(self._disk_gauge)
        g_row2.addWidget(self._bat_gauge)
        l_lay.addLayout(g_row2)

        self._cpu_label = QLabel("CPU OSCILLOSCOPE: --%")
        self._cpu_label.setStyleSheet(f"color: {HUD_GOLD_PALE}; font-family: {HUD_MONO}; font-size: 10px;")
        l_lay.addWidget(self._cpu_label)
        self._cpu_spark = SparklineWidget(parent=left_panel)
        l_lay.addWidget(self._cpu_spark)

        self._net_label = QLabel("NET I/O: ↓ 0 KB/s  ↑ 0 KB/s")
        self._net_label.setStyleSheet(f"color: {HUD_GOLD_BRIGHT}; font-family: {HUD_MONO}; font-size: 10.5px;")
        l_lay.addWidget(self._net_label)
        l_lay.addStretch(1)
        deck.addWidget(left_panel)

        # CENTER: Interactive 3D Golden Matrix Sphere + Live Feed + Command Bar
        center_col = QVBoxLayout()
        center_col.setSpacing(7)
        center_col.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.reactor = ArcReactorWidget(self)
        self.reactor.clicked.connect(self.mic_clicked.emit)
        center_col.addWidget(self.reactor, alignment=Qt.AlignmentFlag.AlignCenter)

        self._hud_status = QLabel("DRAG TO ORBIT 3D MATRIX • CLICK OR SAY 'SIRVA'")
        self._hud_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hud_status.setWordWrap(True)
        self._hud_status.setStyleSheet(
            f"color: {HUD_GOLD}; font-family: {HUD_MONO}; font-size: 10px; "
            f"font-weight: 700; background: transparent;"
        )
        center_col.addWidget(self._hud_status)

        self._badges_row = QHBoxLayout()
        self._badges_row.setSpacing(5)
        self._badges_row.addStretch(1)
        center_col.addLayout(self._badges_row)

        self._hud_feed = QTextBrowser(self)
        self._hud_feed.setFrameShape(QFrame.Shape.NoFrame)
        self._hud_feed.setOpenExternalLinks(True)
        self._hud_feed.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._hud_feed.setFixedHeight(104)
        self._hud_feed.setStyleSheet(
            "QTextBrowser {"
            "  color: #FFFBEB; background: rgba(16, 11, 4, 220);"
            "  border: 1px solid rgba(255, 184, 28, 95); border-radius: 10px;"
            "  padding: 7px 10px; font-family: 'Segoe UI', sans-serif; font-size: 12.5px;"
            "}"
            "QScrollBar:vertical { width: 5px; background: transparent; margin: 4px 2px; }"
            "QScrollBar::handle:vertical { background: rgba(255, 184, 28, 145); border-radius: 2px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
        )
        self._hud_feed.setHtml(
            "<p style='margin:0; color:#FFE066;'>SIRVA online. Drag the 3D sphere to orbit, or say 'SIRVA'.</p>"
        )
        center_col.addWidget(self._hud_feed)

        cmd_row = QHBoxLayout()
        cmd_row.setSpacing(6)
        self._cmd_input = QLineEdit()
        self._cmd_input.setPlaceholderText("Issue tactical command to SIRVA...")
        self._cmd_input.setStyleSheet(
            f"QLineEdit {{ background: rgba(16, 11, 4, 225); color: #FFFBEB; "
            f"border: 1px solid rgba(255, 184, 28, 130); border-radius: 10px; "
            f"padding: 6px 10px; font-family: {HUD_MONO}; font-size: 11.5px; }}"
            f"QLineEdit:focus {{ border-color: {HUD_GOLD_BRIGHT}; }}"
        )
        self._cmd_input.returnPressed.connect(self._submit_cmd)
        cmd_row.addWidget(self._cmd_input, 1)

        send_btn = QPushButton("EXEC")
        send_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(255, 184, 28, 60); color: #FFFBEB; "
            f"border: 1px solid {HUD_GOLD}; border-radius: 10px; padding: 6px 12px; "
            f"font-family: {HUD_MONO}; font-size: 11px; font-weight: 700; }}"
            f"QPushButton:hover {{ background: {HUD_GOLD}; color: #0A0702; }}"
        )
        send_btn.clicked.connect(self._submit_cmd)
        cmd_row.addWidget(send_btn)
        center_col.addLayout(cmd_row)

        deck.addLayout(center_col, 1)

        # RIGHT WING: Clock, Weather & Tactical Quick Deck
        right_panel = QFrame(self)
        right_panel.setObjectName("hudPanel")
        right_panel.setFixedWidth(268)
        right_panel.setStyleSheet(self._panel_style())
        r_lay = QVBoxLayout(right_panel)
        r_lay.setContentsMargins(12, 10, 12, 10)
        r_lay.setSpacing(7)

        self._clock_label = QLabel("00:00:00")
        self._clock_label.setStyleSheet(
            f"color: #FFFBEB; font-family: {HUD_MONO}; font-size: 28px; font-weight: 700;"
        )
        r_lay.addWidget(self._clock_label)

        self._date_label = QLabel("---")
        self._date_label.setStyleSheet(f"color: {HUD_GOLD}; font-family: {HUD_MONO}; font-size: 11px;")
        r_lay.addWidget(self._date_label)

        self._weather_label = QLabel("ATMO: Scanning local atmosphere...")
        self._weather_label.setWordWrap(True)
        self._weather_label.setStyleSheet(
            f"color: #FFF3C4; background: rgba(24, 16, 4, 185); "
            f"border: 1px solid rgba(255, 184, 28, 70); border-radius: 8px; "
            f"padding: 7px 9px; font-family: {HUD_MONO}; font-size: 10.5px;"
        )
        r_lay.addWidget(self._weather_label)

        tact_hdr = QLabel("◈ TACTICAL COMMAND DECK")
        tact_hdr.setStyleSheet(f"color: {HUD_GOLD}; font-family: {HUD_MONO}; font-size: 11px; font-weight: 700;")
        r_lay.addWidget(tact_hdr)

        tact_btn_style = (
            f"QPushButton {{ background: rgba(255, 184, 28, 22); color: #FFF3C4; "
            f"border: 1px solid rgba(255, 184, 28, 95); border-radius: 8px; "
            f"padding: 6px 8px; font-family: {HUD_MONO}; font-size: 10.5px; font-weight: 600; text-align: left; }}"
            f"QPushButton:hover {{ background: rgba(255, 184, 28, 175); color: #0A0702; }}"
        )
        tactical_actions = [
            ("🎙️  VOICE LISTEN", "__mic__"),
            ("👁️  SCAN ACTIVE SCREEN", "__vision__"),
            ("⚡  FULL DIAGNOSTICS", "run diagnostics"),
            ("🔋  BATTERY HEALTH REPORT", "check battery health"),
            ("📚  TOGGLE STUDY MODE", "toggle study mode"),
            ("☁️  SYNC GOOGLE DRIVE", "sync to google drive"),
        ]
        for lbl, cmd in tactical_actions:
            btn = QPushButton(lbl)
            btn.setStyleSheet(tact_btn_style)
            if cmd == "__mic__":
                btn.clicked.connect(self.mic_clicked.emit)
            elif cmd == "__vision__":
                btn.clicked.connect(self.vision_clicked.emit)
            else:
                btn.clicked.connect(lambda _c=False, text=cmd: self.command_submitted.emit(text))
            r_lay.addWidget(btn)

        r_lay.addStretch(1)
        deck.addWidget(right_panel)
        root.addLayout(deck, 1)

    def _submit_cmd(self) -> None:
        text = self._cmd_input.text().strip()
        if not text:
            return
        self._cmd_input.clear()
        self.command_submitted.emit(text)

    def _on_anim_tick(self) -> None:
        if not self.isVisible():
            self._anim_timer.stop()
            return
        self.reactor.step_animation()

    def _refresh_telemetry(self) -> None:
        now = datetime.now()
        self._clock_label.setText(now.strftime("%H:%M:%S"))
        self._date_label.setText(now.strftime("%A, %b %d, %Y").upper())

        if psutil is None:
            return
        try:
            cpu = int(round(psutil.cpu_percent(interval=None)))
            self._cpu_label.setText(f"CPU OSCILLOSCOPE: {cpu}%")
            self._cpu_gauge.set_value(cpu, "NOMINAL" if cpu < 80 else "HIGH LOAD")
            self._cpu_spark.push_value(cpu)
            self.reactor.set_cpu_readout(cpu)
        except Exception:
            pass

        try:
            vm = psutil.virtual_memory()
            used_gb = vm.used / (1024**3)
            tot_gb = vm.total / (1024**3)
            self._ram_gauge.set_value(vm.percent, f"{used_gb:.1f}/{tot_gb:.0f} GB")
        except Exception:
            pass

        try:
            du = psutil.disk_usage("/")
            free_gb = du.free / (1024**3)
            self._disk_gauge.set_value(du.percent, f"{free_gb:.0f} GB FREE")
        except Exception:
            pass

        try:
            bat = psutil.sensors_battery()
            if bat is not None:
                pct = int(round(bat.percent))
                plug = "CHARGING" if bat.power_plugged else "BATTERY"
                self._bat_gauge.set_value(pct, plug)
            else:
                self._bat_gauge.set_value(100, "AC POWER")
        except Exception:
            pass

        try:
            nio = psutil.net_io_counters()
            ts = now.timestamp()
            if self._last_net_io is not None:
                dt = max(0.2, ts - self._last_net_io[0])
                dl_kbs = max(0.0, (nio.bytes_recv - self._last_net_io[1]) / 1024.0 / dt)
                ul_kbs = max(0.0, (nio.bytes_sent - self._last_net_io[2]) / 1024.0 / dt)
                self._net_label.setText(f"NET I/O: ↓ {dl_kbs:.0f} KB/s  ↑ {ul_kbs:.0f} KB/s")
            self._last_net_io = (ts, nio.bytes_recv, nio.bytes_sent)
        except Exception:
            pass

    def _apply_weather_text(self, txt: str) -> None:
        self._weather_label.setText(txt)

    def _fetch_weather_async(self) -> None:
        if self._weather_loaded:
            return
        self._weather_loaded = True

        def _emit_safe(msg: str) -> None:
            try:
                self._sig_weather_ready.emit(msg)
            except RuntimeError:
                pass

        def _worker() -> None:
            try:
                from sirva.tools.siri_cards import get_weather

                res = get_weather("")
                if res.get("ok"):
                    card = res.get("rich_card") or {}
                    loc = card.get("location") or card.get("city") or "Local"
                    icon = card.get("icon", "🌤️")
                    temp_c = card.get("temp_c")
                    temp_f = card.get("temp_f")
                    cond = card.get("condition", "")
                    hum = card.get("humidity")
                    wind = card.get("wind_kph")
                    temp_str = f"{temp_c}°C ({temp_f}°F)" if temp_c is not None else "--"
                    det_parts = []
                    if hum is not None:
                        det_parts.append(f"Hum {hum}%")
                    if wind is not None:
                        det_parts.append(f"Wind {wind} km/h")
                    details = " • ".join(det_parts)
                    txt = f"{icon} {str(loc).upper()}\n{temp_str} • {cond}\n{details}".strip()
                    _emit_safe(txt)
                else:
                    _emit_safe("ATMO: Offline — say 'weather in <city>'")
            except Exception:
                _emit_safe("ATMO: Telemetry standby")

        threading.Thread(target=_worker, name="SirvaHudWeather", daemon=True).start()

    @property
    def state(self) -> WaveState:
        return self.reactor._state

    @property
    def has_messages(self) -> bool:
        return bool(self._messages)

    @staticmethod
    def _format_html(text: str) -> str:
        escaped = html.escape(text)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
        escaped = re.sub(
            r"`([^`]+)`",
            r"<code style='background:rgba(255,184,28,28); padding:1px 4px; border-radius:3px;'>\1</code>",
            escaped,
        )
        return escaped.replace("\n", "<br/>")

    def _render_feed(self) -> None:
        if not self._messages:
            self._hud_feed.setHtml(
                "<p style='margin:0; color:#FFE066;'>SIRVA online. Drag the 3D sphere to orbit, or say 'SIRVA'.</p>"
            )
            return
        blocks: list[str] = []
        for role, text in self._messages[-30:]:
            fmt = self._format_html(text)
            if role == "user":
                blocks.append(
                    f"<p style='margin:0 0 5px 0; color:#22D3EE; font-size:11.5px;'>"
                    f"<b>YOU:</b> <i>“{fmt}”</i></p>"
                )
            else:
                blocks.append(
                    f"<p style='margin:0 0 6px 0; color:#FFFBEB; font-size:12.5px;'>"
                    f"<b style='color:#FFB81C;'>SIRVA:</b> {fmt}</p>"
                )
        self._hud_feed.setHtml("".join(blocks))
        sb = self._hud_feed.verticalScrollBar()
        sb.setValue(sb.maximum())

    def load_messages(self, messages: list[tuple[str, str]]) -> None:
        """Restore persisted ('user'|'sirva', text) conversation turns on launch."""
        restored: list[tuple[str, str]] = []
        for role, text in messages or []:
            r = "user" if str(role).lower() == "user" else "sirva"
            cleaned = (text or "").strip()
            if cleaned:
                restored.append((r, cleaned))
        self._streaming_active = False
        self._messages = restored[-40:]
        self._render_feed()

    def append_user_message(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        self._streaming_active = False
        self._messages.append(("user", cleaned))
        if len(self._messages) > 40:
            self._messages = self._messages[-40:]
        self._render_feed()

    def update_streaming_assistant_message(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if self._streaming_active and self._messages and self._messages[-1][0] == "sirva":
            self._messages[-1] = ("sirva", cleaned)
        else:
            self._streaming_active = True
            self._messages.append(("sirva", cleaned))
        self._render_feed()

    def append_assistant_message(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if self._streaming_active and self._messages and self._messages[-1][0] == "sirva":
            self._messages[-1] = ("sirva", cleaned)
            self._streaming_active = False
        else:
            self._messages.append(("sirva", cleaned))
            if len(self._messages) > 40:
                self._messages = self._messages[-40:]
        self._render_feed()

    def set_badges(self, badges: list[str]) -> None:
        while self._badges_row.count() > 1:
            item = self._badges_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for b in (badges or [])[:4]:
            pill = QLabel(b)
            pill.setStyleSheet(
                f"color: {HUD_GOLD_BRIGHT}; background: rgba(255, 184, 28, 26); "
                f"border: 1px solid rgba(255, 184, 28, 125); border-radius: 4px; "
                f"padding: 1px 6px; font-family: {HUD_MONO}; font-size: 9.5px; font-weight: 700;"
            )
            self._badges_row.insertWidget(self._badges_row.count() - 1, pill)

    def reset_conversation(self) -> None:
        self._streaming_active = False
        self._messages.clear()
        self.set_badges([])
        self._render_feed()

    def show_hud(self) -> None:
        if not self.isVisible():
            screen = QApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                x = geo.x() + (geo.width() - self.width()) // 2
                y = geo.y() + (geo.height() - self.height()) // 2
                self.move(x, y)
        self._refresh_telemetry()
        self._fetch_weather_async()
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        if not self._telemetry_timer.isActive():
            self._telemetry_timer.start()
        self.show()
        self.raise_()

    def hide_hud(self) -> None:
        self._anim_timer.stop()
        self._telemetry_timer.stop()
        self.hide()
        self.closed.emit()

    def closeEvent(self, event) -> None:
        """Keep the active conversation alive when closed via OS / Alt+F4 by minimizing to tray."""
        event.ignore()
        self.hide_hud()

    def set_state(self, state: WaveState, status_text: str) -> None:
        self.reactor.set_state(state)
        self._hud_status.setText(status_text.upper())

    def set_audio_level(self, level: float) -> None:
        if self.isVisible():
            self.reactor.set_audio_level(level)

    def set_feed_text(self, text: str) -> None:
        cleaned = (text or "").strip()
        if cleaned:
            self._messages = [("sirva", cleaned)]
            self._streaming_active = False
            self._render_feed()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(4, 4, -4, -4)
        path = QPainterPath()
        path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()), 22.0, 22.0)

        bg = QLinearGradient(0, 0, float(self.width()), float(self.height()))
        bg.setColorAt(0.0, QColor(10, 7, 3, 246))
        bg.setColorAt(0.5, QColor(18, 12, 4, 244))
        bg.setColorAt(1.0, QColor(9, 7, 3, 247))
        painter.fillPath(path, bg)

        # Golden J.A.R.V.I.S. holographic double-rim border
        painter.setPen(QPen(QColor(255, 184, 28, 195), 1.8))
        painter.drawPath(path)

        inner = rect.adjusted(5, 5, -5, -5)
        inner_path = QPainterPath()
        inner_path.addRoundedRect(float(inner.x()), float(inner.y()), float(inner.width()), float(inner.height()), 18.0, 18.0)
        painter.setPen(QPen(QColor(255, 224, 102, 58), 1.0))
        painter.drawPath(inner_path)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide_hud()
            return
        super().keyPressEvent(event)

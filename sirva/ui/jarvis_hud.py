"""SIRVA 3D Holographic J.A.R.V.I.S. OS HUD — Adaptive Yellow (Standby) to Light Blue Tech (Active).

Inspired by Iron Man's 3D holographic J.A.R.V.I.S. interface:
- **Standby / Not Called (`WaveState.IDLE`)**: Warm Golden-Yellow holographic J.A.R.V.I.S. palette.
- **Called / Active (`LISTENING` / `THINKING` / `SPEAKING` / `VISION`)**: Transforms smoothly into
  glowing **Light Blue Futuristic Technology J.A.R.V.I.S.** across the 3D sphere, borders, panels,
  radial gauges, oscilloscope, buttons, and chat deck!
- **DPI-Safe Responsive Sizing**: Automatically fits within the active display's available geometry
  without clipping any buttons, tactical controls, weather text, or command input bar.
- **Zero idle CPU when hidden**: animation & telemetry timers run ONLY while the HUD is visible.
"""

from __future__ import annotations

import collections
from datetime import datetime
import html
import math
import re
import threading
import time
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
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from sirva.ui.waveform import WaveState

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


# Idle (Standby / Not Called) Golden-Yellow J.A.R.V.I.S. Palette
HUD_GOLD = "#FFB81C"
HUD_GOLD_BRIGHT = "#FFE066"
HUD_GOLD_PALE = "#FFF3C4"
HUD_AMBER = "#F59E0B"

# Active (Called) Futuristic Light-Blue Technology J.A.R.V.I.S. Palette
HUD_BLUE = "#38BDF8"
HUD_BLUE_BRIGHT = "#7DD3FC"
HUD_BLUE_CYAN = "#00E5FF"
HUD_BLUE_PALE = "#E0F2FE"

HUD_CYAN = "#22D3EE"
HUD_EMERALD = "#34D399"
HUD_MONO = "'Consolas', 'Cascadia Mono', 'Courier New', monospace"


def _rotate_3d(x: float, y: float, z: float, rx: float, ry: float, rz: float) -> tuple[float, float, float]:
    """Rotate a 3D point around X, Y, then Z axes (radians)."""
    cy, sy = math.cos(ry), math.sin(ry)
    x1 = x * cy + z * sy
    z1 = -x * sy + z * cy
    cx, sx = math.cos(rx), math.sin(rx)
    y2 = y * cx - z1 * sx
    z2 = y * sx + z1 * cx
    cz, sz = math.cos(rz), math.sin(rz)
    x3 = x1 * cz - y2 * sz
    y3 = x1 * sz + y2 * cz
    return x3, y3, z2


class SparklineWidget(QWidget):
    """Real-time glowing telemetry oscilloscope graph (Golden Yellow idle -> Light Blue active)."""

    def __init__(self, max_points: int = 36, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values: collections.deque[float] = collections.deque([0.0] * max_points, maxlen=max_points)
        self._tech_active: bool = False
        self.setFixedHeight(36)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_tech_mode(self, active: bool) -> None:
        if self._tech_active != bool(active):
            self._tech_active = bool(active)
            self.update()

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

        if self._tech_active:
            grid_col = QColor(56, 189, 248, 46)
            fill_top = QColor(0, 229, 255, 105)
            fill_bot = QColor(56, 189, 248, 12)
            line_col = QColor(125, 211, 252, 240)
        else:
            grid_col = QColor(255, 184, 28, 36)
            fill_top = QColor(255, 184, 28, 105)
            fill_bot = QColor(255, 184, 28, 10)
            line_col = QColor(255, 224, 102, 235)

        painter.setPen(QPen(grid_col, 1.0))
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
        grad.setColorAt(0.0, fill_top)
        grad.setColorAt(1.0, fill_bot)
        painter.fillPath(fill_path, grad)

        painter.setPen(QPen(line_col, 1.6))
        painter.drawPath(poly_path)
        painter.end()


class RadialGaugeWidget(QWidget):
    """Iron Man suit-style circular radial arc gauge (Golden Yellow idle -> Light Blue Tech active)."""

    def __init__(self, label: str, accent: str = HUD_GOLD, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self._accent = accent
        self._value: float = 0.0
        self._subtext: str = "--"
        self._tech_active: bool = False
        self.setFixedSize(104, 84)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_tech_mode(self, active: bool) -> None:
        if self._tech_active != bool(active):
            self._tech_active = bool(active)
            self.update()

    def set_value(self, pct: float, subtext: str = "") -> None:
        self._value = max(0.0, min(100.0, float(pct)))
        self._subtext = subtext or f"{int(round(self._value))}%"
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h * 0.41
        r = min(w, h) * 0.33

        rect = QRectF(cx - r, cy - r, r * 2.0, r * 2.0)
        track_col = QColor(56, 189, 248, 48) if self._tech_active else QColor(255, 184, 28, 40)
        track_pen = QPen(track_col, 4.6)
        track_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(track_pen)
        painter.drawArc(rect, 210 * 16, -240 * 16)

        is_warn = self._value >= 85.0 and self._label != "POWER"
        if is_warn:
            col = QColor("#FB7185")
        elif self._tech_active:
            if self._label == "POWER":
                col = QColor(HUD_EMERALD)
            elif self._label == "MEMORY":
                col = QColor(HUD_BLUE_CYAN)
            else:
                col = QColor(HUD_BLUE)
        else:
            col = QColor(self._accent)
        arc_pen = QPen(col, 4.8)
        arc_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(arc_pen)
        span = int(round(-240.0 * (self._value / 100.0) * 16.0))
        painter.drawArc(rect, 210 * 16, span)

        ring_col = QColor(125, 211, 252, 85) if self._tech_active else QColor(255, 224, 102, 75)
        painter.setPen(QPen(ring_col, 1.0))
        painter.drawEllipse(QPointF(cx, cy), r - 5.8, r - 5.8)

        painter.setPen(QColor("#F0F9FF" if self._tech_active else "#FFFBEB"))
        val_font = QFont("Consolas")
        val_font.setPixelSize(11)
        val_font.setBold(True)
        painter.setFont(val_font)
        painter.drawText(QRectF(cx - r, cy - 9, r * 2.0, 18), Qt.AlignmentFlag.AlignCenter, f"{int(round(self._value))}%")

        lbl_font = QFont("Consolas")
        lbl_font.setPixelSize(9)
        lbl_font.setBold(True)
        painter.setPen(QColor(HUD_BLUE if self._tech_active else HUD_GOLD))
        painter.setFont(lbl_font)
        painter.drawText(QRectF(0, h - 23, w, 12), Qt.AlignmentFlag.AlignCenter, self._label)

        sub_font = QFont("Consolas")
        sub_font.setPixelSize(8)
        painter.setPen(QColor(HUD_BLUE_PALE if self._tech_active else HUD_GOLD_PALE))
        painter.setFont(sub_font)
        painter.drawText(QRectF(0, h - 12, w, 11), Qt.AlignmentFlag.AlignCenter, self._subtext)
        painter.end()


class ArcReactorWidget(QWidget):
    """Interactive 3D J.A.R.V.I.S. Holographic Neural Matrix Sphere for SIRVA.

    - Yellow / Gold when standby (`WaveState.IDLE`).
    - Futuristic Light Blue Technology J.A.R.V.I.S. when called (`LISTENING`, `THINKING`, `SPEAKING`, `VISION`).
    - Slowly rotates in true 3D perspective; drag to spin freely with inertia; scroll to zoom; click to speak.
    """

    clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(216, 216)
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

    @staticmethod
    def _build_rot_matrix(rx: float, ry: float, rz: float) -> tuple[float, float, float, float, float, float, float, float, float]:
        """Precompute 3x3 rotation matrix (Ry -> Rx -> Rz) once per frame instead of 2,000+ sin/cos calls."""
        cy, sy = math.cos(ry), math.sin(ry)
        cx, sx = math.cos(rx), math.sin(rx)
        cz, sz = math.cos(rz), math.sin(rz)
        # x1 = x*cy + z*sy, y1 = y, z1 = -x*sy + z*cy
        # y2 = y*cx - z1*sx = x*(sy*sx) + y*cx + z*(-cy*sx)
        # z2 = y*sx + z1*cx = x*(-sy*cx) + y*sx + z*(cy*cx)
        # x3 = x1*cz - y2*sz, y3 = x1*sz + y2*cz
        m00 = cy * cz - sy * sx * sz
        m01 = -cx * sz
        m02 = sy * cz + cy * sx * sz
        m10 = cy * sz + sy * sx * cz
        m11 = cx * cz
        m12 = sy * sz - cy * sx * cz
        m20 = -sy * cx
        m21 = sx
        m22 = cy * cx
        return (m00, m01, m02, m10, m11, m12, m20, m21, m22)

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
        rot_mat: tuple[float, float, float, float, float, float, float, float, float],
    ) -> None:
        """Project and render a segmented 3D orbital ring in perspective using precomputed matrices."""
        m00, m01, m02, m10, m11, m12, m20, m21, m22 = rot_mat
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = self._build_rot_matrix(tilt_x, tilt_y, 0.0)
        steps_per_seg = 6
        seg_angle = (2.0 * math.pi) / float(segments)
        r_base, g_base, b_base = base_col.red(), base_col.green(), base_col.blue()
        for seg in range(segments):
            start_a = spin + seg * seg_angle
            span_a = seg_angle * arc_ratio
            prev: tuple[float, float, float] | None = None
            for k in range(steps_per_seg + 1):
                a = start_a + (span_a * k) / float(steps_per_seg)
                ca, sa = math.cos(a), math.sin(a)
                tx = t00 * ca + t01 * sa
                ty = t10 * ca + t11 * sa
                tz = t20 * ca + t21 * sa
                px = m00 * tx + m01 * ty + m02 * tz
                py = m10 * tx + m11 * ty + m12 * tz
                pz = m20 * tx + m21 * ty + m22 * tz
                sx, sy, _sc = self._project(px, py, pz, cx, cy, radius)
                if prev is not None:
                    depth = max(0.0, min(1.0, (pz + 1.15) / 2.3))
                    col = QColor(r_base, g_base, b_base, int(48 + 195 * depth))
                    painter.setPen(QPen(col, pen_width * (0.65 + 0.55 * depth)))
                    painter.drawLine(QPointF(prev[0], prev[1]), QPointF(sx, sy))
                prev = (sx, sy, pz)

    def _active_palette(self) -> tuple[QColor, QColor]:
        """Return (primary, bright) QColors: Golden Yellow when IDLE, Light Blue Tech when called."""
        if self._state == WaveState.IDLE:
            return QColor("#FFB81C"), QColor("#FFE580")
        if self._state == WaveState.LISTENING:
            return QColor("#38BDF8"), QColor("#00E5FF")
        if self._state == WaveState.THINKING:
            return QColor("#0EA5E9"), QColor("#BAE6FD")
        if self._state == WaveState.VISION:
            return QColor("#38BDF8"), QColor("#67E8F9")
        # SPEAKING
        return QColor("#38BDF8"), QColor("#7DD3FC")

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0
        base_r = (min(w, h) * 0.34) * self._zoom

        is_called = self._state != WaveState.IDLE
        primary, bright = self._active_palette()
        rot_mat = self._build_rot_matrix(self._rot_x, self._rot_y, self._rot_z)
        m00, m01, m02, m10, m11, m12, m20, m21, m22 = rot_mat

        # 1. Volumetric holographic ambient aura
        aura_r = base_r * (1.35 + 0.14 * self._smooth_level)
        aura = QRadialGradient(cx, cy, aura_r)
        c0 = QColor(bright)
        c0.setAlpha(int(85 + 95 * self._smooth_level))
        c1 = QColor(primary)
        c1.setAlpha(46)
        aura.setColorAt(0.0, c0)
        aura.setColorAt(0.42, c1)
        aura.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(aura)
        painter.drawEllipse(QPointF(cx, cy), aura_r, aura_r)

        # 2. Outer 3D tilted heavy segmented holographic matrix rings
        self._draw_3d_ring(
            painter, cx, cy, base_r * 1.18,
            tilt_x=0.38, tilt_y=0.22, spin=self._ring_phase,
            segments=6, arc_ratio=0.72, base_col=primary, pen_width=4.0,
            rot_mat=rot_mat,
        )
        self._draw_3d_ring(
            painter, cx, cy, base_r * 1.06,
            tilt_x=-0.52, tilt_y=0.45, spin=-self._ring_phase * 1.35,
            segments=8, arc_ratio=0.58, base_col=bright, pen_width=2.1,
            rot_mat=rot_mat,
        )
        self._draw_3d_ring(
            painter, cx, cy, base_r * 0.90,
            tilt_x=1.05, tilt_y=-0.35, spin=self._ring_phase * 1.85,
            segments=12, arc_ratio=0.48, base_col=primary, pen_width=1.6,
            rot_mat=rot_mat,
        )

        # 3. Project all 76 3D Fibonacci neural nodes using precomputed matrix
        pulse_scale = 0.72 * (1.0 + 0.08 * self._smooth_level)
        r_scaled = base_r * pulse_scale
        projected: list[tuple[float, float, float, float]] = []
        for nx, ny, nz in self._nodes:
            rx = m00 * nx + m01 * ny + m02 * nz
            ry = m10 * nx + m11 * ny + m12 * nz
            rz = m20 * nx + m21 * ny + m22 * nz
            sx, sy, sc = self._project(rx, ry, rz, cx, cy, r_scaled)
            projected.append((sx, sy, rz, sc))

        # 4. Draw 3D synaptic filament web
        pr, pg, pb = primary.red(), primary.green(), primary.blue()
        br, bg, bb = bright.red(), bright.green(), bright.blue()
        for i, j in self._edges:
            x1, y1, z1, _ = projected[i]
            x2, y2, z2, _ = projected[j]
            avg_z = 0.5 * (z1 + z2)
            depth = max(0.0, min(1.0, (avg_z + 1.0) * 0.5))
            alpha = int(24 + 135 * depth)
            col = QColor(br, bg, bb, alpha) if depth > 0.62 else QColor(pr, pg, pb, alpha)
            painter.setPen(QPen(col, 0.7 + 1.0 * depth))
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 5. Depth-sorted glowing 3D neural nodes
        order = sorted(range(len(projected)), key=lambda idx: projected[idx][2])
        painter.setPen(Qt.PenStyle.NoPen)
        for idx in order:
            sx, sy, rz, sc = projected[idx]
            depth = max(0.0, min(1.0, (rz + 1.0) * 0.5))
            nr = (1.3 + 2.1 * depth) * (0.9 + 0.25 * self._smooth_level)
            col = QColor(bright if depth > 0.58 else primary)
            col.setAlpha(int(70 + 185 * depth))
            painter.setBrush(col)
            painter.drawEllipse(QPointF(sx, sy), nr, nr)

        # 6. Inner glowing plasma core + dark backing pill for razor-sharp label
        core_r = base_r * (0.36 + 0.06 * self._smooth_level)
        core_grad = QRadialGradient(cx, cy, core_r)
        core_center = QColor(224, 247, 255, 220) if is_called else QColor(255, 251, 235, 215)
        core_grad.setColorAt(0.0, core_center)
        core_grad.setColorAt(0.5, QColor(primary.red(), primary.green(), primary.blue(), 135))
        core_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(core_grad)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

        painter.setBrush(QColor(4, 16, 32, 178) if is_called else QColor(12, 8, 2, 165))
        painter.drawEllipse(QPointF(cx, cy), 32.0, 19.0)

        lbl_font = QFont("Consolas")
        lbl_font.setPixelSize(12)
        lbl_font.setBold(True)
        painter.setPen(QColor("#F0F9FF" if is_called else "#FFFBEB"))
        painter.setFont(lbl_font)
        state_lbl = {
            WaveState.IDLE: "SIRVA",
            WaveState.LISTENING: "LISTEN",
            WaveState.THINKING: "THINK",
            WaveState.VISION: "SCAN",
            WaveState.SPEAKING: "SPEAK",
        }.get(self._state, "SIRVA")
        painter.drawText(QRectF(cx - 42, cy - 16, 84, 17), Qt.AlignmentFlag.AlignCenter, state_lbl)

        cpu_font = QFont("Consolas")
        cpu_font.setPixelSize(9)
        cpu_font.setBold(True)
        painter.setPen(QColor(HUD_BLUE_BRIGHT if is_called else HUD_GOLD_BRIGHT))
        painter.setFont(cpu_font)
        painter.drawText(QRectF(cx - 42, cy + 1, 84, 14), Qt.AlignmentFlag.AlignCenter, f"CPU {self._cpu_readout}%")
        painter.end()


class JarvisHudWindow(QWidget):
    """Frameless translucent 3D J.A.R.V.I.S. OS Desktop HUD — Golden Yellow standby, Light Blue Tech active."""

    mic_clicked = pyqtSignal()
    vision_clicked = pyqtSignal()
    memory_clicked = pyqtSignal()
    new_chat_clicked = pyqtSignal()
    settings_clicked = pyqtSignal()
    command_submitted = pyqtSignal(str)
    closed = pyqtSignal()
    _sig_weather_ready = pyqtSignal(str)
    _sig_telemetry_ready = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        self._drag_offset: QPoint | None = None
        self._last_net_io: tuple[float, int, int] | None = None
        self._weather_loaded = False
        self._telemetry_busy = False
        self._last_stream_render: float = 0.0
        self._messages: list[tuple[str, str]] = []
        self._streaming_active = False
        self._tech_active = False

        self.setWindowTitle("SIRVA // 3D NEURAL OS")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(860, 520)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)  # ~30 FPS smooth low-CPU 3D holographic rotation
        self._anim_timer.timeout.connect(self._on_anim_tick)

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1200)  # Async background CPU/RAM/Disk/Battery/Net + instant clock
        self._telemetry_timer.timeout.connect(self._refresh_telemetry)

        self._sig_weather_ready.connect(self._apply_weather_text)
        self._sig_telemetry_ready.connect(self._apply_telemetry_snapshot)
        self._build_ui()
        self._apply_theme(active=False)
        self._fit_window_size()

    @property
    def is_tech_blue_active(self) -> bool:
        """True when SIRVA is called/active (Light Blue Tech J.A.R.V.I.S.), False when idle (Golden Yellow)."""
        return self._tech_active

    def _fit_window_size(self) -> None:
        """Size HUD cleanly so NO child widget, button, or command bar is ever clipped at any Windows DPI."""
        hint = self.sizeHint().expandedTo(self.minimumSizeHint())
        target_w = max(960, hint.width() + 8)
        target_h = max(576, hint.height() + 8)
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            if geo.width() > 320 and geo.height() > 240:
                target_w = min(target_w, max(860, geo.width() - 32))
                target_h = min(target_h, max(520, geo.height() - 40))
        self.resize(target_w, target_h)

    def _panel_style(self, active: bool = False) -> str:
        if active:
            return (
                "QFrame#hudPanel {"
                "  background-color: rgba(5, 18, 34, 215);"
                "  border: 1px solid rgba(56, 189, 248, 130);"
                "  border-radius: 12px;"
                "}"
            )
        return (
            "QFrame#hudPanel {"
            "  background-color: rgba(16, 11, 4, 210);"
            "  border: 1px solid rgba(255, 184, 28, 110);"
            "  border-radius: 12px;"
            "}"
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 11, 14, 12)
        root.setSpacing(8)

        # --- Top Holographic SIRVA OS Telemetry Header Bar ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self._top_title = QLabel("◈ SIRVA // 3D NEURAL OS  v5.0")
        top_bar.addWidget(self._top_title)
        top_bar.addStretch(1)

        # Ignored horizontal policy ensures long operator/model text NEVER pushes right buttons off-screen
        self._user_tag = QLabel("VIVENCIO MICHAEL ARANETA | GEMINI 4")
        self._user_tag.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._user_tag.setMinimumWidth(0)
        self._user_tag.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top_bar.addWidget(self._user_tag, 1)

        self._mem_btn = QPushButton("MEM")
        self._mem_btn.setToolTip("View learned memory, voice dataset & OpenJarvis")
        self._mem_btn.clicked.connect(self.memory_clicked.emit)
        top_bar.addWidget(self._mem_btn)

        self._new_btn = QPushButton("NEW")
        self._new_btn.setToolTip("Start fresh conversation")
        self._new_btn.clicked.connect(self.new_chat_clicked.emit)
        top_bar.addWidget(self._new_btn)

        self._set_btn = QPushButton("⚙")
        self._set_btn.setFixedSize(26, 26)
        self._set_btn.setToolTip("SIRVA Settings")
        self._set_btn.clicked.connect(self.settings_clicked.emit)
        top_bar.addWidget(self._set_btn)

        self._close_btn = QPushButton("✕")
        self._close_btn.setFixedSize(26, 26)
        self._close_btn.setToolTip("Minimize SIRVA HUD to tray (Esc)")
        self._close_btn.clicked.connect(self.hide_hud)
        top_bar.addWidget(self._close_btn)
        root.addLayout(top_bar)

        # --- Main 3-Column Holographic Deck (Left Telemetry | Center 3D Sphere | Right Tactical) ---
        deck = QHBoxLayout()
        deck.setSpacing(10)

        # LEFT WING: System Telemetry
        self._left_panel = QFrame(self)
        self._left_panel.setObjectName("hudPanel")
        self._left_panel.setFixedWidth(244)
        l_lay = QVBoxLayout(self._left_panel)
        l_lay.setContentsMargins(10, 9, 10, 9)
        l_lay.setSpacing(6)

        self._left_hdr = QLabel("◈ SYSTEM TELEMETRY")
        l_lay.addWidget(self._left_hdr)

        g_row1 = QHBoxLayout()
        g_row1.setSpacing(4)
        self._cpu_gauge = RadialGaugeWidget("CPU CORE", HUD_GOLD, parent=self._left_panel)
        self._ram_gauge = RadialGaugeWidget("MEMORY", HUD_GOLD_BRIGHT, parent=self._left_panel)
        g_row1.addWidget(self._cpu_gauge)
        g_row1.addWidget(self._ram_gauge)
        l_lay.addLayout(g_row1)

        g_row2 = QHBoxLayout()
        g_row2.setSpacing(4)
        self._disk_gauge = RadialGaugeWidget("STORAGE", HUD_CYAN, parent=self._left_panel)
        self._bat_gauge = RadialGaugeWidget("POWER", HUD_EMERALD, parent=self._left_panel)
        g_row2.addWidget(self._disk_gauge)
        g_row2.addWidget(self._bat_gauge)
        l_lay.addLayout(g_row2)

        self._cpu_label = QLabel("CPU OSCILLOSCOPE: --%")
        l_lay.addWidget(self._cpu_label)
        self._cpu_spark = SparklineWidget(parent=self._left_panel)
        l_lay.addWidget(self._cpu_spark)

        self._net_label = QLabel("NET I/O: ↓ 0 KB/s  ↑ 0 KB/s")
        l_lay.addWidget(self._net_label)
        l_lay.addStretch(1)
        deck.addWidget(self._left_panel)

        # CENTER: Interactive 3D Neural Matrix Sphere + Live Feed + Command Bar
        center_col = QVBoxLayout()
        center_col.setSpacing(6)

        self.reactor = ArcReactorWidget(self)
        self.reactor.clicked.connect(self.mic_clicked.emit)
        center_col.addWidget(self.reactor, alignment=Qt.AlignmentFlag.AlignCenter)

        self._hud_status = QLabel("DRAG TO ORBIT 3D MATRIX • CLICK OR SAY 'SIRVA'")
        self._hud_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hud_status.setWordWrap(True)
        center_col.addWidget(self._hud_status)

        self._badges_row = QHBoxLayout()
        self._badges_row.setSpacing(5)
        self._badges_row.addStretch(1)
        center_col.addLayout(self._badges_row)

        self._hud_feed = QTextBrowser(self)
        self._hud_feed.setFrameShape(QFrame.Shape.NoFrame)
        self._hud_feed.setOpenExternalLinks(True)
        self._hud_feed.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._hud_feed.setMinimumHeight(96)
        self._hud_feed.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._hud_feed.setHtml(
            "<p style='margin:0; color:#FFE066;'>SIRVA online. Drag the 3D sphere to orbit, or say 'SIRVA'.</p>"
        )
        center_col.addWidget(self._hud_feed, 1)

        cmd_row = QHBoxLayout()
        cmd_row.setSpacing(6)
        self._cmd_input = QLineEdit()
        self._cmd_input.setPlaceholderText("Issue tactical command to SIRVA...")
        self._cmd_input.setMinimumHeight(32)
        self._cmd_input.returnPressed.connect(self._submit_cmd)
        cmd_row.addWidget(self._cmd_input, 1)

        self._send_btn = QPushButton("EXEC")
        self._send_btn.setMinimumHeight(32)
        self._send_btn.clicked.connect(self._submit_cmd)
        cmd_row.addWidget(self._send_btn)
        center_col.addLayout(cmd_row)

        deck.addLayout(center_col, 1)

        # RIGHT WING: Clock, Weather & Tactical Quick Deck
        self._right_panel = QFrame(self)
        self._right_panel.setObjectName("hudPanel")
        self._right_panel.setFixedWidth(244)
        r_lay = QVBoxLayout(self._right_panel)
        r_lay.setContentsMargins(10, 9, 10, 9)
        r_lay.setSpacing(6)

        self._clock_label = QLabel("00:00:00")
        r_lay.addWidget(self._clock_label)

        self._date_label = QLabel("---")
        r_lay.addWidget(self._date_label)

        self._weather_label = QLabel("ATMO: Scanning local atmosphere...")
        self._weather_label.setWordWrap(True)
        r_lay.addWidget(self._weather_label)

        self._tact_hdr = QLabel("◈ TACTICAL COMMAND DECK")
        r_lay.addWidget(self._tact_hdr)

        self._tact_buttons: list[QPushButton] = []
        tactical_actions = [
            ("🎙️  VOICE LISTEN", "__mic__"),
            ("👁️  SCAN SCREEN", "__vision__"),
            ("⚡  DIAGNOSTICS", "run diagnostics"),
            ("🔋  BATTERY HEALTH", "check battery health"),
            ("📚  STUDY MODE", "toggle study mode"),
            ("☁️  SYNC DRIVE", "sync to google drive"),
        ]
        for lbl, cmd in tactical_actions:
            btn = QPushButton(lbl)
            if cmd == "__mic__":
                btn.clicked.connect(self.mic_clicked.emit)
            elif cmd == "__vision__":
                btn.clicked.connect(self.vision_clicked.emit)
            else:
                btn.clicked.connect(lambda _c=False, text=cmd: self.command_submitted.emit(text))
            self._tact_buttons.append(btn)
            r_lay.addWidget(btn)

        r_lay.addStretch(1)
        deck.addWidget(self._right_panel)
        root.addLayout(deck, 1)

    def _apply_theme(self, active: bool) -> None:
        """Apply Golden Yellow palette when idle (not called) or Light Blue Tech J.A.R.V.I.S. when called."""
        self._tech_active = bool(active)

        if active:
            accent = HUD_BLUE
            bright = HUD_BLUE_BRIGHT
            pale = HUD_BLUE_PALE
            text_main = "#F0F9FF"
            rgba_accent = "56, 189, 248"
            bg_box = "rgba(5, 18, 34, 222)"
            bg_weather = "rgba(7, 25, 46, 195)"
            hover_text = "#03101F"
        else:
            accent = HUD_GOLD
            bright = HUD_GOLD_BRIGHT
            pale = HUD_GOLD_PALE
            text_main = "#FFFBEB"
            rgba_accent = "255, 184, 28"
            bg_box = "rgba(16, 11, 4, 220)"
            bg_weather = "rgba(24, 16, 4, 185)"
            hover_text = "#0A0702"

        self._top_title.setStyleSheet(
            f"color: {accent}; font-family: {HUD_MONO}; font-size: 12px; "
            f"font-weight: 700; letter-spacing: 1.2px; background: transparent;"
        )
        self._user_tag.setStyleSheet(
            f"color: {pale}; font-family: {HUD_MONO}; font-size: 9.5px; background: transparent;"
        )

        top_btn_style = (
            f"QPushButton {{ background: rgba({rgba_accent}, 28); color: {bright}; "
            f"border: 1px solid rgba({rgba_accent}, 125); border-radius: 6px; "
            f"font-family: {HUD_MONO}; font-size: 10px; font-weight: 700; padding: 3px 7px; }}"
            f"QPushButton:hover {{ background: {accent}; color: {hover_text}; }}"
        )
        for b in (self._mem_btn, self._new_btn, self._set_btn):
            b.setStyleSheet(top_btn_style)

        self._close_btn.setStyleSheet(
            f"QPushButton {{ background: rgba({rgba_accent}, 32); color: {pale}; "
            f"border: 1px solid rgba({rgba_accent}, 135); border-radius: 13px; font-weight: 700; }}"
            "QPushButton:hover { background: rgba(244, 63, 94, 185); color: white; border-color: #FB7185; }"
        )

        panel_css = self._panel_style(active=active)
        self._left_panel.setStyleSheet(panel_css)
        self._right_panel.setStyleSheet(panel_css)

        hdr_css = f"color: {accent}; font-family: {HUD_MONO}; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px;"
        self._left_hdr.setStyleSheet(hdr_css)
        self._tact_hdr.setStyleSheet(hdr_css)

        self._cpu_label.setStyleSheet(f"color: {pale}; font-family: {HUD_MONO}; font-size: 9.5px;")
        self._net_label.setStyleSheet(f"color: {bright}; font-family: {HUD_MONO}; font-size: 10px;")

        self._hud_status.setStyleSheet(
            f"color: {bright if active else accent}; font-family: {HUD_MONO}; font-size: 10px; "
            f"font-weight: 700; background: transparent;"
        )

        self._hud_feed.setStyleSheet(
            f"QTextBrowser {{"
            f"  color: {text_main}; background: {bg_box};"
            f"  border: 1px solid rgba({rgba_accent}, 115); border-radius: 10px;"
            f"  padding: 6px 9px; font-family: 'Segoe UI', sans-serif; font-size: 12px;"
            f"}}"
            f"QScrollBar:vertical {{ width: 5px; background: transparent; margin: 4px 2px; }}"
            f"QScrollBar::handle:vertical {{ background: rgba({rgba_accent}, 150); border-radius: 2px; }}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}"
        )

        self._cmd_input.setStyleSheet(
            f"QLineEdit {{ background: {bg_box}; color: {text_main}; "
            f"border: 1px solid rgba({rgba_accent}, 140); border-radius: 9px; "
            f"padding: 5px 9px; font-family: {HUD_MONO}; font-size: 11px; }}"
            f"QLineEdit:focus {{ border-color: {bright}; }}"
        )
        self._send_btn.setStyleSheet(
            f"QPushButton {{ background: rgba({rgba_accent}, 62); color: {text_main}; "
            f"border: 1px solid {accent}; border-radius: 9px; padding: 5px 11px; "
            f"font-family: {HUD_MONO}; font-size: 10.5px; font-weight: 700; }}"
            f"QPushButton:hover {{ background: {accent}; color: {hover_text}; }}"
        )

        self._clock_label.setStyleSheet(
            f"color: {text_main}; font-family: {HUD_MONO}; font-size: 22px; font-weight: 700;"
        )
        self._date_label.setStyleSheet(f"color: {accent}; font-family: {HUD_MONO}; font-size: 10px;")
        self._weather_label.setStyleSheet(
            f"color: {pale}; background: {bg_weather}; "
            f"border: 1px solid rgba({rgba_accent}, 85); border-radius: 8px; "
            f"padding: 5px 7px; font-family: {HUD_MONO}; font-size: 9.5px;"
        )

        tact_btn_style = (
            f"QPushButton {{ background: rgba({rgba_accent}, 24); color: {pale}; "
            f"border: 1px solid rgba({rgba_accent}, 105); border-radius: 7px; "
            f"padding: 5px 7px; font-family: {HUD_MONO}; font-size: 10px; font-weight: 600; text-align: left; }}"
            f"QPushButton:hover {{ background: rgba({rgba_accent}, 180); color: {hover_text}; }}"
        )
        for btn in self._tact_buttons:
            btn.setStyleSheet(tact_btn_style)

        for g in (self._cpu_gauge, self._ram_gauge, self._disk_gauge, self._bat_gauge):
            g.set_tech_mode(active)
        self._cpu_spark.set_tech_mode(active)
        self._render_feed()
        self.update()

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

        if psutil is None or self._telemetry_busy or not self.isVisible():
            return
        self._telemetry_busy = True

        def _collect() -> None:
            snap: dict[str, Any] = {}
            try:
                snap["cpu"] = int(round(psutil.cpu_percent(interval=None)))
            except Exception:
                pass
            try:
                vm = psutil.virtual_memory()
                snap["ram_pct"] = vm.percent
                snap["ram_sub"] = f"{vm.used / (1024**3):.1f}/{vm.total / (1024**3):.0f} GB"
            except Exception:
                pass
            try:
                du = psutil.disk_usage("/")
                snap["disk_pct"] = du.percent
                snap["disk_sub"] = f"{du.free / (1024**3):.0f} GB FREE"
            except Exception:
                pass
            try:
                bat = psutil.sensors_battery()
                if bat is not None:
                    snap["bat_pct"] = int(round(bat.percent))
                    snap["bat_sub"] = "CHARGING" if bat.power_plugged else "BATTERY"
                else:
                    snap["bat_pct"] = 100
                    snap["bat_sub"] = "AC POWER"
            except Exception:
                pass
            try:
                nio = psutil.net_io_counters()
                snap["net"] = (time.monotonic(), nio.bytes_recv, nio.bytes_sent)
            except Exception:
                pass
            try:
                self._sig_telemetry_ready.emit(snap)
            except RuntimeError:
                self._telemetry_busy = False

        threading.Thread(target=_collect, name="SirvaHudTelemetry", daemon=True).start()

    def _apply_telemetry_snapshot(self, snap: object) -> None:
        self._telemetry_busy = False
        if not isinstance(snap, dict):
            return
        if "cpu" in snap:
            cpu = int(snap["cpu"])
            self._cpu_label.setText(f"CPU OSCILLOSCOPE: {cpu}%")
            self._cpu_gauge.set_value(cpu, "NOMINAL" if cpu < 80 else "HIGH LOAD")
            self._cpu_spark.push_value(cpu)
            self.reactor.set_cpu_readout(cpu)
        if "ram_pct" in snap:
            self._ram_gauge.set_value(float(snap["ram_pct"]), str(snap.get("ram_sub", "")))
        if "disk_pct" in snap:
            self._disk_gauge.set_value(float(snap["disk_pct"]), str(snap.get("disk_sub", "")))
        if "bat_pct" in snap:
            self._bat_gauge.set_value(float(snap["bat_pct"]), str(snap.get("bat_sub", "")))
        if "net" in snap:
            ts, rx, tx = snap["net"]
            if self._last_net_io is not None:
                dt = max(0.2, ts - self._last_net_io[0])
                dl_kbs = max(0.0, (rx - self._last_net_io[1]) / 1024.0 / dt)
                ul_kbs = max(0.0, (tx - self._last_net_io[2]) / 1024.0 / dt)
                self._net_label.setText(f"NET I/O: ↓ {dl_kbs:.0f} KB/s  ↑ {ul_kbs:.0f} KB/s")
            self._last_net_io = (ts, rx, tx)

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
            r"<code style='background:rgba(56,189,248,28); padding:1px 4px; border-radius:3px;'>\1</code>",
            escaped,
        )
        return escaped.replace("\n", "<br/>")

    def _render_feed(self) -> None:
        sirva_col = HUD_BLUE if self._tech_active else HUD_GOLD
        idle_col = HUD_BLUE_BRIGHT if self._tech_active else HUD_GOLD_BRIGHT
        user_col = "#7DD3FC" if self._tech_active else "#22D3EE"
        body_col = "#F0F9FF" if self._tech_active else "#FFFBEB"

        if not self._messages:
            self._hud_feed.setHtml(
                f"<p style='margin:0; color:{idle_col};'>SIRVA online. Drag the 3D sphere to orbit, or say 'SIRVA'.</p>"
            )
            return
        blocks: list[str] = []
        for role, text in self._messages[-30:]:
            fmt = self._format_html(text)
            if role == "user":
                blocks.append(
                    f"<p style='margin:0 0 4px 0; color:{user_col}; font-size:11.5px;'>"
                    f"<b>YOU:</b> <i>“{fmt}”</i></p>"
                )
            else:
                blocks.append(
                    f"<p style='margin:0 0 6px 0; color:{body_col}; font-size:12px;'>"
                    f"<b style='color:{sirva_col};'>SIRVA:</b> {fmt}</p>"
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
        is_first = not (self._streaming_active and self._messages and self._messages[-1][0] == "sirva")
        if not is_first:
            self._messages[-1] = ("sirva", cleaned)
        else:
            self._streaming_active = True
            self._messages.append(("sirva", cleaned))
        now = time.monotonic()
        if is_first or (now - self._last_stream_render >= 0.075):
            self._last_stream_render = now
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
        rgba_accent = "56, 189, 248" if self._tech_active else "255, 184, 28"
        bright = HUD_BLUE_BRIGHT if self._tech_active else HUD_GOLD_BRIGHT
        for b in (badges or [])[:4]:
            pill = QLabel(b)
            pill.setStyleSheet(
                f"color: {bright}; background: rgba({rgba_accent}, 26); "
                f"border: 1px solid rgba({rgba_accent}, 130); border-radius: 4px; "
                f"padding: 1px 6px; font-family: {HUD_MONO}; font-size: 9.5px; font-weight: 700;"
            )
            self._badges_row.insertWidget(self._badges_row.count() - 1, pill)

    def reset_conversation(self) -> None:
        self._streaming_active = False
        self._messages.clear()
        self.set_badges([])
        self._render_feed()

    def ensure_timers_running(self) -> None:
        """Guarantee the 3D hologram animation and telemetry timers are active whenever the HUD is visible."""
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        if not self._telemetry_timer.isActive():
            self._telemetry_timer.start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Always restart timers on ANY show()/restore (including after screen capture or typing)
        # so the 3D holographic sphere NEVER freezes!
        self.ensure_timers_running()

    def show_hud(self) -> None:
        if not self.isVisible():
            self._fit_window_size()
            screen = QApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                x = geo.x() + max(0, (geo.width() - self.width()) // 2)
                y = geo.y() + max(0, (geo.height() - self.height()) // 2)
                self.move(x, y)
        self.show()
        self.raise_()
        self.ensure_timers_running()
        self._refresh_telemetry()
        self._fetch_weather_async()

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
        want_tech_blue = state != WaveState.IDLE
        if want_tech_blue != self._tech_active:
            self._apply_theme(active=want_tech_blue)
        if self.isVisible():
            self.ensure_timers_running()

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
        if self._tech_active:
            # Futuristic Stark Light-Blue Technology J.A.R.V.I.S. active deck
            bg.setColorAt(0.0, QColor(3, 12, 24, 247))
            bg.setColorAt(0.5, QColor(6, 20, 38, 245))
            bg.setColorAt(1.0, QColor(3, 11, 22, 248))
            outer_rim = QColor(56, 189, 248, 215)
            inner_rim = QColor(125, 211, 252, 78)
        else:
            # Standby Golden-Yellow J.A.R.V.I.S. deck
            bg.setColorAt(0.0, QColor(10, 7, 3, 246))
            bg.setColorAt(0.5, QColor(18, 12, 4, 244))
            bg.setColorAt(1.0, QColor(9, 7, 3, 247))
            outer_rim = QColor(255, 184, 28, 195)
            inner_rim = QColor(255, 224, 102, 58)

        painter.fillPath(path, bg)

        # Holographic double-rim border
        painter.setPen(QPen(outer_rim, 1.8))
        painter.drawPath(path)

        inner = rect.adjusted(5, 5, -5, -5)
        inner_path = QPainterPath()
        inner_path.addRoundedRect(float(inner.x()), float(inner.y()), float(inner.width()), float(inner.height()), 18.0, 18.0)
        painter.setPen(QPen(inner_rim, 1.0))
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

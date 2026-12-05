"""JARVIS OS Holographic HUD for Tuffy — Arc-Reactor Core + Live Telemetry Panels.

Inspired by Iron Man's J.A.R.V.I.S. desktop HUD:
- Centerpiece 60 FPS QPainter Arc-Reactor with counter-rotating cyan HUD rings, radial ticks,
  pulsing triangular core, and audio-reactive glow (click core to speak!).
- Left Tactical Wing: Live CPU usage + real-time sparkline, RAM bar, Disk bar, Battery %, Network I/O.
- Right Tactical Wing: Live Holographic Digital Clock & Date, Live Weather, AI Core Telemetry,
  and 1-click Tactical Command Deck.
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
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from tuffy.ui.waveform import WaveState

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


HUD_CYAN = "#22D3EE"
HUD_ICE = "#7DD3FC"
HUD_INDIGO = "#818CF8"
HUD_EMERALD = "#34D399"
HUD_AMBER = "#FBBF24"
HUD_MONO = "'Consolas', 'Cascadia Mono', 'Courier New', monospace"


class SparklineWidget(QWidget):
    """Real-time glowing cyan telemetry oscilloscope bar/line graph (CPU / Network)."""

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

        # Subtle HUD grid
        painter.setPen(QPen(QColor(34, 211, 238, 28), 1.0))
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
        grad.setColorAt(0.0, QColor(34, 211, 238, 95))
        grad.setColorAt(1.0, QColor(34, 211, 238, 8))
        painter.fillPath(fill_path, grad)

        painter.setPen(QPen(QColor(56, 224, 255, 225), 1.6))
        painter.drawPath(poly_path)
        painter.end()


class RadialGaugeWidget(QWidget):
    """Iron Man suit-style circular glowing arc gauge with tick marks and amber high-load alert."""

    def __init__(self, label: str, accent: str = HUD_CYAN, parent: QWidget | None = None) -> None:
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
        track_pen = QPen(QColor(0, 240, 255, 38), 5.0)
        track_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(track_pen)
        painter.drawArc(rect, 210 * 16, -240 * 16)

        is_warn = self._value >= 82.0 and self._label != "POWER"
        col = QColor("#FFB020") if is_warn else QColor(self._accent)
        arc_pen = QPen(col, 5.2)
        arc_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(arc_pen)
        span = int(round(-240.0 * (self._value / 100.0) * 16.0))
        painter.drawArc(rect, 210 * 16, span)

        painter.setPen(QPen(QColor(125, 211, 252, 75), 1.0))
        painter.drawEllipse(QPointF(cx, cy), r - 6.5, r - 6.5)

        painter.setPen(QColor("#F0FDFF"))
        painter.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        painter.drawText(QRectF(cx - r, cy - 10, r * 2.0, 20), Qt.AlignmentFlag.AlignCenter, f"{int(round(self._value))}%")

        painter.setPen(QColor(HUD_CYAN))
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        painter.drawText(QRectF(0, h - 25, w, 13), Qt.AlignmentFlag.AlignCenter, self._label)
        painter.setPen(QColor(HUD_ICE))
        painter.setFont(QFont("Consolas", 7))
        painter.drawText(QRectF(0, h - 13, w, 12), Qt.AlignmentFlag.AlignCenter, self._subtext)
        painter.end()


class ArcReactorWidget(QWidget):
    """Interactive 60 FPS holographic JARVIS Arc-Reactor Core reacting live to Tuffy's voice."""

    clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(268, 268)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click Arc-Reactor Core to speak to Tuffy")
        self._state: WaveState = WaveState.IDLE
        self._angle_outer: float = 0.0
        self._angle_mid: float = 0.0
        self._angle_inner: float = 0.0
        self._level: float = 0.0
        self._smooth_level: float = 0.08
        self._pulse: float = 0.0
        self._cpu_readout: int = 0

    def set_state(self, state: WaveState) -> None:
        self._state = state

    def set_audio_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, float(level)))

    def set_cpu_readout(self, pct: int) -> None:
        self._cpu_readout = max(0, min(100, int(pct)))

    def step_animation(self) -> None:
        speed = {
            WaveState.IDLE: 0.7,
            WaveState.LISTENING: 2.1,
            WaveState.THINKING: 3.4,
            WaveState.VISION: 2.6,
            WaveState.SPEAKING: 2.4,
        }.get(self._state, 1.0)
        self._angle_outer = (self._angle_outer + 0.55 * speed) % 360.0
        self._angle_mid = (self._angle_mid - 1.15 * speed) % 360.0
        self._angle_inner = (self._angle_inner + 1.85 * speed) % 360.0
        self._pulse = (self._pulse + 0.08 * speed) % (2.0 * math.pi)

        target = {
            WaveState.IDLE: 0.14 + 0.05 * math.sin(self._pulse),
            WaveState.LISTENING: 0.28 + self._level * 0.72,
            WaveState.THINKING: 0.52 + 0.22 * math.sin(self._pulse * 2.0),
            WaveState.VISION: 0.58 + 0.18 * math.sin(self._pulse * 1.8),
            WaveState.SPEAKING: 0.45 + max(self._level * 0.55, 0.25 * abs(math.sin(self._pulse * 2.4))),
        }.get(self._state, 0.15)
        self._smooth_level += (target - self._smooth_level) * 0.22
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0
        max_r = min(w, h) / 2.0 - 8.0

        # Accent color reflects live assistant state (Stark Cyan + Gold)
        primary = QColor("#00F0FF")
        if self._state == WaveState.VISION:
            primary = QColor("#34D399")
        elif self._state == WaveState.THINKING:
            primary = QColor("#FFB020")
        elif self._state == WaveState.LISTENING:
            primary = QColor("#FFB020")

        # 1. Soft holographic radial aura
        aura = QRadialGradient(cx, cy, max_r * (0.92 + 0.08 * self._smooth_level))
        c0 = QColor(primary)
        c0.setAlpha(int(68 + 80 * self._smooth_level))
        c1 = QColor(primary)
        c1.setAlpha(20)
        aura.setColorAt(0.0, c0)
        aura.setColorAt(0.58, c1)
        aura.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(aura)
        painter.drawEllipse(QPointF(cx, cy), max_r, max_r)

        # 1b. Stark targeting crosshairs + sweeping radar sector
        painter.setPen(QPen(QColor(0, 240, 255, 45), 1.0))
        painter.drawLine(QPointF(cx - max_r, cy), QPointF(cx - max_r + 18, cy))
        painter.drawLine(QPointF(cx + max_r - 18, cy), QPointF(cx + max_r, cy))
        painter.drawLine(QPointF(cx, cy - max_r), QPointF(cx, cy - max_r + 18))
        painter.drawLine(QPointF(cx, cy + max_r - 18), QPointF(cx, cy + max_r))
        sweep_rect = QRectF(cx - (max_r - 6), cy - (max_r - 6), (max_r - 6) * 2, (max_r - 6) * 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(primary.red(), primary.green(), primary.blue(), 22))
        painter.drawPie(sweep_rect, int((-self._angle_outer * 1.4) * 16), int(34 * 16))

        # 2. Outer segmented Stark HUD ring (rotating clockwise)
        outer_rect = QRectF(cx - max_r, cy - max_r, max_r * 2, max_r * 2)
        pen_outer = QPen(QColor(primary.red(), primary.green(), primary.blue(), 190), 2.5)
        pen_outer.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen_outer)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for seg in range(6):
            start_deg = self._angle_outer + seg * 60.0
            painter.drawArc(outer_rect, int(start_deg * 16), int(38 * 16))

        # 3. Radial precision degree ticks
        r_tick_in = max_r - 12.0
        r_tick_out = max_r - 5.0
        for i in range(48):
            ang = math.radians(i * 7.5 + self._angle_outer * 0.4)
            is_major = (i % 4 == 0)
            pen_t = QPen(QColor(125, 211, 252, 185 if is_major else 75), 1.6 if is_major else 1.0)
            painter.setPen(pen_t)
            r0 = r_tick_in - (4.0 if is_major else 0.0)
            painter.drawLine(
                QPointF(cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)),
                QPointF(cx + r_tick_out * math.cos(ang), cy + r_tick_out * math.sin(ang)),
            )

        # 4. Counter-rotating middle tactical arc ring
        mid_r = max_r - 24.0
        mid_rect = QRectF(cx - mid_r, cy - mid_r, mid_r * 2, mid_r * 2)
        painter.setPen(QPen(QColor(186, 230, 253, 210), 4.0))
        for seg in range(4):
            start_deg = self._angle_mid + seg * 90.0
            painter.drawArc(mid_rect, int(start_deg * 16), int(58 * 16))

        # 5. Fast inner energy ring (10 illuminated reactor coils)
        coil_r = max_r - 40.0
        coil_rect = QRectF(cx - coil_r, cy - coil_r, coil_r * 2, coil_r * 2)
        painter.setPen(QPen(QColor(224, 242, 254, 230), 6.5))
        for seg in range(10):
            start_deg = self._angle_inner + seg * 36.0
            painter.drawArc(coil_rect, int(start_deg * 16), int(20 * 16))

        # 6. Iconic glowing Stark inverted triangular reactor core
        tri_r = (max_r - 56.0) * (0.94 + 0.09 * self._smooth_level)
        pts = [
            QPointF(cx + tri_r * math.cos(math.radians(90)), cy + tri_r * math.sin(math.radians(90))),
            QPointF(cx + tri_r * math.cos(math.radians(210)), cy + tri_r * math.sin(math.radians(210))),
            QPointF(cx + tri_r * math.cos(math.radians(330)), cy + tri_r * math.sin(math.radians(330))),
        ]
        tri_poly = QPolygonF(pts)
        core_fill = QRadialGradient(cx, cy, tri_r)
        core_fill.setColorAt(0.0, QColor(224, 249, 255, int(190 + 60 * self._smooth_level)))
        core_fill.setColorAt(0.55, QColor(primary.red(), primary.green(), primary.blue(), 110))
        core_fill.setColorAt(1.0, QColor(14, 116, 144, 45))
        painter.setBrush(core_fill)
        painter.setPen(QPen(QColor(186, 230, 253, 235), 2.4))
        painter.drawPolygon(tri_poly)

        # 7. Crisp dark backing disc + high-contrast status text inside core
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(2, 12, 24, 155))
        painter.drawEllipse(QPointF(cx, cy - 2.0), 34.0, 24.0)

        painter.setPen(QColor("#F8FAFC"))
        f_title = QFont("Consolas", 11, QFont.Weight.Bold)
        painter.setFont(f_title)
        state_lbl = {
            WaveState.IDLE: "TUFFY",
            WaveState.LISTENING: "LISTEN",
            WaveState.THINKING: "THINK",
            WaveState.VISION: "SCAN",
            WaveState.SPEAKING: "SPEAK",
        }.get(self._state, "TUFFY")
        painter.drawText(QRectF(cx - 48, cy - 20, 96, 20), Qt.AlignmentFlag.AlignCenter, state_lbl)

        painter.setPen(QColor("#7DD3FC"))
        f_sub = QFont("Consolas", 8, QFont.Weight.Bold)
        painter.setFont(f_sub)
        painter.drawText(QRectF(cx - 48, cy + 1, 96, 16), Qt.AlignmentFlag.AlignCenter, f"CPU {self._cpu_readout}%")

        painter.end()


class JarvisHudWindow(QWidget):
    """Frameless translucent Stark/JARVIS OS Desktop HUD — Tuffy's primary Windows interface."""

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

        self.setWindowTitle("TUFFY // J.A.R.V.I.S. OS")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(940, 560)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(20)  # ~50 FPS smooth holographic rotation
        self._anim_timer.timeout.connect(self._on_anim_tick)

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1000)  # 1 Hz live CPU/RAM/Disk/Battery/Clock/Net
        self._telemetry_timer.timeout.connect(self._refresh_telemetry)

        self._sig_weather_ready.connect(self._apply_weather_text)
        self._build_ui()

    def _panel_style(self) -> str:
        return (
            "QFrame#hudPanel {"
            "  background-color: rgba(5, 16, 32, 205);"
            "  border: 1px solid rgba(0, 240, 255, 105);"
            "  border-radius: 12px;"
            "}"
        )

    def _bar_style(self, chunk_hex: str = HUD_CYAN) -> str:
        return (
            "QProgressBar {"
            "  background-color: rgba(15, 23, 42, 200);"
            "  border: 1px solid rgba(34, 211, 238, 70);"
            "  border-radius: 5px;"
            "  height: 10px;"
            "  text-align: center;"
            "  color: transparent;"
            "}"
            f"QProgressBar::chunk {{ background-color: {chunk_hex}; border-radius: 4px; }}"
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        # --- Top Stark OS Telemetry Header Bar ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        top_title = QLabel("◈  TUFFY // J.A.R.V.I.S. OS   v4.2")
        top_title.setStyleSheet(
            f"color: {HUD_CYAN}; font-family: {HUD_MONO}; font-size: 13px; "
            f"font-weight: 700; letter-spacing: 1.5px; background: transparent;"
        )
        top_bar.addWidget(top_title)
        top_bar.addStretch(1)

        user_tag = QLabel("OPERATOR: VIVENCIO MICHAEL ARANETA  |  GEMINI 4 HYDROGEN")
        user_tag.setStyleSheet(
            f"color: {HUD_ICE}; font-family: {HUD_MONO}; font-size: 10px; background: transparent;"
        )
        top_bar.addWidget(user_tag)

        top_btn_style = (
            "QPushButton { background: rgba(0, 240, 255, 22); color: #BAE6FD; "
            "border: 1px solid rgba(0, 240, 255, 105); border-radius: 6px; "
            f"font-family: {HUD_MONO}; font-size: 10px; font-weight: 700; padding: 3px 8px; }}"
            "QPushButton:hover { background: rgba(0, 240, 255, 175); color: #020814; }"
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
        set_btn.setToolTip("Tuffy Settings")
        set_btn.setStyleSheet(top_btn_style)
        set_btn.clicked.connect(self.settings_clicked.emit)
        top_bar.addWidget(set_btn)

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(26, 26)
        close_btn.setToolTip("Minimize JARVIS HUD to tray (Esc)")
        close_btn.setStyleSheet(
            "QPushButton { background: rgba(0, 240, 255, 28); color: #E0F2FE; "
            "border: 1px solid rgba(0, 240, 255, 120); border-radius: 13px; font-weight: 700; }"
            "QPushButton:hover { background: rgba(244, 63, 94, 175); color: white; border-color: #FB7185; }"
        )
        close_btn.clicked.connect(self.hide_hud)
        top_bar.addWidget(close_btn)
        root.addLayout(top_bar)

        # --- Main 3-Column Holographic Deck (Left Telemetry | Center Arc-Reactor | Right Tactical) ---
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
        l_hdr.setStyleSheet(f"color: {HUD_CYAN}; font-family: {HUD_MONO}; font-size: 11px; font-weight: 700; letter-spacing: 1px;")
        l_lay.addWidget(l_hdr)

        # 2x2 Iron Man Circular Arc Telemetry Gauges (CPU, RAM, DISK, POWER)
        g_row1 = QHBoxLayout()
        g_row1.setSpacing(6)
        self._cpu_gauge = RadialGaugeWidget("CPU CORE", "#00F0FF", parent=left_panel)
        self._ram_gauge = RadialGaugeWidget("MEMORY", "#38BDF8", parent=left_panel)
        g_row1.addWidget(self._cpu_gauge)
        g_row1.addWidget(self._ram_gauge)
        l_lay.addLayout(g_row1)

        g_row2 = QHBoxLayout()
        g_row2.setSpacing(6)
        self._disk_gauge = RadialGaugeWidget("STORAGE", "#7DD3FC", parent=left_panel)
        self._bat_gauge = RadialGaugeWidget("POWER", HUD_EMERALD, parent=left_panel)
        g_row2.addWidget(self._disk_gauge)
        g_row2.addWidget(self._bat_gauge)
        l_lay.addLayout(g_row2)

        self._cpu_label = QLabel("CPU OSCILLOSCOPE: --%")
        self._cpu_label.setStyleSheet(f"color: #E0F2FE; font-family: {HUD_MONO}; font-size: 10px;")
        l_lay.addWidget(self._cpu_label)
        self._cpu_spark = SparklineWidget(parent=left_panel)
        l_lay.addWidget(self._cpu_spark)

        self._net_label = QLabel("NET I/O: ↓ 0 KB/s  ↑ 0 KB/s")
        self._net_label.setStyleSheet(f"color: {HUD_ICE}; font-family: {HUD_MONO}; font-size: 10.5px;")
        l_lay.addWidget(self._net_label)
        l_lay.addStretch(1)
        deck.addWidget(left_panel)

        # CENTER: Arc-Reactor Core + Live Voice Feed + Command Bar
        center_col = QVBoxLayout()
        center_col.setSpacing(8)
        center_col.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.reactor = ArcReactorWidget(self)
        self.reactor.clicked.connect(self.mic_clicked.emit)
        center_col.addWidget(self.reactor, alignment=Qt.AlignmentFlag.AlignCenter)

        self._hud_status = QLabel("ALL SYSTEMS NOMINAL — SAY 'HEY TUFFY' OR CLICK CORE")
        self._hud_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hud_status.setWordWrap(True)
        self._hud_status.setStyleSheet(
            f"color: {HUD_CYAN}; font-family: {HUD_MONO}; font-size: 10.5px; "
            f"font-weight: 700; background: transparent;"
        )
        center_col.addWidget(self._hud_status)

        # Live action badges strip
        self._badges_row = QHBoxLayout()
        self._badges_row.setSpacing(5)
        self._badges_row.addStretch(1)
        center_col.addLayout(self._badges_row)

        self._hud_feed = QTextBrowser(self)
        self._hud_feed.setFrameShape(QFrame.Shape.NoFrame)
        self._hud_feed.setOpenExternalLinks(True)
        self._hud_feed.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._hud_feed.setFixedHeight(108)
        self._hud_feed.setStyleSheet(
            "QTextBrowser {"
            "  color: #E6FAFF; background: rgba(4, 15, 30, 210);"
            "  border: 1px solid rgba(0, 240, 255, 85); border-radius: 10px;"
            "  padding: 7px 10px; font-family: 'Segoe UI', sans-serif; font-size: 12.5px;"
            "}"
            "QScrollBar:vertical { width: 5px; background: transparent; margin: 4px 2px; }"
            "QScrollBar::handle:vertical { background: rgba(0, 240, 255, 130); border-radius: 2px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
        )
        self._hud_feed.setHtml(
            "<p style='margin:0; color:#BAE6FD;'>At your service. Standing by for voice or tactical command.</p>"
        )
        center_col.addWidget(self._hud_feed)

        cmd_row = QHBoxLayout()
        cmd_row.setSpacing(6)
        self._cmd_input = QLineEdit()
        self._cmd_input.setPlaceholderText("Issue tactical command to Tuffy...")
        self._cmd_input.setStyleSheet(
            f"QLineEdit {{ background: rgba(6, 18, 34, 215); color: #F8FAFC; "
            f"border: 1px solid rgba(34, 211, 238, 120); border-radius: 10px; "
            f"padding: 6px 10px; font-family: {HUD_MONO}; font-size: 11.5px; }}"
            f"QLineEdit:focus {{ border-color: #7DD3FC; }}"
        )
        self._cmd_input.returnPressed.connect(self._submit_cmd)
        cmd_row.addWidget(self._cmd_input, 1)

        send_btn = QPushButton("EXEC")
        send_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(34, 211, 238, 55); color: #E0F2FE; "
            f"border: 1px solid {HUD_CYAN}; border-radius: 10px; padding: 6px 12px; "
            f"font-family: {HUD_MONO}; font-size: 11px; font-weight: 700; }}"
            f"QPushButton:hover {{ background: rgba(34, 211, 238, 145); color: #020617; }}"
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
            f"color: #F8FAFC; font-family: {HUD_MONO}; font-size: 28px; font-weight: 700;"
        )
        r_lay.addWidget(self._clock_label)

        self._date_label = QLabel("---")
        self._date_label.setStyleSheet(f"color: {HUD_CYAN}; font-family: {HUD_MONO}; font-size: 11px;")
        r_lay.addWidget(self._date_label)

        self._weather_label = QLabel("WEATHER: Scanning local atmosphere...")
        self._weather_label.setWordWrap(True)
        self._weather_label.setStyleSheet(
            f"color: #CBD5E1; background: rgba(15, 23, 42, 160); "
            f"border: 1px solid rgba(34, 211, 238, 55); border-radius: 8px; "
            f"padding: 7px 9px; font-family: {HUD_MONO}; font-size: 10.5px;"
        )
        r_lay.addWidget(self._weather_label)

        tact_hdr = QLabel("TACTICAL COMMAND DECK")
        tact_hdr.setStyleSheet(f"color: {HUD_CYAN}; font-family: {HUD_MONO}; font-size: 11px; font-weight: 700;")
        r_lay.addWidget(tact_hdr)

        tact_btn_style = (
            f"QPushButton {{ background: rgba(34, 211, 238, 22); color: #E0F2FE; "
            f"border: 1px solid rgba(34, 211, 238, 90); border-radius: 8px; "
            f"padding: 6px 8px; font-family: {HUD_MONO}; font-size: 10.5px; font-weight: 600; text-align: left; }}"
            f"QPushButton:hover {{ background: rgba(34, 211, 238, 125); color: #020617; }}"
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
                btn.clicked.connect(lambda _c=False, c=cmd: self.command_submitted.emit(c))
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
                from tuffy.tools.siri_cards import get_weather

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

        threading.Thread(target=_worker, name="TuffyHudWeather", daemon=True).start()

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
            r"<code style='background:rgba(0,240,255,22); padding:1px 4px; border-radius:3px;'>\1</code>",
            escaped,
        )
        return escaped.replace("\n", "<br/>")

    def _render_feed(self) -> None:
        if not self._messages:
            self._hud_feed.setHtml(
                "<p style='margin:0; color:#BAE6FD;'>At your service. Standing by for voice or tactical command.</p>"
            )
            return
        blocks: list[str] = []
        for role, text in self._messages[-12:]:
            fmt = self._format_html(text)
            if role == "user":
                blocks.append(
                    f"<p style='margin:0 0 5px 0; color:#00F0FF; font-size:11.5px;'>"
                    f"<b>YOU:</b> <i>“{fmt}”</i></p>"
                )
            else:
                blocks.append(
                    f"<p style='margin:0 0 6px 0; color:#E6FAFF; font-size:12.5px;'>"
                    f"<b style='color:#FFB020;'>TUFFY:</b> {fmt}</p>"
                )
        self._hud_feed.setHtml("".join(blocks))
        sb = self._hud_feed.verticalScrollBar()
        sb.setValue(sb.maximum())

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
        if self._streaming_active and self._messages and self._messages[-1][0] == "tuffy":
            self._messages[-1] = ("tuffy", cleaned)
        else:
            self._streaming_active = True
            self._messages.append(("tuffy", cleaned))
        self._render_feed()

    def append_assistant_message(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if self._streaming_active and self._messages and self._messages[-1][0] == "tuffy":
            self._messages[-1] = ("tuffy", cleaned)
            self._streaming_active = False
        else:
            self._messages.append(("tuffy", cleaned))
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
                f"color: {HUD_CYAN}; background: rgba(0, 240, 255, 22); "
                f"border: 1px solid rgba(0, 240, 255, 115); border-radius: 4px; "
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

    def set_state(self, state: WaveState, status_text: str) -> None:
        self.reactor.set_state(state)
        self._hud_status.setText(status_text.upper())

    def set_audio_level(self, level: float) -> None:
        if self.isVisible():
            self.reactor.set_audio_level(level)

    def set_feed_text(self, text: str) -> None:
        cleaned = (text or "").strip()
        if cleaned:
            self._messages = [("tuffy", cleaned)]
            self._streaming_active = False
            self._render_feed()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(4, 4, -4, -4)
        path = QPainterPath()
        path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()), 22.0, 22.0)

        bg = QLinearGradient(0, 0, float(self.width()), float(self.height()))
        bg.setColorAt(0.0, QColor(3, 10, 22, 245))
        bg.setColorAt(0.5, QColor(5, 16, 34, 242))
        bg.setColorAt(1.0, QColor(3, 12, 26, 246))
        painter.fillPath(path, bg)

        # Stark holographic double-rim cyan border
        painter.setPen(QPen(QColor(0, 240, 255, 185), 1.8))
        painter.drawPath(path)

        inner = rect.adjusted(5, 5, -5, -5)
        inner_path = QPainterPath()
        inner_path.addRoundedRect(float(inner.x()), float(inner.y()), float(inner.width()), float(inner.height()), 18.0, 18.0)
        painter.setPen(QPen(QColor(125, 211, 252, 55), 1.0))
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

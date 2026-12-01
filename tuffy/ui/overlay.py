"""Siri-style floating translucent pop-up overlay with animated liquid-light rim & sound wave."""

from __future__ import annotations

from PyQt6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QConicalGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from tuffy.ui.theme import (
    ACCENT_CYAN,
    ACCENT_INDIGO,
    ACCENT_PINK,
    FONT_FAMILY,
    OVERLAY_BG_RGBA,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from tuffy.ui.waveform import SoundWaveWidget, WaveState


class TuffyOverlay(QWidget):
    """Always-on-top Siri-inspired floating sound-wave capsule for Windows.

    Features a sleek Apple-Intelligence-style rotating iridescent border, minimal
    hover-reveal micro-controls, smooth bottom-anchored expansion, and live sound wave.
    """

    mic_clicked = pyqtSignal()
    vision_clicked = pyqtSignal()
    memory_clicked = pyqtSignal()
    text_submitted = pyqtSignal(str)
    settings_clicked = pyqtSignal()
    dismissed = pyqtSignal()

    def __init__(self, auto_hide_seconds: float = 10.0) -> None:
        super().__init__()
        self._auto_hide_seconds = auto_hide_seconds
        self._drag_offset: QPoint | None = None
        self._user_moved = False
        self._border_angle: float = 0.0
        self._hovered: bool = False

        self.setWindowTitle("Tuffy")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(490)

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity")
        self._fade_anim.setDuration(180)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self._on_auto_hide_timeout)

        # Rotating Siri liquid-light rim animation
        self._rim_timer = QTimer(self)
        self._rim_timer.setInterval(24)
        self._rim_timer.timeout.connect(self._tick_rim)
        self._rim_timer.start()

        self._build_ui()
        self.position_default()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 16)
        root.setSpacing(9)

        # --- Siri-style Response Card ABOVE the sound-wave capsule (like iOS Siri) ---
        self._transcript_label = QLabel("")
        self._transcript_label.setWordWrap(True)
        self._transcript_label.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 12.5px; "
            f"font-style: italic; background: transparent; padding: 0px 4px;"
        )
        self._transcript_label.hide()
        root.addWidget(self._transcript_label)

        # Action badges row (e.g., Brightness -> 60%, Learned Routine, Viewed: PitchDeck.pptx)
        self._badges_container = QWidget(self)
        self._badges_container.setStyleSheet("background: transparent;")
        self._badges_layout = QHBoxLayout(self._badges_container)
        self._badges_layout.setContentsMargins(0, 0, 0, 0)
        self._badges_layout.setSpacing(6)
        self._badges_layout.addStretch(1)
        self._badges_container.hide()
        root.addWidget(self._badges_container)

        # Scrollable Siri answer card
        self._response_scroll = QScrollArea(self)
        self._response_scroll.setWidgetResizable(True)
        self._response_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._response_scroll.setMaximumHeight(230)
        self._response_scroll.setStyleSheet(
            "QScrollArea { background: rgba(255, 255, 255, 11); border-radius: 14px; }"
            "QScrollBar:vertical { width: 6px; background: transparent; }"
            "QScrollBar::handle:vertical { background: rgba(148, 163, 184, 115); border-radius: 3px; }"
        )
        self._response_label = QLabel("")
        self._response_label.setWordWrap(True)
        self._response_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._response_label.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 13.5px; "
            f"line-height: 1.48; padding: 10px 13px; background: transparent;"
        )
        self._response_scroll.setWidget(self._response_label)
        self._response_scroll.hide()
        root.addWidget(self._response_scroll)

        # --- Centerpiece: 60 FPS Animated Sound Recording Wave ---
        self.waveform = SoundWaveWidget(self)
        root.addWidget(self.waveform)

        # --- Compact Bottom Siri Status & Subtle Action Strip ---
        footer = QHBoxLayout()
        footer.setSpacing(6)

        self._dot = QLabel("●")
        self._dot.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 10px; background: transparent;")
        footer.addWidget(self._dot)

        self._brand = QLabel("Tuffy")
        self._brand.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 13px; "
            f"font-weight: 700; background: transparent;"
        )
        footer.addWidget(self._brand)

        self._status_label = QLabel("Say 'Tuffy' anytime")
        self._status_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: {FONT_FAMILY}; font-size: 11.5px; background: transparent;"
        )
        footer.addWidget(self._status_label, 1)

        btn_style = (
            "QPushButton {"
            "  background-color: rgba(255, 255, 255, 14);"
            "  color: #CBD5E1;"
            "  border: 1px solid rgba(255, 255, 255, 22);"
            "  border-radius: 12px;"
            "  font-size: 11.5px;"
            "  font-weight: 600;"
            "  padding: 0px 8px;"
            "  min-height: 24px;"
            "}"
            "QPushButton:hover {"
            "  background-color: rgba(99, 102, 241, 130);"
            "  border: 1px solid rgba(129, 140, 248, 190);"
            "  color: white;"
            "}"
        )

        self._mic_btn = QPushButton("Mic")
        self._mic_btn.setToolTip("Listen / Interrupt now")
        self._mic_btn.setStyleSheet(btn_style)
        self._mic_btn.clicked.connect(self.mic_clicked.emit)
        footer.addWidget(self._mic_btn)

        self._vision_btn = QPushButton("Screen")
        self._vision_btn.setToolTip("Inspect my screen & comment")
        self._vision_btn.setStyleSheet(btn_style)
        self._vision_btn.clicked.connect(self.vision_clicked.emit)
        footer.addWidget(self._vision_btn)

        self._type_btn = QPushButton("Type")
        self._type_btn.setToolTip("Type to Siri-style Tuffy")
        self._type_btn.setStyleSheet(btn_style)
        self._type_btn.clicked.connect(self._toggle_input_row)
        footer.addWidget(self._type_btn)

        self._mem_btn = QPushButton("Memory")
        self._mem_btn.setToolTip("View learned habits, routines & history")
        self._mem_btn.setStyleSheet(btn_style)
        self._mem_btn.clicked.connect(self.memory_clicked.emit)
        footer.addWidget(self._mem_btn)

        self._settings_btn = QPushButton("⚙")
        self._settings_btn.setToolTip("Tuffy Settings")
        self._settings_btn.setFixedWidth(26)
        self._settings_btn.setStyleSheet(btn_style)
        self._settings_btn.clicked.connect(self.settings_clicked.emit)
        footer.addWidget(self._settings_btn)

        self._close_btn = QPushButton("✕")
        self._close_btn.setToolTip("Dismiss Tuffy (Esc)")
        self._close_btn.setFixedWidth(26)
        self._close_btn.setStyleSheet(btn_style)
        self._close_btn.clicked.connect(self.hide_overlay)
        footer.addWidget(self._close_btn)

        root.addLayout(footer)

        # --- Collapsible Type-to-Tuffy Bar (like iOS Type to Siri) ---
        self._input_row = QWidget(self)
        self._input_row.setStyleSheet("background: transparent;")
        in_layout = QHBoxLayout(self._input_row)
        in_layout.setContentsMargins(0, 2, 0, 0)
        in_layout.setSpacing(8)

        self._input_edit = QLineEdit(self._input_row)
        self._input_edit.setPlaceholderText("Ask Tuffy anything — even complex multi-step commands...")
        self._input_edit.setStyleSheet(
            f"QLineEdit {{ background: rgba(255, 255, 255, 18); color: {TEXT_PRIMARY}; "
            f"border: 1px solid rgba(129, 140, 248, 95); border-radius: 12px; "
            f"padding: 7px 12px; font-family: {FONT_FAMILY}; font-size: 13px; }}"
            f"QLineEdit:focus {{ border: 1px solid {ACCENT_CYAN}; }}"
        )
        self._input_edit.returnPressed.connect(self._submit_text)
        in_layout.addWidget(self._input_edit, 1)

        send_btn = QPushButton("Send")
        send_btn.setStyleSheet(
            "QPushButton { background: #4F46E5; color: white; border: none; "
            "border-radius: 12px; padding: 7px 14px; font-weight: 600; font-size: 12px; }"
            "QPushButton:hover { background: #6366F1; }"
        )
        send_btn.clicked.connect(self._submit_text)
        in_layout.addWidget(send_btn)

        self._input_row.hide()
        root.addWidget(self._input_row)

    def _tick_rim(self) -> None:
        if not self.isVisible():
            return
        step = 3.2 if self.waveform.state != WaveState.IDLE else 0.75
        self._border_angle = (self._border_angle + step) % 360.0
        self.update()

    # --- Positioning & Zero-Glitch Bottom-Anchored Resizing ---
    def _clamp_to_screen(self, x: int, y: int) -> tuple[int, int]:
        screen = QApplication.primaryScreen()
        if screen is None:
            return x, y
        geo = screen.availableGeometry()
        cx = max(geo.x() + 12, min(x, geo.x() + geo.width() - self.width() - 12))
        cy = max(geo.y() + 16, min(y, geo.y() + geo.height() - self.height() - 16))
        return cx, cy

    def position_default(self) -> None:
        """Position the floating sound-wave pill cleanly at bottom-center above the Windows taskbar."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 34
        self.move(*self._clamp_to_screen(x, y))

    def _keep_anchored(self) -> None:
        """Keep the bottom edge smoothly anchored as the Siri response card expands above the wave."""
        old_bottom = self.y() + self.height()
        old_x = self.x()
        self.adjustSize()
        if not self._user_moved:
            self.position_default()
        else:
            new_y = old_bottom - self.height()
            self.move(*self._clamp_to_screen(old_x, new_y))

    def show_overlay(self) -> None:
        self._auto_hide_timer.stop()
        self._keep_anchored()
        if not self.isVisible():
            self.setWindowOpacity(0.0)
            self.show()
            self.raise_()
            self._fade_anim.stop()
            self._fade_anim.setStartValue(0.0)
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
        else:
            self.setWindowOpacity(1.0)
            self.raise_()

    def hide_overlay(self) -> None:
        self._auto_hide_timer.stop()
        self.hide()
        self.dismissed.emit()

    def schedule_auto_hide(self, seconds: float | None = None) -> None:
        delay = self._auto_hide_seconds if seconds is None else seconds
        if delay > 0:
            self._auto_hide_timer.start(int(delay * 1000))

    def cancel_auto_hide(self) -> None:
        self._auto_hide_timer.stop()

    def _on_auto_hide_timeout(self) -> None:
        if self._hovered or self.underMouse() or self._input_edit.hasFocus():
            self._auto_hide_timer.start(3000)
            return
        if self.waveform.state == WaveState.IDLE:
            self.hide()

    # --- State & Content Updates ---
    def set_state(self, state: WaveState, status_text: str) -> None:
        self.waveform.set_state(state)
        self._status_label.setText(status_text)
        dot_color = {
            WaveState.IDLE: ACCENT_CYAN,
            WaveState.LISTENING: ACCENT_PINK,
            WaveState.THINKING: ACCENT_INDIGO,
            WaveState.VISION: "#34D399",
            WaveState.SPEAKING: ACCENT_CYAN,
        }[state]
        self._dot.setStyleSheet(f"color: {dot_color}; font-size: 10px; background: transparent;")
        if state != WaveState.IDLE:
            self.cancel_auto_hide()

    def set_audio_level(self, level: float) -> None:
        self.waveform.set_audio_level(level)

    def set_transcript(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._transcript_label.setText(f'“{cleaned}”')
            self._transcript_label.show()
        else:
            self._transcript_label.hide()
        self._keep_anchored()

    def set_badges(self, badges: list[str]) -> None:
        while self._badges_layout.count() > 1:
            item = self._badges_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not badges:
            self._badges_container.hide()
            self._keep_anchored()
            return

        for text in badges[:5]:
            pill = QLabel(text)
            pill.setStyleSheet(
                f"background-color: rgba(99, 102, 241, 72); color: {TEXT_SECONDARY}; "
                f"border: 1px solid rgba(129, 140, 248, 128); border-radius: 10px; "
                f"padding: 3px 9px; font-family: {FONT_FAMILY}; font-size: 11px; font-weight: 600;"
            )
            self._badges_layout.insertWidget(self._badges_layout.count() - 1, pill)

        self._badges_container.show()
        self._keep_anchored()

    def set_response(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._response_label.setText(cleaned)
            self._response_scroll.show()
            doc_height = self._response_label.sizeHint().height() + 12
            self._response_scroll.setFixedHeight(max(50, min(230, doc_height)))
        else:
            self._response_scroll.hide()
        self._keep_anchored()

    def clear_turn(self) -> None:
        self.set_transcript("")
        self.set_badges([])
        self.set_response("")

    def show_text_input(self) -> None:
        self._input_row.show()
        self._input_edit.setFocus()
        self.cancel_auto_hide()
        self._keep_anchored()

    def _toggle_input_row(self) -> None:
        if self._input_row.isVisible():
            self._input_row.hide()
            self._keep_anchored()
        else:
            self.show_text_input()

    def _submit_text(self) -> None:
        text = self._input_edit.text().strip()
        if not text:
            return
        self._input_edit.clear()
        self.text_submitted.emit(text)

    # --- Custom Apple-Intelligence Liquid-Light Rim Paint & Dragging ---
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(3, 3, -3, -3)
        path = QPainterPath()
        path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()), 26.0, 26.0)

        # Frosted obsidian glass fill
        r, g, b, a = OVERLAY_BG_RGBA
        painter.fillPath(path, QColor(r, g, b, a))

        # Living rotating conic iridescent rim (brightens when listening/thinking/speaking)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        rim = QConicalGradient(cx, cy, self._border_angle)
        is_active = self.waveform.state != WaveState.IDLE
        alpha = 210 if is_active else 115
        if self.waveform.state == WaveState.VISION:
            rim_colors = ["#06B6D4", "#34D399", "#38BDF8", "#818CF8", "#06B6D4"]
        else:
            rim_colors = ["#22D3EE", "#818CF8", "#F472B6", "#FB7185", "#38BDF8", "#22D3EE"]

        n = len(rim_colors) - 1
        for i, hex_c in enumerate(rim_colors):
            col = QColor(hex_c)
            col.setAlpha(alpha)
            rim.setColorAt(i / float(n), col)

        # Subtle outer halo
        if is_active:
            halo_pen = QPen(rim, 4.5)
            painter.setOpacity(0.24)
            painter.setPen(halo_pen)
            painter.drawPath(path)
            painter.setOpacity(1.0)

        painter.setPen(QPen(rim, 1.8))
        painter.drawPath(path)
        painter.end()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.cancel_auto_hide()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.cancel_auto_hide()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(*self._clamp_to_screen(pos.x(), pos.y()))
            self._user_moved = True
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide_overlay()
            return
        super().keyPressEvent(event)

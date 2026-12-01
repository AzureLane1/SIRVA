"""Floating Siri-like translucent pop-up overlay with sound recording wave."""

from __future__ import annotations

from PyQt6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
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
    """Always-on-top glassmorphic floating sound-wave pop-up for Tuffy."""

    mic_clicked = pyqtSignal()
    vision_clicked = pyqtSignal()
    text_submitted = pyqtSignal(str)
    settings_clicked = pyqtSignal()
    dismissed = pyqtSignal()

    def __init__(self, auto_hide_seconds: float = 10.0) -> None:
        super().__init__()
        self._auto_hide_seconds = auto_hide_seconds
        self._drag_offset: QPoint | None = None
        self._user_moved = False

        self.setWindowTitle("Tuffy")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(480)

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity")
        self._fade_anim.setDuration(180)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self._on_auto_hide_timeout)

        self._build_ui()
        self.position_default()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 16)
        root.setSpacing(10)

        # --- Top bar: status indicator + Tuffy label + quick controls ---
        header = QHBoxLayout()
        header.setSpacing(8)

        self._dot = QLabel("●")
        self._dot.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 11px; background: transparent;")
        header.addWidget(self._dot)

        self._brand = QLabel("Tuffy")
        self._brand.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 14px; "
            f"font-weight: 700; background: transparent;"
        )
        header.addWidget(self._brand)

        self._status_label = QLabel("Say 'Tuffy' or press Ctrl+Space")
        self._status_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: {FONT_FAMILY}; font-size: 12px; background: transparent;"
        )
        header.addWidget(self._status_label, 1)

        btn_style = (
            "QPushButton {"
            "  background-color: rgba(255, 255, 255, 16);"
            "  color: #E2E8F0;"
            "  border: 1px solid rgba(255, 255, 255, 24);"
            "  border-radius: 13px;"
            "  font-size: 12px;"
            "  font-weight: 600;"
            "  padding: 0px 8px;"
            "  min-height: 26px;"
            "}"
            "QPushButton:hover {"
            "  background-color: rgba(99, 102, 241, 110);"
            "  border: 1px solid rgba(129, 140, 248, 170);"
            "  color: white;"
            "}"
        )

        self._mic_btn = QPushButton("Mic")
        self._mic_btn.setToolTip("Listen now")
        self._mic_btn.setStyleSheet(btn_style)
        self._mic_btn.clicked.connect(self.mic_clicked.emit)
        header.addWidget(self._mic_btn)

        self._vision_btn = QPushButton("Screen")
        self._vision_btn.setToolTip("Look at my screen & comment")
        self._vision_btn.setStyleSheet(btn_style)
        self._vision_btn.clicked.connect(self.vision_clicked.emit)
        header.addWidget(self._vision_btn)

        self._type_btn = QPushButton("Type")
        self._type_btn.setToolTip("Toggle quick text input")
        self._type_btn.setStyleSheet(btn_style)
        self._type_btn.clicked.connect(self._toggle_input_row)
        header.addWidget(self._type_btn)

        self._settings_btn = QPushButton("⚙")
        self._settings_btn.setToolTip("Tuffy Settings")
        self._settings_btn.setFixedWidth(28)
        self._settings_btn.setStyleSheet(btn_style)
        self._settings_btn.clicked.connect(self.settings_clicked.emit)
        header.addWidget(self._settings_btn)

        self._close_btn = QPushButton("✕")
        self._close_btn.setToolTip("Hide Tuffy (Esc)")
        self._close_btn.setFixedWidth(28)
        self._close_btn.setStyleSheet(btn_style)
        self._close_btn.clicked.connect(self.hide_overlay)
        header.addWidget(self._close_btn)

        root.addLayout(header)

        # --- Centerpiece: Animated 60 FPS Sound Recording Wave ---
        self.waveform = SoundWaveWidget(self)
        root.addWidget(self.waveform)

        # --- Transcript label (what the user said) ---
        self._transcript_label = QLabel("")
        self._transcript_label.setWordWrap(True)
        self._transcript_label.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 12px; "
            f"font-style: italic; background: transparent; padding: 0px 4px;"
        )
        self._transcript_label.hide()
        root.addWidget(self._transcript_label)

        # --- Action badges row (e.g., Brightness -> 60%, Opened PowerPoint) ---
        self._badges_container = QWidget(self)
        self._badges_container.setStyleSheet("background: transparent;")
        self._badges_layout = QHBoxLayout(self._badges_container)
        self._badges_layout.setContentsMargins(0, 0, 0, 0)
        self._badges_layout.setSpacing(6)
        self._badges_layout.addStretch(1)
        self._badges_container.hide()
        root.addWidget(self._badges_container)

        # --- Tuffy response scroll area ---
        self._response_scroll = QScrollArea(self)
        self._response_scroll.setWidgetResizable(True)
        self._response_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._response_scroll.setMaximumHeight(210)
        self._response_scroll.setStyleSheet(
            "QScrollArea { background: rgba(255, 255, 255, 10); border-radius: 12px; }"
            "QScrollBar:vertical { width: 6px; background: transparent; }"
            "QScrollBar::handle:vertical { background: rgba(148, 163, 184, 110); border-radius: 3px; }"
        )
        self._response_label = QLabel("")
        self._response_label.setWordWrap(True)
        self._response_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._response_label.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 13.5px; "
            f"line-height: 1.45; padding: 10px 12px; background: transparent;"
        )
        self._response_scroll.setWidget(self._response_label)
        self._response_scroll.hide()
        root.addWidget(self._response_scroll)

        # --- Optional quick text input bar ---
        self._input_row = QWidget(self)
        self._input_row.setStyleSheet("background: transparent;")
        in_layout = QHBoxLayout(self._input_row)
        in_layout.setContentsMargins(0, 2, 0, 0)
        in_layout.setSpacing(8)

        self._input_edit = QLineEdit(self._input_row)
        self._input_edit.setPlaceholderText("Ask Tuffy anything, or check your screen...")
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

    # --- Positioning & Visibility ---
    def position_default(self) -> None:
        """Position the floating sound-wave pill near the bottom-center of the primary screen."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 42
        self.move(x, max(geo.y() + 24, y))

    def _keep_anchored(self) -> None:
        self.adjustSize()
        if not self._user_moved:
            self.position_default()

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
        # Don't auto-hide while the user is actively typing or hovering over the response
        if self.underMouse() or self._input_edit.hasFocus():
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
        self._dot.setStyleSheet(f"color: {dot_color}; font-size: 11px; background: transparent;")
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
        # Clear existing badges except trailing stretch
        while self._badges_layout.count() > 1:
            item = self._badges_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not badges:
            self._badges_container.hide()
            self._keep_anchored()
            return

        for text in badges[:4]:
            pill = QLabel(text)
            pill.setStyleSheet(
                f"background-color: rgba(99, 102, 241, 70); color: {TEXT_SECONDARY}; "
                f"border: 1px solid rgba(129, 140, 248, 120); border-radius: 10px; "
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
            # Size scroll area comfortably to text up to max height
            doc_height = self._response_label.sizeHint().height() + 10
            self._response_scroll.setFixedHeight(max(52, min(210, doc_height)))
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

    # --- Custom Glassmorphic Paint & Dragging ---
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(2, 2, -2, -2)
        path = QPainterPath()
        path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()), 24.0, 24.0)

        # Dark frosted glass fill
        r, g, b, a = OVERLAY_BG_RGBA
        painter.fillPath(path, QColor(r, g, b, a))

        # Subtle glowing cyan -> indigo -> pink rim
        border_grad = QLinearGradient(0, 0, self.width(), self.height())
        border_grad.setColorAt(0.0, QColor(34, 211, 238, 130))
        border_grad.setColorAt(0.5, QColor(129, 140, 248, 120))
        border_grad.setColorAt(1.0, QColor(244, 114, 182, 130))
        painter.setPen(QPen(border_grad, 1.5))
        painter.drawPath(path)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.cancel_auto_hide()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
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

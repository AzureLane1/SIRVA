"""Siri-style floating translucent pop-up overlay with persistent multi-turn thread & sound wave."""

from __future__ import annotations

import html
import re

from PyQt6.QtCore import QEasingCurve, QPoint, QPointF, QPropertyAnimation, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QConicalGradient, QPainter, QPainterPath, QPen, QPolygonF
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

from sirva.ui.siri_card import SiriRichCardWidget
from sirva.ui.theme import (
    ACCENT_CYAN,
    ACCENT_GOLD,
    ACCENT_INDIGO,
    ACCENT_PINK,
    FONT_FAMILY,
    HUD_MONO_FONT,
    OVERLAY_BG_RGBA,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from sirva.ui.waveform import SoundWaveWidget, WaveState


class SirvaOverlay(QWidget):
    """Always-on-top Iron Man J.A.R.V.I.S. holographic floating capsule for Windows.

    Preserves the active multi-turn conversation thread across wake-ups so calling
    'Sirva' again never wipes Sirva's previous question or context.
    """

    mic_clicked = pyqtSignal()
    vision_clicked = pyqtSignal()
    hud_clicked = pyqtSignal()
    memory_clicked = pyqtSignal()
    new_chat_clicked = pyqtSignal()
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
        self._messages: list[tuple[str, str]] = []  # (role: 'user'|'sirva', text)

        self.setWindowTitle("Sirva // J.A.R.V.I.S. OS")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(576)

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity")
        self._fade_anim.setDuration(180)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self._on_auto_hide_timeout)

        self._rim_timer = QTimer(self)
        self._rim_timer.setInterval(24)
        self._rim_timer.timeout.connect(self._tick_rim)

        self._build_ui()
        self.position_default()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 15)
        root.setSpacing(8)

        # --- Iron Man J.A.R.V.I.S. Top Telemetry Bar ---
        hud_hdr = QHBoxLayout()
        hud_hdr.setSpacing(6)
        self._hud_title = QLabel("◈ J.A.R.V.I.S. // SIRVA OS")
        self._hud_title.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {HUD_MONO_FONT}; font-size: 10.5px; "
            f"font-weight: 700; letter-spacing: 1px; background: transparent;"
        )
        hud_hdr.addWidget(self._hud_title)
        hud_hdr.addStretch(1)
        self._hud_mode_pill = QLabel("● NEURAL LINK: ONLINE")
        self._hud_mode_pill.setStyleSheet(
            f"color: #34D399; font-family: {HUD_MONO_FONT}; font-size: 9.5px; "
            f"font-weight: 700; background: rgba(0, 240, 255, 16); "
            f"border: 1px solid rgba(0, 240, 255, 65); border-radius: 4px; padding: 1px 6px;"
        )
        hud_hdr.addWidget(self._hud_mode_pill)
        root.addLayout(hud_hdr)

        # --- Action badges row (e.g., Brightness -> 60%, Learned Routine, Viewed: PitchDeck.pptx) ---
        self._badges_container = QWidget(self)
        self._badges_container.setStyleSheet("background: transparent;")
        self._badges_layout = QHBoxLayout(self._badges_container)
        self._badges_layout.setContentsMargins(0, 0, 0, 0)
        self._badges_layout.setSpacing(6)
        self._badges_layout.addStretch(1)
        self._badges_container.hide()
        root.addWidget(self._badges_container)

        # --- Native Rich Visual Card (News, Weather, Knowledge, Dictionary, Calculator, World Clock) ---
        self.rich_card = SiriRichCardWidget(self)
        root.addWidget(self.rich_card)

        # --- Scrollable Multi-Turn Holographic Conversation Feed (strictly clipped QTextBrowser) ---
        self._response_browser = QTextBrowser(self)
        self._response_browser.setFrameShape(QFrame.Shape.NoFrame)
        self._response_browser.setOpenExternalLinks(True)
        self._response_browser.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._response_browser.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._response_browser.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._response_browser.document().setDocumentMargin(0)
        self._response_browser.viewport().setAutoFillBackground(False)
        self._response_browser.setStyleSheet(
            f"QTextBrowser {{"
            f"  background: rgba(5, 22, 42, 165);"
            f"  color: {TEXT_PRIMARY};"
            f"  font-family: {FONT_FAMILY};"
            f"  font-size: 13.5px;"
            f"  border: 1px solid rgba(0, 240, 255, 60);"
            f"  border-radius: 8px;"
            f"  padding: 10px 13px;"
            f"}}"
            f"QScrollBar:vertical {{ width: 5px; background: transparent; margin: 4px 2px 4px 0px; }}"
            f"QScrollBar::handle:vertical {{ background: rgba(0, 240, 255, 130); border-radius: 2px; min-height: 20px; }}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}"
        )
        self._response_browser.hide()
        # Keep backwards-compatible attribute alias
        self._response_scroll = self._response_browser
        root.addWidget(self._response_browser)

        # --- Live current utterance caption (optional subtle preview above wave) ---
        self._transcript_label = QLabel("")
        self._transcript_label.setWordWrap(True)
        self._transcript_label.setStyleSheet(
            f"color: {ACCENT_GOLD}; font-family: {HUD_MONO_FONT}; font-size: 11.5px; "
            f"font-style: italic; background: transparent; padding: 0px 4px;"
        )
        self._transcript_label.hide()
        root.addWidget(self._transcript_label)

        # --- 1-Click Stark Tactical Quick-Action Chips ---
        self._chips_container = QWidget(self)
        self._chips_container.setFixedHeight(28)
        self._chips_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._chips_container.setStyleSheet("background: transparent;")
        chips_layout = QHBoxLayout(self._chips_container)
        chips_layout.setContentsMargins(0, 0, 0, 0)
        chips_layout.setSpacing(6)
        chip_style = (
            "QPushButton {"
            "  background-color: rgba(0, 240, 255, 16);"
            "  color: #BAE6FD;"
            "  border: 1px solid rgba(0, 240, 255, 85);"
            "  border-radius: 5px;"
            f"  font-family: {HUD_MONO_FONT};"
            "  font-size: 10px;"
            "  font-weight: 700;"
            "  padding: 3px 8px;"
            "  min-height: 22px;"
            "}"
            "QPushButton:hover {"
            "  background-color: rgba(0, 240, 255, 165);"
            "  color: #020814;"
            "}"
        )
        quick_chips = [
            ("⚡ DIAG", "run diagnostics"),
            ("🔋 POWER", "check battery health"),
            ("📰 INTEL", "show me top news"),
            ("🌤️ ATMO", "what's the weather"),
            ("📚 FOCUS", "toggle study mode"),
            ("☁️ SYNC", "sync to google drive"),
        ]
        for label, cmd_text in quick_chips:
            chip = QPushButton(label)
            chip.setStyleSheet(chip_style)
            chip.clicked.connect(lambda _checked=False, c=cmd_text: self.text_submitted.emit(c))
            chips_layout.addWidget(chip)
        chips_layout.addStretch(1)
        root.addWidget(self._chips_container)

        # --- Centerpiece: 60 FPS Holographic Voice Spectrum Wave ---
        self.waveform = SoundWaveWidget(self)
        root.addWidget(self.waveform)

        # --- Compact Bottom Stark Status & Tactical Action Strip ---
        footer = QHBoxLayout()
        footer.setSpacing(5)

        self._dot = QLabel("◆")
        self._dot.setStyleSheet(f"color: {ACCENT_CYAN}; font-size: 10px; background: transparent;")
        footer.addWidget(self._dot)

        self._brand = QLabel("SIRVA")
        self._brand.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {HUD_MONO_FONT}; font-size: 12px; "
            f"font-weight: 700; letter-spacing: 1px; background: transparent;"
        )
        footer.addWidget(self._brand)

        self._status_label = QLabel("Say 'Hey Sirva'")
        self._status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._status_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: {HUD_MONO_FONT}; font-size: 10.5px; background: transparent;"
        )
        footer.addWidget(self._status_label, 1)

        btn_style = (
            "QPushButton {"
            "  background-color: rgba(0, 240, 255, 18);"
            "  color: #BAE6FD;"
            "  border: 1px solid rgba(0, 240, 255, 85);"
            "  border-radius: 5px;"
            f"  font-family: {HUD_MONO_FONT};"
            "  font-size: 10.5px;"
            "  font-weight: 700;"
            "  padding: 0px 7px;"
            "  min-height: 24px;"
            "}"
            "QPushButton:hover {"
            "  background-color: rgba(0, 240, 255, 175);"
            "  border: 1px solid #00F0FF;"
            "  color: #020814;"
            "}"
        )
        hud_btn_style = (
            "QPushButton {"
            "  background-color: rgba(255, 176, 32, 34);"
            "  color: #FDE68A;"
            "  border: 1px solid rgba(255, 176, 32, 165);"
            "  border-radius: 5px;"
            f"  font-family: {HUD_MONO_FONT};"
            "  font-size: 10.5px;"
            "  font-weight: 700;"
            "  padding: 0px 8px;"
            "  min-height: 24px;"
            "}"
            "QPushButton:hover {"
            "  background-color: #FFB020;"
            "  color: #020814;"
            "}"
        )

        self._mic_btn = QPushButton("Mic")
        self._mic_btn.setToolTip("Listen / Reply now")
        self._mic_btn.setStyleSheet(btn_style)
        self._mic_btn.clicked.connect(self.mic_clicked.emit)
        footer.addWidget(self._mic_btn)

        self._vision_btn = QPushButton("Scan")
        self._vision_btn.setToolTip("Optical screen scan & analysis")
        self._vision_btn.setStyleSheet(btn_style)
        self._vision_btn.clicked.connect(self.vision_clicked.emit)
        footer.addWidget(self._vision_btn)

        self._hud_btn = QPushButton("⚡ HUD")
        self._hud_btn.setToolTip("Open / Close Full JARVIS Holographic Command Deck")
        self._hud_btn.setStyleSheet(hud_btn_style)
        self._hud_btn.clicked.connect(self.hud_clicked.emit)
        footer.addWidget(self._hud_btn)

        self._type_btn = QPushButton("Cmd")
        self._type_btn.setToolTip("Type command to Sirva")
        self._type_btn.setStyleSheet(btn_style)
        self._type_btn.clicked.connect(self._toggle_input_row)
        footer.addWidget(self._type_btn)

        self._mem_btn = QPushButton("Mem")
        self._mem_btn.setToolTip("View learned habits, routines & history")
        self._mem_btn.setStyleSheet(btn_style)
        self._mem_btn.clicked.connect(self.memory_clicked.emit)
        footer.addWidget(self._mem_btn)

        self._new_btn = QPushButton("New")
        self._new_btn.setToolTip("Start a fresh conversation")
        self._new_btn.setStyleSheet(btn_style)
        self._new_btn.clicked.connect(self.new_chat_clicked.emit)
        footer.addWidget(self._new_btn)

        self._settings_btn = QPushButton("⚙")
        self._settings_btn.setToolTip("Sirva Settings")
        self._settings_btn.setFixedWidth(25)
        self._settings_btn.setStyleSheet(btn_style)
        self._settings_btn.clicked.connect(self.settings_clicked.emit)
        footer.addWidget(self._settings_btn)

        self._close_btn = QPushButton("✕")
        self._close_btn.setToolTip("Hide Sirva (keeps conversation)")
        self._close_btn.setFixedWidth(25)
        self._close_btn.setStyleSheet(btn_style)
        self._close_btn.clicked.connect(self.hide_overlay)
        footer.addWidget(self._close_btn)

        root.addLayout(footer)

        # --- Collapsible Stark Tactical Command Bar ---
        self._input_row = QWidget(self)
        self._input_row.setStyleSheet("background: transparent;")
        in_layout = QHBoxLayout(self._input_row)
        in_layout.setContentsMargins(0, 2, 0, 0)
        in_layout.setSpacing(8)

        self._input_edit = QLineEdit(self._input_row)
        self._input_edit.setPlaceholderText("Issue command to J.A.R.V.I.S. // Sirva...")
        self._input_edit.setStyleSheet(
            f"QLineEdit {{ background: rgba(5, 22, 42, 215); color: {TEXT_PRIMARY}; "
            f"border: 1px solid rgba(0, 240, 255, 115); border-radius: 6px; "
            f"padding: 7px 12px; font-family: {HUD_MONO_FONT}; font-size: 12px; }}"
            f"QLineEdit:focus {{ border: 1px solid {ACCENT_CYAN}; }}"
        )
        self._input_edit.returnPressed.connect(self._submit_text)
        in_layout.addWidget(self._input_edit, 1)

        send_btn = QPushButton("EXEC")
        send_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(0, 240, 255, 55); color: #E6FAFF; "
            f"border: 1px solid {ACCENT_CYAN}; border-radius: 6px; padding: 7px 14px; "
            f"font-family: {HUD_MONO_FONT}; font-weight: 700; font-size: 11.5px; }}"
            f"QPushButton:hover {{ background: {ACCENT_CYAN}; color: #020814; }}"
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
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 34
        self.move(*self._clamp_to_screen(x, y))

    def _keep_anchored(self) -> None:
        old_bottom = self.y() + self.height()
        old_x = self.x()
        lay = self.layout()
        if lay is not None:
            lay.activate()
        self.adjustSize()
        if not self._user_moved:
            self.position_default()
        else:
            new_y = old_bottom - self.height()
            self.move(*self._clamp_to_screen(old_x, new_y))

    def show_overlay(self) -> None:
        self._auto_hide_timer.stop()
        self._keep_anchored()
        if not self._rim_timer.isActive():
            self._rim_timer.start()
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
        """Hide the floating overlay and clear its on-screen conversation (memory remains saved)."""
        self._auto_hide_timer.stop()
        self._rim_timer.stop()
        self.hide()
        self.reset_conversation()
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
            self._rim_timer.stop()
            self.hide()
            self.reset_conversation()

    # --- Multi-Turn Conversation Feed ---
    @property
    def has_messages(self) -> bool:
        return bool(self._messages)

    @staticmethod
    def _format_inline_html(text: str) -> str:
        """Escape HTML and convert lightweight markdown (**bold**, `code`) cleanly."""
        escaped = html.escape(text)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
        escaped = re.sub(
            r"`([^`]+)`",
            r"<code style='background:rgba(255,255,255,18); padding:1px 4px; border-radius:4px;'>\1</code>",
            escaped,
        )
        return escaped.replace("\n", "<br/>")

    def _update_chat_height(self) -> None:
        """Size QTextBrowser strictly to its wrapped content height, capped so it never crowds chips or cards."""
        if not self._messages:
            self._response_browser.hide()
            return
        # Available text width inside overlay minus root margins (40px), padding (26px), and scrollbar (10px)
        text_width = max(320, self.width() - 78)
        doc = self._response_browser.document()
        doc.setTextWidth(float(text_width))
        content_h = int(doc.size().height()) + 24
        max_h = 185 if self.rich_card.isVisible() else 255
        self._response_browser.setFixedHeight(max(56, min(max_h, content_h)))

    def _render_messages(self) -> None:
        if not self._messages:
            self._response_browser.hide()
            self._keep_anchored()
            return

        blocks: list[str] = []
        for role, text in self._messages[-10:]:
            formatted = self._format_inline_html(text)
            if role == "user":
                blocks.append(
                    f"<p style='margin:0 0 6px 0; color:{ACCENT_CYAN}; font-size:12.5px; line-height:1.38;'>"
                    f"<b>You:</b> <i>“{formatted}”</i></p>"
                )
            else:
                blocks.append(
                    f"<p style='margin:0 0 8px 0; color:{TEXT_PRIMARY}; font-size:13.5px; line-height:1.42;'>"
                    f"<b style='color:{ACCENT_INDIGO};'>Sirva:</b> {formatted}</p>"
                )

        self._response_browser.setHtml("".join(blocks))
        self._response_browser.show()
        self._update_chat_height()
        self._keep_anchored()

        # Scroll smoothly to the newest message at the bottom
        QTimer.singleShot(
            0,
            lambda: self._response_browser.verticalScrollBar().setValue(
                self._response_browser.verticalScrollBar().maximum()
            ),
        )

    def append_user_message(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._streaming_active = False
        self._messages.append(("user", cleaned))
        if len(self._messages) > 40:
            self._messages = self._messages[-40:]
        self._transcript_label.hide()
        self._render_messages()

    def update_streaming_assistant_message(self, text: str) -> None:
        """Render live streaming Gemini tokens into the active assistant bubble without duplicates."""
        cleaned = text.strip()
        if not cleaned:
            return
        if getattr(self, "_streaming_active", False) and self._messages and self._messages[-1][0] == "sirva":
            self._messages[-1] = ("sirva", cleaned)
        else:
            self._streaming_active = True
            self._messages.append(("sirva", cleaned))
            if len(self._messages) > 40:
                self._messages = self._messages[-40:]
        self._render_messages()

    def append_assistant_message(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        if getattr(self, "_streaming_active", False) and self._messages and self._messages[-1][0] == "sirva":
            self._messages[-1] = ("sirva", cleaned)
            self._streaming_active = False
        else:
            self._messages.append(("sirva", cleaned))
            if len(self._messages) > 40:
                self._messages = self._messages[-40:]
        self._render_messages()

    def set_rich_card(self, card: dict | None) -> None:
        """Render or clear a native Siri visual card inside the floating overlay."""
        self.rich_card.set_card(card)
        if self._messages:
            self._update_chat_height()
        self._keep_anchored()

    def reset_conversation(self) -> None:
        """Explicitly start a brand-new conversation thread."""
        self._streaming_active = False
        self._messages.clear()
        self._transcript_label.hide()
        self.rich_card.clear_card()
        self.set_badges([])
        self._response_scroll.hide()
        self._keep_anchored()

    # --- State & Backwards-Compatible Content Updates ---
    def set_state(self, state: WaveState, status_text: str) -> None:
        self.waveform.set_state(state)
        self._status_label.setText(status_text)
        dot_color = {
            WaveState.IDLE: ACCENT_CYAN,
            WaveState.LISTENING: ACCENT_GOLD,
            WaveState.THINKING: ACCENT_GOLD,
            WaveState.VISION: "#34D399",
            WaveState.SPEAKING: ACCENT_CYAN,
        }[state]
        self._dot.setStyleSheet(f"color: {dot_color}; font-size: 10px; background: transparent;")
        pill_text = {
            WaveState.IDLE: "● NEURAL LINK: ONLINE",
            WaveState.LISTENING: "● VOICE LOCK: ACTIVE",
            WaveState.THINKING: "● CORE: PROCESSING",
            WaveState.VISION: "● OPTICAL SCAN",
            WaveState.SPEAKING: "● AUDIO TRANSMIT",
        }[state]
        pill_color = {
            WaveState.IDLE: "#34D399",
            WaveState.LISTENING: ACCENT_GOLD,
            WaveState.THINKING: ACCENT_GOLD,
            WaveState.VISION: "#34D399",
            WaveState.SPEAKING: ACCENT_CYAN,
        }[state]
        self._hud_mode_pill.setText(pill_text)
        self._hud_mode_pill.setStyleSheet(
            f"color: {pill_color}; font-family: {HUD_MONO_FONT}; font-size: 9.5px; "
            f"font-weight: 700; background: rgba(0, 240, 255, 16); "
            f"border: 1px solid {pill_color}; border-radius: 4px; padding: 1px 6px;"
        )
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
                f"background-color: rgba(0, 240, 255, 24); color: {ACCENT_CYAN}; "
                f"border: 1px solid rgba(0, 240, 255, 130); border-radius: 4px; "
                f"padding: 2px 8px; font-family: {HUD_MONO_FONT}; font-size: 10px; font-weight: 700;"
            )
            self._badges_layout.insertWidget(self._badges_layout.count() - 1, pill)

        self._badges_container.show()
        self._keep_anchored()

    def set_response(self, text: str) -> None:
        """Display a standalone response (used for startup/status messages when thread is empty)."""
        cleaned = text.strip()
        if cleaned:
            self._messages = [("sirva", cleaned)]
            self._render_messages()
        else:
            self.reset_conversation()

    def clear_turn(self) -> None:
        self.reset_conversation()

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

    # --- Custom Iron Man J.A.R.V.I.S. Chamfered Holographic HUD Paint & Dragging ---
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(4, 4, -4, -4)
        x0, y0 = float(rect.left()), float(rect.top())
        x1, y1 = float(rect.right()), float(rect.bottom())
        cut = 16.0  # Sci-fi chamfered octagonal corners

        poly = QPolygonF(
            [
                QPointF(x0 + cut, y0),
                QPointF(x1 - cut, y0),
                QPointF(x1, y0 + cut),
                QPointF(x1, y1 - cut),
                QPointF(x1 - cut, y1),
                QPointF(x0 + cut, y1),
                QPointF(x0, y1 - cut),
                QPointF(x0, y0 + cut),
            ]
        )
        path = QPainterPath()
        path.addPolygon(poly)
        path.closeSubpath()

        r, g, b, a = OVERLAY_BG_RGBA
        painter.fillPath(path, QColor(r, g, b, a))

        # Subtle holographic scanline texture clipped inside the chamfered HUD
        painter.save()
        painter.setClipPath(path)
        painter.setPen(QPen(QColor(0, 240, 255, 11), 1.0))
        y_scan = int(y0) + 4
        while y_scan < int(y1):
            painter.drawLine(int(x0), y_scan, int(x1), y_scan)
            y_scan += 6
        painter.restore()

        cx, cy = self.width() / 2.0, self.height() / 2.0
        rim = QConicalGradient(cx, cy, self._border_angle)
        is_active = self.waveform.state != WaveState.IDLE
        alpha = 230 if is_active else 145
        if self.waveform.state == WaveState.VISION:
            rim_colors = ["#00F0FF", "#34D399", "#7DD3FC", "#0284C7", "#00F0FF"]
        elif self.waveform.state in (WaveState.LISTENING, WaveState.THINKING):
            rim_colors = ["#FFB020", "#00F0FF", "#7DD3FC", "#FFB020"]
        else:
            rim_colors = ["#00F0FF", "#38BDF8", "#0284C7", "#7DD3FC", "#00F0FF"]

        n = len(rim_colors) - 1
        for i, hex_c in enumerate(rim_colors):
            col = QColor(hex_c)
            col.setAlpha(alpha)
            rim.setColorAt(i / float(n), col)

        if is_active:
            painter.setOpacity(0.26)
            painter.setPen(QPen(rim, 4.5))
            painter.drawPath(path)
            painter.setOpacity(1.0)

        painter.setPen(QPen(rim, 1.6))
        painter.drawPath(path)

        # Stark HUD targeting L-brackets along the chamfered corners
        bracket_col = QColor("#FFB020") if self.waveform.state == WaveState.LISTENING else QColor("#00F0FF")
        painter.setPen(QPen(bracket_col, 2.2))
        arm = 18.0
        # Top-Left
        painter.drawLine(QPointF(x0 + cut, y0), QPointF(x0 + cut + arm, y0))
        painter.drawLine(QPointF(x0, y0 + cut), QPointF(x0, y0 + cut + arm))
        # Top-Right
        painter.drawLine(QPointF(x1 - cut, y0), QPointF(x1 - cut - arm, y0))
        painter.drawLine(QPointF(x1, y0 + cut), QPointF(x1, y0 + cut + arm))
        # Bottom-Left
        painter.drawLine(QPointF(x0 + cut, y1), QPointF(x0 + cut + arm, y1))
        painter.drawLine(QPointF(x0, y1 - cut), QPointF(x0, y1 - cut - arm))
        # Bottom-Right
        painter.drawLine(QPointF(x1 - cut, y1), QPointF(x1 - cut - arm, y1))
        painter.drawLine(QPointF(x1, y1 - cut), QPointF(x1, y1 - cut - arm))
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

"""Floating, draggable, editable desktop Sticky Note windows managed by Sirva."""

from __future__ import annotations

from PyQt6.QtCore import QObject, QPoint, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizeGrip,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from sirva.tools.sticky_notes_store import StickyNoteData, StickyNoteStore, VALID_NOTE_COLORS
from sirva.ui.theme import FONT_FAMILY, STICKY_PALETTES


class StickyNoteWindow(QWidget):
    """A single floating pastel sticky note living on the user's desktop."""

    def __init__(self, note: StickyNoteData, store: StickyNoteStore) -> None:
        super().__init__()
        self.note_id = note.id
        self._store = store
        self._color_name = note.color
        self._pinned = note.pinned
        self._drag_offset: QPoint | None = None
        self._syncing = False

        self.setWindowTitle(f"Sirva Note — {note.title}")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._apply_window_flags(show_after=False)
        self.resize(note.width, note.height)
        self.setMinimumSize(220, 180)

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self._persist_edits)

        self._build_ui()
        self.apply_data(note)

    def _apply_window_flags(self, show_after: bool = True) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if self._pinned:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if show_after and was_visible:
            self.show()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(6)

        # Header row
        header = QHBoxLayout()
        header.setContentsMargins(4, 2, 4, 2)
        header.setSpacing(4)

        self._title_edit = QLineEdit()
        self._title_edit.setPlaceholderText("Note title...")
        self._title_edit.textChanged.connect(self._schedule_save)
        header.addWidget(self._title_edit, 1)

        self._due_label = QLabel("")
        self._due_label.hide()
        header.addWidget(self._due_label)

        self._color_btn = QPushButton("●")
        self._color_btn.setToolTip("Change note color")
        self._color_btn.setFixedSize(22, 22)
        self._color_btn.clicked.connect(self._cycle_color)
        header.addWidget(self._color_btn)

        self._pin_btn = QPushButton("📌")
        self._pin_btn.setToolTip("Pin/unpin on top")
        self._pin_btn.setFixedSize(24, 22)
        self._pin_btn.clicked.connect(self._toggle_pin)
        header.addWidget(self._pin_btn)

        self._del_btn = QPushButton("✕")
        self._del_btn.setToolTip("Delete sticky note")
        self._del_btn.setFixedSize(22, 22)
        self._del_btn.clicked.connect(self._delete_self)
        header.addWidget(self._del_btn)

        root.addLayout(header)

        # Body editor
        self._body_edit = QTextEdit()
        self._body_edit.setPlaceholderText("Write reminders or to-dos here...")
        self._body_edit.textChanged.connect(self._schedule_save)
        root.addWidget(self._body_edit, 1)

        # Bottom resize grip row
        footer = QHBoxLayout()
        footer.setContentsMargins(4, 0, 0, 0)
        self._footer_hint = QLabel("Sirva Sticky Note")
        footer.addWidget(self._footer_hint, 1)
        grip = QSizeGrip(self)
        grip.setFixedSize(14, 14)
        footer.addWidget(grip, 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)
        root.addLayout(footer)

    def _apply_palette(self) -> None:
        pal = STICKY_PALETTES.get(self._color_name, STICKY_PALETTES["yellow"])
        self._title_edit.setStyleSheet(
            f"QLineEdit {{ background: transparent; border: none; color: {pal.text}; "
            f"font-family: {FONT_FAMILY}; font-size: 13.5px; font-weight: 700; padding: 2px; }}"
        )
        self._due_label.setStyleSheet(
            f"QLabel {{ background: {pal.tag_bg}; color: {pal.tag_text}; border-radius: 8px; "
            f"padding: 2px 7px; font-family: {FONT_FAMILY}; font-size: 10.5px; font-weight: 700; }}"
        )
        btn_css = (
            f"QPushButton {{ background: transparent; border: none; color: {pal.muted}; "
            f"font-size: 12px; font-weight: 700; border-radius: 6px; }}"
            f"QPushButton:hover {{ background: rgba(0, 0, 0, 22); color: {pal.text}; }}"
        )
        self._color_btn.setStyleSheet(btn_css)
        self._pin_btn.setStyleSheet(
            btn_css + (f"QPushButton {{ color: {pal.text}; }}" if self._pinned else "QPushButton { opacity: 0.45; }")
        )
        self._del_btn.setStyleSheet(btn_css)
        self._body_edit.setStyleSheet(
            f"QTextEdit {{ background: transparent; border: none; color: {pal.text}; "
            f"font-family: {FONT_FAMILY}; font-size: 13px; line-height: 1.45; padding: 2px 4px; }}"
        )
        self._footer_hint.setStyleSheet(
            f"QLabel {{ color: {pal.muted}; font-family: {FONT_FAMILY}; font-size: 10px; background: transparent; }}"
        )
        self.update()

    def apply_data(self, note: StickyNoteData) -> None:
        """Sync UI controls from a StickyNoteData record without re-triggering saves."""
        self._syncing = True
        try:
            self._color_name = note.color
            if self._title_edit.text() != note.title:
                self._title_edit.setText(note.title)
            if self._body_edit.toPlainText() != note.content:
                self._body_edit.setPlainText(note.content)
            if note.due_label:
                self._due_label.setText(note.due_label)
                self._due_label.show()
            else:
                self._due_label.hide()
            if note.x is not None and note.y is not None:
                self.move(note.x, note.y)
            self._apply_palette()
        finally:
            self._syncing = False

    def _schedule_save(self) -> None:
        if not self._syncing:
            self._save_timer.start()

    def _persist_edits(self) -> None:
        self._store.update(
            self.note_id,
            title=self._title_edit.text(),
            content=self._body_edit.toPlainText(),
            x=self.x(),
            y=self.y(),
            width=self.width(),
            height=self.height(),
            color=self._color_name,
            pinned=self._pinned,
            emit=False,
        )

    def _cycle_color(self) -> None:
        idx = VALID_NOTE_COLORS.index(self._color_name) if self._color_name in VALID_NOTE_COLORS else 0
        self._color_name = VALID_NOTE_COLORS[(idx + 1) % len(VALID_NOTE_COLORS)]
        self._apply_palette()
        self._persist_edits()

    def _toggle_pin(self) -> None:
        self._pinned = not self._pinned
        self._apply_window_flags(show_after=True)
        self._apply_palette()
        self._persist_edits()

    def _delete_self(self) -> None:
        self._store.delete(self.note_id)

    def paintEvent(self, _event) -> None:
        pal = STICKY_PALETTES.get(self._color_name, STICKY_PALETTES["yellow"])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(2, 2, -2, -2)
        path = QPainterPath()
        path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()), 14.0, 14.0)
        painter.fillPath(path, QColor(pal.bg))

        # Colored top header strip
        header_path = QPainterPath()
        header_path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), 42.0, 14.0, 14.0)
        painter.save()
        painter.setClipPath(path)
        painter.fillPath(header_path, QColor(pal.header))
        painter.restore()

        painter.setPen(QPen(QColor(pal.border), 1.4))
        painter.drawPath(path)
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
        if self._drag_offset is not None:
            self._drag_offset = None
            self._persist_edits()
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._syncing:
            self._save_timer.start()


class StickyNoteManager(QObject):
    """Thread-safe bridge between StickyNoteStore and live desktop StickyNoteWindows."""

    _store_event = pyqtSignal(str, object)

    def __init__(self, store: StickyNoteStore) -> None:
        super().__init__()
        self.store = store
        self._windows: dict[str, StickyNoteWindow] = {}
        self._store_event.connect(self._handle_store_event)
        self.store.subscribe(self._on_store_change)

    def _on_store_change(self, event: str, note: StickyNoteData) -> None:
        # Always marshal to the Qt GUI thread (tool calls run in worker threads!)
        self._store_event.emit(event, note)

    def restore_all(self) -> None:
        """Spawn desktop windows for all persisted sticky notes."""
        for note in self.store.list_notes():
            self._spawn_or_update(note)

    def show_all(self) -> None:
        for win in self._windows.values():
            win.show()
            win.raise_()

    def hide_all(self) -> None:
        for win in self._windows.values():
            win.hide()

    def toggle_all(self) -> None:
        if any(w.isVisible() for w in self._windows.values()):
            self.hide_all()
        else:
            self.show_all()

    def _next_cascade_pos(self, index: int) -> tuple[int, int]:
        screen = QApplication.primaryScreen()
        if screen is None:
            return (80 + index * 32, 80 + index * 32)
        geo = screen.availableGeometry()
        x = geo.x() + geo.width() - 330 - (index % 4) * 34
        y = geo.y() + 60 + (index % 5) * 44
        return (max(geo.x() + 20, x), max(geo.y() + 20, y))

    def _spawn_or_update(self, note: StickyNoteData) -> None:
        win = self._windows.get(note.id)
        if win is None:
            if note.x is None or note.y is None:
                nx, ny = self._next_cascade_pos(len(self._windows))
                note.x, note.y = nx, ny
                self.store.update(note.id, x=nx, y=ny, emit=False)
            win = StickyNoteWindow(note, self.store)
            self._windows[note.id] = win
            win.show()
            win.raise_()
        else:
            win.apply_data(note)
            if not win.isVisible():
                win.show()
            win.raise_()

    def _handle_store_event(self, event: str, note: StickyNoteData) -> None:
        if event in ("created", "updated"):
            self._spawn_or_update(note)
        elif event == "deleted":
            win = self._windows.pop(note.id, None)
            if win is not None:
                win.close()
                win.deleteLater()

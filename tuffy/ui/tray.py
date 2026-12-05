"""Windows System Tray icon & menu for Tuffy."""

from __future__ import annotations

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QIcon, QLinearGradient, QPainter, QPixmap
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon


def create_tuffy_icon() -> QIcon:
    """Dynamically paint a crisp glowing sound-wave badge icon for the tray."""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # Rounded dark pill background
    bg_grad = QLinearGradient(0, 0, size, size)
    bg_grad.setColorAt(0.0, QColor("#0F172A"))
    bg_grad.setColorAt(1.0, QColor("#1E1B4B"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(bg_grad)
    painter.drawRoundedRect(4, 4, size - 8, size - 8, 16, 16)

    # Five glowing sound-wave bars
    bar_grad = QLinearGradient(12, 0, size - 12, size)
    bar_grad.setColorAt(0.0, QColor("#22D3EE"))
    bar_grad.setColorAt(0.5, QColor("#818CF8"))
    bar_grad.setColorAt(1.0, QColor("#F472B6"))
    painter.setBrush(bar_grad)

    heights = [14, 28, 38, 24, 14]
    bar_w = 5
    gap = 4
    total_w = len(heights) * bar_w + (len(heights) - 1) * gap
    start_x = (size - total_w) // 2
    cy = size // 2
    for idx, bh in enumerate(heights):
        bx = start_x + idx * (bar_w + gap)
        by = cy - bh // 2
        painter.drawRoundedRect(bx, by, bar_w, bh, 2.5, 2.5)

    painter.end()
    return QIcon(pixmap)


class TuffyTray(QObject):
    """Manages the persistent System Tray icon and quick-access menu."""

    summon_requested = pyqtSignal()
    vision_requested = pyqtSignal()
    hud_requested = pyqtSignal()
    new_chat_requested = pyqtSignal()
    memory_requested = pyqtSignal()
    new_sticky_requested = pyqtSignal()
    toggle_stickies_requested = pyqtSignal()
    toggle_wake_requested = pyqtSignal(bool)
    toggle_startup_requested = pyqtSignal(bool)
    settings_requested = pyqtSignal()
    quit_requested = pyqtSignal()

    def __init__(self, wake_enabled: bool = True, startup_enabled: bool = True) -> None:
        super().__init__()
        self._icon = create_tuffy_icon()
        self._tray = QSystemTrayIcon(self._icon)
        self._tray.setToolTip("SIRVA 3D AI — Say 'SIRVA' or press Ctrl+Space")

        menu = QMenu()

        act_summon = QAction("Summon SIRVA (Listen)", menu)
        act_summon.triggered.connect(self.summon_requested.emit)
        menu.addAction(act_summon)

        act_hud = QAction("⚡ Toggle 3D SIRVA HUD", menu)
        act_hud.triggered.connect(self.hud_requested.emit)
        menu.addAction(act_hud)

        act_vision = QAction("Check My Screen", menu)
        act_vision.triggered.connect(self.vision_requested.emit)
        menu.addAction(act_vision)

        act_new_chat = QAction("New Conversation (Reset Chat)", menu)
        act_new_chat.triggered.connect(self.new_chat_requested.emit)
        menu.addAction(act_new_chat)

        act_memory = QAction("Memory & Learned History...", menu)
        act_memory.triggered.connect(self.memory_requested.emit)
        menu.addAction(act_memory)

        menu.addSeparator()

        act_new_note = QAction("New Sticky Note", menu)
        act_new_note.triggered.connect(self.new_sticky_requested.emit)
        menu.addAction(act_new_note)

        act_toggle_notes = QAction("Show / Hide Sticky Notes", menu)
        act_toggle_notes.triggered.connect(self.toggle_stickies_requested.emit)
        menu.addAction(act_toggle_notes)

        menu.addSeparator()

        self._wake_action = QAction("Wake Word ('Tuffy') Active", menu)
        self._wake_action.setCheckable(True)
        self._wake_action.setChecked(wake_enabled)
        self._wake_action.toggled.connect(self.toggle_wake_requested.emit)
        menu.addAction(self._wake_action)

        self._startup_action = QAction("Start with Windows", menu)
        self._startup_action.setCheckable(True)
        self._startup_action.setChecked(startup_enabled)
        self._startup_action.toggled.connect(self.toggle_startup_requested.emit)
        menu.addAction(self._startup_action)

        act_settings = QAction("Settings...", menu)
        act_settings.triggered.connect(self.settings_requested.emit)
        menu.addAction(act_settings)

        menu.addSeparator()

        act_quit = QAction("Quit Tuffy", menu)
        act_quit.triggered.connect(self.quit_requested.emit)
        menu.addAction(act_quit)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_activated)

    @property
    def icon(self) -> QIcon:
        return self._icon

    def show(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()

    def set_wake_checked(self, enabled: bool) -> None:
        self._wake_action.blockSignals(True)
        self._wake_action.setChecked(enabled)
        self._wake_action.blockSignals(False)

    def set_startup_checked(self, enabled: bool) -> None:
        self._startup_action.blockSignals(True)
        self._startup_action.setChecked(enabled)
        self._startup_action.blockSignals(False)

    def notify(self, title: str, message: str) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.showMessage(title, message, self._icon, 3500)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.summon_requested.emit()

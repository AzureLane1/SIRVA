"""Entry point for running Sirva (`python -m sirva` or standalone `Sirva.exe`)."""

from __future__ import annotations

import logging
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtNetwork import QLocalServer, QLocalSocket
from PyQt6.QtWidgets import QApplication

from sirva.config import SirvaConfig
from sirva.controller import SirvaController

SINGLE_INSTANCE_KEY = "SirvaDesktopAI_IPC_v1"


def _notify_existing_instance(launched_at_startup: bool) -> bool:
    """If Sirva is already running in the background, wake it up instead of launching a duplicate."""
    sock = QLocalSocket()
    sock.connectToServer(SINGLE_INSTANCE_KEY)
    if sock.waitForConnected(250):
        try:
            msg = b"PING" if launched_at_startup else b"SUMMON"
            sock.write(msg)
            sock.flush()
            sock.waitForBytesWritten(250)
        finally:
            sock.disconnectFromServer()
        return True
    return False


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    launched_at_startup = "--startup" in sys.argv

    # Prevent Qt 6 fractional DPI rounding (125%/150% -> 200%) that clips frameless Windows HUDs
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Sirva")
    # Keep running in the Windows System Tray even when the floating wave pop-up is hidden
    app.setQuitOnLastWindowClosed(False)

    # Prevent duplicate instances if Sirva already auto-started on Windows boot
    if _notify_existing_instance(launched_at_startup=launched_at_startup):
        return 0

    config = SirvaConfig.load()
    controller = SirvaController(app=app, config=config, launched_at_startup=launched_at_startup)

    # Listen for future double-clicks on Sirva.exe to pop up the already-running Sirva smoothly
    QLocalServer.removeServer(SINGLE_INSTANCE_KEY)
    ipc_server = QLocalServer(app)
    if ipc_server.listen(SINGLE_INSTANCE_KEY):
        def _on_ipc_conn() -> None:
            conn = ipc_server.nextPendingConnection()
            if conn is None:
                return
            conn.waitForReadyRead(250)
            payload = bytes(conn.readAll()).decode("utf-8", errors="ignore").strip()
            conn.disconnectFromServer()
            if payload == "SUMMON":
                controller.summon_interactive(speak_greeting=True)

        ipc_server.newConnection.connect(_on_ipc_conn)

    controller.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

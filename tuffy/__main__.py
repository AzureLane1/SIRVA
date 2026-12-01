"""Entry point for running Tuffy (`python -m tuffy`)."""

from __future__ import annotations

import logging
import sys

from PyQt6.QtWidgets import QApplication

from tuffy.config import TuffyConfig
from tuffy.controller import TuffyController


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = QApplication(sys.argv)
    app.setApplicationName("Tuffy")
    # Keep running in the Windows System Tray even when the floating wave pop-up is hidden
    app.setQuitOnLastWindowClosed(False)

    config = TuffyConfig.load()
    controller = TuffyController(app=app, config=config)
    controller.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

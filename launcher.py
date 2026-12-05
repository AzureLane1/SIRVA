"""Top-level launcher script for running Sirva directly or bundling with PyInstaller."""

from sirva.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())

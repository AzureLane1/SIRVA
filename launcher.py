"""Top-level launcher script for running Tuffy directly or bundling with PyInstaller."""

from tuffy.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())

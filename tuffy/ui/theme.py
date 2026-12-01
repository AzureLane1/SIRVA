"""Visual theme constants, glassmorphic dark palette, and sticky-note color palettes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StickyPalette:
    bg: str
    header: str
    border: str
    text: str
    muted: str
    tag_bg: str
    tag_text: str


STICKY_PALETTES: dict[str, StickyPalette] = {
    "yellow": StickyPalette(
        bg="#FFF7C2",
        header="#FBE68B",
        border="#E7CA55",
        text="#2C2406",
        muted="#6E5A14",
        tag_bg="#F3D250",
        tag_text="#3A2E05",
    ),
    "mint": StickyPalette(
        bg="#DCFCE7",
        header="#BBF7D0",
        border="#6EE7B7",
        text="#063B25",
        muted="#166534",
        tag_bg="#86EFAC",
        tag_text="#052E16",
    ),
    "sky": StickyPalette(
        bg="#E0F2FE",
        header="#BAE6FD",
        border="#7DD3FC",
        text="#0C2D48",
        muted="#075985",
        tag_bg="#7DD3FC",
        tag_text="#082F49",
    ),
    "lavender": StickyPalette(
        bg="#F3E8FF",
        header="#E9D5FF",
        border="#C4B5FD",
        text="#2E1065",
        muted="#6B21A8",
        tag_bg="#D8B4FE",
        tag_text="#3B0764",
    ),
    "peach": StickyPalette(
        bg="#FFEDD5",
        header="#FED7AA",
        border="#FDBA74",
        text="#431407",
        muted="#9A3412",
        tag_bg="#FDBA74",
        tag_text="#431407",
    ),
    "rose": StickyPalette(
        bg="#FFE4E6",
        header="#FECDD3",
        border="#FDA4AF",
        text="#4C0519",
        muted="#9F1239",
        tag_bg="#FDA4AF",
        tag_text="#4C0519",
    ),
}

# Overlay glassmorphic dark colors
OVERLAY_BG_RGBA = (15, 18, 30, 234)
OVERLAY_BORDER_RGBA = (110, 145, 255, 95)

ACCENT_CYAN = "#22D3EE"
ACCENT_INDIGO = "#818CF8"
ACCENT_PINK = "#F472B6"
ACCENT_EMERALD = "#34D399"
ACCENT_AMBER = "#FBBF24"

TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"

FONT_FAMILY = "Segoe UI, Inter, -apple-system, BlinkMacSystemFont, sans-serif"

SETTINGS_STYLESHEET = f"""
QDialog {{
    background-color: #0F121E;
    color: {TEXT_PRIMARY};
    font-family: {FONT_FAMILY};
    font-size: 13px;
}}
QLabel {{
    color: {TEXT_SECONDARY};
}}
QLabel#heading {{
    color: {TEXT_PRIMARY};
    font-size: 18px;
    font-weight: 700;
}}
QLabel#hint {{
    color: {TEXT_MUTED};
    font-size: 11px;
}}
QLineEdit, QComboBox, QDoubleSpinBox, QTextEdit {{
    background-color: #1A2035;
    color: {TEXT_PRIMARY};
    border: 1px solid #2D3656;
    border-radius: 8px;
    padding: 7px 10px;
    selection-background-color: #6366F1;
}}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {{
    border: 1px solid {ACCENT_CYAN};
}}
QCheckBox {{
    color: {TEXT_PRIMARY};
    spacing: 8px;
}}
QPushButton {{
    background-color: #1E2640;
    color: {TEXT_PRIMARY};
    border: 1px solid #334066;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: #2A3558;
}}
QPushButton#primary {{
    background-color: #4F46E5;
    border: 1px solid #6366F1;
    color: white;
}}
QPushButton#primary:hover {{
    background-color: #6366F1;
}}
"""

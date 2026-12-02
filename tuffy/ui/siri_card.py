"""Native Siri-style Rich Card widget rendered directly inside Tuffy's floating pop-up.

Displays live News feeds, Weather forecasts, Knowledge summaries, Dictionary definitions,
Calculator/Converter metrics, and World Clocks right inside Tuffy — no browser tabs needed!
"""

from __future__ import annotations

import html
import webbrowser
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from tuffy.ui.theme import ACCENT_CYAN, ACCENT_INDIGO, FONT_FAMILY, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY


class SiriRichCardWidget(QFrame):
    """Translucent Apple-style structured visual card shown inside TuffyOverlay."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("siriRichCard")
        self.setStyleSheet(
            "QFrame#siriRichCard {"
            "  background-color: rgba(255, 255, 255, 14);"
            "  border: 1px solid rgba(129, 140, 248, 85);"
            "  border-radius: 16px;"
            "}"
        )
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(14, 12, 14, 12)
        self._layout.setSpacing(8)
        self.hide()

    def clear_card(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_sublayout(item.layout())
        self.hide()

    def _clear_sublayout(self, sub) -> None:
        while sub.count():
            it = sub.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
            elif it.layout() is not None:
                self._clear_sublayout(it.layout())

    def set_card(self, card: dict[str, Any] | None) -> None:
        self.clear_card()
        if not card or not isinstance(card, dict):
            return

        kind = str(card.get("kind") or "")
        if kind == "news":
            self._render_news(card)
        elif kind == "weather":
            self._render_weather(card)
        elif kind == "knowledge":
            self._render_knowledge(card)
        elif kind == "dictionary":
            self._render_dictionary(card)
        elif kind == "metric":
            self._render_metric(card)
        elif kind == "files":
            self._render_files(card)
        elif kind == "system":
            self._render_system(card)
        elif kind == "terminal":
            self._render_terminal(card)
        else:
            return
        self.show()

    def _open_link(self, url: str) -> None:
        if url.startswith("fileopen://"):
            import urllib.parse
            from tuffy.tools import files as file_tools

            path = urllib.parse.unquote(url[len("fileopen://") :])
            file_tools.open_file(path)
            return
        if url.startswith("filereveal://"):
            import urllib.parse
            from tuffy.tools import files as file_tools

            path = urllib.parse.unquote(url[len("filereveal://") :])
            file_tools.reveal_in_explorer(path)
            return
        if url.startswith(("http://", "https://")):
            webbrowser.open(url)

    def _render_terminal(self, card: dict[str, Any]) -> None:
        import urllib.parse
        from PyQt6.QtWidgets import QScrollArea

        header = QLabel(str(card.get("title") or "💻 Command Prompt (CMD)"))
        header.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 12.5px; "
            f"font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(header)

        cmd = str(card.get("command") or "")
        if cmd:
            cmd_lbl = QLabel(f"> {cmd}")
            cmd_lbl.setWordWrap(True)
            cmd_lbl.setStyleSheet(
                f"color: {ACCENT_INDIGO}; font-family: 'Consolas', 'Cascadia Mono', monospace; "
                f"font-size: 11px; font-weight: 600; background: transparent;"
            )
            self._layout.addWidget(cmd_lbl)

        out_text = str(card.get("output") or "")
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMaximumHeight(175)
        scroll.setStyleSheet(
            "QScrollArea { background: rgba(2, 6, 23, 185); border: 1px solid rgba(56, 189, 248, 55); border-radius: 10px; }"
            "QScrollBar:vertical { width: 5px; background: transparent; }"
            "QScrollBar::handle:vertical { background: rgba(148, 163, 184, 110); border-radius: 2px; }"
        )
        pre = QLabel(out_text)
        pre.setWordWrap(True)
        pre.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        pre.setStyleSheet(
            "color: #E2E8F0; font-family: 'Consolas', 'Cascadia Mono', monospace; "
            "font-size: 11px; padding: 8px 10px; background: transparent;"
        )
        scroll.setWidget(pre)
        self._layout.addWidget(scroll)

        fpath = str(card.get("file_path") or "")
        if fpath:
            lbl = html.escape(str(card.get("file_label") or "Open Full Report →"))
            href = "fileopen://" + urllib.parse.quote(fpath)
            more = QLabel(f"<a href='{html.escape(href)}' style='color:{ACCENT_CYAN}; text-decoration:none; font-weight:600;'>{lbl}</a>")
            more.setTextFormat(Qt.TextFormat.RichText)
            more.setOpenExternalLinks(False)
            more.linkActivated.connect(self._open_link)
            more.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11.5px; background: transparent;")
            self._layout.addWidget(more)

    def _render_files(self, card: dict[str, Any]) -> None:
        import urllib.parse

        header = QLabel(f"📂  {card.get('title', 'Matching Files')}")
        header.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 12.5px; "
            f"font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(header)

        for idx, item in enumerate((card.get("items") or [])[:5], start=1):
            icon = str(item.get("icon") or "📄")
            name = html.escape(str(item.get("name") or ""))
            folder = html.escape(str(item.get("folder") or ""))
            size = html.escape(str(item.get("size") or ""))
            mod = html.escape(str(item.get("modified") or ""))
            raw_path = str(item.get("path") or "")
            open_href = "fileopen://" + urllib.parse.quote(raw_path)
            rev_href = "filereveal://" + urllib.parse.quote(raw_path)

            meta_parts = [p for p in (folder, size, mod) if p]
            meta = " · ".join(meta_parts)
            row_html = (
                f"<span style='color:{TEXT_MUTED}; font-weight:700;'>{idx}.</span> "
                f"{icon} <a href='{html.escape(open_href)}' style='color:{TEXT_PRIMARY}; text-decoration:none; font-weight:600;'>"
                f"{name}</a>"
                f"&nbsp;&nbsp;<a href='{html.escape(rev_href)}' style='color:{ACCENT_INDIGO}; text-decoration:none; font-size:11px;'>[Folder]</a><br/>"
                f"<span style='color:{TEXT_MUTED}; font-size:11px;'>{meta}</span>"
            )
            row = QLabel(row_html)
            row.setWordWrap(True)
            row.setTextFormat(Qt.TextFormat.RichText)
            row.setOpenExternalLinks(False)
            row.linkActivated.connect(self._open_link)
            row.setStyleSheet(
                f"background: rgba(255, 255, 255, 8); border-radius: 10px; padding: 7px 10px; "
                f"font-family: {FONT_FAMILY}; font-size: 12.5px;"
            )
            self._layout.addWidget(row)

    def _render_system(self, card: dict[str, Any]) -> None:
        status_pill = "🟢 Online" if card.get("online", True) else "🟠 Offline Mode"
        header = QLabel(f"⚡  {card.get('title', 'System Monitor')}   ·   {status_pill}")
        header.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 12.5px; "
            f"font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(header)

        tiles = [
            ("CPU", f"{card.get('cpu_pct', 0)}%", "Processor"),
            ("RAM", f"{card.get('ram_pct', 0)}%", str(card.get("ram_detail") or "")),
            ("Storage", f"{card.get('disk_free_gb', 0)} GB", f"free / {card.get('disk_total_gb', 0)} GB"),
            ("Power", str(card.get("battery") or "OK"), ""),
        ]
        row = QHBoxLayout()
        row.setSpacing(8)
        for label, val, sub in tiles:
            sub_html = f"<br/><span style='color:{TEXT_MUTED}; font-size:10px;'>{html.escape(sub)}</span>" if sub else ""
            tile = QLabel(
                f"<span style='color:{ACCENT_CYAN}; font-size:10.5px; font-weight:700;'>{label}</span><br/>"
                f"<span style='color:{TEXT_PRIMARY}; font-size:14px; font-weight:700;'>{html.escape(val)}</span>"
                f"{sub_html}"
            )
            tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tile.setTextFormat(Qt.TextFormat.RichText)
            tile.setStyleSheet(
                f"background: rgba(255, 255, 255, 9); border-radius: 10px; padding: 7px 6px; "
                f"font-family: {FONT_FAMILY};"
            )
            row.addWidget(tile, 1)
        self._layout.addLayout(row)

    def _render_news(self, card: dict[str, Any]) -> None:
        header = QLabel(f"📰  {card.get('title', 'Top Headlines')}")
        header.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 12.5px; "
            f"font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(header)

        for art in (card.get("items") or [])[:5]:
            title = html.escape(str(art.get("title") or ""))
            src = html.escape(str(art.get("source") or "News"))
            ts = html.escape(str(art.get("time") or ""))
            url = str(art.get("url") or "")

            meta = f"{src} · {ts}" if ts else src
            if url:
                link_html = (
                    f"<a href='{html.escape(url)}' style='color:{TEXT_PRIMARY}; text-decoration:none; font-weight:600;'>"
                    f"{title}</a><br/>"
                    f"<span style='color:{TEXT_MUTED}; font-size:11px;'>{meta}</span>"
                )
            else:
                link_html = (
                    f"<span style='color:{TEXT_PRIMARY}; font-weight:600;'>{title}</span><br/>"
                    f"<span style='color:{TEXT_MUTED}; font-size:11px;'>{meta}</span>"
                )

            row = QLabel(link_html)
            row.setWordWrap(True)
            row.setTextFormat(Qt.TextFormat.RichText)
            row.setOpenExternalLinks(False)
            row.linkActivated.connect(self._open_link)
            row.setStyleSheet(
                f"background: rgba(255, 255, 255, 7); border-radius: 10px; padding: 7px 10px; "
                f"font-family: {FONT_FAMILY}; font-size: 12.5px;"
            )
            self._layout.addWidget(row)

    def _render_weather(self, card: dict[str, Any]) -> None:
        top = QHBoxLayout()
        top.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(2)
        loc = QLabel(str(card.get("location") or ""))
        loc.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 12.5px; font-weight: 700; background: transparent;"
        )
        left.addWidget(loc)

        temp = QLabel(f"{card.get('icon', '🌤️')}  {card.get('temp_c', 0)}°C  ({card.get('temp_f', 32)}°F)")
        temp.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 22px; font-weight: 700; background: transparent;"
        )
        left.addWidget(temp)

        cond = QLabel(
            f"{card.get('condition', '')}  ·  Feels like {card.get('feels_c', 0)}°C  ·  "
            f"Humidity {card.get('humidity', 0)}%  ·  Wind {card.get('wind_kph', 0)} km/h"
        )
        cond.setWordWrap(True)
        cond.setStyleSheet(f"color: {TEXT_SECONDARY}; font-family: {FONT_FAMILY}; font-size: 11.5px; background: transparent;")
        left.addWidget(cond)
        top.addLayout(left, 1)
        self._layout.addLayout(top)

        forecast = card.get("forecast") or []
        if forecast:
            f_row = QHBoxLayout()
            f_row.setSpacing(8)
            for day in forecast[:3]:
                pill = QLabel(
                    f"<b>{html.escape(str(day.get('day', '')))}</b>  {day.get('icon', '')}<br/>"
                    f"<span style='color:{TEXT_PRIMARY};'>{day.get('high_c', '')}°</span> / "
                    f"<span style='color:{TEXT_MUTED};'>{day.get('low_c', '')}°</span>"
                )
                pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
                pill.setStyleSheet(
                    f"background: rgba(255, 255, 255, 9); border-radius: 10px; padding: 6px 10px; "
                    f"color: {TEXT_SECONDARY}; font-family: {FONT_FAMILY}; font-size: 11.5px;"
                )
                f_row.addWidget(pill, 1)
            self._layout.addLayout(f_row)

    def _render_knowledge(self, card: dict[str, Any]) -> None:
        title = QLabel(str(card.get("title") or ""))
        title.setWordWrap(True)
        title.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 15px; font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(title)

        sub = str(card.get("subtitle") or "")
        if sub:
            sub_lbl = QLabel(sub)
            sub_lbl.setStyleSheet(
                f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 11.5px; font-weight: 600; background: transparent;"
            )
            self._layout.addWidget(sub_lbl)

        body = QLabel(str(card.get("summary") or ""))
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet(
            f"color: {TEXT_SECONDARY}; font-family: {FONT_FAMILY}; font-size: 12.5px; line-height: 1.45; background: transparent;"
        )
        self._layout.addWidget(body)

        url = str(card.get("url") or "")
        if url:
            src = html.escape(str(card.get("source") or "Source"))
            more = QLabel(f"<a href='{html.escape(url)}' style='color:{ACCENT_INDIGO}; text-decoration:none;'>Read full article on {src} →</a>")
            more.setTextFormat(Qt.TextFormat.RichText)
            more.setOpenExternalLinks(False)
            more.linkActivated.connect(self._open_link)
            more.setStyleSheet(f"font-family: {FONT_FAMILY}; font-size: 11.5px; background: transparent;")
            self._layout.addWidget(more)

    def _render_dictionary(self, card: dict[str, Any]) -> None:
        word = str(card.get("word") or "")
        phonetic = str(card.get("phonetic") or "")
        head = QLabel(f"📖  {word}   <span style='color:{TEXT_MUTED}; font-weight:400;'>{html.escape(phonetic)}</span>")
        head.setTextFormat(Qt.TextFormat.RichText)
        head.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 15px; font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(head)

        for m in (card.get("meanings") or [])[:3]:
            pos = html.escape(str(m.get("pos") or ""))
            defn = html.escape(str(m.get("definition") or ""))
            ex = html.escape(str(m.get("example") or ""))
            txt = f"<b style='color:{ACCENT_CYAN};'>{pos}</b> — {defn}"
            if ex:
                txt += f"<br/><i style='color:{TEXT_MUTED};'>“{ex}”</i>"
            lbl = QLabel(txt)
            lbl.setWordWrap(True)
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-family: {FONT_FAMILY}; font-size: 12.5px; background: transparent;")
            self._layout.addWidget(lbl)

    def _render_metric(self, card: dict[str, Any]) -> None:
        cat = QLabel(str(card.get("category") or ""))
        cat.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-family: {FONT_FAMILY}; font-size: 11.5px; font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(cat)

        expr = str(card.get("expression") or "")
        if expr:
            expr_lbl = QLabel(expr)
            expr_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-family: {FONT_FAMILY}; font-size: 12px; background: transparent;")
            self._layout.addWidget(expr_lbl)

        val = QLabel(str(card.get("value") or ""))
        val.setWordWrap(True)
        val.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_FAMILY}; font-size: 24px; font-weight: 700; background: transparent;"
        )
        self._layout.addWidget(val)

        detail = str(card.get("detail") or "")
        if detail:
            det_lbl = QLabel(detail)
            det_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-family: {FONT_FAMILY}; font-size: 11.5px; background: transparent;")
            self._layout.addWidget(det_lbl)

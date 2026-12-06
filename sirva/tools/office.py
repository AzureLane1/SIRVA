"""Universal typing and Microsoft Office (Word, PowerPoint, Excel, OneNote) automation for Windows."""

from __future__ import annotations

import json
import platform
import re
import time
from typing import Any

from sirva.tools import windows_extra


OFFICE_WINDOW_HINTS: dict[str, list[str]] = {
    "word": ["word", ".docx", ".doc", "document"],
    "powerpoint": ["powerpoint", ".pptx", ".ppt", "presentation"],
    "ppt": ["powerpoint", ".pptx", ".ppt", "presentation"],
    "excel": ["excel", ".xlsx", ".xls", "book"],
    "onenote": ["onenote"],
}

# Match genuine Windows paths like C:\Users\new_folder\doc.docx without swallowing trailing literal \n\n escapes
_WIN_PATH_TOKEN_RE = re.compile(
    r"[A-Za-z]:\\(?:(?!\\[rn](?:\\[rn]|[^A-Za-z0-9_.\-\\]|$))[^\s\"'<>|])+"
)

# Microsoft Word standard PageSetup dimensions: (wdPaperSize enum, width_pt, height_pt, label)
# 1 inch = 72.0 pt, 1 mm = 2.83465 pt
_WORD_PAPER_SIZES: dict[str, tuple[int, float, float, str]] = {
    "a4": (7, 595.3, 841.9, "A4"),
    "a3": (6, 841.9, 1190.6, "A3"),
    "a5": (11, 419.5, 595.3, "A5"),
    "letter": (2, 612.0, 792.0, "Letter"),
    "short": (2, 612.0, 792.0, "Letter (Short)"),
    "short bond": (2, 612.0, 792.0, "Letter (Short)"),
    "legal": (4, 612.0, 1008.0, "Legal"),
    "folio": (14, 612.0, 936.0, "Folio (Long)"),
    "long": (14, 612.0, 936.0, "Folio (Long)"),
    "long bond": (14, 612.0, 936.0, "Folio (Long)"),
    "executive": (5, 522.0, 756.0, "Executive"),
    "tabloid": (3, 792.0, 1224.0, "Tabloid"),
}

# Microsoft Word standard margin presets: (top_pt, bottom_pt, left_pt, right_pt, label)
_WORD_MARGINS: dict[str, tuple[float, float, float, float, str]] = {
    "narrow": (36.0, 36.0, 36.0, 36.0, "Narrow (0.5 in)"),
    "normal": (72.0, 72.0, 72.0, 72.0, "Normal (1 in)"),
    "standard": (72.0, 72.0, 72.0, 72.0, "Normal (1 in)"),
    "default": (72.0, 72.0, 72.0, 72.0, "Normal (1 in)"),
    "moderate": (72.0, 72.0, 54.0, 54.0, "Moderate"),
    "wide": (72.0, 72.0, 144.0, 144.0, "Wide"),
}


def _normalize_document_text(text: str) -> str:
    """Convert literal escaped newlines/tabs (e.g. '\\n\\n' from LLM tool JSON) into real line breaks
    while preserving genuine Windows file paths like 'C:\\Users\\new_folder\\file.docx'."""
    if not text:
        return ""
    saved_paths: list[str] = []

    def _stash_path(m: re.Match[str]) -> str:
        idx = len(saved_paths)
        saved_paths.append(m.group(0))
        return f"\x00SIRVAPATH{idx}\x00"

    cleaned = _WIN_PATH_TOKEN_RE.sub(_stash_path, str(text))
    # Unescape double- and single-escaped newline/tab literals produced by JSON tool calls
    cleaned = cleaned.replace("\\\\r\\\\n", "\n").replace("\\\\n", "\n").replace("\\\\t", "\t")
    cleaned = cleaned.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n").replace("\\t", "\t")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    for idx, orig in enumerate(saved_paths):
        cleaned = cleaned.replace(f"\x00SIRVAPATH{idx}\x00", orig)
    return cleaned


def _parse_word_paper_size(paper_size: str) -> tuple[int, float, float, str] | None:
    key = re.sub(r"\s+", " ", (paper_size or "").strip().lower())
    key = re.sub(r"\b(?:paper|size)\b", "", key).strip()
    if not key:
        return None
    if key in _WORD_PAPER_SIZES:
        return _WORD_PAPER_SIZES[key]
    for k, spec in _WORD_PAPER_SIZES.items():
        if k in key:
            return spec
    return None


def _parse_word_margins(margins: str) -> tuple[float, float, float, float, str] | None:
    key = re.sub(r"\s+", " ", (margins or "").strip().lower())
    key = re.sub(r"\b(?:margins?|border)\b", "", key).strip()
    if not key:
        return None
    if key in _WORD_MARGINS:
        return _WORD_MARGINS[key]
    for k, spec in _WORD_MARGINS.items():
        if k in key:
            return spec
    m = re.search(r"(\d+(?:\.\d+)?)\s*(in|inch|inches|cm|mm|pt)?", key)
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "in").lower()
        if unit in ("cm",):
            pts = val * 28.3465
            lbl = f"{val:g} cm"
        elif unit in ("mm",):
            pts = val * 2.83465
            lbl = f"{val:g} mm"
        elif unit in ("pt",):
            pts = val
            lbl = f"{val:g} pt"
        else:
            pts = val * 72.0
            lbl = f"{val:g} in"
        pts = max(14.0, min(216.0, pts))
        return (pts, pts, pts, pts, lbl)
    return None


def _apply_word_page_setup(
    doc: Any,
    *,
    paper_size: str = "",
    margins: str = "",
    orientation: str = "",
) -> list[str]:
    """Apply PageSetup (paper size, margins, orientation) directly to a Word COM Document."""
    if not (paper_size.strip() or margins.strip() or orientation.strip()):
        return []
    applied: list[str] = []
    try:
        ps = doc.PageSetup
    except Exception:
        return []

    orient_key = (orientation or "").strip().lower()
    is_landscape = "land" in orient_key
    is_portrait = "port" in orient_key

    if is_landscape:
        try:
            ps.Orientation = 1  # wdOrientLandscape
            applied.append("Orientation: Landscape")
        except Exception:
            pass
    elif is_portrait:
        try:
            ps.Orientation = 0  # wdOrientPortrait
            applied.append("Orientation: Portrait")
        except Exception:
            pass

    paper_spec = _parse_word_paper_size(paper_size)
    if paper_spec is not None:
        wd_enum, w_pt, h_pt, label = paper_spec
        try:
            ps.PaperSize = wd_enum
        except Exception:
            pass
        try:
            if is_landscape or (not is_portrait and getattr(ps, "Orientation", 0) == 1):
                ps.PageWidth = max(w_pt, h_pt)
                ps.PageHeight = min(w_pt, h_pt)
            else:
                ps.PageWidth = min(w_pt, h_pt)
                ps.PageHeight = max(w_pt, h_pt)
        except Exception:
            pass
        applied.append(f"Paper: {label}")

    margin_spec = _parse_word_margins(margins)
    if margin_spec is not None:
        top_pt, bottom_pt, left_pt, right_pt, label = margin_spec
        ps.TopMargin = top_pt
        ps.BottomMargin = bottom_pt
        ps.LeftMargin = left_pt
        ps.RightMargin = right_pt
        applied.append(f"Margins: {label}")

    return applied


_LINE_SPACING_NAMES: dict[str, float] = {
    "single": 1.0,
    "one": 1.0,
    "one and a half": 1.5,
    "1.5": 1.5,
    "double": 2.0,
    "two": 2.0,
    "triple": 3.0,
}


def _parse_float_setting(value: Any, *, named: dict[str, float] | None = None) -> float:
    """Safely coerce numeric or string LLM tool args (e.g. 12, '12pt', 'double', '1.5x', '') to float."""
    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip().lower()
    if not raw:
        return 0.0
    if named:
        for k, v in named.items():
            if k in raw:
                return v
    m = re.search(r"(\d+(?:\.\d+)?)", raw)
    return float(m.group(1)) if m else 0.0


def _strip_word_markdown(text: str) -> str:
    """Strip raw Markdown markers (### headings, **bold**, __bold__, *italic*, `code`) for clean Word prose."""
    if not text:
        return ""
    s = re.sub(r"^\s*#{1,6}\s+", "", text, flags=re.MULTILINE)
    s = re.sub(r"\*\*([^\n*]+?)\*\*", r"\1", s)
    s = re.sub(r"__([^\n_]+?)__", r"\1", s)
    s = re.sub(r"(?<!\*)\*([^\s*][^\n*]*?[^\s*])\*(?!\*)", r"\1", s)
    s = re.sub(r"`([^`\n]+)`", r"\1", s)
    return s


def _is_com_busy_error(exc: Exception) -> bool:
    """Detect transient Windows Office COM startup busy errors (RPC_E_CALL_REJECTED / SERVERCALL_RETRYLATER)."""
    msg = str(exc).lower()
    return any(tok in msg for tok in ("-2147418111", "-2147417846", "call was rejected", "busy", "retry"))


def _apply_word_typography(
    doc: Any,
    *,
    font_name: str = "",
    font_size: Any = 0.0,
    line_spacing: Any = 0.0,
) -> list[str]:
    """Apply font family, font size, and line spacing across a Word COM Document."""
    applied: list[str] = []
    if str(font_name or "").strip():
        try:
            clean_font = str(font_name).strip()
            doc.Content.Font.Name = clean_font
            applied.append(f"Font: {clean_font}")
        except Exception:
            pass
    parsed_size = _parse_float_setting(font_size)
    if parsed_size > 0:
        try:
            sz = max(6.0, min(96.0, parsed_size))
            doc.Content.Font.Size = sz
            applied.append(f"Size: {sz:g}pt")
        except Exception:
            pass
    parsed_spacing = _parse_float_setting(line_spacing, named=_LINE_SPACING_NAMES)
    if parsed_spacing > 0:
        try:
            ls = max(0.8, min(4.0, parsed_spacing))
            pf = doc.Content.ParagraphFormat
            if abs(ls - 1.0) < 0.05:
                pf.LineSpacingRule = 0  # wdLineSpaceSingle
            elif abs(ls - 1.5) < 0.05:
                pf.LineSpacingRule = 1  # wdLineSpace1pt5
            elif abs(ls - 2.0) < 0.05:
                pf.LineSpacingRule = 2  # wdLineSpaceDouble
            else:
                pf.LineSpacingRule = 5  # wdLineSpaceMultiple
                pf.LineSpacing = ls * 12.0
            applied.append(f"Spacing: {ls:g}x")
        except Exception:
            pass
    return applied


def _focus_target_or_hint(target_app: str) -> tuple[bool, str]:
    """Bring the requested Microsoft/desktop app window to the foreground on Windows."""
    clean = target_app.strip()
    if not clean:
        return True, "active window"

    hints = OFFICE_WINDOW_HINTS.get(clean.lower(), [clean])
    for hint in hints:
        res = windows_extra.focus_window(hint)
        if res.get("ok"):
            time.sleep(0.18)
            return True, str(res.get("title", clean))
    return False, clean


def _send_paste_ctrl_v() -> None:
    """Press Ctrl+V cleanly via pynput (or ctypes fallback on Windows)."""
    try:
        from pynput.keyboard import Controller, Key

        kb = Controller()
        with kb.pressed(Key.ctrl):
            kb.press("v")
            kb.release("v")
        return
    except Exception:
        pass

    if platform.system() == "Windows":
        import ctypes

        user32 = ctypes.windll.user32
        VK_CONTROL = 0x11
        VK_V = 0x56
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(VK_CONTROL, 0, 0, 0)
        user32.keybd_event(VK_V, 0, 0, 0)
        user32.keybd_event(VK_V, 0, KEYEVENTF_KEYUP, 0)
        user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)


def _send_enter() -> None:
    try:
        from pynput.keyboard import Controller, Key

        kb = Controller()
        kb.press(Key.enter)
        kb.release(Key.enter)
        return
    except Exception:
        pass

    if platform.system() == "Windows":
        import ctypes

        user32 = ctypes.windll.user32
        VK_RETURN = 0x0D
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(VK_RETURN, 0, 0, 0)
        user32.keybd_event(VK_RETURN, 0, KEYEVENTF_KEYUP, 0)


def _live_type_text(text: str, char_delay: float = 0.008) -> bool:
    """Type characters visibly into the focused Windows app using pynput."""
    try:
        from pynput.keyboard import Controller, Key

        kb = Controller()
        for ch in text:
            if ch == "\n":
                kb.press(Key.enter)
                kb.release(Key.enter)
            elif ch == "\t":
                kb.press(Key.tab)
                kb.release(Key.tab)
            else:
                kb.type(ch)
            if char_delay > 0:
                time.sleep(char_delay)
        return True
    except Exception:
        return False


def _paste_text_preserving_clipboard(text: str) -> dict[str, Any]:
    """Insert full Unicode/multiline text via clipboard Ctrl+V while preserving prior clipboard."""
    prev_clip = ""
    prev = windows_extra.get_clipboard_text()
    if prev.get("ok"):
        prev_clip = str(prev.get("text", ""))

    set_res = windows_extra.set_clipboard_text(text)
    if not set_res.get("ok"):
        return set_res

    time.sleep(0.08)
    _send_paste_ctrl_v()
    time.sleep(0.18)

    if prev_clip:
        try:
            windows_extra.set_clipboard_text(prev_clip)
        except Exception:
            pass
    return {"ok": True}


def _looks_like_document_header(text: str) -> bool:
    """Detect student/document headers (Name:, Section:, Date:, Course:, etc.) that belong at the TOP."""
    first_lines = [ln.strip().lower() for ln in (text or "").splitlines() if ln.strip()][:4]
    if not first_lines:
        return False
    header_prefixes = ("name:", "student:", "student name:", "section:", "date:", "course:", "subject:", "professor:", "instructor:", "class:")
    hits = sum(1 for ln in first_lines if ln.startswith(header_prefixes))
    return hits >= 2 or first_lines[0].startswith(("name:", "student name:", "student:"))


def _move_cursor_for_position(position: str) -> None:
    """Move cursor via keyboard shortcut before typing/pasting when using fallback UI automation."""
    pos = (position or "cursor").strip().lower()
    if pos == "top":
        press_keyboard_shortcut("ctrl+home")
        time.sleep(0.08)
    elif pos == "bottom":
        press_keyboard_shortcut("ctrl+end")
        time.sleep(0.08)
        _send_enter()
        _send_enter()
        time.sleep(0.06)
    elif pos == "replace":
        press_keyboard_shortcut("ctrl+a")
        time.sleep(0.08)
        press_keyboard_shortcut("backspace")
        time.sleep(0.08)


def type_into_app(
    text: str,
    target_app: str = "",
    live_typing: bool = True,
    press_enter: bool = False,
    position: str = "cursor",
) -> dict[str, Any]:
    """Type or insert text into any open Windows app (Word, PowerPoint, Excel, OneNote, Chrome, etc.).

    * ``position``: ``'cursor'`` (current cursor), ``'top'`` (start of document via Ctrl+Home),
      ``'bottom'`` (end via Ctrl+End), or ``'replace'`` (select all & replace via Ctrl+A).
    """
    text = _normalize_document_text(text)
    if not text:
        return {"ok": False, "error": "Text to type cannot be empty."}
    if platform.system() != "Windows":
        return {"ok": False, "error": "Live desktop typing is configured for Windows."}

    focused_name = "active window"
    if target_app.strip():
        ok, focused_name = _focus_target_or_hint(target_app)
        if not ok:
            return {
                "ok": False,
                "error": f"Could not find an open '{target_app}' window. Try opening {target_app} first.",
            }

    pos = (position or "cursor").strip().lower()
    if pos == "cursor" and _looks_like_document_header(text) and target_app.strip().lower() in ("word", ""):
        pos = "top"

    _move_cursor_for_position(pos)
    payload = f"{text.rstrip()}\n\n" if pos == "top" else text

    # Short/medium ASCII text types visibly character-by-character; longer/Unicode text pastes cleanly
    is_ascii = all(ord(c) < 128 for c in payload)
    if live_typing and is_ascii and len(payload) <= 350 and pos != "replace":
        if not _live_type_text(payload):
            paste_res = _paste_text_preserving_clipboard(payload)
            if not paste_res.get("ok"):
                return paste_res
    else:
        paste_res = _paste_text_preserving_clipboard(payload)
        if not paste_res.get("ok"):
            return paste_res

    if press_enter:
        time.sleep(0.05)
        _send_enter()

    return {
        "ok": True,
        "target": focused_name,
        "position": pos,
        "chars": len(payload),
        "badge": f"Typed into {focused_name[:22]}",
        "message": f"Typed {len(payload)} characters into {focused_name} ({pos}).",
    }


def _com_init() -> None:
    try:
        import comtypes

        comtypes.CoInitialize()
    except Exception:
        pass


def read_open_word_document() -> dict[str, Any]:
    """Read the full text of the currently active Microsoft Word document via Word COM."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "Microsoft Word automation is configured for Windows."}
    try:
        _com_init()
        import comtypes.client

        word = comtypes.client.GetActiveObject("Word.Application")
        if word.Documents.Count == 0:
            return {"ok": False, "error": "No Word document is currently open."}
        doc = word.ActiveDocument
        text = str(doc.Content.Text or "").replace("\r", "\n").strip()
        return {
            "ok": True,
            "name": str(getattr(doc, "Name", "Word Document")),
            "chars": len(text),
            "content": text[:8000],
            "badge": "Read Word Doc",
            "message": f"Read {len(text)} characters from {getattr(doc, 'Name', 'Word')}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not read open Word document: {exc}"}


def _get_or_create_office_app(prog_id: str, *, retries: int = 2) -> Any:
    """Attach to a running Office app (retrying briefly if mid-launch), or launch it visibly via COM.

    Launching via ``CreateObject`` bypasses the Office Start Screen cleanly so writing into Word,
    PowerPoint, or Excel works immediately even if the app was closed or launched 100ms ago!
    """
    _com_init()
    import comtypes.client

    for attempt in range(max(1, retries)):
        try:
            app = comtypes.client.GetActiveObject(prog_id)
            try:
                app.Visible = True
            except Exception:
                pass
            return app
        except Exception:
            if attempt + 1 < retries:
                time.sleep(0.25)

    app = comtypes.client.CreateObject(prog_id)
    try:
        app.Visible = True
    except Exception:
        pass
    return app


def format_word_document(
    paper_size: str = "",
    margins: str = "",
    orientation: str = "",
    font_name: str = "",
    font_size: float = 0.0,
    line_spacing: float = 0.0,
) -> dict[str, Any]:
    """Format the open Microsoft Word document's page setup (paper size, margins, orientation) and typography."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "Microsoft Word automation is configured for Windows."}
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            word = _get_or_create_office_app("Word.Application", retries=2)
            if word.Documents.Count == 0:
                word.Documents.Add()
            doc = word.ActiveDocument
            applied = _apply_word_page_setup(
                doc,
                paper_size=paper_size,
                margins=margins,
                orientation=orientation,
            )
            applied.extend(
                _apply_word_typography(
                    doc,
                    font_name=font_name,
                    font_size=font_size,
                    line_spacing=line_spacing,
                )
            )
            try:
                word.Activate()
            except Exception:
                pass
            if not applied:
                return {"ok": False, "error": "No valid formatting option was specified."}
            summary = ", ".join(applied)
            return {
                "ok": True,
                "method": "word_com",
                "applied": applied,
                "badge": f"Word: {applied[0]}",
                "message": f"Formatted Microsoft Word document ({summary}).",
            }
        except Exception as exc:
            last_exc = exc
            if attempt < 2 and _is_com_busy_error(exc):
                time.sleep(0.35)
                continue
            break
    return {"ok": False, "error": f"Could not format Microsoft Word document: {last_exc}"}


def write_in_word(
    content: str,
    heading: str = "",
    position: str = "bottom",
    paper_size: str = "",
    margins: str = "",
    orientation: str = "",
    font_name: str = "",
    font_size: float = 0.0,
    line_spacing: float = 0.0,
) -> dict[str, Any]:
    """Write or update text cleanly inside Microsoft Word (auto-opens a blank document if Word isn't open yet!)
    and automatically apply requested Page Setup (paper size, margins, orientation) & typography.

    * ``position='top'``: Inserts at the very top of the document above existing text (ideal for Name/Section/Date headers!).
    * ``position='replace'``: Cleanly replaces the entire Word document (ideal for 'humanize it' / 'rewrite it' / 'make it longer'!).
    * ``position='bottom'``: Appends cleanly at the end of the document (never splits words at a stray cursor!).
    * ``position='cursor'``: Inserts at the active cursor (auto-upgrades to 'top' if text is a Name/Section/Date header).
    """
    if platform.system() != "Windows":
        return {"ok": False, "error": "Microsoft Word automation is configured for Windows."}

    clean_heading = _strip_word_markdown(_normalize_document_text(heading)).strip()
    clean_content = _strip_word_markdown(_normalize_document_text(content)).strip()
    full_text = f"{clean_heading}\n\n{clean_content}" if clean_heading else clean_content
    pos = (position or "bottom").strip().lower()
    if pos not in ("top", "bottom", "replace", "cursor"):
        pos = "bottom"
    if _looks_like_document_header(full_text) and pos in ("cursor", "bottom"):
        pos = "top"

    # 1. Direct Word COM API (attaches to open Word OR launches Word visibly with a fresh blank doc,
    #    with retry on Word startup RPC_E_CALL_REJECTED busy responses!)
    for attempt in range(3):
        try:
            word = _get_or_create_office_app("Word.Application", retries=2)
            if word.Documents.Count == 0:
                word.Documents.Add()
            doc = word.ActiveDocument

            applied_fmt = _apply_word_page_setup(
                doc,
                paper_size=paper_size,
                margins=margins,
                orientation=orientation,
            )

            word_block = full_text.replace("\n", "\r")
            wrote_at_start = False
            if pos == "top":
                rng = doc.Range(0, 0)
                existing = str(doc.Content.Text or "").strip()
                rng.InsertBefore(word_block + ("\r\r" if existing else "\r"))
                wrote_at_start = True
            elif pos == "replace":
                doc.Content.Text = word_block + "\r"
                wrote_at_start = True
            elif pos == "bottom":
                existing = str(doc.Content.Text or "").strip()
                if existing:
                    doc.Content.InsertAfter("\r\r" + word_block + "\r")
                else:
                    doc.Content.Text = word_block + "\r"
                    wrote_at_start = True
            else:
                sel = word.Selection
                if clean_heading:
                    sel.TypeText(clean_heading)
                    sel.TypeParagraph()
                    sel.TypeParagraph()
                for para in clean_content.split("\n"):
                    sel.TypeText(para)
                    sel.TypeParagraph()

            applied_fmt.extend(
                _apply_word_typography(
                    doc,
                    font_name=font_name,
                    font_size=font_size,
                    line_spacing=line_spacing,
                )
            )

            if clean_heading and wrote_at_start:
                try:
                    doc.Paragraphs(1).Range.Font.Bold = True
                except Exception:
                    pass

            try:
                word.Activate()
            except Exception:
                pass

            fmt_suffix = f" ({', '.join(applied_fmt)})" if applied_fmt else ""
            return {
                "ok": True,
                "method": "word_com",
                "position": pos,
                "chars": len(full_text),
                "applied_formatting": applied_fmt,
                "badge": f"Word ({pos.title()})",
                "message": f"Updated Microsoft Word ({pos}){fmt_suffix}.",
            }
        except Exception as exc:
            if attempt < 2 and _is_com_busy_error(exc):
                time.sleep(0.35)
                continue
            break

    # 2. Fallback: focus Word window, move cursor cleanly (Ctrl+Home / Ctrl+End / Ctrl+A), and paste
    return type_into_app(full_text, target_app="Word", live_typing=False, position=pos)


def add_powerpoint_slide(
    title: str,
    bullets: list[str] | str = "",
    speaker_notes: str = "",
) -> dict[str, Any]:
    """Add a new slide with title, bullet points, and optional speaker notes to Microsoft PowerPoint (auto-opens if needed)."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "Microsoft PowerPoint automation is configured for Windows."}

    clean_title = _normalize_document_text(title).strip()
    clean_notes = _normalize_document_text(speaker_notes).strip()
    bullet_list: list[str]
    if isinstance(bullets, list):
        bullet_list = [_normalize_document_text(str(b)).strip() for b in bullets if str(b).strip()]
    else:
        bullet_list = [ln.lstrip("-•* ").strip() for ln in _normalize_document_text(str(bullets)).splitlines() if ln.strip()]

    # 1. Try direct PowerPoint COM automation (attach or auto-launch visibly)
    try:
        ppt = _get_or_create_office_app("PowerPoint.Application", retries=2)
        if ppt.Presentations.Count == 0:
            prs = ppt.Presentations.Add()
        else:
            prs = ppt.ActivePresentation

        # ppLayoutText = 2 (Title and Content slide)
        slide_index = prs.Slides.Count + 1
        slide = prs.Slides.Add(slide_index, 2)
        if slide.Shapes.HasTitle:
            slide.Shapes.Title.TextFrame.TextRange.Text = clean_title
        if bullet_list and slide.Shapes.Placeholders.Count >= 2:
            body_shape = slide.Shapes.Placeholders.Item(2)
            body_shape.TextFrame.TextRange.Text = "\r".join(bullet_list)
        if clean_notes:
            try:
                slide.NotesPage.Shapes.Placeholders.Item(2).TextFrame.TextRange.Text = clean_notes
            except Exception:
                pass
        try:
            ppt.Activate()
        except Exception:
            pass

        return {
            "ok": True,
            "method": "powerpoint_com",
            "slide_number": slide_index,
            "badge": f"Added PPT Slide #{slide_index}",
            "message": f"Added slide #{slide_index} ('{clean_title}') to your PowerPoint presentation.",
        }
    except Exception:
        pass

    # 2. Fallback: focus PowerPoint and type/paste into the active slide box
    combined = clean_title
    if bullet_list:
        combined += "\n" + "\n".join(f"- {b}" for b in bullet_list)
    return type_into_app(combined, target_app="PowerPoint", live_typing=False)


def write_in_excel(
    cell: str = "A1",
    value: str = "",
    table_json: str = "",
) -> dict[str, Any]:
    """Write a value, formula (e.g. '=SUM(B2:B10)'), or 2D JSON table into Microsoft Excel (auto-opens if needed)."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "Microsoft Excel automation is configured for Windows."}

    rows: list[list[Any]] | None = None
    if table_json.strip():
        try:
            parsed = json.loads(table_json)
            if isinstance(parsed, list):
                rows = [r if isinstance(r, list) else [r] for r in parsed]
        except json.JSONDecodeError:
            rows = None

    # 1. Try direct Excel COM automation (attach or auto-launch visibly)
    try:
        excel = _get_or_create_office_app("Excel.Application", retries=2)
        if excel.Workbooks.Count == 0:
            excel.Workbooks.Add()
        sheet = excel.ActiveSheet
        start_cell = (cell or "A1").strip().upper()

        if rows:
            anchor = sheet.Range(start_cell)
            r0, c0 = int(anchor.Row), int(anchor.Column)
            for ri, row in enumerate(rows):
                for ci, val in enumerate(row):
                    sheet.Cells(r0 + ri, c0 + ci).Value = val
            return {
                "ok": True,
                "method": "excel_com",
                "cell": start_cell,
                "rows_written": len(rows),
                "badge": f"Excel: {len(rows)} rows at {start_cell}",
                "message": f"Wrote {len(rows)} row(s) starting at {start_cell} in Excel.",
            }

        sheet.Range(start_cell).Value = value
        return {
            "ok": True,
            "method": "excel_com",
            "cell": start_cell,
            "badge": f"Excel {start_cell}",
            "message": f"Entered '{value}' into cell {start_cell} in Excel.",
        }
    except Exception:
        pass

    # 2. Fallback: focus Excel and type into active cell
    if rows:
        tsv = "\n".join("\t".join(str(x) for x in r) for r in rows)
        return type_into_app(tsv, target_app="Excel", live_typing=False)
    return type_into_app(str(value), target_app="Excel", live_typing=True, press_enter=True)


def write_in_onenote(content: str, title: str = "") -> dict[str, Any]:
    """Type or insert topic notes directly into the currently open Microsoft OneNote page."""
    clean_title = _normalize_document_text(title).strip()
    clean_content = _normalize_document_text(content).strip()
    full_text = f"{clean_title}\n\n{clean_content}" if clean_title else clean_content
    res = type_into_app(full_text, target_app="OneNote", live_typing=len(full_text) <= 350)
    if res.get("ok"):
        res["badge"] = "Typed in OneNote"
    return res


def press_keyboard_shortcut(keys: str) -> dict[str, Any]:
    """Send a keyboard shortcut like 'ctrl+s', 'ctrl+b', 'ctrl+z', 'f5', or 'alt+tab' to the active app."""
    if platform.system() != "Windows":
        return {"ok": False, "error": "Keyboard shortcuts are configured for Windows."}
    parts = [p.strip().lower() for p in keys.split("+") if p.strip()]
    if not parts:
        return {"ok": False, "error": "Shortcut keys cannot be empty."}

    try:
        from pynput.keyboard import Controller, Key

        special_map = {
            "ctrl": Key.ctrl,
            "control": Key.ctrl,
            "alt": Key.alt,
            "shift": Key.shift,
            "win": Key.cmd,
            "cmd": Key.cmd,
            "enter": Key.enter,
            "return": Key.enter,
            "tab": Key.tab,
            "esc": Key.esc,
            "escape": Key.esc,
            "space": Key.space,
            "backspace": Key.backspace,
            "delete": Key.delete,
            "up": Key.up,
            "down": Key.down,
            "left": Key.left,
            "right": Key.right,
            "home": Key.home,
            "end": Key.end,
            "page_up": Key.page_up,
            "page_down": Key.page_down,
            "f1": Key.f1, "f2": Key.f2, "f3": Key.f3, "f4": Key.f4,
            "f5": Key.f5, "f6": Key.f6, "f7": Key.f7, "f8": Key.f8,
            "f9": Key.f9, "f10": Key.f10, "f11": Key.f11, "f12": Key.f12,
        }
        kb = Controller()
        resolved = [special_map.get(p, p) for p in parts]
        for k in resolved:
            kb.press(k)
        time.sleep(0.04)
        for k in reversed(resolved):
            kb.release(k)
        return {
            "ok": True,
            "keys": keys,
            "badge": f"Shortcut: {keys.upper()}",
            "message": f"Pressed {keys.upper()}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not send shortcut '{keys}': {exc}"}

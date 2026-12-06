"""Universal typing and Microsoft Office (Word, PowerPoint, Excel, OneNote) automation for Windows."""

from __future__ import annotations

import json
import platform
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


def write_in_word(content: str, heading: str = "", position: str = "bottom") -> dict[str, Any]:
    """Write or update text cleanly inside Microsoft Word (auto-opens a blank document if Word isn't open yet!).

    * ``position='top'``: Inserts at the very top of the document above existing text (ideal for Name/Section/Date headers!).
    * ``position='replace'``: Cleanly replaces the entire Word document (ideal for 'humanize it' / 'rewrite it' / 'make it longer'!).
    * ``position='bottom'``: Appends cleanly at the end of the document (never splits words at a stray cursor!).
    * ``position='cursor'``: Inserts at the active cursor (auto-upgrades to 'top' if text is a Name/Section/Date header).
    """
    if platform.system() != "Windows":
        return {"ok": False, "error": "Microsoft Word automation is configured for Windows."}

    full_text = f"{heading.strip()}\n\n{content.strip()}" if heading.strip() else content.strip()
    pos = (position or "bottom").strip().lower()
    if pos not in ("top", "bottom", "replace", "cursor"):
        pos = "bottom"
    if _looks_like_document_header(full_text) and pos in ("cursor", "bottom"):
        pos = "top"

    # 1. Direct Word COM API (attaches to open Word OR launches Word visibly with a fresh blank doc!)
    try:
        word = _get_or_create_office_app("Word.Application", retries=2)
        if word.Documents.Count == 0:
            word.Documents.Add()
        doc = word.ActiveDocument
        word_block = full_text.replace("\r\n", "\n").replace("\n", "\r")

        if pos == "top":
            rng = doc.Range(0, 0)
            existing = str(doc.Content.Text or "").strip()
            rng.InsertBefore(word_block + ("\r\r" if existing else "\r"))
        elif pos == "replace":
            doc.Content.Text = word_block + "\r"
        elif pos == "bottom":
            existing = str(doc.Content.Text or "").strip()
            if existing:
                doc.Content.InsertAfter("\r\r" + word_block + "\r")
            else:
                doc.Content.Text = word_block + "\r"
        else:
            sel = word.Selection
            if heading.strip():
                sel.TypeText(heading.strip())
                sel.TypeParagraph()
            for para in content.strip().split("\n"):
                sel.TypeText(para)
                sel.TypeParagraph()

        try:
            word.Activate()
        except Exception:
            pass

        return {
            "ok": True,
            "method": "word_com",
            "position": pos,
            "chars": len(full_text),
            "badge": f"Word ({pos.title()})",
            "message": f"Updated Microsoft Word ({pos}).",
        }
    except Exception:
        pass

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

    bullet_list: list[str]
    if isinstance(bullets, list):
        bullet_list = [str(b).strip() for b in bullets if str(b).strip()]
    else:
        bullet_list = [ln.lstrip("-•* ").strip() for ln in str(bullets).splitlines() if ln.strip()]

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
            slide.Shapes.Title.TextFrame.TextRange.Text = title.strip()
        if bullet_list and slide.Shapes.Placeholders.Count >= 2:
            body_shape = slide.Shapes.Placeholders.Item(2)
            body_shape.TextFrame.TextRange.Text = "\r".join(bullet_list)
        if speaker_notes.strip():
            try:
                slide.NotesPage.Shapes.Placeholders.Item(2).TextFrame.TextRange.Text = speaker_notes.strip()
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
            "message": f"Added slide #{slide_index} ('{title.strip()}') to your PowerPoint presentation.",
        }
    except Exception:
        pass

    # 2. Fallback: focus PowerPoint and type/paste into the active slide box
    combined = title.strip()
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
    full_text = f"{title.strip()}\n\n{content.strip()}" if title.strip() else content.strip()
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

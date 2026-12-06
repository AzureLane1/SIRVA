"""Laptop-wide file search, browsing, reading (text/code/PDF/DOCX/PPTX), and opening."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


SKIP_DIRS: frozenset[str] = frozenset(
    {
        "windows",
        "$recycle.bin",
        "system volume information",
        "programdata",
        "program files",
        "program files (x86)",
        "node_modules",
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        ".mypy_cache",
        ".pytest_cache",
        "appdata",
        "anaconda3",
        "miniconda3",
        "conda",
        "site-packages",
        "go",
        "scoop",
        "intel",
        "nvidia",
        "cache",
        "caches",
    }
)

COMMON_FOLDER_ALIASES: dict[str, str] = {
    "home": "",
    "desktop": "Desktop",
    "documents": "Documents",
    "docs": "Documents",
    "downloads": "Downloads",
    "pictures": "Pictures",
    "photos": "Pictures",
    "music": "Music",
    "videos": "Videos",
    "onedrive": "OneDrive",
}


def file_icon_for(name: str, is_dir: bool = False) -> str:
    """Return a clean Siri-style icon emoji based on file type."""
    if is_dir:
        return "📁"
    ext = Path(name).suffix.lower()
    if ext in (".ppt", ".pptx", ".key"):
        return "📊"
    if ext in (".doc", ".docx", ".rtf", ".odt"):
        return "📄"
    if ext == ".pdf":
        return "📕"
    if ext in (".xls", ".xlsx", ".csv"):
        return "📈"
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"):
        return "🖼️"
    if ext in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
        return "🎬"
    if ext in (".mp3", ".wav", ".flac", ".m4a", ".ogg"):
        return "🎵"
    if ext in (".py", ".js", ".ts", ".html", ".css", ".json", ".cpp", ".java", ".cs"):
        return "💻"
    if ext in (".zip", ".rar", ".7z", ".tar", ".gz"):
        return "🗜️"
    return "📝"


def _normalize_compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _match_score(name: str, needle: str, tokens: list[str], compact: str) -> int:
    """Return relevance score (>0 if matched, 0 if not).

    Matches 'green vision' against 'GreenVision_Final.pptx', 'green_vision.pdf',
    'Green-Vision', and 'Green Vision Report.docx' effortlessly!
    """
    if not needle:
        return 1
    low = name.lower()
    stem_low = Path(name).stem.lower()
    comp_name = _normalize_compact(name)
    comp_stem = _normalize_compact(stem_low)

    if stem_low == needle or (compact and comp_stem == compact):
        return 100
    if stem_low.startswith(needle) or (compact and comp_stem.startswith(compact)):
        return 80
    if needle in low:
        return 60
    if compact and compact in comp_name:
        return 55
    if tokens and all(tok in low for tok in tokens):
        return 45
    return 0


def build_files_card(title: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a native Siri clickable Files Card payload for SirvaOverlay."""
    items: list[dict[str, str]] = []
    for r in results[:6]:
        full = str(r.get("path") or "")
        parent_name = Path(full).parent.name if full else ""
        is_dir = r.get("type") == "folder"
        items.append(
            {
                "name": str(r.get("name") or ""),
                "path": full,
                "folder": parent_name,
                "size": str(r.get("size") or ("Folder" if is_dir else "")),
                "modified": str(r.get("modified") or ""),
                "icon": file_icon_for(str(r.get("name") or ""), is_dir=is_dir),
            }
        )
    return {
        "kind": "files",
        "title": title,
        "items": items,
    }


def resolve_user_path(path_str: str | None) -> Path:
    """Resolve shortcuts like 'Desktop', 'Documents', '~', or full drive paths."""
    if not path_str or not path_str.strip():
        return Path.home()

    raw = path_str.strip()
    lower = raw.lower()
    if lower in COMMON_FOLDER_ALIASES:
        rel = COMMON_FOLDER_ALIASES[lower]
        return Path.home() / rel if rel else Path.home()

    expanded = os.path.expandvars(os.path.expanduser(raw))
    p = Path(expanded)
    if not p.is_absolute():
        home_candidate = Path.home() / p
        if home_candidate.exists():
            return home_candidate
    return p


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.1f} PB"


def list_directory(path: str = "Desktop", limit: int = 50) -> dict[str, Any]:
    """List files and folders inside a directory on the laptop."""
    target = resolve_user_path(path)
    if not target.exists():
        return {"ok": False, "error": f"Path does not exist: {target}"}
    if not target.is_dir():
        return {"ok": False, "error": f"Path is not a folder: {target}"}

    entries: list[dict[str, Any]] = []
    try:
        items = sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        for item in items[:limit]:
            try:
                stat = item.stat()
                entries.append(
                    {
                        "name": item.name,
                        "path": str(item),
                        "type": "folder" if item.is_dir() else "file",
                        "size": "" if item.is_dir() else _human_size(stat.st_size),
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                    }
                )
            except OSError:
                continue
        return {
            "ok": True,
            "directory": str(target),
            "count": len(entries),
            "entries": entries,
            "message": f"Listed {len(entries)} items in {target}.",
        }
    except PermissionError:
        return {"ok": False, "error": f"Permission denied accessing {target}."}


# Spotlight-grade in-memory file index for instant (<3ms) Desktop/Documents/Downloads/OneDrive lookup
_QUICK_INDEX_LOCK = __import__("threading").Lock()
_QUICK_FILE_INDEX: list[tuple[str, str, str, float, str]] = []  # (name, full_path, type, mtime, size_str)
_QUICK_INDEX_HOME: str = ""
_QUICK_INDEX_TS: float = 0.0
_QUICK_INDEX_TTL: float = 180.0


def refresh_quick_file_index(force: bool = False, max_entries: int = 8000, time_budget_sec: float = 2.0) -> int:
    """Warm an in-memory index of user Desktop/Documents/Downloads/OneDrive/Pictures files for <3ms lookup."""
    global _QUICK_FILE_INDEX, _QUICK_INDEX_HOME, _QUICK_INDEX_TS

    home = Path.home()
    home_str = str(home)
    now = time.monotonic()
    if not force and _QUICK_FILE_INDEX and _QUICK_INDEX_HOME == home_str and (now - _QUICK_INDEX_TS) < _QUICK_INDEX_TTL:
        return len(_QUICK_FILE_INDEX)

    candidates = [
        home / "Desktop",
        home / "OneDrive" / "Desktop",
        home / "Documents",
        home / "OneDrive" / "Documents",
        home / "Downloads",
        home / "OneDrive",
        home / "Pictures",
    ]
    roots: list[Path] = []
    seen_r: set[Path] = set()
    for r in candidates:
        try:
            rp = r.resolve()
        except OSError:
            rp = r
        if r.exists() and rp not in seen_r:
            roots.append(r)
            seen_r.add(rp)

    entries: list[tuple[str, str, str, float, str]] = []
    seen_paths: set[str] = set()
    deadline = time.monotonic() + max(0.5, float(time_budget_sec))

    for root in roots:
        if time.monotonic() >= deadline or len(entries) >= max_entries:
            break
        root_depth = len(root.parts)
        for current_root, dirs, files_list in os.walk(root, topdown=True):
            if time.monotonic() >= deadline or len(entries) >= max_entries:
                break
            cur_path = Path(current_root)
            depth = len(cur_path.parts) - root_depth
            dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith(".")]
            for dname in dirs:
                dp = str(cur_path / dname)
                if dp not in seen_paths:
                    seen_paths.add(dp)
                    entries.append((dname, dp, "folder", 0.0, "Folder"))
            if depth >= 4:
                dirs[:] = []
            for fname in files_list:
                fp = str(cur_path / fname)
                if fp in seen_paths:
                    continue
                seen_paths.add(fp)
                try:
                    st = os.stat(fp)
                    entries.append((fname, fp, "file", st.st_mtime, _human_size(st.st_size)))
                except OSError:
                    entries.append((fname, fp, "file", 0.0, ""))
                if len(entries) >= max_entries:
                    break

    with _QUICK_INDEX_LOCK:
        _QUICK_FILE_INDEX = entries
        _QUICK_INDEX_HOME = home_str
        _QUICK_INDEX_TS = time.monotonic()
    return len(entries)


def search_files(
    query: str,
    root_path: str = "",
    extension: str = "",
    max_results: int = 15,
    max_depth: int = 5,
    include_folders: bool = True,
    time_budget_sec: float = 2.0,
) -> dict[str, Any]:
    """Fast, space-insensitive file & folder search across the laptop with <3ms Spotlight index + live walk."""
    needle = query.strip().lower()
    tokens = _tokenize(needle)
    compact = _normalize_compact(needle)
    ext_filter = extension.strip().lower()
    if ext_filter and not ext_filter.startswith("."):
        ext_filter = "." + ext_filter

    explicit_root = bool(root_path.strip())

    # Fast <3ms in-memory Spotlight index check for default laptop searches!
    if not explicit_root:
        home_str = str(Path.home())
        with _QUICK_INDEX_LOCK:
            idx_ready = bool(_QUICK_FILE_INDEX) and _QUICK_INDEX_HOME == home_str and (time.monotonic() - _QUICK_INDEX_TS) < _QUICK_INDEX_TTL
            idx_snapshot = list(_QUICK_FILE_INDEX) if idx_ready else []
        if idx_snapshot:
            fast_scored: list[tuple[int, float, dict[str, Any]]] = []
            for name, full_path, ftype, mtime, size_str in idx_snapshot:
                if ftype == "folder" and (not include_folders or ext_filter or not needle):
                    continue
                if ext_filter and not name.lower().endswith(ext_filter):
                    continue
                sc = _match_score(name, needle, tokens, compact)
                if sc > 0:
                    mod_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M") if mtime > 0 else ""
                    fast_scored.append(
                        (
                            sc - (2 if ftype == "folder" else 0),
                            mtime,
                            {"name": name, "path": full_path, "type": ftype, "size": size_str, "modified": mod_str},
                        )
                    )
            if fast_scored:
                fast_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
                matches = [entry for _s, _m, entry in fast_scored[:max_results] if os.path.exists(entry["path"])]
                if matches:
                    card_title = f"Files matching '{query}'" if query.strip() else f"Files ({ext_filter or 'Recent'})"
                    return {
                        "ok": True,
                        "query": query,
                        "count": len(matches),
                        "results": matches,
                        "rich_card": build_files_card(card_title, matches),
                        "badge": f"Found {len(matches)} file(s)",
                        "message": f"Found {len(matches)} file(s) matching '{query}'.",
                    }

    if explicit_root:
        priority_roots = [resolve_user_path(root_path)]
        fallback_roots: list[Path] = []
    else:
        home = Path.home()
        # Priority folders cover 99% of user files (including OneDrive-synced Windows Desktop/Documents!)
        candidates = [
            home / "Desktop",
            home / "OneDrive" / "Desktop",
            home / "Documents",
            home / "OneDrive" / "Documents",
            home / "Downloads",
            home / "OneDrive",
            home / "Pictures",
            home / "Videos",
            home / "Music",
        ]
        priority_roots = []
        seen_r: set[Path] = set()
        for r in candidates:
            try:
                rp = r.resolve()
            except OSError:
                rp = r
            if r.exists() and rp not in seen_r:
                priority_roots.append(r)
                seen_r.add(rp)
        fallback_roots = [home]
        # Also include quick top-level scan of extra Windows drives (D:\, E:\) ONLY if nothing found yet
        if platform.system() == "Windows":
            for drive_letter in ("D:", "E:"):
                dp = Path(f"{drive_letter}\\")
                if dp.exists():
                    fallback_roots.append(dp)

    scored_matches: list[tuple[int, float, dict[str, Any]]] = []
    visited_paths: set[str] = set()
    deadline = time.monotonic() + max(0.3, float(time_budget_sec))

    def _scan_root(root: Path, depth_limit: int) -> None:
        if not root.exists() or time.monotonic() >= deadline:
            return
        root_depth = len(root.parts)
        for current_root, dirs, files_list in os.walk(root, topdown=True):
            if time.monotonic() >= deadline:
                break
            cur_path = Path(current_root)
            depth = len(cur_path.parts) - root_depth

            # Prune noisy system/dev folders immediately
            dirs[:] = [
                d
                for d in dirs
                if d.lower() not in SKIP_DIRS and not d.startswith(".")
            ]

            # Match folder names too (unless filtering strictly by a file extension)
            if include_folders and not ext_filter and needle:
                for dname in dirs:
                    score = _match_score(dname, needle, tokens, compact)
                    if score > 0:
                        full_dir = str(cur_path / dname)
                        if full_dir not in visited_paths:
                            visited_paths.add(full_dir)
                            try:
                                st = os.stat(full_dir)
                                mtime = st.st_mtime
                                mod_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
                            except OSError:
                                mtime = 0.0
                                mod_str = ""
                            scored_matches.append(
                                (
                                    score - 2,
                                    mtime,
                                    {
                                        "name": dname,
                                        "path": full_dir,
                                        "type": "folder",
                                        "size": "Folder",
                                        "modified": mod_str,
                                    },
                                )
                            )

            if depth >= depth_limit:
                dirs[:] = []

            for fname in files_list:
                fname_lower = fname.lower()
                if ext_filter and not fname_lower.endswith(ext_filter):
                    continue
                score = _match_score(fname, needle, tokens, compact)
                if score <= 0:
                    continue

                full_path = str(cur_path / fname)
                if full_path in visited_paths:
                    continue
                visited_paths.add(full_path)

                try:
                    stat = os.stat(full_path)
                    mtime = stat.st_mtime
                    entry = {
                        "name": fname,
                        "path": full_path,
                        "type": "file",
                        "size": _human_size(stat.st_size),
                        "modified": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                    }
                except OSError:
                    mtime = 0.0
                    entry = {"name": fname, "path": full_path, "type": "file"}

                scored_matches.append((score, mtime, entry))
                if len(scored_matches) >= max_results * 2:
                    return

    for root in priority_roots:
        _scan_root(root, max_depth)
        if len(scored_matches) >= max_results:
            break

    # Only fall back to scanning home / D:\ if priority folders had ZERO hits (prevents 15s stalls!)
    if not scored_matches and fallback_roots:
        for root in fallback_roots:
            _scan_root(root, min(3, max_depth))
            if scored_matches or time.monotonic() >= deadline:
                break

    scored_matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    matches = [entry for _score, _mtime, entry in scored_matches[:max_results]]

    card_title = f"Files matching '{query}'" if query.strip() else f"Files ({ext_filter or 'Recent'})"
    res: dict[str, Any] = {
        "ok": True,
        "query": query,
        "count": len(matches),
        "results": matches,
        "message": f"Found {len(matches)} file(s) matching '{query}'.",
    }
    if matches:
        res["rich_card"] = build_files_card(card_title, matches)
        res["badge"] = f"Found {len(matches)} file(s)"
    return res


def find_and_open_file(query: str, root_path: str = "", extension: str = "") -> dict[str, Any]:
    """Quickly find and open a file/folder by name, or show a clickable Siri Files Card if multiple match."""
    search_res = search_files(query=query, root_path=root_path, extension=extension, max_results=10)
    results = search_res.get("results") or []
    if not results:
        return {
            "ok": False,
            "count": 0,
            "results": [],
            "error": f"I couldn't find any files or folders matching '{query}' in Desktop, Documents, Downloads, or OneDrive.",
        }

    # If exactly 1 match (or a clear exact filename match), open it immediately!
    q_comp = _normalize_compact(query)
    exact_matches = [r for r in results if _normalize_compact(Path(r["name"]).stem) == q_comp]
    if len(results) == 1 or len(exact_matches) == 1:
        target = exact_matches[0] if len(exact_matches) == 1 else results[0]
        opened = open_file(target["path"])
        if opened.get("ok"):
            opened["results"] = results
            opened["count"] = len(results)
            opened["rich_card"] = build_files_card(f"Opened — {target['name']}", [target])
            return opened
        return opened

    # Multiple matching files -> show clickable Siri Files Card immediately (<150ms!)
    names_preview = ", ".join(r["name"] for r in results[:3])
    return {
        "ok": True,
        "opened": False,
        "count": len(results),
        "results": results,
        "rich_card": build_files_card(f"Files matching '{query}' ({len(results)})", results),
        "badge": f"📂 {len(results)} files found",
        "message": (
            f"I found {len(results)} files for '{query}', including {names_preview}. "
            f"Click any file on the card above, or tell me which one to open!"
        ),
    }


def reveal_in_explorer(path: str) -> dict[str, Any]:
    """Open File Explorer with the specified file selected."""
    target = resolve_user_path(path)
    if not target.exists():
        return {"ok": False, "error": f"File not found: {target}"}
    try:
        if platform.system() == "Windows":
            subprocess.Popen(["explorer.exe", f"/select,{target}"], shell=False)
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", "-R", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target.parent)])
        return {"ok": True, "path": str(target), "message": f"Revealed {target.name} in File Explorer."}
    except Exception as exc:
        return {"ok": False, "error": f"Could not open folder: {exc}"}


def _read_pdf(path: Path, max_chars: int) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chunks: list[str] = []
    total = 0
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        header = f"--- Page {idx} ---\n"
        chunks.append(header + text)
        total += len(header) + len(text)
        if total >= max_chars:
            break
    return "\n".join(chunks)[:max_chars]


def _read_docx(path: Path, max_chars: int) -> str:
    import docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    return "\n".join(parts)[:max_chars]


def _read_pptx(path: Path, max_chars: int) -> str:
    from pptx import Presentation

    prs = Presentation(str(path))
    slides_out: list[str] = []
    for idx, slide in enumerate(prs.slides, start=1):
        texts: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                t = shape.text_frame.text.strip()
                if t:
                    texts.append(t)
        slides_out.append(f"--- Slide {idx} ---\n" + "\n".join(texts))
    return "\n\n".join(slides_out)[:max_chars]


def read_file(path: str, max_chars: int = 12000) -> dict[str, Any]:
    """Read text content from a file (supports plain text, code, PDF, DOCX, PPTX)."""
    target = resolve_user_path(path)
    if not target.exists():
        return {"ok": False, "error": f"File not found: {target}"}
    if target.is_dir():
        return {"ok": False, "error": f"'{target}' is a folder, not a file. Use list_directory instead."}

    suffix = target.suffix.lower()
    try:
        if suffix == ".pdf":
            content = _read_pdf(target, max_chars)
        elif suffix == ".docx":
            content = _read_docx(target, max_chars)
        elif suffix == ".pptx":
            content = _read_pptx(target, max_chars)
        else:
            raw = target.read_bytes()
            # Reject large obvious binary files
            if b"\x00" in raw[:2048]:
                return {
                    "ok": False,
                    "error": f"'{target.name}' appears to be a binary file. You can open it with open_file instead.",
                }
            content = raw.decode("utf-8", errors="replace")[:max_chars]

        truncated = target.stat().st_size > max_chars
        return {
            "ok": True,
            "path": str(target),
            "name": target.name,
            "truncated": truncated,
            "content": content,
            "badge": f"Read {target.name}",
            "message": f"Read content of {target.name}.",
        }
    except ImportError as exc:
        return {
            "ok": False,
            "error": f"Optional reader library missing for {suffix} files: {exc}",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to read '{target}': {exc}"}


def open_file(path: str) -> dict[str, Any]:
    """Open a file or folder with its default system application."""
    target = resolve_user_path(path)
    if not target.exists():
        return {"ok": False, "error": f"File or folder not found: {target}"}

    try:
        system = platform.system()
        if system == "Windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif system == "Darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return {
            "ok": True,
            "path": str(target),
            "badge": f"Opened {target.name}",
            "message": f"Opened {target.name}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not open '{target}': {exc}"}


def create_text_file(path: str, content: str, overwrite: bool = False) -> dict[str, Any]:
    """Create or write a text/markdown/code file on the laptop."""
    target = resolve_user_path(path)
    if target.exists() and not overwrite:
        return {
            "ok": False,
            "error": f"File '{target}' already exists. Pass overwrite=True if you want to replace it.",
        }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        final_content = content
        if target.suffix.lower() in ("", ".txt", ".md", ".markdown", ".rtf", ".csv", ".log"):
            from sirva.tools.office import _normalize_document_text

            final_content = _normalize_document_text(content)
        target.write_text(final_content, encoding="utf-8")
        return {
            "ok": True,
            "path": str(target),
            "badge": f"Saved {target.name}",
            "message": f"Saved file to {target}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not write '{target}': {exc}"}

"""Laptop-wide file search, browsing, reading (text/code/PDF/DOCX/PPTX), and opening."""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


SKIP_DIRS: frozenset[str] = frozenset(
    {
        "windows",
        "$recycle.bin",
        "system volume information",
        "programdata",
        "node_modules",
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        "appdata",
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
        # Check relative to Home or Desktop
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


def search_files(
    query: str,
    root_path: str = "",
    extension: str = "",
    max_results: int = 20,
    max_depth: int = 6,
) -> dict[str, Any]:
    """Search files across user folders or a specified folder/drive on the laptop."""
    needle = query.strip().lower()
    ext_filter = extension.strip().lower()
    if ext_filter and not ext_filter.startswith("."):
        ext_filter = "." + ext_filter

    if root_path.strip():
        roots = [resolve_user_path(root_path)]
    else:
        # Prioritize the most useful personal directories first for instant results
        home = Path.home()
        candidate_roots = [
            home / "Desktop",
            home / "Documents",
            home / "Downloads",
            home / "OneDrive",
            home / "Pictures",
            home,
        ]
        roots = []
        seen: set[Path] = set()
        for r in candidate_roots:
            if r.exists() and r not in seen:
                roots.append(r)
                seen.add(r)

    matches: list[dict[str, Any]] = []
    visited_paths: set[str] = set()

    for root in roots:
        if not root.exists():
            continue
        root_depth = len(root.parts)
        for current_root, dirs, files in os.walk(root, topdown=True):
            cur_path = Path(current_root)
            depth = len(cur_path.parts) - root_depth

            # Prune skipped/system folders unless user explicitly searched inside them
            dirs[:] = [
                d
                for d in dirs
                if d.lower() not in SKIP_DIRS and not d.startswith(".")
            ]
            if depth >= max_depth:
                dirs[:] = []

            for fname in files:
                fname_lower = fname.lower()
                if ext_filter and not fname_lower.endswith(ext_filter):
                    continue
                if needle and needle not in fname_lower:
                    continue

                full_path = str(cur_path / fname)
                if full_path in visited_paths:
                    continue
                visited_paths.add(full_path)

                try:
                    stat = os.stat(full_path)
                    matches.append(
                        {
                            "name": fname,
                            "path": full_path,
                            "size": _human_size(stat.st_size),
                            "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                        }
                    )
                except OSError:
                    matches.append({"name": fname, "path": full_path})

                if len(matches) >= max_results:
                    return {
                        "ok": True,
                        "query": query,
                        "count": len(matches),
                        "results": matches,
                        "message": f"Found {len(matches)} matching files (limit reached).",
                    }

    return {
        "ok": True,
        "query": query,
        "count": len(matches),
        "results": matches,
        "message": f"Found {len(matches)} file(s) matching '{query}'.",
    }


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
        target.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "path": str(target),
            "badge": f"Saved {target.name}",
            "message": f"Saved file to {target}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not write '{target}': {exc}"}

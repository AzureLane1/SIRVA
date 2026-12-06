"""OpenJarvis-style SQLite FTS5 Local Knowledge Index & Retrieval Store for SIRVA.

Adapted from OpenJarvis ``SQLiteMemory`` & ``MemoryHandle.index()`` (Apache-2.0).
Indexes personal files/folders (.txt, .md, .pdf, .docx, .pptx, .py, .json, .csv)
into overlapping chunks inside ``~/.sirva/openjarvis_knowledge.db`` for instant,
100% offline cited retrieval during Deep Research and daily Q&A.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any

from sirva.config import APP_DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_KNOWLEDGE_DB = APP_DATA_DIR / "openjarvis_knowledge.db"
INDEXABLE_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".md", ".markdown", ".pdf", ".docx", ".pptx", ".py", ".json", ".csv", ".log", ".rst"}
)


@dataclass
class KnowledgeHit:
    """A single cited document chunk returned from local FTS5 search."""

    doc_id: str
    source: str
    content: str
    score: float
    chunk_index: int = 0


class LocalKnowledgeStore:
    """Zero-dependency SQLite + FTS5 local document store & chunked RAG index."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_KNOWLEDGE_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fts5_enabled = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS knowledge_docs (
                    id          TEXT PRIMARY KEY,
                    source      TEXT NOT NULL DEFAULT '',
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    content     TEXT NOT NULL DEFAULT '',
                    metadata    TEXT NOT NULL DEFAULT '{}',
                    updated_at  REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_kdocs_source ON knowledge_docs(source);
                """
            )
            try:
                conn.executescript(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                        doc_id UNINDEXED,
                        source,
                        content,
                        tokenize='unicode61'
                    );
                    """
                )
                self._fts5_enabled = True
            except sqlite3.OperationalError:
                self._fts5_enabled = False

    @staticmethod
    def chunk_text(text: str, *, chunk_words: int = 240, overlap_words: int = 40) -> list[str]:
        words = (text or "").split()
        if not words:
            return []
        if len(words) <= chunk_words:
            return [" ".join(words)]
        step = max(20, chunk_words - overlap_words)
        chunks: list[str] = []
        for start in range(0, len(words), step):
            seg = words[start : start + chunk_words]
            if seg:
                chunks.append(" ".join(seg))
            if start + chunk_words >= len(words):
                break
        return chunks

    @staticmethod
    def _extract_file_text(path: Path) -> str:
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                return "\n".join((p.extract_text() or "") for p in reader.pages[:80]).strip()
            if ext == ".docx":
                import docx

                doc = docx.Document(str(path))
                return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
            if ext == ".pptx":
                from pptx import Presentation

                prs = Presentation(str(path))
                lines: list[str] = []
                for slide in prs.slides:
                    for shape in slide.shapes:
                        if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                            t = shape.text_frame.text.strip()
                            if t:
                                lines.append(t)
                return "\n".join(lines).strip()
            raw = path.read_text(encoding="utf-8", errors="ignore")
            return raw[:250_000].strip()
        except Exception as exc:
            logger.debug("Skipping unreadable file %s: %s", path, exc)
            return ""

    def store_text(
        self,
        content: str,
        *,
        source: str,
        metadata: dict[str, Any] | None = None,
        chunk_words: int = 240,
        overlap_words: int = 40,
    ) -> int:
        """Chunk and store a document or synthesized research note into SQLite FTS5."""
        chunks = self.chunk_text(content, chunk_words=chunk_words, overlap_words=overlap_words)
        if not chunks:
            return 0
        now = time.time()
        meta_base = dict(metadata or {})
        with self._lock, self._connect() as conn:
            # Replace prior chunks for the same source cleanly (idempotent re-indexing!)
            old_ids = [
                row["id"]
                for row in conn.execute("SELECT id FROM knowledge_docs WHERE source = ?", (source,)).fetchall()
            ]
            if old_ids:
                conn.execute("DELETE FROM knowledge_docs WHERE source = ?", (source,))
                if self._fts5_enabled:
                    for oid in old_ids:
                        conn.execute("DELETE FROM knowledge_fts WHERE doc_id = ?", (oid,))

            for idx, chunk in enumerate(chunks):
                doc_id = hashlib.sha1(f"{source}|{idx}".encode("utf-8")).hexdigest()[:20]
                meta = {**meta_base, "chunk_index": idx}
                conn.execute(
                    """
                    INSERT OR REPLACE INTO knowledge_docs (id, source, chunk_index, content, metadata, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, source, idx, chunk, json.dumps(meta, ensure_ascii=False), now),
                )
                if self._fts5_enabled:
                    conn.execute(
                        "INSERT INTO knowledge_fts (doc_id, source, content) VALUES (?, ?, ?)",
                        (doc_id, source, chunk),
                    )
        return len(chunks)

    def index_path(self, target_path: str | Path, *, max_files: int = 200) -> dict[str, Any]:
        """Index a single file or recursively index all supported documents inside a folder."""
        p = Path(target_path).expanduser()
        if not p.exists():
            return {"ok": False, "error": f"Path not found: {p}"}

        files: list[Path] = []
        if p.is_file():
            files = [p]
        else:
            for item in p.rglob("*"):
                if len(files) >= max_files:
                    break
                if item.is_file() and item.suffix.lower() in INDEXABLE_EXTENSIONS:
                    if not any(part.startswith(".") or part in ("node_modules", "__pycache__", ".git", "venv", ".venv") for part in item.parts):
                        files.append(item)

        indexed_files = 0
        total_chunks = 0
        for f in files:
            text = self._extract_file_text(f)
            if text:
                n = self.store_text(text, source=str(f), metadata={"filename": f.name, "ext": f.suffix.lower()})
                if n > 0:
                    indexed_files += 1
                    total_chunks += n

        return {
            "ok": True,
            "path": str(p),
            "files_indexed": indexed_files,
            "chunks_indexed": total_chunks,
            "message": f"Indexed {indexed_files} file(s) ({total_chunks} searchable chunks) from {p.name} into SIRVA's local OpenJarvis knowledge base.",
        }

    def search(self, query: str, *, top_k: int = 5) -> list[KnowledgeHit]:
        """Search indexed documents via FTS5 BM25 ranking (with clean token fallback)."""
        tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", (query or "").lower()) if len(t) >= 2]
        if not tokens:
            return []

        hits: list[KnowledgeHit] = []
        with self._lock, self._connect() as conn:
            if self._fts5_enabled:
                fts_query = " OR ".join(f'"{t}"' for t in tokens[:10])
                try:
                    rows = conn.execute(
                        """
                        SELECT d.id, d.source, d.chunk_index, d.content, bm25(knowledge_fts) AS rank
                        FROM knowledge_fts
                        JOIN knowledge_docs d ON d.id = knowledge_fts.doc_id
                        WHERE knowledge_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (fts_query, max(1, int(top_k))),
                    ).fetchall()
                    for r in rows:
                        # bm25() returns negative scores where more negative = better match
                        score = round(1.0 / (1.0 + max(0.0, float(r["rank"]) + 5.0)), 4)
                        hits.append(
                            KnowledgeHit(
                                doc_id=str(r["id"]),
                                source=str(r["source"]),
                                content=str(r["content"]),
                                score=score,
                                chunk_index=int(r["chunk_index"]),
                            )
                        )
                    if hits:
                        return hits
                except sqlite3.OperationalError:
                    pass

            # Portable LIKE/token overlap fallback
            rows = conn.execute(
                "SELECT id, source, chunk_index, content FROM knowledge_docs ORDER BY updated_at DESC LIMIT 400"
            ).fetchall()
            scored: list[tuple[float, KnowledgeHit]] = []
            tok_set = set(tokens)
            for r in rows:
                low = f"{r['source']} {r['content']}".lower()
                matches = sum(1 for t in tok_set if t in low)
                if matches > 0:
                    sc = round(matches / float(len(tok_set)), 4)
                    scored.append(
                        (
                            sc,
                            KnowledgeHit(
                                doc_id=str(r["id"]),
                                source=str(r["source"]),
                                content=str(r["content"]),
                                score=sc,
                                chunk_index=int(r["chunk_index"]),
                            ),
                        )
                    )
            scored.sort(key=lambda x: x[0], reverse=True)
            return [h for _, h in scored[:top_k]]

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            chunks = int(conn.execute("SELECT COUNT(*) FROM knowledge_docs").fetchone()[0])
            sources = int(conn.execute("SELECT COUNT(DISTINCT source) FROM knowledge_docs").fetchone()[0])
            return {
                "chunks": chunks,
                "documents": sources,
                "fts5_enabled": self._fts5_enabled,
                "db_path": str(self.db_path),
            }

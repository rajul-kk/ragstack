from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from shared.ingestion import Chunk, PDFIngestor

_ITEM_RE  = re.compile(r"^Item\s+(\d+[A-Za-z]?)\.", re.IGNORECASE)
_NOTE_RE  = re.compile(r"^Note\s+(\d+)\s*[\-—\.]", re.IGNORECASE)
_STMT_RE  = re.compile(r"^CONSOLIDATED\s+STATEMENTS?\s+OF\b", re.IGNORECASE)
_WS_RE    = re.compile(r"\s+")


class _HTMLTextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "head"}

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIP_TAGS:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS:
            self._skip = False
        if tag in {"p", "div", "tr", "br", "li"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [_WS_RE.sub(" ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


class FinancialParser(PDFIngestor):
    """PDFIngestor with SEC 10-K section ID normalisation. Handles PDF and HTML."""

    def ingest(self, path: str, metadata: dict | None = None) -> list[Chunk]:
        if Path(path).suffix.lower() == ".html":
            return self._ingest_html(path, metadata or {})
        return super().ingest(path, metadata)

    def _ingest_html(self, path: str, metadata: dict) -> list[Chunk]:
        extractor = _HTMLTextExtractor()
        extractor.feed(Path(path).read_text(encoding="utf-8", errors="ignore"))
        text = extractor.get_text()

        chunks: list[Chunk] = []
        current_section = "UNKNOWN"
        page = 1

        for chunk_text in self._sliding_chunks(text):
            for line in chunk_text.splitlines():
                detected = self._detect_section(line.strip())
                if detected:
                    current_section = detected
            chunks.append(Chunk(
                text=chunk_text,
                page=page,
                section_id=current_section,
                source_doc=path,
                metadata=metadata,
            ))
            page += 1

        return chunks

    def _detect_section(self, line: str) -> str | None:
        if _STMT_RE.match(line):
            return "INCOME_STMT"
        m = _ITEM_RE.match(line)
        if m:
            return f"ITEM_{m.group(1).upper()}"
        m = _NOTE_RE.match(line)
        if m:
            return f"NOTE_{m.group(1)}"
        return None

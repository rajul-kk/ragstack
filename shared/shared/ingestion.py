from __future__ import annotations

import re
from dataclasses import dataclass, field

import pdfplumber


@dataclass
class Chunk:
    text: str
    page: int
    section_id: str
    source_doc: str
    metadata: dict = field(default_factory=dict)


_HEADING_RE = re.compile(
    r"^(Item\s+\d+\.?|Note\s+\d+[\s\-—]|CONSOLIDATED\s+STATEMENTS?\s+OF"
    r"|ARTICLE|Section|Part)\b",
    re.IGNORECASE,
)


def _slugify(text: str) -> str:
    return re.sub(r"\W+", "_", text.strip().upper()).strip("_")


class PDFIngestor:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def ingest(self, pdf_path: str, metadata: dict | None = None) -> list[Chunk]:
        metadata = metadata or {}
        chunks: list[Chunk] = []
        current_section = "UNKNOWN"

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""

                # Update section from headings found on this page
                for line in text.splitlines():
                    detected = self._detect_section(line.strip())
                    if detected:
                        current_section = detected

                # Serialise tables to markdown and append
                table_text = self._extract_tables(page)
                full_text = text + ("\n" + table_text if table_text else "")

                for chunk_text in self._sliding_chunks(full_text):
                    chunks.append(
                        Chunk(
                            text=chunk_text,
                            page=page_num,
                            section_id=current_section,
                            source_doc=str(pdf_path),
                            metadata={**metadata, "is_table": bool(table_text)},
                        )
                    )

        return chunks

    # ------------------------------------------------------------------
    # Overridable by subclasses
    # ------------------------------------------------------------------

    def _detect_section(self, line: str) -> str | None:
        if _HEADING_RE.match(line):
            return self._normalise(line)
        return None

    def _normalise(self, heading: str) -> str:
        return _slugify(heading)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sliding_chunks(self, text: str) -> list[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def _extract_tables(self, page) -> str:
        tables = page.extract_tables() or []
        rows = []
        for table in tables:
            for row in table:
                if row:
                    rows.append(" | ".join(str(c) if c else "" for c in row))
        return "\n".join(rows)

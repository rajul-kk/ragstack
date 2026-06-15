from __future__ import annotations

import re

from shared.ingestion import PDFIngestor

# Pattern priority order (first match wins)
_OSHA_RE    = re.compile(r"^(\d{4}\.\d+[a-z]?(?:\(\w+\))+)")
_NUMBERED_RE = re.compile(r"^((?:\d+\.)+\d*)\s")
_ARTICLE_RE  = re.compile(r"^(Article|Section|Part)\s+([A-Z0-9]+)", re.IGNORECASE)


def _slugify(text: str) -> str:
    return re.sub(r"\W+", "_", text.strip().upper()).strip("_")


class RegulatoryParser(PDFIngestor):
    """PDFIngestor with OSHA/IBC/NFPA section ID detection."""

    def __init__(self, doc_type: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.doc_type = doc_type

    def _detect_section(self, line: str) -> str | None:
        m = _OSHA_RE.match(line)
        if m:
            return m.group(1)

        m = _NUMBERED_RE.match(line)
        if m:
            return m.group(1).rstrip(".")

        m = _ARTICLE_RE.match(line)
        if m:
            keyword = m.group(1).upper()
            identifier = m.group(2).upper()
            return f"{keyword}_{identifier}"

        return None

    def ingest(self, pdf_path: str, metadata: dict | None = None) -> list:
        meta = {"doc_type": self.doc_type, **(metadata or {})}
        return super().ingest(pdf_path, metadata=meta)

from __future__ import annotations

import re

from shared.ingestion import PDFIngestor

_ITEM_RE  = re.compile(r"^Item\s+(\d+[A-Za-z]?)\.", re.IGNORECASE)
_NOTE_RE  = re.compile(r"^Note\s+(\d+)\s*[\-—\.]", re.IGNORECASE)
_STMT_RE  = re.compile(r"^CONSOLIDATED\s+STATEMENTS?\s+OF\b", re.IGNORECASE)


class FinancialParser(PDFIngestor):
    """PDFIngestor with SEC 10-K section ID normalisation."""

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

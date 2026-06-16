from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass

from .ingestion import Chunk


@dataclass
class VerificationResult:
    verified: list[str]
    unverified: list[str]
    all_traceable: bool


class SourceTracer:
    def __init__(self) -> None:
        self._citations: dict[str, list[Chunk]] = {}
        self._lock = threading.Lock()

    def record(self, claim: str, chunks: list[Chunk]) -> str:
        citation_id = str(uuid.uuid4())[:8]
        with self._lock:
            self._citations[citation_id] = chunks
        return citation_id

    def verify(self, answer_text: str, citation_ids: list[str]) -> VerificationResult:
        verified: list[str] = []
        unverified: list[str] = []

        with self._lock:
            for cid in citation_ids:
                if cid in self._citations:
                    verified.append(cid)
                else:
                    unverified.append(cid)

        return VerificationResult(
            verified=verified,
            unverified=unverified,
            all_traceable=len(unverified) == 0,
        )

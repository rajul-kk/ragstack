from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


class DocumentRegistry:
    def __init__(self, registry_path: str = "./data/registry.json") -> None:
        self._path = Path(registry_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._records: list[dict] = self._load()

    def register(self, doc_type: str, source_path: str, chunk_count: int) -> str:
        doc_id = str(uuid.uuid4())[:8]
        with self._lock:
            self._records.append({
                "doc_id": doc_id,
                "doc_type": doc_type,
                "source_path": source_path,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
                "chunk_count": chunk_count,
            })
            self._save()
        return doc_id

    def is_registered(self, source_path: str) -> bool:
        with self._lock:
            return any(r["source_path"] == source_path for r in self._records)

    def all_docs(self) -> list[dict]:
        with self._lock:
            return list(self._records)

    def _load(self) -> list[dict]:
        if self._path.exists():
            with open(self._path) as f:
                return json.load(f)
        return []

    def _save(self) -> None:
        with open(self._path, "w") as f:
            json.dump(self._records, f, indent=2)

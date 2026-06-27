from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Optional

import chromadb
from rank_bm25 import BM25Okapi

from .ingestion import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    rank: int


class VectorStore:
    def __init__(self, collection_name: str, persist_dir: str) -> None:
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks: list[Chunk] = []
        self._id_to_idx: dict[str, int] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._query_cache: dict[tuple, list[SearchResult]] = {}
        self._load_existing()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        new_ids = [str(uuid.uuid4()) for _ in chunks]
        self._collection.add(
            ids=new_ids,
            documents=[c.text for c in chunks],
            metadatas=[self._to_meta(c) for c in chunks],
        )
        for cid, chunk in zip(new_ids, chunks):
            self._id_to_idx[cid] = len(self._chunks)
            self._chunks.append(chunk)
        self._rebuild_bm25()
        self._query_cache.clear()

    def query(
        self,
        text: str,
        top_k: int = 10,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        if not self._chunks or self._bm25 is None:
            return []
        cache_key = (text, top_k, tuple(sorted(filters.items())) if filters else None)
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]

        n_candidates = min(top_k * 2, len(self._chunks))

        # Dense retrieval via ChromaDB
        query_args: dict = {"query_texts": [text], "n_results": n_candidates}
        if filters:
            # ChromaDB requires $and for multiple conditions
            if len(filters) == 1:
                k, v = next(iter(filters.items()))
                query_args["where"] = {k: {"$eq": v}}
            else:
                query_args["where"] = {"$and": [{k: {"$eq": v}} for k, v in filters.items()]}
        dense = self._collection.query(**query_args)

        # Sparse retrieval via BM25
        tokens = text.lower().split()
        bm25_scores = self._bm25.get_scores(tokens)
        bm25_ranked = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )

        # RRF fusion (k=60)
        candidates: dict[int, float] = {}
        for rank, cid in enumerate(dense["ids"][0]):
            idx = self._id_to_idx.get(cid)
            if idx is not None:
                candidates[idx] = candidates.get(idx, 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(bm25_ranked[:n_candidates]):
            candidates[idx] = candidates.get(idx, 0.0) + 1.0 / (60 + rank)

        top = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = [
            SearchResult(chunk=self._chunks[idx], score=score, rank=i)
            for i, (idx, score) in enumerate(top)
        ]
        self._query_cache[cache_key] = results
        return results

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load_existing(self) -> None:
        result = self._collection.get(include=["documents", "metadatas"])
        if not result["ids"]:
            return
        documents = result["documents"] or []
        metadatas = result["metadatas"] or []
        for cid, doc, meta in zip(result["ids"], documents, metadatas):
            chunk = Chunk(
                text=str(doc),
                page=int(meta.get("page", 0) or 0),  # type: ignore[arg-type]
                section_id=str(meta.get("section_id", "UNKNOWN")),
                source_doc=str(meta.get("source_doc", "")),
                metadata={
                    k: v
                    for k, v in meta.items()
                    if k not in ("page", "section_id", "source_doc")
                },
            )
            self._id_to_idx[cid] = len(self._chunks)
            self._chunks.append(chunk)
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        tokenised = [c.text.lower().split() for c in self._chunks]
        self._bm25 = BM25Okapi(tokenised)

    @staticmethod
    def _to_meta(chunk: Chunk) -> dict:
        meta: dict = {
            "page": chunk.page,
            "section_id": chunk.section_id,
            "source_doc": chunk.source_doc,
        }
        for k, v in chunk.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[k] = v
        return meta

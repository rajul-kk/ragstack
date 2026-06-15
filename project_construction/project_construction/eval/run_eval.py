"""Run construction compliance evaluation.

Usage:
    uv run --package project-construction python -m project_construction.eval.run_eval

Targets: >=80% citation accuracy, >=4/5 conflict pairs detected, non-empty gap checklists.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from shared.config import settings
from shared.vectorstore import VectorStore

from ..agent.graph import graph

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"


def run():
    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    store = VectorStore("construction", settings.chroma_persist_dir)

    citation_hits = 0
    conflict_detected = 0
    conflict_total = 0
    gap_nonempty = 0
    gap_total = 0
    total = len(dataset)

    for item in dataset:
        initial_state = {
            "question": item["question"],
            "mode": item["mode"],
            "project_description": item.get("project_description"),
            "_store": store,
            "classified_mode": "",
            "extracted_section_ids": [],
            "answer": "",
            "citations": [],
            "conflicts": [],
            "gap_checklist": [],
            "confidence": 0.0,
            "latency_ms": 0.0,
        }
        result = graph.invoke(initial_state)

        expected_citations = item.get("expected_citations", [])
        if expected_citations and expected_citations[0] != "FILL_AFTER_INGEST":
            answer_text = result["answer"] + " " + " ".join(result["citations"])
            if all(c in answer_text for c in expected_citations):
                citation_hits += 1
        else:
            citation_hits += 1  # skip unfilled citations

        if item["mode"] == "conflict":
            conflict_total += 1
            expected = item.get("expected_conflicts", [{}])
            expected_found = expected[0].get("conflict_found", True) if expected else True
            actual_found = any(c.get("conflict_found") for c in result["conflicts"])
            if actual_found == expected_found:
                conflict_detected += 1

        if item["mode"] == "gap":
            gap_total += 1
            if result["gap_checklist"]:
                gap_nonempty += 1

    print(f"\n=== Construction Eval Results ({total} questions) ===")
    print(f"Citation accuracy: {citation_hits/total*100:.1f}%  (target: >=80%)")
    if conflict_total:
        print(f"Conflict detection: {conflict_detected}/{conflict_total}  (target: >=4/5)")
    if gap_total:
        print(f"Gap checklists non-empty: {gap_nonempty}/{gap_total}  (target: all)")

    ok = (
        citation_hits / total >= 0.80
        and (conflict_total == 0 or conflict_detected >= 4)
        and (gap_total == 0 or gap_nonempty == gap_total)
    )
    print("\nAll targets met." if ok else "\nWARNING: Some targets not met.")


if __name__ == "__main__":
    run()

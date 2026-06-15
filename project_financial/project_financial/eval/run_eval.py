"""Run FinanceBench evaluation against the financial agent.

Usage:
    uv run --package project-financial python -m project_financial.eval.run_eval

Requires ANTHROPIC_API_KEY and at least one ticker ingested.
Targets: >=70% exact match, 100% citation traceability.
"""
from __future__ import annotations

import json
import os
import time

from datasets import load_dataset

from shared.eval_runner import EvalReport, EvalRunner
from shared.source_tracer import SourceTracer
from shared.vectorstore import VectorStore
from shared.config import settings

from ..agent.graph import graph


def _make_agent_fn(store: VectorStore, tracer: SourceTracer):
    def agent_fn(item: dict) -> dict:
        initial_state = {
            "ticker": item.get("ticker", ""),
            "year": int(item.get("year", 0)),
            "question": item["question"],
            "_store": store,
            "_tracer": tracer,
            "chunks": [],
            "draft_answer": "",
            "reasoning_steps": [],
            "retry_count": 0,
            "numbers_verified": [],
            "unverified_numbers": [],
            "final_answer": "",
            "citations": [],
        }
        result = graph.invoke(initial_state)
        return {
            "answer": result["final_answer"],
            "citations": result["citations"],
        }
    return agent_fn


def run():
    print("Loading FinanceBench dataset...")
    ds = load_dataset("PatronusAI/financebench", split="train")

    # Convert to EvalRunner format
    eval_data = []
    for i, row in enumerate(ds):
        eval_data.append({
            "id": f"fb_{i}",
            "question": row["question"],
            "expected_answer": str(row["answer"]),
            "expected_citations": [],  # FinanceBench doesn't have citation ground truth
            "ticker": row.get("company", ""),
            "year": row.get("year", 0),
        })

    tmp_path = "/tmp/financebench_eval.json"
    with open(tmp_path, "w") as f:
        json.dump(eval_data, f)

    store = VectorStore("financial", settings.chroma_persist_dir)
    tracer = SourceTracer()
    runner = EvalRunner(tmp_path)

    print(f"Running eval on {len(eval_data)} questions...")
    t0 = time.monotonic()
    report = runner.run(_make_agent_fn(store, tracer))
    elapsed = time.monotonic() - t0

    print(f"\n=== FinanceBench Results ===")
    print(f"Exact match:       {report.exact_match_pct:.1f}%  (target: >=70%)")
    print(f"Citation accuracy: {report.citation_accuracy_pct:.1f}%")
    print(f"Avg latency:       {report.avg_latency_ms:.0f}ms")
    print(f"Total time:        {elapsed:.0f}s")

    failed = [r for r in report.results if not r.passed]
    if failed:
        print(f"\nFailed ({len(failed)}):")
        for r in failed[:5]:
            print(f"  [{r.question_id}] expected={r.expected!r} got={r.got!r}")

    if report.exact_match_pct < 70:
        print("\nWARNING: Below 70% target.")
    else:
        print("\nTarget met.")


if __name__ == "__main__":
    run()

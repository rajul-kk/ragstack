from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class QuestionResult:
    question_id: str
    passed: bool
    expected: str
    got: str
    citation_match: bool
    latency_ms: float


@dataclass
class EvalReport:
    results: list[QuestionResult]
    exact_match_pct: float
    citation_accuracy_pct: float
    avg_latency_ms: float


_NUMBER_RE = re.compile(r"[-+]?[\d,]+\.?\d*")


def _parse_number(s: str) -> float | None:
    cleaned = re.sub(r"[$,\s]", "", s)
    m = _NUMBER_RE.search(cleaned)
    if m:
        try:
            return float(m.group())
        except ValueError:
            pass
    return None


def _numbers_match(expected: str, got: str) -> bool:
    exp_num = _parse_number(expected)
    got_num = _parse_number(got)
    if exp_num is not None and got_num is not None:
        return abs(exp_num - got_num) < 1e-6
    return expected.strip() == got.strip()


class EvalRunner:
    def __init__(self, dataset_path: str) -> None:
        with open(dataset_path) as f:
            self.dataset: list[dict] = json.load(f)

    def run(self, agent_fn: Callable[[dict], dict]) -> EvalReport:
        results: list[QuestionResult] = []

        for item in self.dataset:
            t0 = time.monotonic()
            response = agent_fn(item)
            latency_ms = (time.monotonic() - t0) * 1000

            answer = response.get("answer", "")
            expected = item["expected_answer"]
            expected_citations: list[str] = item.get("expected_citations", [])

            passed = _numbers_match(expected, answer)
            citation_match = all(c in answer for c in expected_citations)

            results.append(
                QuestionResult(
                    question_id=item["id"],
                    passed=passed,
                    expected=expected,
                    got=answer,
                    citation_match=citation_match,
                    latency_ms=latency_ms,
                )
            )

        n = len(results)
        return EvalReport(
            results=results,
            exact_match_pct=sum(r.passed for r in results) / n * 100 if n else 0.0,
            citation_accuracy_pct=sum(r.citation_match for r in results) / n * 100 if n else 0.0,
            avg_latency_ms=sum(r.latency_ms for r in results) / n if n else 0.0,
        )

import pytest


def test_financial_parser_section_ids():
    from project_financial.ingestion.financial_parser import FinancialParser

    parser = FinancialParser()

    cases = [
        ("Item 7. Management Discussion",      "ITEM_7"),
        ("Item 7A. Quantitative Disclosures",  "ITEM_7A"),
        ("Item 1. Business",                   "ITEM_1"),
        ("Item 8. Financial Statements",       "ITEM_8"),
        ("Note 3 — Revenue Recognition",       "NOTE_3"),
        ("Note 12. Income Taxes",              "NOTE_12"),
        ("CONSOLIDATED STATEMENTS OF OPERATIONS", "INCOME_STMT"),
        ("CONSOLIDATED STATEMENTS OF CASH FLOWS", "INCOME_STMT"),
        ("Some random heading",                None),
    ]

    for heading, expected_id in cases:
        result = parser._detect_section(heading)
        assert result == expected_id, f"Heading {heading!r}: expected {expected_id!r}, got {result!r}"


def test_calculator_tool_basic():
    from project_financial.agent.tools import run_calculator

    assert run_calculator("1234 + 5678") == 6912.0
    assert run_calculator("100 * 1.08") == 108.0
    assert run_calculator("(45678 - 12456) / 12456") == round((45678 - 12456) / 12456, 4)


def test_calculator_tool_rejects_non_numeric():
    from project_financial.agent.tools import run_calculator
    import pytest

    with pytest.raises(ValueError, match="unsafe"):
        run_calculator("__import__('os').system('ls')")

    with pytest.raises(ValueError, match="unsafe"):
        run_calculator("open('/etc/passwd').read()")

    with pytest.raises(ValueError, match="unsafe"):
        run_calculator("1 + 1; print('hi')")


def test_verify_node_detects_unverified_numbers():
    """Verify node should flag numbers not found in source chunks."""
    from project_financial.agent.nodes import _extract_numbers_from_text, _check_number_in_chunks
    from shared.ingestion import Chunk

    chunks = [
        Chunk(text="Revenue was $12,456 million in fiscal 2023.",
              page=42, section_id="ITEM_7", source_doc="aapl_10k.pdf"),
    ]

    # Number present in chunks → should be found
    assert _check_number_in_chunks("12456", chunks) is True
    assert _check_number_in_chunks("12,456", chunks) is True

    # Number not in chunks → should not be found
    assert _check_number_in_chunks("99999", chunks) is False


def test_extract_numbers_from_text():
    from project_financial.agent.nodes import _extract_numbers_from_text

    text = "Revenue was $12,456 million and net income was $3,200.5 million."
    numbers = _extract_numbers_from_text(text)
    assert "12456" in numbers or "12,456" in numbers
    assert "3200.5" in numbers or "3,200.5" in numbers


def test_health_endpoint():
    from fastapi.testclient import TestClient
    from project_financial.api.main import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_extract_numbers_skips_years_and_short():
    from project_financial.agent.nodes import _extract_numbers_from_text

    text = "In fiscal 2023, revenue was $12,456 million (up 8% from 2022). See Note 3 on page 42."
    numbers = _extract_numbers_from_text(text)

    # Years should be excluded
    assert "2023" not in numbers
    assert "2022" not in numbers
    # Short standalone numbers (page refs, footnote indices) excluded
    assert "42" not in numbers
    assert "8" not in numbers
    # Real financial figures included
    assert "12456" in numbers or "12,456" in numbers


def test_ticker_validation_rejects_bad_input():
    from project_financial.ingestion.edgar import download_10k
    import pytest

    with pytest.raises(ValueError, match="Invalid ticker"):
        download_10k("../etc", 2023)

    with pytest.raises(ValueError, match="Invalid ticker"):
        download_10k("TOOLONG", 2023)

    with pytest.raises(ValueError, match="Invalid ticker"):
        download_10k("123", 2023)


def test_financial_query_endpoint_mocked():
    from unittest.mock import patch, MagicMock
    from fastapi.testclient import TestClient
    from project_financial.api.main import app

    mock_result = {
        "final_answer": "Revenue was $12,456M.",
        "reasoning_steps": ["Step 1"],
        "citations": ["[ITEM_7:p.42]"],
        "numbers_verified": ["abc123"],
        "unverified_numbers": [],
    }

    with patch("project_financial.api.routes.graph") as mock_graph:
        mock_graph.invoke.return_value = mock_result
        client = TestClient(app)
        resp = client.post("/financial/query", json={
            "ticker": "AAPL",
            "year": 2023,
            "question": "What was revenue?",
        })

    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "Revenue was $12,456M."
    assert data["citations"] == ["[ITEM_7:p.42]"]
    assert "latency_ms" in data


def test_ingest_rejects_invalid_ticker():
    from fastapi.testclient import TestClient
    from project_financial.api.main import app

    client = TestClient(app)
    resp = client.post("/financial/ingest", json={"ticker": "../evil", "year": 2023})
    assert resp.status_code == 422


def test_eval_runner_against_financial_dataset(tmp_path):
    """EvalRunner scores a mock agent against the AAPL 2023 eval dataset."""
    import json
    from pathlib import Path
    from shared.eval_runner import EvalRunner

    dataset_path = Path(__file__).parent.parent.parent / "data" / "eval" / "financial_aapl_2023.json"
    assert dataset_path.exists(), f"Eval dataset missing: {dataset_path}"

    runner = EvalRunner(str(dataset_path))

    # Agent that echoes expected answers — should score 100%
    def perfect_agent(item):
        return {"answer": item["expected_answer"]}

    report = runner.run(perfect_agent)
    assert report.exact_match_pct == 100.0

    # Agent that always returns wrong answer
    report2 = runner.run(lambda _: {"answer": "wrong"})
    assert report2.exact_match_pct == 0.0

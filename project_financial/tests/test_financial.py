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

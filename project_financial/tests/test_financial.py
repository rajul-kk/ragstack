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

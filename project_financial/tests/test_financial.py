import os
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

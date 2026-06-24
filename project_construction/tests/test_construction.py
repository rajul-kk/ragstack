import os
import pytest


def test_regulatory_parser_osha_pattern():
    from project_construction.ingestion.regulatory_parser import RegulatoryParser

    parser = RegulatoryParser(doc_type="OSHA")

    cases = [
        ("1926.502(b)(1) Guardrail systems.",   "1926.502(b)(1)"),
        ("1910.147(c)(4)(i) Control procedures", "1910.147(c)(4)(i)"),
        ("3.4.2 Load bearing capacity",          "3.4.2"),
        ("Article IV Fire Safety",               "ARTICLE_IV"),
        ("Section 1612 Flood Loads",             "SECTION_1612"),
        ("Random paragraph text here",           None),
    ]

    for line, expected in cases:
        result = parser._detect_section(line)
        assert result == expected, f"Line {line!r}: expected {expected!r}, got {result!r}"


def test_regulatory_parser_ingest_adds_doc_type(tmp_path):
    from fpdf import FPDF
    from project_construction.ingestion.regulatory_parser import RegulatoryParser

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "1926.502(b)(1) Guardrail systems shall meet the following requirements.")
    pdf.ln(10)
    pdf.multi_cell(0, 8, "Top edge height of top rails, or equivalent guardrail system members, shall be 42 inches.")
    path = str(tmp_path / "osha.pdf")
    pdf.output(path)

    parser = RegulatoryParser(doc_type="OSHA")
    chunks = parser.ingest(path, metadata={"doc_type": "OSHA"})

    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.metadata.get("doc_type") == "OSHA"


def test_document_registry_prevents_duplicate_ingest(tmp_path):
    from project_construction.ingestion.document_registry import DocumentRegistry

    reg_path = str(tmp_path / "registry.json")
    registry = DocumentRegistry(reg_path)

    doc_id = registry.register("OSHA", "/path/to/osha.pdf", chunk_count=150)
    assert doc_id is not None

    # Same path → already registered
    assert registry.is_registered("/path/to/osha.pdf") is True

    # Different path → not registered
    assert registry.is_registered("/path/to/nfpa.pdf") is False

    # Registry persists across instances
    registry2 = DocumentRegistry(reg_path)
    assert registry2.is_registered("/path/to/osha.pdf") is True


@pytest.mark.skipif(
    os.getenv("SKIP_LLM_TESTS", "0") == "1",
    reason="LLM tests skipped",
)
def test_conflict_detector_returns_schema():
    from shared.ingestion import Chunk
    from project_construction.agent.tools import detect_conflict

    chunk_a = Chunk(text="Guardrail height shall be 42 inches.", page=1,
                    section_id="1926.502(b)(1)", source_doc="osha.pdf",
                    metadata={"doc_type": "OSHA"})
    chunk_b = Chunk(text="Guardrail height shall be 36 inches minimum.", page=10,
                    section_id="SECTION_1015", source_doc="ibc.pdf",
                    metadata={"doc_type": "IBC"})

    result = detect_conflict(chunk_a, chunk_b)
    assert "conflict_found" in result
    assert isinstance(result["conflict_found"], bool)
    assert "description" in result
    assert "precedence_rule" in result
    assert "confidence" in result
    assert 0.0 <= result["confidence"] <= 1.0


def test_gap_analyser_returns_list(tmp_path):
    """Smoke test — just checks structure, not LLM content."""
    from project_construction.agent.tools import GapItem
    item = GapItem(
        requirement="Guardrail shall be 42 inches",
        source="[OSHA:1926.502(b)(1)]",
        addressed=False,
        gap_description="No guardrail height specified in project",
        severity="critical",
    )
    assert item.severity in ("critical", "major", "minor")
    assert item.addressed is False


@pytest.mark.skipif(
    os.getenv("SKIP_LLM_TESTS", "0") == "1",
    reason="LLM tests skipped",
)
def test_router_classifies_qa():
    from project_construction.agent.nodes import classify_question

    mode, section_ids, project_desc = classify_question(
        "What is the minimum guardrail height per OSHA 1926.502?"
    )
    assert mode == "qa"


@pytest.mark.skipif(
    os.getenv("SKIP_LLM_TESTS", "0") == "1",
    reason="LLM tests skipped",
)
def test_router_classifies_conflict():
    from project_construction.agent.nodes import classify_question

    mode, section_ids, project_desc = classify_question(
        "Does OSHA 1926.502 conflict with IBC Section 1015 on guardrail height?"
    )
    assert mode == "conflict"


def test_construction_health():
    from fastapi.testclient import TestClient
    from project_construction.api.main import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_document_registry_thread_safe(tmp_path):
    """Concurrent register calls should not corrupt the records list."""
    import threading
    from project_construction.ingestion.document_registry import DocumentRegistry

    reg_path = str(tmp_path / "registry.json")
    registry = DocumentRegistry(reg_path)
    errors = []

    def worker(i):
        try:
            for j in range(20):
                registry.register("OSHA", f"/path/doc_{i}_{j}.pdf", chunk_count=10)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Thread errors: {errors}"
    assert len(registry.all_docs()) == 100  # 5 threads × 20 registrations


def test_construction_query_endpoint_mocked():
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from project_construction.api.main import app

    mock_result = {
        "classified_mode": "qa",
        "answer": "Guardrail height shall be 42 inches [OSHA:1926.502(b)(1)].",
        "citations": ["[OSHA:1926.502(b)(1)]"],
        "conflicts": [],
        "gap_checklist": [],
        "confidence": 0.9,
    }

    with patch("project_construction.api.routes.graph") as mock_graph:
        mock_graph.invoke.return_value = mock_result
        client = TestClient(app)
        resp = client.post("/construction/query", json={
            "question": "What is the minimum guardrail height?",
            "mode": "auto",
        })

    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "qa"
    assert "42 inches" in data["answer"]
    assert "latency_ms" in data


def test_router_node_falls_back_on_error():
    """router_node returns 'qa' fallback when LLM call fails."""
    from unittest.mock import patch
    from project_construction.agent.nodes import router_node

    state = {
        "question": "What is guardrail height?",
        "mode": "auto",
        "project_description": None,
    }

    with patch("project_construction.agent.nodes._llm") as mock_llm:
        mock_llm.complete.side_effect = RuntimeError("LLM unavailable")
        result = router_node(state)

    assert result["classified_mode"] == "qa"
    assert result["extracted_section_ids"] == []


def test_construction_query_stream_structure():
    """Streaming endpoint emits valid NDJSON with routed + done events."""
    import json
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient

    mock_graph = MagicMock()
    mock_graph.stream.return_value = [
        {"router": {"classified_mode": "qa"}},
        {"qa": {
            "classified_mode": "qa",
            "answer": "42 inches [OSHA:1926.502(b)(1)].",
            "citations": ["[OSHA:1926.502(b)(1)]"],
            "conflicts": [],
            "gap_checklist": [],
            "confidence": 0.9,
        }},
    ]

    with patch("project_construction.api.routes.graph", mock_graph), \
         patch("project_construction.api.routes._store"):
        from project_construction.api.main import app
        client = TestClient(app)
        resp = client.post(
            "/construction/query/stream",
            json={"question": "What is the minimum guardrail height?", "mode": "auto"},
        )

    assert resp.status_code == 200
    lines = [json.loads(l) for l in resp.text.strip().splitlines()]
    events = [l["event"] for l in lines]
    assert events == ["routed", "done"]
    assert lines[0]["mode"] == "qa"
    assert "42 inches" in lines[1]["answer"]


def test_construction_ingest_and_qa_end_to_end(tmp_path):
    """Full pipeline: ingest synthetic OSHA PDF → query → grounded answer."""
    from fpdf import FPDF
    from fastapi.testclient import TestClient
    from unittest.mock import patch, MagicMock
    from pydantic import BaseModel

    # Build a minimal OSHA-like PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 8, "1926.502(b)(1) Guardrail systems.")
    pdf.ln(4)
    pdf.multi_cell(0, 7, "Top edge height of top rails shall be 42 inches above the walking/working level.")
    pdf.ln(4)
    pdf.cell(0, 8, "1926.502(b)(2) Midrail systems.")
    pdf.ln(4)
    pdf.multi_cell(0, 7, "Midrails shall be installed at a height midway between the top edge of the guardrail and the walking/working level.")
    pdf_path = str(tmp_path / "osha_test.pdf")
    pdf.output(pdf_path)

    # Mock LLM to return a grounded answer without hitting the API
    class _Answer(BaseModel):
        answer: str
        citations: list[str]

    def fake_complete(system, user, response_model):
        if "citations" in response_model.model_fields:
            return _Answer(
                answer="Guardrail top rail height shall be 42 inches [OSHA:1926.502(b)(1)].",
                citations=["[OSHA:1926.502(b)(1)]"],
            )
        return response_model(mode="qa", section_ids=[], project_description=None)

    with patch("project_construction.agent.nodes._llm") as mock_llm, \
         patch("project_construction.agent.nodes._reranker") as mock_reranker:
        mock_llm.complete.side_effect = fake_complete
        mock_reranker.rerank.side_effect = lambda q, r, top_k: r[:top_k]

        from project_construction.api.main import app
        client = TestClient(app)

        # Ingest
        ingest_resp = client.post("/construction/ingest", json={
            "pdf_path": pdf_path,
            "doc_type": "OSHA",
        })
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["chunk_count"] > 0

        # Duplicate ingest blocked
        dup_resp = client.post("/construction/ingest", json={
            "pdf_path": pdf_path,
            "doc_type": "OSHA",
        })
        assert dup_resp.status_code == 409

        # Query
        query_resp = client.post("/construction/query", json={
            "question": "What is the minimum guardrail height?",
            "mode": "qa",
        })
        assert query_resp.status_code == 200
        data = query_resp.json()
        assert "42 inches" in data["answer"]
        assert data["citations"] == ["[OSHA:1926.502(b)(1)]"]

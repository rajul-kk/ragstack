import os
import anthropic
import pytest


# ---------------------------------------------------------------------------
# Task 2 — config
# ---------------------------------------------------------------------------

def test_config_defaults(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("CHROMA_PERSIST_DIR", raising=False)
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)

    # Re-import to pick up monkeypatched env
    import importlib
    import shared.config as cfg_mod
    importlib.reload(cfg_mod)

    assert cfg_mod.settings.chroma_persist_dir == "./data/chroma"
    assert cfg_mod.settings.chunk_size == 800
    assert cfg_mod.settings.chunk_overlap == 150
    assert cfg_mod.settings.anthropic_api_key == "test-key"


# ---------------------------------------------------------------------------
# Task 3 — ingestion
# ---------------------------------------------------------------------------

def test_chunk_section_id_preservation(sample_pdf):
    from shared.ingestion import PDFIngestor

    ingestor = PDFIngestor(chunk_size=200, chunk_overlap=20)
    chunks = ingestor.ingest(sample_pdf, metadata={"ticker": "TEST"})

    assert len(chunks) > 0, "Expected at least one chunk"
    section_ids = {c.section_id for c in chunks}
    assert "UNKNOWN" not in section_ids, f"Headings not detected. Got sections: {section_ids}"
    for chunk in chunks:
        assert chunk.section_id is not None
        assert chunk.section_id != ""
        assert chunk.source_doc == sample_pdf
        assert chunk.page >= 1


# ---------------------------------------------------------------------------
# Task 4 — vectorstore
# ---------------------------------------------------------------------------

def test_hybrid_retrieval_ranking(tmp_path):
    from shared.ingestion import Chunk
    from shared.vectorstore import VectorStore

    store = VectorStore("test_hybrid", str(tmp_path / "chroma"))
    chunks = [
        Chunk(text="electrical clearance distances overhead power lines", page=1,
              section_id="SEC_ELEC", source_doc="doc.pdf"),
        Chunk(text="scaffolding load capacity weight limits per bay",    page=2,
              section_id="SEC_SCAF", source_doc="doc.pdf"),
        Chunk(text="PPE personal protective equipment hard hat gloves",  page=3,
              section_id="SEC_PPE",  source_doc="doc.pdf"),
        Chunk(text="guardrail height minimum 42 inches fall protection", page=4,
              section_id="SEC_FALL", source_doc="doc.pdf"),
        Chunk(text="fire extinguisher placement access egress route",    page=5,
              section_id="SEC_FIRE", source_doc="doc.pdf"),
    ]
    store.add_chunks(chunks)

    results = store.query("guardrail height fall protection", top_k=5)

    assert len(results) > 0
    # Chunk with exact BM25 match on query terms must rank first
    assert "guardrail" in results[0].chunk.text.lower()


# ---------------------------------------------------------------------------
# Task 5 — llm_client (LLM call guarded by SKIP_LLM_TESTS)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.getenv("SKIP_LLM_TESTS", "0") == "1",
    reason="LLM tests skipped via SKIP_LLM_TESTS=1",
)
def test_llm_client_structured_output():
    from pydantic import BaseModel
    from shared.llm_client import LLMClient

    class Greeting(BaseModel):
        message: str

    client = LLMClient()
    result = client.complete(
        system="You are a helpful assistant. Reply only in the JSON format requested.",
        user="Say hello in one word.",
        response_model=Greeting,
    )
    assert isinstance(result, Greeting)
    assert len(result.message) > 0


# ---------------------------------------------------------------------------
# Task 6 — source_tracer
# ---------------------------------------------------------------------------

def test_source_tracer_flags_untraceable():
    from shared.ingestion import Chunk
    from shared.source_tracer import SourceTracer

    tracer = SourceTracer()
    chunk = Chunk(
        text="Revenue was $1,234M",
        page=42,
        section_id="ITEM_7",
        source_doc="apple_10k.pdf",
    )

    cid = tracer.record("Revenue was $1,234M", [chunk])

    # Known citation → traceable
    result = tracer.verify("Revenue was $1,234M", [cid])
    assert result.all_traceable is True
    assert cid in result.verified

    # Unknown citation_id → not traceable
    result2 = tracer.verify("Net income was $567M", ["ghost_id"])
    assert result2.all_traceable is False
    assert "ghost_id" in result2.unverified


# ---------------------------------------------------------------------------
# Task 7 — eval_runner
# ---------------------------------------------------------------------------

def test_eval_runner_exact_match(tmp_path):
    import json
    from shared.eval_runner import EvalRunner

    dataset = [
        {"id": "q1", "question": "What was revenue?",
         "expected_answer": "1234.0", "expected_citations": []},
        {"id": "q2", "question": "What was total assets?",
         "expected_answer": "45678.0", "expected_citations": []},
    ]
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(dataset))

    runner = EvalRunner(str(path))

    # Agent echoes expected answer → 100% pass
    report = runner.run(lambda item: {"answer": item["expected_answer"]})
    assert report.exact_match_pct == 100.0

    # Agent always wrong → 0% pass
    report2 = runner.run(lambda _: {"answer": "9999.0"})
    assert report2.exact_match_pct == 0.0


def test_eval_runner_calculator_epsilon(tmp_path):
    import json
    from shared.eval_runner import EvalRunner

    dataset = [
        {"id": "q1", "question": "Calculate total?",
         "expected_answer": "1234.0", "expected_citations": []},
    ]
    path = tmp_path / "eval_calc.json"
    path.write_text(json.dumps(dataset))

    runner = EvalRunner(str(path))

    # Float machine-epsilon difference passes (calculator output)
    report = runner.run(lambda _: {"answer": "1234.0000001"})
    assert report.exact_match_pct == 100.0

    # 0.01 off → fails (real error, not float noise)
    report2 = runner.run(lambda _: {"answer": "1234.01"})
    assert report2.exact_match_pct == 0.0


# ---------------------------------------------------------------------------
# Task 8 — api_base
# ---------------------------------------------------------------------------

def test_api_base_health(tmp_path):
    from fastapi.testclient import TestClient
    from shared.api_base import create_app
    import shared.config as cfg_mod
    import importlib

    # Point chroma at a writable tmp dir so heartbeat succeeds
    import os
    os.environ["CHROMA_PERSIST_DIR"] = str(tmp_path / "chroma")
    importlib.reload(cfg_mod)

    app = create_app("Test App")
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["chroma_status"] == "ok"
    assert "model" in data
    assert "chroma_dir" in data
    assert "X-Request-ID" in response.headers


def test_llm_client_retries_on_rate_limit(monkeypatch):
    """LLMClient retries up to 3 times on RateLimitError."""
    from unittest.mock import MagicMock, patch
    from pydantic import BaseModel
    from shared.llm_client import LLMClient

    class _Out(BaseModel):
        value: str

    call_count = 0

    def fake_create_with_completion(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise anthropic.RateLimitError(
                "rate limited",
                response=MagicMock(status_code=429, headers={}),
                body={},
            )
        mock_result = _Out(value="ok")
        mock_completion = MagicMock()
        mock_completion.usage.input_tokens = 10
        mock_completion.usage.output_tokens = 5
        return mock_result, mock_completion

    client = LLMClient()
    with patch.object(client._client.messages, "create_with_completion", side_effect=fake_create_with_completion):
        with patch("time.sleep"):  # don't actually sleep
            result = client.complete(system="s", user="u", response_model=_Out)

    assert result.value == "ok"
    assert call_count == 3


def test_source_tracer_thread_safe():
    """Concurrent record calls should not corrupt the citations dict."""
    import threading
    from shared.ingestion import Chunk
    from shared.source_tracer import SourceTracer

    tracer = SourceTracer()
    chunk = Chunk(text="x", page=1, section_id="S", source_doc="d.pdf")
    ids = []
    errors = []

    def worker():
        try:
            for _ in range(50):
                cid = tracer.record("claim", [chunk])
                ids.append(cid)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Thread errors: {errors}"
    assert len(ids) == 500
    assert len(set(ids)) == 500  # all unique

import os
import pytest


# ---------------------------------------------------------------------------
# Task 2 — config
# ---------------------------------------------------------------------------

def test_config_defaults(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("CHROMA_PERSIST_DIR", raising=False)
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)

    import importlib
    import shared.config as cfg_mod
    importlib.reload(cfg_mod)

    assert cfg_mod.settings.chroma_persist_dir == "./data/chroma"
    assert cfg_mod.settings.chunk_size == 800
    assert cfg_mod.settings.chunk_overlap == 150
    assert cfg_mod.settings.gemini_api_key == "test-key"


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
    assert "chroma_dir" not in data
    assert "X-Request-ID" in response.headers


def test_llm_client_retries_on_rate_limit():
    """LLMClient retries up to 3 times on quota/rate errors."""
    from unittest.mock import MagicMock, patch
    from pydantic import BaseModel
    from shared.llm_client import LLMClient

    class _Out(BaseModel):
        value: str

    call_count = 0

    def fake_generate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise Exception("resource exhausted: quota exceeded")
        mock_resp = MagicMock()
        mock_resp.text = '{"value": "ok"}'
        return mock_resp

    with patch("shared.llm_client.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = fake_generate
        mock_client_cls.return_value = mock_client
        with patch("time.sleep"):
            client = LLMClient()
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


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------

def test_reranker_orders_by_relevance(tmp_path):
    """Reranker puts the most relevant chunk first without sentence-transformers."""
    from unittest.mock import MagicMock, patch
    from shared.ingestion import Chunk
    from shared.reranker import Reranker
    from shared.vectorstore import SearchResult

    results = [
        SearchResult(chunk=Chunk(text="scaffolding weight limits", page=1, section_id="S1", source_doc="d.pdf"), score=0.5, rank=0),
        SearchResult(chunk=Chunk(text="guardrail height 42 inches fall protection", page=2, section_id="S2", source_doc="d.pdf"), score=0.4, rank=1),
        SearchResult(chunk=Chunk(text="fire extinguisher placement", page=3, section_id="S3", source_doc="d.pdf"), score=0.3, rank=2),
    ]

    reranker = Reranker()
    mock_model = MagicMock()
    # Assign high score to guardrail chunk (index 1), low to others
    mock_model.predict.return_value = [0.1, 0.9, 0.2]
    reranker._model = mock_model
    reranker._available = True

    reranked = reranker.rerank("guardrail fall protection height", results, top_k=2)

    assert len(reranked) == 2
    assert "guardrail" in reranked[0].chunk.text


def test_reranker_falls_back_without_sentence_transformers():
    """Reranker returns original top-k order when library unavailable."""
    from shared.ingestion import Chunk
    from shared.reranker import Reranker
    from shared.vectorstore import SearchResult

    results = [
        SearchResult(chunk=Chunk(text=f"chunk {i}", page=i, section_id=f"S{i}", source_doc="d.pdf"), score=float(i), rank=i)
        for i in range(5)
    ]

    reranker = Reranker()
    reranker._available = False  # simulate missing library

    reranked = reranker.rerank("query", results, top_k=3)
    assert len(reranked) == 3
    assert reranked[0].chunk.text == "chunk 0"


# ---------------------------------------------------------------------------
# Prometheus metrics endpoint
# ---------------------------------------------------------------------------

def test_auth_middleware_rejects_missing_key(tmp_path):
    """When API_KEY is set, requests without X-API-Key header get 401."""
    from unittest.mock import patch, MagicMock
    from fastapi import APIRouter
    from fastapi.testclient import TestClient
    import shared.api_base as api_base_mod

    mock_settings = MagicMock()
    mock_settings.api_key = "secret"
    mock_settings.rate_limit_rpm = 0
    mock_settings.trusted_proxy = ""
    mock_settings.chroma_persist_dir = str(tmp_path / "chroma")

    with patch.object(api_base_mod, "settings", mock_settings):
        app = api_base_mod.create_app("Test App")
        r = APIRouter()

        @r.get("/protected")
        def _protected():
            return {"ok": True}

        app.include_router(r)
        client = TestClient(app, raise_server_exceptions=False)

        # No key → 401
        resp = client.get("/protected")
        assert resp.status_code == 401

        # Wrong key → 401
        resp = client.get("/protected", headers={"X-API-Key": "wrong"})
        assert resp.status_code == 401

        # Correct key → 200
        resp = client.get("/protected", headers={"X-API-Key": "secret"})
        assert resp.status_code == 200

        # /health always passes even without key
        resp = client.get("/health")
        assert resp.status_code == 200


def test_auth_middleware_skipped_when_no_key(tmp_path):
    """When API_KEY is empty, all requests pass without auth."""
    from unittest.mock import patch, MagicMock
    from fastapi import APIRouter
    from fastapi.testclient import TestClient
    import shared.api_base as api_base_mod

    mock_settings = MagicMock()
    mock_settings.api_key = ""
    mock_settings.rate_limit_rpm = 0
    mock_settings.trusted_proxy = ""
    mock_settings.chroma_persist_dir = str(tmp_path / "chroma")

    with patch.object(api_base_mod, "settings", mock_settings):
        app = api_base_mod.create_app("Test App")
        r = APIRouter()

        @r.get("/open")
        def _open():
            return {"ok": True}

        app.include_router(r)
        client = TestClient(app)
        resp = client.get("/open")
        assert resp.status_code == 200


def test_metrics_endpoint_exposed(tmp_path):
    import os, importlib
    os.environ["CHROMA_PERSIST_DIR"] = str(tmp_path / "chroma")
    import shared.config as cfg_mod
    importlib.reload(cfg_mod)

    from fastapi.testclient import TestClient
    from shared.api_base import create_app

    app = create_app("Test App")
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text


# ---------------------------------------------------------------------------
# Rate limiting middleware
# ---------------------------------------------------------------------------

def test_rate_limit_middleware_blocks_after_limit(tmp_path):
    """After RPM requests, the next one gets 429."""
    from unittest.mock import patch, MagicMock
    from fastapi import APIRouter
    from fastapi.testclient import TestClient
    import shared.api_base as api_base_mod

    mock_settings = MagicMock()
    mock_settings.api_key = ""
    mock_settings.rate_limit_rpm = 3
    mock_settings.chroma_persist_dir = str(tmp_path / "chroma")

    with patch.object(api_base_mod, "settings", mock_settings):
        app = api_base_mod.create_app("Test App")
        r = APIRouter()

        @r.get("/work")
        def _work():
            return {"ok": True}

        app.include_router(r)
        client = TestClient(app, raise_server_exceptions=False)

        for _ in range(3):
            resp = client.get("/work")
            assert resp.status_code == 200

        resp = client.get("/work")
        assert resp.status_code == 429
        assert "Retry-After" in resp.headers

        # /health is never rate-limited
        resp = client.get("/health")
        assert resp.status_code == 200


def test_rate_limit_disabled_when_zero(tmp_path):
    """RATE_LIMIT_RPM=0 disables rate limiting entirely."""
    from unittest.mock import patch, MagicMock
    from fastapi import APIRouter
    from fastapi.testclient import TestClient
    import shared.api_base as api_base_mod

    mock_settings = MagicMock()
    mock_settings.api_key = ""
    mock_settings.rate_limit_rpm = 0
    mock_settings.chroma_persist_dir = str(tmp_path / "chroma")

    with patch.object(api_base_mod, "settings", mock_settings):
        app = api_base_mod.create_app("Test App")
        r = APIRouter()

        @r.get("/work")
        def _work():
            return {"ok": True}

        app.include_router(r)
        client = TestClient(app)

        for _ in range(20):
            resp = client.get("/work")
            assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Streaming endpoint
# ---------------------------------------------------------------------------

def test_financial_query_stream_structure(tmp_path):
    """Streaming endpoint emits valid NDJSON with expected event types."""
    import json
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient

    mock_graph = MagicMock()
    mock_graph.stream.return_value = [
        {"retrieve": {"chunks": ["c1", "c2"]}},
        {"reason": {"retry_count": 0, "draft_answer": "draft", "reasoning_steps": []}},
        {"verify": {"numbers_verified": ["id1"], "unverified_numbers": []}},
        {"format": {"final_answer": "42B", "citations": ["[ITEM_7]"]}},
    ]

    with patch("project_financial.api.routes.graph", mock_graph), \
         patch("project_financial.api.routes._store"), \
         patch("project_financial.api.routes._tracer"):
        from project_financial.api.main import app
        client = TestClient(app)
        resp = client.post(
            "/financial/query/stream",
            json={"ticker": "AAPL", "year": 2023, "question": "Revenue?"},
        )

    assert resp.status_code == 200
    lines = [json.loads(l) for l in resp.text.strip().splitlines()]
    events = [l["event"] for l in lines]
    assert events == ["retrieved", "reasoning", "verified", "done"]
    assert lines[-1]["answer"] == "42B"

# LLM RAG Agents

Two production-grade RAG agents sharing a common infrastructure layer, built on LangGraph + Google Gemini.

- **Financial Reasoning Agent** — answers questions over SEC 10-K filings with citation verification and calculator tool use
- **Construction Compliance Agent** — QA, conflict detection, and gap analysis over regulatory documents (OSHA, NFPA, IBC)

---

## Architecture

```
shared/                     # Common infrastructure
├── ingestion.py            # PDF + HTML chunking with sliding window
├── vectorstore.py          # Hybrid BM25 + ChromaDB dense retrieval (RRF fusion)
├── reranker.py             # Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
├── llm_client.py           # Gemini/Gemma client with retry + Prometheus metrics
├── source_tracer.py        # Citation grounding and number verification
├── api_base.py             # FastAPI factory (request IDs, CORS, /health, /metrics)
└── eval_runner.py          # Offline evaluation harness

project_financial/          # Financial Reasoning Agent
├── agent/graph.py          # LangGraph: retrieve → reason → verify → format
├── agent/nodes.py          # Node functions + calculator tool (automatic function calling)
├── ingestion/edgar.py      # SEC EDGAR downloader
└── api/routes.py           # REST + NDJSON streaming endpoints

project_construction/       # Construction Compliance Agent
├── agent/graph.py          # LangGraph: router → [qa | conflict | gap]
├── agent/nodes.py          # Node functions
├── agent/tools.py          # detect_conflict, analyse_gaps
├── ingestion/regulatory_parser.py  # OSHA/NFPA/IBC section detection
└── api/routes.py           # REST endpoints
```

### Retrieval pipeline

1. Query → BM25 sparse scores + ChromaDB dense scores
2. Reciprocal Rank Fusion (k=60) over 2× candidate pool
3. Cross-encoder reranker narrows to final top-k
4. Chunks passed to LLM with strict grounding prompts

### Financial agent graph

```
retrieve → reason (+ calculator tool) → verify → [retry if unverified] → format
```

Numbers in every answer are checked against source chunks. Unverified numbers trigger a retry with a correction note (max 2 retries).

### Construction agent graph

```
router → qa       (factual Q&A with citations)
       → conflict (compare two regulatory sections)
       → gap      (checklist of unaddressed requirements)
```

---

## Setup

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/)

```bash
git clone <repo>
cd LLMs
uv sync
cp .env.example .env
# Add your key to .env:  GEMINI_API_KEY=your_key_here
```

Get a free API key at [aistudio.google.com](https://aistudio.google.com).

Available models (set `_DEFAULT_MODEL` in `shared/shared/llm_client.py`):

| Model | Speed | Notes |
|-------|-------|-------|
| `gemini-2.0-flash` | ~3s | Recommended — free tier 1500 RPD |
| `gemma-4-26b-it` | ~45s | No quota issues, lower quality |
| `gemma-4-31b-it` | ~65s | Best open model quality |

---

## Running

**Financial agent** (auto-downloads 10-K from SEC EDGAR on first ingest):

```bash
uv run uvicorn project_financial.api.main:app --port 8001 --reload
```

**Construction agent** (requires a PDF on disk):

```bash
uv run uvicorn project_construction.api.main:app --port 8002 --reload
```

---

## API

### Financial agent

```bash
# Health
GET  http://localhost:8001/health

# Ingest (downloads from EDGAR, cached after first run)
POST http://localhost:8001/financial/ingest
{"ticker": "AAPL", "year": 2023}

# Query
POST http://localhost:8001/financial/query
{"ticker": "AAPL", "year": 2023, "question": "What was total revenue?"}

# Streaming (NDJSON — one line per graph node as it completes)
POST http://localhost:8001/financial/query/stream
{"ticker": "AAPL", "year": 2023, "question": "What was gross margin?"}

# Prometheus metrics
GET  http://localhost:8001/metrics
```

**Streaming response format:**
```
{"event": "retrieved", "chunk_count": 10}
{"event": "reasoning", "attempt": 0}
{"event": "verified", "verified": 6, "unverified": 1}
{"event": "done", "answer": "...", "citations": [...]}
```

### Construction agent

```bash
# Ingest a regulatory PDF
POST http://localhost:8002/construction/ingest
{"pdf_path": "/path/to/osha.pdf", "doc_type": "OSHA"}

# Query — mode auto-detected or override with "qa"/"conflict"/"gap"
POST http://localhost:8002/construction/query
{"question": "What is the minimum guardrail height?"}
{"question": "Does OSHA 1926.502 conflict with IBC Section 1015?", "mode": "conflict"}
{"question": "Check compliance for a 3-storey steel frame building", "mode": "gap",
 "project_description": "3-storey steel frame, open plan, rooftop access"}
```

---

## Testing

```bash
# All tests (LLM tests skipped by default)
SKIP_LLM_TESTS=1 uv run python -m pytest shared/tests/ project_financial/tests/ project_construction/tests/ -v

# With a real API key (runs live LLM tests too)
uv run python -m pytest shared/tests/ project_financial/tests/ project_construction/tests/ -v
```

Expected: **27 passed, 4 skipped** (skipped = live LLM calls, require `SKIP_LLM_TESTS` unset and valid key).

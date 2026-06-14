# RAG Agents Design — Financial Reasoning + Construction Compliance

**Date:** 2026-06-15
**Status:** Approved

---

## Overview

Two RAG agent projects sharing a common infrastructure layer, built in a single monorepo (`d:/Work/LLMs/`) and split into separate repos once the shared API is stable.

**Decisions locked in:**
- Testing: real API calls, guarded by `SKIP_LLM_TESTS=1` env var
- Package management: uv workspaces, single `uv.lock`
- Table extraction: pdfplumber only (no Ghostscript/camelot dependency)
- Agent orchestration: LangGraph `StateGraph` for both agents
- Eval scoring: exact match (normalised formatting) + float epsilon `1e-6` for `calculator_tool` outputs only — no ±2% tolerance
- Construction eval dataset: skeleton questions pre-populated now, ground-truth citations filled during ingestion phase
- Repo split: after `shared/tests/test_core.py` is green and both ingestion layers work; change `shared = {path = "../shared"}` to `shared @ git+https://...`

---

## 1. Repo Structure & Package Layout

```
LLMs/
├── pyproject.toml                  # uv workspace root
│                                   # members = ["shared", "project_financial", "project_construction"]
├── uv.lock                         # single lockfile across all packages
├── .env.example                    # ANTHROPIC_API_KEY, CHROMA_PERSIST_DIR, SKIP_LLM_TESTS
├── docs/superpowers/specs/         # design documents
├── shared/
│   ├── pyproject.toml
│   ├── shared/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── ingestion.py
│   │   ├── vectorstore.py
│   │   ├── llm_client.py
│   │   ├── source_tracer.py
│   │   ├── eval_runner.py
│   │   └── api_base.py
│   └── tests/
│       └── test_core.py
├── project_financial/
│   ├── pyproject.toml              # deps: shared, sec-edgar-downloader, langgraph, datasets
│   └── project_financial/
│       ├── ingestion/
│       │   ├── edgar.py
│       │   └── financial_parser.py
│       ├── agent/
│       │   ├── nodes.py
│       │   ├── tools.py
│       │   ├── graph.py
│       │   └── prompts.py
│       ├── eval/
│       │   └── run_eval.py
│       └── api/
│           └── routes.py
└── project_construction/
    ├── pyproject.toml              # deps: shared, langgraph
    └── project_construction/
        ├── ingestion/
        │   ├── regulatory_parser.py
        │   └── document_registry.py
        ├── agent/
        │   ├── nodes.py
        │   ├── tools.py
        │   ├── graph.py
        │   └── prompts.py
        ├── eval/
        │   ├── eval_dataset.json
        │   └── run_eval.py
        └── api/
            └── routes.py
```

---

## 2. Shared Core Layer

### `config.py`
`BaseConfig(pydantic-settings)` reads from env / `.env`:
- `ANTHROPIC_API_KEY`
- `CHROMA_PERSIST_DIR` (default: `./data/chroma`)
- `CHUNK_SIZE` (default: 800)
- `CHUNK_OVERLAP` (default: 150)

Exported as a module-level singleton `settings`.

### `ingestion.py`
`PDFIngestor(chunk_size=800, chunk_overlap=150)`:
- Uses pdfplumber for text and tables (`.extract_tables()` serialised to markdown)
- Section detection: scan each page for lines matching bold/larger font OR heading regex `^(Item \d|Note \d+|ARTICLE|Section|Part)\b`; assign `section_id` to all following chunks until next heading
- `ingest(pdf_path, metadata) → list[Chunk]`
- `Chunk`: dataclass with `text, page, section_id, source_doc, metadata`
- Chunks slide with configured `chunk_overlap`

### `vectorstore.py`
`VectorStore(collection_name, persist_dir)`:
- ChromaDB collection for dense retrieval (cosine similarity)
- `rank-bm25` index rebuilt on each `add_chunks` call for sparse retrieval
- `query(text, top_k, filters)`: scores both dense + sparse, fuses with RRF (`k=60`), returns `list[SearchResult]` sorted by fused rank
- `filters` passed through to ChromaDB `where` clause

### `llm_client.py`
`LLMClient(model="claude-sonnet-4-6")`:
- Wraps `instructor.from_anthropic(Anthropic())`
- `complete(system, user, response_model: BaseModel) → BaseModel` — returns validated Pydantic model
- Exponential backoff on `RateLimitError` (max 3 retries)
- Logs tokens + latency via `structlog`

### `source_tracer.py`
`SourceTracer`:
- In-memory dict `citation_id → list[Chunk]`
- `record(claim, chunks) → citation_id`
- `verify(answer_text, citation_ids) → VerificationResult`: splits answer into sentences, checks each against recorded chunks via `section_id` + page match
- `VerificationResult`: `verified: list[str], unverified: list[str], all_traceable: bool`

### `eval_runner.py`
`EvalRunner(dataset_path)`:
- Loads JSON array of `{question, expected_answer, expected_citations}`
- `run(agent_fn) → EvalReport`
- Scoring:
  - **Numerical exact match**: normalise formatting (`$1,234.00` → `1234.0`), then exact equality; for `calculator_tool` outputs only, allow float epsilon `1e-6`
  - **Citation accuracy**: expected citation strings present in answer
  - **Avg latency**
- Returns `EvalReport` with per-question results + aggregate scores

### `api_base.py`
`create_app(title) → FastAPI`:
- CORS middleware
- `structlog` request logging
- `GET /health` → `{status, model, chroma_dir}`

### Shared dependencies
```
anthropic, instructor, chromadb, rank-bm25, pdfplumber,
pydantic-settings, fastapi, uvicorn, structlog
```

---

## 3. Financial Reasoning Agent

### Ingestion
**`edgar.py`**:
- Wraps `sec-edgar-downloader` to fetch 10-K filings by `{ticker, year}` into `./data/filings/{ticker}/`
- Skips download if cached
- Returns list of local PDF paths

**`financial_parser.py`** (extends `PDFIngestor`):
- Overrides section detection to normalise SEC headings:
  - `Item 7` / `Item 7.` → `ITEM_7`
  - `Item 1` → `ITEM_1`
  - `Item 8` → `ITEM_8`
  - `Note 3 —` / `Note 3.` → `NOTE_3`
  - `CONSOLIDATED STATEMENTS OF` → `INCOME_STMT`
- Table pages: pdfplumber `.extract_tables()` → serialised to markdown, ingested as separate chunks with `metadata.is_table=True`

### Agent Graph
LangGraph `StateGraph`, state = `FinancialState` (TypedDict):

```
retrieve → reason → verify → format
                ↑___________|
               (max 2 retries if verify fails)
```

**retrieve**: hybrid VectorStore query filtered by `{ticker, year}`; returns top-10 chunks  
**reason**: LLMClient call — must invoke `calculator_tool` for every number; drafts answer with inline citations `[ITEM_7:p.42]`; structured output via instructor  
**verify**: extracts all numbers from draft answer; re-queries VectorStore for each; SourceTracer checks traceability; if any unverified → back to reason with explicit flag list  
**format**: assembles final `FinancialAnswer` Pydantic model  

### `calculator_tool`
- Regex guard: `^[\d\s\+\-\*\/\(\)\.]+$` — raises `ValueError` on non-numeric input
- `eval()` in restricted namespace (no builtins)
- Returns `round(result, 4)`
- Never called directly by model — enforced via LangGraph tool schema

### Key prompt rules (enforced in `prompts.py`)
- Model NEVER does arithmetic — must call `calculator_tool` for every calculation
- Every number in the answer must be traceable via SourceTracer
- Citation format: `[ITEM_7:p.42]`
- If chunks don't contain the answer, say so — never use parametric memory

### Eval
- Dataset: `PatronusAI/financebench` from HuggingFace `datasets`
- **Targets**: ≥70% numerical exact match, 100% citation traceability, 0 undetected arithmetic errors

### API
`POST /financial/query {ticker, year, question}`
→ `{answer, reasoning_steps, citations, numbers_verified, unverified_numbers, latency_ms}`

`POST /financial/ingest {ticker, year}`
→ triggers EDGAR download + ingestion; returns `{chunk_count}`

---

## 4. Construction Compliance Agent

### Ingestion
**`regulatory_parser.py`** (extends `PDFIngestor`):
- Section ID detection — tried in order:
  1. OSHA: `r'\d{4}\.\d+[a-z]?\(\w+\)(\(\w+\))*'` → `"1926.502(b)(1)"`
  2. Numbered: `r'^(\d+\.)+\d*\s'` → `"3.4.2"`
  3. Article/Section/Part: `r'^(Article|Section|Part)\s+[A-Z0-9]+'` → `"ARTICLE_IV"`
  4. Fallback: slugified heading
- Every chunk tagged with `doc_type` (`OSHA|NFPA|IBC`) in metadata

**`document_registry.py`**:
- Persists `./data/registry.json`
- Schema: `{doc_id, doc_type, source_path, ingested_at, chunk_count}`
- Checked before re-ingesting; new PDFs ingestable at runtime via API

**Documents to ingest** (free/public):
- OSHA 29 CFR 1926 (Subpart M — fall protection, Subpart K — electrical, Subpart Q — concrete)
- NFPA 70 NEC public sections
- IBC 2021 chapter summaries

### Agent Graph
LangGraph `StateGraph`, state = `ConstructionState` (TypedDict):

```
router → qa_branch       → format
       → conflict_branch → format
       → gap_branch      → format
```

**router**: fast structured LLM call classifies as `qa | conflict | gap`; extracts section IDs or project description  
**qa_branch**: hybrid retrieval + LLMClient answer; cites as `[OSHA:1926.502(b)(1)]`; "Not addressed in loaded documents" if nothing found  
**conflict_branch**: calls `conflict_detector_tool`  
**gap_branch**: calls `gap_analyser_tool`  

### `conflict_detector_tool`
- Retrieves both sections by `section_id`
- Prompts LLM to identify contradictions
- Precedence rule: federal > state, specific > general, stricter > lenient
- Returns: `{conflict_found: bool, description: str, precedence_rule: str, confidence: float}`

### `gap_analyser_tool`
- Extracts all `shall/must/required` sentences from regulation chunks
- Checks each against project description via semantic similarity
- Returns: `list[GapItem(requirement, source, addressed: bool, gap_description, severity: critical|major|minor)]`

### Key prompt rules (enforced in `prompts.py`)
- Every requirement must cite `[DOC:SECTION]`
- Never answer from parametric memory — only retrieved chunks
- If not in loaded documents: `"Not addressed in loaded documents"`

### Eval dataset (`eval_dataset.json`)
20 entries, pre-populated with known regulatory questions:
- 10 QA questions: fall protection, PPE, scaffolding, electrical clearances
- 5 conflict pairs: ≥2 genuine contradictions between OSHA/IBC/NFPA
- 5 gap scenarios: project description checked against applicable regulations

Structure per entry:
```json
{
  "id": "qa_001",
  "mode": "qa",
  "question": "...",
  "project_description": null,
  "expected_citations": ["OSHA:1926.502(b)(1)"],
  "expected_conflicts": null,
  "expected_gaps": null
}
```
Ground-truth citations filled in during ingestion phase.

**Targets**: ≥80% citation accuracy, ≥4/5 conflict pairs detected, all gap scenarios return non-empty checklists

### API
`POST /construction/query {question, mode="auto"}`
→ `{mode, answer, citations, conflicts, gap_checklist, confidence, latency_ms}`

`POST /construction/ingest {pdf_path, doc_type}`
→ ingests PDF, updates registry; returns `{chunk_count, doc_id}`

---

## 5. Testing Strategy

### Shared core tests (`shared/tests/test_core.py`)
All must pass before touching either project:

| Test | What it checks |
|---|---|
| `test_chunk_section_id_preservation` | Ingest synthetic 2-page PDF; every chunk has non-null `section_id` |
| `test_hybrid_retrieval_ranking` | Add 5 chunks; exact BM25 match ranks above semantic-only match |
| `test_source_tracer_flags_untraceable` | `verify()` with unknown `citation_id` → `all_traceable=False` |
| `test_eval_runner_exact_match` | Agent returns `"1234.56"`, expected `"1234.0"` → FAIL; `"1234.0"` → PASS |
| `test_eval_runner_calculator_epsilon` | Calculator output `1234.0000001` vs expected `1234.0` → PASS (within `1e-6`) |

LLM-touching tests: `@pytest.mark.skipif(os.getenv("SKIP_LLM_TESTS"), reason="LLM tests skipped")`

### Done criteria

| Criterion | Financial | Construction |
|---|---|---|
| Accuracy | ≥70% exact match (FinanceBench) | ≥80% citation accuracy (20-Q eval) |
| Citations | 100% traceable via SourceTracer | 100% with `[DOC:SECTION]` |
| Core feature | 0 undetected arithmetic errors | ≥4/5 conflicts detected |
| Portability | Runs on 3 tickers without code changes | New PDF ingestable via API at runtime |
| API latency | `/financial/query` < 30s | `/construction/query` < 30s |

---

## 6. Build Order

1. `shared/` — scaffold uv workspace, implement all 6 modules, `test_core.py` green
2. `project_financial/` — ingestion → agent nodes → eval → API
3. `project_construction/` — ingestion → agent nodes → eval + eval dataset population → API
4. Repo split — change `shared` dep from workspace path to git URL in each project

---

## Open Questions / Deferred

- Streamlit dashboard (optional, post-MVP)
- Authentication on FastAPI endpoints (not in scope)
- NFPA 70 specific sections to ingest (defer to ingestion phase — download what's freely available)

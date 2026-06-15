import os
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

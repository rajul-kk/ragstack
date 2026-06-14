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

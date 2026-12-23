"""Shared pytest fixtures."""

import os

import pytest

# Placeholder config so unit tests run without a .env (all external calls are mocked).
os.environ.setdefault("LLM_MODEL_NAME", "test-model")
os.environ.setdefault("GENIE_SPACE_ID", "test-space")


@pytest.fixture(autouse=True)
def isolated_spaces_config(tmp_path, monkeypatch):
    """Never let tests read or write the real secure/spaces_config.json."""
    from planner.space_registry import SpaceRegistry

    monkeypatch.setattr(SpaceRegistry, "_default_config_path", lambda self: tmp_path / "spaces_config.json")

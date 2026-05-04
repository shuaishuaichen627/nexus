"""Chroma persist path: relative env values anchor to repo root (not process cwd)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core import config as cfg
from core.config import _REPO_ROOT


def test_rag_chroma_relative_dir_anchors_to_repo_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEXUS_RAG_CHROMA_PERSIST_DIR", "data/chroma_anchor_test_xyz")
    cfg.get_settings.cache_clear()
    try:
        s = cfg.get_settings()
        p = s.rag_chroma_persist_dir
        assert p is not None
        path = Path(p)
        assert path.is_absolute()
        assert path.name == "chroma_anchor_test_xyz"
        assert path.parent.name == "data"
        assert path.parent.parent == _REPO_ROOT
    finally:
        monkeypatch.delenv("NEXUS_RAG_CHROMA_PERSIST_DIR", raising=False)
        cfg.get_settings.cache_clear()


def test_rag_chroma_absolute_dir_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    abs_dir = str(tmp_path / "abs_chroma")
    monkeypatch.setenv("NEXUS_RAG_CHROMA_PERSIST_DIR", abs_dir)
    cfg.get_settings.cache_clear()
    try:
        s = cfg.get_settings()
        assert Path(s.rag_chroma_persist_dir).resolve() == Path(abs_dir).resolve()
    finally:
        monkeypatch.delenv("NEXUS_RAG_CHROMA_PERSIST_DIR", raising=False)
        cfg.get_settings.cache_clear()

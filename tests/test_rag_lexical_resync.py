"""RAGService must resync BM25 when another logical writer updated Chroma on disk."""

from __future__ import annotations

import pytest

from core.config import Settings
from services.rag_service import RAGService, reset_rag_service_for_tests


@pytest.fixture(autouse=True)
def _reset_singleton() -> None:
    reset_rag_service_for_tests()
    yield
    reset_rag_service_for_tests()


def test_hybrid_search_resyncs_when_memory_index_lags_collection(tmp_path) -> None:
    """Simulates API 上传进程 vs 飞书 Worker：第二实例磁盘已多行，内存仍旧。"""
    base = dict(
        rag_enabled=True,
        rag_embedding_provider="chroma_default",
        rag_chroma_persist_dir=str(tmp_path / "chroma_shared_resync"),
        rag_collection_name="nexus_knowledge_resync_test",
    )
    s1 = Settings.model_construct(**base)
    s2 = Settings.model_construct(**base)
    r1 = RAGService(s1)
    r2 = RAGService(s2)
    assert r1.collection_count() == r2.collection_count()
    n0 = r1.collection_count()
    r1.upsert_child_documents(
        [
            (
                "extra-pin-1",
                "拼团系统专用测试词abcdef",
                {
                    "parent_id": "p-x",
                    "parent_text": "父段拼团",
                    "document_id": "doc-resync",
                    "chunk_role": "child",
                },
            )
        ],
        reload_lexical=True,
    )
    assert r1.collection_count() == n0 + 1
    assert r2.collection_count() == n0 + 1
    assert len(r2._ids) == n0, "second instance must still hold stale snapshot before search"

    hits = r2.hybrid_search("拼团系统 abcdef", top_k=5)
    assert any("abcdef" in (h.get("text") or "") for h in hits)
    assert len(r2._ids) == n0 + 1

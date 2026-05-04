"""RAGService must load BM25 maps when Chroma persist dir already has documents."""

from __future__ import annotations

from core.config import Settings
from services.rag_service import RAGService


def test_nonempty_persistent_collection_loads_lexical_index(tmp_path) -> None:
    p = tmp_path / "chroma_lexical_boot"
    s = Settings.model_construct(
        rag_enabled=True,
        rag_embedding_provider="chroma_default",
        rag_chroma_persist_dir=str(p),
        rag_collection_name="nexus_lexical_boot_test",
    )
    r1 = RAGService(s)
    r1.upsert_child_documents(
        [
            (
                "boot-chunk-1",
                "A_Fast_Performant_Secure_Distributed_Training_Framework distributed LLM training",
                {"document_id": "docboot", "chunk_role": "child"},
            )
        ],
        reload_lexical=True,
    )
    assert len(r1._ids) >= 1

    r2 = RAGService(s)
    assert len(r2._ids) >= 1
    hits = r2.hybrid_search(
        "A_Fast_Performant_Secure_Distributed_Training_Framework LLM",
        top_k=5,
    )
    assert len(hits) >= 1

    hits_cn = r2.hybrid_search(
        "RAG数据库中有没有A_Fast_Performant_Secure_Distributed_Training_Framework_For_LLM",
        top_k=5,
    )
    assert len(hits_cn) >= 1

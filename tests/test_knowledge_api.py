"""Knowledge upload API (auth + mocked ingest)."""

from __future__ import annotations

from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from core.config import get_settings
from core.security import create_access_token
from main import create_app
from services.rag_service import reset_rag_service_for_tests


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _token() -> str:
    s = get_settings()
    return create_access_token(s, subject="kb-test-user")


def test_knowledge_stats_requires_auth(client: TestClient) -> None:
    r = client.get("/v1/knowledge/stats")
    assert r.status_code == 401


def test_knowledge_stats_ok(client: TestClient) -> None:
    r = client.get(
        "/v1/knowledge/stats",
        headers={"Authorization": f"Bearer {_token()}"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "chunks" in data
    if data.get("rag_enabled", True):
        assert "collection_name" in data
        assert "chroma_persist_dir" in data


def test_knowledge_upload_mocked(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_ingest(settings, *, filename: str, data: bytes, subject: str, **kwargs) -> dict:
        return {
            "document_id": "deadbeef",
            "chunks_upserted": 3,
            "source_filename": filename,
            "preview_parents": 1,
        }

    monkeypatch.setattr("api.knowledge.ingest_file_bytes", fake_ingest)
    files = {
        "file": ("test.pdf", BytesIO(b"%PDF-1.4 minimal"), "application/pdf"),
    }
    r = client.post(
        "/v1/knowledge/documents",
        headers={"Authorization": f"Bearer {_token()}"},
        files=files,
    )
    assert r.status_code == 200
    j = r.json()
    assert j["chunks_upserted"] == 3
    assert j["document_id"] == "deadbeef"


def test_knowledge_ui_served(client: TestClient) -> None:
    r = client.get("/v1/knowledge/ui")
    assert r.status_code == 200
    assert "知识库上传" in r.text


def test_ingest_file_bytes_chroma_path(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_rag_service_for_tests()
    import services.knowledge_service as ks
    from core.config import Settings
    from services.knowledge_service import ingest_file_bytes
    from services.rag_service import RAGService

    monkeypatch.setattr(
        "services.knowledge_service.markdown_from_upload_bytes",
        lambda **kw: "第一章总则。第一条为了规范测试。第二条适用范围说明。",
    )

    s = Settings.model_construct(
        rag_enabled=True,
        rag_embedding_provider="chroma_default",
        rag_chroma_persist_dir=str(tmp_path / "chroma_ingest"),
        rag_collection_name="nexus_knowledge_ingest_test",
        knowledge_upload_enabled=True,
        knowledge_max_upload_bytes=1_000_000,
        knowledge_allowed_extensions=".pdf",
        knowledge_chunk_child_max_chars=400,
    )
    inst = RAGService(s)
    monkeypatch.setattr(ks, "get_rag_service", lambda: inst)

    out = ingest_file_bytes(
        s,
        filename="demo.pdf",
        data=b"%PDF",
        subject="t",
    )
    assert out["chunks_upserted"] >= 1
    assert out["collection_total_chunks"] >= out["chunks_upserted"]
    assert out["chroma_persist_dir"] == str(tmp_path / "chroma_ingest")
    reset_rag_service_for_tests()


def test_knowledge_batch_ingest_ollama_embed_path(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: ingest must not raise NameError on embed_texts_batch (ollama provider)."""
    reset_rag_service_for_tests()
    import services.knowledge_service as ks
    from core.config import Settings
    from services.knowledge_service import ingest_batch_files
    from services.rag_service import RAGService

    monkeypatch.setattr(
        "services.knowledge_service.markdown_from_upload_bytes",
        lambda **kw: "第一章总则。第一条为了规范测试。第二条适用范围说明。第三章附则。",
    )

    def fake_ollama(*, base_url, model, texts, timeout):
        dim = 8
        return [[float((i + k) * 0.01) for k in range(dim)] for i in range(len(texts))]

    monkeypatch.setattr("services.rag_embeddings.embed_with_ollama", fake_ollama)

    s = Settings.model_construct(
        rag_enabled=True,
        rag_embedding_provider="ollama",
        rag_ollama_base_url="http://127.0.0.1:11434",
        rag_ollama_embed_model="test-embed",
        rag_embed_request_timeout_seconds=10.0,
        rag_chroma_persist_dir=str(tmp_path / "chroma_batch_ollama"),
        rag_collection_name="nexus_knowledge_batch_ollama",
        knowledge_upload_enabled=True,
        knowledge_max_upload_bytes=10_000_000,
        knowledge_allowed_extensions=".pdf",
        knowledge_chunk_child_max_chars=400,
    )
    inst = RAGService(s)
    monkeypatch.setattr(ks, "get_rag_service", lambda: inst)

    out = ingest_batch_files(
        s,
        items=[
            ("one.pdf", b"%PDF-1.4 one"),
            ("two.pdf", b"%PDF-1.4 two"),
        ],
        subject="batch-user",
        tags="tag-a,tag-b",
    )
    assert len(out["ingested"]) == 2
    assert not out["failed"]
    assert out["tags"] == "tag-a,tag-b"
    assert "collection_total_chunks" in out
    assert out["collection_total_chunks"] >= 1
    assert out.get("chroma_persist_dir")
    for row in out["ingested"]:
        assert row.get("tags_chunks_updated", 0) >= 1
    reset_rag_service_for_tests()


def test_knowledge_ui_token_disabled(client: TestClient) -> None:
    r = client.post("/v1/knowledge/ui-token", json={"shared_secret": "x"})
    assert r.status_code == 503
    assert r.json().get("detail") == "knowledge_ui_token_disabled"


def test_knowledge_ui_token_ok_and_invalid(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.config import get_settings
    from core.security import decode_access_token

    get_settings.cache_clear()
    monkeypatch.setenv("NEXUS_KNOWLEDGE_UPLOAD_UI_SHARED_SECRET", "nexus-ui-secret-test-9")
    get_settings.cache_clear()
    try:
        r_bad = client.post(
            "/v1/knowledge/ui-token", json={"shared_secret": "wrong-secret-test-9"}
        )
        assert r_bad.status_code == 401
        r_ok = client.post(
            "/v1/knowledge/ui-token", json={"shared_secret": "nexus-ui-secret-test-9"}
        )
        assert r_ok.status_code == 200
        j = r_ok.json()
        assert j.get("access_token")
        assert j.get("token_type") == "Bearer"
        claims = decode_access_token(j["access_token"], get_settings())
        assert claims.get("sub") == "knowledge-ui"
    finally:
        monkeypatch.delenv("NEXUS_KNOWLEDGE_UPLOAD_UI_SHARED_SECRET", raising=False)
        get_settings.cache_clear()

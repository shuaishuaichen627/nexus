"""Knowledge base upload API (Docling + Chroma) and minimal admin UI."""

from __future__ import annotations

import secrets
from datetime import timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from api.deps import SettingsDep
from core.security import CurrentSubjectDep, create_access_token
from services.knowledge_service import (
    ingest_batch_files,
    ingest_file_bytes,
    parse_tags_form,
)
from services.rag_service import get_rag_service

_REPO_ROOT = Path(__file__).resolve().parent.parent

router = APIRouter(prefix="/v1/knowledge", tags=["knowledge"])


class KnowledgeUiTokenIn(BaseModel):
    """POST /v1/knowledge/ui-token 请求体（无需 Bearer）。"""

    shared_secret: str = Field(default="", max_length=512)


@router.post("/ui-token", include_in_schema=False)
def knowledge_ui_token(
    settings: SettingsDep,
    body: KnowledgeUiTokenIn = Body(default_factory=KnowledgeUiTokenIn),
) -> JSONResponse:
    """
    可选：用 ``NEXUS_KNOWLEDGE_UPLOAD_UI_SHARED_SECRET`` 换取短期 JWT，供上传页使用。
    未配置共享密钥时返回 503；密钥错误返回 401。不参与 OpenAPI 示例以免误暴露。
    """
    sec = settings.knowledge_upload_ui_shared_secret
    expected = (
        sec.get_secret_value().strip()
        if sec is not None
        else ""
    )
    if not expected:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="knowledge_ui_token_disabled",
        )
    got = (body.shared_secret or "").strip()
    if len(got) != len(expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="invalid_secret",
        )
    if not secrets.compare_digest(
        got.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="invalid_secret",
        )
    sub = (settings.knowledge_upload_ui_token_subject or "knowledge-ui").strip() or "knowledge-ui"
    ttl_m = max(15, int(settings.knowledge_upload_ui_token_ttl_minutes))
    tok = create_access_token(
        settings,
        subject=sub,
        expires_delta=timedelta(minutes=ttl_m),
    )
    return JSONResponse(
        {
            "access_token": tok,
            "token_type": "Bearer",
            "expires_in": ttl_m * 60,
        }
    )


@router.get("/ui", include_in_schema=False)
def knowledge_upload_ui() -> FileResponse:
    """Simple static page for drag-and-drop uploads (Bearer JWT)."""
    path = _REPO_ROOT / "static" / "knowledge" / "index.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@router.get("/stats")
def knowledge_stats(
    _subject: CurrentSubjectDep,
    settings: SettingsDep,
) -> JSONResponse:
    """Return approximate chunk count (JWT)."""
    if not settings.rag_enabled:
        return JSONResponse({"rag_enabled": False, "chunks": 0})
    rag = get_rag_service()
    n = rag.collection_count()
    out: dict[str, Any] = {
        "rag_enabled": True,
        "chunks": n,
        "collection_name": (settings.rag_collection_name or "nexus_knowledge").strip(),
        "chroma_persist_dir": settings.rag_chroma_persist_dir,
    }
    p = settings.rag_chroma_persist_dir
    if p:
        out["chroma_persist_dir_exists"] = Path(p).is_dir()
    return JSONResponse(out)


@router.post("/documents")
async def upload_knowledge_document(
    subject: CurrentSubjectDep,
    settings: SettingsDep,
    file: UploadFile = File(..., description="PDF or Word document"),
    tags: str | None = Form(None),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "missing filename")
    raw = await file.read()
    tag_s = parse_tags_form(tags)
    try:
        summary = ingest_file_bytes(
            settings,
            filename=file.filename,
            data=raw,
            subject=subject,
            reload_lexical_after_upsert=not bool(tag_s),
        )
        if tag_s and summary.get("document_id"):
            n = get_rag_service().set_document_tags(
                summary["document_id"], tag_s, reload_lexical=False
            )
            summary["tags_chunks_updated"] = n
        summary["tags"] = tag_s
        if tag_s:
            get_rag_service().reload_lexical_index_from_chroma()
    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, str(e)
        ) from e
    except Exception as e:
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            f"ingest_failed: {type(e).__name__}: {e}",
        ) from e
    return JSONResponse(summary)


@router.post("/batch")
async def upload_knowledge_batch(
    subject: CurrentSubjectDep,
    settings: SettingsDep,
    files: list[UploadFile] = File(..., description="多个 PDF / Word"),
    tags: str | None = Form(None),
) -> JSONResponse:
    """并行上传多个文件；可选 ``tags``（逗号分隔）在入库后批量写入 metadata。"""
    items: list[tuple[str, bytes]] = []
    for f in files:
        if not f.filename:
            continue
        raw = await f.read()
        items.append((f.filename, raw))
    if not items:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "未提供有效文件（需 filename）"
        )
    try:
        result = ingest_batch_files(
            settings,
            items=items,
            subject=subject,
            tags=tags,
        )
    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, str(e)
        ) from e
    except Exception as e:
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            f"ingest_failed: {type(e).__name__}: {e}",
        ) from e
    if not result.get("ingested") and result.get("failed"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=result)
    return JSONResponse(result)

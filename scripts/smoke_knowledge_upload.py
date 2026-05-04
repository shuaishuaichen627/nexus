"""Smoke: POST /v1/knowledge/documents with PDF + DOCX (isolated Chroma dir).

强制让 Docling.convert 失败，以走与线上一致的 pypdf / python-docx 回退，
避免首次拉 OCR 模型长时间阻塞；验证 JWT + 入库全链路。
"""

from __future__ import annotations

import os
import sys
import tempfile
from io import BytesIO
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _mk_docx() -> bytes:
    from docx import Document

    buf = BytesIO()
    d = Document()
    d.add_heading("制度摘录", level=1)
    d.add_paragraph("第一条：上传冒烟测试。第二条：合规与隐私说明。")
    d.save(buf)
    return buf.getvalue()


def _mk_pdf_text() -> bytes:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError:
        print("SKIP PDF: pip install reportlab 后重试本脚本可测 PDF")
        return b""
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, "Nexus knowledge smoke PDF — 规章与合规测试正文。")
    c.showPage()
    c.save()
    return buf.getvalue()


def main() -> int:
    td = tempfile.mkdtemp(prefix="nexus_kb_smoke_")
    os.environ["NEXUS_RAG_CHROMA_PERSIST_DIR"] = td
    os.environ["NEXUS_RAG_COLLECTION_NAME"] = "nexus_kb_smoke_upload"
    os.environ["NEXUS_RAG_EMBEDDING_PROVIDER"] = "chroma_default"
    os.environ.setdefault("NEXUS_KNOWLEDGE_UPLOAD_ENABLED", "true")

    from core.config import get_settings
    from core.security import create_access_token
    from fastapi.testclient import TestClient
    from main import create_app
    from services.rag_service import reset_rag_service_for_tests

    get_settings.cache_clear()
    reset_rag_service_for_tests()

    app = create_app()
    tok = create_access_token(get_settings(), subject="smoke-uploader")
    headers = {"Authorization": f"Bearer {tok}"}

    # 避免 Docling 首次拉 OCR 模型卡住：与线上一致，先失败后走 pypdf / python-docx
    patch_target = "docling.document_converter.DocumentConverter.convert"
    with mock.patch(
        patch_target,
        side_effect=RuntimeError("Pipeline SimplePipeline failed (forced for smoke)"),
    ):
        with TestClient(app, raise_server_exceptions=True) as client:
            docx = _mk_docx()
            r1 = client.post(
                "/v1/knowledge/documents",
                headers=headers,
                files={
                    "file": (
                        "smoke.docx",
                        docx,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
            )
            print("DOCX:", r1.status_code, r1.text[:500])
            if r1.status_code != 200:
                return 1

            pdf = _mk_pdf_text()
            if pdf:
                r2 = client.post(
                    "/v1/knowledge/documents",
                    headers=headers,
                    files={"file": ("smoke.pdf", pdf, "application/pdf")},
                )
                print("PDF:", r2.status_code, r2.text[:500])
                if r2.status_code != 200:
                    return 1
            else:
                print("PDF: skipped (no reportlab)")

    print("OK smoke_knowledge_upload temp_dir=", td)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

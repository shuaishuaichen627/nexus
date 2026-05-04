"""knowledge_docling fallbacks."""

from __future__ import annotations

from io import BytesIO

import pytest


def test_docx_fallback_extracts_paragraphs() -> None:
    from docx import Document

    buf = BytesIO()
    d = Document()
    d.add_paragraph("Hello 规章")
    d.save(buf)
    data = buf.getvalue()

    from services.knowledge_docling import _docx_text_python_docx

    out = _docx_text_python_docx(data)
    assert out and "规章" in out


def test_markdown_from_bytes_uses_fallback_when_docling_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from services import knowledge_docling as kd

    def boom_convert(self, src):  # noqa: ANN001
        raise RuntimeError("Pipeline SimplePipeline failed")

    monkeypatch.setattr(
        "docling.document_converter.DocumentConverter.convert",
        boom_convert,
    )

    from docx import Document

    buf = BytesIO()
    d = Document()
    d.add_paragraph("第二条 测试内容。")
    d.save(buf)
    raw = buf.getvalue()

    out = kd.markdown_from_upload_bytes(filename="t.docx", data=raw)
    assert "第二条" in out

"""Parse PDF / Word uploads: Docling first, then lightweight fallbacks."""

from __future__ import annotations

import logging
from io import BytesIO

_log = logging.getLogger(__name__)


def _suffix(name: str) -> str:
    n = (name or "").strip().lower()
    if "." not in n:
        return ""
    return "." + n.rsplit(".", 1)[-1]


def _pdf_text_pypdf(data: bytes) -> str | None:
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        reader = PdfReader(BytesIO(data))
        parts: list[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        out = "\n".join(parts).strip()
        return out or None
    except Exception:
        _log.exception("knowledge_pdf_pypdf_failed")
        return None


def _docx_text_python_docx(data: bytes) -> str | None:
    try:
        from docx import Document
    except ImportError:
        return None
    try:
        doc = Document(BytesIO(data))
        lines = [p.text for p in doc.paragraphs if (p.text or "").strip()]
        out = "\n".join(lines).strip()
        return out or None
    except Exception:
        _log.exception("knowledge_docx_python_docx_failed")
        return None


def _fallback_plain_text(*, filename: str, data: bytes) -> str | None:
    suf = _suffix(filename)
    if suf == ".pdf":
        return _pdf_text_pypdf(data)
    if suf in (".docx", ".doc"):
        if suf == ".docx":
            return _docx_text_python_docx(data)
        _log.warning("knowledge_doc_legacy_not_supported name=%s", filename)
        return None
    return None


def markdown_from_upload_bytes(*, filename: str, data: bytes) -> str:
    """
    Prefer Docling → Markdown; on pipeline failure use ``pypdf`` / ``python-docx`` text.
    """
    try:
        from docling.datamodel.base_models import DocumentStream
        from docling.document_converter import DocumentConverter
    except ImportError as e:
        raise RuntimeError(
            "未安装 docling，请执行: pip install docling"
        ) from e

    if not data.strip():
        raise ValueError("empty file")

    buf = BytesIO(data)
    src = DocumentStream(name=filename or "upload.bin", stream=buf)
    conv = DocumentConverter()

    try:
        result = conv.convert(src)
        md = (result.document.export_to_markdown() or "").strip()
        if md:
            _log.info("knowledge_docling_ok filename=%s chars=%s", filename, len(md))
            return md
    except Exception as e:
        _log.warning(
            "knowledge_docling_primary_failed filename=%s type=%s msg=%s",
            filename,
            type(e).__name__,
            str(e)[:500],
        )
        fb = _fallback_plain_text(filename=filename, data=data)
        if fb:
            _log.info(
                "knowledge_docling_fallback_plain filename=%s chars=%s",
                filename,
                len(fb),
            )
            return fb
        hint = (
            "Docling 解析失败且回退无效。常见原因："
            "① 扫描版/纯图片 PDF 无文字层；② 损坏或加密 PDF；"
            "③ 首次使用需从 HuggingFace 拉模型但网络不通；④ 特殊版式 Word。"
            f" 原始错误: {type(e).__name__}: {e}"
        )
        raise RuntimeError(hint) from e

    fb = _fallback_plain_text(filename=filename, data=data)
    if fb:
        _log.info(
            "knowledge_docling_empty_md_use_fallback filename=%s chars=%s",
            filename,
            len(fb),
        )
        return fb
    raise ValueError(
        "docling 输出为空且无法用 pypdf/python-docx 提取文字（可能是扫描件或空文档）"
    )

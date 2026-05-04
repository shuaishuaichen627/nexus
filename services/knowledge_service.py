"""Orchestrate Docling → peak–valley split → parent–child upsert into Chroma."""

from __future__ import annotations

import logging
import uuid
from typing import Any

import numpy as np

from core.config import Settings
from services.knowledge_docling import markdown_from_upload_bytes
from services.knowledge_semantic_split import (
    peak_valley_children_within_parent,
    peak_valley_parents,
    split_sentences,
    tfidf_row_matrix,
)
from services.rag_service import get_rag_service

_log = logging.getLogger(__name__)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def embed_rows_matrix(settings: Settings, sentences: list[str]) -> np.ndarray:
    """Sentence vectors: TF–IDF when ``chroma_default`` else real embeddings (L2 rows)."""
    if not sentences:
        return np.zeros((0, 0), dtype=np.float64)
    prov = (settings.rag_embedding_provider or "").strip()
    if prov == "chroma_default":
        return tfidf_row_matrix(sentences)
    # Resolve at call time so tests (and hot patches) on ``services.rag_embeddings`` apply.
    from services.rag_embeddings import embed_with_ollama, embed_with_openai_compatible

    timeout = max(2.0, float(settings.rag_embed_request_timeout_seconds))
    if prov == "ollama":
        vecs = embed_with_ollama(
            base_url=settings.rag_ollama_base_url,
            model=(settings.rag_ollama_embed_model or "").strip(),
            texts=sentences,
            timeout=timeout,
        )
    elif prov == "openai_compatible":
        key = (
            settings.rag_embed_api_key.get_secret_value()
            if settings.rag_embed_api_key is not None
            else ""
        )
        base = (settings.rag_embed_api_base or "").strip()
        model = (settings.rag_embed_model or "").strip()
        vecs = embed_with_openai_compatible(
            api_base=base,
            api_key=key,
            model=model,
            texts=sentences,
            timeout=timeout,
        )
    else:
        raise ValueError(
            "ingest embedding requires rag_embedding_provider "
            f"ollama or openai_compatible; got {prov!r}"
        )
    arr = np.array(vecs, dtype=np.float64)
    return _l2_normalize_rows(arr)


def _embed_child_texts_for_chroma(settings: Settings, texts: list[str]) -> list[list[float]]:
    """
    Batch-compute one vector per child chunk for Chroma upsert (skips EF per chunk).
    """
    if not texts:
        return []
    from services.rag_embeddings import embed_with_ollama, embed_with_openai_compatible

    prov = (settings.rag_embedding_provider or "").strip()
    timeout = max(2.0, float(settings.rag_embed_request_timeout_seconds))
    batch = max(8, min(256, int(settings.knowledge_ingest_embed_batch_size)))
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        chunk = texts[i : i + batch]
        if prov == "ollama":
            out.extend(
                embed_with_ollama(
                    base_url=settings.rag_ollama_base_url,
                    model=(settings.rag_ollama_embed_model or "").strip(),
                    texts=chunk,
                    timeout=timeout,
                )
            )
        elif prov == "openai_compatible":
            key = (
                settings.rag_embed_api_key.get_secret_value()
                if settings.rag_embed_api_key is not None
                else ""
            )
            base = (settings.rag_embed_api_base or "").strip()
            model = (settings.rag_embed_model or "").strip()
            out.extend(
                embed_with_openai_compatible(
                    api_base=base,
                    api_key=key,
                    model=model,
                    texts=chunk,
                    timeout=timeout,
                )
            )
        else:
            raise ValueError(
                "knowledge ingest pre-embed requires rag_embedding_provider "
                f"ollama or openai_compatible; got {prov!r}"
            )
    if len(out) != len(texts):
        raise RuntimeError(
            f"embedding count mismatch: expected {len(texts)}, got {len(out)}"
        )
    return out


def _parent_child_triples_from_markdown(
    settings: Settings,
    md: str,
    *,
    child_max_chars: int,
) -> list[tuple[str, str, str]]:
    """
    Peak–valley split with at most **two** embedding calls (all top-level sentences,
    then all per-parent sub-sentences concatenated), instead of one per parent.
    """
    sents = split_sentences(md)
    if not sents:
        return []
    row_all = embed_rows_matrix(settings, sents)
    parents = peak_valley_parents(sents, row_all)
    flat_sub: list[str] = []
    span_by_pi: dict[int, tuple[int, int]] = {}
    for pi, parent in enumerate(parents):
        sub_sents = split_sentences(parent)
        if not sub_sents:
            continue
        lo = len(flat_sub)
        flat_sub.extend(sub_sents)
        span_by_pi[pi] = (lo, len(flat_sub))
    if flat_sub:
        sub_mat = embed_rows_matrix(settings, flat_sub)
    else:
        sub_mat = np.zeros((0, 0), dtype=np.float64)
    triples: list[tuple[str, str, str]] = []
    for pi, parent in enumerate(parents):
        sp = span_by_pi.get(pi)
        if not sp:
            continue
        lo, hi = sp
        sub_vecs = sub_mat[lo:hi]
        sub_sents = split_sentences(parent)
        children = peak_valley_children_within_parent(
            parent, sub_vecs, sub_sents, max_chars=child_max_chars
        )
        pk = f"p{pi}"
        for ch in children:
            triples.append((ch.strip(), pk, parent.strip()))
    return triples


def ingest_file_bytes(
    settings: Settings,
    *,
    filename: str,
    data: bytes,
    subject: str,
    reload_lexical_after_upsert: bool = True,
) -> dict[str, Any]:
    if not settings.rag_enabled:
        raise ValueError("RAG 已关闭（NEXUS_RAG_ENABLED=false）")
    if not settings.knowledge_upload_enabled:
        raise ValueError("知识库上传已关闭（NEXUS_KNOWLEDGE_UPLOAD_ENABLED=false）")

    max_b = max(1024, int(settings.knowledge_max_upload_bytes))
    if len(data) > max_b:
        raise ValueError(f"文件过大，上限 {max_b} 字节")

    ext = (file_suffix(filename) or "").lower()
    allowed = _allowed_exts(settings)
    if ext not in allowed:
        raise ValueError(f"不支持的扩展名 {ext!r}，允许: {sorted(allowed)}")

    md = markdown_from_upload_bytes(filename=filename, data=data)
    doc_uid = uuid.uuid4().hex[:16]

    triples = _parent_child_triples_from_markdown(
        settings,
        md,
        child_max_chars=max(200, int(settings.knowledge_chunk_child_max_chars)),
    )
    if not triples:
        raise ValueError("切分后无有效子块")

    parent_keys_seen: dict[str, str] = {}
    rows: list[tuple[str, str, dict[str, Any]]] = []
    child_i = 0
    for child_text, p_local, parent_text in triples:
        pid = parent_keys_seen.get(p_local)
        if pid is None:
            pid = f"kdoc-{doc_uid}-{p_local}"
            parent_keys_seen[p_local] = pid
        cid = f"kdoc-{doc_uid}-c{child_i}"
        child_i += 1
        rows.append(
            (
                cid,
                child_text,
                {
                    "parent_id": pid,
                    "parent_text": parent_text[:8000],
                    "source_filename": filename[:500],
                    "document_id": doc_uid,
                    "uploaded_by": (subject or "")[:200],
                    "chunk_role": "child",
                },
            )
        )

    rag = get_rag_service()
    prov = (settings.rag_embedding_provider or "").strip()
    if prov != "chroma_default":
        texts_for_store = [r[1] for r in rows]
        pre_vectors = _embed_child_texts_for_chroma(settings, texts_for_store)
        ups_bs = max(
            16, min(2000, int(settings.knowledge_ingest_chroma_upsert_batch_size))
        )
        total = 0
        for i in range(0, len(rows), ups_bs):
            part = rows[i : i + ups_bs]
            part_emb = pre_vectors[i : i + ups_bs]
            total += rag.upsert_child_documents(
                part,
                embeddings=part_emb,
                reload_lexical=False,
            )
        if reload_lexical_after_upsert:
            rag.reload_lexical_index_from_chroma()
        n = total
    else:
        n = rag.upsert_child_documents(rows, reload_lexical=reload_lexical_after_upsert)
    _log.info(
        "knowledge_ingest_ok doc=%s chunks=%s subject=%s", doc_uid, n, subject
    )
    persist = (settings.rag_chroma_persist_dir or "").strip() or None
    total = rag.collection_count()
    return {
        "document_id": doc_uid,
        "chunks_upserted": n,
        "source_filename": filename,
        "preview_parents": len(parent_keys_seen),
        # 便于对照：Chroma 不会在每次上传新建 UUID 目录，而是更新已有 sqlite/segment
        "collection_total_chunks": total,
        "chroma_persist_dir": persist,
    }


def _normalize_tags_csv(tags: str | None) -> str | None:
    if not tags or not str(tags).strip():
        return None
    parts = [
        p.strip()
        for p in str(tags).replace("，", ",").split(",")
        if p.strip()
    ]
    if not parts:
        return None
    return ",".join(parts)[:4000]


def parse_tags_form(tags: str | None) -> str | None:
    """表单 ``tags``（逗号分隔）；供 API 层调用。"""
    return _normalize_tags_csv(tags)


def ingest_batch_files(
    settings: Settings,
    *,
    items: list[tuple[str, bytes]],
    subject: str,
    tags: str | None = None,
) -> dict[str, Any]:
    """
    并行解析/入库多个文件；可选 ``tags``（逗号分隔）在入库后写入各 ``document_id`` 下 chunk 的 metadata。
    """
    if not items:
        raise ValueError("未选择任何文件")
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_w = min(8, max(1, len(items)))

    def _one(it: tuple[str, bytes]) -> dict[str, Any]:
        fn, data = it
        try:
            return ingest_file_bytes(
                settings,
                filename=fn,
                data=data,
                subject=subject,
                reload_lexical_after_upsert=False,
            )
        except Exception as e:
            return {
                "error": f"{type(e).__name__}: {e}",
                "source_filename": fn,
            }

    ok: list[dict[str, Any]] = []
    err: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        futures = [ex.submit(_one, it) for it in items]
        for fut in as_completed(futures):
            r = fut.result()
            if r.get("error"):
                err.append(r)
            else:
                ok.append(r)

    tag_s = _normalize_tags_csv(tags)
    rag = get_rag_service()
    if tag_s and ok:
        for r in ok:
            did = (r.get("document_id") or "").strip()
            if not did:
                continue
            try:
                n = rag.set_document_tags(did, tag_s, reload_lexical=False)
                r["tags_chunks_updated"] = n
            except Exception as e:
                _log.warning("knowledge_batch_tags_failed doc=%s err=%s", did, e)
                r["tags_error"] = str(e)
    if ok:
        rag.reload_lexical_index_from_chroma()

    persist = (settings.rag_chroma_persist_dir or "").strip() or None
    return {
        "ingested": ok,
        "failed": err,
        "tags": tag_s,
        "total_files": len(items),
        "collection_total_chunks": rag.collection_count(),
        "chroma_persist_dir": persist,
    }


def file_suffix(name: str) -> str:
    n = (name or "").strip().lower()
    if "." not in n:
        return ""
    return "." + n.rsplit(".", 1)[-1]


def _allowed_exts(settings: Settings) -> set[str]:
    raw = (settings.knowledge_allowed_extensions or ".pdf,.docx").replace("，", ",")
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    out: set[str] = set()
    for p in parts:
        out.add(p if p.startswith(".") else f".{p}")
    return out

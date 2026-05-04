"""Hybrid retrieval: Chroma (persistent or ephemeral) + BM25, RRF merge; timed parallel queries."""

from __future__ import annotations

import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from core.config import Settings, get_settings
from services.rag_embeddings import build_chroma_embedding_function

_log = logging.getLogger(__name__)

_RRF_K = 60

_rag_lock = threading.Lock()
_rag_singleton: "RAGService | None" = None


def reset_rag_service_for_tests() -> None:
    """Drop process singleton (unit tests only)."""
    global _rag_singleton
    with _rag_lock:
        _rag_singleton = None


def get_rag_service() -> "RAGService":
    global _rag_singleton
    if _rag_singleton is None:
        with _rag_lock:
            if _rag_singleton is None:
                _rag_singleton = RAGService(get_settings())
    return _rag_singleton


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", text.lower())


def _normalize_rag_query(query: str) -> str:
    """Turn snake_case / path-like tokens into spaced words for BM25 + Chroma query.

    User questions often copy PDF filenames with underscores; chunked text usually has
    spaces (e.g. ``A FAST, PERFORMANT``). Without this, BM25 rarely scores those hits.
    """
    q = (query or "").strip()
    if not q:
        return q
    if "_" not in q and "--" not in q and "/" not in q:
        return q
    q = re.sub(r"[_\-/]+", " ", q)
    return re.sub(r"\s+", " ", q).strip() or q


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = _RRF_K,
    top_n: int = 10,
) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        if not ranking:
            continue
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)
    return ordered[:top_n]


class RAGService:
    """
    Chroma semantic + BM25 lexical, merged via RRF.

    - Chroma: optional disk persistence (``rag_chroma_persist_dir``).
    - Embeddings: ``chroma_default`` | ``ollama`` | ``openai_compatible`` (see ``core.config``).
    - Child chunks carry ``parent_id`` / ``parent_text`` metadata (父子索引); 检索展示子块 + 父摘要。
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: chromadb.ClientAPI | None = None
        self._collection = None
        self._id_to_text: dict[str, str] = {}
        self._id_to_meta: dict[str, dict[str, Any]] = {}
        self._bm25 = None
        self._tokenized_corpus: list[list[str]] = []
        self._ids: list[str] = []
        self._index_lock = threading.Lock()
        self._build_client_and_collection()

    def _build_client_and_collection(self) -> None:
        cs = ChromaSettings(anonymized_telemetry=False)
        persist = (self._settings.rag_chroma_persist_dir or "").strip()
        if persist:
            path = Path(persist).expanduser()
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path), settings=cs)
        else:
            self._client = chromadb.EphemeralClient(settings=cs)

        name = (self._settings.rag_collection_name or "nexus_knowledge").strip()
        emb_fn = build_chroma_embedding_function(self._settings)
        kw: dict[str, Any] = {"name": name, "metadata": {"hnsw:space": "cosine"}}
        if emb_fn is not None:
            kw["embedding_function"] = emb_fn
        self._collection = self._client.get_or_create_collection(**kw)

        try:
            cnt = int(self._collection.count())
            if cnt == 0:
                self._seed_demo_corpus()
            else:
                # Persisted collection already has chunks (e.g. knowledge uploads); must
                # hydrate BM25 / _ids or hybrid_search returns nothing while Chroma.query works.
                self.reload_lexical_index_from_chroma()
        except Exception:
            _log.exception("rag_init_corpus_failed")

    def _ensure_lexical_index_synced(self) -> None:
        """BM25 / ``_ids`` 必须与磁盘上 Chroma 行数一致。

        ``main.py`` 与 ``feishu_ws_worker.py`` 是不同进程：在 Worker 已启动后若仅 API 进程
        执行了知识库上传，本进程的 ``_ids`` 会停留在旧快照；并行检索里 Chroma 若超时，
        只剩 BM25 在过时语料（如仅 5 条 demo 规章）上打分，飞书侧就会「只看到合规、没有拼团」。
        """
        assert self._collection is not None
        try:
            cnt = int(self._collection.count())
        except Exception:
            return
        if cnt == len(self._ids):
            return
        _log.info(
            "rag_lexical_resync reason=collection_count_mismatch chroma_count=%s memory_ids=%s",
            cnt,
            len(self._ids),
        )
        self.reload_lexical_index_from_chroma()

    def _seed_demo_corpus(self) -> None:
        pairs: list[tuple[str, str]] = [
            (
                "reg-001",
                "内部规章：所有对外回复须经过安全审核，不得泄露客户隐私数据。",
            ),
            (
                "reg-002",
                "内部规章：员工不得将源代码上传至未授权的外部代码托管平台。",
            ),
            (
                "reg-003",
                "内部规章：涉及资金的操作必须双人复核并留存审计日志。",
            ),
            (
                "reg-004",
                "内部规章：使用第三方大模型服务时，敏感字段必须脱敏后再传输。",
            ),
            (
                "reg-005",
                "内部规章：离职人员账号须在最后一个工作日 18:00 前完成回收。",
            ),
        ]
        self.ingest_documents(pairs)

    def ingest_documents(self, id_text_pairs: list[tuple[str, str]]) -> None:
        """Replace corpus with given id/text pairs (rebuilds Chroma + BM25)."""
        assert self._collection is not None
        if self._id_to_text:
            try:
                self._collection.delete(ids=list(self._id_to_text.keys()))
            except Exception:
                _log.warning("rag_chroma_delete_failed", exc_info=True)
        self._id_to_text.clear()
        self._id_to_meta.clear()
        self._ids.clear()
        self._tokenized_corpus.clear()

        ids: list[str] = []
        documents: list[str] = []
        for doc_id, text in id_text_pairs:
            ids.append(doc_id)
            documents.append(text)
            self._id_to_text[doc_id] = text
            self._ids.append(doc_id)
            self._tokenized_corpus.append(_tokenize(text))

        if documents:
            self._collection.add(ids=ids, documents=documents)
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None
        self.reload_lexical_index_from_chroma()

    def reload_lexical_index_from_chroma(self) -> None:
        """Rebuild BM25 / id maps from the current Chroma collection (thread-safe)."""
        assert self._collection is not None
        with self._index_lock:
            try:
                data = self._collection.get(include=["documents", "metadatas"])
            except Exception:
                _log.exception("rag_chroma_get_failed")
                return
            raw_ids = data.get("ids") or []
            docs = data.get("documents") or []
            metas = data.get("metadatas") or []
            self._id_to_text.clear()
            self._id_to_meta.clear()
            self._ids.clear()
            self._tokenized_corpus.clear()
            order = sorted(range(len(raw_ids)), key=lambda i: str(raw_ids[i]))
            for i in order:
                doc_id = str(raw_ids[i])
                text = docs[i] if i < len(docs) else ""
                self._ids.append(doc_id)
                self._id_to_text[doc_id] = text or ""
                self._tokenized_corpus.append(_tokenize(text or ""))
                md: dict[str, Any] = {}
                if i < len(metas) and isinstance(metas[i], dict):
                    md = {str(k): v for k, v in metas[i].items()}
                self._id_to_meta[doc_id] = md
            self._bm25 = (
                BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
            )

    def upsert_child_documents(
        self,
        rows: list[tuple[str, str, dict[str, Any]]],
        *,
        reload_lexical: bool = True,
        embeddings: list[list[float]] | None = None,
    ) -> int:
        """
        Add or replace child chunks: ``(chunk_id, child_text, metadata)``.
        Metadata values are coerced for Chroma (strings truncated).

        When ``embeddings`` is set (same length as ``rows``), Chroma uses them and does
        **not** re-invoke the collection embedding function — avoids N×HTTP timeouts on ingest.
        """
        assert self._collection is not None
        if not rows:
            return 0
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for cid, text, meta in rows:
            ids.append(cid)
            documents.append(text)
            clean: dict[str, Any] = {}
            for k, v in meta.items():
                key = str(k)[:200]
                if isinstance(v, bool):
                    clean[key] = v
                elif isinstance(v, (int, float)):
                    clean[key] = v
                else:
                    s = str(v)
                    clean[key] = s[:8000]
            metadatas.append(clean)
        kw: dict[str, Any] = {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }
        if embeddings is not None:
            if len(embeddings) != len(ids):
                raise ValueError(
                    f"embeddings length {len(embeddings)} != rows {len(ids)}"
                )
            kw["embeddings"] = embeddings
        with self._index_lock:
            self._collection.upsert(**kw)
        if reload_lexical:
            self.reload_lexical_index_from_chroma()
        return len(rows)

    def collection_count(self) -> int:
        assert self._collection is not None
        return int(self._collection.count())

    def set_document_tags(
        self,
        document_id: str,
        tags: str,
        *,
        reload_lexical: bool = True,
    ) -> int:
        """
        Set metadata ``tags`` on all chunks whose ``document_id`` matches (Chroma update).
        """
        assert self._collection is not None
        did = (document_id or "").strip()
        tag_s = (tags or "").strip()[:4000]
        if not did or not tag_s:
            return 0
        try:
            res = self._collection.get(
                where={"document_id": did},
                include=["metadatas"],
            )
        except Exception:
            res = self._collection.get(
                where={"document_id": {"$eq": did}},
                include=["metadatas"],
            )
        ids = list(res.get("ids") or [])
        metas = list(res.get("metadatas") or [])
        if not ids:
            return 0
        new_metas: list[dict[str, Any]] = []
        for m in metas:
            d = dict(m) if isinstance(m, dict) else {}
            d["tags"] = tag_s
            new_metas.append(d)
        with self._index_lock:
            self._collection.update(ids=ids, metadatas=new_metas)
        if reload_lexical:
            self.reload_lexical_index_from_chroma()
        return len(ids)

    def _chroma_ranking(self, query: str, top_k: int) -> list[str]:
        assert self._collection is not None
        if not self._ids:
            return []
        res = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, max(1, len(self._ids))),
        )
        ids_out = (res.get("ids") or [[]])[0]
        return [str(i) for i in ids_out]

    def _bm25_ranking(self, query: str, top_k: int) -> list[str]:
        if not self._bm25 or not self._ids:
            return []
        q_tokens = _tokenize(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked_idx = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )
        return [self._ids[i] for i in ranked_idx[:top_k]]

    def hybrid_search(
        self, query: str, *, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Unbounded-time hybrid search (tests / internal)."""
        self._ensure_lexical_index_synced()
        if not self._ids:
            return []
        qn = _normalize_rag_query(query)
        k = min(top_k * 3, len(self._ids))
        chroma_ids = self._chroma_ranking(qn, k)
        bm25_ids = self._bm25_ranking(qn, k)
        fused_ids = reciprocal_rank_fusion([chroma_ids, bm25_ids], top_n=top_k)
        return self._pack_hits(fused_ids, chroma_ids, bm25_ids)

    def hybrid_search_timed(
        self,
        query: str,
        *,
        top_k: int,
        timeout_seconds: float,
        bm25_only: bool,
    ) -> list[dict[str, Any]]:
        """
        Parallel BM25 + Chroma with an overall wall-clock budget.

        On timeout, partial results are fused (often BM25 finishes first).
        """
        self._ensure_lexical_index_synced()
        if not self._ids:
            return []
        k = min(max(top_k, 1) * 3, len(self._ids))
        budget = max(0.05, float(timeout_seconds))
        qn = _normalize_rag_query(query)

        if bm25_only:
            bm25_ids = self._bm25_ranking(qn, k)
            return self._pack_hits(bm25_ids[:top_k], [], bm25_ids)

        chroma_ids: list[str] = []
        bm25_ids: list[str] = []
        ex = ThreadPoolExecutor(max_workers=2)
        try:
            f_chroma = ex.submit(self._chroma_ranking, qn, k)
            f_bm25 = ex.submit(self._bm25_ranking, qn, k)
            done, _pending = wait(
                {f_chroma, f_bm25},
                timeout=budget,
            )
            for fut in done:
                try:
                    if fut is f_chroma:
                        chroma_ids = fut.result()
                    else:
                        bm25_ids = fut.result()
                except Exception:
                    _log.debug("rag_retriever_future_failed", exc_info=True)
        except Exception:
            _log.warning("rag_parallel_retrieve_failed", exc_info=True)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        if not chroma_ids and not bm25_ids:
            return []
        rankings = [x for x in (chroma_ids, bm25_ids) if x]
        fused_ids = reciprocal_rank_fusion(rankings, top_n=top_k)
        return self._pack_hits(fused_ids, chroma_ids, bm25_ids)

    def _pack_hits(
        self,
        fused_ids: list[str],
        chroma_ids: list[str],
        bm25_ids: list[str],
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for doc_id in fused_ids:
            meta = dict(self._id_to_meta.get(doc_id, {}))
            out.append(
                {
                    "id": doc_id,
                    "text": self._id_to_text.get(doc_id, ""),
                    "parent_id": str(meta.get("parent_id", "") or ""),
                    "parent_text": str(meta.get("parent_text", "") or ""),
                    "tags": str(meta.get("tags", "") or ""),
                    "sources": {
                        "chroma_rank": chroma_ids.index(doc_id) + 1
                        if doc_id in chroma_ids
                        else None,
                        "bm25_rank": bm25_ids.index(doc_id) + 1
                        if doc_id in bm25_ids
                        else None,
                    },
                }
            )
        return out

    def format_context(
        self, query: str, *, top_k: int = 5, max_chars: int | None = None
    ) -> str:
        hits = self.hybrid_search(query, top_k=top_k)
        return self._format_hits_text(hits, max_chars=max_chars)

    def format_context_timed(
        self,
        query: str,
        *,
        top_k: int,
        timeout_seconds: float,
        bm25_only: bool,
        max_chars: int | None = None,
    ) -> str:
        hits = self.hybrid_search_timed(
            query,
            top_k=top_k,
            timeout_seconds=timeout_seconds,
            bm25_only=bm25_only,
        )
        return self._format_hits_text(hits, max_chars=max_chars)

    def _format_hits_text(
        self,
        hits: list[dict[str, Any]],
        *,
        max_chars: int | None,
    ) -> str:
        parts: list[str] = []
        for h in hits:
            line = f"[{h['id']}] {h['text']}"
            pt = (h.get("parent_text") or "").strip()
            if pt:
                cap = 900
                snippet = pt if len(pt) <= cap else pt[: cap - 1] + "…"
                line += f"\n（父段上下文）{snippet}"
            tg = (h.get("tags") or "").strip()
            if tg:
                line += f"\n（标签）{tg[:400]}"
            parts.append(line)
        text = "\n".join(parts)
        if max_chars is not None and len(text) > max_chars:
            return text[: max_chars - 1] + "…"
        return text

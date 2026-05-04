"""Dual-path hybrid retrieval: Chroma (in-memory) + BM25, fused with RRF."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

_RRF_K = 60


def _tokenize(text: str) -> list[str]:
    """Lightweight mixed CN/EN tokenization for BM25."""
    return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", text.lower())


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = _RRF_K,
    top_n: int = 10,
) -> list[str]:
    """
    Reciprocal Rank Fusion (RRF): score(d) = sum_i 1 / (k + rank_i(d)).
    `rankings` are ordered doc-id lists (best first) per retriever.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)
    return ordered[:top_n]


class RAGService:
    """
    In-memory Chroma semantic retrieval + BM25 lexical retrieval,
    merged via RRF, then returns concatenated passage text for the LLM.
    """

    def __init__(self) -> None:
        self._client = chromadb.EphemeralClient(
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(
            name="nexus_internal_regulations",
            metadata={"hnsw:space": "cosine"},
        )
        self._id_to_text: dict[str, str] = {}
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []
        self._ids: list[str] = []
        self._seed_demo_corpus()

    def _seed_demo_corpus(self) -> None:
        """Load a small built-in regulation corpus for demos/tests."""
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
        if self._id_to_text:
            self._collection.delete(ids=list(self._id_to_text.keys()))
        self._id_to_text.clear()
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

    def _chroma_ranking(self, query: str, top_k: int) -> list[str]:
        res = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, max(1, len(self._ids) or 1)),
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

    def hybrid_search(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return fused top passages with scores and source retriever hints."""
        if not self._ids:
            return []
        k = min(top_k * 3, len(self._ids))
        chroma_ids = self._chroma_ranking(query, k)
        bm25_ids = self._bm25_ranking(query, k)
        fused_ids = reciprocal_rank_fusion([chroma_ids, bm25_ids], top_n=top_k)
        out: list[dict[str, Any]] = []
        for doc_id in fused_ids:
            out.append(
                {
                    "id": doc_id,
                    "text": self._id_to_text.get(doc_id, ""),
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

    def format_context(self, query: str, *, top_k: int = 5) -> str:
        """Flatten hybrid hits into a single context string for tools / prompts."""
        hits = self.hybrid_search(query, top_k=top_k)
        parts: list[str] = []
        for h in hits:
            parts.append(f"[{h['id']}] {h['text']}")
        return "\n".join(parts)


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService()

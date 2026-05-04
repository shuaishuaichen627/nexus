"""One-off: test RAG recall for 拼团-related queries against local Chroma."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.config import get_settings
from services.rag_service import RAGService


def main() -> None:
    s = get_settings()
    rag = RAGService(s)
    print("rag_enabled", s.rag_enabled)
    print("persist", s.rag_chroma_persist_dir)
    print("embedding_provider", s.rag_embedding_provider)
    print("collection_count", rag.collection_count())

    queries = [
        "拼团系统",
        "向量数据库中有没有关于拼团系统的内容",
        "拼团",
    ]
    for q in queries:
        hits = rag.hybrid_search(q, top_k=10)
        print("\n=== hybrid_search top_k=10 ===")
        print("query:", repr(q))
        print("num_hits:", len(hits))
        for i, h in enumerate(hits[:5]):
            tid = str(h.get("id", ""))[:48]
            t = (h.get("text") or "")[:220].replace("\n", " ")
            print(f"  [{i}] id={tid}... text={t!r}")

    needle = "拼团"
    coll = rag._collection
    assert coll is not None
    data = coll.get(include=["documents", "metadatas"])
    ids = list(data.get("ids") or [])
    docs = list(data.get("documents") or [])
    metas = list(data.get("metadatas") or [])
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for i, doc in enumerate(docs):
        if needle in (doc or ""):
            found.append((ids[i], (doc or "")[:160]))
            seen.add(ids[i])
    for i, m in enumerate(metas):
        if i >= len(ids):
            break
        if not isinstance(m, dict):
            continue
        blob = " ".join(str(v) for v in m.values() if v)
        if needle in blob and ids[i] not in seen:
            found.append((ids[i], f"(meta) {blob[:160]}"))
            seen.add(ids[i])

    print(f"\n=== chunks containing {needle!r} (full scan) ===")
    print("count:", len(found))
    for fid, snip in found[:20]:
        print(" ", fid, snip.replace("\n", " ")[:100])


if __name__ == "__main__":
    main()

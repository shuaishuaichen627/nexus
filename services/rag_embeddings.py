"""Pluggable embeddings for Chroma: Ollama local/remote, OpenAI-compatible HTTP."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from core.config import Settings

_log = logging.getLogger(__name__)


def _httpx_timeout(total: float) -> httpx.Timeout:
    """Prefer explicit read budget (reduces opaque ``ReadTimeout`` on slow embed)."""
    t = max(2.0, float(total))
    connect = min(30.0, t)
    return httpx.Timeout(t, connect=connect, read=t, write=min(t, 180.0), pool=t)


def _strip_base(url: str) -> str:
    return (url or "").strip().rstrip("/")


def _ollama_embed_one(
    *,
    root: str,
    model: str,
    text: str,
    timeout: float,
) -> list[float]:
    to = max(2.0, float(timeout))
    with httpx.Client(timeout=_httpx_timeout(to)) as client:
        r = client.post(
            f"{root}/api/embeddings",
            json={"model": model, "prompt": text},
        )
        r.raise_for_status()
        data = r.json()
        emb = data.get("embedding")
        if not isinstance(emb, list):
            raise ValueError("ollama response missing embedding list")
        return [float(x) for x in emb]


def embed_with_ollama(
    *,
    base_url: str,
    model: str,
    texts: list[str],
    timeout: float,
) -> list[list[float]]:
    """POST /api/embeddings per text; parallelizes across prompts for faster ingest."""
    root = _strip_base(base_url)
    if not root:
        raise ValueError("ollama base_url empty")
    to = max(2.0, float(timeout))
    if len(texts) <= 1:
        if not texts:
            return []
        return [_ollama_embed_one(root=root, model=model, text=texts[0], timeout=to)]
    out: list[list[float] | None] = [None] * len(texts)
    workers = min(8, len(texts))

    def _job(i: int, t: str) -> tuple[int, list[float]]:
        return i, _ollama_embed_one(root=root, model=model, text=t, timeout=to)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_job, i, t) for i, t in enumerate(texts)]
        for fut in as_completed(futures):
            i, vec = fut.result()
            out[i] = vec
    for i, v in enumerate(out):
        if v is None:
            raise RuntimeError(f"ollama parallel embed missing row {i}")
    return [v for v in out]


def embed_with_openai_compatible(
    *,
    api_base: str,
    api_key: str,
    model: str,
    texts: list[str],
    timeout: float,
) -> list[list[float]]:
    """POST {api_base}/embeddings with input=list[str]."""
    base = _strip_base(api_base)
    if not base:
        raise ValueError("embed api_base empty")
    key = (api_key or "").strip()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    url = f"{base}/embeddings"
    to = max(2.0, float(timeout))
    with httpx.Client(timeout=_httpx_timeout(to)) as client:
        r = client.post(
            url,
            headers=headers,
            json={"model": model, "input": texts},
        )
        r.raise_for_status()
        data = r.json()
        rows = data.get("data") or []
        if len(rows) != len(texts):
            raise ValueError("embeddings count mismatch")
        out: list[list[float]] = []
        for row in sorted(rows, key=lambda x: int(x.get("index", 0))):
            emb = row.get("embedding")
            if not isinstance(emb, list):
                raise ValueError("openai-compatible row missing embedding")
            out.append([float(x) for x in emb])
        return out


class NexusChromaEmbeddingFunction(EmbeddingFunction[Documents]):
    """Chroma ``embedding_function`` bridge to Ollama or OpenAI-compatible servers."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def name(self) -> str:
        return "nexus_ollama_or_openai_embed"

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 — Chroma API
        texts = list(input)
        if not texts:
            return []
        prov = (self._settings.rag_embedding_provider or "").strip()
        timeout = float(self._settings.rag_embed_request_timeout_seconds)
        if prov == "ollama":
            return embed_with_ollama(
                base_url=self._settings.rag_ollama_base_url,
                model=(self._settings.rag_ollama_embed_model or "").strip(),
                texts=texts,
                timeout=timeout,
            )
        if prov == "openai_compatible":
            key = (
                self._settings.rag_embed_api_key.get_secret_value()
                if self._settings.rag_embed_api_key is not None
                else ""
            )
            base = (self._settings.rag_embed_api_base or "").strip()
            model = (self._settings.rag_embed_model or "").strip()
            return embed_with_openai_compatible(
                api_base=base,
                api_key=key,
                model=model,
                texts=texts,
                timeout=timeout,
            )
        raise ValueError(f"unsupported rag_embedding_provider for custom EF: {prov!r}")


def build_chroma_embedding_function(
    settings: Settings,
) -> EmbeddingFunction[Documents] | None:
    """Returns None to let Chroma use its default embedding model."""
    prov = (settings.rag_embedding_provider or "").strip()
    if prov == "chroma_default":
        return None
    if prov in ("ollama", "openai_compatible"):
        return NexusChromaEmbeddingFunction(settings)
    _log.warning("unknown rag_embedding_provider=%r; falling back to chroma_default", prov)
    return None


def embed_texts_batch(settings: Settings, texts: list[str]) -> list[list[float]]:
    """Batch embeddings for ingest-time semantic splitting (Ollama / OpenAI-compat)."""
    if not texts:
        return []
    prov = (settings.rag_embedding_provider or "").strip()
    timeout = float(settings.rag_embed_request_timeout_seconds)
    if prov == "ollama":
        return embed_with_ollama(
            base_url=settings.rag_ollama_base_url,
            model=(settings.rag_ollama_embed_model or "").strip(),
            texts=texts,
            timeout=timeout,
        )
    if prov == "openai_compatible":
        key = (
            settings.rag_embed_api_key.get_secret_value()
            if settings.rag_embed_api_key is not None
            else ""
        )
        base = (settings.rag_embed_api_base or "").strip()
        model = (settings.rag_embed_model or "").strip()
        return embed_with_openai_compatible(
            api_base=base,
            api_key=key,
            model=model,
            texts=texts,
            timeout=timeout,
        )
    raise ValueError(
        "embed_texts_batch requires rag_embedding_provider ollama or openai_compatible"
    )

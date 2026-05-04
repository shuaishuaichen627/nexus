"""Embedding HTTP helpers (Ollama / OpenAI-compatible)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx

from services.rag_embeddings import embed_with_ollama, embed_with_openai_compatible


def test_embed_ollama_single_prompt() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
    mock_resp.raise_for_status = MagicMock()

    with patch.object(httpx, "Client") as client_cls:
        inst = MagicMock()
        inst.post.return_value = mock_resp
        client_cls.return_value.__enter__.return_value = inst

        out = embed_with_ollama(
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text",
            texts=["hello"],
            timeout=5.0,
        )
        assert out == [[0.1, 0.2, 0.3]]
        inst.post.assert_called_once()
        args, kwargs = inst.post.call_args
        assert "/api/embeddings" in args[0]


def test_embed_ollama_multi_preserves_order() -> None:
    """Parallel path uses one Client per text; order must match input."""

    def _make_resp(val: float):
        m = MagicMock()
        m.json.return_value = {"embedding": [val, 0.0, 0.0]}
        m.raise_for_status = MagicMock()
        return m

    with patch.object(httpx, "Client") as client_cls:
        inst = MagicMock()

        def _post(_url, **_kwargs):
            prompt = (_kwargs.get("json") or {}).get("prompt", "")
            return _make_resp({"a": 1.0, "b": 2.0, "c": 3.0}[str(prompt)])

        def _enter(*_a, **_k):
            return inst

        client_cls.return_value.__enter__ = _enter
        client_cls.return_value.__exit__ = MagicMock(return_value=False)
        inst.post.side_effect = _post

        out = embed_with_ollama(
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text",
            texts=["a", "b", "c"],
            timeout=5.0,
        )
        assert len(out) == 3
        assert out[0][0] == 1.0 and out[1][0] == 2.0 and out[2][0] == 3.0
        assert inst.post.call_count == 3


def test_embed_openai_compatible_batch() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "data": [
            {"index": 0, "embedding": [1.0, 0.0]},
            {"index": 1, "embedding": [0.0, 1.0]},
        ]
    }
    mock_resp.raise_for_status = MagicMock()

    with patch.object(httpx, "Client") as client_cls:
        inst = MagicMock()
        inst.post.return_value = mock_resp
        client_cls.return_value.__enter__.return_value = inst

        out = embed_with_openai_compatible(
            api_base="https://api.example.com/v1",
            api_key="sk-test",
            model="text-embedding-3-small",
            texts=["a", "b"],
            timeout=10.0,
        )
        assert len(out) == 2
        assert out[0] == [1.0, 0.0]
        assert out[1] == [0.0, 1.0]

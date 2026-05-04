"""Peak–valley (波峰波谷) semantic-ish segmentation + parent–child chunking."""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

import numpy as np

from services.rag_service import _tokenize


def split_sentences(text: str) -> list[str]:
    """Split mixed CN/EN text into coarse sentences."""
    t = (text or "").strip()
    if not t:
        return []
    parts = re.split(r"(?<=[。！？!?；;\n])\s*|\n+", t)
    out: list[str] = []
    for p in parts:
        s = p.strip()
        if len(s) >= 2:
            out.append(s)
    if not out and t:
        out = [t]
    return out


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def tfidf_row_matrix(sentences: list[str]) -> np.ndarray:
    """One TF-IDF row per sentence (cheap valley signal when no embedding API)."""
    toks = [_tokenize(s) for s in sentences]
    vocab_set: set[str] = set()
    for ts in toks:
        vocab_set.update(ts)
    if not vocab_set:
        return np.zeros((len(sentences), 1), dtype=np.float64)
    vocab = sorted(vocab_set)
    idx = {w: i for i, w in enumerate(vocab)}
    n = len(sentences)
    vdim = len(vocab)
    df = np.zeros(vdim, dtype=np.float64)
    for ts in toks:
        for w in set(ts):
            df[idx[w]] += 1.0
    idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
    mat = np.zeros((n, vdim), dtype=np.float64)
    for i, ts in enumerate(toks):
        c = Counter(ts)
        for w, cnt in c.items():
            j = idx[w]
            mat[i, j] = (1.0 + np.log(float(cnt))) * idf[j]
    return _l2_normalize_rows(mat)


def adjacent_cosine_similarities(vectors: np.ndarray) -> list[float]:
    """Cosine similarity between consecutive row vectors (length n-1)."""
    if len(vectors) < 2:
        return []
    sims: list[float] = []
    for i in range(len(vectors) - 1):
        sims.append(float(np.dot(vectors[i], vectors[i + 1])))
    return sims


def valley_boundary_indices(sims: list[float]) -> list[int]:
    """
    Return split boundaries: for each index b in output, parent ends **before** sentence b
    (i.e. concatenate sentences[prev_b:b]).
    ``sims[i]`` compares sentence i vs i+1; low sim = likely boundary between topics.
    """
    if len(sims) < 3:
        return []
    valleys: list[int] = []
    for i in range(1, len(sims) - 1):
        if sims[i] < sims[i - 1] and sims[i] < sims[i + 1]:
            valleys.append(i + 1)
    return sorted(set(valleys))


def merge_parent_segments(sentences: list[str], boundaries: list[int]) -> list[str]:
    if not sentences:
        return []
    cuts = [0] + [b for b in boundaries if 0 < b < len(sentences)] + [len(sentences)]
    parents: list[str] = []
    for a, b in zip(cuts, cuts[1:]):
        chunk = " ".join(sentences[a:b]).strip()
        if chunk:
            parents.append(chunk)
    return parents if parents else [" ".join(sentences).strip()]


def peak_valley_parents(
    sentences: list[str],
    vectors: np.ndarray,
) -> list[str]:
    sims = adjacent_cosine_similarities(vectors)
    boundaries = valley_boundary_indices(sims)
    return merge_parent_segments(sentences, boundaries)


def peak_valley_children_within_parent(
    parent_text: str,
    vectors: np.ndarray,
    sentences: list[str],
    *,
    max_chars: int = 520,
) -> list[str]:
    """Second-level valleys inside one parent; cap chunk size."""
    if not sentences:
        return [parent_text.strip()] if parent_text.strip() else []
    if len(sentences) == 1 or len(vectors) < 2:
        return _hard_wrap(parent_text, max_chars=max_chars)
    sims = adjacent_cosine_similarities(vectors)
    boundaries = valley_boundary_indices(sims)
    parts = merge_parent_segments(sentences, boundaries)
    out: list[str] = []
    for p in parts:
        out.extend(_hard_wrap(p, max_chars=max_chars))
    return [x for x in out if x.strip()]


def _hard_wrap(text: str, *, max_chars: int) -> list[str]:
    t = text.strip()
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]
    chunks: list[str] = []
    i = 0
    while i < len(t):
        chunks.append(t[i : i + max_chars].strip())
        i += max_chars
    return [c for c in chunks if c]


def build_parent_child_chunks(
    markdown: str,
    *,
    embed_rows: Callable[[list[str]], np.ndarray],
    child_max_chars: int = 520,
) -> list[tuple[str, str, str]]:
    """
    Return list of (child_text, parent_id, parent_text) with stable parent_id placeholder
    filled by caller; here parent_id is logical index ``p{idx}`` only for grouping —
    caller should set real ids. We return (child_text, parent_key, parent_text).
    """
    sents = split_sentences(markdown)
    if not sents:
        return []
    row_all = embed_rows(sents)
    parents = peak_valley_parents(sents, row_all)
    triples: list[tuple[str, str, str]] = []
    for pi, parent in enumerate(parents):
        sub_sents = split_sentences(parent)
        if not sub_sents:
            continue
        sub_vecs = embed_rows(sub_sents)
        children = peak_valley_children_within_parent(
            parent, sub_vecs, sub_sents, max_chars=child_max_chars
        )
        pk = f"p{pi}"
        for ch in children:
            triples.append((ch.strip(), pk, parent.strip()))
    return triples

"""Peak–valley splitting and parent merge helpers."""

from __future__ import annotations

import numpy as np

from services.knowledge_semantic_split import (
    adjacent_cosine_similarities,
    merge_parent_segments,
    peak_valley_parents,
    valley_boundary_indices,
)


def test_valley_boundary_indices_finds_troughs() -> None:
    sims = [0.95, 0.25, 0.92, 0.30, 0.94]
    v = valley_boundary_indices(sims)
    assert 2 in v and 4 in v


def test_merge_parent_segments() -> None:
    sents = ["a", "b", "c", "d", "e"]
    parents = merge_parent_segments(sents, [2, 4])
    assert parents == ["a b", "c d", "e"]


def test_peak_valley_parents_single_block_when_flat() -> None:
    sents = ["x", "y", "z"]
    vecs = np.eye(3)
    parents = peak_valley_parents(sents, vecs)
    assert len(parents) >= 1
    joined = " ".join(parents)
    assert "x" in joined and "z" in joined


def test_adjacent_cosine_orthogonal() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    sims = adjacent_cosine_similarities(a)
    assert len(sims) == 2
    assert abs(sims[0]) < 0.01
    assert abs(sims[1]) < 0.01

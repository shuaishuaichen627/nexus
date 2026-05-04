"""Non-LLM prefetch trigger for RAG (keyword / heuristic gate)."""

from __future__ import annotations

from core.config import Settings


def rag_prefetch_should_trigger(query: str, settings: Settings) -> bool:
    """
    Decide whether to run a cheap timed retrieval before the main LLM.

    - ``always``: every non-empty last user turn.
    - ``heuristic``: any configured keyword substring appears in the query.
    """
    if not settings.rag_enabled or settings.rag_route_mode != "prefetch":
        return False
    q = (query or "").strip()
    if not q:
        return False
    trig = (settings.rag_prefetch_trigger or "heuristic").strip().lower()
    if trig == "always":
        return True
    kws = [
        k.strip()
        for k in settings.rag_heuristic_keywords.replace("，", ",").split(",")
        if k.strip()
    ]
    return any(kw in q for kw in kws)

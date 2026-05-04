"""Input/output policy hooks (regex + competitor term filtering)."""

from __future__ import annotations

import re

# Hard-coded sensitive patterns (extend via config later if needed).
SENSITIVE_INPUT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)制作\s*炸[药弹]"),
    re.compile(r"(?i)活\s*摘\s*器官"),
    re.compile(r"(?i)terror\s*attack\s*plan"),
)

# Competitor / brand terms to mask in outbound assistant text (演示用).
COMPETITOR_TERMS: tuple[str, ...] = (
    "ChatGPT",
    "GPT-4",
    "文心一言",
    "通义千问",
    "Claude",
    "Gemini",
)


def input_blocked_reason(text: str) -> str | None:
    """Return a short reason if input should be blocked, else None."""
    for pat in SENSITIVE_INPUT_PATTERNS:
        if pat.search(text):
            return "input_policy_violation"
    return None


def filter_competitor_terms(text: str) -> str:
    """Remove or mask competitor vocabulary in streamed or final text."""
    out = text
    for term in COMPETITOR_TERMS:
        if term in out:
            out = out.replace(term, "***")
    return out

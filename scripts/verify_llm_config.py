"""One-off: load Settings and verify OpenAI-compatible credentials with a tiny LLM call."""

from __future__ import annotations

import os
import sys

# Project root on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from core.config import get_settings


def _mask(k: str) -> str:
    k = k.strip()
    if not k:
        return "(empty)"
    if len(k) <= 10:
        return k[:2] + "***"
    return k[:4] + "..." + k[-4:]


def main() -> int:
    s = get_settings()
    key = (
        s.openai_api_key.get_secret_value()
        if s.openai_api_key is not None
        else ""
    ).strip()
    key_source = "NEXUS_OPENAI_API_KEY / Settings"
    if not key:
        key = (os.environ.get("OPENAI_API_KEY") or "").strip()
        key_source = "OPENAI_API_KEY env" if key else "(none)"

    base = (s.openai_base_url or "").strip() or None

    print("key_source:", key_source)
    print("api_key_masked:", _mask(key))
    print("openai_model:", s.openai_model)
    print("openai_base_url:", base or "(default official)")

    if not key:
        print("VERDICT: No API key found in Settings or OPENAI_API_KEY.")
        return 2

    llm = ChatOpenAI(
        model=s.openai_model,
        api_key=key,
        base_url=base,
        max_tokens=256,
        temperature=0,
    )
    msg = llm.invoke([HumanMessage(content="Reply with exactly: OK")])
    content = getattr(msg, "content", str(msg))
    print("invoke_content:", repr(content)[:200])
    extra = getattr(msg, "response_metadata", None) or {}
    if extra:
        print("response_metadata:", {k: extra.get(k) for k in ("finish_reason", "model_name", "token_usage") if k in extra or k == "finish_reason"})
    if content is None or str(content).strip() == "":
        print(
            "NOTE: Response text is empty but the request completed; "
            "credentials/endpoint are likely OK (check provider message format)."
        )
    print("VERDICT: API key and endpoint are accepted by the provider.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

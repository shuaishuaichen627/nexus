"""Append-only JSON audit lines (SSE / webhook lifecycle)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def append_audit_record(path: str, record: dict[str, Any]) -> None:
    """Write one JSON line to local audit file (blocking I/O)."""
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def append_audit_async(path: str, record: dict[str, Any]) -> None:
    await asyncio.to_thread(append_audit_record, path, record)

"""Run LiteLLM Proxy locally without Docker.

From repo root:
  python gateway/run_local.py

Env:
  PORT / HOST — bind address (default 127.0.0.1:4000)
  REDIS_URL — if unset, uses NEXUS_REDIS_URL from repo root .env when present

Requires gateway/.env with LITELLM_MASTER_KEY (copy from .env.example).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    if path.is_file():
        load_dotenv(path, override=False)


def main() -> None:
    gateway_dir = Path(__file__).resolve().parent
    repo_dir = gateway_dir.parent

    _load_dotenv(gateway_dir / ".env")
    if not os.environ.get("REDIS_URL"):
        _load_dotenv(repo_dir / ".env")
        nexus_redis = os.environ.get("NEXUS_REDIS_URL")
        if nexus_redis:
            os.environ.setdefault("REDIS_URL", str(nexus_redis))

    if not os.environ.get("LITELLM_MASTER_KEY"):
        print(
            "Missing LITELLM_MASTER_KEY: create gateway/.env from .env.example.",
            file=sys.stderr,
        )
        sys.exit(1)

    config = gateway_dir / "litellm_config.yaml"
    if not config.is_file():
        print(f"Config not found: {config}", file=sys.stderr)
        sys.exit(1)

    host = os.environ.get("HOST", "127.0.0.1")
    port = os.environ.get("PORT", "4000")

    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")

    cmd = [
        sys.executable,
        "-m",
        "litellm.proxy.proxy_cli",
        "--config",
        str(config),
        "--host",
        host,
        "--port",
        port,
        "--num_workers",
        "1",
    ]
    raise SystemExit(subprocess.run(cmd, cwd=gateway_dir, env=env).returncode)


if __name__ == "__main__":
    main()

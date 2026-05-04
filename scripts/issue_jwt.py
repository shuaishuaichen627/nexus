"""Print a short-lived JWT for local dev (same secret as Nexus .env).

Usage (from repo root):
  python scripts/issue_jwt.py
  python scripts/issue_jwt.py --sub my-user-id
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import get_settings
from core.security import create_access_token


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--sub",
        default="dev-user",
        help="JWT `sub` claim (e.g. your internal user id)",
    )
    args = p.parse_args()
    s = get_settings()
    tok = create_access_token(s, subject=args.sub.strip() or "dev-user")
    print(tok)


if __name__ == "__main__":
    main()

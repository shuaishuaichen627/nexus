"""Verify .env Feishu + LLM settings and optional webhook round-trip (run from repo root)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# repo root on sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _mask(s: str | None, head: int = 4, tail: int = 2) -> str:
    if not s:
        return "(empty)"
    s = str(s)
    if len(s) <= head + tail + 1:
        return "(set, hidden)"
    return f"{s[:head]}…{s[-tail:]}"


def main() -> int:
    from core.config import get_settings

    get_settings.cache_clear()
    s = get_settings()

    print("=== CWD / .env ===")
    print("cwd:", os.getcwd())
    print("env_file resolved by pydantic: .env (relative to cwd)")

    print("\n=== Feishu (from Settings) ===")
    print("feishu_app_id:", _mask(s.feishu_app_id, 8, 4))
    sec = (
        s.feishu_app_secret.get_secret_value()
        if s.feishu_app_secret is not None
        else ""
    )
    print("feishu_app_secret:", "set" if sec.strip() else "MISSING")
    ek = (
        s.feishu_encrypt_key.get_secret_value()
        if s.feishu_encrypt_key is not None
        else ""
    )
    print("feishu_encrypt_key:", "set" if ek.strip() else "MISSING", f"(len={len(ek)})")
    print("feishu_reply_trigger:", s.feishu_reply_trigger)

    print("\n=== Feishu tenant_access_token (live HTTP) ===")
    try:
        from services.feishu_client import feishu_get_tenant_access_token

        tok = feishu_get_tenant_access_token(
            app_id=(s.feishu_app_id or "").strip(),
            app_secret=sec.strip(),
        )
        print("OK token prefix:", _mask(tok, 6, 0))
    except Exception as e:
        print("FAIL:", type(e).__name__, e)
        return 2

    print("\n=== LiteLLM gateway (NEXUS_OPENAI_BASE_URL) ===")
    base = (s.openai_base_url or "").strip()
    key = (
        s.openai_api_key.get_secret_value()
        if s.openai_api_key is not None
        else ""
    )
    print("base_url:", base or "(empty)")
    print("model:", s.openai_model)
    if not base:
        print("SKIP chat probe (no base_url)")
        return 0
    try:
        import httpx

        r = httpx.post(
            f"{base.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": s.openai_model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 8,
            },
            timeout=20.0,
        )
        print("HTTP", r.status_code)
        if r.status_code != 200:
            print(r.text[:500])
            return 3
        data = r.json()
        txt = (
            (data.get("choices") or [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        prev = str(txt)[:120]
        print("reply_len:", len(prev))
        print("reply_ascii_escape:", prev.encode("unicode_escape").decode("ascii", errors="replace"))
    except Exception as e:
        print("FAIL:", type(e).__name__, e)
        return 3

    print("\n=== Optional: POST encrypted p2p sample to local /webhook/feishu ===")
    if not s.feishu_http_webhook_enabled:
        print(
            "SKIP: NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED=false（默认长连接）。"
            "若要测 HTTP 回调，在 .env 中设为 true 并重启后再运行本脚本。"
        )
        return 0
    port = str(s.http_listen_port)
    try:
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives import padding
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

        from api.webhook import _decrypt_feishu_aes_cbc_b64

        inner = {
            "schema": "2.0",
            "header": {
                "event_id": "verify-env-1",
                "event_type": "im.message.receive_v1",
                "create_time": str(int(time.time() * 1000)),
                "token": "t",
                "app_id": (s.feishu_app_id or "cli_x")[:20],
                "tenant_key": "t",
            },
            "event": {
                "sender": {
                    "sender_id": {"open_id": "ou_user_verify"},
                    "sender_type": "user",
                    "tenant_key": "t",
                },
                "message": {
                    "message_id": "om_verify_env_test_msg",
                    "chat_id": "oc_p2p_verify",
                    "chat_type": "p2p",
                    "message_type": "text",
                    "content": json.dumps({"text": "你好"}, ensure_ascii=False),
                },
            },
        }
        inner_s = json.dumps(inner, separators=(",", ":"), ensure_ascii=False)
        key_bs = hashlib.sha256(ek.encode("utf-8")).digest()
        padder = padding.PKCS7(128).padder()
        plain = padder.update(inner_s.encode("utf-8")) + padder.finalize()
        iv = os.urandom(16)
        cipher = Cipher(algorithms.AES(key_bs), modes.CBC(iv), default_backend())
        encr = cipher.encryptor()
        enc = encr.update(plain) + encr.finalize()
        enc_b64 = base64.b64encode(iv + enc).decode("ascii")
        outer_obj = {"encrypt": enc_b64}
        body_bytes = json.dumps(outer_obj, separators=(",", ":")).encode("utf-8")

        # round-trip decrypt sanity
        dec = _decrypt_feishu_aes_cbc_b64(enc_b64, ek)
        assert json.loads(dec)["header"]["event_type"] == "im.message.receive_v1"

        ts = str(int(time.time()))
        nonce = "nonce_verify_env_1"
        sig = hashlib.sha256(
            (ts + nonce + ek).encode("utf-8") + body_bytes
        ).hexdigest()
        url = f"http://127.0.0.1:{port}/webhook/feishu"
        r2 = httpx.post(
            url,
            content=body_bytes,
            headers={
                "Content-Type": "application/json",
                "X-Lark-Request-Timestamp": ts,
                "X-Lark-Request-Nonce": nonce,
                "X-Lark-Signature": sig,
            },
            timeout=120.0,
        )
        print("POST", url, "-> HTTP", r2.status_code)
        print("body_preview:", r2.text[:200])
    except Exception as e:
        print("SKIP or FAIL webhook probe:", type(e).__name__, e)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

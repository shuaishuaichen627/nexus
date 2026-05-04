"""Feishu Open Platform: tenant token, IM reply, Drive comment reply (HTTP sync)."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal
from urllib.parse import quote, urlencode

import httpx

_log = logging.getLogger(__name__)

_FEISHU_BASE = "https://open.feishu.cn/open-apis"
_TOKEN_URL = f"{_FEISHU_BASE}/auth/v3/tenant_access_token/internal"
_REPLY_TMPL = f"{_FEISHU_BASE}/im/v1/messages/{{message_id}}/reply"

_MAX_REPLY_CHARS = 18_000
_MAX_DRIVE_COMMENT_TEXT = 10_000

DriveFileType = Literal["doc", "sheet", "file", "docx"]


def feishu_get_tenant_access_token(*, app_id: str, app_secret: str) -> str:
    with httpx.Client(timeout=20.0) as client:
        r = client.post(
            _TOKEN_URL,
            json={"app_id": app_id.strip(), "app_secret": app_secret.strip()},
        )
        r.raise_for_status()
        data: dict[str, Any] = r.json()
    if int(data.get("code", -1)) != 0:
        raise RuntimeError(f"feishu_token_error: {data}")
    tok = data.get("tenant_access_token")
    if not isinstance(tok, str) or not tok.strip():
        raise RuntimeError("feishu_token_missing")
    return tok.strip()


def feishu_reply_text_message(
    *,
    tenant_access_token: str,
    message_id: str,
    text: str,
) -> None:
    """Reply in thread to a received message (im.message.receive_v1)."""
    mid = message_id.strip()
    if not mid:
        raise ValueError("empty message_id")
    body_text = (text or "").strip()
    if not body_text:
        body_text = "（无文本回复）"
    if len(body_text) > _MAX_REPLY_CHARS:
        body_text = body_text[: _MAX_REPLY_CHARS - 20] + "\n…（已截断）"

    inner = json.dumps({"text": body_text}, ensure_ascii=False)
    payload = {"msg_type": "text", "content": inner}
    url = _REPLY_TMPL.format(message_id=mid)

    with httpx.Client(timeout=30.0) as client:
        r = client.post(
            url,
            headers={"Authorization": f"Bearer {tenant_access_token.strip()}"},
            json=payload,
        )
        r.raise_for_status()
        data: dict[str, Any] = r.json()
    code = int(data.get("code", -1))
    if code != 0:
        _log.warning("feishu_reply_nonzero_code code=%s msg=%s", code, data.get("msg"))
        raise RuntimeError(f"feishu_reply_error: {data}")


def feishu_get_token_and_reply(
    *,
    app_id: str,
    app_secret: str,
    message_id: str,
    text: str,
) -> None:
    token = feishu_get_tenant_access_token(app_id=app_id, app_secret=app_secret)
    feishu_reply_text_message(
        tenant_access_token=token,
        message_id=message_id,
        text=text,
    )


def feishu_reply_drive_comment(
    *,
    tenant_access_token: str,
    file_token: str,
    comment_id: str,
    file_type: DriveFileType,
    text: str,
    user_id_type: str | None = None,
    elements: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    回复云文档下某条评论（Drive API，非 IM）。

    官方文档：
    https://open.feishu.cn/document/uAjLw4CM/ukTMukTMukTM/reference/drive-v1/file-comment-reply/create

    默认发送单段 ``text_run``；若传入 ``elements`` 则原样作为
    ``content.elements``（需符合开放平台结构，单列表最大 100 条元素）。
    """
    ft = file_token.strip()
    cid = comment_id.strip()
    if not ft or not cid:
        raise ValueError("file_token and comment_id are required")

    if elements is not None:
        body_elements = elements
    else:
        body_text = (text or "").strip() or "（无文本回复）"
        if len(body_text) > _MAX_DRIVE_COMMENT_TEXT:
            body_text = body_text[: _MAX_DRIVE_COMMENT_TEXT - 20] + "\n…（已截断）"
        body_elements = [{"type": "text_run", "text_run": {"text": body_text}}]

    payload: dict[str, Any] = {"content": {"elements": body_elements}}

    q: dict[str, str] = {"file_type": file_type}
    if user_id_type:
        q["user_id_type"] = user_id_type.strip()

    path = (
        f"{_FEISHU_BASE}/drive/v1/files/{quote(ft, safe='')}"
        f"/comments/{quote(cid, safe='')}/replies?{urlencode(q)}"
    )

    headers = {
        "Authorization": f"Bearer {tenant_access_token.strip()}",
        "Content-Type": "application/json; charset=utf-8",
    }

    with httpx.Client(timeout=30.0) as client:
        r = client.post(path, headers=headers, content=json.dumps(payload, ensure_ascii=False))
        r.raise_for_status()
        data: dict[str, Any] = r.json()

    code = int(data.get("code", -1))
    if code != 0:
        _log.warning(
            "feishu_drive_comment_reply code=%s msg=%s", code, data.get("msg")
        )
        raise RuntimeError(f"feishu_drive_comment_reply_error: {data}")

    inner = data.get("data")
    return inner if isinstance(inner, dict) else {}


def feishu_get_token_and_reply_drive_comment(
    *,
    app_id: str,
    app_secret: str,
    file_token: str,
    comment_id: str,
    file_type: DriveFileType,
    text: str,
    user_id_type: str | None = None,
    elements: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """换取 tenant_access_token 后回复云文档评论；返回 data（含 reply_id 等）。"""
    token = feishu_get_tenant_access_token(app_id=app_id, app_secret=app_secret)
    return feishu_reply_drive_comment(
        tenant_access_token=token,
        file_token=file_token,
        comment_id=comment_id,
        file_type=file_type,
        text=text,
        user_id_type=user_id_type,
        elements=elements,
    )

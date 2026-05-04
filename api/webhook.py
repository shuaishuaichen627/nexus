"""Third-party webhooks (Feishu / Lark event subscription)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
from typing import Any

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    Header,
    HTTPException,
    Request,
    Response,
    status,
)
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from api.deps import SettingsDep
from core.config import Settings
from core.escalation import ESCALATION_USER_MESSAGE, EscalationException
from models.common import HealthResponse
from services.agent_graph import get_compiled_agent_graph
from services.feishu_client import feishu_get_token_and_reply
from services.feishu_dedupe import (
    release_feishu_duplicate_claim,
    should_skip_feishu_duplicate,
)
from services.feishu_memory import (
    append_feishu_memory_exchange,
    build_feishu_messages_with_memory,
)
from services.response_cache import (
    store_cached_answer_sync,
    try_get_cached_answer_sync,
)
from services.response_cache_dehydrate import sync_resolve_response_cache_question_key

router = APIRouter(prefix="/webhook", tags=["webhook"])
_log = logging.getLogger(__name__)


def _verify_lark_hmac_signature(
    *, timestamp: str, nonce: str, body: bytes, secret: str, signature: str
) -> bool:
    """Legacy Lark-style: Base64(HMAC-SHA256(secret, timestamp + nonce + body_string))."""
    try:
        body_str = body.decode("utf-8")
        bs = (timestamp + nonce + body_str).encode("utf-8")
        mac = hmac.new(
            secret.encode("utf-8"),
            bs,
            hashlib.sha256,
        ).digest()
        expected = base64.b64encode(mac).decode("utf-8")
        return hmac.compare_digest(expected, signature or "")
    except Exception:
        return False


def _verify_feishu_encrypt_key_signature_sha256(
    *, timestamp: str, nonce: str, encrypt_key: str, body: bytes, signature: str
) -> bool:
    """Feishu open platform (Encrypt Key): hex(SHA256((ts+nonce+key).utf8_bytes + raw_body_bytes))."""
    try:
        head = (timestamp + nonce + encrypt_key).encode("utf-8")
        expected = hashlib.sha256(head + body).hexdigest()
        got = (signature or "").strip().lower()
        return hmac.compare_digest(expected.lower(), got)
    except Exception:
        return False


def _decrypt_feishu_aes_cbc_b64(ciphertext_b64: str, encrypt_key: str) -> str:
    """Decrypt Feishu `encrypt` field (AES-256-CBC, key = SHA256(encrypt_key) digest)."""
    key_bs = hashlib.sha256(encrypt_key.encode("utf-8")).digest()
    raw = base64.b64decode(ciphertext_b64)
    if len(raw) < 16:
        raise ValueError("cipher too short")
    iv, ct = raw[:16], raw[16:]
    cipher = Cipher(algorithms.AES(key_bs), modes.CBC(iv), default_backend())
    decryptor = cipher.decryptor()
    padded = decryptor.update(ct) + decryptor.finalize()
    pad_len = padded[-1]
    if pad_len < 1 or pad_len > 16:
        raise ValueError("invalid pkcs7 padding")
    return padded[:-pad_len].decode("utf-8")


def _extract_url_verification_challenge(payload: dict[str, Any]) -> str | None:
    """Find challenge for Feishu URL check (v1, schema 2.0, or minimal challenge+token)."""
    ev_obj = payload.get("event") if isinstance(payload.get("event"), dict) else {}
    if ev_obj.get("message"):
        return None

    if payload.get("type") == "url_verification":
        c = payload.get("challenge")
        if isinstance(c, str) and c.strip():
            return c.strip()

    if str(payload.get("schema")) == "2.0":
        hdr = payload.get("header") if isinstance(payload.get("header"), dict) else {}
        c = hdr.get("challenge")
        if isinstance(c, str) and c.strip():
            return c.strip()
        c = ev_obj.get("challenge")
        if isinstance(c, str) and c.strip():
            return c.strip()

    c = payload.get("challenge")
    tok = payload.get("token")
    if isinstance(c, str) and c.strip() and isinstance(tok, str) and tok.strip():
        return c.strip()

    return None


def _feishu_message_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """事件里的消息体：schema 2.0 在 event.message；少数形态可能在顶层 message。"""
    ev = payload.get("event") or {}
    m = ev.get("message")
    if isinstance(m, dict):
        return m
    m2 = payload.get("message")
    if isinstance(m2, dict):
        return m2
    return {}


def _extract_feishu_text(payload: dict[str, Any]) -> str:
    msg = _feishu_message_dict(payload)
    raw = msg.get("content")
    if raw is None:
        return ""
    if isinstance(raw, str):
        try:
            inner = json.loads(raw)
            if isinstance(inner, dict):
                t = (
                    inner.get("text")
                    or inner.get("zh_cn", {}).get("text")
                    or inner.get("en_us", {}).get("text")
                )
                if t:
                    return str(t)
                post = inner.get("content")
                if isinstance(post, str):
                    return post.strip()
                if isinstance(post, list):
                    parts: list[str] = []
                    for row in post:
                        if not isinstance(row, list):
                            continue
                        for cell in row:
                            if isinstance(cell, list):
                                for el in cell:
                                    if isinstance(el, dict) and el.get("tag") == "text":
                                        parts.append(str(el.get("text") or ""))
                    return "".join(parts).strip()
                return ""
            return str(inner)
        except json.JSONDecodeError:
            return raw
    return str(raw)


def _feishu_header_event_type(payload: dict[str, Any]) -> str:
    hdr = payload.get("header") if isinstance(payload.get("header"), dict) else {}
    return str(hdr.get("event_type") or "").strip()


def _extract_feishu_chat_id(payload: dict[str, Any]) -> str | None:
    """飞书消息体中的会话 id，用于答缓存与 LiteLLM user 区分。"""
    msg = _feishu_message_dict(payload)
    for k in ("chat_id", "open_chat_id"):
        v = msg.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _final_state_used_tools(state: dict[str, Any]) -> bool:
    for m in state.get("messages") or []:
        if isinstance(m, ToolMessage):
            return True
    return False


def _extract_order_id(payload: dict[str, Any]) -> str | None:
    msg = _feishu_message_dict(payload)
    for key in ("chat_id", "open_chat_id", "thread_id"):
        v = msg.get(key)
        if v:
            return str(v)
    return None


def _extract_feishu_message_id(payload: dict[str, Any]) -> str | None:
    msg = _feishu_message_dict(payload)
    mid = msg.get("message_id")
    if isinstance(mid, str) and mid.strip():
        return mid.strip()
    # 少数推送/序列化形态下仅有 root_id（话题根）；回复接口通常仍接受 om_* 根 id
    for k in ("root_id", "parent_id"):
        v = msg.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _feishu_sender_is_bot(payload: dict[str, Any]) -> bool:
    ev = payload.get("event") or {}
    sender = ev.get("sender") or {}
    return str(sender.get("sender_type") or "").lower() == "bot"


def _feishu_direct_bot_session(payload: dict[str, Any], settings: Settings) -> bool:
    """
    与机器人单聊、或 chat_type 未标为 group 的会话：不要求群里那种 @。
    部分客户端/版本里机器人会话的 chat_type 可能为空或非 \"p2p\"，仅判 p2p 会漏单。
    少数租户把「与机器人会话」仍标为 group 且无 mentions：可设 NEXUS_FEISHU_GROUP_WITHOUT_MENTIONS_AS_DIRECT。
    """
    if _feishu_header_event_type(payload) != "im.message.receive_v1":
        return False
    msg = _feishu_message_dict(payload)
    if not msg:
        return False
    ct = str(msg.get("chat_type") or "").strip().lower()
    if ct != "group":
        return True
    if settings.feishu_group_without_mentions_as_direct:
        mentions = msg.get("mentions")
        if not isinstance(mentions, list) or len(mentions) == 0:
            return True
    return False


def _feishu_bot_mentioned(payload: dict[str, Any], bot_open_id: str | None) -> bool:
    msg = _feishu_message_dict(payload)
    mentions = msg.get("mentions")
    if not isinstance(mentions, list):
        return False
    want = (bot_open_id or "").strip()

    def _mention_open_id(m: dict) -> str:
        uid = m.get("id")
        if isinstance(uid, dict):
            return str(uid.get("open_id") or "").strip()
        return ""

    for m in mentions:
        if not isinstance(m, dict):
            continue
        mt = str(m.get("mentioned_type") or "").lower()
        oid = _mention_open_id(m)
        if mt == "bot":
            if not want:
                return True
            if oid and oid == want:
                return True
            continue
        # 长连接走 lark-oapi 时 MentionEvent 无 mentioned_type 字段，marshal 后丢失；用 open_id 兜底
        if not mt and want and oid and oid == want:
            return True
    return False


def _feishu_command_matched(raw_text: str, prefix: str) -> tuple[bool, str]:
    p = prefix.strip()
    if not p:
        return False, raw_text
    t = raw_text.strip()
    if t.startswith(p):
        rest = t[len(p) :].lstrip()
        return True, rest if rest else "你好"
    return False, raw_text


def _feishu_should_run_and_text(
    payload: dict[str, Any], raw_text: str, settings: Settings
) -> tuple[bool, str]:
    text_stripped = raw_text.strip()
    if not text_stripped:
        return False, ""

    trigger = settings.feishu_reply_trigger
    prefix = (settings.feishu_command_prefix or "").strip()
    at_ok = _feishu_bot_mentioned(
        payload, settings.feishu_bot_open_id
    ) or _feishu_direct_bot_session(payload, settings)
    cmd_ok, text_after_cmd = _feishu_command_matched(raw_text, settings.feishu_command_prefix or "")

    if trigger == "any":
        return True, text_stripped
    if trigger == "mention":
        return (True, text_stripped) if at_ok else (False, "")
    if trigger == "command":
        if not prefix:
            return False, ""
        return (True, text_after_cmd) if cmd_ok else (False, "")
    # mention_or_command
    if at_ok:
        return True, text_stripped
    if cmd_ok:
        return True, text_after_cmd
    return False, ""


def _stringify_ai_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _extract_ai_text_from_final_state(state: dict[str, Any]) -> str:
    messages = state.get("messages") or []
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            return _stringify_ai_content(m.content)
    return ""


def _run_graph_invoke(graph: object, state: dict[str, Any]) -> dict[str, Any]:
    return graph.invoke(state)  # type: ignore[no-any-return]


def _feishu_reply_ok_for_memory(text: str) -> bool:
    """失败占位文案、升级话术不写回会话记忆。"""
    t = (text or "").strip()
    if not t:
        return False
    if "处理时出现异常" in t or "模型未返回" in t:
        return False
    if t == ESCALATION_USER_MESSAGE.strip():
        return False
    return True


async def _feishu_process_reply_job(
    settings: Settings,
    text_for_graph: str,
    order_id: str | None,
    message_id: str | None,
    chat_id: str | None,
) -> None:
    """在 HTTP 已返回 200 后执行模型与飞书回复，避免飞书侧等待超时。"""
    reply_sent_to_feishu = False
    app_id = (settings.feishu_app_id or "").strip()
    app_secret = (
        settings.feishu_app_secret.get_secret_value()
        if settings.feishu_app_secret is not None
        else ""
    ).strip()
    reply_text = ""
    from_cache = False
    litellm_user = (chat_id or "").strip() or None

    _log.info(
        "feishu_reply_job_begin message_id=%s chat_id=%s text_len=%s",
        message_id or "",
        chat_id or "",
        len((text_for_graph or "").strip()),
    )

    try:
        cache_key_fingerprint = ""
        if (
            chat_id
            and settings.response_cache_enabled
            and (text_for_graph or "").strip()
        ):
            cache_key_fingerprint = await asyncio.to_thread(
                sync_resolve_response_cache_question_key,
                settings,
                last_user_text=text_for_graph,
                context_blob=(text_for_graph or "")[
                    : settings.response_cache_dehydrate_max_context_chars
                ],
            )

        if chat_id and settings.response_cache_enabled:
            hit = await asyncio.to_thread(
                try_get_cached_answer_sync,
                settings,
                "feishu",
                chat_id,
                cache_key_fingerprint,
            )
            if hit:
                reply_text = hit
                from_cache = True
                _log.info("feishu_reply_from_cache chat_id=%s", chat_id)

        if not from_cache:
            try:
                lc_messages = await build_feishu_messages_with_memory(
                    settings, chat_id, text_for_graph
                )
            except Exception:
                _log.warning("feishu_memory_build_failed", exc_info=True)
                lc_messages = [HumanMessage(content=text_for_graph)]
            graph = get_compiled_agent_graph(
                settings,
                lite_model=settings.openai_model,
                temperature=0.0,
                streaming=False,
                litellm_user=litellm_user,
            )
            state: dict[str, Any] = {"messages": lc_messages}
            if order_id:
                state["order_id"] = order_id
            try:
                final_state = await asyncio.to_thread(_run_graph_invoke, graph, state)
                reply_text = _extract_ai_text_from_final_state(final_state)
                if (
                    chat_id
                    and settings.response_cache_enabled
                    and (reply_text or "").strip()
                    and not _final_state_used_tools(final_state)
                    and "处理时出现异常" not in reply_text
                    and "模型未返回" not in reply_text
                    and reply_text.strip() != ESCALATION_USER_MESSAGE.strip()
                ):
                    await asyncio.to_thread(
                        store_cached_answer_sync,
                        settings,
                        "feishu",
                        chat_id,
                        cache_key_fingerprint,
                        reply_text,
                    )
            except EscalationException:
                reply_text = ESCALATION_USER_MESSAGE
            except Exception:
                _log.exception("feishu_graph_invoke_failed")
                reply_text = "处理时出现异常，请稍后再试。"
        if not (reply_text or "").strip():
            _log.warning("feishu_empty_model_reply message_id=%s", message_id)
            reply_text = "模型未返回文本，请稍后再试或检查网关/模型配置。"

        if reply_text and app_id and app_secret and message_id:
            try:
                await asyncio.to_thread(
                    feishu_get_token_and_reply,
                    app_id=app_id,
                    app_secret=app_secret,
                    message_id=message_id,
                    text=reply_text,
                )
                reply_sent_to_feishu = True
                _log.info("feishu_reply_sent_ok message_id=%s", message_id)
                if chat_id and _feishu_reply_ok_for_memory(reply_text):
                    try:
                        await append_feishu_memory_exchange(
                            settings,
                            chat_id,
                            text_for_graph,
                            reply_text,
                        )
                    except Exception:
                        _log.warning("feishu_memory_append_failed", exc_info=True)
            except Exception:
                _log.exception("feishu_reply_failed")
        elif reply_text and not (app_id and app_secret and message_id):
            _log.warning(
                "feishu_reply_skipped missing_creds_or_msg_id has_msg_id=%s",
                bool(message_id),
            )
    finally:
        if message_id and not reply_sent_to_feishu:
            await asyncio.to_thread(
                release_feishu_duplicate_claim, settings, message_id
            )
            _log.info(
                "feishu_dedupe_released_after_incomplete message_id=%s",
                message_id,
            )


@router.get("/feishu")
async def feishu_hint() -> dict[str, str]:
    return {
        "hint": (
            "默认使用飞书「长连接」：运行 python scripts/feishu_ws_worker.py；"
            "POST /webhook/feishu 业务事件默认关闭（NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED=false）。"
        ),
        "health_probe": "GET /webhook/feishu/health 用于隧道自检（与根路径 /health 等价）",
        "subscription_tip": (
            "HTTP 请求网址模式：将 NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED=true 并在飞书填公网 URL；"
            "否则勿在控制台保留请求网址，以免与长连接双通道抢 message_id 去重。"
        ),
    }


@router.get("/feishu/health", response_model=HealthResponse)
async def feishu_tunnel_health(settings: SettingsDep) -> HealthResponse:
    """隧道 / 公网可达性自检：飞书只 POST /webhook/feishu，本路径便于浏览器验证。"""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
    )


router.add_api_route(
    "/feishu/health/",
    feishu_tunnel_health,
    methods=["GET"],
    include_in_schema=False,
    name="feishu_tunnel_health_trailing_slash",
)


@router.post("/feishu")
async def feishu_event(
    request: Request,
    settings: SettingsDep,
    background_tasks: BackgroundTasks,
    x_lark_request_timestamp: str | None = Header(default=None, alias="X-Lark-Request-Timestamp"),
    x_lark_request_nonce: str | None = Header(default=None, alias="X-Lark-Request-Nonce"),
    x_lark_signature: str | None = Header(default=None, alias="X-Lark-Signature"),
) -> Response:
    """
    Feishu event callback:
    - Plain URL verification: POST JSON with type=url_verification (no encrypt).
    - Encrypt wrapper: decrypt with Encrypt Key; URL verification does **not** require
      X-Lark-Signature (per Feishu docs). If decrypt succeeds and a challenge is found
      (v1 or schema 2.0), return it.
    - Other events: require SHA256 (or HMAC fallback) on raw body.
    - 若 ``NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED`` 为 false（默认），业务事件返回 **503**（仅长连接收消息）；
      为 true 时尽快返回 ``200 {}``，模型与飞书回复在 **BackgroundTasks** 中异步执行。
    """
    body = await request.body()
    try:
        outer = json.loads(body.decode("utf-8") or "{}")
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail="invalid json") from e

    encrypt_key = (
        settings.feishu_encrypt_key.get_secret_value()
        if settings.feishu_encrypt_key is not None
        else ""
    ).strip()

    # --- Plain URL verification (no Encrypt Key on subscription) ---
    if (
        outer.get("type") == "url_verification"
        and "challenge" in outer
        and "encrypt" not in outer
    ):
        return Response(
            content=json.dumps({"challenge": outer["challenge"]}, separators=(",", ":")),
            media_type="application/json",
            status_code=200,
        )

    payload: dict[str, Any]
    if "encrypt" in outer and isinstance(outer.get("encrypt"), str):
        if not encrypt_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="feishu_encrypt_key not configured",
            )
        try:
            inner_text = _decrypt_feishu_aes_cbc_b64(outer["encrypt"], encrypt_key)
            payload = json.loads(inner_text)
        except (ValueError, json.JSONDecodeError, KeyError) as e:
            _log.warning(
                "feishu_decrypt_failed %s (check NEXUS_FEISHU_ENCRYPT_KEY matches Feishu console)",
                type(e).__name__,
            )
            raise HTTPException(
                status_code=400, detail="decrypt_failed_or_bad_payload"
            ) from e
    else:
        payload = outer

    ch = _extract_url_verification_challenge(payload)
    if ch is not None:
        return Response(
            content=json.dumps({"challenge": ch}, separators=(",", ":")),
            media_type="application/json",
            status_code=200,
        )

    # --- Business events: Encrypt Key + signature required ---
    if not encrypt_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="feishu_encrypt_key not configured",
        )
    if not x_lark_request_timestamp or not x_lark_request_nonce or not x_lark_signature:
        _log.warning("feishu_event_missing_signature_headers path=%s", request.url.path)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing Lark signature headers",
        )
    if not _verify_feishu_encrypt_key_signature_sha256(
        timestamp=x_lark_request_timestamp,
        nonce=x_lark_request_nonce,
        encrypt_key=encrypt_key,
        body=body,
        signature=x_lark_signature,
    ) and not _verify_lark_hmac_signature(
        timestamp=x_lark_request_timestamp,
        nonce=x_lark_request_nonce,
        body=body,
        secret=encrypt_key,
        signature=x_lark_signature,
    ):
        _log.warning("feishu_event_invalid_signature path=%s", request.url.path)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid signature",
        )

    if not settings.feishu_http_webhook_enabled:
        _log.info(
            "feishu_http_webhook_disabled_skip_push event_type=%s",
            _feishu_header_event_type(payload),
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "code": "feishu_http_webhook_disabled",
                "detail": (
                    "HTTP 事件推送已关闭（NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED=false）。"
                    "请在飞书开发者后台使用「长连接」接收 im.message.receive_v1，并运行 "
                    "python scripts/feishu_ws_worker.py；若仍须 HTTP 请求网址模式，将该项设为 true。"
                ),
            },
        )

    if _feishu_sender_is_bot(payload):
        return Response(status_code=200, content="{}", media_type="application/json")

    raw_text = _extract_feishu_text(payload)
    message_id = _extract_feishu_message_id(payload)
    run, text_for_graph = _feishu_should_run_and_text(payload, raw_text, settings)
    _log.info(
        "feishu_im_event event_type=%s chat_type=%s text_len=%s run_graph=%s has_msg_id=%s",
        _feishu_header_event_type(payload),
        _feishu_message_dict(payload).get("chat_type"),
        len((raw_text or "").strip()),
        bool(run and text_for_graph),
        bool(message_id),
    )
    if raw_text.strip() and not run:
        _log.warning(
            "feishu_skip_trigger trigger=%s event_type=%s chat_type=%s",
            settings.feishu_reply_trigger,
            _feishu_header_event_type(payload),
            _feishu_message_dict(payload).get("chat_type"),
        )
    order_id = _extract_order_id(payload)
    chat_id = _extract_feishu_chat_id(payload)

    if run and text_for_graph:
        skip_dup = await asyncio.to_thread(
            should_skip_feishu_duplicate, settings, message_id
        )
        if skip_dup:
            _log.info("feishu_skip_duplicate_message message_id=%s", message_id or "")
        else:
            background_tasks.add_task(
                _feishu_process_reply_job,
                settings,
                text_for_graph,
                order_id,
                message_id,
                chat_id,
            )
            _log.info("feishu_reply_task_scheduled message_id=%s", message_id or "")

    return Response(status_code=200, content="{}", media_type="application/json")


router.add_api_route(
    "/feishuu",
    feishu_event,
    methods=["POST"],
    include_in_schema=False,
    name="feishu_webhook_typo",
)
router.add_api_route(
    "/feishu/",
    feishu_event,
    methods=["POST"],
    include_in_schema=False,
    name="feishu_webhook_trailing_slash",
)

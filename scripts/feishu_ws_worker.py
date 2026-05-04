"""Feishu 事件「长连接」：用官方 SDK WebSocket 收 im.message.receive_v1，再走与 HTTP 相同的回复逻辑。

与 HTTP 回调的区别：不需要公网 URL / cloudflared；本进程主动连飞书，需长期运行。
默认项目已关闭 HTTP 业务回调（NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED=false），请仅在飞书后台使用「长连接」订阅，勿再填请求网址，以免双通道抢去重。

使用前：
  1) pip install -r requirements.txt（含 lark-oapi）
  2) 飞书开发者后台 → 事件配置 → 选「长连接」
  3) 本机保持运行：python main.py（LLM） + python scripts/feishu_ws_worker.py（收事件）
     知识库上传走 API 进程时，RAG 会在检索前自动与 Chroma 行数对齐；仍建议在大量入库后重启 Worker 以便日志与内存状态干净。

在项目根目录执行：
  python scripts/feishu_ws_worker.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_log = logging.getLogger("feishu_ws_worker")

_chat_reply_locks: dict[str, threading.Lock] = {}
_chat_reply_locks_guard = threading.Lock()


def _feishu_chat_reply_lock(chat_id: str | None) -> threading.Lock:
    """同一 chat 串行处理，避免多条消息并发 LangGraph/网关导致后续全失败。"""
    key = (chat_id or "").strip() or "__none__"
    with _chat_reply_locks_guard:
        if key not in _chat_reply_locks:
            _chat_reply_locks[key] = threading.Lock()
        return _chat_reply_locks[key]


def _payload_from_sdk_event(data: Any) -> dict[str, Any]:
    """把 SDK 事件对象转成与 HTTP 解密后一致的 schema 2.0 结构，复用 api.webhook 里的解析函数。"""
    import lark_oapi as lark

    raw: Any = json.loads(lark.JSON.marshal(data))
    if not isinstance(raw, dict):
        return {"schema": "2.0", "header": {"event_type": "im.message.receive_v1"}, "event": {}}
    if raw.get("header") and raw.get("event"):
        return raw
    ev = raw.get("event")
    if isinstance(ev, dict):
        return {
            "schema": "2.0",
            "header": {"event_type": "im.message.receive_v1"},
            "event": ev,
        }
    return {
        "schema": "2.0",
        "header": {"event_type": "im.message.receive_v1"},
        "event": raw,
    }


def _handle_im_message_receive_v1(data: Any) -> None:
    from core.config import get_settings

    from services.feishu_dedupe import should_skip_feishu_duplicate

    from api.webhook import (
        _extract_feishu_chat_id,
        _extract_feishu_message_id,
        _extract_feishu_text,
        _extract_order_id,
        _feishu_message_dict,
        _feishu_process_reply_job,
        _feishu_sender_is_bot,
        _feishu_should_run_and_text,
    )

    settings = get_settings()
    payload = _payload_from_sdk_event(data)
    if _feishu_sender_is_bot(payload):
        return
    raw_text = _extract_feishu_text(payload)
    run, text_for_graph = _feishu_should_run_and_text(payload, raw_text, settings)
    if not (run and text_for_graph):
        if (raw_text or "").strip():
            msg_d = _feishu_message_dict(payload)
            _log.info(
                "feishu_ws_skip_trigger reply_trigger=%s text_len=%s chat_type=%s "
                "mentions=%s group_no_mention_opt=%s",
                settings.feishu_reply_trigger,
                len((raw_text or "").strip()),
                msg_d.get("chat_type"),
                type(msg_d.get("mentions")).__name__,
                settings.feishu_group_without_mentions_as_direct,
            )
        else:
            _log.debug("feishu_ws_skip_empty_text")
        return
    order_id = _extract_order_id(payload)
    message_id = _extract_feishu_message_id(payload)
    chat_id = _extract_feishu_chat_id(payload)
    if should_skip_feishu_duplicate(settings, message_id):
        _log.info("feishu_skip_duplicate_message_ws message_id=%s", message_id or "")
        return

    def _run() -> None:
        lk = _feishu_chat_reply_lock(chat_id)
        with lk:
            asyncio.run(
                _feishu_process_reply_job(
                    settings,
                    text_for_graph,
                    order_id,
                    message_id,
                    chat_id,
                )
            )

    threading.Thread(target=_run, name="feishu-reply", daemon=True).start()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    import lark_oapi as lark

    from core.config import get_settings

    get_settings.cache_clear()
    s = get_settings()
    app_id = (s.feishu_app_id or "").strip()
    secret = (
        s.feishu_app_secret.get_secret_value() if s.feishu_app_secret is not None else ""
    ).strip()
    if not app_id or not secret:
        raise SystemExit(
            "缺少 NEXUS_FEISHU_APP_ID / NEXUS_FEISHU_APP_SECRET，请在项目根 .env 中配置。"
        )
    _log.info(
        "feishu_ws_config reply_trigger=%s command_prefix=%r bot_open_id_set=%s",
        s.feishu_reply_trigger,
        s.feishu_command_prefix or "",
        bool((s.feishu_bot_open_id or "").strip()),
    )

    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(_handle_im_message_receive_v1)
        .build()
    )
    cli = lark.ws.Client(
        app_id,
        secret,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    _log.info("Feishu WebSocket client starting (long connection). Ctrl+C to stop.")
    cli.start()


if __name__ == "__main__":
    main()

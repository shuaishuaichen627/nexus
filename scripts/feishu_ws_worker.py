"""Feishu 事件「长连接」：用官方 SDK WebSocket 收 im.message.receive_v1，再走与 HTTP 相同的回复逻辑。

与 HTTP 回调的区别：不需要公网 URL / cloudflared；本进程主动连飞书，需长期运行。

使用前：
  1) pip install -r requirements.txt（含 lark-oapi）
  2) 飞书开发者后台 → 事件配置 → 选「长连接」
  3) 本机保持运行：python main.py（LLM） + python scripts/feishu_ws_worker.py（收事件）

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

    from api.webhook import (
        _extract_feishu_message_id,
        _extract_feishu_text,
        _extract_order_id,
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
        _log.debug("skip run_graph text_len=%s", len((raw_text or "").strip()))
        return
    order_id = _extract_order_id(payload)
    message_id = _extract_feishu_message_id(payload)

    def _run() -> None:
        asyncio.run(
            _feishu_process_reply_job(
                settings,
                text_for_graph,
                order_id,
                message_id,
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

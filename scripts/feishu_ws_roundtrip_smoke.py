"""本地验证：lark-oapi 对 im.message.receive_v1 的 marshal 是否丢掉 mentioned_type，以及当前触发逻辑。

在项目根执行:  python scripts/feishu_ws_roundtrip_smoke.py
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> int:
    import lark_oapi as lark
    from lark_oapi.api.im.v1.model.p2_im_message_receive_v1 import P2ImMessageReceiveV1

    from api.webhook import (
        _extract_feishu_text,
        _feishu_bot_mentioned,
        _feishu_should_run_and_text,
    )
    from core.config import get_settings
    from scripts.feishu_ws_worker import _payload_from_sdk_event

    sample = {
        "schema": "2.0",
        "header": {
            "event_id": "e1",
            "event_type": "im.message.receive_v1",
            "create_time": "1",
            "token": "t",
            "app_id": "cli_x",
            "tenant_key": "tk",
        },
        "event": {
            "sender": {
                "sender_id": {"open_id": "ou_u"},
                "sender_type": "user",
                "tenant_key": "tk",
            },
            "message": {
                "message_id": "om_mid",
                "chat_id": "oc_cid",
                "chat_type": "group",
                "message_type": "text",
                "content": json.dumps({"text": "hello @bot"}, ensure_ascii=False),
                "mentions": [
                    {
                        "key": "@_user_1",
                        "id": {"open_id": "ou_robot_demo"},
                        "mentioned_type": "bot",
                        "name": "DemoBot",
                    },
                ],
            },
        },
    }
    pl = json.dumps(sample, ensure_ascii=False)
    obj = lark.JSON.unmarshal(pl, P2ImMessageReceiveV1)
    marshalled = json.loads(lark.JSON.marshal(obj))
    mention0 = (marshalled.get("event") or {}).get("message", {}).get("mentions", [{}])[0]
    print("after_sdk_marshal, first_mention_keys:", sorted(mention0.keys()))
    print("mentioned_type present:", "mentioned_type" in mention0)

    get_settings.cache_clear()
    settings = get_settings()
    payload = _payload_from_sdk_event(obj)
    text = _extract_feishu_text(payload)
    run, _ = _feishu_should_run_and_text(payload, text, settings)
    at_ok = _feishu_bot_mentioned(payload, settings.feishu_bot_open_id)
    print("NEXUS_FEISHU_BOT_OPEN_ID configured:", bool((settings.feishu_bot_open_id or "").strip()))
    print("_feishu_bot_mentioned:", at_ok)
    print("_feishu_should_run_and_text -> run:", run)
    if not run and (text or "").strip():
        print(
            "\nIf @bot in group but run=False: set NEXUS_FEISHU_BOT_OPEN_ID to the bot open_id "
            "(same as mentions[].id.open_id). Long-connection SDK drops mentioned_type."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

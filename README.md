# Nexus Gateway

企业向 AI 网关：FastAPI + LangGraph（LiteLLM）+ 飞书默认 **长连接**（可选 HTTP 事件推送）。

## 目录结构

| 路径 | 说明 |
|------|------|
| `main.py` | FastAPI 入口（健康检查、SSE 聊天、飞书可选 HTTP Webhook） |
| `api/` | 路由：`chat`（流式）、`webhook`（飞书） |
| `core/` | 配置、安全、异常、护栏 |
| `services/` | Agent 图、RAG、工具、飞书客户端、记忆、审计 |
| `gateway/` | 本地 LiteLLM 代理（`docker-compose` / `run_local.py`） |
| `deploy/` | Nexus API + Redis 的一体化 Docker |
| `scripts/` | 飞书隧道 / 诊断 / WS Worker、LLM 与 E2E 校验脚本 |

## 本地运行

1. 复制 `.env.example` → `.env`，填写 OpenAI 兼容地址与 Key、Redis 等。  
2. `pip install -r requirements.txt`  
3. 启动 API：`python main.py`（端口见 `NEXUS_HTTP_LISTEN_PORT`）。  
4. 飞书 **默认长连接**：另开终端 `python scripts/feishu_ws_worker.py`（开发者后台选「长连接」并订阅 `im.message.receive_v1`；勿再填 HTTP 请求网址，或设 `NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED=true` 才处理 POST `/webhook/feishu`）。  
5. **答缓存**需可写的 `NEXUS_REDIS_URL`；HTTP 聊天可在 JSON 中加 `nexus_chat_id` 作为会话维度（不传则用 JWT `sub`）。  
6. 使用 **LiteLLM 网关**时：见 `gateway/README.md`。

## 自动化测试

```bash
pip install pytest
python -m pytest tests/ -q
```

新增或修改 `api/`、`services/`、`core/` 等行为时请在 `tests/` 补充用例（约定见 `.cursor/rules/nexus-automated-tests.mdc`）。

## 脚本速查

- `scripts/feishu_ws_start.ps1` — Windows 下启动飞书 WS Worker  
- `scripts/feishu_diagnose.ps1` — 本机端口 / 隧道 / 凭证占位检查  
- `scripts/feishu_tunnel.ps1` — HTTP 回调模式下的 trycloudflare 隧道  
- `scripts/verify_llm_config.py`、`verify_e2e.py`、`verify_feishu_env.py` — 配置与链路自测  
- `scripts/ping_redis.py` — Redis 连通性  

## 临时文件

隧道与自检会在 `tools/` 下产生 `*.err.log`、`_*.json` 等，已列入 `.gitignore`；可定期手动删除。若某日志「文件被占用」，先停掉相关进程再删。

## 文档与待办

更细的网关说明：`gateway/README.md`。  
**尚未完成或需你自行验收的事项**见下方对话中的清单（或后续在 Issue 中跟踪）。

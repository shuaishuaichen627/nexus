# Nexus LLM 网关（LiteLLM Proxy）

独立进程，负责：**OpenAI 兼容出口**、**主备 fallback**、**Redis 上的路由/缓存状态**、**全局限流**等。Nexus 只把 `NEXUS_OPENAI_BASE_URL` 指到本网关，并把 `NEXUS_OPENAI_API_KEY` 设为 **`LITELLM_MASTER_KEY`**。

## 启动

```bash
cd gateway
cp .env.example .env
# 编辑 .env：MASTER_KEY、主备模型、各厂商 api_base / api_key

docker compose up -d
```

默认监听 **`http://127.0.0.1:4000`**，OpenAI 兼容路径为 **`/v1/...`**。

## Nexus 侧配置

在项目根 `.env`：

```env
NEXUS_OPENAI_BASE_URL=http://127.0.0.1:4000/v1
NEXUS_OPENAI_API_KEY=<与 gateway/.env 中 LITELLM_MASTER_KEY 相同>
NEXUS_LITELLM_SKIP_PROVIDER_PREFIX=true
NEXUS_APP_INTENT_ROUTING_ENABLED=false
```

`NEXUS_APP_INTENT_ROUTING_ENABLED=false` 可避免 Nexus 再改写 `model`，与网关主备策略冲突。聊天请求里 **`model`** 使用你在 `litellm_config.yaml` 中配置的 **`model_name`**（如 `smart-router`）。Nexus 在存在 `NEXUS_OPENAI_BASE_URL` 时会为 LiteLLM 自动加上 `openai/` 前缀以满足 SDK 路由。

## 两层缓存（网关 vs Nexus 后端）

| 层级 | Redis | 策略 |
|------|--------|------|
| **LiteLLM 网关** | `docker-compose` 内 **`litellm-redis`**（与 Nexus 的 `NEXUS_REDIS_URL` 相互独立） | `litellm_settings.cache`：对 **相同上游 completion 请求** 做响应缓存。Nexus 在调用网关时通过 OpenAI **`user`** 传入 **chat_id**（飞书会话 id 或 HTTP 的 `nexus_chat_id` / `sub:{jwt}`），降低跨会话误命中。 |
| **Nexus 后端** | 项目 **`NEXUS_REDIS_URL`** | 按 **chat_id + 规范化用户句** 存「末轮答」；**命中则不调 LangGraph/工具**；仅当本轮 **未触发工具** 时才写入缓存。飞书与 `POST /v1/chat/stream` 均生效。 |

关闭网关缓存：将 `litellm_config.yaml` 中 `litellm_settings.cache` 改为 `false` 后重启 compose。关闭 Nexus 答缓存：`.env` 中 `NEXUS_RESPONSE_CACHE_ENABLED=false`。可选 `NEXUS_RESPONSE_CACHE_DEHYDRATE_*`：用同一网关小模型生成缓存键指纹（见根目录 `.env.example`）。

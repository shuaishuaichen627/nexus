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

`NEXUS_APP_INTENT_ROUTING_ENABLED=false` 可避免 Nexus 再改写 `model`，与网关主备策略冲突；`NEXUS_LITELLM_SKIP_PROVIDER_PREFIX=true` 则不要把逻辑名加成 `openai/nexus-chat`。聊天请求里 **`model` 使用 `nexus-chat`**（与 `litellm_config.yaml` 中 `model_name` 一致）。

## 调参说明

- **主备**：改 `litellm_config.yaml` 里 `router_settings.fallbacks`。
- **出口配额**：`general_settings.global_max_parallel_requests`；单模型 RPM 在 `model_list[].litellm_params.rpm`。
- **缓存**：`litellm_settings.cache`；敏感业务可改为 `cache: false`。
- 更细 **Virtual Key / 按租户预算** 需 `database_url` 等，见 [LiteLLM Proxy 文档](https://docs.litellm.ai/docs/proxy/configs)。

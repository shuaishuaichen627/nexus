"""Application configuration (environment-driven)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, RedisDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# 始终从「项目根目录」加载 .env，避免在其它 cwd 下执行 uvicorn 时读不到飞书/LLM 配置。
_REPO_ROOT = Path(__file__).resolve().parent.parent
DOTENV_PATH = _REPO_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NEXUS_",
        env_file=str(DOTENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Nexus Intelligent Decision Center"
    app_version: str = "0.1.0"
    debug: bool = False
    http_listen_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description=(
            "`python main.py` / 本地监听端口；须与 cloudflared `--url` 中的端口一致。"
            "环境变量：NEXUS_HTTP_LISTEN_PORT"
        ),
    )

    # JWT
    jwt_secret_key: SecretStr = Field(
        default=SecretStr("nexus-dev-jwt-secret-change-in-production"),
        description="HS256 secret; override with NEXUS_JWT_SECRET_KEY in production",
    )
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 60

    # OpenAI (LangGraph / streaming)
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="Optional; if unset, ChatOpenAI reads OPENAI_API_KEY from env",
    )
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = Field(
        default=None,
        description=(
            "OpenAI 兼容接口 Base URL；留空则走官方 https://api.openai.com/v1。"
            "国产/聚合网关（Moonshot、智谱、DashScope、SiliconFlow、DeepSeek 等）在此填写控制台给出的 API 根地址。"
        ),
    )

    # Redis
    redis_url: RedisDsn = Field(
        default="redis://localhost:6379/0",
        description="Async Redis URL for redis.asyncio",
    )

    # Conversation memory (sliding window by message count)
    memory_window_max_messages: int = Field(
        default=50,
        ge=1,
        description="Max messages kept per session (RPUSH + LTRIM sliding window)",
    )
    memory_ttl_seconds: int | None = Field(
        default=86400,
        ge=1,
        description="Optional TTL on session keys; refreshed on each save",
    )

    # Chat routing / LLMOps
    default_chat_model: str = Field(
        default="gpt-4o",
        description="Fallback model id when routing does not force cheap tier",
    )
    routing_cheap_model: str = Field(
        default="doubao-pro",
        description="Model id for trivial short queries without business keywords (litellm)",
    )
    routing_short_max_chars: int = Field(
        default=12,
        ge=1,
        le=512,
        description="Max UTF-8 chars of last user text to treat as '极短'",
    )
    routing_business_keywords: str = Field(
        default="规章,合规,内部,审计,脱敏,隐私,工具,检索,RAG,公司,客户",
        description="Comma-separated substrings; if any appear, skip cheap-model override",
    )

    # Per-user rate limit (JWT `sub`)
    rate_limit_per_minute: int = Field(
        default=10,
        ge=1,
        le=100_000,
        description="Max /v1/chat/stream requests per JWT user per rolling minute bucket",
    )
    rate_limit_key_prefix: str = Field(
        default="nexus:rl:",
        description="Redis key prefix for per-minute counters",
    )
    rate_limit_fail_open: bool = Field(
        default=False,
        description="If true, skip Redis counter (local only; never enable in production)",
    )
    app_intent_routing_enabled: bool = Field(
        default=True,
        description=(
            "Nexus 内置短句→便宜模型路由；若已前置 LiteLLM 网关统一选模，请设为 false，"
            "避免与网关 model/fallback 策略冲突"
        ),
    )
    litellm_skip_provider_prefix: bool = Field(
        default=False,
        description=(
            "在无 NEXUS_OPENAI_BASE_URL 时不在 model 前加 openai/ 前缀。"
            "已配置自定义 Base URL（如本地 LiteLLM）时，代码仍会使用 openai/<逻辑模型名> 以满足 LiteLLM 对 provider 的解析。"
        ),
    )

    # Audit (SSE / lifecycle)
    audit_log_path: str = Field(
        default="nexus_audit.log",
        description="Append-only JSON audit log path (relative to process CWD unless absolute)",
    )

    # Feishu / Lark event subscription (encrypt key used for signature)
    feishu_encrypt_key: SecretStr | None = Field(
        default=None,
        description="飞书事件订阅 Encrypt Key；用于校验 X-Lark-Signature（NEXUS_FEISHU_ENCRYPT_KEY）",
    )
    feishu_app_id: str | None = Field(
        default=None,
        description="飞书应用 App ID（回复群消息 tenant_access_token，NEXUS_FEISHU_APP_ID）",
    )
    feishu_app_secret: SecretStr | None = Field(
        default=None,
        description="飞书应用 App Secret（NEXUS_FEISHU_APP_SECRET）",
    )
    feishu_bot_open_id: str | None = Field(
        default=None,
        description=(
            "机器人 open_id；触发「仅 @ 机器人」时若填写则只认该 open_id，"
            "留空则 event.mentions 中任意 mentioned_type=bot 即视为 @ 本机器人"
        ),
    )
    feishu_command_prefix: str = Field(
        default="",
        description="命令前缀，如 /nexus；与 feishu_reply_trigger 的 command / mention_or_command 配合",
    )
    feishu_reply_trigger: Literal["any", "mention", "command", "mention_or_command"] = Field(
        default="mention_or_command",
        description=(
            "any=每条都处理；mention=仅 @ 机器人；command=仅以前缀开头；"
            "mention_or_command=@ 机器人或前缀命令（群噪场景推荐）"
        ),
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()

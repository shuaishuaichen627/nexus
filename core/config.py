"""Application configuration (environment-driven)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, RedisDsn, SecretStr, model_validator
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
        default=8001,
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
            "留空则 event.mentions 中任意 mentioned_type=bot 即视为 @ 本机器人。"
            "长连接（lark-oapi）下 mentions 常无 mentioned_type 字段，群聊 @ 机器人时强烈建议填写此项。"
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
    feishu_dedupe_ttl_seconds: int = Field(
        default=120,
        ge=5,
        le=86400,
        description="飞书同一 message_id 去重窗口秒数；Redis NX+EX 跨进程（NEXUS_FEISHU_DEDUPE_TTL_SECONDS）",
    )
    feishu_dedupe_redis_enabled: bool = Field(
        default=True,
        description="为 true 时优先用 Redis 去重；false 仅用进程内内存（NEXUS_FEISHU_DEDUPE_REDIS_ENABLED）",
    )
    feishu_dedupe_redis_key_prefix: str = Field(
        default="nexus:feishu:dedupe:",
        description="Redis 去重键前缀（NEXUS_FEISHU_DEDUPE_REDIS_KEY_PREFIX）",
    )
    feishu_http_webhook_enabled: bool = Field(
        default=False,
        description=(
            "为 true 时才处理 POST /webhook/feishu 的加密业务事件（否则返回 503，避免与长连接双投递抢去重）。"
            "默认 false：飞书用「长连接」+ scripts/feishu_ws_worker.py（NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED）"
        ),
    )
    feishu_group_without_mentions_as_direct: bool = Field(
        default=False,
        description=(
            "为 true 时：chat_type=group 且消息无 mentions 也视为「类单聊」并触发回复（勿在正式客户大群开启）。"
            "用于少数租户里机器人会话仍标为 group、且客户端不发 @ 块的情形（NEXUS_FEISHU_GROUP_WITHOUT_MENTIONS_AS_DIRECT）"
        ),
    )

    # Nexus 答缓存（飞书 + HTTP /v1/chat/stream）：按 chat_id + 规范化问题；仅无工具路径写入
    response_cache_enabled: bool = Field(
        default=True,
        description="启用 Redis 答缓存（NEXUS_RESPONSE_CACHE_ENABLED）",
    )
    response_cache_ttl_seconds: int = Field(
        default=3600,
        ge=60,
        le=604800,
        description="答缓存 TTL 秒（NEXUS_RESPONSE_CACHE_TTL_SECONDS）",
    )
    response_cache_key_prefix: str = Field(
        default="nexus:resp:v1:",
        description="答缓存 Redis 键前缀（NEXUS_RESPONSE_CACHE_KEY_PREFIX）",
    )
    response_cache_dehydrate_enabled: bool = Field(
        default=False,
        description=(
            "为 true 时经网关小模型把「上下文+末句」压成一句，仅作答缓存键；"
            "为 false 时键仍用规范化末句（NEXUS_RESPONSE_CACHE_DEHYDRATE_ENABLED）"
        ),
    )
    response_cache_dehydrate_model: str = Field(
        default="gpt-4o-mini",
        description="脱水用模型 id（与主模型一样走 NEXUS_OPENAI_BASE_URL / KEY）（NEXUS_RESPONSE_CACHE_DEHYDRATE_MODEL）",
    )
    response_cache_dehydrate_timeout_seconds: float = Field(
        default=20.0,
        ge=3.0,
        le=120.0,
        description="脱水请求超时秒（NEXUS_RESPONSE_CACHE_DEHYDRATE_TIMEOUT_SECONDS）",
    )
    response_cache_dehydrate_max_context_chars: int = Field(
        default=8000,
        ge=500,
        le=100_000,
        description="参与脱水的上下文最大字符（NEXUS_RESPONSE_CACHE_DEHYDRATE_MAX_CONTEXT_CHARS）",
    )

    # RAG：Chroma（可持久化）+ BM25 + RRF；嵌入支持 chroma 内置 / Ollama / OpenAI 兼容接口
    rag_enabled: bool = Field(
        default=True,
        description="总开关；为 false 时工具与 prefetch 均不检索（NEXUS_RAG_ENABLED）",
    )
    rag_route_mode: Literal["llm_tools_only", "prefetch"] = Field(
        default="llm_tools_only",
        description=(
            "llm_tools_only=仅当模型调用 search_internal_regulations 时检索；"
            "prefetch=首轮进入主模型前做一次轻量检索并注入系统上下文（仍保留工具供深挖）（NEXUS_RAG_ROUTE_MODE）"
        ),
    )
    rag_prefetch_trigger: Literal["always", "heuristic"] = Field(
        default="heuristic",
        description=(
            "prefetch 触发条件：always=每轮用户消息都尝试检索；"
            "heuristic=仅当末句命中 rag_heuristic_keywords 之一才检索（NEXUS_RAG_PREFETCH_TRIGGER）"
        ),
    )
    rag_heuristic_keywords: str = Field(
        default=(
            "规章,制度,合规,内部,政策,怎么,如何,是否,规定,条款,查询,查一下,依据,标准,"
            "请问,帮忙,说明,流程,办理,手册,保密,离职,账号,审核,安全,公司,"
            "知识库,上传,文档,PDF,pdf,论文,主要内容,摘要,里面,讲了什么,写了什么,根据资料,"
            "RAG,rag,数据库,有没有,相关内容,向量,入库"
        ),
        description="逗号分隔子串；与 prefetch+heuristic 配合（NEXUS_RAG_HEURISTIC_KEYWORDS）",
    )
    rag_auto_retry_retrieve: bool = Field(
        default=True,
        description=(
            "首轮模型未调工具且回复明显缺文档依据时，自动做一次知识库检索并注入系统消息后再答一轮（仅一轮）；"
            "不依赖模型自觉调 RAG 工具（NEXUS_RAG_AUTO_RETRY_RETRIEVE）"
        ),
    )
    rag_chroma_persist_dir: str | None = Field(
        default=None,
        description=(
            "Chroma 持久化目录（绝对路径，或相对「项目根目录」的路径，与 .env 同级目录为根；"
            "留空则进程内 ephemeral，重启清空）（NEXUS_RAG_CHROMA_PERSIST_DIR）"
        ),
    )
    rag_collection_name: str = Field(
        default="nexus_knowledge",
        description="Chroma collection 名称（NEXUS_RAG_COLLECTION_NAME）",
    )
    rag_embedding_provider: Literal["chroma_default", "ollama", "openai_compatible"] = Field(
        default="chroma_default",
        description=(
            "chroma_default=使用 Chroma 自带默认嵌入；ollama=调用 Ollama /api/embeddings；"
            "openai_compatible=调用 {rag_embed_api_base}/v1/embeddings（NEXUS_RAG_EMBEDDING_PROVIDER）"
        ),
    )
    rag_ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        description="Ollama HTTP 根地址，勿带尾 /v1（NEXUS_RAG_OLLAMA_BASE_URL）",
    )
    rag_ollama_embed_model: str = Field(
        default="bge-m3",
        description="Ollama 嵌入模型名（如 bge-m3:latest，需 ollama pull）（NEXUS_RAG_OLLAMA_EMBED_MODEL）",
    )
    rag_embed_api_base: str | None = Field(
        default=None,
        description="OpenAI 兼容嵌入 Base，如 https://api.openai.com/v1 或自建网关（NEXUS_RAG_EMBED_API_BASE）",
    )
    rag_embed_api_key: SecretStr | None = Field(
        default=None,
        description="嵌入接口 API Key（NEXUS_RAG_EMBED_API_KEY）",
    )
    rag_embed_model: str = Field(
        default="text-embedding-3-small",
        description="openai_compatible 下的 embedding 模型 id（NEXUS_RAG_EMBED_MODEL）",
    )
    rag_embed_request_timeout_seconds: float = Field(
        default=120.0,
        ge=2.0,
        le=600.0,
        description=(
            "嵌入 HTTP 读超时秒（切分、Chroma 入库预计算向量、检索侧 EF 共用）。"
            "大 PDF / 慢 Ollama 可调高（NEXUS_RAG_EMBED_REQUEST_TIMEOUT_SECONDS）"
        ),
    )
    rag_retrieve_timeout_seconds: float = Field(
        default=1.2,
        ge=0.1,
        le=30.0,
        description="prefetch 阶段检索总超时秒（BM25 与向量并行，超时则降级）（NEXUS_RAG_RETRIEVE_TIMEOUT_SECONDS）",
    )
    rag_tool_timeout_seconds: float = Field(
        default=12.0,
        ge=0.5,
        le=120.0,
        description="模型工具 search_internal_regulations 检索超时秒（NEXUS_RAG_TOOL_TIMEOUT_SECONDS）",
    )
    rag_top_k_prefetch: int = Field(
        default=3,
        ge=1,
        le=20,
        description="prefetch 返回条数上限（NEXUS_RAG_TOP_K_PREFETCH）",
    )
    rag_top_k_tool: int = Field(
        default=5,
        ge=1,
        le=20,
        description="工具调用检索条数上限（NEXUS_RAG_TOP_K_TOOL）",
    )
    rag_prefetch_max_chars: int = Field(
        default=1400,
        ge=200,
        le=32000,
        description="注入主模型的 prefetch 上下文最大字符（NEXUS_RAG_PREFETCH_MAX_CHARS）",
    )
    rag_bm25_only_when_prefetch: bool = Field(
        default=False,
        description="为 true 时 prefetch 仅走 BM25（极快，无语义向量）（NEXUS_RAG_BM25_ONLY_WHEN_PREFETCH）",
    )

    # 知识库上传（Docling → 波峰波谷切分 → 父子块写入 Chroma）
    knowledge_upload_enabled: bool = Field(
        default=True,
        description="是否允许 JWT 用户上传文档入库（NEXUS_KNOWLEDGE_UPLOAD_ENABLED）",
    )
    knowledge_max_upload_bytes: int = Field(
        default=26_214_400,
        ge=1024,
        le=200_000_000,
        description="单文件最大字节（默认约 25MB）（NEXUS_KNOWLEDGE_MAX_UPLOAD_BYTES）",
    )
    knowledge_allowed_extensions: str = Field(
        default=".pdf,.docx,.doc",
        description="逗号分隔允许扩展名（小写）（NEXUS_KNOWLEDGE_ALLOWED_EXTENSIONS）",
    )
    knowledge_chunk_child_max_chars: int = Field(
        default=520,
        ge=120,
        le=4000,
        description="子块硬上限字符（波峰波谷后再按长度折断）（NEXUS_KNOWLEDGE_CHUNK_CHILD_MAX_CHARS）",
    )
    knowledge_ingest_embed_batch_size: int = Field(
        default=48,
        ge=8,
        le=256,
        description=(
            "入库前为子块预计算向量时，每批调用嵌入接口的条数（过大易触发上游限流/超时）。"
            "（NEXUS_KNOWLEDGE_INGEST_EMBED_BATCH_SIZE）"
        ),
    )
    knowledge_ingest_chroma_upsert_batch_size: int = Field(
        default=128,
        ge=16,
        le=2000,
        description=(
            "带预计算向量写入 Chroma 时，每批 upsert 的 chunk 数（避免单次请求过大）。"
            "（NEXUS_KNOWLEDGE_INGEST_CHROMA_UPSERT_BATCH_SIZE）"
        ),
    )
    knowledge_upload_ui_shared_secret: SecretStr | None = Field(
        default=None,
        description=(
            "可选：知识库上传页用共享口令换取短期 JWT（POST /v1/knowledge/ui-token），免手抄 token；"
            "未设置则该接口返回 503。生产环境务必 HTTPS + 强随机口令（NEXUS_KNOWLEDGE_UPLOAD_UI_SHARED_SECRET）"
        ),
    )
    knowledge_upload_ui_token_subject: str = Field(
        default="knowledge-ui",
        description="ui-token 签发的 JWT 的 sub 字段（NEXUS_KNOWLEDGE_UPLOAD_UI_TOKEN_SUBJECT）",
    )
    knowledge_upload_ui_token_ttl_minutes: int = Field(
        default=480,
        ge=15,
        le=10080,
        description="ui-token 签发的 JWT 有效期（分钟）（NEXUS_KNOWLEDGE_UPLOAD_UI_TOKEN_TTL_MINUTES）",
    )

    @model_validator(mode="after")
    def _anchor_rag_chroma_persist_dir(self) -> "Settings":
        """相对路径一律相对「项目根目录」（与 .env 所在根一致），避免 uvicorn cwd 不同写到别处。"""
        raw = self.rag_chroma_persist_dir
        if raw is None:
            return self
        s = str(raw).strip()
        if not s:
            self.rag_chroma_persist_dir = None
            return self
        path = Path(s).expanduser()
        if not path.is_absolute():
            path = (_REPO_ROOT / path).resolve()
        else:
            path = path.resolve()
        self.rag_chroma_persist_dir = str(path)
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()

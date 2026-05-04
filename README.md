# Nexus Gateway

面向企业的 AI 接入层：基于 **FastAPI** 与 **LangGraph**，对接 OpenAI 兼容或 **LiteLLM** 推理端点；飞书机器人通过 **WebSocket 长连接** 接收事件并回话；内置 **RAG 知识库**（Chroma 持久化、混合检索）及 **Redis** 承载会话记忆、答缓存与事件去重。

---

## 1. 能力摘要

| 模块 | 说明 |
|------|------|
| 对话服务 | `POST /v1/chat/stream`：JWT 鉴权、Server-Sent Events 流式输出、OpenAI 风格 `messages`；可选 `nexus_chat_id` 作为答缓存与会话维度；输入侧护栏与输出侧竞品相关用语过滤。 |
| 模型接入 | 通过 `NEXUS_OPENAI_BASE_URL`、`NEXUS_OPENAI_MODEL` 等配置对接官方或兼容网关；可在上游部署 **LiteLLM**（参见 `gateway/README.md`）。 |
| RAG 与知识库 | 支持 PDF / Word 入库：解析、结构化切分、子块写入 Chroma；检索侧为 BM25、稠密向量与 RRF 融合；可配置首轮 prefetch 与工具 `search_internal_regulations`；嵌入源支持内置、Ollama 或 OpenAI 兼容接口。 |
| 知识库管理界面 | `GET /v1/knowledge/ui`：浏览器内上传与统计；鉴权为 JWT，支持浏览器本地持久化与可选共享口令换发令牌（见 `.env.example`）。 |
| 飞书集成 | 采用开放平台 **长连接** 事件通道：`scripts/feishu_ws_worker.py` 订阅 `im.message.receive_v1`，将文本交由与 HTTP 对话相同的 LangGraph 流水线处理；支持提及、指令前缀及会话级去重。 |
| 会话记忆（飞书） | 在具备 `chat_id` 的前提下，将多轮用户与助手内容写入 Redis 滑动窗口，后续请求自动拼接为 LangGraph 初始消息列表。 |
| 答缓存 | 可选启用：在相同会话维度与规范化问题指纹下命中则复用历史答复，降低模型调用成本；配置项见 `.env.example`。 |
| 审计 | 将关键请求元数据（耗时、模型标识等）写入可配置的审计日志，默认文件名为项目根目录下 `nexus_audit.log`。 |

---

## 2. 仓库布局

| 路径 | 职责 |
|------|------|
| `main.py` | 应用入口：生命周期内初始化异步 Redis 客户端、挂载路由。 |
| `api/` | `chat`（流式对话）、`knowledge`（知识库与上传页）、`webhook`（与飞书相关的保留路由，当前业务事件由长连接 Worker 驱动）、`routes/health`。 |
| `core/` | 配置加载（项目根 `.env`、Chroma 相对路径锚定）、JWT、全局异常与护栏策略。 |
| `services/` | LangGraph 编排、RAG、工具集、飞书 API 客户端、飞书会话记忆、答缓存、去重及知识库流水线实现。 |
| `static/knowledge/` | 知识库上传前端静态资源。 |
| `gateway/` | 本地 LiteLLM 代理示例与说明。 |
| `deploy/` | 容器化部署参考。 |
| `scripts/` | 运维与自检脚本（含飞书 WS Worker、JWT 签发、E2E 等）。 |
| `tests/` | 自动化测试；变更行为时应同步维护。 |

---

## 3. 运行环境

- **Python**：3.10 及以上（建议 3.11+）。  
- **Redis**：须配置可写 `NEXUS_REDIS_URL`，用于飞书多轮记忆、答缓存及（若启用）跨进程消息去重。  
- **Ollama（可选）**：当 `NEXUS_RAG_EMBEDDING_PROVIDER=ollama` 时，需可达的 Ollama 服务及对应嵌入模型。  

---

## 4. 部署与启动

1. **环境变量**  
   将 `.env.example` 复制为 `.env`，按注释填写模型端点、JWT 密钥、Redis、飞书应用凭证及加密密钥等。生产环境须使用高强度 `NEXUS_JWT_SECRET_KEY` 并限制密钥分发范围。

2. **安装依赖**

   ```bash
   pip install -r requirements.txt
   ```

3. **启动 Nexus API**  
   监听端口由 `NEXUS_HTTP_LISTEN_PORT` 控制（默认 `8001`）。

   ```bash
   python main.py
   ```

   或使用 Uvicorn 显式指定监听地址：

   ```bash
   python -m uvicorn main:app --host 0.0.0.0 --port 8001
   ```

4. **启动飞书长连接 Worker**  
   与 API 进程分离运行；须在飞书开放平台将事件投递方式配置为 **长连接**，并订阅 `im.message.receive_v1`。

   ```bash
   python scripts/feishu_ws_worker.py
   ```

5. **（可选）本地 LiteLLM**  
   若统一经网关选路与计量，可启动 `gateway/run_local.py`，详见 `gateway/README.md`。

6. **健康检查与冒烟**  
   - `GET /health`  
   - `python scripts/verify_e2e.py`、`python scripts/verify_feishu_env.py`、`python scripts/ping_redis.py`  

配置或代码变更后，应 **同时重启 API 进程与飞书 Worker 进程**，以保证配置、RAG 内存视图与事件处理逻辑一致。

---

## 5. 对外 HTTP 接口（节选）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 存活探测。 |
| POST | `/v1/chat/stream` | 流式对话；请求体 `stream=true`；`Authorization: Bearer <JWT>`。 |
| GET | `/v1/knowledge/ui` | 知识库上传 Web 页。 |
| GET | `/v1/knowledge/stats` | 知识库条数与 Chroma 路径信息；需 JWT。 |
| POST | `/v1/knowledge/documents` | 单文件上传；需 JWT。 |
| POST | `/v1/knowledge/batch` | 批量上传；需 JWT。 |
| POST | `/v1/knowledge/ui-token` | 在配置 `NEXUS_KNOWLEDGE_UPLOAD_UI_SHARED_SECRET` 时，以共享口令换发短期 JWT；未配置时返回 503。 |

本地签发 JWT 可使用：`python scripts/issue_jwt.py --sub <主体标识>`。

---

## 6. 飞书开放平台配置（长连接）

1. 创建企业自建应用，启用机器人能力，并申请 **接收消息** 等必要权限。  
2. 在「事件与回调」中订阅 **`im.message.receive_v1`**。  
3. **事件投递方式** 选择 **使用长连接接收事件**；在可运行本项目的机器上常驻 `python scripts/feishu_ws_worker.py`，保证与 `NEXUS_OPENAI_*` 及 Redis 等依赖网络可达。  
4. 通过 `NEXUS_FEISHU_REPLY_TRIGGER`、`NEXUS_FEISHU_COMMAND_PREFIX`、`NEXUS_FEISHU_BOT_OPEN_ID` 等变量控制回复触发策略（详见 `.env.example`）。  

当前版本 **不以** 公网 HTTP 回调作为飞书事件入口；仓库内与 HTTP 回调、隧道相关的脚本仍可能存在，不作为默认文档路径，亦不纳入上述启动流程。

---

## 7. RAG 与知识库配置要点

- `NEXUS_RAG_ENABLED`、`NEXUS_KNOWLEDGE_UPLOAD_ENABLED`：功能总开关。  
- `NEXUS_RAG_CHROMA_PERSIST_DIR`：Chroma 持久化目录；**相对路径相对于项目根目录**（与 `.env` 同级），与进程工作目录无关。  
- `NEXUS_RAG_EMBEDDING_PROVIDER`：`chroma_default` | `ollama` | `openai_compatible`。  
- `NEXUS_RAG_ROUTE_MODE`、`NEXUS_RAG_PREFETCH_TRIGGER`、`NEXUS_RAG_HEURISTIC_KEYWORDS`：控制首轮是否注入检索上下文及触发条件。  

上传接口成功响应中包含 `collection_total_chunks`、`chroma_persist_dir` 等字段，便于与 `GET /v1/knowledge/stats` 对照验证。

---

## 8. 测试

```bash
pip install pytest
python -m pytest tests/ -q
```

对 `api/`、`services/`、`core/` 的修改应配套更新或新增 `tests/` 下用例（项目约定见 `.cursor/rules/nexus-automated-tests.mdc`）。

---

## 9. 常用脚本

| 脚本 | 用途 |
|------|------|
| `scripts/feishu_ws_worker.py` | 飞书长连接事件消费与回复发送。 |
| `scripts/feishu_ws_start.ps1` | Windows 环境下启动 WS Worker 的辅助脚本。 |
| `scripts/feishu_diagnose.ps1` | 本机监听端口与凭证占位等检查。 |
| `scripts/issue_jwt.py` | 开发环境 JWT 签发。 |
| `scripts/verify_e2e.py` | 端到端冒烟（JWT、Redis、流式等）。 |
| `scripts/verify_feishu_env.py` | 飞书相关环境变量与连通性检查。 |
| `scripts/ping_redis.py` | Redis 可达性探测。 |
| `scripts/smoke_knowledge_upload.py` | 知识库上传链路冒烟（需 API 已启动）。 |
| `scripts/test_recall_pin_tuan.py` | 针对当前 Chroma 配置的检索召回自检（可选）。 |

---

## 10. 安全与版本控制

- 禁止将 `.env`、生产密钥及本地向量数据目录（如默认 `data/chroma_rag/`）提交至版本库；相关条目已列入 `.gitignore`。  
- 生产部署应在全链路启用 **TLS**，严格控制上传页共享口令与飞书应用凭证的分发范围；浏览器侧保存的 JWT 存在 XSS 与设备共用风险，需结合企业安全策略评估。  

---

## 11. 延伸阅读

- LiteLLM 本地网关：`gateway/README.md`。  
- 开发过程中在 `tools/` 目录可能生成临时日志或 JSON，删除前请确认无进程占用文件句柄。

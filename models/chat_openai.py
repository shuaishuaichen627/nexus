"""OpenAI-compatible `/v1/chat/completions` request shapes (receive-side)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatCompletionMessageParam(BaseModel):
    """Single message in `messages` (extra keys preserved for forward compatibility)."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: Any | None = None
    name: str | None = None
    tool_calls: list[Any] | None = None
    tool_call_id: str | None = None
    function_call: Any | None = None


class ChatCompletionRequest(BaseModel):
    """
    Request body aligned with OpenAI Chat Completions API.
    Unknown top-level fields are preserved (JSON round-trip tolerant).
    """

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., min_length=1)
    messages: list[ChatCompletionMessageParam] = Field(default_factory=list)
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    n: int | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, int] | None = None
    user: str | None = None
    tools: list[Any] | None = None
    tool_choice: Any | None = None
    response_format: Any | None = None
    seed: int | None = None
    parallel_tool_calls: bool | None = None
    nexus_chat_id: str | None = Field(
        default=None,
        description="可选；服务端答缓存与 LiteLLM user 的会话维度；不传则用 JWT sub",
    )

    @field_validator("model", mode="before")
    @classmethod
    def _strip_model(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        return v

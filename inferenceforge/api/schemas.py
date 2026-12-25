from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class CompletionRequest(BaseModel):
    model: str = "mock-small-model"
    prompt: str = Field(..., min_length=1, max_length=16000)
    max_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    priority: int = Field(default=0, ge=0, le=10, description="Higher = more urgent")
    stream: bool = False
    timeout_sec: float | None = Field(default=None, gt=0.0, le=300.0)
    slo_ms: float | None = Field(default=None, gt=0.0, le=300000.0)


class UsageStats(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: Literal["stop", "length", "error", "cancelled"] = "stop"


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    model: str
    choices: list[CompletionChoice]
    usage: UsageStats
    is_mock: bool = False
    queue_time_ms: float = 0.0
    execution_time_ms: float = 0.0
    e2e_time_ms: float = 0.0
    ttft_ms: float | None = None
    tpot_ms: float | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=16000)


class ChatCompletionRequest(BaseModel):
    model: str = "mock-small-model"
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    priority: int = Field(default=0, ge=0, le=10)
    stream: bool = False
    timeout_sec: float | None = Field(default=None, gt=0.0, le=300.0)
    slo_ms: float | None = Field(default=None, gt=0.0, le=300000.0)


class SchedulerStatus(BaseModel):
    engine_mode: str = "static"
    policy: str
    pending_requests: int
    running_requests: int = 0
    active_backend_requests: int = 0
    max_pending_requests: int
    max_batch_size: int
    active_kv_bytes: int
    peak_kv_bytes: int = 0
    kv_budget_bytes: int
    total_completed: int
    total_rejected: int
    total_cancelled: int
    total_timed_out: int
    total_failed: int
    backend: str
    is_mock: bool
